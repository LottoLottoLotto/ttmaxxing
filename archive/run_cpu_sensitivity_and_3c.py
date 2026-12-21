"""Fable's CPU Sensitivity Study (Item 1) + Behavioural Item 3(c) (Item 2).

Item 1: Intrinsic sensitivity of NemoChonk-Nano-95B on p256 (haystack) and p256_inst:
  (a) f32 baseline (threads=16, ascending expert combine)
  (b) f64 end-to-end (layer-by-layer WeightStore, < 4 GB RAM)
  (c) f32 mathematically equivalent reordered evaluation (threads=1, reversed expert combine, split matmul)
  (d) f32 + relative perturbation eps=1e-6 and eps=1e-4 injected into residual stream after block 0
  Reports last-pos logits PCC, last-pos routing (/280), all-256 routing (%), and first flip + ref_margin_10_11.

Item 2 (Audit Item 3(c)): 4 chat prompts (from k2_k3_remaining_gates), 128 greedy tokens from CPU FP32 ref,
  recording token IDs, per-step top-2 margins, and decoded text for comparison against K3 prefill & K2 decode.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import (
    LayerState,
    NemoChonkRef,
    WeightStore,
    clamped_relu2,
    decode_mxfp4,
    rms_norm,
    sigmoid_bias_topk,
    wide_read,
    wide_write,
)

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
AUDIT_REF_PATH = Path("/home/ttuser/work/scratch/audit_cpu_ref_256.pt")
OUT_JSON = Path("/home/ttuser/work/nemochonk/raw/cpu_sensitivity_and_3c.json")
OUT_PT = Path("/home/ttuser/work/scratch/cpu_sensitivity_and_3c.pt")


def pcc_and_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    a = a.double().reshape(-1)
    b = b.double().reshape(-1)
    ac = a - a.mean()
    bc = b - b.mean()
    pcc = float((ac * bc).sum() / (ac.norm() * bc.norm() + 1e-18))
    diff = (a - b).abs()
    return {
        "pcc": round(pcc, 7),
        "max_abs": round(float(diff.max().item()), 6),
        "mean_abs": round(float(diff.mean().item()), 6),
        "top1_eq": int(a.argmax()) == int(b.argmax()),
    }


def _clamped_relu2_dt(x: torch.Tensor, scale: float) -> torch.Tensor:
    y = F.relu(x)
    y = y * y
    return scale * torch.tanh(y / scale)


def _rms_norm_dt(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    w = w.to(dt)
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * w


def _wide_read_dt(streams: torch.Tensor, read_logit: torch.Tensor) -> torch.Tensor:
    w = torch.sigmoid(read_logit.to(streams.dtype))
    return torch.einsum("s,tsd->td", w, streams)


def _wide_write_dt(
    streams: torch.Tensor,
    delta: torch.Tensor,
    write_logit: torch.Tensor,
    ret_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    dt = streams.dtype
    ws = torch.sigmoid(write_logit.to(dt))
    rets = 1.0 - max_forget * torch.sigmoid(ret_logit.to(dt))
    return streams * rets.view(1, -1, 1) + delta.unsqueeze(1) * ws.view(1, -1, 1)


def _sigmoid_bias_topk_dt(
    r_logits: torch.Tensor, biases: torch.Tensor, topk: int, routed_scale: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = r_logits.dtype
    scores = torch.sigmoid(r_logits)
    keys = scores + biases.to(dt)
    top_vals, topk_ids = torch.topk(keys, k=topk + 1, dim=-1)
    margins = top_vals[:, topk - 1] - top_vals[:, topk]
    topk_ids = topk_ids[:, :topk]
    sel_scores = torch.gather(scores, -1, topk_ids)
    weights = sel_scores / (sel_scores.sum(dim=-1, keepdim=True) + 1e-20) * routed_scale
    return topk_ids, weights, margins


def run_forward_variant(
    ref: NemoChonkRef,
    token_ids: List[int],
    *,
    dtype: torch.dtype = torch.float32,
    reverse_experts: bool = False,
    split_matmul: bool = False,
    perturb_eps: float = 0.0,
) -> dict:
    """Run full 72-sublayer NemoChonk forward in `dtype` (f32 or f64) with optional order/perturbation."""
    T = len(token_ids)
    ids = torch.tensor(token_ids, dtype=torch.long)
    emb = ref.store.get("tok_embeddings.weight")[ids].to(dtype)
    streams = emb.unsqueeze(1).repeat(1, ref.num_residuals, 1)

    routing_all: Dict[int, torch.Tensor] = {}
    margins_all: Dict[int, torch.Tensor] = {}
    block_res_last: Dict[int, torch.Tensor] = {}

    def _lin(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        w = w.to(dtype)
        if split_matmul and x.shape[0] >= 4:
            mid = x.shape[0] // 2
            return torch.cat([F.linear(x[:mid], w), F.linear(x[mid:], w)], dim=0)
        return F.linear(x, w)

    for b_idx, blk in enumerate(ref.blocks):
        mi = blk.mixer_idx
        attn_in = _rms_norm_dt(
            _wide_read_dt(streams, ref.store.get(f"layers.{mi}.attention_connection.reader.read_logit")),
            ref.store.get(f"layers.{mi}.attention_norm.weight"),
            ref.norm_eps,
        )
        shortcut_in = None
        if blk.ffn_type == "E":
            fi = blk.ffn_idx
            shortcut_in = _rms_norm_dt(
                _wide_read_dt(streams, ref.store.get(f"layers.{fi}.shortcut_moe_reader.read_logit")),
                ref.store.get(f"layers.{fi}.shortcut_moe_pre_norm.weight"),
                ref.norm_eps,
            )

        if blk.mixer_type == "M":
            p = f"layers.{mi}.attention"
            H = ref.gdp_cfg["n_qk_heads"]
            Dk = ref.gdp_cfg["qk_head_dim"]
            Dv = ref.gdp_cfg["v_head_dim"]
            Nh = ref.gdp_cfg["num_householder"]
            q_lin = _lin(attn_in, ref.store.get(f"{p}.wq.weight"))
            k_lin = _lin(attn_in, ref.store.get(f"{p}.wk.weight"))
            v_lin = _lin(attn_in, ref.store.get(f"{p}.wv.weight"))
            g_lin = _lin(attn_in, ref.store.get(f"{p}.wo_gate.weight"))
            d_lin = _lin(attn_in, ref.store.get(f"{p}.w_decay.weight"))
            b_lin = _lin(attn_in, ref.store.get(f"{p}.w_beta.weight"))

            def _c1d(x, w):
                w = w.to(dtype).squeeze(1)  # [C, 4]
                seq = torch.cat([torch.zeros((3, x.shape[1]), dtype=dtype), x], dim=0)
                out = F.conv1d(seq.T.unsqueeze(0), w.unsqueeze(1), groups=x.shape[1]).squeeze(0).T
                return F.silu(out)

            q_c = _c1d(q_lin, ref.store.get(f"{p}.q_conv1d.weight"))
            k_c = _c1d(k_lin, ref.store.get(f"{p}.k_conv1d.weight"))
            v_c = _c1d(v_lin, ref.store.get(f"{p}.v_conv1d.weight"))

            q = F.normalize(q_c.view(T, H, Dk), p=2, dim=-1, eps=1e-6) * (Dk ** -0.5)
            k = F.normalize(k_c.view(T, H, Nh, Dk), p=2, dim=-1, eps=1e-6)
            v = v_c.view(T, H, Nh, Dv)
            A_log = ref.store.get(f"{p}.decay.A_log").to(dtype)
            dt_bias = ref.store.get(f"{p}.decay.dt_bias").to(dtype)
            exp_g = torch.exp(-torch.exp(A_log).unsqueeze(0) * F.softplus(d_lin + dt_bias.unsqueeze(0)))
            beta = torch.sigmoid(b_lin.view(T, H, Nh))

            S = torch.zeros((H, Dk, Dv), dtype=dtype)
            outs = torch.empty((T, H, Dv), dtype=dtype)
            for t in range(T):
                S = S * exp_g[t].view(H, 1, 1)
                for hh in range(Nh):
                    kh = k[t, :, hh, :]
                    vp = torch.bmm(kh.unsqueeze(1), S).squeeze(1)
                    delt = beta[t, :, hh].unsqueeze(-1) * (v[t, :, hh, :] - vp)
                    S = S + torch.bmm(kh.unsqueeze(2), delt.unsqueeze(1))
                outs[t] = torch.bmm(q[t].unsqueeze(1), S).squeeze(1)

            gated = outs.reshape(T, H * Dv) * F.silu(g_lin)
            gh = gated.view(T, H, Dv)
            ow = ref.store.get(f"{p}.o_norm.weight").to(dtype).view(1, H, Dv)
            normed = (gh * torch.rsqrt((gh * gh).mean(dim=-1, keepdim=True) + ref.norm_eps) * ow).reshape(T, H * Dv)
            mixer_out = _lin(normed, ref.store.get(f"{p}.wo.weight"))
        else:
            p = f"layers.{mi}.attention"
            q = _lin(attn_in, ref.store.get(f"{p}.wq.weight")).view(T, ref.n_heads, ref.head_dim)
            k = _lin(attn_in, ref.store.get(f"{p}.wk.weight"))
            v = _lin(attn_in, ref.store.get(f"{p}.wv.weight"))
            scores = torch.einsum("thd,sd->hts", q, k) * (ref.head_dim ** -0.5)
            mask = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            o = torch.einsum("hts,sd->thd", probs, v).reshape(T, ref.n_heads * ref.head_dim)
            mixer_out = _lin(o, ref.store.get(f"{p}.wo.weight"))

        streams = _wide_write_dt(
            streams,
            mixer_out,
            ref.store.get(f"layers.{mi}.attention_connection.writer.write_logit"),
            ref.store.get(f"layers.{mi}.attention_connection.writer.discount.retention_logit"),
            ref.max_forget,
        )

        if blk.ffn_idx is not None:
            fi = blk.ffn_idx
            ffn_in = _rms_norm_dt(
                _wide_read_dt(streams, ref.store.get(f"layers.{fi}.ffn_connection.reader.read_logit")),
                ref.store.get(f"layers.{fi}.ffn_norm.weight"),
                ref.norm_eps,
            )
            if blk.ffn_type == "-":
                p = f"layers.{fi}.ffn.ffn"
                h = _clamped_relu2_dt(_lin(ffn_in, ref.store.get(f"{p}.w1.weight")), ref.clamp_scale)
                ffn_out = _lin(h, ref.store.get(f"{p}.w2.weight"))
            else:
                p = f"layers.{fi}"
                sh_h = _clamped_relu2_dt(_lin(ffn_in, ref.store.get(f"{p}.shared_experts.w1.weight")), ref.clamp_scale)
                shared_out = _lin(sh_h, ref.store.get(f"{p}.shared_experts.w2.weight"))
                r_logits = _lin(shortcut_in, ref.store.get(f"{p}.gate.weight"))
                biases = ref.store.get(f"{p}.router_biases")
                topk_ids, topk_weights, margins = _sigmoid_bias_topk_dt(
                    r_logits, biases, ref.moe_cfg["num_experts_per_tok"], ref.moe_cfg["routed_scale"]
                )
                routing_all[fi] = topk_ids.cpu()
                margins_all[fi] = margins.float().cpu()

                z = _lin(shortcut_in, ref.store.get(f"{p}.routed_expert_down_proj.weight"))
                routed_lat = torch.zeros((T, z.shape[-1]), dtype=dtype)
                unique_e = topk_ids.unique().tolist()
                if reverse_experts:
                    unique_e = list(reversed(unique_e))
                for e in unique_e:
                    w1_raw = ref.store.get(f"{p}.experts.{e}.w1.weight")
                    w2_raw = ref.store.get(f"{p}.experts.{e}.w2.weight")
                    w1 = decode_mxfp4(w1_raw, ref.store.get(f"{p}.experts.{e}.w1.weight_scale")).to(dtype)
                    w2 = decode_mxfp4(w2_raw, ref.store.get(f"{p}.experts.{e}.w2.weight_scale")).to(dtype)
                    tok_idxs, k_idxs = torch.where(topk_ids == e)
                    h_e = _clamped_relu2_dt(F.linear(z[tok_idxs], w1), ref.clamp_scale)
                    y_e = F.linear(h_e, w2)
                    w_e = topk_weights[tok_idxs, k_idxs].unsqueeze(-1)
                    routed_lat.index_add_(0, tok_idxs, y_e * w_e)
                routed_lat = _rms_norm_dt(routed_lat, ref.store.get(f"{p}.routed_expert_norm.weight"), ref.norm_eps)
                routed_out = _lin(routed_lat, ref.store.get(f"{p}.routed_expert_up_proj.weight"))
                ffn_out = routed_out + shared_out

            streams = _wide_write_dt(
                streams,
                ffn_out,
                ref.store.get(f"layers.{fi}.ffn_connection.writer.write_logit"),
                ref.store.get(f"layers.{fi}.ffn_connection.writer.discount.retention_logit"),
                ref.max_forget,
            )

        if b_idx == 0 and perturb_eps > 0.0:
            g = torch.Generator().manual_seed(1337)
            noise = torch.randn(streams.shape, generator=g, dtype=dtype)
            scale = streams.norm(dim=-1, keepdim=True) / math.sqrt(streams.shape[-1])
            streams = streams + perturb_eps * scale * noise

        block_res_last[b_idx] = streams[-1].float().cpu()

    h_final = _rms_norm_dt(
        _wide_read_dt(streams[-1:], ref.store.get("wide_residual_readout.read_logit")),
        ref.store.get("norm.weight"),
        ref.norm_eps,
    )
    logits = _lin(h_final, ref.store.get("output.weight")).squeeze(0).float().cpu()
    return {
        "logits": logits,
        "routing_all": routing_all,
        "margins_all": margins_all,
        "block_res_last": block_res_last,
    }


def compare_variants(var_out: dict, base_out: dict) -> dict:
    lg = pcc_and_stats(var_out["logits"], base_out["logits"])
    last_ov = 0
    all_ov = 0
    all_tot = 0
    first_flip_last = None
    first_flip_any = None
    for fi in sorted(base_out["routing_all"].keys()):
        br = base_out["routing_all"][fi]
        vr = var_out["routing_all"][fi]
        bm = base_out["margins_all"][fi]
        T = br.shape[0]
        # Last position
        ov_last = len(set(br[-1].tolist()) & set(vr[-1].tolist()))
        last_ov += ov_last
        if ov_last < 10 and first_flip_last is None:
            first_flip_last = {"layer": fi, "overlap": ov_last, "ref_margin_10_11": round(float(bm[-1].item()), 7)}
        # All T positions
        for t in range(T):
            ov = len(set(br[t].tolist()) & set(vr[t].tolist()))
            all_ov += ov
            all_tot += 10
            if ov < 10 and first_flip_any is None:
                first_flip_any = {"layer": fi, "pos": t, "overlap": ov, "ref_margin_10_11": round(float(bm[t].item()), 7)}
    return {
        "logits": lg,
        "routing_last": f"{last_ov}/280",
        "routing_all256_pct": round(100.0 * all_ov / all_tot, 4),
        "first_flip_last": first_flip_last,
        "first_flip_any": first_flip_any,
    }


def main():
    t0 = time.perf_counter()
    audit_ref = torch.load(AUDIT_REF_PATH, map_location="cpu", weights_only=False)
    params = json.loads((MODEL_DIR / "params.json").read_text())
    ref = NemoChonkRef(params, WeightStore(MODEL_DIR))

    report = {"item1_sensitivity": {}, "item2_behavioural_3c": []}
    pt_save = {}

    for pname in ("p256_inst", "p256"):
        ids = [int(x) for x in audit_ref[pname]["token_ids"]]
        print(f"\n=== Item 1 Sensitivity on {pname} (T={len(ids)}) ===", flush=True)
        torch.set_num_threads(16)
        t_a = time.perf_counter()
        base = run_forward_variant(ref, ids, dtype=torch.float32)
        print(f"  [f32 base] {time.perf_counter()-t_a:.1f}s top1={int(base['logits'].argmax())}", flush=True)

        p_res = {}
        variants = [
            ("f64", dict(dtype=torch.float64, threads=16)),
            ("f32_reordered", dict(dtype=torch.float32, reverse_experts=True, split_matmul=True, threads=1)),
            ("f32_eps1e-6", dict(dtype=torch.float32, perturb_eps=1e-6, threads=16)),
            ("f32_eps1e-4", dict(dtype=torch.float32, perturb_eps=1e-4, threads=16)),
        ]
        for vname, kw in variants:
            th = kw.pop("threads")
            torch.set_num_threads(th)
            tv = time.perf_counter()
            vo = run_forward_variant(ref, ids, **kw)
            cmp_v = compare_variants(vo, base)
            cmp_v["elapsed_s"] = round(time.perf_counter() - tv, 1)
            p_res[vname] = cmp_v
            print(
                f"  [{vname:13s}] ({cmp_v['elapsed_s']:5.1f}s) PCC={cmp_v['logits']['pcc']:.7f} "
                f"max={cmp_v['logits']['max_abs']:.4f} top1={cmp_v['logits']['top1_eq']} "
                f"rt_last={cmp_v['routing_last']} rt_all256={cmp_v['routing_all256_pct']:.3f}% "
                f"first_flip_last={cmp_v['first_flip_last']}",
                flush=True,
            )
        report["item1_sensitivity"][pname] = p_res

    torch.set_num_threads(16)
    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
