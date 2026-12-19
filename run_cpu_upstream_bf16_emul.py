"""CPU-only upstream-precision (Mistral vLLM BF16-interface) emulation vs pure-FP32 CPU ref on p256_inst & p256.

Matches upstream vllm/models/mistral/mistral_large5/nvidia/ precision boundaries:
  - Model weights & norm/sublayer outputs: BF16 (wide_residual.py:77,81, moe.py:198)
  - Residual streams: FP32 (wide_residual.py:49)
  - Router logits & biases & topk_weights: FP32 (moe.py:116,179,310,368)
  - GDP recurrent state S, decay, beta: FP32 (gdp.py:186,293,590,894)
  - Unembedding logits: FP32 (params.json unemb_logits_in_fp32=True)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nemochonk_ref import NemoChonkRef, WeightStore, rms_norm, wide_read, wide_write

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
REF_PT = Path("/home/ttuser/work/scratch/audit_cpu_ref_256.pt")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/cpu_upstream_bf16_emul.json")


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def forward_upstream_bf16_emul(model: NemoChonkRef, token_ids: list[int]):
    """Run NemoChonkRefModel with Mistral vLLM's BF16 activation boundaries."""
    states = model.init_states()
    ids = torch.tensor(token_ids, dtype=torch.long)
    x0 = _bf16(F.embedding(ids, model.store.get("tok_embeddings.weight").float()))
    streams = x0.unsqueeze(1).repeat(1, 3, 1).contiguous()  # [T, 3, 3072] FP32

    routing_all: dict[int, list[list[int]]] = {}
    model._last_routing = {}
    orig_moe = model._shortcut_moe

    for blk in model.blocks:
        mi = blk.mixer_idx
        a_read = wide_read(streams, model.store.get(f"layers.{mi}.attention_connection.reader.read_logit"))
        a_norm_w = _bf16(model.store.get(f"layers.{mi}.attention_norm.weight").float())
        attn_in = _bf16(rms_norm(_bf16(a_read), a_norm_w, model.norm_eps))

        shortcut_in = None
        if blk.ffn_type == "E":
            fi = blk.ffn_idx
            sc_read = wide_read(streams, model.store.get(f"layers.{fi}.shortcut_moe_reader.read_logit"))
            sc_norm_w = _bf16(model.store.get(f"layers.{fi}.shortcut_moe_pre_norm.weight").float())
            shortcut_in = _bf16(rms_norm(_bf16(sc_read), sc_norm_w, model.norm_eps))

        if blk.mixer_type == "M":
            mixer_out = _bf16(model._gdp_forward(mi, attn_in, states[mi]))
        else:
            mixer_out = _bf16(model._dsa_forward(mi, attn_in, states[mi]))

        streams = wide_write(
            streams, mixer_out,
            model.store.get(f"layers.{mi}.attention_connection.writer.write_logit"),
            model.store.get(f"layers.{mi}.attention_connection.writer.discount.retention_logit"),
            model.max_forget,
        )

        if blk.ffn_idx is not None:
            fi = blk.ffn_idx
            f_read = wide_read(streams, model.store.get(f"layers.{fi}.ffn_connection.reader.read_logit"))
            f_norm_w = _bf16(model.store.get(f"layers.{fi}.ffn_norm.weight").float())
            ffn_in = _bf16(rms_norm(_bf16(f_read), f_norm_w, model.norm_eps))

            if blk.ffn_type == "-":
                ffn_out = _bf16(model._dense_ffn(fi, ffn_in))
            else:
                # Record routing for all T tokens inside _shortcut_moe
                p = f"layers.{fi}"
                gate_w = _bf16(model.store.get(f"{p}.gate.weight").float())
                biases = model.store.get(f"{p}.router_biases").float()
                r_lg = F.linear(shortcut_in, gate_w)
                r_sc = torch.sigmoid(r_lg)
                r_keys = r_sc + biases
                topk_idx = torch.topk(r_keys, k=model.moe_cfg["num_experts_per_tok"], dim=-1).indices  # [T, 10]
                routing_all[fi] = topk_idx.tolist()
                ffn_out = _bf16(orig_moe(fi, ffn_in, shortcut_in))

            streams = wide_write(
                streams, ffn_out,
                model.store.get(f"layers.{fi}.ffn_connection.writer.write_logit"),
                model.store.get(f"layers.{fi}.ffn_connection.writer.discount.retention_logit"),
                model.max_forget,
            )

    h_read = wide_read(streams[-1:], model.store.get("wide_residual_readout.read_logit"))
    fn_w = _bf16(model.store.get("norm.weight").float())
    h_norm = _bf16(rms_norm(_bf16(h_read), fn_w, model.norm_eps))
    lm_w = _bf16(model.store.get("output.weight").float())
    logits = F.linear(h_norm, lm_w).squeeze(0)
    return logits, routing_all


def main():
    t0 = time.perf_counter()
    params = json.loads((MODEL_DIR / "params.json").read_text())
    store = WeightStore(MODEL_DIR)
    model = NemoChonkRef(params, store)
    ref_all = torch.load(REF_PT, map_location="cpu", weights_only=False)

    out = {"stage": "CPU upstream-precision (Mistral vLLM BF16-interface) emulation vs FP32 ref"}
    for pname in ("p256_inst", "p256"):
        rd = ref_all[pname]
        toks = [int(x) for x in rd["token_ids"]]
        ref_lg = rd["logits"].float().reshape(-1)
        ref_rt_all = rd["routing_all"]  # dict[int, list[list[int]]] or tensor

        t1 = time.perf_counter()
        bf_lg, bf_rt_all = forward_upstream_bf16_emul(model, toks)
        dt_bf = time.perf_counter() - t1

        last_ov, all_ov, all_tot = 0, 0, 0
        first_flip = None
        for fi in sorted(bf_rt_all):
            r_layer = ref_rt_all[fi]
            if isinstance(r_layer, torch.Tensor):
                r_layer = r_layer.tolist()
            b_layer = bf_rt_all[fi]
            ov = len(set(r_layer[-1]) & set(b_layer[-1]))
            last_ov += ov
            if ov < 10 and first_flip is None:
                first_flip = {"layer": fi, "overlap": ov}
            for t in range(len(toks)):
                all_ov += len(set(r_layer[t]) & set(b_layer[t]))
                all_tot += 10

        p_ref = torch.softmax(ref_lg, dim=-1)
        log_p_ref = torch.log_softmax(ref_lg, dim=-1)
        log_p_bf = torch.log_softmax(bf_lg, dim=-1)
        kl = float((p_ref * (log_p_ref - log_p_bf)).sum().item())

        res = {
            "T": len(toks),
            "bf16_emul_s": round(dt_bf, 1),
            "logits_pcc": round(pcc(bf_lg, ref_lg), 7),
            "logits_max_abs": round(float((bf_lg - ref_lg).abs().max().item()), 5),
            "kl": round(kl, 6),
            "top1_match": bool(int(bf_lg.argmax().item()) == int(ref_lg.argmax().item())),
            "rt_last": f"{last_ov}/280",
            "rt_all256_pct": round(100.0 * all_ov / all_tot, 3),
            "first_flip_last": first_flip,
        }
        out[pname] = res
        print(
            f"[{pname}] ({dt_bf:.1f}s) PCC={res['logits_pcc']:.7f} max={res['logits_max_abs']:.4f} "
            f"KL={kl:.6f} top1={res['top1_match']} rt_last={res['rt_last']} rt_all256={res['rt_all256_pct']:.3f}% first_flip={first_flip}",
            flush=True,
        )

    out["total_s"] = round(time.perf_counter() - t0, 1)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
