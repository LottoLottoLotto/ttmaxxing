#!/usr/bin/env python3
"""CPU-only: dump real DSA layer-5 activations (idx_q, idx_k, idx_w, q, k, v, ref_topk, ref_out)
at 8K (8,192) and 32K (32,768) from the FP32 CPU reference (`nemochonk_ref.py`, layers 0..5 only).

Saves to /home/ttuser/work/scratch/p1_real_dsa_8k_32k.pt for the P1 real-activation accuracy test
of `indexer_score_dsa` + `topk_large_indices` + `sparse_sdpa` (and BFP8/BFP4+R studies).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import NemoChonkRef, WeightStore, rms_norm, wide_read, wide_write
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15


def _load_real_corpus_tokens(target_len: int) -> torch.Tensor:
    """Build deterministic real-text token sequence from repo docs/code via Tekken v15."""
    parts = []
    for p in sorted(Path("/home/ttuser/work/nemochonk/docs").glob("*.md")):
        parts.append(p.read_text(encoding="utf-8", errors="replace"))
    for p in sorted(Path("/home/ttuser/work/nemochonk/ttmx/models/nemochonk").glob("*.py")):
        parts.append(p.read_text(encoding="utf-8", errors="replace"))
    text = "\n\n".join(parts)
    tok = FastTekkenV15("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json")
    ids = [1] + tok.encode_text(text)
    while len(ids) < target_len:
        ids = ids + ids[1:]
    return torch.tensor(ids[:target_len], dtype=torch.long)


@torch.no_grad()
def dump_layer5_at_len(ref: NemoChonkRef, token_ids: torch.Tensor, n_check_rows: int = 32) -> dict:
    """Run FP32 CPU reference through layers 0..4 (GDP+FFN) to produce real input x to DSA layer 5,
    then compute exact FP32 idx_q, idx_k, idx_w, q, k, v, top-2048 indices, and attention output
    for the last `n_check_rows` positions of the sequence."""
    T = int(token_ids.shape[0])
    t0 = time.perf_counter()
    states = ref.init_states()
    emb = ref.store.get("tok_embeddings.weight")[token_ids].float()
    streams = emb.unsqueeze(1).repeat(1, ref.num_residuals, 1)

    dsa_idx = None
    x = None
    for blk in ref.blocks:
        mi = blk.mixer_idx
        attn_in = rms_norm(
            wide_read(streams, ref.store.get(f"layers.{mi}.attention_connection.reader.read_logit")),
            ref.store.get(f"layers.{mi}.attention_norm.weight"),
            ref.norm_eps,
        )
        if blk.mixer_type != "M":
            dsa_idx = mi
            x = attn_in
            break
        shortcut_in = None
        if blk.ffn_type == "E":
            fi = blk.ffn_idx
            shortcut_in = rms_norm(
                wide_read(streams, ref.store.get(f"layers.{fi}.shortcut_moe_reader.read_logit")),
                ref.store.get(f"layers.{fi}.shortcut_moe_pre_norm.weight"),
                ref.norm_eps,
            )
        mixer_out = ref._gdp_forward(mi, attn_in, states[mi])
        streams = wide_write(
            streams,
            mixer_out,
            ref.store.get(f"layers.{mi}.attention_connection.writer.write_logit"),
            ref.store.get(f"layers.{mi}.attention_connection.writer.discount.retention_logit"),
            ref.max_forget,
        )
        if blk.ffn_idx is not None:
            fi = blk.ffn_idx
            ffn_in = rms_norm(
                wide_read(streams, ref.store.get(f"layers.{fi}.ffn_connection.reader.read_logit")),
                ref.store.get(f"layers.{fi}.ffn_norm.weight"),
                ref.norm_eps,
            )
            if blk.ffn_type == "-":
                ffn_out = ref._dense_ffn(fi, ffn_in)
            else:
                ffn_out = ref._shortcut_moe(fi, ffn_in, shortcut_in)
            streams = wide_write(
                streams,
                ffn_out,
                ref.store.get(f"layers.{fi}.ffn_connection.writer.write_logit"),
                ref.store.get(f"layers.{fi}.ffn_connection.writer.discount.retention_logit"),
                ref.max_forget,
            )
        print(f"[DUMP] T={T} finished GDP block mi={mi} fi={blk.ffn_idx} ({time.perf_counter()-t0:.1f}s)", flush=True)
    assert dsa_idx is not None and x is not None, "No DSA block found"

    p = f"layers.{dsa_idx}.attention"
    ip = f"{p}.indexer"
    q = F.linear(x.float(), ref.store.get(f"{p}.wq.weight").float()).view(T, ref.n_heads, ref.head_dim)
    k = F.linear(x.float(), ref.store.get(f"{p}.wk.weight").float())
    v = F.linear(x.float(), ref.store.get(f"{p}.wv.weight").float())

    idx_k = F.linear(x.float(), ref.store.get(f"{ip}.wk.weight").float())
    idx_k = F.layer_norm(
        idx_k, (ref.dsa_cfg["head_dim"],),
        ref.store.get(f"{ip}.k_norm.weight").float(),
        ref.store.get(f"{ip}.k_norm.bias").float(),
        ref.dsa_cfg["norm_eps"],
    )
    # Compute idx_q, idx_w, ref_topk, ref_out for last `n_check_rows` (aligned to 32 for device probe!)
    x_tail = x[-n_check_rows:]
    qn = F.layer_norm(
        x_tail.float(), (ref.dim,),
        ref.store.get(f"{ip}.q_input_norm.weight").float(),
        ref.store.get(f"{ip}.q_input_norm.bias").float(),
        ref.dsa_cfg["norm_eps"],
    )
    idx_q_tail = F.linear(qn, ref.store.get(f"{ip}.wq_b.weight").float()).view(
        n_check_rows, ref.dsa_cfg["n_heads"], ref.dsa_cfg["head_dim"]
    )
    idx_w_tail = F.linear(x_tail.float(), ref.store.get(f"{ip}.weights_proj.weight").float())
    q_tail = q[-n_check_rows:]

    K_sel = int(ref.dsa_cfg["topk"])
    scale = ref.head_dim ** -0.5
    pos0 = T - n_check_rows
    ref_indices = torch.zeros((n_check_rows, K_sel), dtype=torch.int64)
    ref_out = torch.zeros((n_check_rows, ref.n_heads, ref.head_dim), dtype=torch.float32)
    for r in range(n_check_rows):
        cur_len = pos0 + r + 1
        isc = F.relu(torch.einsum("hd,sd->hs", idx_q_tail[r], idx_k[:cur_len]))
        tot_sc = torch.einsum("h,hs->s", idx_w_tail[r], isc)
        sel = torch.topk(tot_sc, k=K_sel, dim=-1).indices
        ref_indices[r] = sel
        kt = k[sel]
        vt = v[sel]
        att = torch.softmax(torch.einsum("hd,sd->hs", q_tail[r], kt) * scale, dim=-1)
        ref_out[r] = torch.einsum("hs,sd->hd", att, vt)

    dt = time.perf_counter() - t0
    print(f"[DUMP] layer={dsa_idx} T={T} tail={n_check_rows} done in {dt:.1f}s", flush=True)
    return {
        "layer_idx": dsa_idx,
        "T": T,
        "pos0": pos0,
        "n_check_rows": n_check_rows,
        "k": k.to(torch.bfloat16).contiguous(),
        "v": v.to(torch.bfloat16).contiguous(),
        "idx_k": idx_k.to(torch.bfloat16).contiguous(),
        "k_fp32": k.contiguous() if T <= 8192 else None,
        "v_fp32": v.contiguous() if T <= 8192 else None,
        "idx_k_fp32": idx_k.contiguous() if T <= 8192 else None,
        "q_tail": q_tail.contiguous(),
        "idx_q_tail": idx_q_tail.contiguous(),
        "idx_w_tail": idx_w_tail.contiguous(),
        "ref_indices": ref_indices.contiguous(),
        "ref_out": ref_out.contiguous(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/ttuser/work/scratch/p1_real_dsa_8k_32k.pt")
    ap.add_argument("--lengths", default="8192,32768")
    args = ap.parse_args()

    lens = [int(x) for x in args.lengths.split(",") if x.strip()]
    model_dir = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    params = json.loads((model_dir / "params.json").read_text())
    store = WeightStore(model_dir)
    ref = NemoChonkRef(params, store)
    toks = _load_real_corpus_tokens(max(lens))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {}
    for L in lens:
        result[L] = dump_layer5_at_len(ref, toks[:L], n_check_rows=32)
        torch.save(result, out_path)
        print(f"[DUMP] Saved checkpoint ({list(result.keys())}) -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
