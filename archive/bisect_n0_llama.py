"""Bisect nemochonk_ref.py vs llama.cpp PR #35028 layer-by-layer on blocks 0..5 (p1_t1, 5 tokens).
Blocks 0, 1 are pure F32 (GDP + Dense FFN); block 2 is pure F32 (GDP); block 3 is first DSA + Shortcut MoE (MXFP4).
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import torch

from nemochonk_ref import NemoChonkRef, WeightStore, rms_norm, wide_read, wide_write

LLAMA_DEBUG = "/home/ttuser/work/upstream/llama-cpp-pr35028/build/bin/llama-debug"
GGUF_PATH = "/home/ttuser/work/scratch/nemochonk-nano-95b-f32-mxfp4.gguf"
MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")


def parse_l_out(log: str) -> dict[int, list[float]]:
    """Parse first 3 and last 3 floats of the last token, stream 0 of l_out-<bid>."""
    out = {}
    parts = re.split(r"common_debug_cb_eval:\s+l_out-(\d+)\s*=", log)
    for i in range(1, len(parts), 2):
        bid = int(parts[i])
        body = parts[i + 1]
        # Each row is [ v0, v1, v2, ..., v-3, v-2, v-1 ]
        rows = re.findall(r"\[\s*([-0-9.eE+]+,\s*[-0-9.eE+]+,\s*[-0-9.eE+]+,\s*\.\.\.,\s*[-0-9.eE+]+,\s*[-0-9.eE+]+,\s*[-0-9.eE+]+)\s*\]", body)
        if rows:
            # l_out has shape {dim=3072, num_residuals=3, n_tokens=5, 1} -> last 3 rows are the last token's 3 streams
            parsed_rows = []
            for r in rows[-3:]:
                parsed_rows.append([float(x) for x in re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", r)])
            out[bid] = parsed_rows
    return out


def main():
    cmd = [
        LLAMA_DEBUG, "-m", GGUF_PATH, "-c", "128", "-t", "8", "--no-warmup",
        "--tensor-filter", "^l_out-[0-5]$",
        "-p", "What is the capital",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log = proc.stdout + "\n" + proc.stderr
    Path("/home/ttuser/work/nemochonk/raw/n0_bisect_lout.log").write_text(log)
    llama_lout = parse_l_out(log)

    # Run nemochonk_ref.py on the exact 5 tokens and capture streams after each block 0..5
    params = json.loads((MODEL_DIR / "params.json").read_text())
    store = WeightStore(model_dir=MODEL_DIR)
    ref = NemoChonkRef(params, store)
    toks = [1, 14603, 1460, 1327, 9056]
    states = ref.init_states()
    emb = store.get("tok_embeddings.weight")[torch.tensor(toks, dtype=torch.long)].float()
    streams = emb.unsqueeze(1).repeat(1, ref.num_residuals, 1)  # [5, 3, 3072]

    for bid, blk in enumerate(ref.blocks[:6]):
        mi = blk.mixer_idx
        attn_in = rms_norm(
            wide_read(streams, store.get(f"layers.{mi}.attention_connection.reader.read_logit")),
            store.get(f"layers.{mi}.attention_norm.weight"),
            ref.norm_eps,
        )
        shortcut_in = None
        if blk.ffn_type == "E":
            fi = blk.ffn_idx
            shortcut_in = rms_norm(
                wide_read(streams, store.get(f"layers.{fi}.shortcut_moe_reader.read_logit")),
                store.get(f"layers.{fi}.shortcut_moe_pre_norm.weight"),
                ref.norm_eps,
            )
        mixer_out = ref._gdp_forward(mi, attn_in, states[mi]) if blk.mixer_type == "M" else ref._dsa_forward(mi, attn_in, states[mi])
        streams = wide_write(
            streams, mixer_out,
            store.get(f"layers.{mi}.attention_connection.writer.write_logit"),
            store.get(f"layers.{mi}.attention_connection.writer.discount.retention_logit"),
            ref.max_forget,
        )
        if blk.ffn_idx is not None:
            fi = blk.ffn_idx
            ffn_in = rms_norm(
                wide_read(streams, store.get(f"layers.{fi}.ffn_connection.reader.read_logit")),
                store.get(f"layers.{fi}.ffn_norm.weight"),
                ref.norm_eps,
            )
            ffn_out = ref._dense_ffn(fi, ffn_in) if blk.ffn_type == "-" else ref._shortcut_moe(fi, ffn_in, shortcut_in)
            streams = wide_write(
                streams, ffn_out,
                store.get(f"layers.{fi}.ffn_connection.writer.write_logit"),
                store.get(f"layers.{fi}.ffn_connection.writer.discount.retention_logit"),
                ref.max_forget,
            )

        # Compare last token's 3 streams (first 3 and last 3 dims)
        ll = llama_lout.get(bid, [])
        max_d = 0.0
        for s_idx in range(min(3, len(ll))):
            ref_6 = streams[-1, s_idx, :3].tolist() + streams[-1, s_idx, -3:].tolist()
            d = max(abs(a - b) for a, b in zip(ref_6, ll[s_idx]))
            max_d = max(max_d, d)
        btype = f"{blk.mixer_type}{blk.ffn_type or ''}"
        print(f"block {bid} ({btype:2s}, hf_idx={mi:2d}): max_abs_diff={max_d:.7f} | ref_s0[:3]={[round(x,5) for x in streams[-1,0,:3].tolist()]} | llama_s0[:3]={ll[0][:3] if ll else None}", flush=True)


if __name__ == "__main__":
    main()
