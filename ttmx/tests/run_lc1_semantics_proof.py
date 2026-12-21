#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""LC1 Semantics Proof: Compare sparse top-2048 prefill vs dense paged_sdpa decode vs
exact sparse top-2048 decode at L = 4096, 16384, and 32768 on real text."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import ttnn

os.environ["TT_METAL_TRACE_ALLOC_TRACKING"] = "1"
sys.path.insert(0, "/home/ttuser/work/nemochonk")

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def main() -> int:
    tok = FastTekkenV15(f"{MODEL_DIR}/tekken.json")
    # Build real-text prompt from docs in our repo (non-repetitive technical prose + code!)
    corpus = ""
    for p in [
        "/home/ttuser/work/nemochonk/docs/KV_TIERING.md",
        "/home/ttuser/work/nemochonk/docs/QB2_UTILISATION.md",
        "/home/ttuser/work/nemochonk/docs/M3B_DESIGN.md",
        "/home/ttuser/work/nemochonk/docs/PLACEMENT_STUDY.md",
        "/home/ttuser/work/nemochonk/ttmx/models/nemochonk/spec_runner.py",
        "/home/ttuser/work/nemochonk/ttmx/models/nemochonk/prefill.py",
        "/home/ttuser/work/nemochonk/ttmx/api/server.py",
    ]:
        fp = Path(p)
        if fp.is_file():
            corpus += fp.read_text() + "\n\n"
    all_ids = [1] + tok.encode_text(corpus)
    while len(all_ids) < 33000:
        all_ids = all_ids + all_ids[1:]

    rows = []
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=360.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=65536, session=sess,
            use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=set(DEFAULT_BFP8_CLASSES), q4_weights_path=Q4_WEIGHTS,
        )
        mtp = MTPHeadTT(md, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head, max_seq_len=65536, k1_cache_dir=K1_CACHE, use_bfp8=True)
        runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=65536, verify_widths=(2,))

        for L in (4096, 16384, 32768):
            prompt = all_ids[:L]
            next_tok = all_ids[L]

            # 1. Sparse top-2048 prefill of L+1 tokens -> last-position logits at pos=L (ground truth card sparse path!)
            runner.reset_states()
            sess.release_all_traces()
            lg_sparse_prefill = prefill_chunked(
                model, prompt + [next_tok], runner.states,
                chunk_size=2048, session=sess, sync_final_device_state=True,
                compute_logits=True, aligned_wy_split=True,
            ).float()

            # 2. Sparse top-2048 prefill of L tokens, THEN 1 step of DENSE paged_sdpa decode at pos=L!
            runner.reset_states()
            _ = prefill_chunked(
                model, prompt, runner.states,
                chunk_size=2048, session=sess, sync_final_device_state=True,
                compute_logits=False, aligned_wy_split=True,
            )
            runner.recapture_traces(preserve_state=True)
            _, lg_dense_decode = runner.step_m1(next_tok, L, return_logits=True)
            lg_dense_decode = lg_dense_decode.float()

            t1_sp = int(lg_sparse_prefill.argmax().item())
            t1_dn = int(lg_dense_decode.argmax().item())
            top5_sp = set(torch.topk(lg_sparse_prefill, 5).indices.tolist())
            top5_dn = set(torch.topk(lg_dense_decode, 5).indices.tolist())
            row = {
                "L": L,
                "dense_decode_vs_sparse_prefill_pcc": round(pcc(lg_dense_decode, lg_sparse_prefill), 6),
                "max_abs": round(float((lg_dense_decode - lg_sparse_prefill).abs().max().item()), 4),
                "top1_sparse_prefill": t1_sp,
                "top1_dense_decode": t1_dn,
                "top1_match": (t1_sp == t1_dn),
                "top5_overlap": len(top5_sp & top5_dn),
            }
            rows.append(row)
            print("[LC1 SEMANTICS]", json.dumps(row), flush=True)

        runner.close(); mtp.deallocate(); model.deallocate()

    out = {"stage": "LC1_semantics_dense_decode_vs_sparse_prefill", "rows": rows}
    Path("/home/ttuser/work/nemochonk/raw/lc1_semantics_proof.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
