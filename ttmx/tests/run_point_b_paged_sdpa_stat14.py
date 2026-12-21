#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Point B Gate: 14-prompt stat14 on BFP8+GPTQ decode_m1 comparing:
  - use_paged_sdpa=True (CoreCoord(4,1), HiFi4/fp32, exp_approx_mode=False)
  - use_paged_sdpa=False (FP32 matmul+softmax MQA)
against FP32 CPU reference (/home/ttuser/work/scratch/quant_stage1_refs.pt)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

os.environ["TT_METAL_TRACE_ALLOC_TRACKING"] = "1"
sys.path.insert(0, "/home/ttuser/work/nemochonk")

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"
EVAL_V1_JSON = Path("/home/ttuser/work/nemochonk/quant/eval_set_v1.json")
REF_V1_PT = Path("/home/ttuser/work/scratch/quant_stage1_refs.pt")


def eval_logits_vs_ref(card_logits: dict, ref_map: dict) -> dict:
    total_tok = 0
    top1_hits = 0
    kl_vals = []
    hc_tot = 0
    hc_flips = 0
    for pid, c_lg in card_logits.items():
        r_lg = ref_map[pid]["logits"].float()
        L = min(c_lg.shape[0], r_lg.shape[0])
        c_lg = c_lg[:L].float()
        r_lg = r_lg[:L].float()
        r_logp = F.log_softmax(r_lg, dim=-1)
        c_logp = F.log_softmax(c_lg, dim=-1)
        r_p = r_logp.exp()
        kls = (r_p * (r_logp - c_logp)).sum(dim=-1).clamp(min=0.0)
        kl_vals.extend(kls.tolist())
        r_t1 = r_lg.argmax(dim=-1)
        c_t1 = c_lg.argmax(dim=-1)
        t1_eq = (r_t1 == c_t1)
        top1_hits += int(t1_eq.sum().item())
        total_tok += L
        r_maxp = r_p.max(dim=-1).values
        hc = r_maxp > 0.9
        hc_tot += int(hc.sum().item())
        hc_flips += int((hc & (~t1_eq)).sum().item())
    return {
        "tokens": total_tok,
        "top1_pct": round(100.0 * top1_hits / max(1, total_tok), 3),
        "mean_kl": round(float(sum(kl_vals) / max(1, len(kl_vals))), 5),
        "hc_total": hc_tot,
        "hc_flips": hc_flips,
    }


def run_mode(model: NemoChonkModelTT, sess: DeviceSession, prompts: list, use_paged: bool) -> dict:
    # Set CoreCoord(4, 1) BEFORE constructing NemoChonkSpecRunner so B=1 matches B=2/4/8 CoreCoord(4, B) bit-identically!
    msl = 262144 if use_paged else 2048
    if use_paged:
        import ttnn
        pc_4x1 = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(4, 1),
            q_chunk_size=32, k_chunk_size=64, exp_approx_mode=False,
        )
        for blk in model.blocks:
            if blk.mixer_type != "M":
                model.mixers[blk.mixer_idx].sdpa_pc_8x4 = pc_4x1
    mtp = MTPHeadTT(model.md, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head, max_seq_len=msl, k1_cache_dir=K1_CACHE, use_bfp8=True)
    runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=msl, verify_widths=(2,))

    out_logits = {}
    t0 = time.perf_counter()
    for item in prompts:
        pid = item["id"]
        ids = item["token_ids"]
        runner.reset_states()
        lgs = []
        for pos, tid in enumerate(ids):
            _, lg = runner.step_m1(int(tid), pos, return_logits=True)
            lgs.append(lg.clone())
        out_logits[pid] = torch.stack(lgs, dim=0)
    dt = time.perf_counter() - t0
    runner.close()
    mtp.deallocate()
    return out_logits, round(dt, 2)


def main() -> int:
    ev = json.loads(EVAL_V1_JSON.read_text())
    prompts = ev["prompts"]
    refs = torch.load(REF_V1_PT, map_location="cpu", weights_only=False)
    ref_fp32 = refs["ref_fp32"]

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=300.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=262144, session=sess,
            use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=set(DEFAULT_BFP8_CLASSES), q4_weights_path=Q4_WEIGHTS,
        )
        lg_paged, dt_p = run_mode(model, sess, prompts, use_paged=True)
        lg_fp32, dt_f = run_mode(model, sess, prompts, use_paged=False)
        model.deallocate()

    res_paged = eval_logits_vs_ref(lg_paged, ref_fp32)
    res_fp32 = eval_logits_vs_ref(lg_fp32, ref_fp32)
    # Also direct top-1 agreement between paged_sdpa and fp32_mqa
    t1_eq = 0; tot = 0
    for pid in lg_paged:
        a = lg_paged[pid].argmax(dim=-1)
        b = lg_fp32[pid].argmax(dim=-1)
        t1_eq += int((a == b).sum().item())
        tot += a.numel()

    out = {
        "stage": "Point_B_stat14_paged_sdpa_vs_fp32_mqa_bfp8_default",
        "paged_sdpa_4x1_vs_ref_fp32": res_paged,
        "fp32_mqa_vs_ref_fp32": res_fp32,
        "paged_vs_fp32_mqa_top1_pct": round(100.0 * t1_eq / max(1, tot), 3),
        "paged_eval_s": dt_p,
        "fp32_eval_s": dt_f,
    }
    Path("/home/ttuser/work/nemochonk/raw/point_b_paged_sdpa_stat14.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
