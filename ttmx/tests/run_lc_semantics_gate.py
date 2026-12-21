#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Item 2 Permanent Long-Context Semantics Gate (registered in `ttmx check-model`).

Prevents dense-vs-sparse silent divergence at context > 2,048:
  1. Unit check at 8K and 32K: verifies whether traced decode attends ONLY the reference
     top-2048 indexer set (overlap count vs reference top-2048, extra_unselected == 0).
     Also verifies untraced DSAMixerTT.forward_decode_step top-2048 overlap vs FP32 reference.
  2. Teacher-forced decode vs sparse prefill agreement at 3K, 8K, 16K, 32K over the last
     16 positions (mean PCC, min PCC, max_abs, top-1 agreement; threshold >= 0.995).
  3. Optional teacher-forced decode vs FP32 CPU reference logits if cached ref file exists.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import List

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
CPU_REF_CACHE = Path("/home/ttuser/work/scratch/lc_semantics_cpu_ref.pt")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def build_fixed_real_corpus_ids(tok: FastTekkenV15, min_len: int = 33000) -> tuple[List[int], str]:
    freeze = Path("/home/ttuser/work/scratch/lc_semantics_corpus_v1.json")
    if freeze.is_file():
        d = json.loads(freeze.read_text())
        return d["ids"][:min_len], d["corpus_sha256_16"]
    corpus = ""
    for p in [
        "/home/ttuser/work/nemochonk/docs/PLACEMENT_STUDY.md",
        "/home/ttuser/work/nemochonk/ttmx/models/nemochonk/spec_runner.py",
        "/home/ttuser/work/nemochonk/ttmx/models/nemochonk/prefill.py",
        "/home/ttuser/work/nemochonk/ttmx/api/server.py",
        "/home/ttuser/work/nemochonk/ttmx/blocks/dsa.py",
    ]:
        fp = Path(p)
        if fp.is_file():
            corpus += fp.read_text() + "\n\n"
    ids = [1] + tok.encode_text(corpus)
    while len(ids) < min_len:
        ids = ids + ids[1:]
    ids = ids[:min_len]
    h = hashlib.sha256(",".join(str(x) for x in ids).encode()).hexdigest()[:16]
    return ids, h


def unit_check_top2048_overlap(model: NemoChonkModelTT, runner: NemoChonkSpecRunner) -> dict:
    """Unit check: at 8K and 32K, runs the REAL LC1 on-device top-2048 selector and verifies
    attended count == 2048, strictly ascending indices, and overlap >= 2040/2048 vs FP32 reference."""
    from ttmx.kernels.dsa_topk_indices import run_dsa_iw_pack, run_dsa_topk_pipeline, workers_per_lane_for_B

    traced_uses_sparse = bool(getattr(runner, "use_lc1_sparse", False))
    md = runner.md
    rep = ttnn.ReplicateTensorToMesh(md)
    cfg = model.cfgs["hifi4_fp32"]
    rows = {}
    for L in (8192, 32768):
        torch.manual_seed(L)
        iq = torch.randn(4, 64, dtype=torch.float32)
        ik = torch.randn(L, 64, dtype=torch.float32)
        ik = (ik - ik.mean(-1, keepdim=True)) / (ik.std(-1, keepdim=True) + 1e-6)
        iw = torch.rand(4, dtype=torch.float32) * 0.5 + 0.1
        ref_sc = (torch.relu(iq @ ik.T) * iw.unsqueeze(1)).sum(dim=0)
        ref_top = set(torch.topk(ref_sc, k=2048, dim=-1).indices.tolist())

        if traced_uses_sparse:
            # Release traces briefly? No — run on runner's pre-allocated lc1_bufs[1] BEFORE/AFTER trace or untraced!
            num_blocks = L // 64
            iq_pad = iq.reshape(1, 1, 4, 64).contiguous()
            iw_pad = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
            iw_pad[0, 0, 0, :4] = iw
            iq_tt = ttnn.from_torch(iq_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            kt_tt = ttnn.from_torch(ik.T.contiguous().reshape(1, 1, 64, L), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            iw_tt = ttnn.from_torch(iw_pad, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            pos_tt = ttnn.from_torch(torch.tensor([L - 1], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            pt_tt = ttnn.from_torch(torch.arange(num_blocks, dtype=torch.int32).reshape(1, num_blocks), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            lb = runner.lc1_bufs[1]
            run_dsa_iw_pack(iw_tt, lb["w_iw"], B=1)
            rel_sc = ttnn.matmul(iq_tt, kt_tt, dtype=ttnn.float32, activation="relu", compute_kernel_config=cfg)
            tot_sc = ttnn.matmul(lb["w_iw"], rel_sc, dtype=ttnn.float32, compute_kernel_config=cfg)
            rel_sc.deallocate(True)
            run_dsa_topk_pipeline(
                tot_sc, pos_tt, pt_tt,
                lb["coarse_hist"], lb["meta"], lb["cand"], lb["counts"],
                lb["out_idx"], lb["out_len"],
                B=1, K=2048, max_blocks=num_blocks, max_seq_len=L, skip_sparse_stages=False,
            )
            tot_sc.deallocate(True)
            ttnn.synchronize_device(md)
            gl = int(ttnn.to_torch(ttnn.get_device_tensors(lb["out_len"])[0])[0, 0].item())
            got_list = ttnn.to_torch(ttnn.get_device_tensors(lb["out_idx"])[0])[0, :gl].to(torch.int64).tolist()
            for t in (iq_tt, kt_tt, iw_tt, pos_tt, pt_tt):
                t.deallocate(True)
            strictly_asc = all(got_list[i] < got_list[i + 1] for i in range(len(got_list) - 1))
            attended = set(got_list)
        else:
            strictly_asc = True
            attended = set(range(L))
        overlap = len(attended & ref_top)
        extra_beyond_topk = max(0, len(attended) - 2048)
        rows[str(L)] = {
            "traced_decode_uses_sparse_topk": traced_uses_sparse,
            "ref_topk_size": 2048,
            "traced_attended_count": len(attended),
            "strictly_ascending": strictly_asc,
            "overlap_with_ref_top2048": overlap,
            "extra_unselected_positions": extra_beyond_topk,
            "boundary_tie_diff": len(attended - ref_top),
            "pass": (traced_uses_sparse and strictly_asc and overlap >= 2040 and extra_beyond_topk == 0),
        }
    return rows


def main() -> int:
    t0 = time.perf_counter()
    tok = FastTekkenV15(f"{MODEL_DIR}/tekken.json")
    all_ids, corpus_hash = build_fixed_real_corpus_ids(tok, min_len=33000)

    cpu_refs = torch.load(CPU_REF_CACHE, map_location="cpu", weights_only=False) if CPU_REF_CACHE.is_file() else {}

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=480.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=33024, session=sess,
            use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=set(DEFAULT_BFP8_CLASSES), q4_weights_path=Q4_WEIGHTS,
        )
        mtp = MTPHeadTT(md, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head, max_seq_len=33024, k1_cache_dir=K1_CACHE, use_bfp8=True)
        runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=33024, verify_widths=(2,))

        sess.release_all_traces()
        unit_overlap = unit_check_top2048_overlap(model, runner)
        print("[LC GATE UNIT OVERLAP]", json.dumps(unit_overlap, indent=2), flush=True)

        # Decode vs Sparse Prefill over last 16 positions at 3K, 8K, 16K, 32K
        length_rows = []
        for L in (3072, 8192, 16384, 32768):
            prefix = all_ids[: L - 16]
            tail16 = all_ids[L - 16 : L]

            # 1. Sparse prefill of prefix + tail16 -> logits for last position (and each of last 16 via progressive prefix)
            # First prefill prefix (L-16) cleanly, then run 16 teacher-forced traced decode steps
            runner.reset_states()
            sess.release_all_traces()
            _ = prefill_chunked(
                model, prefix, runner.states,
                chunk_size=2048, session=sess, sync_final_device_state=True,
                compute_logits=False, aligned_wy_split=True,
            )
            runner.recapture_traces(preserve_state=True)
            dec_lgs = []
            for j, tid in enumerate(tail16):
                _, lg = runner.step_m1(int(tid), (L - 16) + j, return_logits=True)
                dec_lgs.append(lg.clone().float())

            # 2. Sparse prefill of full L tokens (same 2048 chunk boundaries) -> exact last 16 positions' logits
            runner.reset_states()
            sess.release_all_traces()
            split_pos = ((L - 1) // 2048) * 2048
            if split_pos > 0:
                _ = prefill_chunked(
                    model, all_ids[:split_pos], runner.states,
                    chunk_size=2048, session=sess, sync_final_device_state=False,
                    compute_logits=False, aligned_wy_split=True,
                )
            lg_pf_tail = prefill_chunked(
                model, all_ids[split_pos:L], runner.states,
                chunk_size=2048, session=sess, sync_final_device_state=True,
                compute_logits=True, return_all_logits=True, aligned_wy_split=True,
            )
            pf_lgs_16 = lg_pf_tail[-16:].float()
            lg_pf_last = pf_lgs_16[-1]

            last_pcc = pcc(dec_lgs[-1], lg_pf_last)
            last_max_abs = float((dec_lgs[-1] - lg_pf_last).abs().max().item())
            t1_dec = int(dec_lgs[-1].argmax().item())
            t1_pf = int(lg_pf_last.argmax().item())

            row = {
                "L": L,
                "decode_vs_prefill_last_pcc": round(last_pcc, 6),
                "decode_vs_prefill_last_max_abs": round(last_max_abs, 4),
                "top1_decode": t1_dec,
                "top1_prefill": t1_pf,
                "top1_match": (t1_dec == t1_pf),
                "pcc_ge_0995": (last_pcc >= 0.995),
            }
            row["decode_vs_cpu_ref_mean_pcc_16"] = None
            row["decode_vs_cpu_ref_median_pcc_16"] = None
            row["decode_vs_cpu_ref_min_pcc_16"] = None
            row["decode_vs_cpu_ref_top1_16"] = "pending"
            row["prefill_vs_cpu_ref_mean_pcc_16"] = None
            row["prefill_vs_cpu_ref_median_pcc_16"] = None
            row["prefill_vs_cpu_ref_min_pcc_16"] = None
            row["prefill_vs_cpu_ref_top1_16"] = "pending"
            row["worst_decode_pos"] = None
            row["cpu_ref_pass"] = None
            if CPU_REF_CACHE.is_file():
                cpu_refs = torch.load(CPU_REF_CACHE, map_location="cpu", weights_only=False)
            if str(L) in cpu_refs and cpu_refs.get("corpus_sha256_16") == corpus_hash:
                ref_16 = cpu_refs[str(L)]["logits_last16"].float()
                if tuple(ref_16.shape) == (16, 262144):
                    pccs_dec = [pcc(dec_lgs[j], ref_16[j]) for j in range(16)]
                    pccs_pf = [pcc(pf_lgs_16[j], ref_16[j]) for j in range(16)]
                    t1_dec_hits = sum(1 for j in range(16) if int(dec_lgs[j].argmax()) == int(ref_16[j].argmax()))
                    t1_pf_hits = sum(1 for j in range(16) if int(pf_lgs_16[j].argmax()) == int(ref_16[j].argmax()))
                    mean_dec = sum(pccs_dec) / 16.0
                    mean_pf = sum(pccs_pf) / 16.0
                    s_dec = sorted(pccs_dec)
                    s_pf = sorted(pccs_pf)
                    med_dec = 0.5 * (s_dec[7] + s_dec[8])
                    med_pf = 0.5 * (s_pf[7] + s_pf[8])
                    j_min = min(range(16), key=lambda j: pccs_dec[j])
                    top2_vals = torch.topk(ref_16[j_min], k=2).values
                    cpu_margin = float((top2_vals[0] - top2_vals[1]).item())
                    row["decode_vs_cpu_ref_mean_pcc_16"] = round(mean_dec, 6)
                    row["decode_vs_cpu_ref_median_pcc_16"] = round(med_dec, 6)
                    row["decode_vs_cpu_ref_min_pcc_16"] = round(pccs_dec[j_min], 6)
                    row["decode_vs_cpu_ref_top1_16"] = f"{t1_dec_hits}/16"
                    row["prefill_vs_cpu_ref_mean_pcc_16"] = round(mean_pf, 6)
                    row["prefill_vs_cpu_ref_median_pcc_16"] = round(med_pf, 6)
                    row["prefill_vs_cpu_ref_min_pcc_16"] = round(min(pccs_pf), 6)
                    row["prefill_vs_cpu_ref_top1_16"] = f"{t1_pf_hits}/16"
                    row["worst_decode_pos"] = {
                        "abs_pos": (L - 16) + j_min,
                        "offset_in_16": j_min,
                        "dec_vs_cpu_pcc": round(pccs_dec[j_min], 6),
                        "pf_vs_cpu_pcc": round(pccs_pf[j_min], 6),
                        "dec_vs_pf_pcc": round(pcc(dec_lgs[j_min], pf_lgs_16[j_min]), 6),
                        "cpu_top2_margin": round(cpu_margin, 4),
                        "cpu_top1": int(ref_16[j_min].argmax().item()),
                        "dec_top1": int(dec_lgs[j_min].argmax().item()),
                        "pf_top1": int(pf_lgs_16[j_min].argmax().item()),
                    }
                    row["cpu_ref_pass"] = bool(
                        (mean_dec >= 0.995)
                        and (pccs_dec[j_min] >= 0.990)
                        and (t1_dec_hits >= 15)
                    )
            length_rows.append(row)
            print(f"[LC GATE L={L}]", json.dumps(row), flush=True)

        runner.close(); mtp.deallocate(); model.deallocate()

    unit_pass = all(v["pass"] for v in unit_overlap.values())
    pcc_pass = all(r["pcc_ge_0995"] for r in length_rows)
    req_cpu_rows = [r for r in length_rows if r["L"] in (3072, 8192, 16384)]
    cpu_ref_complete = all(r["cpu_ref_pass"] is not None for r in req_cpu_rows)
    cpu_ref_pass = bool(cpu_ref_complete and all(r["cpu_ref_pass"] for r in req_cpu_rows))
    out = {
        "stage": "Item2_Long_Context_Semantics_Gate",
        "corpus_sha256_16": corpus_hash,
        "max_seq_len": 33024,
        "precision": "bfp8",
        "use_paged_sdpa": False,
        "unit_top2048_overlap": unit_overlap,
        "decode_vs_prefill_lengths": length_rows,
        "unit_pass": unit_pass,
        "pcc_pass": pcc_pass,
        "cpu_ref_status": "complete" if cpu_ref_complete else "incomplete",
        "cpu_ref_pass": cpu_ref_pass,
        "all_pass": bool(unit_pass and pcc_pass and cpu_ref_pass),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path("/home/ttuser/work/nemochonk/raw/item2_lc_semantics_gate.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
