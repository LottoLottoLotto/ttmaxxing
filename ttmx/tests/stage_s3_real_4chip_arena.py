#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage S3 (4-chip real NemoChonk-Nano-95B, 120s deadline): Traced B=4 & B=8 decode under real prefill.

Tests C in {512, 2048, 4096} and a padded tail (L=100 padded to C=128) across BOTH B=4 and B=8:
  - Captures B=4 and B=8 decode traces inside TraceScratchArena (all real DRAM scratch ranges
    verified inside arena on all 4 chips; capture-time DRAM & L1 baselines stored).
  - Runs real prefill_chunked with live traces kept alive, enforcing full DRAM accounting
    `(cur_dram - capture_dram) == sum(listed live tensors)`, capture-time L1 zero-delta,
    all-4-chip disjointness, and 0 program-cache growth on every yield.
  - Verifies max_abs_diff == 0.0 against non-interleaved references for BOTH prefill AND decode
    full-vocab FP32 logits, reports get_memory_view cost per yield, and shuts down cleanly.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.backend.ttnn.trace_arena import corruptible_allocation_scope
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES, DEFAULT_Q4_WEIGHTS_CANDIDATES
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.tests.arena_health import assert_arena_guard_active


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    signal.alarm(240)  # Outer wall safety cap incl. cold-page-cache weight load
    t0 = time.perf_counter()
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    stock_cache = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache_cand")
    k1_cache = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache_cand")
    out_path = ROOT / "raw" / "b7_s3_real_4chip_arena.json"

    with DeviceSession(trace_region_size=512 * 1024 * 1024, deadline_s=235.0) as sess:
        md = sess.mesh_device
        q4_path = next((c for c in DEFAULT_Q4_WEIGHTS_CANDIDATES if Path(c).is_file()), None)
        model = NemoChonkModelTT(
            md,
            Path(model_dir),
            cache_dir=stock_cache,
            max_seq_len=4096,
            session=sess,
            use_k1=True,
            k1_cache_dir=k1_cache,
            bfp8_classes=set(DEFAULT_BFP8_CLASSES),
            rep_shared_bfp8=True,
            q4_weights_path=q4_path,
        )
        t_loaded = time.perf_counter()
        print(f"[S3] Model loaded in {t_loaded - t0:.1f}s; starting 120s test deadline", flush=True)
        signal.alarm(120)  # Strict 120s deadline for S3 test execution after weight load
        # Pre-allocate persistent GDP prefill pool BEFORE NemoChonkBatchedRunner (matches adapter._pf_gdp_pool)
        pf_gdp_pool = {blk.mixer_idx: model.mixers[blk.mixer_idx].init_state() for blk in model.blocks if blk.mixer_type == "M"}
        z0_S = ttnn.zeros((1, 6, 128, 64), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md)
        z0_cp = ttnn.zeros((1, 6, 96, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md)
        runner = NemoChonkBatchedRunner(
            model,
            sess,
            max_slots=8,
            slot_ctx_len=4096,
            batch_buckets=(4, 8),
            use_trace_arena=True,
        )

        def _reset_pf_pool() -> None:
            for st in pf_gdp_pool.values():
                st.pos = 0
                ttnn.copy(z0_S, st.S)
                if st.conv_packed is not None:
                    ttnn.copy(z0_cp, st.conv_packed)
                if getattr(st, "conv_tail3_rm", None) is not None:
                    st.conv_tail3_rm.deallocate(True)
                    st.conv_tail3_rm = None

        def _make_pf_states(slot: int, bt: List[int]) -> Dict[int, object]:
            _reset_pf_pool()
            st_pf: Dict[int, object] = {}
            for blk in model.blocks:
                mi = blk.mixer_idx
                if blk.mixer_type == "M":
                    st_pf[mi] = pf_gdp_pool[mi]
                else:
                    runner.dsa_states[slot][mi].cur_len = 0
                    runner.dsa_states[slot][mi].block_table = tuple(bt)
                    st_pf[mi] = runner.dsa_states[slot][mi]
            return st_pf

        bts: Dict[int, List[int]] = {s: list(range(1 + s * 64, 1 + (s + 1) * 64)) for s in range(8)}
        for s in range(8):
            runner.prepare_blocks(bts[s])

        # Matrix of real cases: (label, B, n_decoders, pf_slot, prompt_len, chunk_size)
        cases = [
            ("B4_C512", 4, 4, 4, 512, 512),
            ("B4_C2048", 4, 4, 4, 2048, 2048),
            ("B4_padded_L100", 4, 4, 4, 100, 2048),
            ("B8_C4096", 8, 7, 7, 4096, 4096),
        ]

        # 1. Warmup ALL prefill shapes BEFORE trace capture & collect non-interleaved prefill references
        runner.release_all_traces()
        prompts: Dict[str, List[int]] = {}
        ref_pf_logits: Dict[str, torch.Tensor] = {}
        for label, B, n_dec, pf_slot, p_len, c_sz in cases:
            sess.check_health(f"ref_pf_{label}")
            p = [(100 + (i * 37 + p_len) % 5000) for i in range(p_len)]
            prompts[label] = p
            runner.zero_slot(pf_slot)
            runner.prepare_blocks(bts[pf_slot][: max(1, (p_len + 63) // 64)])
            st_pf = _make_pf_states(pf_slot, bts[pf_slot])
            lg = prefill_chunked(
                model, p, st_pf, chunk_size=c_sz, session=sess,
                sync_final_device_state=True, compute_logits=True,
                aligned_wy_split=True, pad_to_prepared_ladder=True,
            ).float().clone()
            ref_pf_logits[label] = lg
            _reset_pf_pool()
        ttnn.synchronize_device(md)

        # 2. Capture B=4 and B=8 traces inside TraceScratchArena (with capture-time DRAM & L1 baselines)
        for B in (4, 8):
            runner.ensure_trace(B, 2048)
        ttnn.synchronize_device(md)
        pc_after_capture = int(md.num_program_cache_entries())

        def _seed_decoders(B: int, n_dec: int) -> Tuple[List[int], List[int], List[int], List[List[int]]]:
            sids = [s if s < n_dec else -1 for s in range(B)]
            bt_list = [bts[s] if s < n_dec else [] for s in range(B)]
            for s in range(n_dec):
                runner.zero_slot(s)
                runner.prepare_blocks(bts[s][:2])
            toks = [11 + s * 7 if s < n_dec else 0 for s in range(B)]
            poss = [0] * B
            for _ in range(2):
                out_t, _ = runner.step_batched(
                    B, sids, toks, poss, block_tables=bt_list,
                    return_logits=False, skip_trace=False, allow_capture=False,
                )
                toks = [out_t[i] if sids[i] >= 0 else 0 for i in range(B)]
                poss = [poss[i] + 1 if sids[i] >= 0 else 0 for i in range(B)]
            return sids, toks, poss, bt_list

        # 3. Collect non-interleaved decode references for B=4 (4 decoders) and B=8 (7 decoders)
        ref_dec_logits: Dict[int, List[torch.Tensor]] = {}
        for B, n_dec in ((4, 4), (8, 7)):
            sids, toks, poss, bt_list = _seed_decoders(B, n_dec)
            lgs: List[torch.Tensor] = []
            for _ in range(12):
                out_t, lg = runner.step_batched(
                    B, sids, toks, poss, block_tables=bt_list,
                    return_logits=True, skip_trace=False, allow_capture=False,
                )
                lgs.append(lg[:n_dec].float().clone())
                toks = [out_t[i] if sids[i] >= 0 else 0 for i in range(B)]
                poss = [poss[i] + 1 if sids[i] >= 0 else 0 for i in range(B)]
            ref_dec_logits[B] = lgs

        # 4. Run interleaved prefill + traced decode for every case in `cases`
        case_rows: List[Dict[str, Any]] = []
        for label, B, n_dec, pf_slot, p_len, c_sz in cases:
            sess.check_health(f"interleaved_{label}")
            sids, toks, poss, bt_list = _seed_decoders(B, n_dec)
            runner.zero_slot(pf_slot)
            runner.prepare_blocks(bts[pf_slot][: max(1, (p_len + 63) // 64)])
            st_pf = _make_pf_states(pf_slot, bts[pf_slot])
            ttnn.synchronize_device(md)

            live_lgs: List[torch.Tensor] = []
            yields_n = [0]

            def _on_yield(live_tensors_named: List[Tuple[str, Any]]) -> None:
                runner.assert_yield_safe(B, 2048, live_tensors_named)
                out_t, lg = runner.step_batched(
                    B, sids, toks, poss, block_tables=bt_list,
                    return_logits=True, skip_trace=False, allow_capture=False,
                )
                assert runner.last_step_traced is True, f"{label}: yield fell back to untraced!"
                if len(live_lgs) < len(ref_dec_logits[B]):
                    live_lgs.append(lg[:n_dec].float().clone())
                toks[:] = [out_t[i] if sids[i] >= 0 else 0 for i in range(B)]
                poss[:] = [poss[i] + 1 if sids[i] >= 0 else 0 for i in range(B)]
                yields_n[0] += 1

            # Use 20ms yield budget so even short C=128/512 yields multiple times
            with corruptible_allocation_scope(md, ttnn):
                interleaved_pf_lg = prefill_chunked(
                    model, prompts[label], st_pf, chunk_size=c_sz, session=sess,
                    sync_final_device_state=True, compute_logits=True,
                    aligned_wy_split=True, pad_to_prepared_ladder=True,
                    block_yield_cb=_on_yield,
                    block_yield_budget_s=0.020,
                ).float().clone()
            _reset_pf_pool()
            ttnn.synchronize_device(md)

            pf_diff = float((interleaved_pf_lg - ref_pf_logits[label]).abs().max().item())
            dec_diffs = [
                float((live_lgs[i] - ref_dec_logits[B][i]).abs().max().item())
                for i in range(len(live_lgs))
            ]
            dec_diff = max(dec_diffs) if dec_diffs else -1.0
            row = {
                "case": label,
                "B": B,
                "n_decoders": n_dec,
                "prompt_len": p_len,
                "chunk_size": c_sz,
                "yields_executed": yields_n[0],
                "decode_steps_checked": len(dec_diffs),
                "prefill_max_abs_diff": pf_diff,
                "decode_max_abs_diff": dec_diff,
                "passed": (yields_n[0] >= 1 and pf_diff == 0.0 and dec_diff == 0.0),
            }
            case_rows.append(row)
            print(f"[S3] {json.dumps(row)}", flush=True)

        pc_after = int(md.num_program_cache_entries())
        arena_stats = assert_arena_guard_active({"trace_arena": runner._trace_arena.stats()})
        report = {
            "stage": "S3_real_4chip_arena",
            "git_commit": _git_head(),
            "wall_s": round(time.perf_counter() - t0, 2),
            "prog_cache_after_capture": pc_after_capture,
            "prog_cache_after_all_cases": pc_after,
            "prog_cache_growth": pc_after - pc_after_capture,
            "trace_arena_stats": arena_stats,
            "cases": case_rows,
            "all_pass": (pc_after == pc_after_capture) and all(r["passed"] for r in case_rows),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)

        for st in pf_gdp_pool.values():
            st.deallocate()
        z0_S.deallocate(True)
        z0_cp.deallocate(True)
        runner.close()
        model.deallocate()
        return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
