#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage S3 (4-chip real NemoChonk-Nano-95B, 180s deadline): Traced B=4 decode under real C=2048 prefill.

Proves on real 4-chip NemoChonk weights (BFP8+GPTQ default):
  1. `NemoChonkBatchedRunner` captures `m3a_batched_B4_K2048` inside `TraceScratchArena`
     with all REAL `ttnn.graph` DRAM scratch ranges inside the arena on all 4 chips.
  2. Real `prefill_chunked` (C=2048 on slot 4) runs with `m3a_batched_B4_K2048` LIVE,
     producing a MECHANICAL allocator dump (`extract_live_at_end` + `get_memory_view(DRAM/L1)`)
     on all 4 chips at the yield point AND verifying every named live tensor (`streams`, `k3_bufs`,
     `k1_prefill_bufs`, `masks`, `states`) + mechanical dump is disjoint from real trace scratch,
     with 0 B L1 live delta and 0 program-cache growth.
  3. Exactness: max_abs_diff == 0.0 on BOTH slot-4 prefill logits AND all 4 active decoders'
     full-vocab FP32 logits across all interleaved yield steps vs non-interleaved references.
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
from ttmx.backend.ttnn.trace_arena import (
    extract_live_at_end,
    get_l1_allocated_per_bank,
)
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    signal.alarm(180)
    t0 = time.perf_counter()
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    stock_cache = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache_cand")
    k1_cache = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache_cand")
    out_path = ROOT / "raw" / "b7_s3_real_4chip_arena.json"

    with DeviceSession(trace_region_size=512 * 1024 * 1024, deadline_s=170.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md,
            model_dir=model_dir,
            stock_cache_dir=stock_cache,
            k1_cache_dir=k1_cache,
            precision="bfp8",
        )
        runner = NemoChonkBatchedRunner(
            model,
            sess,
            max_slots=8,
            slot_ctx_len=4096,
            batch_buckets=(4,),
            use_trace_arena=True,
        )
        # Allocate contiguous block tables for slots 0..4 (each 64 blocks = 4096 tokens)
        bts: Dict[int, List[int]] = {s: list(range(1 + s * 64, 1 + (s + 1) * 64)) for s in range(5)}
        for s in range(5):
            runner.prepare_blocks(bts[s])

        # 1. Warmup C=2048 prefill BEFORE any live trace stays active (zero serve-time compiles!)
        runner.release_all_traces()
        pf_prompt = [(100 + (i * 37) % 5000) for i in range(2048)]
        st_pf: Dict[int, object] = {}
        for blk in model.blocks:
            mi = blk.mixer_idx
            if blk.mixer_type == "M":
                st_pf[mi] = model.mixers[mi].init_state()
            else:
                runner.dsa_states[4][mi].block_table = tuple(bts[4])
                st_pf[mi] = runner.dsa_states[4][mi]
        ref_pf_lg = prefill_chunked(
            model, pf_prompt, st_pf, chunk_size=2048, session=sess,
            sync_final_device_state=True, compute_logits=True,
            aligned_wy_split=True, pad_to_prepared_ladder=True,
        ).float().clone()
        ttnn.synchronize_device(md)

        # 2. Capture B=4 decode trace inside TraceScratchArena + record reference decode logits for 4 slots
        runner.ensure_trace(4, 2048)
        pc_after_capture = int(md.num_program_cache_entries())
        arena_entry = runner._trace_arena.entries["m3a_batched_B4_K2048"]

        def _seed_decoders() -> Tuple[List[int], List[int]]:
            for s in range(4):
                runner.zero_slot(s)
                runner.prepare_blocks(bts[s][:2])
            toks = [11, 22, 33, 44]
            poss = [0, 0, 0, 0]
            for step in range(4):
                out_t, _ = runner.step_batched(
                    4, [0, 1, 2, 3], toks, poss,
                    block_tables=[bts[s] for s in range(4)],
                    return_logits=False, skip_trace=False, allow_capture=False,
                )
                toks = out_t
                poss = [p + 1 for p in poss]
            return toks, poss

        # Reference non-interleaved decode steps (8 steps)
        toks_ref, poss_ref = _seed_decoders()
        ref_dec_logits: List[torch.Tensor] = []
        for _ in range(8):
            out_t, lg = runner.step_batched(
                4, [0, 1, 2, 3], toks_ref, poss_ref,
                block_tables=[bts[s] for s in range(4)],
                return_logits=True, skip_trace=False, allow_capture=False,
            )
            ref_dec_logits.append(lg.float().clone())
            toks_ref = out_t
            poss_ref = [p + 1 for p in poss_ref]

        # 3. Interleaved run: reset slot 4 + decoders, keep B=4 trace LIVE, run C=2048 prefill with yields!
        toks_live, poss_live = _seed_decoders()
        runner.zero_slot(4)
        runner.prepare_blocks(bts[4])
        for blk in model.blocks:
            mi = blk.mixer_idx
            if blk.mixer_type == "M":
                st_pf[mi].S.deallocate(True)
                st_pf[mi].conv_packed.deallocate(True)
                st_pf[mi] = model.mixers[mi].init_state()
            else:
                runner.dsa_states[4][mi].cur_len = 0
                runner.dsa_states[4][mi].block_table = tuple(bts[4])
                st_pf[mi] = runner.dsa_states[4][mi]
        ttnn.synchronize_device(md)
        baseline_l1 = get_l1_allocated_per_bank(md)

        yield_records: List[Dict[str, Any]] = []
        live_dec_logits: List[torch.Tensor] = []
        graph_captured_first_yield = [False]

        def _on_yield(live_tensors_named: List[Tuple[str, Any]]) -> None:
            if not graph_captured_first_yield[0]:
                g_nodes = ttnn.graph.end_graph_capture()
                graph_captured_first_yield[0] = True
                mech_dram, mech_l1 = extract_live_at_end(g_nodes)
                runner._trace_arena.assert_live_ranges_disjoint(
                    "m3a_batched_B4_K2048", mech_dram, label="s3_mechanical_4chip_dump"
                )
            else:
                mech_dram, mech_l1 = [], []

            runner.assert_yield_safe(4, 2048, live_tensors_named, baseline_l1)
            cur_l1 = get_l1_allocated_per_bank(md)
            out_t, lg = runner.step_batched(
                4, [0, 1, 2, 3], toks_live, poss_live,
                block_tables=[bts[s] for s in range(4)],
                return_logits=True, skip_trace=False, allow_capture=False,
            )
            assert runner.last_step_traced is True, "Yield decode step fell back to untraced!"
            if len(live_dec_logits) < len(ref_dec_logits):
                live_dec_logits.append(lg.float().clone())
            toks_live[:] = out_t
            poss_live[:] = [p + 1 for p in poss_live]
            yield_records.append({
                "yield_idx": len(yield_records),
                "named_live_count": len(live_tensors_named),
                "named_live_names": [n for n, _ in live_tensors_named][:20],
                "l1_delta_per_bank": cur_l1 - baseline_l1,
                "mech_dump_dram_count": len(mech_dram),
                "mech_dump_l1_count": len(mech_l1),
            })

        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        try:
            interleaved_pf_lg = prefill_chunked(
                model, pf_prompt, st_pf, chunk_size=2048, session=sess,
                sync_final_device_state=True, compute_logits=True,
                aligned_wy_split=True, pad_to_prepared_ladder=True,
                block_yield_cb=_on_yield,
                block_yield_budget_s=0.045,
            ).float().clone()
        finally:
            if not graph_captured_first_yield[0]:
                ttnn.graph.end_graph_capture()

        pc_after_interleaved = int(md.num_program_cache_entries())
        pf_max_abs = float((interleaved_pf_lg - ref_pf_lg).abs().max().item())
        dec_diffs = [
            float((live_dec_logits[i] - ref_dec_logits[i]).abs().max().item())
            for i in range(len(live_dec_logits))
        ]
        dec_max_abs = max(dec_diffs) if dec_diffs else -1.0
        max_l1_delta = max((r["l1_delta_per_bank"] for r in yield_records), default=-1)

        report = {
            "stage": "S3_real_4chip_arena",
            "git_commit": _git_head(),
            "wall_s": round(time.perf_counter() - t0, 2),
            "arena_ranges_per_chip": arena_entry.arena_ranges_per_chip,
            "recorded_dram_scratch_count": len(arena_entry.dram_scratch_ranges),
            "recorded_l1_scratch_count": len(arena_entry.l1_scratch_ranges),
            "yields_executed": len(yield_records),
            "prog_cache_after_capture": pc_after_capture,
            "prog_cache_after_interleaved": pc_after_interleaved,
            "prog_cache_growth": pc_after_interleaved - pc_after_capture,
            "max_l1_delta_per_bank": max_l1_delta,
            "prefill_logits_max_abs_diff": pf_max_abs,
            "decode_steps_checked": len(dec_diffs),
            "decode_logits_max_abs_diff": dec_max_abs,
            "first_yield_summary": yield_records[0] if yield_records else None,
            "all_pass": (
                len(yield_records) >= 4
                and (pc_after_interleaved - pc_after_capture) == 0
                and max_l1_delta == 0
                and pf_max_abs == 0.0
                and dec_max_abs == 0.0
            ),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)

        for blk in model.blocks:
            if blk.mixer_type == "M":
                st_pf[blk.mixer_idx].S.deallocate(True)
                st_pf[blk.mixer_idx].conv_packed.deallocate(True)
        runner.close()
        model.deallocate()
        return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
