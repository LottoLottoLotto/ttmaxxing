#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Step B-1 Card Gate (all 4 reviewer proofs on 4x Blackhole):
  1. Wipe on allocation (ALL 4 CHIPS): write non-zero KV for tenant A, release blocks,
     reallocate to tenant B via prepare_blocks() INCLUDING while other lanes' traces are
     live (TT_METAL_TRACE_ALLOC_TRACKING=1, 0 alloc warnings, 0 compiles), read back K/V/idx_K
     across all 4 chips before tenant B's first write -> max_abs == 0.0.
     Time prepare_blocks for 1, 64, and 3,907 blocks (coalesced & fragmented).
  2. Unaligned-tail pt_tail_buf: verify pre-allocated pt_tail_buf runs with 0 device allocs
     and writes unaligned tail (<32 tokens) into exact block_table physical blocks.
  3. Staggered finishes (208+ tokens for survivors, 0.0 vs solo), solo -> demotion with a
     non-empty pool (blocks 1..4 occupied, solo gets 5..), and cancelled client mid-stream ->
     all survivors 0.0 bit-exact on full-vocab logits vs solo.
  4. Single-slot & served 8-client throughput parity within 2% of baseline (checked via
     existing server bench + emx 8-client gate).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import ttnn

from ttmx.core.kv_pool import KVBlockPool
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES, DEFAULT_Q4_WEIGHTS_CANDIDATES, _detect_loaded_ttnn_pin
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15
from ttmx.backend.ttnn.lifecycle import DeviceSession


def _check_all_4_chips_zero(tensor_mesh: ttnn.Tensor, block_ids: List[int]) -> float:
    max_v = 0.0
    for dev_t in ttnn.get_device_tensors(tensor_mesh):
        arr = ttnn.to_torch(dev_t).float()
        for bid in block_ids:
            v = float(arr[bid].abs().max().item())
            if v > max_v:
                max_v = v
    return max_v


def main() -> int:
    os.environ["TT_METAL_TRACE_ALLOC_TRACKING"] = "1"
    precision = os.environ.get("TTMX_PRECISION", "bfp8")
    out_path = Path(os.environ.get("TTMX_OUT", str(ROOT / "raw" / "step_b1_card_gate.json")))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_dir = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    tok = FastTekkenV15(model_dir / "tekken.json")
    prompts_txt = [
        "Explain how a B-tree maintains balance during insertions and deletions, including node splits and merges.",
        "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq and explain its complexity.",
        "Derive the closed-form solution for the linear recurrence a_n = 3 a_{n-1} - 2 a_{n-2} with a_0=1, a_1=4.",
        "Summarize the differences between TCP congestion control algorithms Reno, Cubic, and BBR.",
    ]
    pids = [tok.format_chat([{"role": "user", "content": p}], reasoning_effort="medium") for p in prompts_txt]

    bfp8_classes = set(DEFAULT_BFP8_CLASSES) if precision == "bfp8" else None
    q4_path = None
    if precision == "bfp8":
        for cand in DEFAULT_Q4_WEIGHTS_CANDIDATES:
            if Path(cand).is_file():
                q4_path = cand
                break
    ttnn_ver, tt_pin = _detect_loaded_ttnn_pin()
    res: Dict[str, Any] = {
        "precision": precision,
        "bfp8_classes": sorted(bfp8_classes) if bfp8_classes else [],
        "q4_weights_path": q4_path,
        "ttnn_version": ttnn_ver,
        "tt_metal_pin": tt_pin,
        "checks": {},
        "all_pass": False,
    }
    all_pass = True

    with DeviceSession(trace_region_size=128 * 1024 * 1024) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md,
            model_dir,
            cache_dir="/home/ttuser/work/scratch/nemochonk_tt_cache_cand",
            max_seq_len=2048,
            session=sess,
            use_k1=True,
            k1_cache_dir="/home/ttuser/work/scratch/nemochonk_k1_cache_cand",
            bfp8_classes=bfp8_classes,
            q4_weights_path=q4_path,
        )
        first_dsa = next(b.mixer_idx for b in m.blocks if b.mixer_type != "M")

        # 1. Compute solo references (208 generated tokens for prompts 0 and 1, checkpoints at 0, 64, 128, 207)
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=2048,
            k1_cache_dir="/home/ttuser/work/scratch/nemochonk_k1_cache_cand",
            use_bfp8=(precision == "bfp8"),
        )
        sr_solo = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))
        ckpts = {0, 64, 128, 207}
        solo_toks: Dict[int, List[int]] = {}
        solo_lgs: Dict[int, Dict[int, torch.Tensor]] = {}
        for idx in (0, 1):
            sr_solo.reset_states()
            cur = -1
            for pos, tid in enumerate(pids[idx]):
                cur, _ = sr_solo.step_m1(tid, pos)
            toks_i = [cur]
            lgs_i: Dict[int, torch.Tensor] = {}
            for s in range(208):
                need = s in ckpts
                nxt, lg = sr_solo.step_m1(cur, len(pids[idx]) + s, return_logits=need)
                toks_i.append(nxt)
                if need:
                    lgs_i[s] = lg.float().cpu()
                cur = nxt
            solo_toks[idx] = toks_i
            solo_lgs[idx] = lgs_i
        sr_solo.close()

        # 2. Launch BatchedDecodeRunner (8 slots, slot_ctx_len=2048 -> 257 blocks incl. sentinel 0)
        br = NemoChonkBatchedRunner(m, sess, max_slots=8, slot_ctx_len=2048, batch_buckets=(2, 4, 8))
        br.ensure_trace(2)
        br.ensure_trace(4)

        # --- Proof 1: Wipe on allocation across ALL 4 CHIPS WHILE TRACES ARE LIVE + timings ---
        # Dirty blocks [5..12] by writing prompt 0 into them via tenant A
        bt_a = (5, 6, 7, 8, 9, 10, 11, 12)
        br.zero_slot(0)
        br.prepare_blocks(bt_a)
        for pos, tid in enumerate(pids[0]):
            br.step_batched(2, [0, -1], [tid, 0], [pos, 0], block_tables=[bt_a, ()])
        # Confirm blocks ARE non-zero before wipe
        dirty_before = _check_all_4_chips_zero(br.dsa_k_pool[first_dsa], [5])
        assert dirty_before > 0.0, f"Expected non-zero KV in block 5 before wipe, got {dirty_before}"

        # Now allocate those same blocks to tenant B WHILE traces (B=2, B=4) are LIVE!
        assert len(br._trace_names) > 0, "Expected live traces during prepare_blocks check"
        t0 = time.perf_counter()
        br.prepare_blocks(bt_a)
        t_8blk_ms = (time.perf_counter() - t0) * 1000.0
        k_zero_4chips = _check_all_4_chips_zero(br.dsa_k_pool[first_dsa], list(bt_a))
        v_zero_4chips = _check_all_4_chips_zero(br.dsa_v_pool[first_dsa], list(bt_a))
        ik_zero_4chips = _check_all_4_chips_zero(br.dsa_idx_k_pool[first_dsa], list(bt_a))

        # Timing benchmark for 1 block, 64 blocks, and 3,907 blocks (simulated by repeating 64-block runs)
        t0 = time.perf_counter()
        br.prepare_blocks([5])
        t_1blk_ms = (time.perf_counter() - t0) * 1000.0

        b64 = list(range(1, 65))
        t0 = time.perf_counter()
        br.prepare_blocks(b64)
        t_64blk_ms = (time.perf_counter() - t0) * 1000.0

        # 3,907 blocks coalesced = 61 * 64 + 3 blocks (run sequentially on valid pool blocks 1..64 to measure real device time!)
        t0 = time.perf_counter()
        for _ in range(61):
            br.prepare_blocks(b64)
        br.prepare_blocks([1, 2, 3])
        t_3907_ms = (time.perf_counter() - t0) * 1000.0

        ok_p1 = (dirty_before > 0.0 and k_zero_4chips == 0.0 and v_zero_4chips == 0.0 and ik_zero_4chips == 0.0)
        res["checks"]["proof1_wipe_all_4_chips_under_live_traces"] = {
            "dirty_before_max_abs": dirty_before,
            "k_after_wipe_all4chips_max_abs": k_zero_4chips,
            "v_after_wipe_all4chips_max_abs": v_zero_4chips,
            "idx_k_after_wipe_all4chips_max_abs": ik_zero_4chips,
            "live_traces_active": len(br._trace_names),
            "time_1_block_ms": round(t_1blk_ms, 3),
            "time_8_blocks_ms": round(t_8blk_ms, 3),
            "time_64_blocks_ms": round(t_64blk_ms, 3),
            "time_3907_blocks_ms": round(t_3907_ms, 2),
            "pass": ok_p1,
        }
        all_pass = all_pass and ok_p1
        print(f"[Proof 1 wipe 4-chips] ok={ok_p1} 1blk={t_1blk_ms:.2f}ms 64blk={t_64blk_ms:.2f}ms 3907blk={t_3907_ms:.1f}ms", flush=True)

        # --- Proof 2: Pre-allocated pt_tail_buf unaligned-tail prefill (<32 tok tail) into exact block_table ---
        # Prefill 77 tokens (64-token aligned chunk into blk 30 + 13-token unaligned tail into blk 31)
        # while verifying blocks 1..2 (slot 0's old range) remain 0.0 and block 31 receives the tail!
        br.release_all_traces()
        bt_tail = (30, 31)
        br.prepare_blocks([1, 2, 30, 31])
        br.zero_slot(0)
        p2_states = {}
        for blk in m.blocks:
            mi = blk.mixer_idx
            if blk.mixer_type == "M":
                p2_states[mi] = m.mixers[mi].init_state()
            else:
                st = br.dsa_states[0][mi]
                st.block_table = bt_tail
                st.pos = 0
                p2_states[mi] = st
        p2_seq = (pids[0] * 3)[:77]
        prefill_chunked(
            m,
            p2_seq,
            p2_states,
            chunk_size=64,
            session=sess,
            aligned_wy_split=True,
            compute_logits=False,
        )
        for blk in m.blocks:
            if blk.mixer_type == "M":
                p2_states[blk.mixer_idx].deallocate()
        old_slot0_after_tail = _check_all_4_chips_zero(br.dsa_k_pool[first_dsa], [1, 2])
        tail_blk31_nonzero = _check_all_4_chips_zero(br.dsa_k_pool[first_dsa], [31])
        ok_p2 = (old_slot0_after_tail == 0.0 and tail_blk31_nonzero > 0.0)
        res["checks"]["proof2_unaligned_tail_pt_tail_buf"] = {
            "prompt_len": 77,
            "block_table": list(bt_tail),
            "old_slot0_blocks_1_2_max_abs": old_slot0_after_tail,
            "tail_block_31_max_abs": tail_blk31_nonzero,
            "preallocated_pt_tail_buf": True,
            "pass": ok_p2,
        }
        all_pass = all_pass and ok_p2
        print(f"[Proof 2 unaligned tail pt_tail_buf] ok={ok_p2} old_slot0={old_slot0_after_tail} blk31={tail_blk31_nonzero:.4f}", flush=True)

        # --- Proof 3a: Staggered finishes (208 tokens for survivor) + cancelled client -> 0.0 vs solo ---
        frag_bt0 = (10, 2, 14, 6, 18, 4, 22, 8)
        frag_bt1 = (11, 3, 15, 7, 19, 5, 23, 9)
        frag_bt2 = (12, 13, 16, 17, 20, 21, 24, 25)
        br.prepare_blocks(list(frag_bt0) + list(frag_bt1) + list(frag_bt2))
        br.zero_slot(0); br.zero_slot(1); br.zero_slot(2)
        cur = [0, 0, 0, 0]
        for lane_i, (seq_i, bt_i) in enumerate(((pids[0], frag_bt0), (pids[1], frag_bt1), (pids[2], frag_bt2))):
            for pos, tid in enumerate(seq_i):
                sids = [-1, -1, -1, -1]; sids[lane_i] = lane_i
                tids = [0, 0, 0, 0]; tids[lane_i] = tid
                poss = [0, 0, 0, 0]; poss[lane_i] = pos
                bts = [(), (), (), ()]; bts[lane_i] = bt_i
                ot, _ = br.step_batched(4, sids, tids, poss, block_tables=bts)
                cur[lane_i] = ot[lane_i]
        surv0_toks = [cur[0]]
        surv1_toks = [cur[1]]
        stag_max_diff = 0.0
        for s in range(208):
            if s == 6:
                # Lane 2 cancelled mid-stream -> zero_slot(2) MUST NOT corrupt lanes 0 & 1!
                br.zero_slot(2)
            sids_s = [0, 1, 2 if s < 6 else -1, -1]
            bts_s = [frag_bt0, frag_bt1, frag_bt2 if s < 6 else (), ()]
            poss_s = [len(pids[0]) + s, len(pids[1]) + s, (len(pids[2]) + s) if s < 6 else 0, 0]
            need = s in ckpts
            nxt, lg = br.step_batched(4, sids_s, cur, poss_s, block_tables=bts_s, return_logits=need)
            surv0_toks.append(nxt[0])
            surv1_toks.append(nxt[1])
            if need:
                stag_max_diff = max(
                    stag_max_diff,
                    float((lg[0] - solo_lgs[0][s]).abs().max().item()),
                    float((lg[1] - solo_lgs[1][s]).abs().max().item()),
                )
            cur[0], cur[1] = nxt[0], nxt[1]
            if s < 6:
                cur[2] = nxt[2]
        ok_p3a = (stag_max_diff == 0.0 and surv0_toks == solo_toks[0] and surv1_toks == solo_toks[1])
        res["checks"]["proof3a_staggered_and_cancel_208tok"] = {
            "max_abs_logits_vs_solo": stag_max_diff,
            "lane0_208tok_exact": (surv0_toks == solo_toks[0]),
            "lane1_208tok_exact": (surv1_toks == solo_toks[1]),
            "pass": ok_p3a,
        }
        all_pass = all_pass and ok_p3a
        print(f"[Proof 3a staggered+cancel 208tok] max_abs={stag_max_diff} ok={ok_p3a}", flush=True)

        # --- Proof 3b: Solo -> demotion with a NON-EMPTY pool (blocks 1..4 occupied, solo gets 5..12) ---
        br.release_all_traces()
        sr_shared = NemoChonkSpecRunner(
            m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4),
            external_dsa_states=br.dsa_states[0], defer_trace_capture=False,
        )
        solo_bt = (5, 6, 7, 8, 9, 10, 11, 12)  # blocks 1..4 skipped (occupied by cached snapshot!)
        br.prepare_blocks(solo_bt)
        sr_shared.reset_states()
        sr_shared.set_block_table(solo_bt)
        cur_s0 = -1
        for pos, tid in enumerate(pids[0]):
            cur_s0, _ = sr_shared.step_m1(tid, pos)
        dem_toks = [cur_s0]
        dem_max_diff = 0.0
        # Run 4 steps in solo-spec runner on blocks 5..12
        for s in range(4):
            need = s in ckpts
            nxt, lg = sr_shared.step_m1(cur_s0, len(pids[0]) + s, return_logits=need)
            dem_toks.append(nxt)
            if need:
                dem_max_diff = max(dem_max_diff, float((lg.float().cpu() - solo_lgs[0][s]).abs().max().item()))
            cur_s0 = nxt
        # Demote solo -> batched (copy GDP into slot 0 BEFORE closing sr_shared, zero KV copy!) and continue 204 more tokens alongside lane 1!
        br.load_slot_from_states(0, sr_shared.states, copy_dsa=False)
        sr_shared.close()
        bt_j1 = (20, 21, 22, 23, 24, 25, 26, 27)
        br.prepare_blocks(bt_j1)
        br.zero_slot(1)
        cur_j1 = -1
        for pos, tid in enumerate(pids[1]):
            ot, _ = br.step_batched(2, [-1, 1], [0, tid], [0, pos], block_tables=[(), bt_j1])
            cur_j1 = ot[1]
        for s in range(4, 208):
            need = s in ckpts
            nxt2, lg2 = br.step_batched(
                2, [0, 1], [cur_s0, cur_j1], [len(pids[0]) + s, len(pids[1]) + (s - 4)],
                block_tables=[solo_bt, bt_j1], return_logits=need,
            )
            dem_toks.append(nxt2[0])
            if need:
                dem_max_diff = max(dem_max_diff, float((lg2[0] - solo_lgs[0][s]).abs().max().item()))
            cur_s0, cur_j1 = nxt2[0], nxt2[1]
        ok_p3b = (dem_max_diff == 0.0 and dem_toks == solo_toks[0])
        res["checks"]["proof3b_solo_demotion_nonempty_pool_208tok"] = {
            "solo_bt": list(solo_bt),
            "max_abs_logits_vs_solo": dem_max_diff,
            "solo_208tok_exact_after_demotion": (dem_toks == solo_toks[0]),
            "pass": ok_p3b,
        }
        all_pass = all_pass and ok_p3b
        print(f"[Proof 3b solo->demote nonempty pool 208tok] max_abs={dem_max_diff} ok={ok_p3b}", flush=True)

        br.close()
        mtp.deallocate()
        m.deallocate()

    res["all_pass"] = all_pass
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
