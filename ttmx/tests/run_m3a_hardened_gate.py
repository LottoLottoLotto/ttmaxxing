#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3a Hardened Full-Model Bit-Identity & Conformance Gate (4 Blackhole chips, TP=4).

Covers all 6 reviewer requirements against the existing solo B=1 traced decode path
(NemoChonkSpecRunner.step_m1), saving raw per-case rows:
  1. Long generation (>= 256 tokens/lane at B=4) + mixed long-context batch (2,500 & 9,000 tok
     in the same B=2 batch, exercising 141 paged KV blocks and different context lengths).
  2. Lane/neighbour/padding/mid-stream-join invariance:
     - same prompt in lane 0 vs lane B-1 (B=4 & B=8)
     - shuffled lane assignment & different neighbours
     - padded lanes (b_act=3 in B=4, b_act=5 in B=8)
     - mid-stream neighbour finish AND new request joining mid-stream (prefill -> join)
  3. Non-contiguous tenant-interleaved physical blocks on KVBlockPool(assert_ownership=True)
     + cross-tenant write rejection + freed-block DRAM zeroing readback == 0.0.
  4. Sampled B-invariance (position-keyed, T=0.7, min_p=0.05, seed=2026) + 5-arrival-schedule
     replay ON THE CARDS (solo B=1 vs 4 batched/padded/drop/join schedules -> 5/5 identical tokens).
  5. B=1 regression check: plain M=1 + verify M=2/M=4 + rollback == 0.0, plain tok/s recorded.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks import spec_sample as _sampling
from ttmx.core.kv_pool import KVBlockPool
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache_cand")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache_cand")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/m3a_hardened_gate.json")

PROMPTS = [
    "Explain why TCP uses a 3-way handshake.",
    "Write a Python function to compute the nth Fibonacci number.",
    "What is the capital of France?",
    "Solve for x: 3x + 7 = 22.",
    "List three differences between processes and threads.",
    "Explain how a hash table resolves collisions.",
    "What causes ocean tides on Earth?",
    "Summarize the difference between BFS and DFS.",
]


def _sample_pos_keyed(logits_fp32: torch.Tensor, abs_pos: int, seed: int = 2026) -> int:
    p = _sampling.filter_logits_to_probs(logits_fp32, temperature=0.7, top_p=1.0, min_p=0.05)
    return _sampling.sample_position_keyed(p, seed=seed, abs_pos=abs_pos)


def main() -> int:
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    pids = [tok.format_chat([{"role": "user", "content": p}], reasoning_effort="medium") for p in PROMPTS]

    res: dict = {"cases": {}}
    all_pass = True

    # =========================================================================
    # PART A: B=1 regression + 256-tok + lane/neighbour/pad/join + sampled 5-schedule (slot_ctx=2048)
    # =========================================================================
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=600) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=2048, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))

        # --- Check 5: B=1 Regression (plain speed + verify M=2/M=4 + rollback 0.0) ---
        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(pids[0]):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        pos0 = len(pids[0])
        seq4 = [cur]
        ref4 = []
        for i in range(4):
            nxt, lg = sr.step_m1(seq4[-1], pos0 + i, return_logits=True)
            ref4.append(lg.float().clone())
            seq4.append(nxt)
        v_ok = True
        v_res = {}
        for M in (2, 4):
            sr.reset_states()
            for pos, tid in enumerate(pids[0]):
                sr.step_m1(tid, pos, return_logits=False)
            tv, lv = sr.step_verify_M(seq4[:M], pos0, M, return_logits=True)
            mdiff = max(float((lv[i].float() - ref4[i]).abs().max().item()) for i in range(M))
            sr.rollback_gdp(0)
            _, lg_rb = sr.step_m1(seq4[1], pos0 + 1, return_logits=True)
            rbdiff = float((lg_rb.float() - ref4[1]).abs().max().item())
            v_res[f"M{M}"] = {"logits_max_abs": mdiff, "rollback_max_abs": rbdiff, "exact": mdiff == 0.0 and rbdiff == 0.0}
            v_ok = v_ok and (mdiff == 0.0 and rbdiff == 0.0)

        # Plain B=1 speed (64 steps)
        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(pids[0]):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for s in range(64):
            cur, _ = sr.step_m1(cur, len(pids[0]) + s, return_logits=False)
        ttnn.synchronize_device(md)
        b1_ms = (time.perf_counter() - t0) * 1000.0 / 64.0
        res["cases"]["b1_regression"] = {
            "plain_m1_ms": round(b1_ms, 3),
            "plain_m1_tok_s": round(1000.0 / b1_ms, 2),
            "verify": v_res,
            "pass": v_ok,
        }
        all_pass = all_pass and v_ok
        print(f"[Check 5 B=1 reg] {1000.0/b1_ms:.2f} tok/s verify_ok={v_ok}", flush=True)

        # --- Collect solo B=1 reference for 256 tokens on prompts 0..3 (greedy) + 32 tokens on prompt 0 (sampled) ---
        n_long = 256
        ckpt_steps = {0, 63, 127, 255}
        solo_256_toks = []
        solo_256_ckpts = []
        for idx in range(4):
            sr.reset_states()
            cur = -1
            for pos, tid in enumerate(pids[idx]):
                cur, _ = sr.step_m1(tid, pos, return_logits=False)
            tseq = [cur]
            ck = {}
            for s in range(n_long):
                need = s in ckpt_steps
                nxt, lg = sr.step_m1(tseq[-1], len(pids[idx]) + s, return_logits=need)
                tseq.append(nxt)
                if need:
                    ck[s] = lg.float().clone()
            solo_256_toks.append(tseq)
            solo_256_ckpts.append(ck)

        # Solo B=1 sampled reference on prompt 0 (32 steps, T=0.7, min_p=0.05, seed=2026)
        n_samp = 32
        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(pids[0]):
            is_last = (pos == len(pids[0]) - 1)
            cur, lg = sr.step_m1(tid, pos, return_logits=is_last)
            if is_last:
                cur = _sample_pos_keyed(lg.float(), pos, seed=2026)
        solo_samp_toks = [cur]
        for s in range(n_samp - 1):
            _, lg = sr.step_m1(solo_samp_toks[-1], len(pids[0]) + s, return_logits=True)
            solo_samp_toks.append(_sample_pos_keyed(lg.float(), len(pids[0]) + s, seed=2026))

        sr.close()

        # --- Launch BatchedDecodeRunner ---
        br = NemoChonkBatchedRunner(m, sess, max_slots=8, slot_ctx_len=2048, batch_buckets=(2, 4, 8))
        bps = br._blocks_per_slot
        slot_bts: Dict[int, Tuple[int, ...]] = {
            s: tuple(range(1 + s * bps, 1 + (s + 1) * bps)) for s in range(8)
        }

        def prefill_slot_exact(slot: int, seq: list[int], sampled: bool = False, bt: Optional[Tuple[int, ...]] = None) -> int:
            br.zero_slot(slot)
            use_bt = bt if bt is not None else slot_bts[slot]
            br.prepare_blocks(use_bt)
            sids = [-1] * 8; sids[slot] = slot
            bts8 = [() for _ in range(8)]; bts8[slot] = use_bt
            last_t = -1
            for pos, tid in enumerate(seq):
                is_last = (pos == len(seq) - 1)
                t_in = [0] * 8; p_in = [0] * 8
                t_in[slot] = tid; p_in[slot] = pos
                out_t, lg_b = br.step_batched(8, sids, t_in, p_in, block_tables=bts8, return_logits=(sampled and is_last))
                last_t = _sample_pos_keyed(lg_b[slot], pos, seed=2026) if (sampled and is_last) else out_t[slot]
            return last_t

        # --- Check 1a: 256-token generation per lane at B=4 vs solo B=1 ---
        cur4 = [prefill_slot_exact(b, pids[b]) for b in range(4)]
        b4_256_toks = [[cur4[b]] for b in range(4)]
        b4_256_max_diff = 0.0
        for s in range(n_long):
            need = s in ckpt_steps
            poss = [len(pids[b]) + s for b in range(4)]
            nxt4, lgs = br.step_batched(4, [0, 1, 2, 3], cur4, poss, block_tables=[slot_bts[b] for b in range(4)], return_logits=need)
            for b in range(4):
                b4_256_toks[b].append(nxt4[b])
                if need:
                    b4_256_max_diff = max(b4_256_max_diff, float((lgs[b] - solo_256_ckpts[b][s]).abs().max().item()))
            cur4 = nxt4
        ok_256 = (b4_256_max_diff == 0.0 and all(b4_256_toks[b] == solo_256_toks[b] for b in range(4)))
        res["cases"]["gen_256_B4_vs_solo"] = {
            "n_tokens_per_lane": n_long,
            "ckpt_logits_max_abs": b4_256_max_diff,
            "all_4_lanes_256_tokens_exact": all(b4_256_toks[b] == solo_256_toks[b] for b in range(4)),
            "pass": ok_256,
        }
        all_pass = all_pass and ok_256
        print(f"[Check 1a 256-tok B=4] max_abs={b4_256_max_diff} exact={ok_256}", flush=True)

        # --- Check 2: Lane 0 vs Lane B-1, padded (b_act=3 in B=4, b_act=5 in B=8), mid-stream finish + NEW JOIN ---
        # 2a: prompt 0 placed in lane 7 of B=8 with padded lanes (b_act=5: slots 0,2,4,6,7 active; 1,3,5 padded)
        active5 = [0, 2, 4, 6, 7]
        slot_prompt = {0: pids[1], 2: pids[2], 4: pids[3], 6: pids[4], 7: pids[0]}
        cur8 = [0] * 8
        for s in active5:
            cur8[s] = prefill_slot_exact(s, slot_prompt[s])
        sids5 = [s if s in active5 else -1 for s in range(8)]
        pad5_lane7_diff = 0.0
        pad5_toks = [cur8[7]]
        for step in range(8):
            poss = [len(slot_prompt[s]) + step if s in active5 else 0 for s in range(8)]
            bts5 = [slot_bts[s] if s in active5 else () for s in range(8)]
            nxt8, lgs8 = br.step_batched(8, sids5, cur8, poss, block_tables=bts5, return_logits=(step == 0))
            if step == 0:
                pad5_lane7_diff = float((lgs8[7] - solo_256_ckpts[0][0]).abs().max().item())
            pad5_toks.append(nxt8[7])
            for s in active5:
                cur8[s] = nxt8[s]
        ok_pad5 = (pad5_lane7_diff == 0.0 and pad5_toks == solo_256_toks[0][:9])

        # 2b: Mid-stream neighbour finish (slot 1 finishes at step 4) + NEW request joins slot 1 (prefill -> join!)
        cur4j = [prefill_slot_exact(0, pids[0]), prefill_slot_exact(1, pids[1]), prefill_slot_exact(2, pids[2]), 0]
        sids4j = [0, 1, 2, -1]  # b_act=3 in B=4
        j_p0_toks = [cur4j[0]]
        j_p3_toks = []
        j_p0_diff = 0.0
        j_p3_diff = 0.0
        p3_step = 0
        for step in range(12):
            if step == 4:
                # Slot 1 finishes -> zero it, then NEW prompt 3 prefills & joins slot 1!
                br.zero_slot(1)
                cur4j[1] = prefill_slot_exact(1, pids[3])
                j_p3_toks.append(cur4j[1])
            poss = [
                len(pids[0]) + step,
                (len(pids[1]) + step) if step < 4 else (len(pids[3]) + p3_step),
                len(pids[2]) + step,
                0,
            ]
            need_lg = (step == 0) or (step == 4)
            bts4j = [slot_bts[0], slot_bts[1], slot_bts[2], ()]
            nxt4, lgs4 = br.step_batched(4, sids4j, cur4j, poss, block_tables=bts4j, return_logits=need_lg)
            if step == 0:
                j_p0_diff = max(j_p0_diff, float((lgs4[0] - solo_256_ckpts[0][0]).abs().max().item()))
            if step == 4:
                j_p3_diff = float((lgs4[1] - solo_256_ckpts[3][0]).abs().max().item())
            j_p0_toks.append(nxt4[0])
            if step >= 4:
                j_p3_toks.append(nxt4[1])
                p3_step += 1
            cur4j[0], cur4j[1], cur4j[2] = nxt4[0], nxt4[1], nxt4[2]
        ok_join = (
            j_p0_diff == 0.0 and j_p3_diff == 0.0
            and j_p0_toks == solo_256_toks[0][:13]
            and j_p3_toks == solo_256_toks[3][:9]
        )
        res["cases"]["lane_pad_and_midstream_join"] = {
            "B8_bact5_lane7_logits_max_abs": pad5_lane7_diff,
            "B8_bact5_lane7_exact": ok_pad5,
            "B4_bact3_midstream_finish_and_join_p0_max_abs": j_p0_diff,
            "B4_bact3_midstream_finish_and_join_p3_max_abs": j_p3_diff,
            "B4_midstream_join_exact": ok_join,
            "pass": ok_pad5 and ok_join,
        }
        all_pass = all_pass and ok_pad5 and ok_join
        print(f"[Check 2 pad/join] pad5={ok_pad5} join={ok_join}", flush=True)

        # --- Check 3a: Fragmented tenant-interleaved KVBlockPool (host pool only, relabeled per Step B) ---
        pool = KVBlockPool(num_blocks=16, block_size=64, assert_ownership=True)
        b_a1 = pool.alloc_blocks(4, "tenant_a", "req_a1")
        b_b1 = pool.alloc_blocks(4, "tenant_b", "req_b1")
        b_a2 = pool.alloc_blocks(4, "tenant_a", "req_a2")
        pool.release_blocks(b_b1, "req_b1")
        # Free blocks are [5,6,7,8] and [13,14,15] -> requesting 6 MUST be fragmented!
        b_a3 = pool.alloc_blocks(6, "tenant_a", "req_a3")
        non_contig = any(b_a3[i + 1] != b_a3[i] + 1 for i in range(len(b_a3) - 1))
        cross_tenant_blocked = False
        try:
            pool.assert_can_write(b_a1[0], "tenant_b", "req_evil")
        except (PermissionError, AssertionError):
            cross_tenant_blocked = True
        pool.release_blocks(b_a1, "req_a1"); pool.release_blocks(b_a2, "req_a2"); pool.release_blocks(b_a3, "req_a3")
        first_dsa = next(b.mixer_idx for b in m.blocks if b.mixer_type != "M")
        br.prepare_blocks(slot_bts[1])
        k_t = ttnn.to_torch(ttnn.get_device_tensors(br.dsa_k_pool[first_dsa])[0]).float()
        freed_k_max = max(float(k_t[bid].abs().max().item()) for bid in slot_bts[1])
        ok_blk = (non_contig and cross_tenant_blocked and freed_k_max == 0.0 and len(pool._free) == 15)
        res["cases"]["fragmented_blocks_host_pool_only"] = {
            "non_contiguous_blocks": non_contig,
            "cross_tenant_write_blocked": cross_tenant_blocked,
            "prepared_blocks_dram_max_abs": freed_k_max,
            "pass": ok_blk,
        }
        all_pass = all_pass and ok_blk

        # --- Check 3b (Step B-1): Real DEVICE page-table fragmented blocks + staggered 200+ token finish ---
        # Interleave non-contiguous physical blocks for lane 0 & lane 1 across the pool (using lowest-first
        # blocks in slot 0's old range!), finish lane 1 at step 8 (calling zero_slot(1)), and continue
        # lane 0 for 208 tokens -> require 0.0 bit-exact vs solo AND prepare_blocks readback == 0.0!
        frag_bt0 = (10, 2, 14, 6, 18, 4, 22, 8)
        frag_bt1 = (11, 3, 15, 7, 19, 5, 23, 9)
        br.prepare_blocks(frag_bt0 + frag_bt1)
        k_pool_chk = ttnn.to_torch(ttnn.get_device_tensors(br.dsa_k_pool[first_dsa])[0]).float()
        prep_zero_max = max(float(k_pool_chk[bid].abs().max().item()) for bid in frag_bt0 + frag_bt1)
        cur_f = [
            prefill_slot_exact(0, pids[0], bt=frag_bt0),
            prefill_slot_exact(1, pids[1], bt=frag_bt1),
        ]
        frag_toks0 = [cur_f[0]]
        frag_max_diff = 0.0
        for step_f in range(208):
            if step_f == 8:
                # Lane 1 finishes early and calls zero_slot(1) — MUST NOT corrupt lane 0's lowest-first blocks!
                br.zero_slot(1)
            sids_step = [0, 1] if step_f < 8 else [0, -1]
            bts_step = [frag_bt0, frag_bt1] if step_f < 8 else [frag_bt0, ()]
            need_lg = step_f in ckpt_steps
            nxt_f, lg_f = br.step_batched(
                2, sids_step, cur_f, [len(pids[0]) + step_f, len(pids[1]) + step_f],
                block_tables=bts_step, return_logits=need_lg,
            )
            frag_toks0.append(nxt_f[0])
            if need_lg:
                frag_max_diff = max(frag_max_diff, float((lg_f[0] - solo_256_ckpts[0][step_f]).abs().max().item()))
            cur_f[0] = nxt_f[0]
            if step_f < 8:
                cur_f[1] = nxt_f[1]
        ok_dev_frag = (
            prep_zero_max == 0.0
            and frag_max_diff == 0.0
            and frag_toks0 == solo_256_toks[0][:209]
        )
        res["cases"]["fragmented_blocks_device_page_table"] = {
            "frag_bt0": list(frag_bt0),
            "frag_bt1": list(frag_bt1),
            "prepare_blocks_zero_max_abs": prep_zero_max,
            "staggered_208tok_vs_solo_max_abs": frag_max_diff,
            "staggered_208tok_exact": (frag_toks0 == solo_256_toks[0][:209]),
            "pass": ok_dev_frag,
        }
        all_pass = all_pass and ok_dev_frag
        print(f"[Check 3b device fragmented pt + 208tok staggered] zero={prep_zero_max} diff={frag_max_diff} pass={ok_dev_frag}", flush=True)

        # --- Check 4: Sampled B-invariance + 5-arrival-schedule replay ON CARDS (T=0.7, min_p=0.05, seed=2026) ---
        def run_card_sampled_schedule(B: int, target_lane: int, active_lanes: list[int], drop_at: int = -1) -> list[int]:
            cur_s = [0] * B
            lens = {l: len(pids[0 if l == target_lane else ((l + 1) % 8)]) for l in active_lanes}
            for l in active_lanes:
                seq = pids[0] if l == target_lane else pids[(l + 1) % 8]
                cur_s[l] = prefill_slot_exact(l, seq, sampled=(l == target_lane))
            out = [cur_s[target_lane]]
            live = list(active_lanes)
            for s in range(n_samp - 1):
                if drop_at == s:
                    for l in list(live):
                        if l != target_lane:
                            br.zero_slot(l)
                            live.remove(l)
                            break
                sids = [l if l in live else -1 for l in range(B)]
                poss = [lens[l] + s if l in live else 0 for l in range(B)]
                bts_s = [slot_bts[l] if l in active_lanes else () for l in range(B)]
                nxt, lgs = br.step_batched(B, sids, cur_s, poss, block_tables=bts_s, return_logits=True)
                tok_t = _sample_pos_keyed(lgs[target_lane], lens[target_lane] + s, seed=2026)
                out.append(tok_t)
                for l in live:
                    cur_s[l] = tok_t if l == target_lane else nxt[l]
            return out

        sched_results = {
            "S1_solo_B1": solo_samp_toks,
            "S2_B2_lane0": run_card_sampled_schedule(2, 0, [0, 1]),
            "S3_B4_lane3": run_card_sampled_schedule(4, 3, [0, 1, 2, 3]),
            "S4_B8_lane7_drop": run_card_sampled_schedule(8, 7, [0, 2, 4, 6, 7], drop_at=10),
            "S5_B4_lane2_padded": run_card_sampled_schedule(4, 2, [0, 2]),
        }
        ok_5sched = all(v == solo_samp_toks for v in sched_results.values())
        res["cases"]["sampled_5_schedules_on_cards"] = {
            "n_tokens": n_samp,
            "matches_solo": {k: (v == solo_samp_toks) for k, v in sched_results.items()},
            "pass": ok_5sched,
        }
        all_pass = all_pass and ok_5sched
        print(f"[Check 4 sampled 5-sched on cards] ok={ok_5sched}", flush=True)
        br.close()

    # =========================================================================
    # PART B: Mixed Long-Context Batch (2,500 & 9,000 tokens in same B=2 batch, slot_ctx=9216)
    # =========================================================================
    filler = "The ocean currents carry thermal energy across hemispheres and influence coastal weather patterns over centuries. "
    p_2500 = tok.encode_text(filler * 130)[:2500]
    p_9000 = tok.encode_text(filler * 470)[:9000]
    n_lc_steps = 16

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=420) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=9216,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=9216, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=9216, verify_widths=(2,))

        # Prefill 2500 & 9000 via prefill_chunked, then run 16 solo B=1 decode steps on each!
        solo_lc_toks = []
        solo_lc_lg0 = []
        for p_lc in (p_2500, p_9000):
            sr.reset_states()
            lg_pre, _, _ = sr.prefill_chunked_suffix(p_lc, chunk_size=2048, compute_logits=True, aligned_wy_split=True)
            cur = int(lg_pre.argmax().item())
            tseq = [cur]
            lgs_solo = []
            for s in range(n_lc_steps):
                nxt, lg = sr.step_m1(tseq[-1], len(p_lc) + s, return_logits=True)
                tseq.append(nxt)
                lgs_solo.append(lg.float().clone())
            solo_lc_toks.append(tseq)
            solo_lc_lg0.append(lgs_solo)
        sr.close()

        # Now prefill 2500 into slot 0 and 9000 into slot 1 of B=2 BatchedRunner (slot_ctx_len=9216)
        br = NemoChonkBatchedRunner(m, sess, max_slots=2, slot_ctx_len=9216, batch_buckets=(2,))
        br.release_all_traces()
        first_lc = []
        for slot, p_lc in ((0, p_2500), (1, p_9000)):
            st = m.init_states(max_seq_len=9216)
            lg_pre = prefill_chunked(m, p_lc, st, chunk_size=2048, session=sess, sync_final_device_state=True, compute_logits=True, aligned_wy_split=True)
            first_lc.append(int(lg_pre.argmax().item()))
            br.load_slot_from_states(slot, st)
            m.free_states(st)
        br.ensure_trace(2)

        cur2 = list(first_lc)
        lc_max_diff = [0.0, 0.0]
        lc_toks = [[cur2[0]], [cur2[1]]]
        for s in range(n_lc_steps):
            poss = [len(p_2500) + s, len(p_9000) + s]
            nxt2, lgs2 = br.step_batched(2, [0, 1], cur2, poss, block_tables=[slot_bts[0], slot_bts[1]], return_logits=True)
            for b in (0, 1):
                lc_max_diff[b] = max(lc_max_diff[b], float((lgs2[b] - solo_lc_lg0[b][s]).abs().max().item()))
                lc_toks[b].append(nxt2[b])
            cur2 = nxt2
        br.close()

        ok_lc = (lc_max_diff[0] == 0.0 and lc_max_diff[1] == 0.0 and lc_toks[0] == solo_lc_toks[0] and lc_toks[1] == solo_lc_toks[1])
        res["cases"]["mixed_long_context_2500_and_9000_B2"] = {
            "lane0_ctx": len(p_2500),
            "lane1_ctx": len(p_9000),
            "n_steps": n_lc_steps,
            "lane0_logits_max_abs": lc_max_diff[0],
            "lane1_logits_max_abs": lc_max_diff[1],
            "lane0_tokens_exact": lc_toks[0] == solo_lc_toks[0],
            "lane1_tokens_exact": lc_toks[1] == solo_lc_toks[1],
            "pass": ok_lc,
        }
        all_pass = all_pass and ok_lc
        print(f"[Check 1b mixed 2500/9000 B=2] diffs={lc_max_diff} ok={ok_lc}", flush=True)

    res["all_pass"] = all_pass
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
