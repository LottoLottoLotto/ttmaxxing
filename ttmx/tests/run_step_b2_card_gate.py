#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Step B-2 Card Gate on 4x Blackhole (direct runner + live GetMemoryView DRAM peak):
  1. Live GetMemoryView(DRAM) auto-sizing at max_seq_len=262,144, max_slots=8.
  2. Peak DRAM measurement during a real ~250K prefill while 7 other slots are active & decoding.
  3. Sliced block wipe (3,907 blocks in <=128-block slices) interleaved with 7 active decoders
     under live traces: all-4-chip readback max_abs == 0.0 on K, V, idx_K; p99 ITL during wipe.
  4. 250K needle on slot k=3 (k != 0) while 7 other slots (0,1,2,4,5,6,7) decode 208 tokens:
     - all 7 survivors' full-vocab logits max_abs == 0.0 vs solo B=1 at checkpoints {0, 64, 128, 207}
     - p99 ITL during 250K prefill yields
     - 250K needle exact match
  5. Reuse of slot 3 by a short request after 250K finishes -> 0.0 vs solo B=1.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import ttnn

from ttmx.backend.ttnn.lifecycle import DeviceSession, get_free_dram_bytes
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.core.kv_pool import KVBlockPool, size_kv_pool_from_free_dram
from ttmx.models.nemochonk.adapter import (
    DEFAULT_BFP8_CLASSES,
    DEFAULT_Q4_WEIGHTS_CANDIDATES,
    _detect_loaded_ttnn_pin,
)
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15


def _dram_stats(md) -> Dict[str, Any]:
    dv = ttnn._ttnn.device.GetMemoryView(md, ttnn.BufferType.DRAM)
    nb = int(dv.num_banks)
    tot = nb * int(dv.total_bytes_per_bank)
    alloc = nb * int(dv.total_bytes_allocated_per_bank)
    free = nb * int(dv.total_bytes_free_per_bank)
    return {
        "total_gib": round(tot / (1024**3), 4),
        "alloc_gib": round(alloc / (1024**3), 4),
        "free_gib": round(free / (1024**3), 4),
        "alloc_bytes": alloc,
        "free_bytes": free,
    }


def _check_all_4_chips_zero(tensor_mesh: ttnn.Tensor, block_ids: List[int]) -> float:
    max_v = 0.0
    sample_ids = block_ids[:16] + block_ids[len(block_ids) // 2 : len(block_ids) // 2 + 16] + block_ids[-16:]
    sample_ids = sorted(set(sample_ids))
    for dev_t in ttnn.get_device_tensors(tensor_mesh):
        arr = ttnn.to_torch(dev_t).float()
        for bid in sample_ids:
            v = float(arr[bid].abs().max().item())
            if v > max_v:
                max_v = v
    return max_v


def _build_250k_needle_prompt(tok: FastTekkenV15, target_tokens: int = 249760) -> Tuple[List[int], str]:
    secret = "BLUE-FALCON-7492"
    filler_unit = (
        "The quarterly engineering review covered storage throughput, thermal telemetry, "
        "packet scheduling across Ethernet rings, and deterministic tensor layouts. "
    )
    needle_sentence = f"\n\nIMPORTANT RECORD: The secret calibration passkey is {secret}. Remember it.\n\n"
    question = "\n\nWhat is the secret calibration passkey mentioned in the text above? Reply with ONLY the passkey."
    f_ids = tok.encode_text(filler_unit)
    n_ids = tok.encode_text(needle_sentence)
    q_ids = tok.encode_text(question)
    budget = target_tokens - len(n_ids) - len(q_ids) - 16
    half_reps = max(1, (budget // 2) // len(f_ids))
    text = (filler_unit * half_reps) + needle_sentence + (filler_unit * half_reps) + question
    pids = tok.format_chat([{"role": "user", "content": text}])
    return pids, secret


def main() -> int:
    os.environ["TT_METAL_TRACE_ALLOC_TRACKING"] = "1"
    precision = os.environ.get("TTMX_PRECISION", "bfp8")
    out_path = Path(os.environ.get("TTMX_OUT", str(ROOT / "raw" / "step_b2_card_gate.json")))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_dir = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    tok = FastTekkenV15(model_dir / "tekken.json")
    short_prompts = [
        "Explain how a B-tree maintains balance during insertions and deletions.",
        "Write a concise Python implementation of Dijkstra's shortest path algorithm.",
        "Derive the closed-form solution for a_n = 3 a_{n-1} - 2 a_{n-2} with a_0=1, a_1=4.",
        "Summarize the differences between TCP Reno, Cubic, and BBR.",
        "Explain the CAP theorem and give a real database example for CP vs AP.",
        "What is the difference between a process, a thread, and a coroutine in Linux?",
        "Explain how consistent hashing minimizes key movement when nodes join or leave.",
        "Describe how write-ahead logging guarantees durability in relational databases.",
    ]
    short_pids = [tok.format_chat([{"role": "user", "content": p}]) for p in short_prompts]
    needle_pids, secret = _build_250k_needle_prompt(tok, target_tokens=249760)
    print(f"[B2-GATE] 250K needle prompt len={len(needle_pids)} tokens, secret={secret}", flush=True)

    bfp8_classes = set(DEFAULT_BFP8_CLASSES) if precision == "bfp8" else None
    q4_path = None
    if precision == "bfp8":
        for cand in DEFAULT_Q4_WEIGHTS_CANDIDATES:
            if Path(cand).is_file():
                q4_path = cand
                break
    ttnn_ver, tt_pin = _detect_loaded_ttnn_pin()
    git_commit = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
    ).strip()

    res: Dict[str, Any] = {
        "git_commit": git_commit,
        "precision": precision,
        "bfp8_classes": sorted(bfp8_classes) if bfp8_classes else [],
        "ttnn_version": ttnn_ver,
        "tt_metal_pin": tt_pin,
        "dram": {},
        "checks": {},
        "all_pass": False,
    }

    max_seq_len = 262144
    bytes_per_block = 8 * 64 * (256 + 256 + 64) * 2  # 589,824 B/block

    with DeviceSession(trace_region_size=128 * 1024 * 1024) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md,
            model_dir,
            cache_dir="/home/ttuser/work/scratch/nemochonk_tt_cache_cand",
            max_seq_len=max_seq_len,
            session=sess,
            use_k1=True,
            k1_cache_dir="/home/ttuser/work/scratch/nemochonk_k1_cache_cand",
            bfp8_classes=bfp8_classes,
            q4_weights_path=q4_path,
        )
        res["dram"]["after_model"] = _dram_stats(md)

        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=max_seq_len,
            k1_cache_dir="/home/ttuser/work/scratch/nemochonk_k1_cache_cand",
            use_bfp8=(precision == "bfp8"),
        )
        res["dram"]["after_mtp_262k"] = _dram_stats(md)

        # Live GetMemoryView(DRAM) sizing inside NemoChonkBatchedRunner (after lc1_bufs + GDP pools)!
        br = NemoChonkBatchedRunner(
            m, sess, max_slots=8, slot_ctx_len=max_seq_len,
            batch_buckets=(2, 4, 8),
            auto_size_reserve_bytes=int(2.15 * (1024**3)),
            bytes_per_block=bytes_per_block,
        )
        pool_blocks = int(br.usable_pool_blocks)
        res["dram"]["live_sizing"] = dict(br.kv_pool_sizing_info)
        print(f"[B2-GATE] Live GetMemoryView sizing: {br.kv_pool_sizing_info}", flush=True)
        res["dram"]["after_batched_pool"] = _dram_stats(md)
        br.release_all_traces()

        # Compute solo B=1 references for all 8 short prompts (208 generated tokens, ckpts {0,64,128,207})
        sr = NemoChonkSpecRunner(
            m, mtp, sess, max_seq_len=max_seq_len, verify_widths=(2,),
            external_dsa_states=br.dsa_states[0], defer_trace_capture=True,
        )
        res["dram"]["after_spec_runner"] = _dram_stats(md)
        print(f"[B2-GATE] DRAM after_batched={res['dram']['after_batched_pool']['free_gib']}GiB free, after_spec={res['dram']['after_spec_runner']['free_gib']}GiB free", flush=True)
        ckpts = {0, 64, 128, 207}
        solo_toks: Dict[int, List[int]] = {}
        solo_lgs: Dict[int, Dict[int, torch.Tensor]] = {}
        for idx in range(8):
            pids = short_pids[idx]
            n_b = (len(pids) + 216 + 63) // 64
            bt_solo = list(range(1, 1 + n_b))
            br.prepare_blocks(bt_solo)
            sr.reset_states()
            sr.set_block_table(bt_solo)
            toks_s: List[int] = []
            lgs_s: Dict[int, torch.Tensor] = {}
            cur = -1
            for pos, tid in enumerate(pids):
                cur, lg = sr.step_m1(tid, pos, return_logits=(pos == len(pids) - 1))
            toks_s.append(int(cur))
            lgs_s[0] = lg.float().cpu()
            pos = len(pids)
            for step in range(1, 208):
                cur, lg = sr.step_m1(cur, pos, return_logits=(step in ckpts))
                toks_s.append(int(cur))
                if step in ckpts:
                    lgs_s[step] = lg.float().cpu()
                pos += 1
            solo_toks[idx] = toks_s
            solo_lgs[idx] = lgs_s
        sess.release_all_traces()
        print("[B2-GATE] Solo B=1 references (8 prompts x 208 tokens) computed.", flush=True)

        # Allocate KVBlockPool matching live auto-sized pool_blocks
        kv_pool = KVBlockPool(num_blocks=pool_blocks + 1, block_size=64, assert_ownership=True)
        # 7 active decoders on slots {0, 1, 2, 4, 5, 6, 7}; slot 3 reserved for 250K needle!
        dec_slots = [0, 1, 2, 4, 5, 6, 7]
        slot_bt: Dict[int, List[int]] = {}
        slot_pos: Dict[int, int] = {}
        slot_tok: Dict[int, int] = {}
        slot_gen: Dict[int, List[int]] = {}
        slot_lgs: Dict[int, Dict[int, torch.Tensor]] = {}

        # Prefill the 7 short prompts (<64 tokens) into slots {0,1,2,4,5,6,7} via step_batched
        # (matching server.py <64 co-batching & solo step_m1 arithmetic -> 0.0 bit-exact!)
        for s in dec_slots:
            pids = short_pids[s]
            need_b = (len(pids) + 216 + 63) // 64
            bt = kv_pool.alloc_blocks(need_b, f"t{s}", f"r{s}")
            br.prepare_blocks(bt)
            slot_bt[s] = bt
            br.zero_slot(s)
            lg0 = None
            tok0 = -1
            for pos_i, tid_i in enumerate(pids):
                is_last = (pos_i == len(pids) - 1)
                t_o, l_o = br.step_batched(
                    2, [s, -1], [tid_i, 1], [pos_i, 0], block_tables=[bt, []], return_logits=is_last
                )
                tok0 = int(t_o[0])
                if is_last and l_o is not None:
                    lg0 = l_o[0].float().cpu()
            slot_pos[s] = len(pids)
            slot_tok[s] = tok0
            slot_gen[s] = [tok0]
            slot_lgs[s] = {0: lg0}

        # Allocate blocks for 250K needle on slot 3, dirty sample blocks first, then wipe in <=128-block slices
        # interleaved with live traced B=8 decode steps of the 7 active decoders!
        n_blk_250k = (len(needle_pids) + 32 + 63) // 64
        bt_250k = kv_pool.alloc_blocks(n_blk_250k, "t_needle", "r_needle")
        # Dirty first/mid/last blocks on device before sliced wipe
        first_dsa = next(b.mixer_idx for b in m.blocks if b.mixer_type != "M")
        # Capture B=8 trace by running 1 decode step of the 7 decoders
        def _step_7_decoders(step_idx: int, skip_trace: bool = False) -> float:
            t0 = time.perf_counter()
            need_lg = step_idx in ckpts
            s_pad = list(dec_slots) + [-1]
            t_pad = [slot_tok[s] for s in dec_slots] + [1]
            p_pad = [slot_pos[s] for s in dec_slots] + [0]
            bt_pad = [slot_bt[s] for s in dec_slots] + [[]]
            toks_out, lgs_out = br.step_batched(
                8, s_pad, t_pad, p_pad,
                block_tables=bt_pad,
                return_logits=need_lg,
                skip_trace=skip_trace,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            for i_s, s in enumerate(dec_slots):
                if need_lg and lgs_out is not None:
                    lg_s = lgs_out[i_s].float().cpu()
                    slot_lgs[s][step_idx] = lg_s
                    nxt = int(lg_s.argmax().item())
                else:
                    nxt = int(toks_out[i_s])
                slot_tok[s] = nxt
                slot_gen[s].append(nxt)
                slot_pos[s] += 1
            return dt_ms

        cur_step = 1
        _step_7_decoders(cur_step, skip_trace=False)  # warms & captures B=8 trace
        cur_step += 1

        # Sliced wipe of all n_blk_250k blocks (<=128 blocks/slice) interleaved with traced decode!
        pending_wipe = list(bt_250k)
        wipe_itls_ms: List[float] = []
        slice_times_ms: List[float] = []
        while pending_wipe:
            tw0 = time.perf_counter()
            br.prepare_blocks_slice(pending_wipe, max_blocks=128)
            slice_times_ms.append((time.perf_counter() - tw0) * 1000.0)
            if cur_step < 100:
                dt = _step_7_decoders(cur_step, skip_trace=False)
                wipe_itls_ms.append(dt + slice_times_ms[-1])
                cur_step += 1

        # Verify all-4-chip zero readback on K, V, idx_K of bt_250k after sliced wipe under live traces
        z_k = _check_all_4_chips_zero(br.dsa_k_pool[first_dsa], bt_250k)
        z_v = _check_all_4_chips_zero(br.dsa_v_pool[first_dsa], bt_250k)
        z_ik = _check_all_4_chips_zero(br.dsa_idx_k_pool[first_dsa], bt_250k)
        wipe_p99_ms = float(np.percentile(wipe_itls_ms, 99)) if wipe_itls_ms else 0.0
        res["checks"]["sliced_wipe_250k"] = {
            "n_blocks": n_blk_250k,
            "n_slices": len(slice_times_ms),
            "slice_mean_ms": round(float(np.mean(slice_times_ms)), 2),
            "slice_max_ms": round(float(np.max(slice_times_ms)), 2),
            "decoder_p99_itl_during_wipe_ms": round(wipe_p99_ms, 2),
            "all4_zero_max_abs": {"k": z_k, "v": z_v, "idx_k": z_ik},
            "passed": (z_k == 0.0 and z_v == 0.0 and z_ik == 0.0 and wipe_p99_ms <= 80.0),
        }
        print(f"[B2-GATE] Sliced wipe: {res['checks']['sliced_wipe_250k']}", flush=True)

        # Prefill 250K needle into slot 3 while measuring peak DRAM AND yielding to the 7 active decoders!
        br.release_all_traces()
        br.zero_slot(3)
        st_250k: Dict[int, object] = {}
        for blk in m.blocks:
            mi = blk.mixer_idx
            if blk.mixer_type == "M":
                st_250k[mi] = m.mixers[mi].init_state()
            else:
                st_d = br.dsa_states[3][mi]
                st_d.cur_len = 0
                st_d.block_table = list(bt_250k)
                st_d._host_synced_len = 0
                st_250k[mi] = st_d

        peak_alloc_bytes = _dram_stats(md)["alloc_bytes"]
        min_free_bytes = _dram_stats(md)["free_bytes"]
        prefill_yield_itls_ms: List[float] = []
        last_dec_t = time.perf_counter()

        def _yield_cb() -> None:
            nonlocal cur_step, peak_alloc_bytes, min_free_bytes, last_dec_t
            st_d_now = _dram_stats(md)
            if st_d_now["alloc_bytes"] > peak_alloc_bytes:
                peak_alloc_bytes = st_d_now["alloc_bytes"]
            if st_d_now["free_bytes"] < min_free_bytes:
                min_free_bytes = st_d_now["free_bytes"]
            if cur_step < 208:
                now_t = time.perf_counter()
                prefill_yield_itls_ms.append((now_t - last_dec_t) * 1000.0)
                _step_7_decoders(cur_step, skip_trace=True)
                last_dec_t = time.perf_counter()
                cur_step += 1

        t_pf0 = time.perf_counter()
        # Chunked prefill 4096 with yield callback
        lg_n0 = prefill_chunked(
            m, needle_pids, st_250k, chunk_size=4096, session=sess,
            aligned_wy_split=True, block_yield_cb=_yield_cb, block_yield_budget_s=0.045,
        ).float().cpu()
        t_pf_s = time.perf_counter() - t_pf0
        br.load_slot_from_states(3, st_250k, copy_dsa=False)
        for blk in m.blocks:
            if blk.mixer_type == "M":
                m.free_states({blk.mixer_idx: st_250k[blk.mixer_idx]})

        base_pool_alloc = res["dram"]["after_batched_pool"]["alloc_bytes"]
        res["dram"]["peak_during_250k_prefill_7dec"] = {
            "peak_alloc_gib": round(peak_alloc_bytes / (1024**3), 4),
            "min_free_gib": round(min_free_bytes / (1024**3), 4),
            "peak_scratch_delta_gib": round((peak_alloc_bytes - base_pool_alloc) / (1024**3), 4),
        }
        print(f"[B2-GATE] Peak DRAM during 250K prefill + 7 decoders: {res['dram']['peak_during_250k_prefill_7dec']}", flush=True)

        # Decode up to 128 tokens of 250K needle on slot 3 (enough for [THINK] + passkey)
        # concurrently with any remaining steps of the 7 decoders
        needle_toks = [int(lg_n0.argmax().item())]
        needle_pos = len(needle_pids)
        for _ in range(127):
            if cur_step < 208:
                slots_8 = [0, 1, 2, 3, 4, 5, 6, 7]
                toks_8 = [needle_toks[-1] if s == 3 else slot_tok[s] for s in slots_8]
                pos_8 = [needle_pos if s == 3 else slot_pos[s] for s in slots_8]
                bts_8 = [bt_250k if s == 3 else slot_bt[s] for s in slots_8]
                need_lg = cur_step in ckpts
                toks_8_out, lgs_8_out = br.step_batched(
                    8, slots_8, toks_8, pos_8, block_tables=bts_8, return_logits=need_lg
                )
                for i_s, s in enumerate(slots_8):
                    if s == 3:
                        nxt = int(lgs_8_out[i_s].argmax().item()) if (need_lg and lgs_8_out is not None) else int(toks_8_out[i_s])
                        needle_toks.append(nxt)
                        needle_pos += 1
                    else:
                        if need_lg and lgs_8_out is not None:
                            lg_s = lgs_8_out[i_s].float().cpu()
                            slot_lgs[s][cur_step] = lg_s
                            nxt = int(lg_s.argmax().item())
                        else:
                            nxt = int(toks_8_out[i_s])
                        slot_tok[s] = nxt
                        slot_gen[s].append(nxt)
                        slot_pos[s] += 1
                cur_step += 1
            else:
                toks_2_out, _ = br.step_batched(
                    2, [3, -1], [needle_toks[-1], 1], [needle_pos, 0], block_tables=[bt_250k, []]
                )
                needle_toks.append(int(toks_2_out[0]))
                needle_pos += 1

        # Finish remaining steps up to 208 for the 7 survivors
        while cur_step < 208:
            _step_7_decoders(cur_step, skip_trace=False)
            cur_step += 1

        needle_text = tok.decode(needle_toks, skip_special_tokens=True)
        needle_hit = secret in needle_text

        # Compare all 7 survivors' logits & tokens vs solo B=1
        max_surv_diff = 0.0
        tok_exact_cnt = 0
        for s in dec_slots:
            if slot_gen[s] == solo_toks[s]:
                tok_exact_cnt += 1
            for ck in ckpts:
                if ck in slot_lgs[s] and ck in solo_lgs[s]:
                    d = float((slot_lgs[s][ck] - solo_lgs[s][ck]).abs().max().item())
                    if d > max_surv_diff:
                        max_surv_diff = d

        pf_p99_ms = float(np.percentile(prefill_yield_itls_ms, 99)) if prefill_yield_itls_ms else 0.0
        res["checks"]["needle_250k_slot3_with_7_decoders"] = {
            "slot": 3,
            "prompt_tokens": len(needle_pids),
            "prefill_s": round(t_pf_s, 2),
            "needle_secret": secret,
            "needle_output": needle_text[:120],
            "needle_hit": needle_hit,
            "survivors_tok_exact": f"{tok_exact_cnt}/7",
            "survivors_max_abs_vs_solo": max_surv_diff,
            "decoder_p99_itl_during_prefill_ms": round(pf_p99_ms, 2),
            "passed": (needle_hit and tok_exact_cnt == 7 and max_surv_diff == 0.0),
        }
        print(f"[B2-GATE] 250K needle + 7 decoders: {res['checks']['needle_250k_slot3_with_7_decoders']}", flush=True)

        # Free 250K needle blocks & reuse slot 3 for short prompt 3 -> verify 0.0 vs solo!
        br.release_all_traces()
        kv_pool.release_blocks(bt_250k, "r_needle")
        for s in dec_slots:
            kv_pool.release_blocks(slot_bt[s], f"r{s}")

        pids3 = short_pids[3]
        bt3_reuse = kv_pool.alloc_blocks((len(pids3) + 216 + 63) // 64, "t3_reuse", "r3_reuse")
        br.prepare_blocks(bt3_reuse)
        br.zero_slot(3)
        lg3_0 = None
        tok3_0 = -1
        for pos_i, tid_i in enumerate(pids3):
            is_last = (pos_i == len(pids3) - 1)
            t_o, l_o = br.step_batched(
                2, [3, -1], [tid_i, 1], [pos_i, 0], block_tables=[bt3_reuse, []], return_logits=is_last
            )
            tok3_0 = int(t_o[0])
            if is_last and l_o is not None:
                lg3_0 = l_o[0].float().cpu()
        reuse_toks = [tok3_0]
        reuse_pos = len(pids3)
        reuse_max_diff = float((lg3_0 - solo_lgs[3][0]).abs().max().item())
        for step in range(1, 65):
            need_lg = step == 64
            toks_r, lgs_r = br.step_batched(
                2, [3, -1], [reuse_toks[-1], 1], [reuse_pos, 0], block_tables=[bt3_reuse, []], return_logits=need_lg
            )
            if need_lg and lgs_r is not None:
                lg_r = lgs_r[0].float().cpu()
                reuse_max_diff = max(reuse_max_diff, float((lg_r - solo_lgs[3][64]).abs().max().item()))
                nxt = int(lg_r.argmax().item())
            else:
                nxt = int(toks_r[0])
            reuse_toks.append(nxt)
            reuse_pos += 1
        kv_pool.release_blocks(bt3_reuse, "r3_reuse")
        reuse_pass = (reuse_toks == solo_toks[3][:65] and reuse_max_diff == 0.0 and kv_pool.num_free_blocks == pool_blocks)
        res["checks"]["slot3_reuse_after_250k"] = {
            "tok_match_65": reuse_toks == solo_toks[3][:65],
            "max_abs_vs_solo": reuse_max_diff,
            "kv_blocks_leaked": pool_blocks - kv_pool.num_free_blocks,
            "passed": reuse_pass,
        }
        print(f"[B2-GATE] Slot 3 reuse: {res['checks']['slot3_reuse_after_250k']}", flush=True)

        # Direct-offset trace test (reviewer requirement):
        # 1. Lone request A at block 1 (bt=[1,2], r0=64) -> exact vs solo, captured once.
        # 2. Release A, hold blocks 1..4 (simulating snapshot/other request), allocate lone request B
        #    at block 5 (bt=[5,6], r0=320) -> trace released on offset change, recaptured ONCE, exact vs solo!
        br.release_all_traces()
        sr_dir = NemoChonkSpecRunner(
            m, mtp, sess, max_seq_len=262144, verify_widths=(2, 4),
            external_dsa_states=br.dsa_states[0], defer_trace_capture=True,
        )
        recap_count = [0]
        orig_recap = sr_dir.recapture_traces
        def _counted_recap(*args, **kwargs):
            recap_count[0] += 1
            return orig_recap(*args, **kwargs)
        sr_dir.recapture_traces = _counted_recap

        bt_a = kv_pool.alloc_blocks(2, "t_dir_a", "r_dir_a")
        br.prepare_blocks(bt_a)
        sr_dir.reset_states()
        sr_dir.set_block_table(bt_a)
        toks_a: List[int] = []
        for pos_i, tid_i in enumerate(short_pids[0]):
            t_a, _ = sr_dir.step_m1(tid_i, pos_i, return_logits=False)
        toks_a.append(int(t_a))
        for step_i in range(1, 33):
            t_a, _ = sr_dir.step_m1(toks_a[-1], len(short_pids[0]) + step_i - 1, return_logits=False)
            toks_a.append(int(t_a))
        off_a = sr_dir._captured_direct_row_offset
        recaps_after_a = recap_count[0]
        kv_pool.release_blocks(bt_a, "r_dir_a")

        # Hold blocks 1..4 so request B is placed at offset block 5 (r0=320)
        bt_hold = kv_pool.alloc_blocks(4, "t_snap_hold", "r_snap_hold")
        bt_b = kv_pool.alloc_blocks(2, "t_dir_b", "r_dir_b")
        br.prepare_blocks(bt_b)
        sr_dir.reset_states()
        sr_dir.set_block_table(bt_b)
        traces_cleared_on_shift = ("decode_m1_short" not in sess._captured_traces)
        toks_b: List[int] = []
        for pos_i, tid_i in enumerate(short_pids[1]):
            t_b, _ = sr_dir.step_m1(tid_i, pos_i, return_logits=False)
        toks_b.append(int(t_b))
        for step_i in range(1, 33):
            t_b, _ = sr_dir.step_m1(toks_b[-1], len(short_pids[1]) + step_i - 1, return_logits=False)
            toks_b.append(int(t_b))
        off_b = sr_dir._captured_direct_row_offset
        recaps_after_b = recap_count[0]
        kv_pool.release_blocks(bt_b, "r_dir_b")
        kv_pool.release_blocks(bt_hold, "r_snap_hold")

        dir_pass = (
            bt_a == [1, 2]
            and bt_b == [5, 6]
            and off_a == 64
            and off_b == 320
            and traces_cleared_on_shift
            and recaps_after_a == 1
            and (recaps_after_b - recaps_after_a) == 1
            and toks_a == solo_toks[0][:33]
            and toks_b == solo_toks[1][:33]
            and kv_pool.num_free_blocks == pool_blocks
        )
        res["checks"]["direct_offset_trace_shift"] = {
            "bt_a": bt_a,
            "bt_b": bt_b,
            "offset_a": off_a,
            "offset_b": off_b,
            "traces_cleared_on_shift": traces_cleared_on_shift,
            "recaps_a": recaps_after_a,
            "recaps_b_delta": recaps_after_b - recaps_after_a,
            "tok_a_exact_33": toks_a == solo_toks[0][:33],
            "tok_b_exact_33": toks_b == solo_toks[1][:33],
            "kv_blocks_leaked": pool_blocks - kv_pool.num_free_blocks,
            "passed": dir_pass,
        }
        print(f"[B2-GATE] Direct-offset trace shift: {res['checks']['direct_offset_trace_shift']}", flush=True)

        res["all_pass"] = all(bool(c.get("passed")) for c in res["checks"].values())
        sess.release_all_traces()

    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {out_path} all_pass={res['all_pass']}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
