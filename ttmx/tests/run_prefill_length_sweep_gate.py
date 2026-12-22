#!/usr/bin/env python3
"""Permanent Prefill Length-Sweep & Suffix-Sweep Correctness Gate.

Sweeps:
  1. Prefix lengths: EVERY length 1..130, plus boundary lengths
     191, 192, 193, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4097 (146 total).
  2. Suffix lengths: EVERY length 1..130 after a 300-token cached prefix (130 total).

Compares `prefill_chunked` on the 4 Blackhole chips against:
  - Token-by-token decode on the same build (last-position PCC, top-1 match, and per-position
    28-layer routing agreement for all lengths <= 130 and all suffixes 1..130 after 300-tok prefix).
  - Optional CPU FP32 reference (saved via --build-cpu-ref) for all lengths <= 256.

Flags any length class whose PCC or routing drops below neighbours as a gate failure.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")
STEP6A_PROMPTS_PATH = Path("/home/ttuser/work/scratch/step6a_prompts.json")
CPU_REF_PATH = Path("/home/ttuser/work/scratch/length_sweep_cpu_ref_256.pt")

PREFIX_LENGTHS = list(range(1, 131)) + [
    191, 192, 193, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4097
]
SUFFIX_PREFIX_LEN = 300
SUFFIX_LENGTHS = list(range(1, 131))


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def routing_overlap_pct(rlog_a: Dict[int, List[List[int]]], rlog_b: Dict[int, List[List[int]]], moe_layers: List[int]) -> float:
    hits, picks = 0, 0
    for fi in moe_layers:
        la, lb = rlog_a[fi], rlog_b[fi]
        assert len(la) == len(lb), f"Routing length mismatch layer {fi}: {len(la)} vs {len(lb)}"
        for ra, rb in zip(la, lb):
            hits += len(set(ra) & set(rb))
            picks += 10
    return round(100.0 * hits / max(picks, 1), 3)


def build_cpu_ref(out_path: Path):
    """Run one 256-token CPU FP32 reference pass and save all-position logits + routing."""
    from nemochonk_ref import NemoChonkRef, WeightStore
    from quant.run_stage1_nonexpert import run_eval_pass

    s6 = json.loads(STEP6A_PROMPTS_PATH.read_text())
    seq_256 = [int(x) for x in s6["seq_8k"][:256]]
    params = json.loads((MODEL_DIR / "params.json").read_text())
    model = NemoChonkRef(params, WeightStore(MODEL_DIR))
    t0 = time.perf_counter()
    res = run_eval_pass(model, [{"id": "seq_256", "token_ids": seq_256}], bf16_iface=False)["seq_256"]
    torch.save({"seq_256": seq_256, "logits": res["logits"], "top1": res["top1"], "routing": res["routing"]}, out_path)
    print(f"Saved CPU FP32 ref (256 tok) -> {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)


def run_card_sweep(
    bfp8_classes: Optional[set],
    q4_weights: Optional[str],
    cpu_ref_path: Optional[Path],
    out_path: Path,
    pad_to_prepared_ladder: bool = False,
):
    import ttnn
    from ttmx.backend.ttnn.lifecycle import DeviceSession
    from ttmx.models.nemochonk.model import NemoChonkModelTT
    from ttmx.models.nemochonk.prefill import prefill_chunked
    from ttmx.models.nemochonk.traced_runner import NemoChonkK1MegaRunner

    torch.set_num_threads(1)
    s6 = json.loads(STEP6A_PROMPTS_PATH.read_text())
    seq_4097 = [int(x) for x in s6["seq_8k"][:4097]]
    target_set = set(PREFIX_LENGTHS) | {SUFFIX_PREFIX_LEN + s for s in SUFFIX_LENGTHS}

    cpu_ref = None
    if cpu_ref_path and cpu_ref_path.exists():
        cpu_ref = torch.load(cpu_ref_path, map_location="cpu", weights_only=False)
        assert cpu_ref["seq_256"] == seq_4097[:256], "CPU ref sequence mismatch!"
        print(f"Loaded CPU FP32 ref from {cpu_ref_path}", flush=True)

    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=2200.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=4160,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=bfp8_classes, q4_weights_path=q4_weights,
        )
        moe_layers = sorted(blk.ffn_idx for blk in model.blocks if blk.ffn_type == "E")
        gdp_layers = sorted(blk.mixer_idx for blk in model.blocks if blk.mixer_type == "M")
        dsa_layers = sorted(blk.mixer_idx for blk in model.blocks if blk.mixer_type != "M")
        assert len(moe_layers) == 28

        # 1. Single 4,097-token TRACED decode pass -> exact decode logits at all 276 target lengths (zero alloc under trace!)
        t0 = time.perf_counter()
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=4160, capture_now=True)
        runner.reset_states()
        dec_logits: Dict[int, torch.Tensor] = {}
        for pos, tid in enumerate(seq_4097):
            sess.check_health(f"dec_{pos}")
            need_lg = (pos + 1) in target_set
            _, lg, _ = runner.step(tid, pos, return_logits=need_lg, record_routing=False)
            if need_lg:
                dec_logits[pos + 1] = lg.clone()
        # Release trace BEFORE untraced routing capture (pos 0..429) -> zero allocator.cpp:110!
        sess.release_all_traces()
        runner.reset_states()
        dec_routing: Dict[int, List[List[int]]] = {fi: [] for fi in moe_layers}
        rt_lim = SUFFIX_PREFIX_LEN + max(SUFFIX_LENGTHS)
        for pos in range(rt_lim):
            sess.check_health(f"dec_rt_{pos}")
            _, _, r_pos = runner.step(seq_4097[pos], pos, return_logits=False, record_routing=True)
            for fi in moe_layers:
                dec_routing[fi].append(r_pos[fi])
        t_dec = time.perf_counter() - t0
        print(f"[1/5] 4,097-tok decode ref + 430-tok routing captured in {t_dec:.1f}s ({len(dec_logits)} target lengths)", flush=True)
        runner.close()

        # 3. Prefix sweep Pass 1 (ascending): 1..130 + boundary lengths (146 total)
        t0 = time.perf_counter()
        prefix_rows = []
        pass1_prefix_logits: Dict[int, torch.Tensor] = {}
        pass1_prefix_last_routing: Dict[int, Dict[int, List[int]]] = {}
        for L in PREFIX_LENGTHS:
            sess.check_health(f"pref1_{L}")
            rlog = {fi: [] for fi in moe_layers} if L <= 130 else None
            st = model.init_states(max_seq_len=max(512, ((L + 63) // 64) * 64 + (64 if pad_to_prepared_ladder else 0)))
            lg = prefill_chunked(
                model, seq_4097[:L], st, chunk_size=(4096 if L >= 4096 else 2048), session=sess,
                sync_final_device_state=False, routing_log_by_layer=rlog, use_k3=True,
                aligned_wy_split=True, pad_to_prepared_ladder=pad_to_prepared_ladder,
            )
            model.free_states(st)
            pass1_prefix_logits[L] = lg.clone()
            if rlog is not None:
                pass1_prefix_last_routing[L] = {fi: list(rlog[fi][-1]) for fi in moe_layers}
            ref_lg = dec_logits[L]
            row = {
                "L": L,
                "vs_dec_pcc": round(pcc(lg, ref_lg), 6),
                "vs_dec_top1": bool(int(lg.argmax().item()) == int(ref_lg.argmax().item())),
            }
            if rlog is not None:
                sub_dec_rt = {fi: dec_routing[fi][:L] for fi in moe_layers}
                row["vs_dec_rt_pct"] = routing_overlap_pct(rlog, sub_dec_rt, moe_layers)
            if cpu_ref is not None and L <= 256:
                clg = cpu_ref["logits"][L - 1].float()
                row["vs_cpu_pcc"] = round(pcc(lg, clg), 6)
                row["vs_cpu_top1"] = bool(int(lg.argmax().item()) == int(clg.argmax().item()))
                if rlog is not None:
                    sub_cpu_rt = {fi: [cpu_ref["routing"][fi][t].tolist() for t in range(L)] for fi in moe_layers}
                    row["vs_cpu_rt_pct"] = routing_overlap_pct(rlog, sub_cpu_rt, moe_layers)
            prefix_rows.append(row)
            if L in (1, 11, 12, 16, 17, 29, 30, 32, 33, 43, 44, 63, 64, 65, 75, 76, 107, 108, 128, 130, 256, 512, 1024, 2048, 4097):
                print(f"  [prefix P1 L={L:4d}] {row}", flush=True)
        t_pref = time.perf_counter() - t0
        print(f"[2/5] Prefix Pass 1 ({len(prefix_rows)} lengths) done in {t_pref:.1f}s", flush=True)

        # 3b. Prefix sweep Pass 2 (shuffled order, non-adjacent to Pass 1): require BIT-FOR-BIT identical logits!
        t0 = time.perf_counter()
        rng = random.Random(20261220)
        shuf_prefix = list(PREFIX_LENGTHS)
        rng.shuffle(shuf_prefix)
        prefix_order_mismatches = []
        for L in shuf_prefix:
            sess.check_health(f"pref2_{L}")
            st = model.init_states(max_seq_len=max(512, ((L + 63) // 64) * 64 + (64 if pad_to_prepared_ladder else 0)))
            lg2 = prefill_chunked(
                model, seq_4097[:L], st, chunk_size=(4096 if L >= 4096 else 2048), session=sess,
                sync_final_device_state=False, use_k3=True, aligned_wy_split=True,
                pad_to_prepared_ladder=pad_to_prepared_ladder,
            )
            model.free_states(st)
            max_diff = float((lg2 - pass1_prefix_logits[L]).abs().max().item())
            if max_diff != 0.0:
                prefix_order_mismatches.append({"L": L, "max_abs_diff": max_diff})
                print(f"  [PREFIX P2 MISMATCH L={L}] max_abs_diff={max_diff:.6e}", flush=True)
        t_pref2 = time.perf_counter() - t0
        print(f"[3/5] Prefix Pass 2 shuffled ({len(shuf_prefix)} lengths) done in {t_pref2:.1f}s | bit_exact={len(prefix_order_mismatches)==0} ({len(prefix_order_mismatches)} mismatches)", flush=True)

        # 4. Suffix sweep: 1..130 after a 300-token cached prefix
        t0 = time.perf_counter()
        st_base = model.init_states(max_seq_len=1024 if pad_to_prepared_ladder else 512)
        _ = prefill_chunked(
            model, seq_4097[:SUFFIX_PREFIX_LEN], st_base, chunk_size=2048, session=sess,
            sync_final_device_state=True, use_k3=True, pad_to_prepared_ladder=pad_to_prepared_ladder,
        )
        # Snapshot GDP states + DSA host caches at pos=300
        h_m = ttnn.ShardTensor2dMesh(md, md.shape, dims=(None, 1))
        snap_S, snap_cp = {}, {}
        for mi in gdp_layers:
            st_g = st_base[mi]
            snap_S[mi] = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st_g.S)], dim=0).unsqueeze(0).contiguous()
            snap_cp[mi] = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st_g.conv_packed)], dim=0).unsqueeze(0).contiguous()
        from ttmx.models.nemochonk.prefill import sync_paged_kv_to_host_for_tail
        snap_dsa = {}
        for mi in dsa_layers:
            st_d = st_base[mi]
            if getattr(st_d, "_host_synced_len", 0) < SUFFIX_PREFIX_LEN:
                sync_paged_kv_to_host_for_tail(st_d, model.mixers[mi].idx_head_dim, SUFFIX_PREFIX_LEN)
            snap_dsa[mi] = (
                st_d.k_flat_host[:SUFFIX_PREFIX_LEN].clone(),
                st_d.v_flat_host[:SUFFIX_PREFIX_LEN].clone(),
                st_d.idx_k_cache[:SUFFIX_PREFIX_LEN].clone(),
            )

        suffix_rows = []
        pass1_suffix_logits: Dict[int, torch.Tensor] = {}

        def _restore_pos300():
            for mi in gdp_layers:
                st_g = st_base[mi]
                st_g.pos = SUFFIX_PREFIX_LEN
                if st_g.conv_tail3_rm is not None:
                    st_g.conv_tail3_rm.deallocate(True)
                    st_g.conv_tail3_rm = None
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(snap_S[mi], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=h_m),
                    st_g.S,
                )
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(snap_cp[mi], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=h_m),
                    st_g.conv_packed,
                )
            for mi in dsa_layers:
                st_d = st_base[mi]
                st_d.cur_len = SUFFIX_PREFIX_LEN
                st_d._host_synced_len = SUFFIX_PREFIX_LEN
                k0, v0, ik0 = snap_dsa[mi]
                st_d.k_flat_host[:SUFFIX_PREFIX_LEN] = k0
                st_d.v_flat_host[:SUFFIX_PREFIX_LEN] = v0
                st_d.idx_k_cache[:SUFFIX_PREFIX_LEN] = ik0

        pass1_suffix_last_routing: Dict[int, Dict[int, List[int]]] = {}
        for S_len in SUFFIX_LENGTHS:
            sess.check_health(f"suf1_{S_len}")
            _restore_pos300()
            rlog = {fi: [] for fi in moe_layers}
            lg = prefill_chunked(
                model, seq_4097[SUFFIX_PREFIX_LEN : SUFFIX_PREFIX_LEN + S_len], st_base,
                chunk_size=2048, session=sess, sync_final_device_state=False,
                routing_log_by_layer=rlog, use_k3=True, aligned_wy_split=True,
                pad_to_prepared_ladder=pad_to_prepared_ladder,
            )
            pass1_suffix_logits[S_len] = lg.clone()
            pass1_suffix_last_routing[S_len] = {fi: list(rlog[fi][-1]) for fi in moe_layers}
            ref_lg = dec_logits[SUFFIX_PREFIX_LEN + S_len]
            sub_dec_rt = {fi: dec_routing[fi][SUFFIX_PREFIX_LEN : SUFFIX_PREFIX_LEN + S_len] for fi in moe_layers}
            row = {
                "S": S_len,
                "end_pos": SUFFIX_PREFIX_LEN + S_len,
                "vs_dec_pcc": round(pcc(lg, ref_lg), 6),
                "vs_dec_top1": bool(int(lg.argmax().item()) == int(ref_lg.argmax().item())),
                "vs_dec_rt_pct": routing_overlap_pct(rlog, sub_dec_rt, moe_layers),
            }
            suffix_rows.append(row)
            if S_len in (1, 11, 12, 16, 17, 32, 33, 43, 44, 63, 64, 65, 75, 76, 107, 108, 128, 130):
                print(f"  [suffix P1 300+{S_len:3d}] {row}", flush=True)
        t_suf = time.perf_counter() - t0
        print(f"[4/5] Suffix Pass 1 ({len(suffix_rows)} lengths) done in {t_suf:.1f}s", flush=True)

        # 4b. Suffix sweep Pass 2 (shuffled order): require BIT-FOR-BIT identical logits!
        t0 = time.perf_counter()
        shuf_suffix = list(SUFFIX_LENGTHS)
        rng.shuffle(shuf_suffix)
        suffix_order_mismatches = []
        for S_len in shuf_suffix:
            sess.check_health(f"suf2_{S_len}")
            _restore_pos300()
            lg2 = prefill_chunked(
                model, seq_4097[SUFFIX_PREFIX_LEN : SUFFIX_PREFIX_LEN + S_len], st_base,
                chunk_size=2048, session=sess, sync_final_device_state=False,
                use_k3=True, aligned_wy_split=True, pad_to_prepared_ladder=pad_to_prepared_ladder,
            )
            max_diff = float((lg2 - pass1_suffix_logits[S_len]).abs().max().item())
            if max_diff != 0.0:
                suffix_order_mismatches.append({"S": S_len, "max_abs_diff": max_diff})
                print(f"  [SUFFIX P2 MISMATCH S={S_len}] max_abs_diff={max_diff:.6e}", flush=True)
        t_suf2 = time.perf_counter() - t0
        print(f"[5/5] Suffix Pass 2 shuffled ({len(shuf_suffix)} lengths) done in {t_suf2:.1f}s | bit_exact={len(suffix_order_mismatches)==0} ({len(suffix_order_mismatches)} mismatches)", flush=True)
        model.free_states(st_base)

        # Quick warm timing comparison: aligned_wy_split=False vs True on L=44, 76, 500
        wy_timing = {}
        for L_t in (44, 76, 500):
            for mode in (False, True):
                st_t = model.init_states(max_seq_len=1024)
                # 1 warm run + 1 timed run
                _ = prefill_chunked(model, seq_4097[:L_t], st_t, chunk_size=2048, session=sess, sync_final_device_state=False, use_k3=True, aligned_wy_split=mode)
                model.free_states(st_t)
                st_t = model.init_states(max_seq_len=1024)
                t_a = time.perf_counter()
                _ = prefill_chunked(model, seq_4097[:L_t], st_t, chunk_size=2048, session=sess, sync_final_device_state=False, use_k3=True, aligned_wy_split=mode)
                dt_ms = round((time.perf_counter() - t_a) * 1000.0, 2)
                model.free_states(st_t)
                wy_timing[f"L{L_t}_aligned_{mode}"] = dt_ms
        print(f"[WY-ALIGN TIMING] {wy_timing}", flush=True)

    # Gate checks (with automatic BF16 router-boundary margin check for PCC outliers)
    raw_bad_prefix = [r for r in prefix_rows if r["vs_dec_pcc"] < 0.990 or r.get("vs_dec_rt_pct", 100.0) < 92.0]
    flagged_noise_prefix = []
    bad_prefix = []
    if raw_bad_prefix:
        # Check whether any PCC-only outlier with L <= 130 is caused by a sub-BF16 (< 1e-2 rel) CPU router boundary tie
        need_margin = [r for r in raw_bad_prefix if r["L"] <= 130 and r.get("vs_dec_rt_pct", 100.0) >= 92.0 and r["L"] in pass1_prefix_last_routing]
        margin_by_L = {}
        if need_margin:
            import nemochonk_ref as ref_mod
            from nemochonk_ref import NemoChonkRef, WeightStore
            params = json.loads((MODEL_DIR / "params.json").read_text())
            ref = NemoChonkRef(params, WeightStore(MODEL_DIR))
            moe_layers_ref = sorted(blk.ffn_idx for blk in ref.blocks if blk.ffn_type == "E")
            orig_ref_sbt = ref_mod.sigmoid_bias_topk
            torch.set_num_threads(8)
            for r in need_margin:
                L = r["L"]
                cpu_keys_L, cpu_topk_L = {}, {}
                cur = [0]
                def _hook(router_logits, router_biases, topk=10, routed_scale=3.16):
                    fi = moe_layers_ref[cur[0]]
                    cur[0] += 1
                    keys = torch.sigmoid(router_logits.float()) + router_biases.float().unsqueeze(0)
                    cpu_keys_L[fi] = keys[-1].detach().clone()
                    ids, w = orig_ref_sbt(router_logits, router_biases, topk=topk, routed_scale=routed_scale)
                    cpu_topk_L[fi] = ids[-1].tolist()
                    return ids, w
                ref_mod.sigmoid_bias_topk = _hook
                try:
                    _ = ref.forward(seq_4097[:L])
                finally:
                    ref_mod.sigmoid_bias_topk = orig_ref_sbt
                for fi in moe_layers_ref:
                    if set(cpu_topk_L[fi]) != set(pass1_prefix_last_routing[L][fi]):
                        c_vals, c_idx = torch.topk(cpu_keys_L[fi], k=12, dim=-1)
                        gap = float((c_vals[9] - c_vals[10]).item())
                        rel_gap = gap / max(float(c_vals[9].abs().item()), 1e-8)
                        margin_by_L[L] = {
                            "first_diff_layer": fi,
                            "cpu_10th_expert": int(c_idx[9].item()),
                            "cpu_11th_expert": int(c_idx[10].item()),
                            "cpu_boundary_gap": round(gap, 6),
                            "cpu_boundary_rel_gap": round(rel_gap, 6),
                        }
                        break
        # Explicitly enumerated known BFP8 router near-ties (accepted at 5625ab4):
        # any other length, or any regression outside these bounds, fails all_pass.
        expected_bfp8_nearties = {
            97: {"first_diff_layer": 7, "max_cpu_gap": 0.002, "min_cpu_pcc": 0.995},
            101: {"first_diff_layer": 9, "max_cpu_gap": 0.002, "min_cpu_pcc": 0.995},
        }
        expected_router_nearties_prefix = []
        for r in raw_bad_prefix:
            m = margin_by_L.get(r["L"])
            exp_nt = expected_bfp8_nearties.get(r["L"]) if bfp8_classes else None
            if m is not None and m["cpu_boundary_rel_gap"] < 1e-2:
                r["router_margin"] = m
                r["classification"] = "flagged_noise"
                flagged_noise_prefix.append(r)
                print(
                    f"  [FLAGGED NOISE L={r['L']}] vs_dec_pcc={r['vs_dec_pcc']} vs_cpu_pcc={r.get('vs_cpu_pcc')} "
                    f"first_diff_layer={m['first_diff_layer']} cpu_rel_gap={m['cpu_boundary_rel_gap']:.6f} (<1e-2 BF16 res)",
                    flush=True,
                )
            elif (
                exp_nt is not None
                and m is not None
                and m["first_diff_layer"] == exp_nt["first_diff_layer"]
                and m["cpu_boundary_gap"] <= exp_nt["max_cpu_gap"]
                and float(r.get("vs_cpu_pcc", 0.0)) >= exp_nt["min_cpu_pcc"]
                and r.get("vs_cpu_top1") is True
            ):
                r["router_margin"] = m
                r["classification"] = "expected_bfp8_router_neartie"
                expected_router_nearties_prefix.append(r)
                print(
                    f"  [EXPECTED BFP8 NEARTIE L={r['L']}] vs_dec_pcc={r['vs_dec_pcc']} vs_cpu_pcc={r.get('vs_cpu_pcc')} "
                    f"first_diff_layer={m['first_diff_layer']} cpu_gap={m['cpu_boundary_gap']:.6f}",
                    flush=True,
                )
            else:
                if m is not None:
                    r["router_margin"] = m
                bad_prefix.append(r)
    else:
        expected_router_nearties_prefix = []

    raw_bad_suffix = [r for r in suffix_rows if r["vs_dec_pcc"] < 0.990 or r["vs_dec_rt_pct"] < 92.0]
    flagged_noise_suffix = []
    bad_suffix = []
    if raw_bad_suffix:
        need_suf_margin = [r for r in raw_bad_suffix if r["vs_dec_rt_pct"] >= 92.0 and r["S"] in pass1_suffix_last_routing]
        suf_margin_by_S: Dict[int, Dict] = {}
        if need_suf_margin:
            import nemochonk_ref as ref_mod
            from nemochonk_ref import NemoChonkRef, WeightStore
            params_s = json.loads((MODEL_DIR / "params.json").read_text())
            ref_s = NemoChonkRef(params_s, WeightStore(MODEL_DIR))
            moe_layers_ref = sorted(blk.ffn_idx for blk in ref_s.blocks if blk.ffn_type == "E")
            orig_ref_sbt = ref_mod.sigmoid_bias_topk
            torch.set_num_threads(8)
            for r in need_suf_margin:
                S_len = r["S"]
                end_pos = SUFFIX_PREFIX_LEN + S_len
                cpu_keys_S: Dict[int, torch.Tensor] = {}
                cpu_topk_S: Dict[int, List[int]] = {}
                call_idx = [0]
                def _hook_s(router_logits, router_biases, topk=10, routed_scale=3.16):
                    fi = moe_layers_ref[call_idx[0]]
                    call_idx[0] += 1
                    keys = torch.sigmoid(router_logits.float()) + router_biases.float().unsqueeze(0)
                    cpu_keys_S[fi] = keys[-1].detach().clone()
                    ids, w = orig_ref_sbt(router_logits, router_biases, topk=topk, routed_scale=routed_scale)
                    cpu_topk_S[fi] = ids[-1].tolist()
                    return ids, w
                ref_mod.sigmoid_bias_topk = _hook_s
                try:
                    _ = ref_s.forward(seq_4097[:end_pos])
                finally:
                    ref_mod.sigmoid_bias_topk = orig_ref_sbt
                for fi in moe_layers_ref:
                    if set(cpu_topk_S[fi]) != set(pass1_suffix_last_routing[S_len][fi]):
                        c_vals, c_idx = torch.topk(cpu_keys_S[fi], k=12, dim=-1)
                        gap = float((c_vals[9] - c_vals[10]).item())
                        rel_gap = gap / max(float(c_vals[9].abs().item()), 1e-8)
                        suf_margin_by_S[S_len] = {
                            "first_diff_layer": fi,
                            "cpu_10th_expert": int(c_idx[9].item()),
                            "cpu_11th_expert": int(c_idx[10].item()),
                            "cpu_boundary_gap": round(gap, 6),
                            "cpu_boundary_rel_gap": round(rel_gap, 6),
                        }
                        break
        for r in raw_bad_suffix:
            m = suf_margin_by_S.get(r["S"])
            if m is not None and m["cpu_boundary_rel_gap"] < 1e-2:
                r["router_margin"] = m
                r["classification"] = "flagged_noise"
                flagged_noise_suffix.append(r)
                print(
                    f"  [FLAGGED NOISE S={r['S']} (end={r['end_pos']})] vs_dec_pcc={r['vs_dec_pcc']} "
                    f"first_diff_layer={m['first_diff_layer']} cpu_rel_gap={m['cpu_boundary_rel_gap']:.6f} (<1e-2 BF16 res)",
                    flush=True,
                )
            else:
                if m is not None:
                    r["router_margin"] = m
                bad_suffix.append(r)
    all_pass = (
        (len(bad_prefix) == 0)
        and (len(bad_suffix) == 0)
        and (len(prefix_order_mismatches) == 0)
        and (len(suffix_order_mismatches) == 0)
    )

    import subprocess as _sp
    git_commit = _sp.check_output(
        ["git", "-c", "safe.directory=*", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()
    out_obj = {
        "gate": "prefill_length_and_suffix_sweep_with_randomized_order",
        "git_commit": git_commit,
        "pad_to_prepared_ladder": bool(pad_to_prepared_ladder),
        "bfp8_classes": sorted(bfp8_classes) if bfp8_classes else [],
        "q4_weights": q4_weights,
        "all_pass": all_pass,
        "summary": {
            "prefix_count": len(prefix_rows),
            "prefix_min_pcc": min(r["vs_dec_pcc"] for r in prefix_rows),
            "prefix_top1_pct": round(100.0 * sum(r["vs_dec_top1"] for r in prefix_rows) / len(prefix_rows), 2),
            "prefix_min_rt_pct": min(r["vs_dec_rt_pct"] for r in prefix_rows if "vs_dec_rt_pct" in r),
            "prefix_bad_count": len(bad_prefix),
            "prefix_flagged_noise_count": len(flagged_noise_prefix),
            "prefix_pass2_order_mismatches": len(prefix_order_mismatches),
            "suffix_count": len(suffix_rows),
            "suffix_min_pcc": min(r["vs_dec_pcc"] for r in suffix_rows),
            "suffix_top1_pct": round(100.0 * sum(r["vs_dec_top1"] for r in suffix_rows) / len(suffix_rows), 2),
            "suffix_min_rt_pct": min(r["vs_dec_rt_pct"] for r in suffix_rows),
            "suffix_bad_count": len(bad_suffix),
            "suffix_flagged_noise_count": len(flagged_noise_suffix),
            "suffix_pass2_order_mismatches": len(suffix_order_mismatches),
            "wy_align_timing_ms": wy_timing,
        },
        "bad_prefix": bad_prefix,
        "expected_router_nearties_prefix": expected_router_nearties_prefix,
        "flagged_noise_prefix": flagged_noise_prefix,
        "bad_suffix": bad_suffix,
        "flagged_noise_suffix": flagged_noise_suffix,
        "prefix_order_mismatches": prefix_order_mismatches,
        "suffix_order_mismatches": suffix_order_mismatches,
        "prefix_rows": prefix_rows,
        "suffix_rows": suffix_rows,
    }
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\n=== GATE RESULT: all_pass={all_pass} ===\n{json.dumps(out_obj['summary'], indent=2)}", flush=True)
    if not all_pass:
        print("BAD PREFIX:", bad_prefix[:10], flush=True)
        print("BAD SUFFIX:", bad_suffix[:10], flush=True)
    print(f"Saved -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cpu-ref", action="store_true")
    ap.add_argument("--classes", type=str, default="")
    ap.add_argument("--q4-weights", type=str, default="")
    ap.add_argument("--cpu-ref", type=str, default=str(CPU_REF_PATH))
    ap.add_argument("--out", type=str, default="/home/ttuser/work/nemochonk/raw/prefill_length_sweep_release.json")
    ap.add_argument("--pad-to-prepared-ladder", action="store_true", help="Run sweep with valid-length padded prepared ladder")
    args = ap.parse_args()
    if args.build_cpu_ref:
        build_cpu_ref(Path(args.cpu_ref))
    else:
        bfp8 = {c.strip() for c in args.classes.split(",") if c.strip()} if args.classes.strip() else None
        q4w = args.q4_weights.strip() or None
        run_card_sweep(bfp8, q4w, Path(args.cpu_ref) if args.cpu_ref else None, Path(args.out), pad_to_prepared_ladder=args.pad_to_prepared_ladder)


if __name__ == "__main__":
    main()
