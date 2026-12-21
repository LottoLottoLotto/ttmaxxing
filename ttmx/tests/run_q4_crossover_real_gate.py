#!/usr/bin/env python3
"""Non-vacuous Q4 MTP Ladder Crossover Gate (pinned & cand, max_seq_len=33024).

Verifies:
  1. Real-text 2,040-token prompt crossing 2,048:
     - 3-way 32-token generation: plain M=1 == K=3 ladder == K=3 forced-full
     - Per-step draft logits max_abs == 0.0 across boundary (pos 2046..2049), with std & top-5
     - Assertion rejecting degenerate logits (std < 1.0 or constant top-1 across checked positions)
  2. Negative control: deliberately running mtp_step_b2048 at pos=2049 vs full mtp_step MUST disagree
     (max_abs > 1e-3), proving the gate has teeth.
  3. Real-text 8,184-token prompt crossing 8,192:
     - 3-way 32-token generation: plain M=1 == K=3 ladder == K=3 forced-full
     - Per-step draft logits max_abs == 0.0 across boundary (pos 8190..8193), non-degenerate
  4. Prefix-reuse cross-bucket restore:
     - Original prefix at L=1,984 (bucket b2048) -> suffix +256 tokens -> lands at L=2,240 (bucket b8192)
     - 32-token K=3 ladder continuation 100% identical to fresh L=2,240 run.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")
STEP6A_PROMPTS = Path("/home/ttuser/work/scratch/step6a_prompts.json")
MAX_SEQ = 33024


def _prefill_real(sr: NemoChonkSpecRunner, seq: list[int]) -> int:
    """Prefill real prompt via chunked prefill + real MTP KV population, returning first generated token."""
    sr.reset_states()
    lg, _, _ = sr.prefill_chunked_suffix(
        seq, chunk_size=2048, return_last_h_norm=True, compute_logits=True, aligned_wy_split=True,
    )
    first_tok = int(lg.float().reshape(-1).argmax().item())
    # Populate MTP KV with real tokens so MTP attention has real non-zero K/V across all positions!
    # Seed mtp_h_in from the real last h_norm produced by prefill_chunked_suffix
    sr._set_mtp_h_from_m1()
    for pos in range(len(seq) - 1):
        sr.step_mtp_kv_only(seq[pos + 1], pos)
    return first_tok


def _gen_plain(sr: NemoChonkSpecRunner, seq: list[int], n_new: int = 32) -> list[int]:
    t0 = _prefill_real(sr, seq)
    out = [t0]
    for s in range(n_new - 1):
        if out[-1] == 2:
            break
        nxt, _ = sr.step_m1(out[-1], len(seq) + s, return_logits=False)
        out.append(nxt)
    return out


def _gen_k3(sr: NemoChonkSpecRunner, seq: list[int], n_new: int = 32, force_full: bool = False) -> list[int]:
    t0 = _prefill_real(sr, seq)
    orig_buckets = list(sr._mtp_captured_buckets)
    if force_full:
        sr._mtp_captured_buckets = []
    try:
        out = [t0]
        cur_tok = t0
        cpos = len(seq)
        while len(out) < n_new and out[-1] != 2:
            drafts = []
            d_in = cur_tok
            for di in range(3):
                dt = sr.step_mtp(d_in, cpos - 1 + di)
                drafts.append(dt)
                d_in = dt
            top1s, _ = sr.step_verify_M([cur_tok] + drafts, cpos, 4, return_logits=False)
            n_acc = 0
            for di in range(3):
                if top1s[di] == drafts[di]:
                    n_acc += 1
                else:
                    break
            committed = drafts[:n_acc] + [top1s[n_acc]]
            if n_acc < 3:
                sr.rollback_gdp(n_acc)
            for tk in committed:
                out.append(tk)
                if tk == 2 or len(out) >= n_new:
                    break
            sr._set_mtp_h_from_verify(4, n_acc)
            cur_tok = committed[-1]
            cpos += n_acc + 1
        return out
    finally:
        sr._mtp_captured_buckets = orig_buckets


def _step_mtp_logits(sr: NemoChonkSpecRunner, tid: int, pos: int, tname: str, lm_head_w_cpu: torch.Tensor):
    th = ttnn.from_torch(torch.tensor([[tid]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=sr.rep)
    ttnn.copy_host_to_device_tensor(th, sr.mtp_tok)
    ttnn.copy_host_to_device_tensor(sr._get_pos_h(pos), sr.mtp_pos)
    ttnn.copy_host_to_device_tensor(sr._get_pos_f(pos), sr.mtp_pos_f)
    sr.sess.execute_trace(tname, cq_id=0, blocking=True)
    # Read real post-mtp_norm hidden state [3072] from sr.mtp_h_out and project via exact output.weight
    h_out = ttnn.to_torch(ttnn.get_device_tensors(sr.mtp_h_out)[0])[0, 0, 0, :].float().cpu()
    lg = h_out @ lm_head_w_cpu.T
    return lg, h_out


def _check_boundary(sr: NemoChonkSpecRunner, lm_head_w_cpu: torch.Tensor, seq_full: list[int], prefill_len: int, check_positions: list[tuple[int, str]], neg_ctrl: tuple[int, str] | None = None) -> dict:
    seq = seq_full[:prefill_len]
    plain_toks = _gen_plain(sr, seq, n_new=32)
    lad_toks = _gen_k3(sr, seq, n_new=32, force_full=False)
    full_toks = _gen_k3(sr, seq, n_new=32, force_full=True)
    three_way_eq = (plain_toks == lad_toks == full_toks)
    print(f"[Boundary L={prefill_len}] 3-way 32-tok exact={three_way_eq} first8={plain_toks[:8]}", flush=True)

    # Per-step draft logits comparison across the exact bucket boundary using REAL hidden states from M=1
    _prefill_real(sr, seq)
    # Advance step_m1 + step_mtp_kv_only up to check_positions[0][0] so every position has real hidden states!
    cpos = prefill_len
    cur_t = plain_toks[0]
    first_chk = check_positions[0][0]
    while cpos - 1 < first_chk:
        nxt, _ = sr.step_m1(cur_t, cpos, return_logits=False)
        sr._set_mtp_h_from_m1()
        sr.step_mtp_kv_only(nxt, cpos - 1)
        cur_t = nxt
        cpos += 1

    per_pos = {}
    top1_seen = set()
    for pos, bname in check_positions:
        # Advance M=1 to get real hidden state for this position
        nxt, _ = sr.step_m1(cur_t, pos + 1, return_logits=False)
        sr._set_mtp_h_from_m1()
        h_real = ttnn.to_torch(ttnn.get_device_tensors(sr.mtp_h_in)[0]).clone()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(h_real, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=sr.rep), sr.mtp_h_in)
        lg_b, h_b = _step_mtp_logits(sr, nxt, pos, bname, lm_head_w_cpu)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(h_real, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=sr.rep), sr.mtp_h_in)
        lg_f, h_f = _step_mtp_logits(sr, nxt, pos, "mtp_step", lm_head_w_cpu)
        diff = float((lg_b - lg_f).abs().max().item())
        h_diff = float((h_b - h_f).abs().max().item())
        std = float(lg_f.std().item())
        top5 = torch.topk(lg_f, 5).indices.tolist()
        top1_seen.add(top5[0])
        per_pos[f"pos_{pos}_{bname}"] = {
            "max_abs": diff,
            "h_out_max_abs": h_diff,
            "logits_std": round(std, 4),
            "top5": top5,
            "exact": (diff == 0.0 and h_diff == 0.0 and std >= 1.0),
        }
        print(f"  [pos={pos} {bname}] diff={diff:.3e} std={std:.3f} top5={top5}", flush=True)
        cur_t = nxt

    non_degenerate = (len(top1_seen) > 1 and all(v["logits_std"] >= 1.0 for v in per_pos.values()))
    out = {
        "prefill_len": prefill_len,
        "three_way_32tok_eq": three_way_eq,
        "first_8_toks": plain_toks[:8],
        "per_pos": per_pos,
        "distinct_top1_count": len(top1_seen),
        "non_degenerate": non_degenerate,
    }

    # Negative control: deliberately use too-small bucket at pos > bucket_len!
    if neg_ctrl is not None:
        npos, bad_bname = neg_ctrl
        nxt, _ = sr.step_m1(cur_t, npos + 1, return_logits=False)
        sr._set_mtp_h_from_m1()
        h_real = ttnn.to_torch(ttnn.get_device_tensors(sr.mtp_h_in)[0]).clone()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(h_real, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=sr.rep), sr.mtp_h_in)
        lg_bad, _ = _step_mtp_logits(sr, nxt, npos, bad_bname, lm_head_w_cpu)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(h_real, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=sr.rep), sr.mtp_h_in)
        lg_ref, _ = _step_mtp_logits(sr, nxt, npos, "mtp_step", lm_head_w_cpu)
        neg_diff = float((lg_bad - lg_ref).abs().max().item())
        out["negative_control"] = {
            "pos": npos,
            "wrong_bucket": bad_bname,
            "max_abs_vs_full": round(neg_diff, 5),
            "detected_mismatch": bool(neg_diff > 1e-3),
        }
        print(f"  [NEGATIVE CONTROL pos={npos} {bad_bname}] max_abs={neg_diff:.5f} detected={neg_diff > 1e-3}", flush=True)

    out["pass"] = (
        three_way_eq
        and non_degenerate
        and all(v["exact"] for v in per_pos.values())
        and (out.get("negative_control", {}).get("detected_mismatch", True))
    )
    return out


def main() -> int:
    pin = sys.argv[1] if len(sys.argv) > 1 else "pinned"
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/q4_crossover_real_{pin}.json")
    s6 = json.loads(STEP6A_PROMPTS.read_text())
    seq_16k = (s6["seq_8k"] * 2)[:16384]

    res = {"pin": pin, "max_seq_len": MAX_SEQ}
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=600) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=MAX_SEQ,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=MAX_SEQ, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=MAX_SEQ, verify_widths=(2, 4))
        lm_head_w_cpu = m.store.get("output.weight").float().cpu()

        # 1. 2,048 boundary + negative control (b2048 at pos 2050)
        res["boundary_2048"] = _check_boundary(
            sr, lm_head_w_cpu, seq_16k, 2040,
            [(2046, "mtp_step_b2048"), (2047, "mtp_step_b2048"), (2048, "mtp_step_b8192"), (2049, "mtp_step_b8192")],
            neg_ctrl=(2050, "mtp_step_b2048"),
        )

        # 2. 8,192 boundary
        res["boundary_8192"] = _check_boundary(
            sr, lm_head_w_cpu, seq_16k, 8184,
            [(8190, "mtp_step_b8192"), (8191, "mtp_step_b8192"), (8192, "mtp_step"), (8193, "mtp_step")],
            neg_ctrl=None,
        )

        # 3. Prefix-reuse cross-bucket restore: snapshot at L=1,984 (b2048) -> +256 suffix -> L=2,240 (b8192)
        fresh_2240 = _gen_k3(sr, seq_16k[:2240], n_new=32, force_full=False)
        sr.reset_states()
        sr.prefill_chunked_suffix(seq_16k[:1984], chunk_size=1984, return_last_h_norm=True, compute_logits=False, aligned_wy_split=True)
        sess.release_all_traces()
        sr.snapshot_gdp_on_device()
        sr.recapture_traces(preserve_state=True)
        # Clobber GDP state with 16 tokens from elsewhere, then restore snapshot and run 256-token suffix landing in b8192!
        for i_c in range(16):
            sr.step_m1(seq_16k[5000 + i_c], 1984 + i_c, return_logits=False)
        sess.release_all_traces()
        sr.restore_gdp_on_device(1984)
        sr.recapture_traces(preserve_state=True)
        lg_suf, _, _ = sr.prefill_chunked_suffix(
            seq_16k[1984:2240], chunk_size=256, return_last_h_norm=True, compute_logits=True, aligned_wy_split=True,
        )
        t0_suf = int(lg_suf.float().reshape(-1).argmax().item())
        sr._set_mtp_h_from_m1()
        for pos in range(2239):
            sr.step_mtp_kv_only(seq_16k[pos + 1], pos)
        out_suf = [t0_suf]
        cur_t, cpos = t0_suf, 2240
        while len(out_suf) < 32 and out_suf[-1] != 2:
            drafts = []
            d_in = cur_t
            for di in range(3):
                dt = sr.step_mtp(d_in, cpos - 1 + di)
                drafts.append(dt)
                d_in = dt
            top1s, _ = sr.step_verify_M([cur_t] + drafts, cpos, 4, return_logits=False)
            n_acc = 0
            for di in range(3):
                if top1s[di] == drafts[di]:
                    n_acc += 1
                else:
                    break
            committed = drafts[:n_acc] + [top1s[n_acc]]
            if n_acc < 3:
                sr.rollback_gdp(n_acc)
            for tk in committed:
                out_suf.append(tk)
                if tk == 2 or len(out_suf) >= 32:
                    break
            sr._set_mtp_h_from_verify(4, n_acc)
            cur_t = committed[-1]
            cpos += n_acc + 1
        cross_bucket_eq = (out_suf == fresh_2240)
        res["prefix_cross_bucket_1984_to_2240"] = {
            "exact_32tok": cross_bucket_eq,
            "fresh_first8": fresh_2240[:8],
            "restored_first8": out_suf[:8],
            "pass": cross_bucket_eq,
        }
        print(f"[Prefix cross-bucket 1984(b2048) -> 2240(b8192)] exact_32tok={cross_bucket_eq}", flush=True)

        sess.release_all_traces()
        m.deallocate()

    res["all_pass"] = (
        res["boundary_2048"]["pass"]
        and res["boundary_8192"]["pass"]
        and res["prefix_cross_bucket_1984_to_2240"]["pass"]
    )
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_path} -> all_pass={res['all_pass']}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
