#!/usr/bin/env python3
"""Pinpoint the exact first block & sublayer (0..39) where M=2 row 1 diverges from M=1
at pos0=55 on 'haiku' on candidate pin (where raw/p1_bisect_haiku_cand.json showed
pos 55 = 0.0 and pos 56 = 0.105511)."""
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
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")


def _read_row(md, t: ttnn.Tensor, row: int) -> torch.Tensor:
    s0 = ttnn.get_device_tensors(t)[0]
    return ttnn.to_torch(s0).float().reshape(-1, t.shape[-1])[row].cpu()


def main() -> int:
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    pids = [1, 3] + tok.encode_text("Write a 3-line haiku about autumn leaves.") + [4]
    out_path = Path("/home/ttuser/work/nemochonk/raw/p1_bisect_m2_layers_cand.json")

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=360) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=2048, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2,))

        # Get plain tokens up to gen idx 43 (pos 56)
        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(pids):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        plain = [cur]
        for s in range(44):
            cur, _ = sr.step_m1(cur, len(pids) + s, return_logits=False)
            plain.append(cur)

        seq_prefix = pids + plain[:41]  # len = 55 -> pos0 = 55
        v_toks = plain[41:43]           # [pos 55 token, pos 56 token]
        pos0 = len(seq_prefix)

        # Release traces so we can run untraced step-by-step and read per-block streams[0]
        sr.sess.release_all_traces()

        def run_m1_traced_streams(t_idx_list):
            sr.reset_states()
            for p_i, tid in enumerate(seq_prefix):
                sr._prepare_m1_inputs(tid, p_i)
                sr._run_m1_graph()
            # Step 0 (pos 55)
            sr._prepare_m1_inputs(v_toks[0], pos0)
            sr._run_m1_graph()
            # Step 1 (pos 56) — capture stream0 after each block!
            sr._prepare_m1_inputs(v_toks[1], pos0 + 1)
            out_snaps = {}
            # Run block by block manually using sr's exact m1 path
            m_ref = sr.model
            ttnn.embedding(sr.tok_m1, m_ref.emb_w, memory_config=ttnn.L1_MEMORY_CONFIG, output_tensor=sr.streams_m1[0])
            for s_i in (1, 2):
                ttnn.mul(sr.streams_m1[0], 0.0, output_tensor=sr.streams_m1[s_i])
            for bi in range(40):
                # Use the exact block runner from spec_runner? Easier: hook wide_read_norm or mixer!
                pass
            return out_snaps

        # Even cleaner: hook m.mixers[bi].forward_d3_inplace / forward_decode_step_traced / m.ffns[bi]
        # to record mixer_out and ffn_out on BOTH M=1 (at pos 56) and M=2 (row 1 = pos 56)!
        rec_m1 = {}
        rec_m2 = {}
        active = {"mode": None}

        for bi, mx in m.mixers.items():
            if hasattr(mx, "forward_d3_inplace"):
                orig = mx.forward_d3_inplace
                def _mk_gdp(idx, fn):
                    def _w(*a, **kw):
                        o = fn(*a, **kw)
                        if active["mode"] == "m1":
                            rec_m1[f"m{idx:02d}_gdp"] = _read_row(md, o, 0)
                        elif active["mode"] == "m2":
                            rec_m2[f"m{idx:02d}_gdp"] = _read_row(md, o, 1)
                        return o
                    return _w
                mx.forward_d3_inplace = _mk_gdp(bi, orig)
            elif hasattr(mx, "forward_verify_M_inplace"):
                orig_v = mx.forward_verify_M_inplace
                orig_1 = mx.forward_decode_inplace
                def _mk_dsa1(idx, fn):
                    def _w(*a, **kw):
                        o = fn(*a, **kw)
                        if active["mode"] == "m1":
                            rec_m1[f"m{idx:02d}_dsa"] = _read_row(md, o, 0)
                        return o
                    return _w
                def _mk_dsav(idx, fn):
                    def _w(*a, **kw):
                        o = fn(*a, **kw)
                        if active["mode"] == "m2":
                            rec_m2[f"m{idx:02d}_dsa"] = _read_row(md, o, 1)
                        return o
                    return _w
                mx.forward_decode_inplace = _mk_dsa1(bi, orig_1)
                mx.forward_verify_M_inplace = _mk_dsav(bi, orig_v)

        for bi, ffn in m.ffns.items():
            if hasattr(ffn, "forward_k1_verify_M_inplace"):
                orig1 = ffn.forward_k1_inplace
                origv = ffn.forward_k1_verify_M_inplace
                def _mk_moe1(idx, fn):
                    def _w(*a, **kw):
                        o = fn(*a, **kw)
                        if active["mode"] == "m1":
                            rec_m1[f"f{idx:02d}_moe"] = _read_row(md, o, 0)
                        return o
                    return _w
                def _mk_moev(idx, fn):
                    def _w(*a, **kw):
                        o = fn(*a, **kw)
                        if active["mode"] == "m2":
                            rec_m2[f"f{idx:02d}_moe"] = _read_row(md, o, 1)
                        return o
                    return _w
                ffn.forward_k1_inplace = _mk_moe1(bi, orig1)
                ffn.forward_k1_verify_M_inplace = _mk_moev(bi, origv)
            elif hasattr(ffn, "forward"):
                orig = ffn.forward
                def _mk_dns(idx, fn):
                    def _w(*a, **kw):
                        o = fn(*a, **kw)
                        if active["mode"] == "m1":
                            rec_m1[f"f{idx:02d}_dense"] = _read_row(md, o, 0)
                        elif active["mode"] == "m2":
                            rec_m2[f"f{idx:02d}_dense"] = _read_row(md, o, 1)
                        return o
                    return _w
                ffn.forward = _mk_dns(bi, orig)

        def prep_m1(tid: int, pos: int):
            th = ttnn.from_torch(torch.tensor([[tid]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=sr.rep)
            ttnn.copy_host_to_device_tensor(th, sr.tok_m1)
            ttnn.copy_host_to_device_tensor(sr._get_pos_h(pos), sr.pos_m1)
            ttnn.copy_host_to_device_tensor(sr._get_pos_f(pos), sr.pos_f_m1)

        def prep_v2(tids, start_pos: int):
            vb = sr.vbufs[2]
            th = ttnn.from_torch(torch.tensor([tids], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=sr.rep)
            ttnn.copy_host_to_device_tensor(th, vb["toks"])
            ttnn.copy_host_to_device_tensor(sr._get_pos_f(start_pos), vb["pos_f"])
            for r in range(2):
                ttnn.copy_host_to_device_tensor(sr._get_pos_h(start_pos + r), vb["pos_list"][r])

        # Replay M=1 up to pos 55, then record pos 56
        sr.reset_states()
        for p_i, tid in enumerate(seq_prefix):
            prep_m1(tid, p_i)
            sr._run_m1_graph()
        prep_m1(v_toks[0], pos0)
        sr._run_m1_graph()
        active["mode"] = "m1"
        prep_m1(v_toks[1], pos0 + 1)
        sr._run_m1_graph()
        ttnn.synchronize_device(md)
        active["mode"] = None

        # Replay M=1 up to pos 54, then record M=2 on [pos 55, pos 56]
        sr.reset_states()
        for p_i, tid in enumerate(seq_prefix):
            prep_m1(tid, p_i)
            sr._run_m1_graph()
        active["mode"] = "m2"
        prep_v2(v_toks, pos0)
        sr._run_verify_M_graph(2)
        ttnn.synchronize_device(md)
        active["mode"] = None

        diffs = []
        for k in rec_m1:
            if k in rec_m2:
                d = float((rec_m1[k] - rec_m2[k]).abs().max().item())
                diffs.append((k, round(d, 7)))
                if d > 0.0:
                    print(f"  DIFF {k:14s}: max_abs={d:.7f}", flush=True)
        first_nonzero = next(((k, d) for k, d in diffs if d > 0.0), None)
        print(f"FIRST NONZERO SUBLAYER: {first_nonzero}", flush=True)
        out_path.write_text(json.dumps({"pos0": pos0, "first_nonzero": first_nonzero, "all_diffs": diffs}, indent=2) + "\n")

        sr.close()
        mtp.deallocate()
        m.deallocate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
