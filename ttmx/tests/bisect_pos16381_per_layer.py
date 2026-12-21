#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""0(b) Per-layer bisect at pos=16381: find the exact first layer where traced decode
departs from sparse prefill (at L=16384, dec_vs_cpu=0.5424 vs pf_vs_cpu=0.8848)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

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

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"
CORPUS_FREEZE = Path("/home/ttuser/work/scratch/lc_semantics_corpus_v1.json")
OUT_JSON = Path("/home/ttuser/work/nemochonk/raw/bisect_pos16381_per_layer.json")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def main() -> int:
    corpus = json.loads(CORPUS_FREEZE.read_text())
    all_ids = corpus["ids"]
    L = 16384
    target_pos = 16381  # offset 13 in [16368..16383]
    offset_in_tail = target_pos - (L - 16)  # 13

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=360.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=33024, session=sess,
            use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=set(DEFAULT_BFP8_CLASSES), q4_weights_path=Q4_WEIGHTS,
        )
        mtp = MTPHeadTT(
            md, model.store, model.params, model.cfgs,
            model.emb_w, model.lm_head_w, model.pc_lm_head,
            max_seq_len=33024, k1_cache_dir=K1_CACHE, use_bfp8=True,
        )
        runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=33024, verify_widths=(2,))

        # 1. Sparse prefill of 0..16384 (2048 chunks), capturing stream[0] at target_pos (row 2045 of last 2048 chunk!)
        runner.reset_states()
        sess.release_all_traces()
        _ = prefill_chunked(
            model, all_ids[:14336], runner.states,
            chunk_size=2048, session=sess, sync_final_device_state=False,
            compute_logits=False, aligned_wy_split=True,
        )
        pf_acts = {}
        row_in_chunk = target_pos - 14336  # 2045

        def pf_hook(tag: str, t_tt, C: int):
            if tag.startswith("after_") or tag == "embed":
                v = ttnn.to_torch(ttnn.get_device_tensors(t_tt)[0])[0, 0, row_in_chunk, :].float().clone()
                pf_acts[tag] = v

        _ = prefill_chunked(
            model, all_ids[14336:16384], runner.states,
            chunk_size=2048, session=sess, sync_final_device_state=True,
            compute_logits=False, aligned_wy_split=True, layer_hook=pf_hook,
        )

        # 2. Prefill 0..16368, step_m1 16368..16380 (13 steps), then run pos=16381 UNTRACED with per-layer hook!
        runner.reset_states()
        sess.release_all_traces()
        _ = prefill_chunked(
            model, all_ids[:16368], runner.states,
            chunk_size=2048, session=sess, sync_final_device_state=True,
            compute_logits=False, aligned_wy_split=True,
        )
        runner.recapture_traces(preserve_state=True)
        for j in range(offset_in_tail):  # 0..12 -> pos 16368..16380
            runner.step_m1(int(all_ids[16368 + j]), 16368 + j, return_logits=False)
        ttnn.synchronize_device(md)
        sess.release_all_traces()

        # Run pos=16381 untraced using exact same _run_m1_graph ops with stream[0] capture after every mixer & ffn!
        from ttmx.blocks.ops import all_gather_tp
        tid = int(all_ids[target_pos])
        th = ttnn.from_torch(torch.tensor([[tid]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=runner.rep)
        ttnn.copy_host_to_device_tensor(th, runner.tok_m1)
        ttnn.copy_host_to_device_tensor(runner._get_pos_h(target_pos), runner.pos_m1)
        ttnn.copy_host_to_device_tensor(runner._get_pos_f(target_pos), runner.pos_f_m1)

        dec_acts = {}
        emb_sh = ttnn.embedding(runner.tok_m1, model.emb_w, layout=ttnn.TILE_LAYOUT)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, 1, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
        for i in range(3):
            ttnn.copy(emb_fp32, runner.streams_m1[i])
        emb_fp32.deallocate(True)
        dec_acts["embed"] = ttnn.to_torch(ttnn.get_device_tensors(runner.streams_m1[0])[0])[0, 0, 0, :].float().clone()

        dk = runner.d2_k[1]
        r1, w1, w2, in0, in1 = dk["r1"], dk["w1"], dk["w2"], dk["in0"], dk["in1"]
        pending_delta = None
        pending_wfacs = None
        pending_tag = None

        for blk in model.blocks:
            mi = blk.mixer_idx
            has_sc = (blk.ffn_type == "E")
            if pending_delta is None:
                r1.run(runner.streams_m1, model.attn_norm_w[mi], in0, model.attn_read_facs[mi])
                if has_sc:
                    r1.run(runner.streams_m1, model.sc_norm_w[blk.ffn_idx], in1, model.sc_read_facs[blk.ffn_idx])
            else:
                if has_sc:
                    fi_prev = blk.ffn_idx
                    w2.run(
                        runner.streams_m1, model.attn_norm_w[mi], in0, model.attn_read_facs[mi],
                        delta=pending_delta, write_facs=pending_wfacs,
                        w1=model.sc_norm_w[fi_prev], out1=in1, r1_facs=model.sc_read_facs[fi_prev],
                    )
                else:
                    w1.run(
                        runner.streams_m1, model.attn_norm_w[mi], in0, model.attn_read_facs[mi],
                        delta=pending_delta, write_facs=pending_wfacs,
                    )
                pending_delta.deallocate(False)
                dec_acts[pending_tag] = ttnn.to_torch(ttnn.get_device_tensors(runner.streams_m1[0])[0])[0, 0, 0, :].float().clone()
                pending_delta = None

            if blk.mixer_type == "M":
                mixer_out = model.mixers[mi].forward_d3_inplace(in0, runner.states[mi], 1, runner.k2_bufs[1], save_snaps=False)
            else:
                st = runner.states[mi]
                mixer_out = model.mixers[mi].forward_sparse_decode_inplace(
                    in0, st.k_cache_paged, st.v_cache_paged, st.idx_k_cache_paged,
                    1, [runner.pos_m1], [st.page_table], runner.pos_m1, st.page_table,
                    runner.lc1_bufs[1], kv_len_limit=None, layer_key=mi,
                )

            if blk.ffn_idx is not None:
                fi = blk.ffn_idx
                w1.run(
                    runner.streams_m1, model.ffn_norm_w[fi], in0, model.ffn_read_facs[fi],
                    delta=mixer_out, write_facs=model.attn_write_facs[mi],
                )
                mixer_out.deallocate(False)
                dec_acts[f"after_mixer_{mi}"] = ttnn.to_torch(ttnn.get_device_tensors(runner.streams_m1[0])[0])[0, 0, 0, :].float().clone()
                if blk.ffn_type == "-":
                    ffn_out = model.ffns[fi].forward(in0, cr2_k=runner.cr2_dense_k[1], cr2_out=runner.cr2_dense_out[1])
                else:
                    ffn_out = model.ffns[fi].forward_k1_inplace(in0, in1, runner.k1_bufs[1])
                pending_delta = ffn_out
                pending_wfacs = model.ffn_write_facs[fi]
                pending_tag = f"after_ffn_{fi}"
            else:
                pending_delta = mixer_out
                pending_wfacs = model.attn_write_facs[mi]
                pending_tag = f"after_mixer_{mi}"

        w1.run(
            runner.streams_m1, model.final_norm_w, runner.h_norm_m1, model.readout_facs,
            delta=pending_delta, write_facs=pending_wfacs,
        )
        pending_delta.deallocate(False)
        dec_acts[pending_tag] = ttnn.to_torch(ttnn.get_device_tensors(runner.streams_m1[0])[0])[0, 0, 0, :].float().clone()

        rows = []
        first_drop_099 = None
        for tag in pf_acts:
            if tag in dec_acts:
                p = pcc(dec_acts[tag], pf_acts[tag])
                ma = float((dec_acts[tag] - pf_acts[tag]).abs().max().item())
                r = {"tag": tag, "pcc": round(p, 6), "max_abs": round(ma, 4)}
                rows.append(r)
                if first_drop_099 is None and p < 0.99:
                    first_drop_099 = r
        out = {"target_pos": target_pos, "first_drop_below_099": first_drop_099, "rows": rows}
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
        print("FIRST DROP < 0.99:", first_drop_099, flush=True)
        for r in rows:
            if r["pcc"] < 0.998:
                print(" ", r, flush=True)
        runner.close(); mtp.deallocate(); model.deallocate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
