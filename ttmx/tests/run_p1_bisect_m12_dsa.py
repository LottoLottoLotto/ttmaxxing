#!/usr/bin/env python3
"""Dump every intermediate inside m12_dsa for M=1 (pos 56) vs M=2 (row 1 = pos 56) on cand."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.blocks.ops import all_reduce_tp
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")


def _t0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().cpu()


def main() -> int:
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    pids = [1, 3] + tok.encode_text("Write a 3-line haiku about autumn leaves.") + [4]

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=300) as sess:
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

        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(pids):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        plain = [cur]
        for s in range(44):
            cur, _ = sr.step_m1(cur, len(pids) + s, return_logits=False)
            plain.append(cur)

        seq_prefix = pids + plain[:41]
        v_toks = plain[41:43]
        pos0 = len(seq_prefix)
        sr.sess.release_all_traces()

        mx12 = m.mixers[12]
        cap = {"m1": {}, "m2": {}, "mode": None}
        orig_1 = mx12.forward_decode_inplace
        orig_v = mx12.forward_verify_M_inplace

        def _hook_1(x_bf16, state, pos_buf, mask_buf, kv_len_limit=None):
            if cap["mode"] != "m1":
                return orig_1(x_bf16, state, pos_buf, mask_buf, kv_len_limit=kv_len_limit)
            cfg = mx12.cfgs["hifi4_fp32"]
            cap["m1"]["x"] = _t0(x_bf16)[0, 0, 0]
            q_flat = ttnn.linear(x_bf16, mx12.wq, dtype=ttnn.float32, program_config=mx12.pc_wq, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg)
            k_tok = ttnn.linear(x_bf16, mx12.wk, dtype=ttnn.bfloat16, program_config=mx12.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            v_tok = ttnn.linear(x_bf16, mx12.wv, dtype=ttnn.bfloat16, program_config=mx12.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            cap["m1"]["q_flat"] = _t0(q_flat)[0, 0, 0]
            cap["m1"]["k_tok"] = _t0(k_tok)[0, 0, 0]
            cap["m1"]["v_tok"] = _t0(v_tok)[0, 0, 0]
            k_sh = ttnn.to_memory_config(k_tok, mx12.kv_sh_mem); v_sh = ttnn.to_memory_config(v_tok, mx12.kv_sh_mem)
            k_tok.deallocate(True); v_tok.deallocate(True)
            ttnn.experimental.paged_update_cache(state.k_cache_paged, k_sh, update_idxs_tensor=pos_buf, page_table=state.page_table)
            ttnn.experimental.paged_update_cache(state.v_cache_paged, v_sh, update_idxs_tensor=pos_buf, page_table=state.page_table)
            k_sh.deallocate(True); v_sh.deallocate(True)
            q_4h = ttnn.reshape(q_flat, (1, 1, mx12.n_heads, mx12.head_dim)); q_flat.deallocate(True)
            max_len = state.k_cache_paged.shape[0] * state.block_size
            k2 = ttnn.reshape(state.k_cache_paged, (1, 1, max_len, mx12.head_dim))
            v2 = ttnn.reshape(state.v_cache_paged, (1, 1, max_len, mx12.head_dim))
            cap["m1"]["k_cache_55_56"] = _t0(k2)[0, 0, 55:57]
            cap["m1"]["v_cache_55_56"] = _t0(v2)[0, 0, 55:57]
            kt = ttnn.transpose(k2, -2, -1)
            sc = ttnn.matmul(q_4h, kt, dtype=ttnn.float32, compute_kernel_config=cfg); q_4h.deallocate(True); kt.deallocate(True)
            cap["m1"]["sc"] = _t0(sc)[0, 0, :4, :]
            scs = ttnn.mul(sc, mx12.scale); sc.deallocate(True)
            scm = ttnn.add(scs, mask_buf); scs.deallocate(True)
            cap["m1"]["scm"] = _t0(scm)[0, 0, :4, :]
            pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
            cap["m1"]["pr"] = _t0(pr)[0, 0, :4, :]
            o_4h_f = ttnn.matmul(pr, v2, dtype=ttnn.float32, compute_kernel_config=cfg); pr.deallocate(True)
            cap["m1"]["o_4h_f"] = _t0(o_4h_f)[0, 0, :4]
            o_4h = ttnn.typecast(o_4h_f, ttnn.bfloat16); o_4h_f.deallocate(True)
            cap["m1"]["o_4h"] = _t0(o_4h)[0, 0, :4]
            o_flat = ttnn.reshape(o_4h, (1, 1, 1, mx12.n_heads * mx12.head_dim)); o_4h.deallocate(True)
            y_partial = ttnn.linear(o_flat, mx12.wo, dtype=ttnn.float32, program_config=mx12.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg); o_flat.deallocate(True)
            cap["m1"]["y_partial"] = _t0(y_partial)[0, 0, 0]
            out = all_reduce_tp(y_partial, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
            cap["m1"]["out"] = _t0(out)[0, 0, 0]
            return out

        def _hook_v(x_bf16, state, M, pos_bufs, mask_M_buf, kv_len_limit=None):
            if cap["mode"] != "m2":
                return orig_v(x_bf16, state, M, pos_bufs, mask_M_buf, kv_len_limit=kv_len_limit)
            cfg = mx12.cfgs["hifi4_fp32"]
            cap["m2"]["x"] = _t0(x_bf16)[0, 0, 1]
            q_flat = ttnn.linear(x_bf16, mx12.wq, dtype=ttnn.float32, program_config=mx12.pc_wq, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg)
            k_tok = ttnn.linear(x_bf16, mx12.wk, dtype=ttnn.bfloat16, program_config=mx12.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            v_tok = ttnn.linear(x_bf16, mx12.wv, dtype=ttnn.bfloat16, program_config=mx12.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            cap["m2"]["q_flat"] = _t0(q_flat)[0, 0, 1]
            cap["m2"]["k_tok"] = _t0(k_tok)[0, 0, 1]
            cap["m2"]["v_tok"] = _t0(v_tok)[0, 0, 1]
            for r in range(M):
                kr = ttnn.slice(k_tok, [0, 0, r, 0], [1, 1, r + 1, mx12.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
                vr = ttnn.slice(v_tok, [0, 0, r, 0], [1, 1, r + 1, mx12.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
                k_sh = ttnn.to_memory_config(kr, mx12.kv_sh_mem); v_sh = ttnn.to_memory_config(vr, mx12.kv_sh_mem)
                kr.deallocate(True); vr.deallocate(True)
                ttnn.experimental.paged_update_cache(state.k_cache_paged, k_sh, update_idxs_tensor=pos_bufs[r], page_table=state.page_table)
                ttnn.experimental.paged_update_cache(state.v_cache_paged, v_sh, update_idxs_tensor=pos_bufs[r], page_table=state.page_table)
                k_sh.deallocate(True); v_sh.deallocate(True)
            k_tok.deallocate(True); v_tok.deallocate(True)
            q_4h = ttnn.reshape(q_flat, (1, 1, M * mx12.n_heads, mx12.head_dim)); q_flat.deallocate(True)
            max_len = state.k_cache_paged.shape[0] * state.block_size
            k2 = ttnn.reshape(state.k_cache_paged, (1, 1, max_len, mx12.head_dim))
            v2 = ttnn.reshape(state.v_cache_paged, (1, 1, max_len, mx12.head_dim))
            cap["m2"]["k_cache_55_56"] = _t0(k2)[0, 0, 55:57]
            cap["m2"]["v_cache_55_56"] = _t0(v2)[0, 0, 55:57]
            kt = ttnn.transpose(k2, -2, -1)
            sc = ttnn.matmul(q_4h, kt, dtype=ttnn.float32, compute_kernel_config=cfg); q_4h.deallocate(True); kt.deallocate(True)
            cap["m2"]["sc"] = _t0(sc)[0, 0, 4:8, :]
            scs = ttnn.mul(sc, mx12.scale); sc.deallocate(True)
            scm = ttnn.add(scs, mask_M_buf); scs.deallocate(True)
            cap["m2"]["scm"] = _t0(scm)[0, 0, 4:8, :]
            pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
            cap["m2"]["pr"] = _t0(pr)[0, 0, 4:8, :]
            o_4h_f = ttnn.matmul(pr, v2, dtype=ttnn.float32, compute_kernel_config=cfg); pr.deallocate(True)
            cap["m2"]["o_4h_f"] = _t0(o_4h_f)[0, 0, 4:8]
            o_4h = ttnn.typecast(o_4h_f, ttnn.bfloat16); o_4h_f.deallocate(True)
            cap["m2"]["o_4h"] = _t0(o_4h)[0, 0, 4:8]
            o_flat = ttnn.reshape(o_4h, (1, 1, M, mx12.n_heads * mx12.head_dim)); o_4h.deallocate(True)
            y_partial = ttnn.linear(o_flat, mx12.wo, dtype=ttnn.float32, program_config=mx12.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg); o_flat.deallocate(True)
            cap["m2"]["y_partial"] = _t0(y_partial)[0, 0, 1]
            out = all_reduce_tp(y_partial, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
            cap["m2"]["out"] = _t0(out)[0, 0, 1]
            return out

        mx12.forward_decode_inplace = _hook_1
        mx12.forward_verify_M_inplace = _hook_v

        def prep_m1(tid, pos):
            th = ttnn.from_torch(torch.tensor([[tid]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=sr.rep)
            ttnn.copy_host_to_device_tensor(th, sr.tok_m1)
            ttnn.copy_host_to_device_tensor(sr._get_pos_h(pos), sr.pos_m1)
            ttnn.copy_host_to_device_tensor(sr._get_pos_f(pos), sr.pos_f_m1)

        def prep_v2(tids, start_pos):
            vb = sr.vbufs[2]
            th = ttnn.from_torch(torch.tensor([tids], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=sr.rep)
            ttnn.copy_host_to_device_tensor(th, vb["toks"])
            ttnn.copy_host_to_device_tensor(sr._get_pos_f(start_pos), vb["pos_f"])
            for r in range(2):
                ttnn.copy_host_to_device_tensor(sr._get_pos_h(start_pos + r), vb["pos_list"][r])

        sr.reset_states()
        for p_i, tid in enumerate(seq_prefix):
            prep_m1(tid, p_i); sr._run_m1_graph()
        prep_m1(v_toks[0], pos0); sr._run_m1_graph()
        cap["mode"] = "m1"
        prep_m1(v_toks[1], pos0 + 1); sr._run_m1_graph()
        ttnn.synchronize_device(md); cap["mode"] = None

        sr.reset_states()
        for p_i, tid in enumerate(seq_prefix):
            prep_m1(tid, p_i); sr._run_m1_graph()
        cap["mode"] = "m2"
        prep_v2(v_toks, pos0); sr._run_verify_M_graph(2)
        ttnn.synchronize_device(md); cap["mode"] = None

        for k in cap["m1"]:
            d = (cap["m1"][k] - cap["m2"][k]).abs().max().item()
            print(f"  m12_dsa[{k:14s}] max_abs = {d:.8e}", flush=True)

        sr.close(); mtp.deallocate(); m.deallocate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
