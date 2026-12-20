"""S8 Itemised Launch-by-Launch Budget (Items 1-4 of Reviewer Single-Stream Note):
  1. Reductions: exact count and total ms inside the 19.71 ms M=1 trace.
  2. MoE 262 us/layer: every launch measured individually in traced execution.
  3. GDP 212 us/layer: every launch measured individually in traced execution.
  4. Speculation: K=1 & K=3 cycle breakdown (draft, set_mtp_h, verify, readback, host/rollback)
     + real MTP oracle bound across the 8 server prompts (drafted 1/2/3 vs target greedy).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.mtp import MTPHeadTT
from nemochonk_tt.ops import all_reduce_tp
from nemochonk_tt.spec_runner import NemoChonkSpecRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"


def bench_traced(sess: DeviceSession, name: str, fn, iters: int = 40) -> float:
    fn()
    ttnn.synchronize_device(sess.mesh_device)
    with sess.capture_trace(name):
        fn()
    for _ in range(5):
        sess.execute_trace(name, blocking=False)
    ttnn.synchronize_device(sess.mesh_device)
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.execute_trace(name, blocking=False)
    ttnn.synchronize_device(sess.mesh_device)
    us = (time.perf_counter() - t0) * 1e6 / iters
    sess.release_trace(name)
    return round(us, 2)


def main():
    out = {}
    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=240) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(md, MODEL_DIR, cache_dir=STOCK_CACHE, use_k1=True, k1_cache_dir=K1_CACHE, session=sess)
        mtp = MTPHeadTT(md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head, k1_cache_dir=K1_CACHE)
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))

        # --- Item 4a: Cycle breakdown at K=1 and K=3 (live runner timings) ---
        sr.reset_states()
        for pos, tid in enumerate([1, 3, 100, 200, 4]):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        t_pos = 5

        def _measure_cycle(K: int, n_cyc: int = 10):
            M = K + 1
            t_set, t_draft, t_ver, t_rb = 0.0, 0.0, 0.0, 0.0
            for i in range(n_cyc):
                p0 = t_pos + i * 2
                ta = time.perf_counter()
                sr._set_mtp_h_from_m1()
                ttnn.synchronize_device(md)
                tb = time.perf_counter()
                drafts = []
                d_tok = cur
                for d in range(K):
                    d_tok = sr.step_mtp(d_tok, p0 + d)
                    drafts.append(d_tok)
                    if d + 1 < K:
                        sr._chain_mtp_h()
                tc = time.perf_counter()
                sr.step_verify_M([cur] + drafts, p0, M, return_logits=False)
                td = time.perf_counter()
                sr.rollback_gdp(0)
                ttnn.synchronize_device(md)
                te = time.perf_counter()
                t_set += (tb - ta)
                t_draft += (tc - tb)
                t_ver += (td - tc)
                t_rb += (te - td)
            return {
                "set_mtp_h_ms": round(t_set * 1e3 / n_cyc, 3),
                "draft_ms": round(t_draft * 1e3 / n_cyc, 3),
                "verify_ms": round(t_ver * 1e3 / n_cyc, 3),
                "rollback_ms": round(t_rb * 1e3 / n_cyc, 3),
                "total_cycle_ms": round((t_set + t_draft + t_ver + t_rb) * 1e3 / n_cyc, 3),
            }

        out["cycle_breakdown"] = {
            "K1": _measure_cycle(1),
            "K3": _measure_cycle(3),
        }
        print("Cycle breakdown:", out["cycle_breakdown"], flush=True)

        # --- Item 4b: Real MTP Oracle Bound on the 8 server prompts ---
        s7 = json.loads(Path("/home/ttuser/work/nemochonk/raw/s7_server_bench.json").read_text())
        plain_prompts = s7["modes"]["plain_m1_greedy"]["prompts"]
        # Use up to 64 generated positions per prompt across all 8 prompts (512 positions total)
        match_ge = [0, 0, 0]  # match >= 1, >= 2, >= 3
        total_pos = 0
        per_prompt_oracle = []
        for pp in plain_prompts:
            # Re-encode or use token_ids if present; check keys
            tok_ids = pp.get("output_token_ids") or pp.get("token_ids")
            prompt_ids = pp.get("prompt_token_ids")
            if not tok_ids or not prompt_ids:
                continue
            sr.reset_states()
            # Prefill prompt via step_m1 (short prompts ~15-60 tokens)
            pos = 0
            for tid in prompt_ids:
                nxt, _ = sr.step_m1(int(tid), pos, return_logits=False)
                pos += 1
            # Now walk up to 64 generated tokens, querying MTP(1,2,3) at every position!
            n_eval = min(len(tok_ids) - 3, 64)
            pm = [0, 0, 0]
            for i in range(max(n_eval, 0)):
                # At this point, state is after prompt + tok_ids[:i], and h_norm_m1 is for the last input token;
                # nxt is target's greedy prediction for tok_ids[i]!
                sr._set_mtp_h_from_m1()
                # Reset MTP KV only at start; MTP attends to tokens fed so far
                d1 = sr.step_mtp(int(tok_ids[i]), pos)
                d2 = sr.step_mtp(d1, pos + 1)
                d3 = sr.step_mtp(d2, pos + 2)
                # Compare against target greedy tok_ids[i+1], tok_ids[i+2], tok_ids[i+3]
                if d1 == int(tok_ids[i + 1]):
                    pm[0] += 1; match_ge[0] += 1
                    if d2 == int(tok_ids[i + 2]):
                        pm[1] += 1; match_ge[1] += 1
                        if d3 == int(tok_ids[i + 3]):
                            pm[2] += 1; match_ge[2] += 1
                total_pos += 1
                # Advance target by tok_ids[i]
                sr.step_m1(int(tok_ids[i]), pos, return_logits=False)
                pos += 1
            if n_eval > 0:
                per_prompt_oracle.append({
                    "name": pp.get("name", ""),
                    "n_pos": n_eval,
                    "p1": round(pm[0] / n_eval, 3),
                    "p2": round(pm[1] / n_eval, 3),
                    "p3": round(pm[2] / n_eval, 3),
                    "oracle_k1": round(1.0 + pm[0] / n_eval, 3),
                    "oracle_k3": round(1.0 + (pm[0] + pm[1] + pm[2]) / n_eval, 3),
                })
        if total_pos > 0:
            out["mtp_oracle"] = {
                "total_positions": total_pos,
                "p_ge_1": round(match_ge[0] / total_pos, 4),
                "p_ge_2": round(match_ge[1] / total_pos, 4),
                "p_ge_3": round(match_ge[2] / total_pos, 4),
                "oracle_tok_per_cyc_K1": round(1.0 + match_ge[0] / total_pos, 3),
                "oracle_tok_per_cyc_K2": round(1.0 + (match_ge[0] + match_ge[1]) / total_pos, 3),
                "oracle_tok_per_cyc_K3": round(1.0 + (match_ge[0] + match_ge[1] + match_ge[2]) / total_pos, 3),
                "per_prompt": per_prompt_oracle,
            }
            print("MTP Oracle:", {k: v for k, v in out["mtp_oracle"].items() if k != "per_prompt"}, flush=True)

        # --- Items 1, 2, 3: Release full traces and micro-profile EVERY launch in MoE & GDP ---
        sr.sess.release_all_traces()
        cfg = m.cfgs["hifi4_fp32"]
        dk = sr.d2_k[1]
        kb = sr.k1_bufs[1]
        k2b = sr.k2_bufs[1]
        gdp0 = m.mixers[0]
        moe0 = m.ffns[next(blk.ffn_idx for blk in m.blocks if blk.ffn_type == "E")]
        st_gdp = sr.states[0]

        # Item 1: all_reduce costs
        ar_768_us = bench_traced(sess, "ar_768", lambda: ttnn.all_reduce(kb["out"], cluster_axis=1, num_links=1, topology=ttnn.Topology.Ring, memory_config=ttnn.L1_MEMORY_CONFIG).deallocate(True))
        ar_3072_us = bench_traced(sess, "ar_3072", lambda: ttnn.all_reduce(dk["in0"], cluster_axis=1, num_links=1, topology=ttnn.Topology.Ring, memory_config=ttnn.L1_MEMORY_CONFIG).deallocate(True))
        out["reductions"] = {
            "count_ar_3072": 72,  # 32 GDP + 8 DSA + 4 Dense + 28 MoE
            "count_ar_768": 28,   # 28 MoE routed_lat
            "total_all_reduces": 100,
            "ar_768_us": ar_768_us,
            "ar_3072_us": ar_3072_us,
            "total_ar_ms": round((72 * ar_3072_us + 28 * ar_768_us) / 1000.0, 2),
        }
        print("Reductions:", out["reductions"], flush=True)

        # Item 2: MoE launch-by-launch
        def _moe_sh_w1():
            t = ttnn.linear(dk["in0"], moe0.sh_w1, dtype=ttnn.float32, program_config=moe0.pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            t.deallocate(True)
        sh_h_tmp = ttnn.linear(dk["in0"], moe0.sh_w1, dtype=ttnn.float32, program_config=moe0.pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        gd_tmp = ttnn.linear(dk["in1"], moe0.w_gd, dtype=ttnn.float32, program_config=moe0.pc_gd, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        kb["rf_k"].run(gd_tmp, moe0.router_biases_32_tt, kb["sel"], kb["rw"], kb["lat"])
        _, experts_1 = moe0.get_k1_for_rows(1)
        experts_1.run(kb["lat"], kb["sel"], kb["rw"], kb["h"], kb["out"])
        ttnn.synchronize_device(md)

        moe_ops = {
            "sh_w1": bench_traced(sess, "m_shw1", _moe_sh_w1),
            "cr2_k": bench_traced(sess, "m_cr2", lambda: kb["cr2_k"].run(sh_h_tmp, kb["su_in"], out_tile_offset=0)),
            "w_gd": bench_traced(sess, "m_wgd", lambda: ttnn.linear(dk["in1"], moe0.w_gd, dtype=ttnn.float32, program_config=moe0.pc_gd, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True)),
            "rf_k": bench_traced(sess, "m_rf", lambda: kb["rf_k"].run(gd_tmp, moe0.router_biases_32_tt, kb["sel"], kb["rw"], kb["lat"])),
            "k1_experts": bench_traced(sess, "m_exp", lambda: experts_1.run(kb["lat"], kb["sel"], kb["rw"], kb["h"], kb["out"])),
            "ar_768": ar_768_us,
            "rnorm_k": bench_traced(sess, "m_rn", lambda: kb["rnorm_k"].run([kb["out"], kb["out"], kb["out"]], moe0.routed_norm_w, kb["su_in"], (1.0, 0.0, 0.0), out0_tile_offset=32)),
            "w_su": bench_traced(sess, "m_wsu", lambda: ttnn.linear(kb["su_in"], moe0.w_su, dtype=ttnn.float32, program_config=moe0.pc_su, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True)),
            "ar_3072": ar_3072_us,
        }
        moe_ops["sum_us"] = round(sum(moe_ops.values()), 2)
        moe_ops["full_traced_us"] = bench_traced(sess, "m_full", lambda: moe0.forward_k1_verify_M_inplace(dk["in0"], dk["in1"], 1, kb).deallocate(True))
        sh_h_tmp.deallocate(True); gd_tmp.deallocate(True)
        out["moe_itemised_us"] = moe_ops
        print("MoE itemised (us):", moe_ops, flush=True)

        # Item 3: GDP launch-by-launch
        qkvgdb_tmp = ttnn.linear(dk["in0"], gdp0.wqkvgdb, dtype=ttnn.float32, program_config=gdp0.pc_qkvgdb, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        gdp_ops = {
            "wqkvgdb": bench_traced(sess, "g_qkv", lambda: ttnn.linear(dk["in0"], gdp0.wqkvgdb, dtype=ttnn.float32, program_config=gdp0.pc_qkvgdb, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True)),
            "s6_super": bench_traced(sess, "g_sup", lambda: gdp0.get_s6_super(1, save_snaps=False).run(qkvgdb_tmp, gdp0.conv_w_k2, st_gdp.conv_packed, st_gdp.S, gdp0.db_params_tt, gdp0.o_norm_w, k2b["d3_norm"])),
            "wo": bench_traced(sess, "g_wo", lambda: ttnn.linear(k2b["d3_norm"], gdp0.wo, dtype=ttnn.float32, program_config=gdp0.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True)),
            "ar_3072": ar_3072_us,
        }
        gdp_ops["sum_us"] = round(sum(gdp_ops.values()), 2)
        gdp_ops["full_traced_us"] = bench_traced(sess, "g_full", lambda: gdp0.forward_d3_inplace(dk["in0"], st_gdp, 1, k2b, save_snaps=False).deallocate(True))
        qkvgdb_tmp.deallocate(True)
        out["gdp_itemised_us"] = gdp_ops
        print("GDP itemised (us):", gdp_ops, flush=True)

        sr.close()

    with open("/home/ttuser/work/nemochonk/raw/s8_itemise.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved raw/s8_itemise.json")


if __name__ == "__main__":
    main()
