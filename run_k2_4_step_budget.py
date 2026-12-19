"""Measure exact post-K2 plain M=1 traced step budget on 4 chips (summing to ~43.8 ms)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.ops import all_gather_tp, exact_rmsnorm, rep_mapper, wide_read_tt
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner, _wide_write_inplace

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/k2_4_step_budget.json")


def _time_traced(sess, md, name: str, fn, iters: int = 100) -> float:
    fn()
    ttnn.synchronize_device(md)
    with sess.capture_trace(name, cq_id=0):
        fn()
    tid = sess.get_trace_id(name)
    for _ in range(5):
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    ts = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    ms = (time.perf_counter() - ts) * 1000.0 / iters
    sess.release_all_traces()
    return ms


def main():
    results = {"stage": "K2.4 plain M=1 traced step budget"}
    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=180) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=2048, capture_now=False)
        try:
            # 1. Measure full mega-trace step (100 iters)
            runner.capture_mega_trace()
            runner.reset_states()
            for p in range(10):
                runner.step(100 + p, p, return_logits=False)
            ts = time.perf_counter()
            for p in range(10, 110):
                runner.step(100 + p, p, return_logits=False)
            full_ms = (time.perf_counter() - ts) * 1000.0 / 100.0
            sess.release_all_traces(); runner._trace_captured = False

            # 2. Measure each component family traced (1 representative layer x count)
            x_bf16 = ttnn.from_torch(torch.randn((1, 1, 1, 3072), dtype=torch.bfloat16) * 0.5, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            x_sc = ttnn.from_torch(torch.randn((1, 1, 1, 3072), dtype=torch.bfloat16) * 0.5, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            y_fp32 = ttnn.from_torch(torch.randn((1, 1, 1, 3072), dtype=torch.float32) * 0.5, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

            # GDP (32 layers)
            gdp_1 = _time_traced(sess, md, "b_gdp", lambda: model.mixers[0].forward_k2_k3_inplace(x_bf16, runner.states[0], 1, runner.k2_bufs, save_snaps=False).deallocate(True), iters=200)
            # DSA (8 layers, first DSA layer)
            dsa_mi = next(b.mixer_idx for b in model.blocks if b.mixer_type == "*")
            dsa_1 = _time_traced(sess, md, "b_dsa", lambda: model.mixers[dsa_mi].forward_decode_inplace(x_bf16, runner.states[dsa_mi], runner.pos_buf, runner.mask_buf).deallocate(True), iters=200)
            # Dense FFN (4 layers)
            den_fi = next(b.ffn_idx for b in model.blocks if b.ffn_type == "-")
            den_1 = _time_traced(sess, md, "b_den", lambda: model.ffns[den_fi].forward(x_bf16).deallocate(True), iters=200)
            # MoE K1 (28 layers)
            moe_fi = next(b.ffn_idx for b in model.blocks if b.ffn_type == "E")
            moe_1 = _time_traced(sess, md, "b_moe", lambda: model.ffns[moe_fi].forward_k1_inplace(x_bf16, x_sc, runner.k1_bufs).deallocate(True), iters=200)
            # Wide read + exact_rmsnorm (100 calls: 40 attn + 28 sc + 32 ffn) + wide_write (72 calls)
            def _wr_norm():
                r = wide_read_tt(runner.streams_buf, model.attn_read_facs[0])
                n = exact_rmsnorm(r, model.attn_norm_w[0], model.norm_eps, out_dtype=ttnn.bfloat16)
                r.deallocate(True); n.deallocate(True)
            wrn_1 = _time_traced(sess, md, "b_wrn", _wr_norm, iters=300)
            ws, rets = model.attn_write_facs[0]
            ww_1 = _time_traced(sess, md, "b_ww", lambda: _wide_write_inplace(runner.streams_buf, y_fp32, ws, rets), iters=300)
            # Embed + LM head + argmax
            def _emb_lm():
                es = ttnn.embedding(runner.tok_id_buf, model.emb_w, layout=ttnn.TILE_LAYOUT)
                e4 = ttnn.reshape(es, (1, 1, 1, 768)); es.deallocate(True)
                eb = all_gather_tp(e4, dim=3)
                ef = ttnn.typecast(eb, ttnn.float32); eb.deallocate(True); ef.deallocate(True)
                lg = ttnn.linear(x_bf16, model.lm_head_w, dtype=ttnn.float32, program_config=model.pc_lm_head, compute_kernel_config=model.cfgs["hifi4_fp32"])
                am = ttnn.argmax(lg, dim=-1, keepdim=True); mv = ttnn.max(lg, dim=-1, keepdim=True)
                lg.deallocate(True); am.deallocate(True); mv.deallocate(True)
            emlm_1 = _time_traced(sess, md, "b_emlm", _emb_lm, iters=100)

            x_bf16.deallocate(True); x_sc.deallocate(True); y_fp32.deallocate(True)

            budget = {
                "gdp_32L_ms": round(gdp_1 * 32, 2),
                "dsa_8L_ms": round(dsa_1 * 8, 2),
                "moe_k1_28L_ms": round(moe_1 * 28, 2),
                "dense_4L_ms": round(den_1 * 4, 2),
                "wide_read_norm_101_ms": round(wrn_1 * 101, 2),
                "wide_write_72_ms": round(ww_1 * 72, 2),
                "embed_lm_argmax_ms": round(emlm_1, 2),
            }
            comp_sum = sum(budget.values())
            budget["sum_components_ms"] = round(comp_sum, 2)
            budget["measured_full_step_ms"] = round(full_ms, 2)
            budget["host_and_residual_ms"] = round(full_ms - comp_sum, 2)
            results["per_op_us"] = {
                "gdp_1L_us": round(gdp_1 * 1000, 1),
                "dsa_1L_us": round(dsa_1 * 1000, 1),
                "moe_k1_1L_us": round(moe_1 * 1000, 1),
                "dense_1L_us": round(den_1 * 1000, 1),
                "wide_read_norm_1_us": round(wrn_1 * 1000, 1),
                "wide_write_1_us": round(ww_1 * 1000, 1),
                "embed_lm_argmax_us": round(emlm_1 * 1000, 1),
            }
            results["budget_ms"] = budget
            for k, v in budget.items():
                print(f"  {k:24s}: {v:6.2f} ms ({100.0*v/full_ms:5.1f}%)", flush=True)
        finally:
            runner.close()
            model.deallocate()

    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
