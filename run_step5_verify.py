"""Step 5 verification:
1. Exact unit check: _moe_chunk_prefill(C=256) row 255 vs forward_k1_inplace(M=1) on identical inputs.
2. Gate 5.2 (benign needle, 2504 tokens, sparse DSA > 2048, non-tile-multiple tail 456): retrieve ORBITAL-VELVET-9412.
3. Gate 5.3 (256-tok pre-vs-dec with q_tt=FP32 fix): logits PCC, KL, top1, top5, L0_S_PCC.
"""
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
from nemochonk_tt.ops import compare_tensors, rep_mapper
from nemochonk_tt.prefill import _moe_chunk_prefill, prefill_chunked
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
NEEDLE_BENIGN_PATH = Path("/home/ttuser/work/scratch/step5_needle_benign.json")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/step5_verify.json")
EOS_ID = 2


def kl_div_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    p = torch.softmax(p_logits.float(), dim=-1)
    log_p = torch.log_softmax(p_logits.float(), dim=-1)
    log_q = torch.log_softmax(q_logits.float(), dim=-1)
    return float((p * (log_p - log_q)).sum().item())


def main():
    t0 = time.perf_counter()
    nb_meta = json.loads(NEEDLE_BENIGN_PATH.read_text())
    nb_ids = [int(x) for x in nb_meta["token_ids"]]
    nb_toks = [int(x) for x in nb_meta["needle_token_ids"]]
    p256 = nb_ids[:256]

    results = {}
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=360) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=4096,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=4096, capture_now=False)
        try:
            # --- 1. Exact unit check: _moe_chunk_prefill(C=256) row 255 vs forward_k1_inplace(M=1) ---
            moe5 = model.ffns[5]
            r8, e8 = moe5.get_k1_for_rows(8)
            sel_b, rw_b = r8.alloc_outputs()
            h_b, out_b = e8.alloc_buffers()
            k1_bufs_8 = {"sel": sel_b, "rw": rw_b, "h": h_b, "out": out_b}
            torch.manual_seed(42)
            x_ffn_256 = torch.randn((1, 1, 256, 3072), dtype=torch.bfloat16) * 0.5
            x_sc_256 = torch.randn((1, 1, 256, 3072), dtype=torch.bfloat16) * 0.5
            xf_256_tt = ttnn.from_torch(x_ffn_256, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            xs_256_tt = ttnn.from_torch(x_sc_256, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            y_256_tt = _moe_chunk_prefill(moe5, xf_256_tt, xs_256_tt, 256, rep, k1_prefill_bufs=k1_bufs_8)
            y_256_r255 = ttnn.to_torch(ttnn.get_device_tensors(y_256_tt)[0])[0, 0, 255, :].float()
            y_256_r0 = ttnn.to_torch(ttnn.get_device_tensors(y_256_tt)[0])[0, 0, 0, :].float()
            xf_256_tt.deallocate(True); xs_256_tt.deallocate(True); y_256_tt.deallocate(True)
            for t in k1_bufs_8.values():
                t.deallocate(True)

            xf_1_tt = ttnn.from_torch(x_ffn_256[:, :, 255:256, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            xs_1_tt = ttnn.from_torch(x_sc_256[:, :, 255:256, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            y_1_tt = moe5.forward_k1_inplace(xf_1_tt, xs_1_tt, runner.k1_bufs)
            y_1 = ttnn.to_torch(ttnn.get_device_tensors(y_1_tt)[0])[0, 0, 0, :].float()
            xf_1_tt.deallocate(True); xs_1_tt.deallocate(True); y_1_tt.deallocate(True)

            xf_0_tt = ttnn.from_torch(x_ffn_256[:, :, 0:1, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            xs_0_tt = ttnn.from_torch(x_sc_256[:, :, 0:1, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            y_0_tt = moe5.forward_k1_inplace(xf_0_tt, xs_0_tt, runner.k1_bufs)
            y_0 = ttnn.to_torch(ttnn.get_device_tensors(y_0_tt)[0])[0, 0, 0, :].float()
            xf_0_tt.deallocate(True); xs_0_tt.deallocate(True); y_0_tt.deallocate(True)

            cmp_r0 = compare_tensors(y_256_r0, y_0)
            cmp_r255 = compare_tensors(y_256_r255, y_1)
            results["moe_unit_c256_vs_m1"] = {"row0": cmp_r0, "row255": cmp_r255}
            print(f"[Unit _moe_chunk_prefill C=256 vs M=1] row0_PCC={cmp_r0['pcc']:.7f} max={cmp_r0['max_abs']:.5f} | "
                  f"row255_PCC={cmp_r255['pcc']:.7f} max={cmp_r255['max_abs']:.5f}", flush=True)

            # --- 2. Gate 5.2: Benign needle (2504 tokens, sparse DSA > 2048, tail 456) ---
            runner.reset_states()
            timers_n = {"embed": 0.0, "wide_norm": 0.0, "gdp_32": 0.0, "gdp_host": 0.0, "gdp_dev": 0.0, "dsa_8": 0.0, "dense_4": 0.0, "moe_28": 0.0, "lm_head": 0.0}
            tn0 = time.perf_counter()
            lg_n = prefill_chunked(
                model, nb_ids, runner.states, chunk_size=1024, session=sess,
                sync_final_device_state=True, timers=timers_n,
            )
            pre_n_s = time.perf_counter() - tn0
            nxt = int(lg_n.argmax().item())
            dec_toks = [nxt]
            cur_pos = len(nb_ids)
            while nxt != EOS_ID and len(dec_toks) < 64:
                nxt, _, _ = runner.step(nxt, cur_pos, return_logits=False, record_routing=True)
                dec_toks.append(nxt)
                cur_pos += 1
            found = any(
                dec_toks[i : i + len(nb_toks)] == nb_toks
                for i in range(max(len(dec_toks) - len(nb_toks) + 1, 0))
            )
            results["gate5_2_needle_benign"] = {
                "prompt_len": len(nb_ids),
                "prefill_s": round(pre_n_s, 3),
                "prefill_tok_s": round(len(nb_ids) / pre_n_s, 2),
                "gdp_host_s": round(timers_n["gdp_host"], 3),
                "gdp_host_pct": round(100.0 * timers_n["gdp_host"] / pre_n_s, 1),
                "timers_s": {k: round(v, 3) for k, v in timers_n.items()},
                "dec_token_ids": dec_toks,
                "needle_found_by_ids": found,
            }
            print(f"[Gate 5.2 Benign Needle len={len(nb_ids)}] found={found} prefill={pre_n_s:.2f}s "
                  f"({len(nb_ids)/pre_n_s:.1f} tok/s, gdp_host={timers_n['gdp_host']:.2f}s/{100*timers_n['gdp_host']/pre_n_s:.1f}%) "
                  f"dec_ids={dec_toks[:24]}", flush=True)

            # --- 3. Gate 5.3: 256-tok pre-vs-dec with q_tt=FP32 fix ---
            runner.reset_states()
            lg_pre_256 = prefill_chunked(model, p256, runner.states, chunk_size=256, session=sess, sync_final_device_state=True)
            S0_pre = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].S)], dim=0)

            runner.capture_mega_trace()
            runner.reset_states()
            lg_dec_256 = None
            for pos, tid in enumerate(p256):
                _, lg_d, _ = runner.step(tid, pos, return_logits=(pos == 255))
                if pos == 255:
                    lg_dec_256 = lg_d
            S0_dec = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].S)], dim=0)
            sess.release_all_traces()
            runner._trace_captured = False

            cmp_lg = compare_tensors(lg_pre_256, lg_dec_256)
            cmp_S0 = compare_tensors(S0_pre, S0_dec)
            kl_val = kl_div_logits(lg_dec_256, lg_pre_256)
            p5 = lg_pre_256.topk(5).indices.tolist()
            d5 = lg_dec_256.topk(5).indices.tolist()
            results["gate5_3_256_qfp32"] = {
                "logits_pre_vs_dec": cmp_lg,
                "kl_dec_vs_pre": round(kl_val, 6),
                "top1_eq": (p5[0] == d5[0]),
                "top5_pre": p5,
                "top5_dec": d5,
                "layer0_gdp_S_pre_vs_dec": cmp_S0,
            }
            print(f"[Gate 5.3 256-tok q_fp32] logits_PCC={cmp_lg['pcc']:.7f} KL={kl_val:.6f} "
                  f"top1_eq={p5[0]==d5[0]} top5_pre={p5} top5_dec={d5} L0_S_PCC={cmp_S0['pcc']:.7f}", flush=True)
        finally:
            runner.close()
            model.deallocate()

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
