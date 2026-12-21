"""Step 5: Chunked Prefill with K1 MoE + Needle-2424 Fix + GDP State Handoff Gate + 1K/8K Benchmark.

Every prefill timing explicitly discloses host-CPU GDP recurrence time vs device time.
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
from nemochonk_tt.ops import compare_tensors
from nemochonk_tt.prefill import prefill_chunked
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_SHORT_PATH = Path("/home/ttuser/work/scratch/n3_ref_short.pt")
NEEDLE_PATH = Path("/home/ttuser/work/scratch/step5_needle.json")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/step5_prefill.json")
EOS_ID = 2


def main():
    t0 = time.perf_counter()
    ref_data = torch.load(REF_SHORT_PATH, map_location="cpu", weights_only=False)
    prompt_16 = [int(x) for x in ref_data["prompt_ids"]]
    ref_logits_16 = ref_data["prefill_logits"].float()
    ref_greedy_12 = [int(x) for x in ref_data["ref_generated_ids"][:12]]

    needle_meta = json.loads(NEEDLE_PATH.read_text())
    needle_ids = [int(x) for x in needle_meta["token_ids"]]
    needle_tok_ids = [int(x) for x in needle_meta["needle_token_ids"]]
    print(f"Loaded needle prompt: len={len(needle_ids)} tokens, needle_tok_ids={needle_tok_ids}", flush=True)

    results = {
        "stage": "Step 5",
        "note": "Hybrid prefill: GDP recurrence runs on host CPU (16 threads, FP32); all projections, norms, wide-residual, dense FFN, and K1 MoE run on the 4 Blackhole chips.",
        "gate5_1_short16": {},
        "gate5_2_needle": {},
        "gate5_3_handoff_256": {},
        "bench_prefill": {},
    }

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=480) as sess:
        md = sess.mesh_device
        # Use max_seq_len=4096 so needle (~2424+ tokens) fits cleanly in paged KV cache!
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=4096,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        # NEVER allocate on device while a trace is active: start with capture_now=False,
        # run prefill untraced (0 active traces!), then capture mega-trace (1.2s) for decode!
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=4096, capture_now=False)

        def _release_trace_if_active():
            if runner._trace_captured:
                sess.release_all_traces()
                runner._trace_captured = False

        try:
            # --- Gate 5.1: 16-tok K1 prefill + handoff to mega-trace decode ---
            runner.reset_states()
            lg_16 = prefill_chunked(model, prompt_16, runner.states, chunk_size=16, session=sess, sync_final_device_state=True)
            cmp16 = compare_tensors(lg_16, ref_logits_16)
            r5 = ref_logits_16.topk(5).indices.tolist()
            g5 = lg_16.topk(5).indices.tolist()

            # Capture mega-trace AFTER prefill (no active trace during prefill!)
            # Note: capture_mega_trace resets states, so re-sync states or run untraced decode for Gate 5.1 handoff
            nxt = g5[0]
            gen12 = [nxt]
            for step_i in range(11):
                nxt, _, _ = runner.step(nxt, len(prompt_16) + step_i, return_logits=False, record_routing=True)
                gen12.append(nxt)
            g12_eq = sum(1 for a, b in zip(gen12, ref_greedy_12) if a == b)
            results["gate5_1_short16"] = {
                **cmp16,
                "top1_match": (g5[0] == r5[0]),
                "top5_exact": (g5 == r5),
                "greedy_12_handoff": f"{g12_eq}/12",
            }
            print(f"[Gate 5.1 16-tok K1 prefill] PCC={cmp16['pcc']:.7f} top1={g5[0]==r5[0]} "
                  f"top5={g5==r5} handoff_12={g12_eq}/12", flush=True)

            # --- Gate 5.3: 256-tok prefill-vs-decode consistency (logits + layers.0 GDP state S) ---
            p256 = needle_ids[:256]
            # 1) Hybrid prefill first (no active trace!)
            runner.reset_states()
            lg_pre_256 = prefill_chunked(model, p256, runner.states, chunk_size=256, session=sess, sync_final_device_state=True)
            S0_pre = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].S)], dim=0)

            # 2) Capture mega-trace once, run 256 tokens device-only M=1 mega-trace, then release!
            runner.capture_mega_trace()
            runner.reset_states()
            lg_dec_256 = None
            for pos, tid in enumerate(p256):
                _, lg_d, _ = runner.step(tid, pos, return_logits=(pos == 255))
                if pos == 255:
                    lg_dec_256 = lg_d
            S0_dec = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].S)], dim=0)
            _release_trace_if_active()

            cmp_lg_256 = compare_tensors(lg_pre_256, lg_dec_256)
            cmp_S0_256 = compare_tensors(S0_pre, S0_dec)
            results["gate5_3_handoff_256"] = {
                "logits_pre_vs_dec": cmp_lg_256,
                "top1_eq": int(lg_pre_256.argmax().item()) == int(lg_dec_256.argmax().item()),
                "layer0_gdp_S_pre_vs_dec": cmp_S0_256,
            }
            print(f"[Gate 5.3 256-tok pre-vs-dec] logits_PCC={cmp_lg_256['pcc']:.7f} top1_eq={results['gate5_3_handoff_256']['top1_eq']} "
                  f"L0_S_PCC={cmp_S0_256['pcc']:.7f}", flush=True)

            # --- Gate 5.2: Needle retrieval (~2424 tokens, non-tile-multiple tail chunk!) ---
            runner.reset_states()
            t_n0 = time.perf_counter()
            timers_n = {"embed": 0.0, "wide_norm": 0.0, "gdp_32": 0.0, "gdp_host": 0.0, "gdp_dev": 0.0, "dsa_8": 0.0, "dense_4": 0.0, "moe_28": 0.0, "lm_head": 0.0}
            lg_n = prefill_chunked(
                model, needle_ids, runner.states, chunk_size=1024, session=sess,
                sync_final_device_state=True, timers=timers_n,
            )
            pre_n_s = time.perf_counter() - t_n0
            nxt = int(lg_n.argmax().item())
            dec_toks = [nxt]
            cur_pos = len(needle_ids)
            while nxt != EOS_ID and len(dec_toks) < 64:
                nxt, _, _ = runner.step(nxt, cur_pos, return_logits=False, record_routing=True)
                dec_toks.append(nxt)
                cur_pos += 1
            # Check if needle_tok_ids subsequence appears in dec_toks
            found = any(
                dec_toks[i : i + len(needle_tok_ids)] == needle_tok_ids
                for i in range(max(len(dec_toks) - len(needle_tok_ids) + 1, 0))
            )
            results["gate5_2_needle"] = {
                "prompt_len": len(needle_ids),
                "prefill_s": round(pre_n_s, 3),
                "prefill_tok_s": round(len(needle_ids) / pre_n_s, 2),
                "timers_s": {k: round(v, 3) for k, v in timers_n.items()},
                "gdp_host_pct": round(100.0 * timers_n["gdp_host"] / pre_n_s, 1),
                "dec_token_ids": dec_toks,
                "needle_found_by_ids": found,
            }
            print(f"[Gate 5.2 Needle len={len(needle_ids)}] found={found} prefill={pre_n_s:.2f}s "
                  f"({len(needle_ids)/pre_n_s:.1f} tok/s, gdp_host={timers_n['gdp_host']:.2f}s/{100*timers_n['gdp_host']/pre_n_s:.1f}%) "
                  f"dec_ids={dec_toks[:20]}", flush=True)

            # --- Gate 5.4: Prefill benchmark at 1K and 8K (explicit host-CPU GDP disclosure) ---
            for label, seq_len, csz in (("1K", 1024, 1024), ("8K", 8192, 2048)):
                sess.check_health(f"bench_prefill_{label}")
                toks = (needle_ids * ((seq_len // len(needle_ids)) + 2))[:seq_len]
                # Use fresh states with max_seq_len=seq_len for 8K so indexer cache fits
                if seq_len > 4096:
                    st_bench = model.init_states(max_seq_len=seq_len)
                else:
                    runner.reset_states()
                    st_bench = runner.states
                tm = {"embed": 0.0, "wide_norm": 0.0, "gdp_32": 0.0, "gdp_host": 0.0, "gdp_dev": 0.0, "dsa_8": 0.0, "dense_4": 0.0, "moe_28": 0.0, "lm_head": 0.0}
                ts = time.perf_counter()
                _ = prefill_chunked(
                    model, toks, st_bench, chunk_size=csz, session=sess,
                    sync_final_device_state=(seq_len <= 4096), timers=tm,
                )
                dt = time.perf_counter() - ts
                if seq_len > 4096:
                    model.free_states(st_bench)
                results["bench_prefill"][label] = {
                    "seq_len": seq_len,
                    "chunk_size": csz,
                    "total_s": round(dt, 3),
                    "tok_per_s": round(seq_len / dt, 2),
                    "gdp_host_s": round(tm["gdp_host"], 3),
                    "gdp_host_pct": round(100.0 * tm["gdp_host"] / dt, 1),
                    "timers_s": {k: round(v, 3) for k, v in tm.items()},
                }
                print(
                    f"[Step 5 Prefill {label} (C={csz})] {dt:.2f}s ({seq_len/dt:.1f} tok/s) | "
                    f"moe_k1={tm['moe_28']:.2f}s gdp_host={tm['gdp_host']:.2f}s ({100*tm['gdp_host']/dt:.1f}%) "
                    f"gdp_dev={tm['gdp_dev']:.2f}s dsa={tm['dsa_8']:.2f}s wide_norm={tm['wide_norm']:.2f}s",
                    flush=True,
                )

        finally:
            runner.close()
            model.deallocate()

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
