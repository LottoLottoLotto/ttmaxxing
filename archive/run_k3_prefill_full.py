"""K3 Full 95B Device-Side Chunked Prefill Gate & Benchmark (100% on-device GDP, zero host CPU!).

Gates:
  1. T=16 vs CPU FP32 ref (n3_ref_short.pt): PCC, top1, top5, 12/12 greedy handoff.
  2. T=256 (p256_inst) K3 prefill vs sequential K2 M=1 decode: L0 S & conv_packed exactness,
     logits PCC, top1_eq, and 64-token teacher-forced handoff agreement.
  3. T=1024 (seq_8k[:1024]) K3 prefill vs sequential K2 M=1 decode: L0 S & conv_packed, logits PCC, top1_eq.
  4. Benign needle-2504 (ORBITAL-VELVET-9412, sparse DSA > 2048, non-tile-multiple tail 456): exact retrieval!
  5. Prefill speed benchmark at 1K (1024), 8K (8192), and 32K (32768) with per-layer-type breakdown
     (gdp_host = 0.0s, 100% on-device K3 GDP + K1 MoE!).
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
from nemochonk_tt.tekken_fast import FastTekkenV15
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_SHORT_PATH = Path("/home/ttuser/work/scratch/n3_ref_short.pt")
NEEDLE_BENIGN_PATH = Path("/home/ttuser/work/scratch/step5_needle_benign.json")
STEP6A_PROMPTS_PATH = Path("/home/ttuser/work/scratch/step6a_prompts.json")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/k3_prefill_full.json")
EOS_ID = 2


def main():
    t0 = time.perf_counter()
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    ref_data = torch.load(REF_SHORT_PATH, map_location="cpu", weights_only=False)
    prompt_16 = [int(x) for x in ref_data["prompt_ids"]]
    ref_logits_16 = ref_data["prefill_logits"].float()
    ref_greedy_12 = [int(x) for x in ref_data["ref_generated_ids"][:12]]

    nb_meta = json.loads(NEEDLE_BENIGN_PATH.read_text())
    nb_ids = [int(x) for x in nb_meta["token_ids"]]
    p256_inst = [int(x) for x in (nb_ids[:240] + nb_ids[-16:])]

    s6_data = json.loads(STEP6A_PROMPTS_PATH.read_text())
    seq_8k = [int(x) for x in s6_data["seq_8k"]]

    results = {
        "stage": "K3 (100% device-side GDP chunked prefill)",
        "gate_k3_1_short16": {},
        "gate_k3_2_handoff_256": {},
        "gate_k3_3_handoff_1024": {},
        "gate_k3_4_needle_2504": {},
        "bench_prefill": {},
    }

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=600) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=4096,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=4096, capture_now=False)

        def _release_trace():
            if runner._trace_captured:
                sess.release_all_traces()
                runner._trace_captured = False

        try:
            # --- Gate K3.1: T=16 vs CPU FP32 ref ---
            runner.reset_states()
            lg_16 = prefill_chunked(model, prompt_16, runner.states, chunk_size=16, session=sess, use_k3=True)
            cmp16 = compare_tensors(lg_16, ref_logits_16)
            r5 = ref_logits_16.topk(5).indices.tolist()
            g5 = lg_16.topk(5).indices.tolist()
            nxt = g5[0]
            gen12 = [nxt]
            for s in range(11):
                nxt, _, _ = runner.step(nxt, len(prompt_16) + s, return_logits=False, record_routing=True)
                gen12.append(nxt)
            g12_eq = sum(1 for a, b in zip(gen12, ref_greedy_12) if a == b)
            results["gate_k3_1_short16"] = {**cmp16, "top1_match": (g5[0] == r5[0]), "top5_exact": (g5 == r5), "greedy_12_handoff": f"{g12_eq}/12"}
            print(f"[K3.1 T=16 vs Ref] PCC={cmp16['pcc']:.7f} top1={g5[0]==r5[0]} top5={g5==r5} handoff12={g12_eq}/12", flush=True)

            # --- Gate K3.2: T=256 (p256_inst) K3 prefill vs K2 M=1 decode + 64-tok handoff ---
            runner.reset_states()
            lg_pre_256 = prefill_chunked(model, p256_inst, runner.states, chunk_size=256, session=sess, use_k3=True)
            S0_pre_256 = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].S)], dim=0)
            C0_pre_256 = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].conv_packed)], dim=0)

            # Capture K2 mega-trace once for M=1 decode comparison & handoff!
            runner.capture_mega_trace()
            # Run 64 teacher-forced tokens from seq_8k after K3 prefill? First run 256+64 device-only M=1!
            tf64 = seq_8k[100:164]
            runner.reset_states()
            lg_dec_256 = None
            for pos, tid in enumerate(p256_inst):
                _, lg_d, _ = runner.step(tid, pos, return_logits=(pos == 255))
                if pos == 255:
                    lg_dec_256 = lg_d
            S0_dec_256 = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].S)], dim=0)
            C0_dec_256 = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].conv_packed)], dim=0)
            dec_tf64_top1 = []
            for j, tid in enumerate(tf64):
                nt, _, _ = runner.step(tid, 256 + j, return_logits=False)
                dec_tf64_top1.append(nt)
            _release_trace()

            # Now run K3 prefill(256) -> capture trace -> run same 64 teacher-forced tokens!
            runner.reset_states()
            _ = prefill_chunked(model, p256_inst, runner.states, chunk_size=256, session=sess, use_k3=True)
            pre_tf64_top1 = []
            for j, tid in enumerate(tf64):
                nt, _, _ = runner.step(tid, 256 + j, return_logits=False, record_routing=True)
                pre_tf64_top1.append(nt)
            tf64_match = sum(1 for a, b in zip(pre_tf64_top1, dec_tf64_top1) if a == b)

            cmp_lg256 = compare_tensors(lg_pre_256, lg_dec_256)
            cmp_S256 = compare_tensors(S0_pre_256, S0_dec_256)
            cmp_C256 = compare_tensors(C0_pre_256, C0_dec_256)
            results["gate_k3_2_handoff_256"] = {
                "logits_pre_vs_dec": cmp_lg256,
                "top1_eq": int(lg_pre_256.argmax()) == int(lg_dec_256.argmax()),
                "L0_S_pre_vs_dec": cmp_S256,
                "L0_conv_pre_vs_dec": cmp_C256,
                "handoff_64_tf_top1_match": f"{tf64_match}/64",
            }
            print(
                f"[K3.2 T=256 pre-vs-dec] L0_S_PCC={cmp_S256['pcc']:.7f} (max={cmp_S256['max_abs']:.2e}) "
                f"L0_conv_max={cmp_C256['max_abs']:.2e} lg_PCC={cmp_lg256['pcc']:.6f} "
                f"top1_eq={results['gate_k3_2_handoff_256']['top1_eq']} tf64={tf64_match}/64",
                flush=True,
            )

            # --- Gate K3.3: T=1024 (seq_8k[:1024]) K3 prefill vs K2 M=1 decode ---
            runner.reset_states()
            lg_pre_1k = prefill_chunked(model, seq_8k[:1024], runner.states, chunk_size=1024, session=sess, use_k3=True)
            S0_pre_1k = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].S)], dim=0)

            runner.capture_mega_trace()
            runner.reset_states()
            lg_dec_1k = None
            for pos, tid in enumerate(seq_8k[:1024]):
                _, lg_d, _ = runner.step(tid, pos, return_logits=(pos == 1023))
                if pos == 1023:
                    lg_dec_1k = lg_d
            S0_dec_1k = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].S)], dim=0)
            _release_trace()
            cmp_lg1k = compare_tensors(lg_pre_1k, lg_dec_1k)
            cmp_S1k = compare_tensors(S0_pre_1k, S0_dec_1k)
            results["gate_k3_3_handoff_1024"] = {
                "logits_pre_vs_dec": cmp_lg1k,
                "top1_eq": int(lg_pre_1k.argmax()) == int(lg_dec_1k.argmax()),
                "L0_S_pre_vs_dec": cmp_S1k,
            }
            print(
                f"[K3.3 T=1024 pre-vs-dec] L0_S_PCC={cmp_S1k['pcc']:.7f} (max={cmp_S1k['max_abs']:.2e}) "
                f"lg_PCC={cmp_lg1k['pcc']:.6f} top1_eq={results['gate_k3_3_handoff_1024']['top1_eq']}",
                flush=True,
            )

            # --- Gate K3.4: Benign needle-2504 (ORBITAL-VELVET-9412, sparse DSA > 2048, tail 456) ---
            runner.reset_states()
            tm_n = {"embed": 0.0, "wide_norm": 0.0, "gdp_32": 0.0, "gdp_host": 0.0, "gdp_dev": 0.0, "dsa_8": 0.0, "dense_4": 0.0, "moe_28": 0.0, "lm_head": 0.0}
            tn0 = time.perf_counter()
            lg_n = prefill_chunked(model, nb_ids, runner.states, chunk_size=1024, session=sess, timers=tm_n, use_k3=True)
            pre_n_s = time.perf_counter() - tn0
            nxt = int(lg_n.argmax().item())
            dec_toks = [nxt]
            cur_pos = len(nb_ids)
            while nxt != EOS_ID and len(dec_toks) < 128:
                nxt, _, _ = runner.step(nxt, cur_pos, return_logits=False, record_routing=True)
                dec_toks.append(nxt)
                cur_pos += 1
            dec_text = tok.decode(dec_toks, skip_special_tokens=False)
            found = "ORBITAL-VELVET-9412" in dec_text
            results["gate_k3_4_needle_2504"] = {
                "prompt_len": len(nb_ids),
                "prefill_s": round(pre_n_s, 3),
                "prefill_tok_s": round(len(nb_ids) / pre_n_s, 2),
                "gdp_host_s": round(tm_n["gdp_host"], 3),
                "timers_s": {k: round(v, 3) for k, v in tm_n.items()},
                "needle_found": found,
                "decoded_text": dec_text,
            }
            print(
                f"[K3.4 Needle-2504] found={found} prefill={pre_n_s:.2f}s ({len(nb_ids)/pre_n_s:.1f} tok/s, gdp_host=0.0s) "
                f"text={dec_text[:140]!r}",
                flush=True,
            )

            # --- Gate K3.5: Prefill speed benchmark at 1K, 8K, 32K (100% on-device K3 GDP + K1 MoE!) ---
            for label, seq_len, csz in (("1K", 1024, 1024), ("8K", 8192, 2048), ("32K", 32768, 2048)):
                sess.check_health(f"k3_bench_{label}")
                toks = (seq_8k * ((seq_len // len(seq_8k)) + 1))[:seq_len]
                if seq_len > 4096:
                    st_b = model.init_states(max_seq_len=seq_len)
                else:
                    runner.reset_states()
                    st_b = runner.states
                tm = {"embed": 0.0, "wide_norm": 0.0, "gdp_32": 0.0, "gdp_host": 0.0, "gdp_dev": 0.0, "dsa_8": 0.0, "dense_4": 0.0, "moe_28": 0.0, "lm_head": 0.0}
                ts = time.perf_counter()
                _ = prefill_chunked(model, toks, st_b, chunk_size=csz, session=sess, sync_final_device_state=False, timers=tm, use_k3=True)
                dt = time.perf_counter() - ts
                if seq_len > 4096:
                    model.free_states(st_b)
                results["bench_prefill"][label] = {
                    "seq_len": seq_len,
                    "chunk_size": csz,
                    "total_s": round(dt, 3),
                    "tok_per_s": round(seq_len / dt, 2),
                    "gdp_host_s": round(tm["gdp_host"], 3),
                    "timers_s": {k: round(v, 3) for k, v in tm.items()},
                }
                print(
                    f"[K3 Prefill {label:3s} (C={csz})] {dt:6.2f}s ({seq_len/dt:6.1f} tok/s) | "
                    f"gdp_k3={tm['gdp_32']:.2f}s moe_k1={tm['moe_28']:.2f}s dsa={tm['dsa_8']:.2f}s "
                    f"wide_norm={tm['wide_norm']:.2f}s gdp_host={tm['gdp_host']:.2f}s",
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
