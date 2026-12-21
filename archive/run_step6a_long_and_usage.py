"""Step 6a:
1. Placement Study Part A.4: Expert usage statistics across 4 prompt categories x 512 tokens
   (2,048 tokens x 28 MoE layers = 57,344 token-layer events = 573,440 expert selections).
2. Gate 6a.2: >= 2,048-token free-running greedy generation loop/collapse check.
3. Gate 6a.1: 8,192-token full-stack teacher-forced decode drift gate (all 32 GDP layers + 8 DSA layers)
   with depth checkpoints at 512, 1024, 2048, 4096, 6144, 8192 and prefill-vs-decode check at 1024.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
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
PROMPTS_PATH = Path("/home/ttuser/work/scratch/step6a_prompts.json")
OUT_USAGE = Path("/home/ttuser/work/nemochonk/raw/placement_a4_usage.json")
OUT_GATES = Path("/home/ttuser/work/nemochonk/raw/step6a_long_gates.json")
EOS_ID = 2


def _ngram_repeat_stats(ids: list[int], n: int) -> dict:
    if len(ids) < n:
        return {"total": 0, "unique": 0, "repeat_rate": 0.0, "max_freq": 0}
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    c = Counter(grams)
    return {
        "total": len(grams),
        "unique": len(c),
        "repeat_rate": round(1.0 - len(c) / len(grams), 5),
        "max_freq": max(c.values()),
    }


def _gdp_state_stats(model: NemoChonkModelTT, states: dict) -> dict:
    norms = []
    any_nan = False
    any_inf = False
    for blk in model.blocks:
        if blk.mixer_type == "M":
            S = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(states[blk.mixer_idx].S)], dim=0)
            if torch.isnan(S).any():
                any_nan = True
            if torch.isinf(S).any():
                any_inf = True
            norms.append(float(S.norm().item()))
    norms_s = sorted(norms)
    return {
        "n_gdp_layers": len(norms),
        "any_nan": any_nan,
        "any_inf": any_inf,
        "min_norm": round(norms_s[0], 4),
        "median_norm": round(norms_s[len(norms_s) // 2], 4),
        "max_norm": round(norms_s[-1], 4),
        "layer0_norm": round(norms[0], 4),
        "layer_last_norm": round(norms[-1], 4),
    }


def _analyze_usage(cat_logs: dict[str, dict[int, list[list[int]]]]) -> dict:
    layers = sorted(next(iter(cat_logs.values())).keys())
    num_experts = 512
    per_layer = {}
    overall_cov10, overall_cov25, overall_cov50 = [], [], []
    overall_adj1, overall_adj4, overall_adj16 = [], [], []
    overall_cat_jacc25 = []
    total_events = 0
    total_picks = 0

    for li in layers:
        all_counts = Counter()
        cat_top25 = {}
        adj_hits = {1: 0, 4: 0, 16: 0}
        adj_tot = {1: 0, 4: 0, 16: 0}

        for cname, lmap in cat_logs.items():
            seq = lmap[li]
            cc = Counter()
            for t, picked in enumerate(seq):
                total_events += 1
                total_picks += len(picked)
                all_counts.update(picked)
                cc.update(picked)
                pset = set(picked)
                for lag in (1, 4, 16):
                    if t >= lag:
                        win = set()
                        for k in range(max(0, t - lag), t):
                            win.update(seq[k])
                        adj_hits[lag] += len(pset & win)
                        adj_tot[lag] += len(pset)
            cat_top25[cname] = set(e for e, _ in cc.most_common(num_experts // 4))

        tot_l = sum(all_counts.values())
        sorted_c = [c for _, c in all_counts.most_common()]
        cov10 = sum(sorted_c[:51]) / tot_l
        cov25 = sum(sorted_c[:128]) / tot_l
        cov50 = sum(sorted_c[:256]) / tot_l
        active_cnt = len(all_counts)
        # Entropy (bits) out of log2(512) = 9.0
        ent = -sum((c / tot_l) * math.log2(c / tot_l) for c in sorted_c if c > 0)

        # Pairwise Jaccard of hottest 25% across the 4 categories
        cnames = sorted(cat_top25.keys())
        jaccs = []
        for i in range(len(cnames)):
            for j in range(i + 1, len(cnames)):
                a, b = cat_top25[cnames[i]], cat_top25[cnames[j]]
                jaccs.append(len(a & b) / max(len(a | b), 1))
        mean_jacc25 = sum(jaccs) / len(jaccs)

        a1 = adj_hits[1] / max(adj_tot[1], 1)
        a4 = adj_hits[4] / max(adj_tot[4], 1)
        a16 = adj_hits[16] / max(adj_tot[16], 1)

        overall_cov10.append(cov10); overall_cov25.append(cov25); overall_cov50.append(cov50)
        overall_adj1.append(a1); overall_adj4.append(a4); overall_adj16.append(a16)
        overall_cat_jacc25.append(mean_jacc25)

        per_layer[str(li)] = {
            "active_experts": active_cnt,
            "entropy_bits": round(ent, 3),
            "top10pct_coverage": round(cov10, 4),
            "top25pct_coverage": round(cov25, 4),
            "top50pct_coverage": round(cov50, 4),
            "cat_top25_jaccard": round(mean_jacc25, 4),
            "locality_lag1": round(a1, 4),
            "locality_lag4": round(a4, 4),
            "locality_lag16": round(a16, 4),
        }

    def _ms(xs):
        return {"mean": round(sum(xs) / len(xs), 4), "min": round(min(xs), 4), "max": round(max(xs), 4)}

    return {
        "total_token_layer_events": total_events,
        "total_expert_selections": total_picks,
        "categories": {k: len(next(iter(v.values()))) for k, v in cat_logs.items()},
        "summary_across_28_layers": {
            "top10pct_coverage": _ms(overall_cov10),
            "top25pct_coverage": _ms(overall_cov25),
            "top50pct_coverage": _ms(overall_cov50),
            "cat_top25_jaccard": _ms(overall_cat_jacc25),
            "locality_lag1": _ms(overall_adj1),
            "locality_lag4": _ms(overall_adj4),
            "locality_lag16": _ms(overall_adj16),
        },
        "per_layer": per_layer,
    }


def main():
    t0 = time.perf_counter()
    pdata = json.loads(PROMPTS_PATH.read_text())
    cats = pdata["categories_512"]
    long_prompt = [int(x) for x in pdata["long_gen_prompt_ids"]]
    seq_8k = [int(x) for x in pdata["seq_8k"]]

    gate_results = {
        "stage": "Step 6a",
        "gate6a_2_free_2k": {},
        "gate6a_1_drift_8k": {},
    }

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=1150) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=8192,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=8192, capture_now=False)
        try:
            # --- Phase 1 (UNTRACED, 0 active traces): Part A.4 Expert Usage + 1K prefill baseline ---
            t_u0 = time.perf_counter()
            cat_logs = {}
            for cname, tids in cats.items():
                sess.check_health(f"usage_{cname}")
                runner.reset_states()
                rlog = {}
                _ = prefill_chunked(
                    model, [int(x) for x in tids], runner.states, chunk_size=512,
                    session=sess, sync_final_device_state=False, routing_log_by_layer=rlog,
                )
                cat_logs[cname] = rlog
                print(f"[Part A.4] captured {cname}: {len(next(iter(rlog.values())))} tokens x {len(rlog)} layers", flush=True)
            usage = _analyze_usage(cat_logs)
            usage["capture_s"] = round(time.perf_counter() - t_u0, 2)
            OUT_USAGE.write_text(json.dumps(usage, indent=2) + "\n")
            s28 = usage["summary_across_28_layers"]
            print(
                f"[Part A.4 DONE] events={usage['total_token_layer_events']} picks={usage['total_expert_selections']} | "
                f"top25%={s28['top25pct_coverage']['mean']:.3f} top50%={s28['top50pct_coverage']['mean']:.3f} "
                f"cat_jacc25={s28['cat_top25_jaccard']['mean']:.3f} "
                f"loc_lag1={s28['locality_lag1']['mean']:.3f} loc_lag4={s28['locality_lag4']['mean']:.3f} "
                f"loc_lag16={s28['locality_lag16']['mean']:.3f}",
                flush=True,
            )

            # Prefill 1024 tokens of seq_8k untraced for prefill-vs-decode check at depth 1024
            runner.reset_states()
            lg_pre_1024 = prefill_chunked(model, seq_8k[:1024], runner.states, chunk_size=1024, session=sess, sync_final_device_state=True)
            S0_pre_1024 = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].S)], dim=0)

            # --- Phase 2 (TRACED, 1 single mega-trace): Gate 6a.2 (2K free-run) + Gate 6a.1 (8K drift) ---
            runner.capture_mega_trace()

            # Gate 6a.2: Free-running generation >= 2048 tokens (greedy, K1 mega-trace)
            sess.check_health("gate6a_2_start")
            runner.reset_states()
            nxt = 0
            for pos, tid in enumerate(long_prompt):
                nxt, _, _ = runner.step(tid, pos, return_logits=False)
            gen_ids = [nxt]
            cur_pos = len(long_prompt)
            tg0 = time.perf_counter()
            hit_eos = (nxt == EOS_ID)
            while not hit_eos and len(gen_ids) < 2048:
                if len(gen_ids) % 512 == 0:
                    sess.check_health(f"gate6a_2_tok{len(gen_ids)}")
                    print(f"  [Gate 6a.2] generated {len(gen_ids)}/2048 tokens ({len(gen_ids)/(time.perf_counter()-tg0):.2f} tok/s)...", flush=True)
                nxt, _, _ = runner.step(nxt, cur_pos, return_logits=False)
                gen_ids.append(nxt)
                cur_pos += 1
                if nxt == EOS_ID:
                    hit_eos = True
            tg_s = time.perf_counter() - tg0
            ng16 = _ngram_repeat_stats(gen_ids, 16)
            ng32 = _ngram_repeat_stats(gen_ids, 32)
            gdp_after_2k = _gdp_state_stats(model, runner.states)
            gate_results["gate6a_2_free_2k"] = {
                "prompt_len": len(long_prompt),
                "generated_tokens": len(gen_ids),
                "hit_eos": hit_eos,
                "elapsed_s": round(tg_s, 2),
                "tok_per_s": round(len(gen_ids) / max(tg_s, 1e-6), 2),
                "ngram16": ng16,
                "ngram32": ng32,
                "gdp_states_after": gdp_after_2k,
                "gen_ids": gen_ids,
            }
            print(
                f"[Gate 6a.2 Free-2K] gen={len(gen_ids)} eos={hit_eos} {len(gen_ids)/tg_s:.2f} tok/s | "
                f"16-gram repeat={ng16['repeat_rate']:.4f} (max={ng16['max_freq']}) "
                f"32-gram repeat={ng32['repeat_rate']:.4f} (max={ng32['max_freq']}) | "
                f"GDP nan={gdp_after_2k['any_nan']} max_norm={gdp_after_2k['max_norm']}",
                flush=True,
            )

            # Gate 6a.1: 8,192-token full-stack teacher-forced decode drift gate
            sess.check_health("gate6a_1_start")
            runner.reset_states()
            checkpoints = {511, 1023, 2047, 4095, 6143, 8191}
            depth_log = {}
            td0 = time.perf_counter()
            lg_dec_1024 = None
            S0_dec_1024 = None
            for pos, tid in enumerate(seq_8k):
                want_lg = (pos == 1023)
                _, lg_d, _ = runner.step(tid, pos, return_logits=want_lg)
                if want_lg:
                    lg_dec_1024 = lg_d
                    S0_dec_1024 = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(runner.states[0].S)], dim=0)
                if pos in checkpoints:
                    sess.check_health(f"gate6a_1_pos{pos+1}")
                    st_stats = _gdp_state_stats(model, runner.states)
                    el = time.perf_counter() - td0
                    st_stats["elapsed_s"] = round(el, 2)
                    st_stats["avg_ms_per_tok"] = round(1000.0 * el / (pos + 1), 2)
                    depth_log[str(pos + 1)] = st_stats
                    print(
                        f"  [Gate 6a.1 depth={pos+1:4d}] {st_stats['avg_ms_per_tok']:.2f} ms/tok | "
                        f"GDP S norms min={st_stats['min_norm']:.2f} med={st_stats['median_norm']:.2f} max={st_stats['max_norm']:.2f} "
                        f"nan={st_stats['any_nan']} inf={st_stats['any_inf']}",
                        flush=True,
                    )
            td_s = time.perf_counter() - td0
            cmp_1024_lg = compare_tensors(lg_pre_1024, lg_dec_1024)
            cmp_1024_S0 = compare_tensors(S0_pre_1024, S0_dec_1024)
            gate_results["gate6a_1_drift_8k"] = {
                "seq_len": len(seq_8k),
                "total_s": round(td_s, 2),
                "avg_ms_per_tok": round(1000.0 * td_s / len(seq_8k), 2),
                "note": "K1 mega-trace uses dense FP32 MQA up to max_seq_len=8192; checks all 32 GDP recurrent states + 8 DSA layers for drift/NaN/Inf over 8,192 tokens.",
                "pre_vs_dec_at_1024": {
                    "logits": cmp_1024_lg,
                    "top1_eq": int(lg_pre_1024.argmax().item()) == int(lg_dec_1024.argmax().item()),
                    "layer0_gdp_S": cmp_1024_S0,
                },
                "depths": depth_log,
            }
            print(
                f"[Gate 6a.1 8K DONE] {td_s:.1f}s ({1000.0*td_s/len(seq_8k):.2f} ms/tok) | "
                f"1024 pre-vs-dec L0_S_PCC={cmp_1024_S0['pcc']:.7f} lg_PCC={cmp_1024_lg['pcc']:.6f} "
                f"top1_eq={gate_results['gate6a_1_drift_8k']['pre_vs_dec_at_1024']['top1_eq']}",
                flush=True,
            )
        finally:
            runner.close()
            model.deallocate()

    gate_results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_GATES.write_text(json.dumps(gate_results, indent=2) + "\n")
    print(f"Saved {OUT_GATES} ({gate_results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
