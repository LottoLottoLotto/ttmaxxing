"""Remaining K2.4 + Audit Item 3 Gates:
1. Audit Item 3 (behavioural check): 4 chat prompts (256-512 tokens), 128-token greedy continuation
   after (a) chunked K3 prefill vs (b) token-by-token K2 decode. Reports first divergence position,
   logit top-2 margin at divergence, and decoded text.
2. K2.4 widened teacher-forced gate: 4 prompts x 128 tokens with per-layer routing agreement
   (K2 vs stock GDP, 4*128*28 = 14,336 layer-token events = 143,360 picks) + last-token logit PCC.
3. K2.4 4/4 model-card prompts to EOS=2 on traced K2 M=1 greedy.
4. K2.4 8,192-token full-stack drift gate on traced K2 M=1 (all 32 GDP layers S norms, zero NaN/Inf).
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
PROMPTS_PATH = Path("/home/ttuser/work/scratch/n3_example_prompts.json")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/k2_k3_remaining_gates.json")
EOS_ID = 2


def build_behavioural_prompts(tok: FastTekkenV15) -> list[dict]:
    specs = [
        (
            "chat_code_300",
            "You are a senior systems engineer. Review the following specification carefully and implement a concise Python module.\n"
            + ("Background note on memory-safe ring buffers and deterministic lock-free queues in embedded firmware. " * 14)
            + "\nTask: Write a Python function `lru_cache_simple(capacity: int)` or class `LRUCache` with `get(key)` and `put(key, value)` in O(1) time using `collections.OrderedDict`. Keep the answer concise.",
        ),
        (
            "chat_math_300",
            "You are a careful mathematics tutor. Read the problem context and solve it step by step.\n"
            + ("Recall that modular arithmetic preserves addition and multiplication, and Fermat's little theorem applies for prime moduli. " * 12)
            + "\nProblem: Find the remainder when 7^100 is divided by 13. Show each step clearly and state the final remainder.",
        ),
        (
            "chat_summary_380",
            "Read the following technical report excerpt and summarize the three main findings in bullet points.\n"
            + (
                "In Q3 2026, the telemetry cluster processed 14.2 billion events across four regional nodes. "
                "Latency spikes above 95 ms occurred only during schema migrations when write-ahead logs saturated NVMe queues. "
                "Enabling batched fsync reduced p99 tail latency from 118 ms to 24 ms without data loss. "
                "Meanwhile, cold-tier compression switched from gzip to zstd level 3, cutting storage footprint by 31 percent and CPU load by 19 percent. "
                * 4
            )
            + "\nProvide exactly three concise bullet points summarizing the findings.",
        ),
        (
            "chat_qa_320",
            "Answer the question based strictly on the provided reference notes.\n"
            + (
                "Reference notes: The Blackhole P300c board carries two Tensix chips connected via Ethernet links. "
                "A QuietBox workstation with two P300c boards forms a 4-chip 1x4 ring topology with 31.83 GiB usable DRAM per chip. "
                "NemoChonk-Nano-95B uses 32 Gated Delta Product layers, 8 DeepSeek Sparse Attention layers, 4 dense FFN layers, and 28 Shortcut MoE layers. "
                * 4
            )
            + "\nQuestion: How many GDP layers, DSA layers, and MoE layers does NemoChonk-Nano-95B have, and how much usable DRAM is on each chip?",
        ),
    ]
    out = []
    for name, user_msg in specs:
        ids = tok.format_chat([{"role": "user", "content": user_msg}])
        out.append({"name": name, "token_ids": ids, "len": len(ids)})
    return out


def top2_margin(logits: torch.Tensor) -> tuple[int, int, float]:
    vals, idxs = torch.topk(logits.float(), 2)
    return int(idxs[0].item()), int(idxs[1].item()), float((vals[0] - vals[1]).item())


def main():
    t0 = time.perf_counter()
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    example_prompts = json.loads(PROMPTS_PATH.read_text())
    beh_prompts = build_behavioural_prompts(tok)

    results = {
        "stage": "K2.4 remaining gates + Audit Item 3",
        "audit_item3_behavioural": [],
        "k2_vs_stock_4x128": {},
        "model_card_4_prompts": [],
        "drift_8192_k2": {},
    }

    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=1200) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md,
            MODEL_DIR,
            cache_dir=STOCK_CACHE,
            max_seq_len=8192,
            session=sess,
            use_k1=True,
            k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=8192, capture_now=False)

        try:
            # ==================================================================
            # PART 1: K2 vs Stock GDP widened teacher-forced gate (4 prompts x 128 toks)
            # Runs untraced BEFORE trace capture -> zero allocator warnings.
            # ==================================================================
            print("\n=== Part 1: K2 vs Stock GDP widened teacher-forced (4 x 128 toks) ===", flush=True)
            tf_seqs = [p["token_ids"][:128] for p in beh_prompts]
            total_events = 0
            total_picks_match = 0
            total_exact_layers = 0
            per_prompt_tf = []

            for p_idx, seq in enumerate(tf_seqs):
                # Stock GDP pass
                runner.use_k2 = False
                runner.reset_states()
                stock_routes = []
                stock_lg = None
                for pos, tid in enumerate(seq):
                    _, lg, rmap = runner.step(tid, pos, return_logits=(pos == len(seq) - 1), record_routing=True)
                    stock_routes.append(rmap)
                    if pos == len(seq) - 1:
                        stock_lg = lg

                # Fused K2 pass
                runner.use_k2 = True
                runner.reset_states()
                k2_routes = []
                k2_lg = None
                for pos, tid in enumerate(seq):
                    _, lg, rmap = runner.step(tid, pos, return_logits=(pos == len(seq) - 1), record_routing=True)
                    k2_routes.append(rmap)
                    if pos == len(seq) - 1:
                        k2_lg = lg

                p_match = 0
                p_exact = 0
                p_events = 0
                for pos in range(len(seq)):
                    for li, s_list in stock_routes[pos].items():
                        k_list = k2_routes[pos][li]
                        ov = len(set(s_list) & set(k_list))
                        p_match += ov
                        if ov == 10:
                            p_exact += 1
                        p_events += 1
                assert p_events == len(seq) * 28 and p_match > 0, f"Routing audit broken: events={p_events} match={p_match}"
                total_events += p_events
                total_picks_match += p_match
                total_exact_layers += p_exact

                c = compare_tensors(stock_lg, k2_lg)
                s_top1 = int(stock_lg.argmax().item())
                k_top1 = int(k2_lg.argmax().item())
                row = {
                    "prompt": beh_prompts[p_idx]["name"],
                    "n_tokens": len(seq),
                    "last_logits_pcc": round(c["pcc"], 7),
                    "last_logits_max_abs": round(c["max_abs"], 6),
                    "top1_match": (s_top1 == k_top1),
                    "routing_picks_pct": round(100.0 * p_match / (p_events * 10), 4),
                    "exact_10of10_layers_pct": round(100.0 * p_exact / p_events, 4),
                }
                per_prompt_tf.append(row)
                print(
                    f"  [{row['prompt']}] last_PCC={row['last_logits_pcc']:.7f} top1_eq={row['top1_match']} "
                    f"routing={row['routing_picks_pct']:.3f}% exact10={row['exact_10of10_layers_pct']:.2f}%",
                    flush=True,
                )

            results["k2_vs_stock_4x128"] = {
                "total_layer_token_events": total_events,
                "total_picks": total_events * 10,
                "routing_picks_match_pct": round(100.0 * total_picks_match / (total_events * 10), 4),
                "exact_10of10_layers_pct": round(100.0 * total_exact_layers / total_events, 4),
                "per_prompt": per_prompt_tf,
            }

            # ==================================================================
            # PART 2: Audit Item 3 — Behavioural Check (4 prompts 256-512 toks, 128 greedy toks)
            # Run K3 prefill -> 128 untraced? No, faster: do K3 prefill -> capture? Wait:
            # We cannot run untraced prefill while mega-trace is active!
            # So run ALL 4 K3-prefill + 128-tok continuations with untraced/K3? Wait:
            # We can capture, release around prefill — OR just run K3 prefill first and
            # save the 128-tok continuation using untraced? Untraced takes ~80ms/tok -> 128*0.08 = 10s/prompt!
            # Even better: capture mega-trace ONCE after Part 2a (or release/recapture is only 1.1s!).
            # Let's release/recapture? No, easiest and fastest with ZERO trace churn:
            #   (a) Run all 4 K3-prefills + 128-tok untraced K2 continuations (4 * 11s = 44s total)
            #       Wait: we already proved traced K2 == untraced K2 bit-for-bit (max_abs = 0.0)!
            #   (b) Capture mega-trace ONCE -> run:
            #       - Part 2b: token-by-token K2 decode of all 4 prompts + 128 greedy toks (4 * ~450 * 44ms = ~79s)
            #       - Part 3: 4/4 model-card prompts to EOS (traced K2 M=1)
            #       - Part 4: 8,192-token full-stack drift gate (traced K2 M=1, ~360s)
            # ==================================================================
            print("\n=== Part 2a: Audit Item 3 — K3 Prefill + 128 greedy tokens (4 prompts) ===", flush=True)
            runner.use_k2 = True
            k3_continuations = {}
            for bp in beh_prompts:
                ids = bp["token_ids"]
                runner.reset_states()
                lg = prefill_chunked(model, ids, runner.states, chunk_size=256, session=sess, use_k3=True)
                t1, t2, m0 = top2_margin(lg)
                gen = [t1]
                margins = [m0]
                cur = t1
                pos = len(ids)
                for _ in range(127):
                    if cur == EOS_ID:
                        break
                    _, lg, _ = runner.step(cur, pos, return_logits=True, record_routing=True)
                    t1, t2, m = top2_margin(lg)
                    gen.append(t1)
                    margins.append(m)
                    cur = t1
                    pos += 1
                k3_continuations[bp["name"]] = {"gen": gen, "margins": margins, "text": tok.decode(gen)}
                print(f"  [K3 {bp['name']} T={len(ids)}] gen={len(gen)} tok | preview={tok.decode(gen[:30])!r}", flush=True)

            # Capture ONE mega-trace for Parts 2b, 3, 4!
            print("\n=== Capturing K2 Mega-Trace (max_seq_len=8192) ===", flush=True)
            runner.capture_mega_trace()

            print("\n=== Part 2b: Audit Item 3 — Token-by-token K2 decode + 128 greedy tokens ===", flush=True)
            for bp in beh_prompts:
                ids = bp["token_ids"]
                runner.reset_states()
                nxt = -1
                lg = None
                for pos, tid in enumerate(ids):
                    is_last = (pos == len(ids) - 1)
                    nxt, lg, _ = runner.step(tid, pos, return_logits=is_last, record_routing=False)
                t1, t2, m0 = top2_margin(lg)
                gen_dec = [t1]
                dec_margins = [m0]
                cur = t1
                pos = len(ids)
                for _ in range(127):
                    if cur == EOS_ID:
                        break
                    nxt, lg, _ = runner.step(cur, pos, return_logits=True, record_routing=False)
                    t1, t2, m = top2_margin(lg)
                    gen_dec.append(t1)
                    dec_margins.append(m)
                    cur = t1
                    pos += 1

                gen_k3 = k3_continuations[bp["name"]]["gen"]
                k3_margins = k3_continuations[bp["name"]]["margins"]
                first_div = None
                div_k3_margin = None
                div_dec_margin = None
                for i in range(min(len(gen_k3), len(gen_dec))):
                    if gen_k3[i] != gen_dec[i]:
                        first_div = i
                        div_k3_margin = round(k3_margins[i], 4)
                        div_dec_margin = round(dec_margins[i], 4)
                        break
                row = {
                    "name": bp["name"],
                    "prompt_len": len(ids),
                    "k3_gen_len": len(gen_k3),
                    "dec_gen_len": len(gen_dec),
                    "exact_match_128": (gen_k3 == gen_dec),
                    "first_divergence_pos": first_div,
                    "k3_top2_margin_at_div": div_k3_margin,
                    "dec_top2_margin_at_div": div_dec_margin,
                    "k3_text_preview": k3_continuations[bp["name"]]["text"][:240],
                    "dec_text_preview": tok.decode(gen_dec)[:240],
                }
                results["audit_item3_behavioural"].append(row)
                print(
                    f"  [{bp['name']} T={len(ids)}] exact={row['exact_match_128']} first_div={first_div} "
                    f"margins=(k3={div_k3_margin}, dec={div_dec_margin})",
                    flush=True,
                )

            # ==================================================================
            # PART 3: 4/4 Model-Card Prompts to EOS (traced K2 M=1 greedy)
            # ==================================================================
            print("\n=== Part 3: 4/4 Model-Card Prompts to EOS (traced K2 M=1 greedy) ===", flush=True)
            for ep in example_prompts:
                ids = [int(x) for x in ep["token_ids"]]
                max_new = min(int(ep.get("max_new_tokens", 256)), 512)
                runner.reset_states()
                nxt = -1
                for pos, tid in enumerate(ids):
                    nxt, _, _ = runner.step(tid, pos, return_logits=False, record_routing=False)
                gen = [int(nxt)]
                t_g0 = time.perf_counter()
                cur = int(nxt)
                pos = len(ids)
                for _ in range(max_new - 1):
                    if cur == EOS_ID:
                        break
                    nxt, _, _ = runner.step(cur, pos, return_logits=False, record_routing=False)
                    cur = int(nxt)
                    gen.append(cur)
                    pos += 1
                t_g = time.perf_counter() - t_g0
                hit_eos = (gen[-1] == EOS_ID)
                tok_s = (len(gen) - 1) / t_g if t_g > 0 and len(gen) > 1 else 0.0
                row = {
                    "name": ep["name"],
                    "prompt_len": len(ids),
                    "gen_tokens": len(gen),
                    "hit_eos": hit_eos,
                    "decode_tok_s": round(tok_s, 2),
                    "text_preview": tok.decode(gen)[:240],
                }
                results["model_card_4_prompts"].append(row)
                print(
                    f"  [{ep['name']}] gen={len(gen)} hit_eos={hit_eos} {tok_s:.2f} tok/s | {row['text_preview'][:80]!r}",
                    flush=True,
                )

            # ==================================================================
            # PART 4: 8,192-Token Full-Stack Drift Gate on Traced K2 M=1
            # ==================================================================
            print("\n=== Part 4: 8,192-Token Full-Stack Drift Gate on Traced K2 M=1 ===", flush=True)
            base_ids = beh_prompts[0]["token_ids"] + beh_prompts[1]["token_ids"] + beh_prompts[2]["token_ids"] + beh_prompts[3]["token_ids"]
            seq_8k = (base_ids * ((8192 // len(base_ids)) + 1))[:8192]
            runner.reset_states()
            checkpoints = [512, 1024, 2048, 4096, 8192]
            ckpt_stats = []
            t_8k0 = time.perf_counter()
            t_win0 = t_8k0
            win_start = 0
            any_nan = False
            any_inf = False

            for pos, tid in enumerate(seq_8k):
                runner.step(tid, pos, return_logits=False, record_routing=False)
                step_num = pos + 1
                if step_num in checkpoints:
                    ttnn.synchronize_device(md)
                    t_now = time.perf_counter()
                    ms_per_tok = 1000.0 * (t_now - t_win0) / (step_num - win_start)
                    norms = []
                    gdp_layers = [blk.mixer_idx for blk in model.blocks if blk.mixer_type == "M"]
                    for li in gdp_layers:
                        S_t = ttnn.to_torch(ttnn.get_device_tensors(runner.states[li].S)[0]).float()
                        if torch.isnan(S_t).any():
                            any_nan = True
                        if torch.isinf(S_t).any():
                            any_inf = True
                        norms.append(float(S_t.norm().item()))
                    norms_s = sorted(norms)
                    c_row = {
                        "pos": step_num,
                        "ms_per_tok": round(ms_per_tok, 2),
                        "S_norm_min": round(norms_s[0], 3),
                        "S_norm_med": round(norms_s[len(norms_s) // 2], 3),
                        "S_norm_max": round(norms_s[-1], 3),
                        "any_nan": any_nan,
                        "any_inf": any_inf,
                    }
                    ckpt_stats.append(c_row)
                    print(
                        f"  [pos={step_num:4d}] {ms_per_tok:.2f} ms/tok | "
                        f"S_norm min={c_row['S_norm_min']:.2f} med={c_row['S_norm_med']:.2f} max={c_row['S_norm_max']:.2f} "
                        f"nan={any_nan} inf={any_inf}",
                        flush=True,
                    )
                    t_win0 = time.perf_counter()
                    win_start = step_num

            t_8k = time.perf_counter() - t_8k0
            results["drift_8192_k2"] = {
                "total_tokens": 8192,
                "total_s": round(t_8k, 2),
                "mean_ms_per_tok": round(1000.0 * t_8k / 8192, 2),
                "any_nan": any_nan,
                "any_inf": any_inf,
                "checkpoints": ckpt_stats,
                "passed": (not any_nan and not any_inf and ckpt_stats[-1]["S_norm_max"] < 200.0),
            }
        finally:
            runner.close()
            model.deallocate()

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_PATH} ({results['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
