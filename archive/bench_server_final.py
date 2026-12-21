"""Step 6b: Server-path benchmark (Glimmer rules) + Prefix-Reuse Trigger Matrix + Drafted==Plain Exactness.

Runs against the live NemoChonk HTTP server on 127.0.0.1:8000 (started via server/start_server.sh).
"""
from __future__ import annotations

import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

URL = "http://127.0.0.1:8000/v1/chat/completions"
HEALTH_URL = "http://127.0.0.1:8000/health"
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/final_server_bench.json")

PROMPTS = [
    ("code", "code_1", "Write a clean, self-contained Python function implementing an LRU cache with O(1) get and put using a doubly linked list and a dict, without OrderedDict. Include brief type hints and 3 unit tests."),
    ("code", "code_2", "Write a Python function to merge overlapping half-open intervals [start, end) and find the total covered length, handling empty input and touching intervals cleanly."),
    ("math", "math_1", "Find the number of positive integers n <= 1000 that are divisible by 3 or 5 but not by 15. Show each step clearly."),
    ("math", "math_2", "A fair six-sided die is rolled until a 6 appears. What is the expected number of rolls, and what is the probability it takes at most 3 rolls? Give exact fractions."),
    ("prose", "prose_1", "Write a concise three-paragraph overview explaining how mechanical marine chronometers solved the longitude problem in the 18th century."),
    ("prose", "prose_2", "Describe in two clear paragraphs why deep-sea hydrothermal vents support chemosynthetic ecosystems without sunlight."),
    ("qa", "qa_1", "What is the difference between TCP and UDP? Answer concisely in 4 bullet points covering reliability, ordering, header overhead, and typical use cases."),
    ("qa", "qa_2", "Explain the difference between a process and a thread in Linux in 4 concise bullet points."),
]


def _post(payload: Dict[str, Any], timeout: int = 300) -> tuple[Dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    client_s = time.perf_counter() - t0
    return body, client_s


def _get_health() -> Dict[str, Any]:
    with urllib.request.urlopen(HEALTH_URL, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    t_all = time.perf_counter()
    health0 = _get_health()
    print(f"Server health: {health0}", flush=True)

    results: Dict[str, Any] = {
        "stage": "Final D3+D4b Server Benchmark",
        "health_start": health0,
        "prefix_reuse_gate": {},
        "modes": {},
        "exactness_k1_vs_plain": {},
    }

    # --- 1. Prefix-Reuse Trigger Matrix (exactness + prefill speedup) ---
    sys_msg = (
        "You are a concise technical assistant specializing in systems engineering, "
        "computer architecture, and distributed algorithms. Answer clearly and accurately."
    )
    t1_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "Briefly define cache coherence in one sentence."},
    ]
    r1, _ = _post({"messages": t1_msgs, "max_tokens": 64, "temperature": 0.0, "spec_k": 1, "prefix_reuse": True})

    # Same prefix up to len(t1_prompt)-1 -> exact repeated prompt hit AND multi-turn suffix hit
    t2_msgs = t1_msgs + [
        {"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
        {"role": "user", "content": "Now name two classic cache coherence protocols."},
    ]
    # First seed prefix with t1_msgs -> repeat exact t1_msgs with reuse=True vs reuse=False
    r_hit, c_hit = _post({"messages": t1_msgs, "max_tokens": 64, "temperature": 0.0, "spec_k": 1, "prefix_reuse": True})
    r_miss, c_miss = _post({"messages": t1_msgs, "max_tokens": 64, "temperature": 0.0, "spec_k": 1, "prefix_reuse": False})
    reuse_exact = (r_hit["token_ids"] == r_miss["token_ids"])
    results["prefix_reuse_gate"] = {
        "prompt_tokens": r_hit["usage"]["prompt_tokens"],
        "reused_tokens_on_hit": r_hit["usage"]["prefix_reused_tokens"],
        "reused_tokens_on_disabled": r_miss["usage"]["prefix_reused_tokens"],
        "prefill_ms_hit": r_hit["timings"]["prefill_ms"],
        "prefill_ms_disabled": r_miss["timings"]["prefill_ms"],
        "ttft_ms_hit": r_hit["timings"]["ttft_ms"],
        "ttft_ms_disabled": r_miss["timings"]["ttft_ms"],
        "tokens_exact_match": reuse_exact,
        "gen_len": len(r_hit["token_ids"]),
    }
    print(
        f"[Prefix-Reuse Gate] reused={r_hit['usage']['prefix_reused_tokens']}/{r_hit['usage']['prompt_tokens']} "
        f"prefill={r_hit['timings']['prefill_ms']:.1f}ms vs {r_miss['timings']['prefill_ms']:.1f}ms | "
        f"exact={reuse_exact}",
        flush=True,
    )

    # --- 2. Server-path benchmark across 3 modes (plain M=1 greedy, MTP K=1 greedy, MTP K=3 sampled) ---
    mode_specs = [
        ("plain_m1_greedy", {"temperature": 0.0, "spec_k": 0, "max_tokens": 512, "prefix_reuse": False}),
        ("mtp_k1_greedy",   {"temperature": 0.0, "spec_k": 1, "max_tokens": 512, "prefix_reuse": False}),
        ("mtp_k3_greedy",   {"temperature": 0.0, "spec_k": 3, "max_tokens": 512, "prefix_reuse": False}),
        ("mtp_k3_sampled",  {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "seed": 42, "spec_k": 3, "max_tokens": 512, "prefix_reuse": False}),
    ]

    for mname, mcfg in mode_specs:
        rows = []
        tot_tok = 0
        tot_dec_tok = 0
        tot_dec_s = 0.0
        tot_client_s = 0.0
        tot_cycles = 0
        by_cat: Dict[str, List[float]] = {}

        for cat, pid, prompt in PROMPTS:
            payload = {
                "messages": [{"role": "user", "content": prompt}],
                "reasoning_effort": "medium",
                **mcfg,
            }
            resp, client_s = _post(payload)
            u = resp["usage"]
            tm = resp["timings"]
            n_gen = u["completion_tokens"]
            n_dec = max(n_gen - 1, 0)
            dec_s = tm["decode_ms"] / 1000.0
            tot_tok += n_gen
            tot_dec_tok += n_dec
            tot_dec_s += dec_s
            tot_client_s += client_s
            tot_cycles += tm["cycles"]
            by_cat.setdefault(cat, []).append(tm["decode_tok_s"])

            row = {
                "category": cat,
                "id": pid,
                "prompt_tokens": u["prompt_tokens"],
                "completion_tokens": n_gen,
                "thinking_tokens": u["thinking_tokens"],
                "final_tokens": u["final_tokens"],
                "finish_reason": resp["choices"][0]["finish_reason"],
                "client_wall_s": round(client_s, 3),
                "ttft_ms": tm["ttft_ms"],
                "decode_ms": tm["decode_ms"],
                "cycles": tm["cycles"],
                "tok_per_cycle": tm["tok_per_cycle"],
                "accepted_hist": tm["accepted_hist"],
                "decode_tok_s": tm["decode_tok_s"],
                "client_e2e_tok_s": round(n_gen / max(client_s, 1e-6), 2),
                "token_ids": resp["token_ids"],
            }
            rows.append(row)
            print(
                f"  [{mname:15s} | {pid:7s}] gen={n_gen:3d} (think={u['thinking_tokens']:3d} fin={u['final_tokens']:3d}) "
                f"fin={row['finish_reason']:6s} ttft={tm['ttft_ms']:6.0f}ms dec={tm['decode_tok_s']:5.2f} tok/s "
                f"t/cyc={tm['tok_per_cycle']:.2f} client={client_s:.2f}s",
                flush=True,
            )

        cat_summary = {
            c: {
                "median_decode_tok_s": round(statistics.median(vs), 2),
                "min_decode_tok_s": round(min(vs), 2),
                "max_decode_tok_s": round(max(vs), 2),
            }
            for c, vs in by_cat.items()
        }
        w_dec_tok_s = round(tot_dec_tok / max(tot_dec_s, 1e-6), 2)
        w_e2e_tok_s = round(tot_tok / max(tot_client_s, 1e-6), 2)
        w_tok_cyc = round(tot_dec_tok / max(tot_cycles, 1), 3)
        results["modes"][mname] = {
            "total_completion_tokens": tot_tok,
            "total_decode_tokens": tot_dec_tok,
            "total_decode_s": round(tot_dec_s, 2),
            "total_client_wall_s": round(tot_client_s, 2),
            "total_cycles": tot_cycles,
            "token_weighted_decode_tok_s": w_dec_tok_s,
            "token_weighted_client_e2e_tok_s": w_e2e_tok_s,
            "token_weighted_tok_per_cycle": w_tok_cyc,
            "eos_count": sum(1 for r in rows if r["finish_reason"] == "stop"),
            "by_category": cat_summary,
            "prompts": rows,
        }
        print(
            f"==> [{mname}] weighted_decode={w_dec_tok_s:.2f} tok/s | weighted_e2e={w_e2e_tok_s:.2f} tok/s | "
            f"tok/cyc={w_tok_cyc:.3f} | tokens={tot_tok} | eos={results['modes'][mname]['eos_count']}/{len(rows)}",
            flush=True,
        )

    # --- 3. Exactness gate: MTP K=1 greedy == Plain M=1 greedy token-for-token on all 8 prompts ---
    p_rows = results["modes"]["plain_m1_greedy"]["prompts"]
    k1_rows = results["modes"]["mtp_k1_greedy"]["prompts"]
    ex_map = {}
    n_eq = 0
    for pr, kr in zip(p_rows, k1_rows):
        eq = (pr["token_ids"] == kr["token_ids"])
        if eq:
            n_eq += 1
        ex_map[pr["id"]] = eq
    results["exactness_k1_vs_plain"] = {
        "exact_count": f"{n_eq}/{len(p_rows)}",
        "all_exact": (n_eq == len(p_rows)),
        "per_prompt": ex_map,
    }
    print(f"[Exactness Gate K=1 vs Plain M=1] {n_eq}/{len(p_rows)} exact: {ex_map}", flush=True)
    k3_rows = results["modes"]["mtp_k3_greedy"]["prompts"]
    ex3 = {pr["id"]: (pr["token_ids"] == kr["token_ids"]) for pr, kr in zip(p_rows, k3_rows)}
    n_eq3 = sum(ex3.values())
    results["exactness_k3_vs_plain"] = {"exact_count": f"{n_eq3}/{len(p_rows)}", "all_exact": (n_eq3 == len(p_rows)), "per_prompt": ex3}
    print(f"[Exactness Gate K=3 vs Plain M=1] {n_eq3}/{len(p_rows)} exact: {ex3}", flush=True)

    results["health_end"] = _get_health()
    results["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
