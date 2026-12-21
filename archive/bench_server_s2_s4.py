"""S2 + S4 + S5 Live HTTP Server Benchmark (127.0.0.1:8000, started via server/start_server.sh).

Measures:
  1. Prefix-reuse gate (hit vs miss TTFT & exactness).
  2. 6 modes across 8 mixed chat prompts (max_tokens=512, reasoning_effort=medium):
     - plain_m1_greedy (spec_k=0)
     - mtp_k1_greedy (spec_k=1)
     - mtp_k3_greedy (spec_k=3)
     - mtp_adaptive_greedy (spec_k=-1, adaptive K=1 <-> K=3)
     - mtp_k3_sampled (spec_k=3, T=1.0, min_p=0.005, seed=42)
     - mtp_adaptive_sampled (spec_k=-1, T=1.0, min_p=0.005, seed=42)
  3. Exactness gates: K=1, K=3, and Adaptive greedy == Plain M=1 token-for-token (8/8).
"""
from __future__ import annotations

import json
import os
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

URL = "http://127.0.0.1:8000/v1/chat/completions"
HEALTH_URL = "http://127.0.0.1:8000/health"
OUT_PATH = Path(os.environ.get("BENCH_OUT", "/home/ttuser/work/nemochonk/raw/s2_s4_server_bench.json"))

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
    return body, time.perf_counter() - t0


def _get_health() -> Dict[str, Any]:
    with urllib.request.urlopen(HEALTH_URL, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    t_all = time.perf_counter()
    health0 = _get_health()
    print(f"Server health: {health0}", flush=True)

    results: Dict[str, Any] = {
        "stage": "S2+S4+S5 Server Benchmark (Adaptive K + verify_m4 prefill + D2-FP32 norms + 2-tile D3-GDP)",
        "health_start": health0,
        "prefix_reuse_gate": {},
        "modes": {},
    }

    sys_msg = (
        "You are a concise technical assistant specializing in systems engineering, "
        "computer architecture, and distributed algorithms. Answer clearly and accurately."
    )
    t1_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "Briefly define cache coherence in one sentence."},
    ]
    _post({"messages": t1_msgs, "max_tokens": 64, "temperature": 0.0, "spec_k": 1, "prefix_reuse": True})
    r_hit, _ = _post({"messages": t1_msgs, "max_tokens": 64, "temperature": 0.0, "spec_k": 1, "prefix_reuse": True})
    r_miss, _ = _post({"messages": t1_msgs, "max_tokens": 64, "temperature": 0.0, "spec_k": 1, "prefix_reuse": False})
    reuse_exact = (r_hit["token_ids"] == r_miss["token_ids"])
    results["prefix_reuse_gate"] = {
        "prompt_tokens": r_hit["usage"]["prompt_tokens"],
        "reused_tokens_on_hit": r_hit["usage"]["prefix_reused_tokens"],
        "prefill_ms_hit": r_hit["timings"]["prefill_ms"],
        "prefill_ms_disabled": r_miss["timings"]["prefill_ms"],
        "ttft_ms_hit": r_hit["timings"]["ttft_ms"],
        "ttft_ms_disabled": r_miss["timings"]["ttft_ms"],
        "tokens_exact_match": reuse_exact,
    }
    print(
        f"[Prefix-Reuse Gate] reused={r_hit['usage']['prefix_reused_tokens']}/{r_hit['usage']['prompt_tokens']} "
        f"prefill={r_hit['timings']['prefill_ms']:.1f}ms vs {r_miss['timings']['prefill_ms']:.1f}ms | exact={reuse_exact}",
        flush=True,
    )

    mode_specs = [
        ("plain_m1_greedy",      {"temperature": 0.0, "spec_k": 0, "max_tokens": 512, "prefix_reuse": False}),
        ("mtp_k1_greedy",        {"temperature": 0.0, "spec_k": 1, "max_tokens": 512, "prefix_reuse": False}),
        ("mtp_k3_greedy",        {"temperature": 0.0, "spec_k": 3, "max_tokens": 512, "prefix_reuse": False}),
        ("mtp_adaptive_greedy",  {"temperature": 0.0, "spec_k": -1, "max_tokens": 512, "prefix_reuse": False}),
        ("mtp_k3_sampled",       {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "seed": 42, "spec_k": 3, "max_tokens": 512, "prefix_reuse": False}),
        ("mtp_adaptive_sampled", {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "seed": 42, "spec_k": -1, "max_tokens": 512, "prefix_reuse": False}),
    ]

    for mname, mcfg in mode_specs:
        rows = []
        tot_tok = tot_dec_tok = tot_cycles = 0
        tot_dec_s = tot_client_s = 0.0
        ttfts = []
        by_cat: Dict[str, List[float]] = {}

        for cat, pid, prompt in PROMPTS:
            payload = {"messages": [{"role": "user", "content": prompt}], "reasoning_effort": "medium", **mcfg}
            resp, client_s = _post(payload)
            u = resp["usage"]; tm = resp["timings"]
            n_gen = u["completion_tokens"]; n_dec = max(n_gen - 1, 0)
            dec_s = tm["decode_ms"] / 1000.0
            tot_tok += n_gen; tot_dec_tok += n_dec
            tot_dec_s += dec_s; tot_client_s += client_s; tot_cycles += tm["cycles"]
            ttfts.append(tm["ttft_ms"])
            by_cat.setdefault(cat, []).append(tm["decode_tok_s"])
            rows.append({
                "category": cat, "id": pid,
                "prompt_tokens": u["prompt_tokens"], "completion_tokens": n_gen,
                "finish_reason": resp["choices"][0]["finish_reason"],
                "client_wall_s": round(client_s, 3), "ttft_ms": tm["ttft_ms"],
                "decode_ms": tm["decode_ms"], "cycles": tm["cycles"],
                "tok_per_cycle": tm["tok_per_cycle"], "decode_tok_s": tm["decode_tok_s"],
                "client_e2e_tok_s": round(n_gen / max(client_s, 1e-6), 2),
                "token_ids": resp["token_ids"],
            })

        w_dec = round(tot_dec_tok / max(tot_dec_s, 1e-6), 2)
        w_e2e = round(tot_tok / max(tot_client_s, 1e-6), 2)
        w_tpc = round(tot_dec_tok / max(tot_cycles, 1), 3)
        med_ttft = round(statistics.median(ttfts), 1)
        gap_pct = round(100.0 * (w_dec - w_e2e) / max(w_dec, 1e-6), 1)
        results["modes"][mname] = {
            "total_completion_tokens": tot_tok,
            "token_weighted_decode_tok_s": w_dec,
            "token_weighted_client_e2e_tok_s": w_e2e,
            "decode_vs_e2e_gap_pct": gap_pct,
            "median_ttft_ms": med_ttft,
            "token_weighted_tok_per_cycle": w_tpc,
            "eos_count": sum(1 for r in rows if r["finish_reason"] == "stop"),
            "by_category": {c: round(statistics.median(vs), 2) for c, vs in by_cat.items()},
            "prompts": rows,
        }
        print(
            f"==> [{mname:20s}] dec={w_dec:5.2f} | e2e={w_e2e:5.2f} (gap={gap_pct:4.1f}%) | "
            f"med_ttft={med_ttft:5.0f}ms | tok/cyc={w_tpc:.3f} | eos={results['modes'][mname]['eos_count']}/{len(rows)}",
            flush=True,
        )

    p_rows = results["modes"]["plain_m1_greedy"]["prompts"]
    for mkey in ("mtp_k1_greedy", "mtp_k3_greedy", "mtp_adaptive_greedy"):
        k_rows = results["modes"][mkey]["prompts"]
        ex = {pr["id"]: (pr["token_ids"] == kr["token_ids"]) for pr, kr in zip(p_rows, k_rows)}
        results[f"exactness_{mkey}_vs_plain"] = {
            "exact_count": f"{sum(ex.values())}/{len(p_rows)}",
            "all_exact": all(ex.values()),
            "per_prompt": ex,
        }
        print(f"[Exactness {mkey} vs plain] {sum(ex.values())}/{len(p_rows)} exact", flush=True)

    results["health_end"] = _get_health()
    results["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
