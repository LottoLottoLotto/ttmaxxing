"""Build and freeze the Stage 1 quantization evaluation set (quant/eval_set_v1.json) with SHA-256.

Includes:
  - 4 x 128 teacher-forced chat prompts (code_1, math_1, prose_1, qa_1 from s8_server_bench.json)
  - p256_inst + p256 (haystack) from step6a_prompts.json
  - 8 held-out prompts of mixed type (code, math, logic, summarization, tool-call, science Q&A, multi-turn, prose)
Total: 14 prompts (~1,600+ teacher-forced positions). Disjoint from any future calibration set.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
S8_BENCH = Path("/home/ttuser/work/nemochonk/raw/s8_server_bench.json")
AUDIT_256 = Path("/home/ttuser/work/scratch/audit_cpu_ref_256.pt")
OUT_PATH = Path("/home/ttuser/work/nemochonk/quant/eval_set_v1.json")

S8_TEXTS = {
    "code_1": "Write a clean, self-contained Python function implementing an LRU cache with O(1) get and put using a doubly linked list and a dict, without OrderedDict. Include brief type hints and 3 unit tests.",
    "math_1": "Find the number of positive integers n <= 1000 that are divisible by 3 or 5 but not by 15. Show each step clearly.",
    "prose_1": "Write a concise three-paragraph overview explaining how mechanical marine chronometers solved the longitude problem in the 18th century.",
    "qa_1": "What is the difference between TCP and UDP? Answer concisely in 4 bullet points covering reliability, ordering, header overhead, and typical use cases.",
}

HELDOUT_PROMPTS = [
    ("ho_code_dp", "code", "Implement Levenshtein edit distance in Python with O(min(m, n)) space complexity, and trace its DP table on 'kitten' -> 'sitting'."),
    ("ho_math_prob", "math", "A medical test has 99% sensitivity and 95% specificity for a disease with 1% prevalence. Given a positive test, what is the exact posterior probability of having the disease?"),
    ("ho_reason_logic", "reasoning", "Three boxes are labeled Apples, Oranges, and Mixed. Every label is wrong. You may draw one fruit from one box without looking inside. Which box do you draw from, and how do you deduce all three labels?"),
    ("ho_summ_tech", "summarize", "Summarize in two sentences: A B-tree is a self-balancing search tree that maintains sorted data and allows searches, sequential access, insertions, and deletions in logarithmic time. Unlike binary search trees, B-trees are optimized for storage systems that read and write large blocks of data, minimizing disk I/O by keeping branching factors high and tree height shallow."),
    ("ho_tool_call", "tool_call", "You have a tool get_weather(city: str, units: 'celsius'|'fahrenheit'). The user asks: 'What is the weather in Tokyo in Celsius and in London in Fahrenheit?' Output the two JSON tool calls."),
    ("ho_qa_science", "qa", "Briefly explain the role of Photosystem II, the electron transport chain, and ATP synthase in the light-dependent reactions of photosynthesis."),
    ("ho_multiturn", "multiturn", "User: Why does a composite SQL index on (a, b) speed up WHERE a = 1 AND b = 2, but not WHERE b = 2 alone?\nAssistant: Because a B-tree composite index is sorted lexicographically by a first, then b within each a.\nUser: What if the query is WHERE a > 1 AND b = 2?"),
    ("ho_prose_hist", "prose", "Write a short paragraph describing how Johannes Gutenberg's movable metal type press transformed book production in 15th-century Europe."),
]


def chat_wrap(tok: FastTekkenV15, msg: str) -> list[int]:
    return [1, 3] + tok.encode_text(msg) + [4]


def main():
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    s8 = json.loads(S8_BENCH.read_text())
    plain_by_id = {p["id"]: p for p in s8["modes"]["plain_m1_greedy"]["prompts"]}
    a256 = torch.load(AUDIT_256, map_location="cpu", weights_only=False)

    items = []
    # 1. 4 x 128 teacher-forced chat prompts (prompt + first 128 greedy tokens)
    for pid, txt in S8_TEXTS.items():
        p_ids = chat_wrap(tok, txt)
        out_ids = [int(x) for x in plain_by_id[pid]["token_ids"][:128]]
        items.append({
            "id": f"tf128_{pid}",
            "group": "tf128",
            "prompt_len": len(p_ids),
            "token_ids": p_ids + out_ids,
        })

    # 2. p256_inst and p256 (haystack)
    for key in ("p256_inst", "p256"):
        ids = [int(x) for x in a256[key]["token_ids"]]
        items.append({
            "id": key,
            "group": "t256",
            "prompt_len": 0,
            "token_ids": ids,
        })

    # 3. 8 held-out prompts
    for hid, cat, txt in HELDOUT_PROMPTS:
        ids = chat_wrap(tok, txt)
        items.append({
            "id": hid,
            "group": f"heldout_{cat}",
            "prompt_len": 0,
            "token_ids": ids,
        })

    payload = {
        "version": "eval_set_v1",
        "num_prompts": len(items),
        "total_tokens": sum(len(x["token_ids"]) for x in items),
        "prompts": items,
    }
    raw_bytes = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    sha = hashlib.sha256(raw_bytes).hexdigest()
    payload["sha256"] = sha
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {OUT_PATH}: {len(items)} prompts, {payload['total_tokens']} tokens, sha256={sha}")


if __name__ == "__main__":
    main()
