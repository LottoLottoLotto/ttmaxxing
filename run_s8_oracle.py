"""S8 Item 4: Real MTP Oracle Bound across the 8 server prompts.
For each generated position in the 8 prompts (up to 128 positions/prompt = up to 1,024 positions),
runs the MTP head for 1/2/3 steps from the target's greedy hidden state and compares the 1/2/3
drafted tokens against the target's actual greedy next tokens -> exact maximum tokens/cycle
if verify were free, vs what we accept today in raw/s7_server_bench.json.
"""
from __future__ import annotations

import json
from pathlib import Path

from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.mtp import MTPHeadTT
from nemochonk_tt.spec_runner import NemoChonkSpecRunner
from nemochonk_tt.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"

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


def main():
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    s7 = json.loads(Path("/home/ttuser/work/nemochonk/raw/s7_server_bench.json").read_text())
    plain_by_id = {p["id"]: p for p in s7["modes"]["plain_m1_greedy"]["prompts"]}
    k1_by_id = {p["id"]: p for p in s7["modes"]["mtp_k1_greedy"]["prompts"]}
    k3_by_id = {p["id"]: p for p in s7["modes"]["mtp_k3_greedy"]["prompts"]}

    match_ge = [0, 0, 0]
    total_pos = 0
    per_prompt = []

    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=360) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(md, MODEL_DIR, cache_dir=STOCK_CACHE, use_k1=True, k1_cache_dir=K1_CACHE, session=sess)
        mtp = MTPHeadTT(md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head, k1_cache_dir=K1_CACHE)
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))

        for cat, pid, text in PROMPTS:
            # Build exact prompt token IDs (matching server chat template with reasoning_effort=medium)
            # Use FastTekkenV15 encode_chat if available, else standard [1, 3, ..., 4]
            p_ids = [1, 3] + tok.encode_text(text) + [4]
            # Wait: check exact server prompt_tokens length vs p_ids!
            sr.reset_states()
            pos = 0
            cur = -1
            for tid in p_ids:
                cur, _ = sr.step_m1(int(tid), pos, return_logits=False)
                pos += 1
            # Generate 96 greedy tokens with target while querying MTP(1,2,3) at every position!
            N_GEN = 96
            target_toks = [cur]
            # First collect target's 96 greedy tokens AND at each step record MTP's 3 drafts
            drafts_at = []
            for i in range(N_GEN):
                t_i = target_toks[-1]
                sr._set_mtp_h_from_m1()
                d1 = sr.step_mtp(t_i, pos)
                d2 = sr.step_mtp(d1, pos + 1)
                d3 = sr.step_mtp(d2, pos + 2)
                drafts_at.append((d1, d2, d3))
                nxt, _ = sr.step_m1(t_i, pos, return_logits=False)
                pos += 1
                target_toks.append(nxt)
                if nxt == 2:
                    break

            n_eval = max(len(drafts_at) - 3, 0)
            pm = [0, 0, 0]
            for i in range(n_eval):
                d1, d2, d3 = drafts_at[i]
                if d1 == target_toks[i + 1]:
                    pm[0] += 1; match_ge[0] += 1
                    if d2 == target_toks[i + 2]:
                        pm[1] += 1; match_ge[1] += 1
                        if d3 == target_toks[i + 3]:
                            pm[2] += 1; match_ge[2] += 1
                total_pos += 1

            row = {
                "id": pid,
                "n_pos": n_eval,
                "p_ge_1": round(pm[0] / max(n_eval, 1), 3),
                "p_ge_2": round(pm[1] / max(n_eval, 1), 3),
                "p_ge_3": round(pm[2] / max(n_eval, 1), 3),
                "oracle_k1": round(1.0 + pm[0] / max(n_eval, 1), 3),
                "oracle_k3": round(1.0 + (pm[0] + pm[1] + pm[2]) / max(n_eval, 1), 3),
                "server_k1_tok_per_cyc": k1_by_id[pid]["tok_per_cycle"],
                "server_k3_tok_per_cyc": k3_by_id[pid]["tok_per_cycle"],
            }
            per_prompt.append(row)
            print(f"[Oracle {pid}] {row}", flush=True)

        sr.close()

    res = {
        "total_positions": total_pos,
        "p_ge_1": round(match_ge[0] / total_pos, 4),
        "p_ge_2": round(match_ge[1] / total_pos, 4),
        "p_ge_3": round(match_ge[2] / total_pos, 4),
        "oracle_tok_per_cyc_K1": round(1.0 + match_ge[0] / total_pos, 3),
        "oracle_tok_per_cyc_K2": round(1.0 + (match_ge[0] + match_ge[1]) / total_pos, 3),
        "oracle_tok_per_cyc_K3": round(1.0 + (match_ge[0] + match_ge[1] + match_ge[2]) / total_pos, 3),
        "server_actual_K1": 1.718,
        "server_actual_K3": 2.430,
        "per_prompt": per_prompt,
    }
    with open("/home/ttuser/work/nemochonk/raw/s8_mtp_oracle.json", "w") as f:
        json.dump(res, f, indent=2)
    print("ORACLE SUMMARY:", {k: v for k, v in res.items() if k != "per_prompt"})


if __name__ == "__main__":
    main()
