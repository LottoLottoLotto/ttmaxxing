"""N3 Step 2: Full-stack 95B generation on model-card example prompts (warm cache load, 4 chips, STOCK ttnn).

Runs 4 prompts to EOS=2 (max 256-512 new tokens):
  1. Model card example: "How many primes are there below 100?" (greedy)
  2. Model card example: "How many primes are there below 100?" (card sampling: T=1.0, top_p=1.0, min_p=0.005, seed=42)
  3. Short factual Q&A: "What is the capital of France? Answer in one short sentence." (greedy)
  4. Coding: "Write a Python function to check if a string is a palindrome..." (greedy)
Saves token IDs for CPU Tekken decode and future GPU comparison (N0(iii)).
Internal deadline: 600s.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT


def sample_min_p(logits: torch.Tensor, temperature: float = 1.0, min_p: float = 0.005, gen: torch.Generator = None) -> int:
    scaled = logits.float() / temperature
    probs = F.softmax(scaled, dim=-1)
    max_p = probs.max()
    mask = probs < (min_p * max_p)
    probs = probs.masked_fill(mask, 0.0)
    probs = probs / probs.sum()
    return int(torch.multinomial(probs, num_samples=1, generator=gen).item())


def main():
    prompts = json.loads(Path("/scratch/n3_example_prompts.json").read_text())
    results = {"stage": "N3_example_prompts", "reference_status": "UNVALIDATED", "prompts": []}

    t0 = time.perf_counter()
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=64 * 1024 * 1024,
        deadline_s=600,
    ) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device,
            Path("/models/NemoChonk-Nano-95B-A7B-Preview"),
            cache_dir="/scratch/nemochonk_tt_cache",
            max_seq_len=2048,
            session=sess,
        )
        results["warm_load_s"] = model.load_s

        for item in prompts:
            name = item["name"]
            pids = item["token_ids"]
            mode = item["mode"]
            max_new = item["max_new_tokens"]
            gen = torch.Generator().manual_seed(42)

            states = model.init_states(max_seq_len=2048)
            t_pf0 = time.perf_counter()
            last_logits = None
            for i, tid in enumerate(pids):
                sess.check_health(f"{name}_pf_{i}")
                last_logits, _ = model.forward_token(tid, states, compute_logits=(i == len(pids) - 1))
            pf_s = round(time.perf_counter() - t_pf0, 2)

            if mode == "greedy":
                first_tok = int(last_logits.argmax().item())
            else:
                first_tok = sample_min_p(last_logits, temperature=1.0, min_p=0.005, gen=gen)

            gen_ids = [first_tok]
            t_dec0 = time.perf_counter()
            hit_eos = first_tok == 2
            for step in range(1, max_new):
                if hit_eos:
                    break
                sess.check_health(f"{name}_dec_{step}")
                logits_s, _ = model.forward_token(gen_ids[-1], states, compute_logits=True)
                nxt = int(logits_s.argmax().item()) if mode == "greedy" else sample_min_p(logits_s, 1.0, 0.005, gen)
                gen_ids.append(nxt)
                if nxt == 2:
                    hit_eos = True
            dec_s = round(time.perf_counter() - t_dec0, 2)
            model.free_states(states)

            rec = {
                "name": name,
                "prompt": item["prompt"],
                "mode": mode,
                "prompt_len": len(pids),
                "n_generated": len(gen_ids),
                "hit_eos": hit_eos,
                "prefill_s": pf_s,
                "decode_s": dec_s,
                "ms_per_tok": round(dec_s * 1000.0 / max(len(gen_ids) - 1, 1), 2),
                "generated_ids": gen_ids,
            }
            results["prompts"].append(rec)
            print(
                f"  [{name}] n_gen={len(gen_ids)} hit_eos={hit_eos} pf={pf_s}s dec={dec_s}s ({rec['ms_per_tok']} ms/tok)",
                flush=True,
            )

        model.deallocate()

    results["total_s"] = round(time.perf_counter() - t0, 2)
    out_path = Path("/workspace/nemochonk/raw/n3_examples.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"N3 EXAMPLES DONE in {results['total_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
