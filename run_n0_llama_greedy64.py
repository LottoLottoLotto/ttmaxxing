"""Run llama-cli greedy continuations (64 tokens, --temp 0) on 3 prompts for cross-check vs 4-chip TT engine."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

LLAMA_CLI = "/home/ttuser/work/upstream/llama-cpp-pr35028/build/bin/llama-cli"
GGUF_PATH = "/home/ttuser/work/scratch/nemochonk-nano-95b-f32-mxfp4.gguf"
MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")


def main():
    tok = Tekkenizer.from_file(str(MODEL_DIR / "tekken.json"))
    prompts = [
        ("p1_france", "What is the capital of France? Answer in one short sentence."),
        ("p2_primes", "How many primes are there below 100? Explain briefly."),
        ("p3_code", "Write a Python function to check if a string is a palindrome, ignoring spaces and punctuation."),
    ]
    out = {}
    for name, text in prompts:
        t0 = time.perf_counter()
        cmd = [
            LLAMA_CLI, "-m", GGUF_PATH,
            "-c", "512", "-t", "8", "-tb", "8",
            "--temp", "0", "-n", "64",
            "--single-turn", "--no-display-prompt", "--simple-io",
            "-p", text,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        dt = round(time.perf_counter() - t0, 2)
        gen_text = proc.stdout
        out[name] = {
            "prompt": text,
            "prompt_ids": tok.encode(text, bos=True, eos=False),
            "rc": proc.returncode,
            "elapsed_s": dt,
            "stdout": gen_text,
            "stderr_tail": proc.stderr[-400:],
        }
        print(f"[{name}] rc={proc.returncode} {dt}s len_chars={len(gen_text)} preview={gen_text[:100]!r}", flush=True)
    Path("/home/ttuser/work/nemochonk/raw/n0_llama_greedy64.json").write_text(json.dumps(out, indent=2))
    print("Saved raw/n0_llama_greedy64.json", flush=True)


if __name__ == "__main__":
    main()
