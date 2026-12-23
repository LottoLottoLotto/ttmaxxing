#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""How likely the first token of an answer is the one that begins the thinking (34), by effort and shape of the conversation.

    stage_first_token_4chip.py --out raw/first_token.json

Nothing is decoded: the logits of each prompt's prefill give the probability. All chat APIs build their prompts with
`format_chat`, so what differs between them is only which messages they pass: `system` is what `instructions` of the
responses API and `system` of the messages API become. `raw` is a text without the chat format, as in /v1/completions.

For each effort and shape: how often the marker is the most likely token (what a greedy request sees), the lowest probability,
and the mean of 1 - p: the share of requests that would start with something else at temperature 1.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import patch

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")
os.environ.setdefault("TTMX_TRACED_PREFILL", "1")

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.api.server import REASONING_EFFORTS  # noqa: E402
from ttmx.blocks import sampling  # noqa: E402
from ttmx.core.fast_prefill import enable_fast_prefill  # noqa: E402
from ttmx.core.interfaces import SamplingConfig  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15  # noqa: E402
from ttmx.tests.run_task_accuracy_eval import load_gsm8k, load_humaneval, load_ifeval  # noqa: E402

SHORT = ("Hi", "hello!", "Thanks, that helps.", "What is 2+2?", "ok", "Who are you?", "Tell me a joke.", "Translate 'good morning' to French.",
         "Write a haiku about rain.", "What's the capital of Australia?", "Just say yes.", "Answer without thinking: is 7 prime?",
         "Continue: once upon a time", "Fix this: prnt('a')", "Bonjour, comment ça va ?", "42", "?", "Count from 1 to 5.")
SYSTEM = "You are a helpful assistant. Answer briefly."
Messages = List[Dict[str, str]]
user = lambda text: {"role": "user", "content": text}
answer = lambda text: {"role": "assistant", "content": text}
SHAPES: Dict[str, Callable[[str], Messages]] = {
    "one question": lambda t: [user(t)],
    "system": lambda t: [{"role": "system", "content": SYSTEM}, user(t)],
    "second question": lambda t: [user("Hello, who are you?"), answer("I am an assistant. How can I help you?"), user(t)],
    "third question, system": lambda t: [{"role": "system", "content": SYSTEM}, user("What is 3 * 4?"), answer("12"), user("And 5 * 6?"), answer("30"), user(t)],
    "ends with an answer": lambda t: [user(t), answer("Let me see:")],
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", type=int, default=15, help="prompts from each of the three task sets, besides the short ones")
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    enable_fast_prefill()
    path = Path(args.out or ROOT / "raw" / "first_token.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    tok = FastTekkenV15(model_dir / "tekken.json")
    marker = tok.THINK_START
    texts = [*SHORT, *(item["prompt"] for load in (load_ifeval, load_gsm8k, load_humaneval) for item in load(args.tasks)[0])]
    cases = [(effort, shape, tok.format_chat(messages(text), reasoning_effort=effort))
             for effort in REASONING_EFFORTS for shape, messages in SHAPES.items() for text in texts]
    cases += [("raw", "raw", [tok.BOS_ID, *tok.encode_text(text)]) for text in texts if len(tok.encode_text(text)) > 1]

    rows: List[Dict[str, Any]] = []
    adapter: Optional[NemoChonkAdapter] = None
    try:
        adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=args.max_seq_len, max_slots=1)
        seen: List[torch.Tensor] = []
        draw = sampling.draw_token

        def spy(payload, *a, **kw):
            seen.append(payload[1].float().reshape(-1).clone())
            return draw(payload, *a, **kw)

        with patch.object(sampling, "draw_token", spy):
            for i, (effort, shape, ids) in enumerate(cases):
                seen.clear()
                adapter.reset_slot(0)
                adapter.prefill_chunk(0, ids, 0, (), SamplingConfig(temperature=1.0, seed=7), is_final=True, full_prompt_ids=ids)
                p = torch.softmax(seen[-1].double(), dim=-1)
                top = torch.topk(p, 3)
                rows.append({"effort": effort, "shape": shape, "tokens": len(ids), "p": float(p[marker]),
                             "top": [[int(t), tok.decode([int(t)]), round(float(q), 5)] for q, t in zip(top.values, top.indices)],
                             "end": tok.decode(ids[-12:])})
                if i % 100 == 0:
                    print(f"[first-token] {i} of {len(cases)}", flush=True)
    finally:
        if adapter is not None:
            adapter.close()

    summary: Dict[str, Any] = {}
    for effort in (*REASONING_EFFORTS, "raw"):
        for shape in (*SHAPES, "raw"):
            mine = [r for r in rows if (r["effort"], r["shape"]) == (effort, shape)]
            if mine:
                summary[f"{effort}, {shape}"] = {
                    "prompts": len(mine), "marker is the most likely": sum(r["top"][0][0] == marker for r in mine), "lowest p": min(r["p"] for r in mine),
                    "median p": statistics.median(r["p"] for r in mine), "mean 1 - p": statistics.mean(1 - r["p"] for r in mine)}
                print(f"[first-token] {effort}, {shape}: {json.dumps(summary[f'{effort}, {shape}'])}", flush=True)
    path.write_text(json.dumps({"marker": marker, "summary": summary, "rows": rows}, indent=1))
    print(f"[first-token] -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
