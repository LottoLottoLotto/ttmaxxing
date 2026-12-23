#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Full-model comparison of one batched-decode flag's values on 4 chips.

    run_batched_decode_flag_gate.py --flag TTMX_BATCHED_MINP

One batched runner per value, one after the other, on the same model. Each runs the same 8 chat prompts at B = 2, 4
and 8: half of the users sample (min_p, top_p and no-min_p requests among them), the others are greedy. Tokens of every
user and the full logits of every 16th step must be bit-equal to the first value's, and each user's tokens must be the
same at every B. The same users then finish one by one while the others move to the rows of smaller buckets
(lane packing); their tokens must not change. Then unsynchronized ms per step for all-greedy users, one sampling user and all-sampling users.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession  # noqa: E402
from ttmx.core.interfaces import SamplingConfig  # noqa: E402
from ttmx.core.scheduler import LaneAssigner  # noqa: E402
from ttmx.models.nemochonk.adapter import (  # noqa: E402
    DEFAULT_BFP8_CLASSES,
    DEFAULT_Q4_WEIGHTS_CANDIDATES,
    NemoChonkAdapter,
)
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner  # noqa: E402
from ttmx.models.nemochonk.model import NemoChonkModelTT  # noqa: E402
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15  # noqa: E402

PROMPTS = [
    "Explain why TCP uses a 3-way handshake.",
    "Write a Python function to compute the nth Fibonacci number.",
    "What is the capital of France?",
    "Solve for x: 3x + 7 = 22.",
    "List three differences between processes and threads.",
    "Explain how a hash table resolves collisions.",
    "What causes ocean tides on Earth?",
    "Summarize the difference between BFS and DFS.",
]
GREEDY = SamplingConfig(temperature=0.0)
MIXED = [
    SamplingConfig(temperature=1.0, min_p=0.005, seed=1), GREEDY,
    SamplingConfig(temperature=1.0, min_p=0.005, top_p=0.9, seed=2), GREEDY,
    SamplingConfig(temperature=0.7, min_p=0.05, seed=3), GREEDY,
    SamplingConfig(temperature=1.0, min_p=0.0, seed=4), GREEDY,
]
SAMPLED = SamplingConfig(temperature=1.0, min_p=0.005, seed=5)


class Users:
    """8 users with one slot each, driven through the adapter's own token selection."""

    def __init__(self, runner: NemoChonkBatchedRunner, prompts: List[List[int]]) -> None:
        self.r, self.prompts = runner, prompts
        self.pick = object.__new__(NemoChonkAdapter)
        self.pick._batched = runner
        n = runner._blocks_per_slot
        self.blocks = [tuple(range(1 + s * n, 1 + (s + 1) * n)) for s in range(8)]

    def step_rows(self, slots: List[int], tokens: List[int], positions: List[int], sampling: List[SamplingConfig]):
        """One step with `slots[r]` in row r (-1: unused). `sampling` is per slot, the other lists are per row."""
        B = len(slots)
        rows = [sampling[s] if s >= 0 else None for s in slots]
        top1, logits = self.r.step_batched(
            B, slots, tokens, positions, block_tables=[self.blocks[s] if s >= 0 else () for s in slots],
            **self.pick._logits_request(rows))
        return [self.pick._pick_token(r, top1[r], logits, rows[r] or GREEDY, positions[r]) for r in range(B)]

    def step(self, B: int, tokens: List[int], positions: List[int], sampling: List[SamplingConfig], live=None):
        slots = [s if live is None or s in live else -1 for s in range(B)]
        return self.step_rows(slots, tokens, positions, sampling)

    def prefill(self, B: int, sampling: List[SamplingConfig]) -> List[int]:
        first = []
        for s in range(B):
            self.r.zero_slot(s)
            self.r.prepare_blocks(self.blocks[s])
            for pos, tok in enumerate(self.prompts[s]):
                out = self.step(B, [tok] * B, [pos] * B, sampling, live={s})
            first.append(out[s])
        return first

    def generate(self, B: int, sampling: List[SamplingConfig], steps: int, check_every: int = 0):
        """(tokens per user, logits of the checked steps, ms per step)."""
        cur = self.prefill(B, sampling)
        tokens, logits, ms = [[t] for t in cur], [], []
        for i in range(steps):
            t0 = time.perf_counter()
            cur = self.step(B, cur, [len(self.prompts[s]) + i for s in range(B)], sampling)
            ms.append((time.perf_counter() - t0) * 1000.0)
            for s in range(B):
                tokens[s].append(cur[s])
            if check_every and i % check_every == 0:
                logits.append(self.r.read_logits(B))
        return tokens, logits, ms


    def generate_leaving(self, sampling: List[SamplingConfig], lengths: List[int]):
        """User s generates `lengths[s]` tokens, then leaves; returns (tokens per user, rows that changed)."""
        lanes = LaneAssigner(self.r.batch_buckets, self.r.lane_move_limit)
        tokens = [[t] for t in self.prefill(8, sampling)]
        row_of: Dict[int, int] = {}
        moves = 0
        while live := [s for s in range(8) if len(tokens[s]) <= lengths[s]]:
            at = [len(self.prompts[s]) + len(tokens[s]) - 1 for s in live]
            B, rows = lanes.assign(live, at)
            moves += sum(row_of.get(s, r) != r for s, r in zip(live, rows))
            row_of = dict(zip(live, rows))
            slots, toks, pos = [-1] * B, [0] * B, [0] * B
            for s, r, p in zip(live, rows, at):
                slots[r], toks[r], pos[r] = s, tokens[s][-1], p
            out = self.step_rows(slots, toks, pos, sampling)
            for s, r in row_of.items():
                tokens[s].append(out[r])
        return tokens, moves


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flag", required=True)
    ap.add_argument("--values", nargs="+", default=["0", "1"], help="the first value is the reference")
    ap.add_argument("--with", dest="held", nargs="*", default=[], metavar="NAME=VALUE", help="flags held for all runs")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--out", default="")
    ap.add_argument("--deadline", type=float, default=900.0)
    args = ap.parse_args()

    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    tok = FastTekkenV15(model_dir / "tekken.json")
    prompts = [tok.format_chat([{"role": "user", "content": p}], reasoning_effort="medium") for p in PROMPTS]
    held = dict(h.split("=", 1) for h in args.held)
    res: Dict[str, Any] = {"flag": args.flag, "held": held, "values": {}}
    ref: Dict[int, Any] = {}
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=args.deadline) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device, model_dir, cache_dir=os.environ.get("NEMOCHONK_STOCK_CACHE"), max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=os.environ.get("NEMOCHONK_K1_CACHE"),
            bfp8_classes=set(DEFAULT_BFP8_CLASSES),
            q4_weights_path=next((c for c in DEFAULT_Q4_WEIGHTS_CANDIDATES if Path(c).is_file()), None),
        )
        for value in args.values:
            with patch.dict("os.environ", {**held, args.flag: value}):
                runner = NemoChonkBatchedRunner(model, sess, max_slots=8, slot_ctx_len=2048)
                users = Users(runner, prompts)
                row: Dict[str, Any] = {"exact": {}, "ms_per_step": {}}
                runs = {B: users.generate(B, MIXED, args.steps, check_every=16) for B in (2, 4, 8)}
                for B, (tokens, logits, _) in runs.items():
                    ref.setdefault(B, (tokens, logits))
                    row["exact"][f"B={B}"] = {
                        "tokens": tokens == ref[B][0],
                        "tokens_as_at_B8": tokens == runs[8][0][:B],
                        "logits_max_abs": max(float((a - b).abs().max()) for a, b in zip(logits, ref[B][1])),
                    }
                lengths = [6 + 7 * ((3 * s) % 8) for s in range(8)]  # the users of the last rows stay longest
                lengths = [min(n, args.steps) for n in lengths]
                tokens, moves = users.generate_leaving(MIXED, lengths)
                row["exact"]["leaving"] = {
                    "tokens": all(tokens[s] == runs[8][0][s][: lengths[s] + 1] for s in range(8)),
                    "moves": moves,
                }
                for B in (2, 4, 8):
                    for name, sampling in (("greedy", [GREEDY] * 8), ("one samples", [SAMPLED] + [GREEDY] * 7),
                                           ("all sample", [SAMPLED] * 8)):
                        ms = users.generate(B, sampling, args.steps)[2]
                        row["ms_per_step"][f"B={B} {name}"] = round(statistics.median(ms[4:]), 2)
                    sess.check_health(f"{args.flag}={value} B={B}")
                row["pass"] = moves > 0 and all(
                    e["tokens"] and e.get("tokens_as_at_B8", True) and e.get("logits_max_abs", 0.0) == 0.0
                    for e in row["exact"].values())
                res["values"][value] = row
                print(f"[batched-flag-gate] {args.flag}={value}: {json.dumps(row)}", flush=True)
                runner.close()
    res["all_pass"] = all(r["pass"] for r in res["values"].values())
    path = Path(args.out or ROOT / "raw" / f"batched_gate_{args.flag.lower()}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2))
    print(f"[batched-flag-gate] all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
