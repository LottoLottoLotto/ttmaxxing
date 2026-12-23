#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Full-model comparison of one prefill flag's values on 4 chips.

    run_prefill_flag_gate.py                                                        # TTMX_FUSED_GDP_PREFILL 0 vs 1
    run_prefill_flag_gate.py --with TTMX_FUSED_WIDE_PREFILL=1                       # the same, with another flag held
    run_prefill_flag_gate.py --flag TTMX_FUSED_WIDE_PREFILL --values 0 1 rows

Exactness: logits, last hidden state, the MTP hand-over and every GDP state must be bit-equal to the first value.
Speed: unsynchronized wall time per prompt, values alternating in a rotating order; the table reports the median and
every single run, because the differences are close to the run-to-run spread.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession  # noqa: E402
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES, DEFAULT_Q4_WEIGHTS_CANDIDATES  # noqa: E402
from ttmx.models.nemochonk.model import NemoChonkModelTT  # noqa: E402
from ttmx.models.nemochonk.prefill import prefill_chunked  # noqa: E402
from ttmx.tests.stage_wide_rows_4chip import bits_equal, shards  # noqa: E402


def prefill(model, sess, tokens: List[int], env: Dict[str, str], capture: bool):
    """Return (wall ms, tensors to compare). `capture` adds readbacks, so do not time those runs."""
    out: Dict[str, torch.Tensor] = {}

    def mtp_prefill(toks, h_norm, pos, sync_paged):
        out[f"mtp.pos{pos}"] = shards(h_norm)[0][:, :, : len(toks)]

    extra = dict(mtp_head=SimpleNamespace(prefill_kv_chunk=mtp_prefill), mtp_next_tokens=tokens) if capture else {}
    states = model.init_states(max_seq_len=model.max_seq_len)
    try:
        ttnn.synchronize_device(model.md)
        with patch.dict("os.environ", env):
            t0 = time.perf_counter()
            logits, last_h = prefill_chunked(
                model, tokens, states, chunk_size=4096, session=sess, aligned_wy_split=True,
                pad_to_prepared_ladder=True, return_last_h_norm=True, **extra,
            )
            ttnn.synchronize_device(model.md)
            ms = (time.perf_counter() - t0) * 1000.0
        out["logits"], out["last_h"] = logits, last_h
        if capture:
            for mi, st in states.items():
                if hasattr(st, "S"):
                    for c, s in enumerate(shards(st.S)):
                        out[f"gdp_state{mi}.chip{c}"] = s
    finally:
        model.free_states(states)
    return ms, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 8192, 8292])
    ap.add_argument("--flag", default="TTMX_FUSED_GDP_PREFILL")
    ap.add_argument("--values", nargs="+", default=["0", "1"], help="the first value is the reference")
    ap.add_argument("--with", dest="held", nargs="*", default=[], metavar="NAME=VALUE", help="flags held for all runs")
    ap.add_argument("--runs", type=int, default=5, help="timed runs per value and length")
    ap.add_argument("--out", default="")
    ap.add_argument("--deadline", type=float, default=600.0)
    args = ap.parse_args()

    modes = tuple(args.values)
    held = dict(h.split("=", 1) for h in args.held)
    envs = {m: {**held, args.flag: m} for m in modes}
    res: Dict[str, Any] = {
        "flag": args.flag, "values": modes, "held": held, "load_average": os.getloadavg(), "lengths": {},
    }
    path = Path(args.out or ROOT / "raw" / f"prefill_gate_{args.flag.lower()}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(123)
    with DeviceSession(deadline_s=args.deadline) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device,
            Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")),
            cache_dir=os.environ.get("NEMOCHONK_STOCK_CACHE"), max_seq_len=max(args.lengths) + 256, session=sess,
            use_k1=True, k1_cache_dir=os.environ.get("NEMOCHONK_K1_CACHE"), bfp8_classes=set(DEFAULT_BFP8_CLASSES),
            q4_weights_path=next((c for c in DEFAULT_Q4_WEIGHTS_CANDIDATES if Path(c).is_file()), None),
        )
        for n in args.lengths:
            tokens = torch.randint(100, 30000, (n,), generator=g).tolist()
            _, ref = prefill(model, sess, tokens, envs[modes[0]], capture=True)
            exact = {}
            for mode in modes[1:]:  # these passes also compile every program before timing
                _, got = prefill(model, sess, tokens, envs[mode], capture=True)
                assert got.keys() == ref.keys()
                diffs = {k: float((ref[k].float() - got[k].float()).abs().max()) for k in ref
                         if not bits_equal(ref[k], got[k])}
                exact[mode] = {"compared": len(ref), "bit_equal": not diffs, "differing": dict(list(diffs.items())[:8])}
            ms: Dict[str, List[float]] = {m: [] for m in modes}
            for i in range(args.runs):
                for mode in modes[i % len(modes):] + modes[: i % len(modes)]:
                    ms[mode].append(round(prefill(model, sess, tokens, envs[mode], capture=False)[0], 1))
                    sess.check_health(f"L={n} run {i} {mode}")
            row = {
                "exact": exact, "ms_runs": ms,
                "ms_median": {m: statistics.median(v) for m, v in ms.items()},
                "ms_min": {m: min(v) for m, v in ms.items()},
            }
            res["lengths"][str(n)] = row
            path.write_text(json.dumps(res, indent=2))
            print(f"[prefill-gate] L={n}: {json.dumps(row)}", flush=True)
        model.deallocate()
    res["all_exact"] = all(e["bit_equal"] for r in res["lengths"].values() for e in r["exact"].values())
    path.write_text(json.dumps(res, indent=2))
    print(f"[prefill-gate] all_exact={res['all_exact']} -> {path}", flush=True)
    return 0 if res["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
