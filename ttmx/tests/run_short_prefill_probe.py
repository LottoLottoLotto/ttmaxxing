#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Two measurements for short prompts, full model on 4 chips.

1. Prefill of 64, 100 and 128 tokens with each prefill flag alone and with all of them: bit equality with all flags off,
   and ms (values alternate in a rotating order; the median and every run are reported).
2. Every persistent solo trace: size in the trace region, capture ms and replay ms.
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

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession  # noqa: E402
from ttmx.blocks.mtp import MTPHeadTT  # noqa: E402
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES, DEFAULT_Q4_WEIGHTS_CANDIDATES  # noqa: E402
from ttmx.models.nemochonk.model import NemoChonkModelTT  # noqa: E402
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner  # noqa: E402
from ttmx.tests.run_prefill_flag_gate import prefill  # noqa: E402
from ttmx.tests.stage_wide_rows_4chip import bits_equal  # noqa: E402

OFF = {"TTMX_FUSED_GDP_PREFILL": "0", "TTMX_FUSED_WIDE_PREFILL": "0", "TTMX_FUSED_FFN_ACT": "0",
       "TTMX_EXPERT_BATCH": "0", "TTMX_EXPERT_ROWS": "0"}
FUSED = {"TTMX_FUSED_GDP_PREFILL": "1", "TTMX_FUSED_WIDE_PREFILL": "1", "TTMX_FUSED_FFN_ACT": "1"}
EXPERTS = {"TTMX_EXPERT_BATCH": "4", "TTMX_EXPERT_ROWS": "1"}  # 8 does not fit next to the server's L1 buffers
MODES: Dict[str, Dict[str, str]] = {  # `DEVICE_TOPK` stands for TTMX_MOE_DEVICE_TOPK, which the model reads at load time
    "off": {},
    **{k.lower(): {k: "1"} for k in FUSED},
    "ttmx_expert_batch=4": {"TTMX_EXPERT_BATCH": "4"},
    "ttmx_expert_batch=4,rows": EXPERTS,
    "ttmx_moe_device_topk": {"DEVICE_TOPK": "1"},
    "all_but_device_topk": {**FUSED, **EXPERTS},
    "all": {**FUSED, **EXPERTS, "DEVICE_TOPK": "1"},
}


def measure_flags(model, sess, lengths: List[int], runs: int) -> Dict[str, Any]:
    moes = [f for f in model.ffns.values() if getattr(f, "prefill_router_topk", None) is not None]
    device_topk = [f.prefill_router_topk for f in moes]

    def run(mode: str, tokens: List[int], capture: bool):
        env = {**OFF, **MODES[mode]}
        on = env.pop("DEVICE_TOPK", "0") == "1"
        for moe, topk in zip(moes, device_topk):
            moe.prefill_router_topk = topk if on else None
        return prefill(model, sess, tokens, env, capture)

    res: Dict[str, Any] = {}
    g = torch.Generator().manual_seed(5)
    names = list(MODES)
    try:
        for n in lengths:
            tokens = torch.randint(100, 30000, (n,), generator=g).tolist()
            ref = run("off", tokens, True)[1]
            equal = {}
            for mode in names[1:]:  # also compiles every program before the timing
                got = run(mode, tokens, True)[1]
                equal[mode] = got.keys() == ref.keys() and all(bits_equal(ref[k], got[k]) for k in ref)
            for mode in names:
                run(mode, tokens, False)
            ms: Dict[str, List[float]] = {m: [] for m in names}
            for i in range(runs):
                for mode in names[i % len(names):] + names[: i % len(names)]:
                    ms[mode].append(round(run(mode, tokens, False)[0], 1))
                sess.check_health(f"L={n} run {i}")
            res[str(n)] = {
                "ms_median": {m: statistics.median(v) for m, v in ms.items()}, "bit_equal_to_off": equal, "ms_runs": ms,
            }
            print(f"[short-probe] L={n} median ms {json.dumps(res[str(n)]['ms_median'])} bit_equal {equal}", flush=True)
    finally:
        for moe, topk in zip(moes, device_topk):
            moe.prefill_router_topk = topk
    return res


def measure_traces(model, sess, params: Dict[str, Any]) -> Dict[str, Any]:
    md = sess.mesh_device
    mtp = MTPHeadTT(
        md, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head, **params,
        use_bfp8="mtp_head" in DEFAULT_BFP8_CLASSES,
    )
    runner = NemoChonkSpecRunner(
        model, mtp, sess, max_seq_len=params["max_seq_len"], verify_widths=(2, 4), defer_trace_capture=True,
    )

    def used() -> int:
        view = ttnn.device.get_memory_view(md, ttnn.BufferType.TRACE)
        return int(view.total_bytes_allocated_per_bank) * int(view.num_banks)

    rows: Dict[str, Any] = {}
    for name, graph in runner.persistent_traces():
        before, t0 = used(), time.perf_counter()
        with sess.capture_trace(name):
            graph()
        capture_ms = (time.perf_counter() - t0) * 1000.0
        size = used() - before
        replay = []
        for _ in range(8):
            t0 = time.perf_counter()
            sess.execute_trace(name, blocking=True)
            replay.append((time.perf_counter() - t0) * 1000.0)
        rows[name] = {"mib_per_chip": round(size / 2**20, 2), "capture_ms": round(capture_ms, 1),
                      "replay_ms": round(statistics.median(replay), 2)}
        print(f"[short-probe] {name}: {json.dumps(rows[name])}", flush=True)
    rows["total_mib_per_chip"] = round(used() / 2**20, 2)
    print(f"[short-probe] all solo traces: {rows['total_mib_per_chip']} MiB per chip", flush=True)
    sess.release_all_traces()
    runner.close()
    mtp.deallocate()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[64, 100, 128])
    ap.add_argument("--runs", type=int, default=9)
    ap.add_argument("--only", choices=("flags", "traces"), help="run one of the two measurements")
    ap.add_argument("--out", default=str(ROOT / "raw" / "short_prefill_probe.json"))
    ap.add_argument("--deadline", type=float, default=600.0)
    args = ap.parse_args()

    out: Dict[str, Any] = {"load_average": os.getloadavg()}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    max_seq_len, k1_cache = 4096, os.environ.get("NEMOCHONK_K1_CACHE")
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=args.deadline) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device,
            Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")),
            cache_dir=os.environ.get("NEMOCHONK_STOCK_CACHE"), max_seq_len=max_seq_len, session=sess, use_k1=True,
            k1_cache_dir=k1_cache, bfp8_classes=set(DEFAULT_BFP8_CLASSES), moe_device_topk=True,
            q4_weights_path=next((c for c in DEFAULT_Q4_WEIGHTS_CANDIDATES if Path(c).is_file()), None),
        )
        if args.only != "traces":
            out["prefill_flags"] = measure_flags(model, sess, args.lengths, args.runs)
            path.write_text(json.dumps(out, indent=2))
        if args.only != "flags":
            out["solo_traces"] = measure_traces(model, sess, {"max_seq_len": max_seq_len, "k1_cache_dir": k1_cache})
            path.write_text(json.dumps(out, indent=2))
        model.deallocate()
    ok = all(all(r["bit_equal_to_off"].values()) for r in out.get("prefill_flags", {}).values())
    print(f"[short-probe] flags_bit_equal={ok} -> {path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
