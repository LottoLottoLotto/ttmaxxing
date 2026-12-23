#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage 1-chip check of the fused FFN activation (`TTMX_FUSED_FFN_ACT`) against the stock op chain.

The two shapes prefill uses: the shared expert (BF16 input, 1,024 wide) and the dense FFN (FP32 input, 3,072 wide).
Inputs mix ordinary values with tiny, large and zero ones. Requires equal bits and reports ms for both versions.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import SingleDeviceSession  # noqa: E402
from ttmx.blocks.ops import clamped_relu2_tt  # noqa: E402

CASES = {"shared": (1024, "bfloat16"), "dense": (3072, "float32")}
CHUNKS = (64, 512, 4096)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "raw" / "fused_ffn_act_1chip.json"))
    ap.add_argument("--deadline", type=float, default=120.0)
    args = ap.parse_args()

    g = torch.Generator().manual_seed(0)
    rows: Dict[str, Any] = {}
    with SingleDeviceSession(device_id=0, deadline_s=args.deadline) as sess:
        dev = sess.device

        def act(flag: str, x):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            with patch.dict("os.environ", {"TTMX_FUSED_FFN_ACT": flag}):
                y = clamped_relu2_tt(x, clamp_scale=16.0, out_dtype=ttnn.bfloat16)
            ttnn.synchronize_device(dev)
            return y, (time.perf_counter() - t0) * 1000.0

        for name, (width, dtype) in CASES.items():
            for C in CHUNKS:
                scale = 10.0 ** torch.randint(-6, 3, (1, 1, C, 1), generator=g)
                data = torch.randn((1, 1, C, width), generator=g) * scale
                data[..., ::97] = 0.0
                x = ttnn.from_torch(data, device=dev, dtype=getattr(ttnn, dtype), layout=ttnn.TILE_LAYOUT,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)
                out: Dict[str, torch.Tensor] = {}
                ms: Dict[str, List[float]] = {"0": [], "1": []}
                for i in range(args.reps + 1):  # the first pass compiles
                    for flag in ("0", "1"):
                        y, t = act(flag, x)
                        if i:
                            ms[flag].append(t)
                        else:
                            out[flag] = ttnn.to_torch(y)
                        y.deallocate(True)
                x.deallocate(True)
                a, b = out["0"], out["1"]
                row = {
                    "bit_equal": torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)),
                    "max_abs": float((a.float() - b.float()).abs().max()),
                    "ms": {k: round(statistics.median(v), 3) for k, v in ms.items()},
                }
                row["pass"] = row["bit_equal"] and float(a.float().abs().max()) > 0
                rows[f"{name} C={C}"] = row
                print(f"[fused-ffn-act] {name} C={C}: {json.dumps(row)}", flush=True)
                sess.check_health(f"{name} C={C}")
    ok = all(r["pass"] for r in rows.values())
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stage": "fused_ffn_act_1chip", "all_pass": ok, "rows": rows}, indent=2))
    print(f"[fused-ffn-act] all_pass={ok} -> {path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
