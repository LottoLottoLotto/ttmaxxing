#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check of the fast wide norm (`TTMX_FAST_NORMS`) against the norm of today: the same bits, and the time of both.

    stage_fast_norms.py --chips 1 --out raw/fast_norms_1chip.json      then --chips 4

1. tiny   dim 512 on 8 cores, 1 to 32 rows
2. real   dim 3072 on 32 cores and dim 768 on 24 cores, every combination of stream update, outputs and output format that the
          model uses. The updated streams and all outputs must be equal bit for bit, on every chip, three times in a row.
3. ms     traced time per launch, and what a step saves: 1 launch with one output, 44 with an update and one output and 28
          with an update and two outputs, and 28 norms of dim 768 in the MoE layers.

The SFPU must add and multiply as IEEE FP32 does (round to nearest even) for the bits to be equal. If they are not, `first`
shows where: only outputs differ if a sum rounds differently, and the streams never should.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession, SingleDeviceSession  # noqa: E402
from ttmx.kernels.d2_wide import NemoChonkWideRMSNorm  # noqa: E402

FACS = dict(r0=(0.41, 0.35, 0.27), r1=(0.11, 0.6, 0.31), ws=(0.23, 0.47, 0.9), rets=(0.83, 0.61, 0.97))
SHAPES = {512: (4, 2), 3072: (8, 4), 768: (8, 3)}  # dim: cores
KINDS = {"read": (False, 1), "read, two outputs": (False, 2), "update": (True, 1), "update, two outputs": (True, 2)}
# launches per decode step, by (dim, kind)
STEP = {(3072, "read"): 1, (3072, "update"): 44, (3072, "update, two outputs"): 28, (768, "read"): 28}
TRACED = 32


class Bench:
    def __init__(self, dev: Any, sess: Any, chips: int) -> None:
        self.dev, self.sess, self.rep = dev, sess, None if chips == 1 else ttnn.ReplicateTensorToMesh(dev)

    def put(self, t: torch.Tensor, bf16: bool = False) -> Any:
        return ttnn.from_torch(t, dtype=ttnn.bfloat16 if bf16 else ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dev,
                               mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def data(self, dim: int, seed: int) -> Dict[str, torch.Tensor]:
        """Streams with a few large columns, rows of very different size, and one row of zeros."""
        g = torch.Generator().manual_seed(seed)
        out = {}
        for name in ("s0", "s1", "s2", "delta", "w0", "w1"):
            rows = 1 if name[0] == "w" else 32
            x = torch.randn((rows, dim), generator=g) * torch.exp(1.5 * torch.randn(dim, generator=g))
            if rows > 1:
                x = x * 10.0 ** torch.randint(-3, 3, (rows, 1), generator=g)
                x[3] = 0.0
            out[name] = x.reshape(1, 1, rows, dim)
        return out

    def op(self, dim: int, rows: int, kind: str, fp32: bool, fast: bool) -> NemoChonkWideRMSNorm:
        write, outs = KINDS[kind]
        return NemoChonkWideRMSNorm(self.dev, dim=dim, rows=rows, do_write=write, num_outs=outs, grid_x=SHAPES[dim][0],
                                    grid_y=SHAPES[dim][1], out_fp32=fp32, fast=fast)

    def launch(self, op: NemoChonkWideRMSNorm, t: Dict[str, Any], kind: str) -> None:
        write, outs = KINDS[kind]
        options: Dict[str, Any] = dict(delta=t["delta"], write_facs=(FACS["ws"], FACS["rets"])) if write else {}
        if outs == 2:
            options.update(w1=t["w1"], out1=t["out1"], r1_facs=FACS["r1"])
        op.run([t["s0"], t["s1"], t["s2"]], t["w0"], t["out0"], FACS["r0"], **options)

    def compare(self, dim: int, rows: int, kind: str, fp32: bool) -> Dict[str, Any]:
        """Both norms on the same data, three launches in a row: an update changes what the next launch reads."""
        ops = {fast: self.op(dim, rows, kind, fp32, fast) for fast in (False, True)}
        first, wrong = [], 0
        for seed in range(2):
            got: Dict[bool, List[Dict[str, List[torch.Tensor]]]] = {}
            for fast, op in ops.items():
                t = {n: self.put(x) for n, x in self.data(dim, seed).items()}
                t.update({n: self.put(torch.zeros(1, 1, 32, dim), bf16=not fp32) for n in ("out0", "out1")})
                got[fast] = []
                for _ in range(3):
                    self.launch(op, t, kind)
                    got[fast].append({n: [ttnn.to_torch(x)[0, 0, :rows].clone() for x in ttnn.get_device_tensors(t[n])]
                                      for n in ("s0", "s1", "s2", "out0", "out1")})
                for x in t.values():
                    x.deallocate(True)
            for i, (a, b) in enumerate(zip(got[True], got[False])):
                for name in a:
                    for chip, (x, y) in enumerate(zip(a[name], b[name])):
                        bad = torch.nonzero(x.view(torch.int32 if fp32 or name[0] == "s" else torch.int16)
                                            != y.view(torch.int32 if fp32 or name[0] == "s" else torch.int16))
                        wrong += len(bad)
                        if len(bad) and len(first) < 4:
                            r, c = bad[0].tolist()
                            first.append({"tensor": name, "launch": i, "chip": chip, "row": r, "column": c, "count": len(bad),
                                          "fast": float(x[r, c]), "today": float(y[r, c])})
            assert float(got[False][0]["out0"][0].abs().sum()) > 0, "the reference is empty"
        return {"bit_equal": not wrong, "different": wrong, "first": first}

    def us(self, dim: int, rows: int, kind: str, fast: bool) -> float:
        op, t = self.op(dim, rows, kind, True, fast), {n: self.put(x) for n, x in self.data(dim, 0).items()}
        t.update({n: self.put(torch.zeros(1, 1, 32, dim)) for n in ("out0", "out1")})

        def graph() -> None:
            for _ in range(TRACED):
                self.launch(op, t, kind)

        graph()
        with self.sess.capture_trace("norm"):
            graph()
        ttnn.synchronize_device(self.dev)
        ms = []
        for _ in range(12):
            t0 = time.perf_counter()
            self.sess.execute_trace("norm", blocking=True)
            ms.append((time.perf_counter() - t0) * 1e3)
        self.sess.release_trace("norm")
        for x in t.values():
            x.deallocate(True)
        return round(statistics.median(ms) / TRACED * 1e3, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chips", type=int, choices=(1, 4), default=1)
    ap.add_argument("--deadline", type=int, default=60, help="seconds for each case")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    path = Path(args.out or ROOT / "raw" / f"fast_norms_{args.chips}chip.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"bits": {}, "us_per_launch": {}}
    with (SingleDeviceSession(device_id=0, deadline_s=None) if args.chips == 1 else DeviceSession(deadline_s=None)) as sess:
        bench = Bench(sess.device if args.chips == 1 else sess.mesh_device, sess, args.chips)
        cases = [(512, rows, kind, True) for rows in (1, 2, 4, 5, 8, 13, 16, 17, 32) for kind in ("read", "update, two outputs")]
        cases += [(3072, rows, kind, True) for rows in (1, 2, 4, 8, 16) for kind in KINDS]
        cases += [(3072, 1, kind, False) for kind in ("read", "read, two outputs")]  # the draft head
        cases += [(768, rows, "read", True) for rows in (1, 2, 4, 8, 16)]
        ok = True
        for dim, rows, kind, fp32 in cases:
            signal.alarm(args.deadline)
            row = bench.compare(dim, rows, kind, fp32)
            name = f"dim {dim}, {rows} rows, {kind}, {'FP32' if fp32 else 'BF16'}"
            res["bits"][name] = row
            ok &= row["bit_equal"]
            path.write_text(json.dumps(res, indent=2))
            print(f"[fast-norms] {name}: {json.dumps(row)}", flush=True)
            if not ok and dim == 512:
                break  # the real sizes would only repeat it
        if ok or dim != 512:
            step: Dict[str, Any] = {}
            for rows in (1, 2, 4, 8):
                total = {False: 0.0, True: 0.0}
                for (dim, kind), launches in STEP.items():
                    signal.alarm(args.deadline)
                    us = {fast: bench.us(dim, rows, kind, fast) for fast in (False, True)}
                    res["us_per_launch"][f"dim {dim}, {rows} rows, {kind}"] = {"today": us[False], "fast": us[True]}
                    for fast in us:
                        total[fast] += us[fast] * launches / 1e3
                step[f"{rows} users"] = {"today": round(total[False], 2), "fast": round(total[True], 2), "saved": round(total[False] - total[True], 2)}
            res["ms_per_step"] = step
            print(f"[fast-norms] ms per step: {json.dumps(step)}", flush=True)
        signal.alarm(0)
    res["all_bits_equal"] = ok
    path.write_text(json.dumps(res, indent=2))
    print(f"[fast-norms] all_bits_equal={ok} -> {path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
