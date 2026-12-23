#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage checks for the batched expert kernel (`TTMX_EXPERT_BATCH`) against today's per-group kernel.

Run in this order, each as its own process; stop at the first failure:

    stage_expert_batches.py --stage tiny              # 6 small experts, few groups
    stage_expert_batches.py --stage cycles            # one core: cycles per tile matmul
    stage_expert_batches.py --stage real              # 512 real-size experts, captured routing, C = 4096
    stage_expert_batches.py --stage real --chips 4

Add `--rows` to tiny and real for the row-major output of TTMX_EXPERT_ROWS; the real stage then also runs
`grouped_combine` on it. tiny and real require bit-equal outputs (max_abs 0) for every group, untouched rows after the last group, and no new
programs when only the routing changes. `cycles` compares batches of different size on one core: the extra time per
group is compute plus that group's input and output, so the cycles it prints are an upper bound for one tile matmul.

Every launch, including its first compile, must finish within `--deadline` seconds or the process is killed.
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
from typing import Any, Callable, Dict, List, Sequence, Tuple

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nemochonk_ref import WeightStore, decode_mxfp4  # noqa: E402
from ttmx.backend.ttnn.lifecycle import DeviceSession, SingleDeviceSession  # noqa: E402
from ttmx.kernels.grouped_experts import (  # noqa: E402
    NemoChonkExpertBatches,
    NemoChonkGroupedExperts,
    _group_rows,
    build_group_metadata_cpu,
    grouped_combine,
)
from ttmx.kernels.k1_moe import to_bank_sharded_bfp8  # noqa: E402

UNTOUCHED = 7.0  # y_out is filled with this before every compared launch


class Bench:
    """Device-side weights and helpers for one set of experts, on one chip or replicated over the mesh."""

    def __init__(self, dev, w1: torch.Tensor, w2: torch.Tensor, deadline: int) -> None:
        self.dev, self.deadline = dev, deadline
        self.mapper = ttnn.ReplicateTensorToMesh(dev) if dev.get_num_devices() > 1 else None
        self.experts, self.latent, self.hidden = w1.shape
        dims = dict(num_experts=self.experts, mesh_mapper=self.mapper)
        self.w1 = to_bank_sharded_bfp8(dev, w1, k_dim=self.latent, n_local=self.hidden, **dims)
        self.w2 = to_bank_sharded_bfp8(dev, w2, k_dim=self.hidden, n_local=self.latent, **dims)
        self.dims = dict(latent=self.latent, intermediate=self.hidden, num_experts=self.experts)

    def upload(self, t: torch.Tensor, dtype, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(t, device=self.dev, dtype=dtype, layout=layout, mesh_mapper=self.mapper,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def inputs(self, groups: Sequence[int], x: torch.Tensor, route: torch.Tensor):
        """(x, route weights, metadata) for groups of the given experts; x [G * 32, latent], route [G * 32]."""
        G = len(groups)
        rows = _group_rows(G) * 32
        meta = torch.zeros((1, 1, 1, 1024 if G < 1024 else 2048), dtype=torch.int32)
        meta[0, 0, 0, : G + 1] = torch.tensor([G, *groups])
        x_full = torch.zeros((1, 1, rows, self.latent), dtype=torch.bfloat16)
        x_full[0, 0, : G * 32] = x
        r_full = torch.zeros((1, 1, rows, 32), dtype=torch.bfloat16)
        r_full[0, 0, : G * 32] = route[:, None]
        return (self.upload(x_full, ttnn.bfloat16), self.upload(r_full, ttnn.bfloat16),
                self.upload(meta, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT))

    def output(self, rows: int, row_major: bool = False):
        if row_major:
            shape = (1, rows // 32, self.latent // 128, 32 * 128)
            return self.upload(torch.full(shape, UNTOUCHED), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
        return self.upload(torch.full((1, 1, rows, self.latent), UNTOUCHED), ttnn.float32)

    def launch(self, fn: Callable[[], Any]) -> float:
        """Run `fn` and wait for the device; return ms. SIGALRM kills the process if that takes too long."""
        ttnn.synchronize_device(self.dev)
        signal.alarm(self.deadline)
        t0 = time.perf_counter()
        fn()
        ttnn.synchronize_device(self.dev)
        ms = (time.perf_counter() - t0) * 1000.0
        signal.alarm(0)
        return ms

    def today(self) -> Callable:
        kernel = NemoChonkGroupedExperts(self.dev, self.w1, self.w2, **self.dims)

        def run(x, route, meta, y):
            h = ttnn.empty([1, 1, int(x.shape[-2]), self.hidden], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            kernel.run(x, route, meta, h, y)
            h.deallocate(False)
        return run

    def batched(self, max_batch: int, **kwargs) -> Callable:
        return NemoChonkExpertBatches(self.dev, self.w1, self.w2, max_batch=max_batch, **self.dims, **kwargs).run

    def results(self, y) -> List[torch.Tensor]:
        """Per chip, the outputs as [rows, latent]."""
        out = []
        for t in ttnn.get_device_tensors(y):
            h = ttnn.to_torch(t)
            if t.layout == ttnn.ROW_MAJOR_LAYOUT:  # [1, groups, blocks, 32 * 128]
                _, groups, blocks, _ = h.shape
                h = h.reshape(groups, blocks, 32, 128).transpose(1, 2).reshape(1, 1, groups * 32, blocks * 128)
            out.append(h[0, 0].contiguous())
        return out


def compare(ref: List[torch.Tensor], got: List[torch.Tensor], G: int) -> Dict[str, Any]:
    n = G * 32
    return {
        "bit_equal": all(torch.equal(a[:n].view(torch.int32), b[:n].view(torch.int32)) for a, b in zip(ref, got)),
        "max_abs": max(float((a[:n] - b[:n]).abs().max()) for a, b in zip(ref, got)),
        "rest_untouched": all(bool((b[n:] == UNTOUCHED).all()) for b in got),
    }


def groups_of(counts: Sequence[int]) -> List[int]:
    return [e for e, n in enumerate(counts) for _ in range(n)]


def stage_tiny(bench: Bench, g: torch.Generator, rows_out: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    today = bench.today()
    for cap in (1, 4, 8):
        cases = {
            "one group": [0, 1],
            "full batch": [0, 0, cap],
            "short batch": [0, 0, 0, max(1, cap - 1)],
            "more groups than a batch": [2 * cap + 1],
            "mixed": [1, cap, 3, 2 * cap + 1, 0, max(1, cap - 1)],
        }
        kernels = {"all cores": bench.batched(cap, rows=rows_out), "3 cores": bench.batched(cap, rows=rows_out, max_workers=3)}
        for name, counts in cases.items():
            groups = groups_of(counts)
            G = len(groups)
            x = torch.randn((G * 32, bench.latent), generator=g).to(torch.bfloat16)
            route = torch.rand((G * 32,), generator=g).to(torch.bfloat16)
            inputs = bench.inputs(groups, x, route)
            rows = _group_rows(G) * 32
            y_ref = bench.output(rows)
            bench.launch(lambda: today(*inputs, y_ref))
            ref = bench.results(y_ref)
            for where, kernel in kernels.items():
                y = bench.output(rows, rows_out)
                ms = bench.launch(lambda: kernel(*inputs, y))
                row = {**compare(ref, bench.results(y), G), "ms": round(ms, 3)}
                row["pass"] = row["bit_equal"] and row["rest_untouched"] and float(ref[0][: G * 32].abs().max()) > 0
                out[f"batch {cap}, {name} (G={G}), {where}"] = row
                print(f"[expert-batches] batch {cap}, {name}, {where}: {json.dumps(row)}", flush=True)
                y.deallocate(True)
                if not row["pass"]:
                    return out
            for t in (*inputs, y_ref):
                t.deallocate(True)
    return out


def stage_cycles(bench: Bench, g: torch.Generator, aiclk_mhz: float) -> Dict[str, Any]:
    out: Dict[str, Any] = {"aiclk_mhz_assumed": aiclk_mhz}
    batches = bench.experts
    for cap in (4, 8):
        kernel = bench.batched(cap, max_workers=1)
        ms = {}
        for n in sorted({1, 2, 3, 4, cap - 2, cap}):
            groups = groups_of([n] * batches)
            x = torch.randn((len(groups) * 32, bench.latent), generator=g).to(torch.bfloat16)
            inputs = bench.inputs(groups, x, torch.rand((len(groups) * 32,), generator=g).to(torch.bfloat16))
            y = bench.output(_group_rows(len(groups)) * 32)
            bench.launch(lambda: kernel(*inputs, y))  # compiles
            ms[n] = statistics.median(bench.launch(lambda: kernel(*inputs, y)) for _ in range(5)) / batches
            for t in (*inputs, y):
                t.deallocate(True)
        matmuls = 2 * (bench.latent // 32) * (bench.hidden // 32)
        # From half a batch up the weights are no longer what a core waits for, if compute is slower than one read.
        per_group = (ms[cap] - ms[cap // 2]) / (cap - cap // 2)
        out[f"batch {cap}"] = {
            "ms_per_batch": {str(n): round(v, 4) for n, v in ms.items()},
            "ms_per_extra_group": round(per_group, 4),
            "cycles_per_tile_matmul_at_most": round(per_group * 1e3 * aiclk_mhz / matmuls, 1),
            "pass": True,
        }
        print(f"[expert-batches] cycles, batch {cap}: {json.dumps(out[f'batch {cap}'])}", flush=True)
    return out


def stage_real(bench: Bench, g: torch.Generator, routings: List[Tuple[torch.Tensor, torch.Tensor]], reps: int,
               rows_out: bool):
    out: Dict[str, Any] = {}
    kernels = {"today": bench.today(), "batch 4": bench.batched(4), "batch 8": bench.batched(8)}
    if rows_out:
        kernels.update({"batch 4 rows": bench.batched(4, rows=True), "batch 8 rows": bench.batched(8, rows=True)})
    programs = 0
    for i, (ids, z) in enumerate(routings):
        C, K = ids.shape
        weights = torch.rand((C, K), generator=g)
        meta, group_map, inverse, _ = build_group_metadata_cpu(ids, weights / weights.sum(-1, keepdim=True), bench.experts)
        G = int(meta[0, 0, 0, 0])
        tokens = group_map[0, 0, :G, :32].reshape(-1).to(torch.int64)
        x = torch.where((tokens >= 0)[:, None], z[tokens.clamp(min=0)], torch.zeros((), dtype=torch.bfloat16))
        route = group_map[0, 0, :G, 32:].reshape(-1).to(torch.int16).view(torch.bfloat16)
        inputs = bench.inputs(meta[0, 0, 0, 1 : G + 1].tolist(), x, route)
        rows = _group_rows(G) * 32
        row: Dict[str, Any] = {"groups": G, "experts": int(ids.unique().numel())}
        inverse_tt = bench.upload(inverse, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        ref: List[torch.Tensor] = []
        ref_sum: List[torch.Tensor] = []
        for name, kernel in kernels.items():
            y = bench.output(rows, name.endswith("rows"))
            bench.launch(lambda: kernel(*inputs, y))
            got = bench.results(y)
            made: List[Any] = []
            bench.launch(lambda: made.append(grouped_combine(y, inverse_tt, selected=K)))
            total = bench.results(made[0])
            if name == "today":
                ref, ref_sum = got, total
            else:
                row[name] = compare(ref, got, G)
                row[name]["bit_equal"] &= all(
                    torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(ref_sum, total))
            made[0].deallocate(True)
            y.deallocate(True)
        ys = {row_major: bench.output(rows, row_major) for row_major in {False, rows_out}}
        ms: Dict[str, List[float]] = {name: [] for name in kernels}
        ms_combine: Dict[str, List[float]] = {name: [] for name in kernels}
        for _ in range(reps):
            for name, kernel in kernels.items():
                y = ys[name.endswith("rows")]
                ms[name].append(bench.launch(lambda: kernel(*inputs, y)))
                ms_combine[name].append(
                    bench.launch(lambda: grouped_combine(y, inverse_tt, selected=K).deallocate(False)))
        row["ms_median"] = {name: round(statistics.median(v), 3) for name, v in ms.items()}
        row["ms_combine_median"] = {name: round(statistics.median(v), 3) for name, v in ms_combine.items()}
        for t in (*inputs, inverse_tt, *ys.values()):
            t.deallocate(True)
        entries = int(bench.dev.num_program_cache_entries())
        row["new_programs"] = entries - programs if i else 0  # the first routing compiles everything
        programs = entries
        row["pass"] = row["new_programs"] == 0 and all(
            row[k]["bit_equal"] and row[k]["rest_untouched"] for k in kernels if k != "today")
        out[f"routing {i}"] = row
        print(f"[expert-batches] real, routing {i}: {json.dumps(row)}", flush=True)
        if not row["pass"]:
            break
    return out


def real_weights(model_dir: Path, layer: int, distinct: int, experts: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chip 0's quarter of `distinct` real experts, repeated to `experts`: w1 [E, 768, 1024], w2 [E, 1024, 768]."""
    store, p = WeightStore(model_dir=model_dir), f"layers.{layer}.experts"

    def load(e: int, name: str) -> torch.Tensor:
        raw = store.get(f"{p}.{e}.{name}.weight")
        return decode_mxfp4(raw, store.get(f"{p}.{e}.{name}.weight_scale")) if raw.dtype == torch.uint8 else raw.float()

    w1 = torch.stack([load(e, "w1").t()[:, :1024] for e in range(distinct)])
    w2 = torch.stack([load(e, "w2").t()[:1024] for e in range(distinct)])
    return w1.repeat(experts // distinct, 1, 1), w2.repeat(experts // distinct, 1, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("tiny", "cycles", "real"), required=True)
    ap.add_argument("--chips", type=int, choices=(1, 4), default=1)
    ap.add_argument("--deadline", type=int, default=30, help="seconds per launch, first compile included")
    ap.add_argument("--rows", action="store_true", help="also check the row-major output (TTMX_EXPERT_ROWS)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--aiclk-mhz", type=float, default=1350.0)
    ap.add_argument("--model-dir", default=os.environ.get(
        "NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    ap.add_argument("--routing", default="", help="captured topk_ids and z_bf16 (default: q4_cal_acts of --layer)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # Everything slow on the host happens before a device is opened.
    g = torch.Generator().manual_seed(0)
    routings: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if args.stage == "tiny":
        w1, w2 = torch.randn((6, 256, 512), generator=g) * 0.1, torch.randn((6, 512, 256), generator=g) * 0.1
    else:
        w1, w2 = real_weights(Path(args.model_dir), args.layer, 16, 16 if args.stage == "cycles" else 512)
    if args.stage == "real":
        path = Path(args.routing or f"/home/ttuser/work/scratch/q4_cal_acts/layer_{args.layer:02d}.pt")
        acts = torch.load(path, weights_only=False, mmap=True)
        for start in (0, 4096, 8192):
            s = slice(start, start + 4096)
            routings.append((acts["topk_ids"][s].to(torch.int64), acts["z_bf16"][s].clone()))

    session = SingleDeviceSession(device_id=0) if args.chips == 1 else DeviceSession()
    with session as sess:
        bench = Bench(sess.device if args.chips == 1 else sess.mesh_device, w1, w2, args.deadline)
        if args.stage == "tiny":
            rows = stage_tiny(bench, g, args.rows)
        elif args.stage == "cycles":
            rows = stage_cycles(bench, g, args.aiclk_mhz)
        else:
            rows = stage_real(bench, g, routings, args.reps, args.rows)
    ok = all(r["pass"] for r in rows.values() if isinstance(r, dict))
    out = Path(args.out or ROOT / "raw" / f"expert_batches_{args.stage}{'_rows' if args.rows else ''}_{args.chips}chip.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"stage": args.stage, "chips": args.chips, "all_pass": ok, "rows": rows}, indent=2))
    print(f"[expert-batches] {args.stage} on {args.chips} chip(s): all_pass={ok} -> {out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
