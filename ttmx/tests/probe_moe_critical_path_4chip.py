#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""How much unsynchronized prefill wall time does each part of the MoE cost? (4 chips, full model)

Every mode runs the same prompt; modes alternate. The first pass records each layer's routing metadata on the device,
so later modes can leave work out without changing what the remaining programs compute:

  default       the engine's path (full logits to the host, host top-10, metadata, upload)
  host          the same work done by this script; must be as fast as `default`
  read          metadata from the first pass, but the logits are still read (and dropped)
  replay        metadata from the first pass, no read, no host routing, no upload
  device_topk   the engine's path with TTMX_MOE_DEVICE_TOPK (also reports rows it had to re-read in full)
  zero          `replay`, with the routed result replaced by zeros after `combine` (reference for the next four)
  zero-pack, zero-experts, zero-combine, zero-all    `zero` without launching that stage

`default - replay` is all that any on-device routing can save; `read - replay` is the readback stall alone;
`zero - zero-X` is what stage X really costs. In `replay` nothing waits for the device, so the time at which the host
has launched the last MoE layer shows whether the host or the device limits a run without readbacks.

A last, separate pass synchronizes around every stage and splits it into launch (host) and completion (device).
Outputs of `host`, `read`, `replay` and `device_topk` must be bit-equal to `default`.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import ttmx.kernels.grouped_experts as grouped  # noqa: E402
from ttmx.backend.ttnn.lifecycle import DeviceSession  # noqa: E402
from ttmx.blocks.moe import ShortcutMoETT, sigmoid_bias_topk  # noqa: E402
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES, DEFAULT_Q4_WEIGHTS_CANDIDATES  # noqa: E402
from ttmx.models.nemochonk.model import NemoChonkModelTT  # noqa: E402
from ttmx.models.nemochonk.prefill import prefill_chunked  # noqa: E402
from ttmx.tests.stage_wide_rows_4chip import bits_equal  # noqa: E402

EXACT_MODES = ("host", "read", "replay", "device_topk")
STAGES = ("pack", "experts", "combine")
ZERO_MODES = ("zero", *(f"zero-{s}" for s in STAGES), "zero-all")
MODES = ("default", *EXACT_MODES, *ZERO_MODES)


class Probe:
    """Shared by all layers: the current mode, the recorded metadata, and timings."""

    def __init__(self, md) -> None:
        self.md, self.rep = md, ttnn.ReplicateTensorToMesh(md)
        self.mode, self.record, self.sync = "default", False, False
        self.saved: Dict[tuple, tuple] = {}  # (layer, chunk) -> (metadata tensors, padded group count)
        self.chunk: Dict[int, int] = {}
        self.t0, self.launched_ms = 0.0, []
        self.stage_ms: Dict[str, List[tuple]] = defaultdict(list)
        self.zeros: Dict[tuple, Any] = {}

    def start(self, mode: str) -> None:
        self.mode, self.chunk, self.launched_ms, self.t0 = mode, {}, [], time.perf_counter()

    def timed(self, name: str, fn):
        """Run `fn`; in the synchronized pass also log (ms until launched, ms until complete)."""
        if not self.sync:
            return fn()
        ttnn.synchronize_device(self.md)
        t0 = time.perf_counter()
        out = fn()
        t1 = time.perf_counter()
        ttnn.synchronize_device(self.md)
        self.stage_ms[name].append(((t1 - t0) * 1e3, (time.perf_counter() - t0) * 1e3))
        return out

    def skips(self, stage: str) -> bool:
        return self.mode in (f"zero-{stage}", "zero-all")


class AnyChunk:
    def __contains__(self, _c) -> bool:
        return True


class ProbeRouter:
    """Takes the place of a layer's PrefillRouterTopk (same calls), so the engine code itself stays unchanged."""

    bias_tt = AnyChunk()

    def __init__(self, layer: ShortcutMoETT, probe: Probe) -> None:
        self.layer, self.p, self.buffers = layer, probe, self
        self._last: tuple = ()

    @property
    def _on_host(self) -> bool:
        return self.p.record or self.p.mode == "host"

    def read_candidates(self, rl_tt, valid_len: int):
        p, idx = self.p, self.layer.idx
        self.key = (idx, p.chunk.get(idx, 0))
        p.chunk[idx] = self.key[1] + 1
        logits = None
        if self._on_host or p.mode == "read":
            logits = p.timed(
                "read", lambda: ttnn.to_torch(ttnn.get_device_tensors(rl_tt)[0])[0, 0, :valid_len, :].float())
        self._t_read = time.perf_counter()
        return logits, None

    def build(self, logits, _unused, rl_tt) -> int:
        p, m = self.p, self.layer
        if p.sync:  # the shared expert was launched since the read
            launched = (time.perf_counter() - self._t_read) * 1e3
            ttnn.synchronize_device(p.md)
            p.stage_ms["shared"].append((launched, (time.perf_counter() - self._t_read) * 1e3))
        if not self._on_host:
            return p.saved[self.key][1]
        t0 = time.perf_counter()
        ids, weights = sigmoid_bias_topk(logits, m.router_biases, topk=m.topk, routed_scale=m.routed_scale)
        t1 = time.perf_counter()
        *self._host, G = grouped.build_group_metadata_cpu(ids, weights, m.num_experts, valid_len=None)
        if p.sync:
            p.stage_ms["host_topk"].append(((t1 - t0) * 1e3,) * 2)
            p.stage_ms["host_metadata"].append(((time.perf_counter() - t1) * 1e3,) * 2)
        self._G = G
        return G

    def upload(self, C: int):
        p = self.p
        p.launched_ms.append((time.perf_counter() - p.t0) * 1e3)
        if not self._on_host:
            return p.saved[self.key][0]
        out = p.timed("upload", lambda: tuple(
            ttnn.from_torch(t, device=p.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=p.rep)
            for t in self._host))
        if p.record:
            p.saved[self.key] = (out, self._G)
        else:
            for t in self._last:  # the previous chunk's or run's
                t.deallocate(True)
            self._last = out
        return out


def patched_stages(probe: Probe):
    """Wrap pack, experts and combine: skip them or time them as the mode asks."""
    pack, combine, run = grouped.grouped_pack, grouped.grouped_combine, grouped.NemoChonkGroupedExperts._run

    def pack_(x, group_map, meta, G):
        if probe.skips("pack"):
            def empty(width):
                return ttnn.empty([1, 1, G * 32, width], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                  device=probe.md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            return empty(int(x.shape[-1])), empty(32)
        return probe.timed("pack", lambda: pack(x, group_map, meta, G))

    def run_(self, *args, fused):
        if probe.skips("experts"):
            return None
        return probe.timed("experts_w1" if fused else "experts_w2", lambda: run(self, *args, fused=fused))

    def combine_(y, inverse, selected=10):
        out = None if probe.skips("combine") else probe.timed("combine", lambda: combine(y, inverse, selected=selected))
        if probe.mode not in ZERO_MODES:
            return out
        if out is not None:
            out.deallocate(True)
        shape = (1, 1, int(inverse.shape[-2]), int(y.shape[-1]))
        if shape not in probe.zeros:
            probe.zeros[shape] = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=probe.md,
                                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.clone(probe.zeros[shape])

    return (patch.object(grouped, "grouped_pack", pack_), patch.object(grouped, "grouped_combine", combine_),
            patch.object(grouped.NemoChonkGroupedExperts, "_run", run_))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--length", type=int, default=8192)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--with", dest="held", nargs="*", metavar="NAME=VALUE",
                    default=["TTMX_FUSED_WIDE_PREFILL=rows", "TTMX_FUSED_GDP_PREFILL=1"])
    ap.add_argument("--out", default=str(ROOT / "raw" / "moe_critical_path_4chip.json"))
    ap.add_argument("--deadline", type=float, default=600.0)
    args = ap.parse_args()
    if args.length % 4096:
        ap.error("--length must be a multiple of 4096: the probe does not handle padded chunks")
    modes = ["default"] + [m for m in args.modes if m != "default"]

    os.environ.update(h.split("=", 1) for h in args.held)
    corpus = json.loads((ROOT / "quant" / "cal_corpus_v1.json").read_text())["sequences"]
    tokens = [t for s in corpus for t in s["token_ids"]][: args.length]  # real text: random ids route unlike it
    assert len(tokens) == args.length
    res: Dict[str, Any] = {"length": args.length, "held": args.held, "load_average": os.getloadavg()}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)

    with DeviceSession(deadline_s=args.deadline) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device,
            Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")),
            cache_dir=os.environ.get("NEMOCHONK_STOCK_CACHE"), max_seq_len=args.length + 256, session=sess,
            use_k1=True, k1_cache_dir=os.environ.get("NEMOCHONK_K1_CACHE"), bfp8_classes=set(DEFAULT_BFP8_CLASSES),
            q4_weights_path=next((c for c in DEFAULT_Q4_WEIGHTS_CANDIDATES if Path(c).is_file()), None),
            moe_device_topk="device_topk" in modes,
        )
        probe = Probe(model.md)
        layers = [m for m in model.ffns.values() if isinstance(m, ShortcutMoETT)]
        engine_routers = {m.idx: m.prefill_router_topk for m in layers}
        probe_routers = {m.idx: ProbeRouter(m, probe) for m in layers}

        def run(mode: str):
            for m in layers:
                m.prefill_router_topk = (None if mode == "default" else engine_routers[m.idx] if mode == "device_topk"
                                         else probe_routers[m.idx])
            states = model.init_states(max_seq_len=model.max_seq_len)
            try:
                ttnn.synchronize_device(model.md)
                probe.start(mode)
                logits, last_h = prefill_chunked(
                    model, tokens, states, chunk_size=4096, session=sess, aligned_wy_split=True,
                    pad_to_prepared_ladder=True, return_last_h_norm=True,
                )
                ttnn.synchronize_device(model.md)
                return (time.perf_counter() - probe.t0) * 1e3, (logits, last_h)
            finally:
                model.free_states(states)

        patches = patched_stages(probe)
        for p in patches:
            p.start()
        try:
            _, ref = run("default")
            probe.record = True
            run("host")
            probe.record = False
            exact = {}
            for mode in modes[1:]:  # also compiles what the mode needs before anything is timed
                _, got = run(mode)
                if mode in EXACT_MODES:
                    exact[mode] = all(bits_equal(a, b) for a, b in zip(ref, got))
            res["bit_equal_to_default"] = exact
            res["groups"] = {f"L{k[0]}.{k[1]}": v[1] for k, v in probe.saved.items()}

            ms: Dict[str, List[float]] = {m: [] for m in modes}
            launched, rereads = [], []
            for i in range(args.runs):
                for mode in modes[i % len(modes):] + modes[: i % len(modes)]:
                    before = sum(r.reread_rows for r in engine_routers.values()) if mode == "device_topk" else 0
                    ms[mode].append(round(run(mode)[0], 1))
                    if mode == "replay":
                        launched.append(round(probe.launched_ms[-1], 1))
                    if mode == "device_topk":
                        rereads.append(sum(r.reread_rows for r in engine_routers.values()) - before)
                    sess.check_health(f"{mode} run {i}")
            res["ms_runs"] = ms
            res["ms_median"] = med = {m: statistics.median(v) for m, v in ms.items()}
            res["replay_last_moe_launched_ms"] = launched
            res["device_topk_reread_rows"] = rereads
            chunks = args.length / 4096
            pairs = {"all host routing": ("default", "replay"), "readback stall": ("read", "replay"),
                     "device top-k instead": ("default", "device_topk"),
                     **{s: ("zero", f"zero-{s}") for s in (*STAGES, "all")}}
            res["wall_ms_per_4096"] = {k: round((med[a] - med[b]) / chunks, 1) for k, (a, b) in pairs.items()
                                       if a in med and b in med}

            probe.sync = True
            run("host")
            probe.sync = False
            res["synced_ms_per_layer"] = {
                k: {"launched": round(statistics.median(a for a, _ in v), 3),
                    "complete": round(statistics.median(b for _, b in v), 3)} for k, v in probe.stage_ms.items()}
        finally:
            for p in patches:
                p.stop()
            for m in layers:
                m.prefill_router_topk = engine_routers[m.idx]
        path.write_text(json.dumps(res, indent=2))
        print(json.dumps({k: v for k, v in res.items() if k != "groups"}, indent=2), flush=True)
        model.deallocate()
    ok = all(exact.values())
    print(f"[moe-critical-path] bit_equal={ok} -> {path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
