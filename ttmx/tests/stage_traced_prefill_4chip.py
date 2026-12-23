#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check: a 64-token prefill cut into traces at the MoE routing equals the untraced prefill bit for bit.

A segment runs from one MoE layer's routing to the next one's: experts, shared expert, wide write, the next mixer, and
the next router. Routing stays on the host. The production `prefill_chunked` runs unchanged; only the three calls around
the readback are wrapped, so that a trace ends before the read and the next one starts after the metadata upload. The
trace has a fixed worst-case group count; the kernels read the real one from the metadata.

By default two segments, one with a DSA and one with a GDP mixer; --all takes the 27 segments of the model. Checks:
  l1         untraced runs with more and more L1 in use. `ttnn.rms_norm` picks its kernel by the free L1, and the kernels
             round differently, so a trace captured at startup could differ from a prefill at another L1 level.
  fixed      untraced, with the fixed group count
  capture    prompt A, each trace replayed right after its capture
  replay     prompt B: its router candidates at every cut, streams and states must equal B's untraced run
  control    prompt B's segments on prompt A's input must differ, or the comparison shows nothing
Also reports trace sizes, and ms of the replay and of the untraced run over the same segments.

The part before the first cut stays untraced. Prompts are exactly 64 tokens: padded ones need a fixed-shape tail select.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import patch

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession  # noqa: E402
from ttmx.backend.ttnn.trace_arena import corruptible_allocation_scope, get_l1_allocated_per_bank  # noqa: E402
from ttmx.blocks.moe import PrefillRouterTopk  # noqa: E402
from ttmx.kernels.grouped_experts import max_group_rows  # noqa: E402
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES, DEFAULT_Q4_WEIGHTS_CANDIDATES  # noqa: E402
from ttmx.models.nemochonk.model import NemoChonkModelTT  # noqa: E402
from ttmx.models.nemochonk.prefill import prefill_chunked  # noqa: E402
from ttmx.tests.stage_wide_rows_4chip import bits_equal, shards  # noqa: E402

C = 64
FLAGS_ON = {"TTMX_FUSED_GDP_PREFILL": "1", "TTMX_FUSED_WIDE_PREFILL": "1", "TTMX_FUSED_FFN_ACT": "1",
            "TTMX_EXPERT_BATCH": "4", "TTMX_EXPERT_ROWS": "1"}  # 8 does not fit next to the server's L1 buffers
FLAGS_OFF = {k: "0" for k in FLAGS_ON}
# L1 in use before the prefill, KiB per bank. The model alone holds 80, the 8-slot server 277 (mock device).
L1_LEVELS = (0, 32, 64, 96, 128, 160, 200, 240, 280)


class LastCut(Exception):
    """Ends a prefill at its last routing readback."""


class Cutter:
    """Runs the segments of one model on a fixed set of state buffers."""

    def __init__(self, model, sess):
        self.model, self.sess, self.md = model, sess, model.md
        self.cuts = sum(blk.ffn_type == "E" for blk in model.blocks)
        self.cap = max_group_rows(C, 10, 512)
        self.states = model.init_states(max_seq_len=512)
        self.gdp = [st for st in self.states.values() if hasattr(st, "S")]
        self.zero = [(ttnn.clone(st.S), ttnn.clone(st.conv_packed)) for st in self.gdp]
        self.saved: List[Any] = []      # what is alive at the first cut, in buffers that outlive every trace
        self.kept: List[Any] = []       # (candidate ids, logits, router logits) per cut, readable after a replay
        self.final: List[Any] = []      # copies of what is alive at the last cut
        self.names: List[str] = []
        self.replay_ms: List[float] = []

    # One pass of the production prefill ------------------------------------------------------------------------------

    def run(self, tokens: List[int], *, fixed: bool = False, trace: bool = False, only_prefix: bool = False) -> Dict[str, Any]:
        """Prefill up to the last cut. Returns host copies of the candidates per cut, the streams and all states."""
        self._reset_states()
        run = SimpleNamespace(cut=0, open=None, fixed=fixed, trace=trace, only_prefix=only_prefix, result={})
        if fixed and not only_prefix:
            self.kept, self.final = [], []
        guard = [
            patch.object(ttnn, name, self._no_host_access(run, getattr(ttnn, name)))
            for name in ("from_torch", "to_torch", "copy_host_to_device_tensor")
        ]
        wrapped = {
            "read_candidates": lambda topk, rl_tt, valid_len: self._cut(run, topk, rl_tt, inspect.currentframe().f_back),
            "build": lambda topk, ids, logits, rl_tt: self.cap if run.fixed else run.groups,
        }
        for p in guard:
            p.start()
        try:
            with patch.multiple(PrefillRouterTopk, **wrapped), \
                    patch.object(type(self.model.moe_route_buffers), "upload", lambda buf, C_: run.meta):
                prefill_chunked(
                    self.model, tokens, self.states, chunk_size=C, session=self.sess, sync_final_device_state=False,
                    compute_logits=False, aligned_wy_split=True, pad_to_prepared_ladder=True,
                )
            raise AssertionError("the last cut was not reached")
        except LastCut:
            pass
        finally:
            for p in guard:
                p.stop()
            if run.open is not None:
                run.open.__exit__(None, None, None)
        if not only_prefix:
            ttnn.synchronize_device(self.md)
            run.result.update(self._read_states())
        return run.result

    def _reset_states(self) -> None:
        for st, (zero_s, zero_conv) in zip(self.gdp, self.zero):
            ttnn.copy(zero_s, st.S)
            ttnn.copy(zero_conv, st.conv_packed)
            st.pos, st.conv_tail3_rm = 0, None
        for st in self.states.values():
            if not hasattr(st, "S"):
                st.cur_len = st._host_synced_len = 0

    @staticmethod
    def _no_host_access(run, real: Callable) -> Callable:
        def call(*args, **kw):
            to_device = real.__name__ != "from_torch" or kw.get("device") is not None
            if run.open is not None and to_device:
                raise RuntimeError(f"ttnn.{real.__name__} inside segment {run.cut}: it cannot be part of a trace")
            return real(*args, **kw)
        return call

    def _cut(self, run, topk, rl_tt, moe_frame):
        """`read_candidates`: end the segment, read, route on the host, upload the metadata, start the next segment."""
        last = run.cut == self.cuts - 1
        ids_tt, logits_tt = topk.launch_candidates(rl_tt)
        alive = [*moe_frame.f_back.f_locals["streams"], moe_frame.f_locals["z_tt"], moe_frame.f_locals["ffn_in_bf16"]]
        if run.fixed and not run.only_prefix:
            self.kept.append((ids_tt, logits_tt, ttnn.clone(rl_tt)))
            if last:
                self.final = [ttnn.clone(t) for t in alive]
        if run.open is not None:
            self._end_segment(run)
        run.groups, run.meta = self._route(run, topk, ids_tt, logits_tt, rl_tt, f"cut{run.cut:02d}")
        if last:
            for i, t in enumerate(alive):
                run.result.update({f"last_cut.{i}.chip{c}": s for c, s in enumerate(shards(t))})
        if not (run.fixed and not run.only_prefix):
            ids_tt.deallocate(True)
            logits_tt.deallocate(True)
        if run.cut == 0 and (run.fixed or run.only_prefix):
            if not self.saved:
                self.saved = [ttnn.clone(t) for t in alive]
            for t, saved in zip(alive, self.saved):
                ttnn.copy(t, saved)
        if last or run.only_prefix:
            raise LastCut
        run.cut += 1
        if run.trace:
            name = f"prefill_c{C}_{run.cut:02d}"
            run.open = self.sess.capture_trace(name)
            run.open.__enter__()
            self.names.append(name)
        if run.cut == 1 and run.fixed:
            for t, saved in zip(alive, self.saved):  # part of the first segment: a replay starts from `saved`
                ttnn.copy(saved, t)
        return None, None

    def _end_segment(self, run) -> None:
        segment, run.open = run.open, None
        segment.__exit__(None, None, None)
        self.sess.execute_trace(self.names[-1], blocking=True)

    def _route(self, run, topk, ids_tt, logits_tt, rl_tt, name: str):
        """Production routing from the device's candidates; also stores them in the result."""
        ids, logits = (ttnn.to_torch(ttnn.get_device_tensors(t)[0])[0, 0, :C, :] for t in (ids_tt, logits_tt))
        run.result[f"{name}.ids"], run.result[f"{name}.logits"] = ids.to(torch.int32), logits
        groups = _BUILD(topk, ids, logits, rl_tt)
        return groups, _UPLOAD(topk.buffers, C)

    def _read_states(self) -> Dict[str, torch.Tensor]:
        out = {}
        for mi, st in self.states.items():
            tensors = (st.S, st.conv_packed) if hasattr(st, "S") else (st.k_cache_paged, st.v_cache_paged)
            for i, t in enumerate(tensors):
                out.update({f"state{mi}.{i}.chip{c}": s for c, s in enumerate(shards(t))})
        return out

    # Replay ----------------------------------------------------------------------------------------------------------

    def replay(self) -> Dict[str, Any]:
        """Run every segment from `saved`, with host routing in between, and read what `run` returns."""
        run = SimpleNamespace(result={})
        topks = [self.model.ffns[blk.ffn_idx].prefill_router_topk for blk in self.model.blocks if blk.ffn_type == "E"]
        t0 = time.perf_counter()
        for i, name in enumerate(self.names):
            self.sess.execute_trace(name, blocking=False)
            self._route(run, topks[i + 1], *self.kept[i + 1], f"cut{i + 1:02d}")
        self.replay_ms.append((time.perf_counter() - t0) * 1000.0)
        for i, t in enumerate(self.final):
            run.result.update({f"last_cut.{i}.chip{c}": s for c, s in enumerate(shards(t))})
        run.result.update(self._read_states())
        return run.result


_BUILD, _UPLOAD = PrefillRouterTopk.build, None  # production functions; the class attributes are patched during a run


def differences(ref: Dict[str, torch.Tensor], got: Dict[str, torch.Tensor], skip: str = "") -> List[str]:
    keys = {k for k in ref if not (skip and k.startswith(skip))}
    same = lambda a, b: torch.equal(a, b) if a.dtype == torch.int32 else bits_equal(a, b)
    return sorted(k for k in keys | set(got) if k not in ref or k not in got or not same(ref[k], got[k]))


def pick_blocks(blocks: List[Any]) -> List[Any]:
    """Three consecutive MoE layers; the second one has a DSA mixer, the third one a GDP mixer."""
    moe = [i for i, blk in enumerate(blocks) if blk.ffn_type == "E"]
    for before, dsa, after in zip(moe, moe[1:], moe[2:]):
        if [blocks[i].mixer_type for i in (before, dsa, after)] == ["M", "*", "M"]:
            return blocks[before : after + 1]
    raise RuntimeError("no such blocks")


def check(model, sess, runs: int) -> Dict[str, Any]:
    md = model.md
    g = torch.Generator().manual_seed(11)
    a, b = (torch.randint(100, 30000, (C,), generator=g).tolist() for _ in range(2))
    cutter = Cutter(model, sess)
    res: Dict[str, Any] = {"segments": cutter.cuts - 1, "fixed_groups": cutter.cap}
    ref_a = cutter.run(a)  # the first run also compiles

    # l1: the level is what the prefill finds in use when it starts
    banks = int(ttnn.device.get_memory_view(md, ttnn.BufferType.L1).num_banks)
    res["l1"] = {}
    for kib in L1_LEVELS:
        ballast = None
        if kib:
            ballast = ttnn.empty(
                [1, 1, 32, kib // 2 * banks * 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        in_use = get_l1_allocated_per_bank(md, ttnn_mod=ttnn) // 1024
        try:
            diff = differences(ref_a, cutter.run(a))
            res["l1"][f"+{kib} KiB"] = {"in_use_kib_per_bank": in_use, "bit_equal": not diff, "differing": diff[:4]}
        except RuntimeError as exc:  # no room for the circular buffers: the server cannot be at this level
            res["l1"][f"+{kib} KiB"] = {"in_use_kib_per_bank": in_use, "error": " ".join(str(exc).split())[:400]}
        if ballast is not None:
            ballast.deallocate(True)
        print(f"[traced-prefill] l1 {in_use} KiB in use: {res['l1'][f'+{kib} KiB']}", flush=True)
        if "error" in res["l1"][f"+{kib} KiB"]:
            break

    ref_b = cutter.run(b)
    res["fixed"] = differences(ref_a, cutter.run(a, fixed=True))  # also compiles what only the traced runs use
    cutter.run(b, only_prefix=True)
    res["repeat"] = differences(ref_b, cutter.run(b))  # the untraced path reproduces itself

    def trace_bytes() -> int:
        view = ttnn.device.get_memory_view(md, ttnn.BufferType.TRACE)
        return int(view.total_bytes_allocated_per_bank) * int(view.num_banks)

    with corruptible_allocation_scope(md, ttnn):
        res["capture"] = differences(ref_a, cutter.run(a, fixed=True, trace=True))
        res["trace_mib_per_chip"] = round(trace_bytes() / 2**20, 2)

        def replay_after(prefix: List[int]) -> Dict[str, Any]:
            cutter.run(prefix, only_prefix=True)  # leaves the states as they are at the first cut
            return cutter.replay()

        # cut 0 belongs to the untraced part, so a replay has no candidates of it
        res["replay"] = differences(ref_b, replay_after(b), skip="cut00")
        res["replay_again"] = differences(ref_a, replay_after(a), skip="cut00")
        res["control_differs"] = bool(differences(ref_b, replay_after(a), skip="cut00"))
        cutter.replay_ms.clear()
        for _ in range(runs):
            replay_after(b)
        res["replay_ms"] = {"median": round(statistics.median(cutter.replay_ms), 2),
                            "runs": [round(x, 2) for x in cutter.replay_ms]}
        for name in cutter.names:
            sess.release_trace(name)
    # untraced, first cut to last cut, for comparison
    eager: List[float] = []
    for _ in range(runs):
        times: List[float] = []
        real = cutter._route

        def timed(*args):
            out = real(*args)
            times.append(time.perf_counter())
            return out

        with patch.object(cutter, "_route", timed):
            cutter.run(b)
        eager.append((times[-1] - times[0]) * 1000.0)
    res["untraced_ms"] = {"median": round(statistics.median(eager), 2), "runs": [round(x, 2) for x in eager]}
    res["passed"] = (
        not any(res[k] for k in ("fixed", "repeat", "capture", "replay", "replay_again")) and res["control_differs"]
    )
    for k in ("fixed", "repeat", "capture", "replay", "replay_again"):
        res[k] = {"bit_equal": not res[k], "differing": res[k][:8]}
    return res


def main() -> int:
    global _UPLOAD
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="all 40 blocks (27 segments) instead of two segments")
    ap.add_argument("--flags", choices=("on", "off"), default="on", help="the prefill flags of the short path")
    ap.add_argument("--runs", type=int, default=9)
    ap.add_argument("--trace-mib", type=int, default=256)
    ap.add_argument("--out", default="")
    ap.add_argument("--deadline", type=float, default=420.0)
    args = ap.parse_args()
    os.environ.update(FLAGS_ON if args.flags == "on" else FLAGS_OFF)

    with DeviceSession(trace_region_size=args.trace_mib * 2**20, deadline_s=args.deadline) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device,
            Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")),
            cache_dir=os.environ.get("NEMOCHONK_STOCK_CACHE"), max_seq_len=512, session=sess, use_k1=True,
            k1_cache_dir=os.environ.get("NEMOCHONK_K1_CACHE"), bfp8_classes=set(DEFAULT_BFP8_CLASSES),
            moe_device_topk=True,
            q4_weights_path=next((c for c in DEFAULT_Q4_WEIGHTS_CANDIDATES if Path(c).is_file()), None),
        )
        _UPLOAD = type(model.moe_route_buffers).upload
        blocks = model.blocks
        if not args.all:
            model.blocks = pick_blocks(blocks)
        res = {"flags": args.flags, "blocks": [f"{x.mixer_idx}{x.mixer_type}{x.ffn_type or ''}" for x in model.blocks],
               "load_average": os.getloadavg()}
        res.update(check(model, sess, args.runs))
        model.blocks = blocks
        path = Path(args.out or ROOT / "raw" / f"traced_prefill_{'all' if args.all else 'two'}_{args.flags}.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=2))
        print(f"[traced-prefill] {json.dumps({k: v for k, v in res.items() if k != 'l1'})}", flush=True)
        print(f"[traced-prefill] passed={res['passed']} -> {path}", flush=True)
        model.deallocate()
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
