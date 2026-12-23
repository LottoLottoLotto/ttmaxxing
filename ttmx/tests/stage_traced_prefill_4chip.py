#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Decides whether the prefill of short prompts should run from traces: bits, trace memory and time, in one card run.

The production `prefill_chunked` runs unchanged, with logits and the draft head, as for a lone user. Every place where it
reads from the device ends a trace: the routing of each MoE layer (28), the last hidden state and the logits. What it
uploads (tokens, masks of padded rows, routing metadata) goes to fixed buffers, so one set of traces serves every prompt
length that is padded to the same size: 17-64 tokens and 67-128 tokens. The device ops see the mask of padded rows always,
also when nothing is padded, and a worst-case number of expert groups; the kernels read the real one from the metadata.

First three layers of the model (the shortest check of everything), then all 40 if these pass:
  uploads    the host arrays built here for a length are those that the production code builds
  fixed      untraced, but with fixed buffers, masks and group count
  capture    the prompt of the capture, each trace replayed right after it was captured
  replay     other prompts of many lengths: routing candidates, last hidden state, logits, recurrent states and KV rows
             must equal the untraced prefill bit for bit
  control    the replay of one prompt must differ from the reference of another
  l1         whether an untraced prefill gives the same bits at the L1 level of a bare model (for information)
All of this runs with as much L1 in use as in the 8-slot server.

GO needs equal bits, traces of both sizes within --trace-budget MiB, and at least --gain ms saved on a prompt of 43 tokens.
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
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import patch

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession  # noqa: E402
from ttmx.backend.ttnn.trace_arena import corruptible_allocation_scope, get_l1_allocated_per_bank  # noqa: E402
from ttmx.blocks.moe import PrefillRouterTopk  # noqa: E402
from ttmx.blocks.mtp import MTPHeadTT  # noqa: E402
from ttmx.core.fast_prefill import enable_fast_prefill  # noqa: E402
from ttmx.kernels.grouped_experts import max_group_rows  # noqa: E402
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES, DEFAULT_Q4_WEIGHTS_CANDIDATES  # noqa: E402
from ttmx.models.nemochonk.model import NemoChonkModelTT  # noqa: E402
from ttmx.models.nemochonk.prefill import prefill_chunked  # noqa: E402
from ttmx.tests.stage_programs import no_new_programs  # noqa: E402
from ttmx.tests.stage_wide_rows_4chip import bits_equal, shards  # noqa: E402

SERVER_L1_KIB = 300  # per bank, in the 8-slot server (299 with TTMX_BATCHED_MTP, 281 without; mock device)
# prepared size: (length of the captured prompt, lengths of the replayed ones)
LENGTHS = {64: (43, (17, 20, 31, 32, 33, 43, 62, 63, 64)), 128: (100, (67, 70, 90, 95, 96, 97, 100, 127, 128))}
TTFT_MS = 179.0  # one user over HTTP, sparkDash's prompt, 2026-12-23
_BUILD, _UPLOAD = PrefillRouterTopk.build, None  # production functions; the class attributes are patched during a run
_from_torch, _to_device, _device_tensors = ttnn.from_torch, ttnn.copy_host_to_device_tensor, ttnn.get_device_tensors


def host_array(role: Tuple[str, Tuple[int, ...]], C: int, tokens: List[int]) -> Optional[torch.Tensor]:
    """What the prefill of `tokens`, padded to C, uploads in the given role; None for constants and later results."""
    where, shape = role
    n = len(tokens)
    valid = (torch.arange(C) < n).float()
    if where == "_get_k3_bufs" or shape == (1, 1, 1, 3072):
        return None
    if shape == (1, C):  # the tokens, and for the draft head the token after each
        text = tokens if where == "prefill_chunked" else tokens[1:]
        return torch.tensor([text + [1] * (C - len(text))], dtype=torch.int32)
    if shape == (1, 1, 32, 64) and where == "build_gdp_valid_masks":  # selects the conv history: the last three rows
        out, first = torch.zeros(shape, dtype=torch.bfloat16), n - 3 - (C - 64)
        for i in range(3):
            out[0, 0, 29 + i, first + i] = 1.0
        return out
    if shape == (1, 1, 32, C):  # selects the last row
        out = torch.zeros(shape, dtype=torch.bfloat16)
        out[0, 0, 0, n - 1] = 1.0
        return out
    if shape[:3] == (1, 1, C):  # masks of padded rows
        dtype = torch.float32 if where == "build_gdp_valid_masks" else torch.bfloat16
        return valid.view(1, 1, C, 1).expand(shape).contiguous().to(dtype)
    raise AssertionError(f"an upload that this script does not know: {role}")


class Traced:
    """The traced prefill of one prepared size."""

    def __init__(self, model, mtp, sess, C: int) -> None:
        self.model, self.mtp, self.sess, self.md, self.C = model, mtp, sess, model.md, C
        self.cap = max_group_rows(C, 10, 512)
        self.states = model.init_states(max_seq_len=4096)
        caches = lambda st: (st.S, st.conv_packed) if hasattr(st, "S") else (st.k_cache_paged, st.v_cache_paged, st.idx_k_cache_paged)
        self.tensors = {mi: caches(st) for mi, st in self.states.items()}
        self.tensors["mtp"] = (mtp.k_cache_paged, mtp.v_cache_paged)
        self.empty = {mi: [ttnn.clone(t) for t in ts] for mi, ts in self.tensors.items() if mi != "mtp"}
        self.roles: List[Tuple[str, Tuple[int, ...]]] = []
        self.buffers: List[Any] = []
        self.events: List[Tuple[Any, ...]] = []  # what the host does after each trace
        self.names: List[str] = []
        self.phases: List[Dict[str, float]] = []

    # --- the production prefill ---

    def _reset(self) -> None:
        for mi, st in self.states.items():
            for t, zero in zip(self.tensors[mi], self.empty[mi]):
                ttnn.copy(zero, t)
            if hasattr(st, "S"):
                st.pos, st.conv_tail3_rm = 0, None
            else:
                st.cur_len = st._host_synced_len = 0

    def _prefill(self, tokens: List[int]):
        return prefill_chunked(
            self.model, tokens, self.states, session=self.sess, sync_final_device_state=True, compute_logits=True,
            return_last_h_norm=True, mtp_head=self.mtp, mtp_next_tokens=tokens[1:], aligned_wy_split=True,
            pad_to_prepared_ladder=True)

    def _result(self, tokens: List[int], logits, last_h, candidates: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out = {"logits": logits.float(), "last_h": last_h, **candidates}
        for mi, tensors in self.tensors.items():
            for i, t in enumerate(tensors):
                if mi == "mtp":  # 128 MiB; the rows of this prompt are enough. The row of the last token comes later.
                    view = ttnn.slice(t, [0, 0, 0, 0], [self.C // 64, 1, 64, int(t.shape[-1])])
                    parts = [s.reshape(-1, s.shape[-1])[: len(tokens) - 1].contiguous() for s in shards(view)]
                    view.deallocate(True)
                else:
                    parts = shards(t)
                out.update({f"state {mi}.{i} chip{c}": s for c, s in enumerate(parts)})
        return out

    def reference(self, tokens: List[int]) -> Dict[str, torch.Tensor]:
        """The untraced prefill as the server runs it."""
        self._reset()
        seen: Dict[str, torch.Tensor] = {}
        real = PrefillRouterTopk.read_candidates

        def read(topk, rl_tt, valid_len):
            ids, logits = real(topk, rl_tt, valid_len)
            k = sum(name.endswith("ids") for name in seen)
            seen.update({f"route {k:02d} ids": ids.to(torch.int32), f"route {k:02d} logits": logits.clone()})
            return ids, logits

        with patch.object(PrefillRouterTopk, "read_candidates", read):
            logits, last_h = self._prefill(tokens)
        return self._result(tokens, logits, last_h, seen)

    def untraced_ms(self, tokens: List[int]) -> float:
        self._reset()
        ttnn.synchronize_device(self.md)
        t0 = time.perf_counter()
        logits, _ = self._prefill(tokens)
        int(logits.argmax())
        return (time.perf_counter() - t0) * 1e3

    # --- with fixed buffers, and with traces ---

    def record(self, tokens: List[int]) -> List[torch.Tensor]:
        """What the production code uploads for a padded prompt, in its order."""
        self._reset()
        arrays: List[torch.Tensor] = []
        self.roles.clear()

        def from_torch(t, **kw):
            if kw.get("device") is not None:
                self.roles.append((sys._getframe(1).f_code.co_name, tuple(t.shape)))
                arrays.append(t.clone())
                if len(self.buffers) < len(arrays):
                    self.buffers.append(_from_torch(t, **kw))
            return _from_torch(t, **kw)

        with patch.object(ttnn, "from_torch", from_torch):
            self._prefill(tokens)
        return arrays

    def _write_uploads(self, tokens: List[int]) -> None:
        for role, buf in zip(self.roles, self.buffers):
            array = host_array(role, self.C, tokens)
            if array is not None:
                self._write(buf, array)

    def _write(self, buf, array: torch.Tensor) -> None:
        _to_device(_from_torch(array, dtype=buf.dtype, layout=buf.layout, mesh_mapper=ttnn.ReplicateTensorToMesh(self.md)), buf)

    def run(self, tokens: List[int], trace: bool) -> Dict[str, torch.Tensor]:
        """The production prefill on the fixed buffers; with `trace` every segment is captured, then replayed."""
        self._reset()
        self._write_uploads(tokens)
        run = SimpleNamespace(uploads=0, open=None, seen={}, meta=None)
        self.events, n = [], len(tokens)

        def begin() -> None:
            if trace:
                self.names.append(f"prefill_c{self.C}_{len(self.names):02d}")
                run.open = self.sess.capture_trace(self.names[-1])
                run.open.__enter__()

        def end() -> None:
            if run.open is not None:
                segment, run.open = run.open, None
                segment.__exit__(None, None, None)
                self.sess.execute_trace(self.names[-1], blocking=True)

        def from_torch(t, **kw):
            if kw.get("device") is None:
                return _from_torch(t, **kw)
            i, run.uploads = run.uploads, run.uploads + 1
            assert self.roles[i] == (sys._getframe(1).f_code.co_name, tuple(t.shape)), f"upload {i} is another one than recorded"
            if self.roles[i][1] == (1, 1, 1, 3072):  # the hidden state that the segment before has given
                self._write(self.buffers[i], t)
                self.events[-1] = (*self.events[-1], i)
                begin()
            return ttnn.clone(self.buffers[i])  # the prefill frees it

        def device_tensors(t):
            if sys._getframe(1).f_code.co_name != "prefill_chunked":
                return _device_tensors(t)
            kept = ttnn.clone(t)
            end()
            self.events.append(("read", kept))
            return _device_tensors(kept)

        def read_candidates(topk, rl_tt, valid_len):
            ids_tt, logits_tt = topk.launch_candidates(rl_tt)
            kept = (ids_tt, logits_tt, ttnn.clone(rl_tt))
            end()
            self.events.append(("route", topk, kept))
            run.meta = self._route(topk, kept, n, run.seen)
            begin()
            return None, None

        def no_host_access(name: str) -> Callable:
            real = getattr(ttnn, name)

            def call(*args, **kw):
                if run.open is not None:
                    raise RuntimeError(f"ttnn.{name} inside trace {self.names[-1]}: it cannot be part of it")
                return real(*args, **kw)
            return call

        begin()
        try:
            with patch.multiple(PrefillRouterTopk, read_candidates=read_candidates, build=lambda *a: self.cap), \
                    patch.object(type(self.model.moe_route_buffers), "upload", lambda buf, C: run.meta), \
                    patch.object(ttnn, "from_torch", from_torch), patch.object(ttnn, "get_device_tensors", device_tensors), \
                    patch.object(ttnn, "to_torch", no_host_access("to_torch")), \
                    patch.object(ttnn, "copy_host_to_device_tensor", no_host_access("copy_host_to_device_tensor")):
                logits, last_h = self._prefill(tokens)
        finally:
            if run.open is not None:
                run.open.__exit__(None, None, None)
        return self._result(tokens, logits, last_h, run.seen)

    def _route(self, topk, kept, n: int, seen: Optional[Dict[str, torch.Tensor]] = None):
        """Production routing from the candidates on the device."""
        ids, logits = (ttnn.to_torch(_device_tensors(t)[0])[0, 0, :n] for t in kept[:2])
        if seen is not None:
            k = len(seen) // 2
            seen.update({f"route {k:02d} ids": ids.to(torch.int32), f"route {k:02d} logits": logits.clone()})
        _BUILD(topk, ids, logits, kept[2])
        return _UPLOAD(topk.buffers, self.C)

    def replay(self, tokens: List[int], check: bool = True) -> Dict[str, torch.Tensor]:
        self._reset()
        ttnn.synchronize_device(self.md)
        ms, seen = {"upload": 0.0, "device": 0.0, "routing": 0.0, "total": 0.0}, {} if check else None
        start = mark = time.perf_counter()

        def lap(phase: str) -> None:
            nonlocal mark
            now = time.perf_counter()
            ms[phase] += (now - mark) * 1e3
            mark = now

        self._write_uploads(tokens)
        lap("upload")
        last_h = logits = None
        for name, (kind, *rest) in zip(self.names, self.events, strict=True):
            self.sess.execute_trace(name, blocking=False)
            if kind == "route":
                topk, kept = rest
                ttnn.to_torch(_device_tensors(kept[1])[0])  # waits for the segment, so that `routing` is host time only
                lap("device")
                self._route(topk, kept, len(tokens), seen)
                lap("routing")
            elif len(rest) == 2:  # the last hidden state, which goes back up for the logits
                last_h = ttnn.to_torch(_device_tensors(rest[0])[0])[0, 0, :1].to(torch.bfloat16).reshape(1, 1, 1, 3072).contiguous()
                self._write(self.buffers[rest[1]], last_h)
                lap("device")
            else:
                logits = torch.cat([ttnn.to_torch(d)[0, 0, 0].float() for d in _device_tensors(rest[0])])
                int(logits.argmax())
                lap("device")
        ms["total"] = (time.perf_counter() - start) * 1e3
        self.phases.append(ms)
        return self._result(tokens, logits, last_h, seen) if check else {}


def differences(ref: Dict[str, torch.Tensor], got: Dict[str, torch.Tensor]) -> List[str]:
    same = lambda a, b: a.shape == b.shape and (torch.equal(a, b) if a.dtype == torch.int32 else bits_equal(a, b))
    return sorted(k for k in ref.keys() | got.keys() if k not in ref or k not in got or not same(ref[k], got[k]))


def pick_blocks(blocks: List[Any]) -> List[Any]:
    """Three consecutive MoE layers; the second one has a DSA mixer, the third one a GDP mixer."""
    moe = [i for i, blk in enumerate(blocks) if blk.ffn_type == "E"]
    for before, dsa, after in zip(moe, moe[1:], moe[2:]):
        if [blocks[i].mixer_type for i in (before, dsa, after)] == ["M", "*", "M"]:
            return blocks[before : after + 1]
    raise RuntimeError("no such blocks")


def l1_ballast(md, kib: int) -> Tuple[Optional[Any], int]:
    """Fill L1 up to `kib` per bank. Returns the tensor and the level."""
    banks = int(ttnn.device.get_memory_view(md, ttnn.BufferType.L1).num_banks)
    have = get_l1_allocated_per_bank(md, ttnn_mod=ttnn) // 1024
    tiles = max(0, kib - have) // 2
    out = ttnn.empty([1, 1, 32, tiles * banks * 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md,
                     memory_config=ttnn.L1_MEMORY_CONFIG) if tiles else None
    return out, get_l1_allocated_per_bank(md, ttnn_mod=ttnn) // 1024


def trace_mib(md) -> float:
    view = ttnn.device.get_memory_view(md, ttnn.BufferType.TRACE)
    return int(view.total_bytes_allocated_per_bank) * int(view.num_banks) / 2**20


def check(model, mtp, sess, runs: int) -> Dict[str, Any]:
    md, g = model.md, torch.Generator().manual_seed(11)
    prompt = lambda n: torch.randint(1000, 30000, (n,), generator=g).tolist()
    res: Dict[str, Any] = {"blocks": len(model.blocks), "sizes": {}}
    bare = Traced(model, mtp, sess, 64)
    probe = prompt(LENGTHS[64][0])
    bare.reference(probe)  # compiles
    low = bare.reference(probe)
    ballast, res["l1_kib_per_bank"] = l1_ballast(md, SERVER_L1_KIB)
    res["l1_level_changes_bits"] = differences(low, bare.reference(probe))[:4]
    sizes = {C: Traced(model, mtp, sess, C) for C in LENGTHS}
    prompts = {C: {n: prompt(n) for n in dict.fromkeys((captured, *lengths))} for C, (captured, lengths) in LENGTHS.items()}
    want: Dict[int, Dict[int, Dict[str, torch.Tensor]]] = {}

    def without_traces() -> None:
        """Every check that needs no trace, and the references of the replays: nothing may compile once traces are live."""
        for C, (captured, lengths) in LENGTHS.items():
            t, first = sizes[C], prompts[C][captured]
            row = res["sizes"][str(C)] = {"uploads": []}
            want[C] = {n: t.reference(tokens) for n, tokens in prompts[C].items()}
            # Below 32 tokens and without padding the production code takes other paths, with the same result.
            for n in [n for n in lengths if n > 32 and n % 32 and n != captured] + [captured]:
                for role, a in zip(t.roles, t.record(prompts[C][n])):
                    h = host_array(role, C, prompts[C][n])
                    if h is not None and not (h.dtype == a.dtype and torch.equal(h, a)):
                        row["uploads"].append(f"{n} tokens: {role}")
            row["repeat"] = differences(want[C][captured], t.reference(first))
            row["fixed"] = differences(want[C][captured], t.run(first, trace=False))
            t.untraced_ms(first)

    sess.compile_for_capture(without_traces)
    ok = True
    with corruptible_allocation_scope(md, ttnn):
        for C, (captured, lengths) in LENGTHS.items():
            t, row, first = sizes[C], res["sizes"][str(C)], prompts[C][captured]
            before = trace_mib(md)
            with no_new_programs(md, f"the capture of size {C}"):
                row["capture"] = differences(want[C][captured], t.run(first, trace=True))
            row["trace_mib_per_chip"] = round(trace_mib(md) - before, 1)
            row["traces"] = len(t.names)
            row["replay"], row["control_differs"] = {}, True
            for n in lengths:
                with no_new_programs(md, f"the replay of {n} tokens"):
                    got = t.replay(prompts[C][n])
                diff = differences(want[C][n], got)
                row["replay"][str(n)] = {"bit_equal": not diff, "differing": diff[:6]}
                row["control_differs"] &= "logits" in differences(want[C][captured], got) or n == captured
            bits = not any(row[k] for k in ("uploads", "repeat", "fixed", "capture")) and row["control_differs"] and all(
                r["bit_equal"] for r in row["replay"].values())
            t.phases.clear()
            untraced = []
            for _ in range(runs):  # in turn, so that a busy host disturbs both alike
                untraced.append(t.untraced_ms(first))
                t.replay(first, check=False)
            median = lambda xs: round(statistics.median(xs), 1)
            row["ms"] = {"tokens": captured, "untraced": median(untraced),
                         "traced": {k: median([p[k] for p in t.phases]) for k in t.phases[0]}}
            row["ms"]["saved"] = round(row["ms"]["untraced"] - row["ms"]["traced"]["total"], 1)
            row["bits"] = bits
            res["sizes"][str(C)] = row
            print(f"[traced-prefill] {len(model.blocks)} blocks, size {C}: {json.dumps(row)}", flush=True)
            for name in t.names if len(model.blocks) < 40 else ():
                sess.release_trace(name)
            ok &= bits
            if not bits:
                break
    if ballast is not None:
        ballast.deallocate(True)
    res["bits"] = ok
    return res


def decide(res: Dict[str, Any], budget: float, gain: float) -> Dict[str, Any]:
    full = res.get("all") or {"bits": False, "sizes": {}}
    out: Dict[str, Any] = {"bits": full["bits"] and res["three"]["bits"]}
    if out["bits"]:
        rows = full["sizes"]
        out["trace_mib_per_chip"] = round(sum(r["trace_mib_per_chip"] for r in rows.values()), 1)
        out["saved_ms"] = {str(r["ms"]["tokens"]): r["ms"]["saved"] for r in rows.values()}
        first = next(iter(rows.values()))["ms"]["saved"]
        out["expected_ttft_ms"] = round(TTFT_MS - first, 1)
        out["fits"], out["worth_it"] = out["trace_mib_per_chip"] <= budget, first >= gain
    out["GO"] = bool(out["bits"] and out["fits"] and out["worth_it"])
    return out


def main() -> int:
    global _UPLOAD
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--trace-mib", type=int, default=512, help="size of the trace region in this run")
    ap.add_argument("--trace-budget", type=float, default=150.0, help="what the server's region of 256 MiB has to spare")
    ap.add_argument("--gain", type=float, default=40.0)
    ap.add_argument("--out", default=str(ROOT / "raw" / "traced_prefill_decision.json"))
    ap.add_argument("--deadline", type=float, default=900.0)
    args = ap.parse_args()
    enable_fast_prefill()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    k1_cache = os.environ.get("NEMOCHONK_K1_CACHE")
    res: Dict[str, Any] = {"load_average": os.getloadavg()}
    with DeviceSession(trace_region_size=args.trace_mib * 2**20, deadline_s=args.deadline) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device, model_dir, cache_dir=os.environ.get("NEMOCHONK_STOCK_CACHE"), max_seq_len=4096, session=sess,
            use_k1=True, k1_cache_dir=k1_cache, bfp8_classes=set(DEFAULT_BFP8_CLASSES), moe_device_topk=True,
            q4_weights_path=next((c for c in DEFAULT_Q4_WEIGHTS_CANDIDATES if Path(c).is_file()), None),
        )
        mtp = MTPHeadTT(sess.mesh_device, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head,
                        max_seq_len=4096, k1_cache_dir=k1_cache, use_bfp8=True)
        _UPLOAD = type(model.moe_route_buffers).upload
        blocks = model.blocks
        for name, some in (("three", pick_blocks(blocks)), ("all", blocks)):
            model.blocks = some
            res[name] = check(model, mtp, sess, args.runs)
            path.write_text(json.dumps(res, indent=2))
            if not res[name]["bits"]:
                break
        model.blocks = blocks
        res["decision"] = decide(res, args.trace_budget, args.gain)
        path.write_text(json.dumps(res, indent=2))
        print(f"[traced-prefill] {'GO' if res['decision']['GO'] else 'NO-GO'}: {json.dumps(res['decision'])} -> {path}", flush=True)
    return 0 if res["decision"]["GO"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
