#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Trial: does the traced prefill get faster when its intermediate tensors lie in L1 instead of DRAM?

    stage_l1_prefill_4chip.py --out raw/l1_prefill.json

Captures the traces of 64 rows several times: as they are, and with the results of the standard ops in L1 inside the recurrent
layers, the attention layers, the shared expert, or all of them. Each variant must give the same bits; `rms_norm`, for one,
chooses another kernel when little L1 is free. `ms` is a whole prefill with the host's work, `device_ms` the sum of the traces
run one by one. Ops of our own keep what they are given; those whose kernels only read DRAM stop the variant with an error.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Sequence
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import ttnn  # noqa: E402

from ttmx.backend.ttnn.lifecycle import DeviceSession  # noqa: E402
from ttmx.blocks.gdp import GDPLayerTT  # noqa: E402
from ttmx.blocks.mtp import MTPHeadTT  # noqa: E402
from ttmx.core.fast_prefill import enable_fast_prefill  # noqa: E402
from ttmx.models.nemochonk import traced_prefill as tp  # noqa: E402
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES, DEFAULT_Q4_WEIGHTS_CANDIDATES  # noqa: E402
from ttmx.models.nemochonk.model import NemoChonkModelTT  # noqa: E402
from ttmx.tests import stage_traced_prefill_4chip as lone  # noqa: E402

OPS = ("linear", "matmul", "add", "mul", "typecast", "slice", "concat", "permute", "transpose", "sigmoid", "softplus", "rms_norm", "empty")
HEAD_OPS = ("nlp_create_qkv_heads", "nlp_concat_heads")
DRAM_ONLY = ("nemochonk_expert_batches", "nemochonk_experts_kernel", "nemochonk_grouped_combine", "nemochonk_grouped_experts_kernel")
PARTS: Dict[str, Any] = {
    "recurrent": (GDPLayerTT, "forward_k2_k3_inplace"), "attention": (tp, "_dsa_chunk_prefill"), "shared expert": (tp, "moe_shared_expert"),
}
VARIANTS = {"DRAM": (), "recurrent": ("recurrent",), "attention": ("attention",), "shared expert": ("shared expert",), "all three": tuple(PARTS)}


@contextlib.contextmanager
def results_in_l1(parts: Sequence[str]) -> Iterator[Dict[str, int]]:
    """Inside the given parts, the standard ops put their results into L1 instead of DRAM."""
    inside, used = [0], {}

    def to_l1(name: str, real: Callable) -> Callable:
        def call(*a, **kw):
            if inside[0] and kw.get("memory_config") in (None, ttnn.DRAM_MEMORY_CONFIG) and "output_tensor" not in kw:
                kw["memory_config"] = ttnn.L1_MEMORY_CONFIG
                used[name] = used.get(name, 0) + 1
            return real(*a, **kw)
        return call

    def part(real: Callable) -> Callable:
        def call(*a, **kw):
            inside[0] += 1
            try:
                return real(*a, **kw)
            finally:
                inside[0] -= 1
        return call

    launch = ttnn.generic_op

    def generic_op(tensors, program):
        if any(str(k.kernel_source).rsplit("/", 1)[-1].startswith(DRAM_ONLY) for k in program.kernels):
            if any(t.memory_config().buffer_type == ttnn.BufferType.L1 for t in tensors):
                raise RuntimeError("a kernel that only knows DRAM got a tensor in L1")
        return launch(tensors, program)

    with contextlib.ExitStack() as stack:
        if parts:
            for name in OPS:
                stack.enter_context(patch.object(ttnn, name, to_l1(name, getattr(ttnn, name))))
            for name in HEAD_OPS:
                stack.enter_context(patch.object(ttnn.experimental, name, to_l1(name, getattr(ttnn.experimental, name))))
            stack.enter_context(patch.object(ttnn, "generic_op", generic_op))
            for key in parts:
                owner, name = PARTS[key]
                stack.enter_context(patch.object(owner, name, part(getattr(owner, name))))
        yield used


def make_runner(model: Any, mtp: Any, sess: Any) -> Any:
    """What `TracedPrefill` needs of the lone runner."""
    gdp = [blk.mixer_idx for blk in model.blocks if blk.mixer_type == "M"]
    dsa = [blk.mixer_idx for blk in model.blocks if blk.mixer_type != "M"]
    states = {mi: model.mixers[mi].init_state(include_legacy_conv=False) for mi in gdp}
    states.update({mi: model.mixers[mi].init_state(max_seq_len=4096) for mi in dsa})
    first = states[gdp[0]]
    return SimpleNamespace(model=model, mtp=mtp, sess=sess, rep=ttnn.ReplicateTensorToMesh(model.md), states=states, gdp_ids=gdp, dsa_ids=dsa,
                           _z0_S_dev=ttnn.clone(first.S), _z0_cp_dev=ttnn.clone(first.conv_packed))


def measure(runner: Any, parts: Sequence[str], lengths: Sequence[int], runs: int) -> Dict[str, Any]:
    """Bits by length, and times. Leaves no trace and no tensor behind."""
    sess, md = runner.sess, runner.model.md
    traced = tp.TracedPrefill(runner)
    names: List[str] = []
    try:
        with results_in_l1(parts) as used:
            traced.run_graphs()
            programs = md.num_program_cache_entries()
            for name, graph in traced.traces():
                if name.startswith("prefill_c64"):
                    with sess.capture_trace(name):
                        graph()
                    names.append(name)
            if md.num_program_cache_entries() != programs:
                raise RuntimeError("a capture compiled programs")
        traced.live = True
        bits, ms, device = {}, [], []
        text = lambda n: [1000 + (n * 7919 + i * 104729) % 90000 for i in range(n)]
        for n in lengths:
            logits = traced.prefill(text(n), range(4))
            bits[n] = [logits.clone(), traced.read_last_h().clone()] + [t for mi in runner.gdp_ids for t in lone_chips(runner.states[mi].S)]
        for _ in range(runs):
            t0 = time.perf_counter()
            traced.prefill(text(43), range(4))
            ms.append((time.perf_counter() - t0) * 1e3)
        for _ in range(runs):
            spent = 0.0
            for i, name in enumerate(traced._names(64)):
                ttnn.synchronize_device(md)
                t0 = time.perf_counter()
                sess.execute_trace(name, blocking=True)
                spent += (time.perf_counter() - t0) * 1e3
                if i % 2 == 1:
                    traced._route(traced.moe_layers[i // 2], 64, 43, tp.read_candidates(md, traced.out[64]))
            device.append(spent)
        return {"bits": bits, "ms": round(statistics.median(ms), 2), "device_ms": round(statistics.median(device), 2), "ops_in_l1": dict(used)}
    finally:
        for name in names:
            sess.release_trace(name)
        traced.deallocate()


def lone_chips(t: Any) -> List[torch.Tensor]:
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=int, nargs="+", default=[17, 31, 32, 33, 43, 63, 64])
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--deadline", type=float, default=900.0)
    ap.add_argument("--out", default=str(ROOT / "raw" / "l1_prefill.json"))
    args = ap.parse_args()
    enable_fast_prefill()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"load_average": os.getloadavg()}
    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    k1_cache = os.environ.get("NEMOCHONK_K1_CACHE")
    good = True
    with DeviceSession(trace_region_size=256 * 2**20, deadline_s=args.deadline) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device, model_dir, cache_dir=os.environ.get("NEMOCHONK_STOCK_CACHE"), max_seq_len=4096, session=sess,
            use_k1=True, k1_cache_dir=k1_cache, bfp8_classes=set(DEFAULT_BFP8_CLASSES), moe_device_topk=True,
            q4_weights_path=next((c for c in DEFAULT_Q4_WEIGHTS_CANDIDATES if Path(c).is_file()), None))
        mtp = MTPHeadTT(sess.mesh_device, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head,
                        max_seq_len=4096, k1_cache_dir=k1_cache, use_bfp8=True)
        ballast, res["l1_kib_per_bank"] = lone.l1_ballast(sess.mesh_device, lone.SERVER_L1_KIB)  # as in the server
        runner, want = make_runner(model, mtp, sess), None
        for name, parts in VARIANTS.items():
            try:
                got = measure(runner, parts, args.lengths, args.runs)
            except Exception as exc:
                res[name] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
                good = False
                if not parts:
                    raise
            else:
                bits = got.pop("bits")
                want = want or bits
                got["different"] = {n: sum(not torch.equal(a.contiguous().view(torch.int8), b.contiguous().view(torch.int8))
                                           for a, b in zip(want[n], bits[n], strict=True)) for n in bits}
                got["bits"] = "equal" if not any(got["different"].values()) else "DIFFERENT"
                good &= got["bits"] == "equal"
                res[name] = got
            path.write_text(json.dumps(res, indent=2))
            print(f"[l1-prefill] {name}: {json.dumps(res[name])}", flush=True)
        del ballast
    print(f"[l1-prefill] {'all variants gave equal bits' if good else 'some variants failed or differ'} -> {path}", flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
