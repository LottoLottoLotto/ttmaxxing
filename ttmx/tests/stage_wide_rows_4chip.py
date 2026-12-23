#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage 4-chip check of the row split of the wide-residual streams (`TTMX_FUSED_WIDE_PREFILL=rows`).

Part 1, random streams, C = 128..4096: one sublayer's write, read + norm and gather with and without the split. All
chips must hold the same full rows with the same bits as the full-stream path. Reports ms per op, the cost per chunk
(72 writes, 100 read + norm) and from which C the split pays, to check `ROW_SPLIT_MIN_C`.

Part 2, the first 4 blocks of the real model (GDP, dense FFN, DSA and MoE, i.e. every kind of consumer): the real
`prefill_chunked` in modes 0, 1 and rows, with max_abs 0 required for logits, last hidden state, the MTP hand-over
and the first stream after every sublayer.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List
from unittest.mock import patch

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import ttmx.blocks.ops as ops  # noqa: E402
from ttmx.backend.ttnn.lifecycle import DeviceSession  # noqa: E402
from ttmx.core.chunk_plan import PREPARED_CHUNK_LADDER  # noqa: E402

DIM, EPS = 3072, 1e-5
MODES = ("0", "1", "rows")
FACTORS = ([0.8131, 0.2718, 0.0931], [1.9137, 0.7123, 0.0117], [0.9531, 0.9017, 0.9999])
SLICE_PATTERN = "M-M-M*E"  # shortest prefix of the model with every sublayer kind
READS_PER_CHUNK, WRITES_PER_CHUNK = 100, 72


def shards(t) -> List[torch.Tensor]:
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    ints = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[a.dtype]
    return torch.equal(a.contiguous().view(ints), b.contiguous().view(ints))


def run_ops(md, sess, C: int, reps: int) -> Dict[str, Any]:
    g = torch.Generator().manual_seed(C)
    rep = ops.rep_mapper(md)
    cfg = ops.make_compute_configs(md)["hifi4_fp32"]
    weight = ops.to_norm_weight_fp32(md, torch.rand(DIM, generator=g) + 0.5)

    def upload(scale: float):
        return ttnn.from_torch(torch.randn((1, 1, C, DIM), generator=g) * scale, device=md, dtype=ttnn.float32,
                               layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)

    emb, update = upload(1.0), upload(3.0)
    ms: Dict[str, Dict[str, List[float]]] = {}

    def timed(mode: str, name: str, fn: Callable):
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(md)
        ms.setdefault(mode, {}).setdefault(name, []).append((time.perf_counter() - t0) * 1000.0)
        return out

    read, write, ret = FACTORS
    got, programs = {}, None
    with patch.object(ops, "ROW_SPLIT_MIN_C", 128):
        for i in range(reps + 1):
            for mode in ("fused", "rows"):
                wide = ops.PrefillWide(md, C, mode)
                assert wide.split == (mode == "rows")
                streams = wide.start(ttnn.clone(emb))
                streams = timed(mode, "write", lambda: wide.write(streams, update, write, ret))
                x = timed(mode, "read", lambda: wide.read(streams, read))
                y = timed(mode, "norm", lambda: ttnn.rms_norm(x, epsilon=EPS, weight=weight, compute_kernel_config=cfg))
                z = timed(mode, "cast", lambda: ttnn.typecast(y, ttnn.bfloat16))
                x.deallocate(True)
                y.deallocate(True)
                z = timed(mode, "gather", lambda: wide.full_rows(z))
                if i == 0:
                    got[mode] = shards(z)
                z.deallocate(True)
                for s in streams:
                    s.deallocate(True)
            if i == 0:
                programs = int(md.num_program_cache_entries())
                ms.clear()
            sess.check_health(f"ops C={C} pass {i}")
    for t in (emb, update, weight):
        t.deallocate(True)
    ref = got["fused"][0]
    med = {m: {k: round(statistics.median(v), 3) for k, v in d.items()} for m, d in ms.items()}
    per_chunk = {m: round(READS_PER_CHUNK * (d["read"] + d["norm"] + d["cast"] + (d["gather"] if m == "rows" else 0.0))
                          + WRITES_PER_CHUNK * d["write"], 1) for m, d in med.items()}
    return {
        "bit_equal_all_chips": all(bits_equal(ref, s) for m in got for s in got[m]),
        "max_abs": max(float((ref.float() - s.float()).abs().max()) for m in got for s in got[m]),
        "ms_median": med,
        "ms_per_chunk": per_chunk,
        "program_cache": [programs, int(md.num_program_cache_entries())],
    }


def load_slice(md, sess, model_dir: Path, tmp: Path):
    """The first blocks of the real model: its files with a shortened layer pattern."""
    from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES
    from ttmx.models.nemochonk.model import NemoChonkModelTT

    params = json.loads((model_dir / "params.json").read_text())
    assert params["hybrid_layer_pattern"].startswith(SLICE_PATTERN)
    params["hybrid_layer_pattern"] = SLICE_PATTERN
    for f in model_dir.iterdir():
        if f.name != "params.json":
            (tmp / f.name).symlink_to(f)
    (tmp / "params.json").write_text(json.dumps(params))
    return NemoChonkModelTT(
        md, tmp, cache_dir=os.environ.get("NEMOCHONK_STOCK_CACHE"), max_seq_len=8448, session=sess, use_k1=True,
        k1_cache_dir=os.environ.get("NEMOCHONK_K1_CACHE"), bfp8_classes=set(DEFAULT_BFP8_CLASSES),
    )


def capture_prefill(model, sess, tokens: List[int], mode: str) -> Dict[str, torch.Tensor]:
    """Everything `prefill_chunked` hands to later code, plus the first stream after every sublayer."""
    from ttmx.models.nemochonk.prefill import prefill_chunked

    out: Dict[str, torch.Tensor] = {}
    chunk = [0]

    def hook(name, t, rows):
        chunk[0] += name == "embed"
        for c, s in enumerate(shards(t)):
            out[f"chunk{chunk[0]}.{name}.chip{c}"] = s[:, :, :rows]

    def mtp_prefill(toks, h_norm, pos, sync_paged):
        for c, s in enumerate(shards(h_norm)):
            out[f"mtp.pos{pos}.chip{c}"] = s[:, :, : len(toks)]

    states = model.init_states(max_seq_len=model.max_seq_len)
    try:
        with patch.dict("os.environ", {"TTMX_FUSED_WIDE_PREFILL": mode}):
            logits, last_h = prefill_chunked(
                model, tokens, states, chunk_size=4096, session=sess, aligned_wy_split=True,
                pad_to_prepared_ladder=True, return_last_h_norm=True, layer_hook=hook,
                mtp_head=SimpleNamespace(prefill_kv_chunk=mtp_prefill), mtp_next_tokens=tokens,
            )
        out["logits"], out["last_h"] = logits, last_h
        for mi, st in states.items():
            if hasattr(st, "S"):
                for c, s in enumerate(shards(st.S)):
                    out[f"gdp_state{mi}.chip{c}"] = s
    finally:
        model.free_states(states)
    return out


def run_slice(md, sess, model_dir: Path, lengths: List[int]) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    g = torch.Generator().manual_seed(5)
    with tempfile.TemporaryDirectory() as tmp:
        model = load_slice(md, sess, model_dir, Path(tmp))
        for n in lengths:
            tokens = torch.randint(100, 30000, (n,), generator=g).tolist()
            ref = capture_prefill(model, sess, tokens, MODES[0])
            for mode in MODES[1:]:
                got = capture_prefill(model, sess, tokens, mode)
                assert got.keys() == ref.keys()
                diffs = {k: float((ref[k].float() - got[k].float()).abs().max()) for k in ref
                         if not bits_equal(ref[k], got[k])}
                res[f"L{n}.{mode}"] = {
                    "compared": len(ref), "max_abs": max(diffs.values(), default=0.0),
                    "differing": dict(list(diffs.items())[:8]), "bit_equal": not diffs,
                }
                print(f"[wide-rows-4chip] slice L={n} mode={mode}: {res[f'L{n}.{mode}']}", flush=True)
                sess.check_health(f"slice L={n} {mode}")
        model.deallocate()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--lengths", type=int, nargs="+", default=[900, 4096, 4196],
                    help="slice prompts: 900 pads to a split 1024, 4196 adds a padded 128 chunk that is not split")
    ap.add_argument("--model-dir", default=os.environ.get(
        "NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    ap.add_argument("--skip-slice", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "raw" / "wide_rows_4chip.json"))
    ap.add_argument("--deadline", type=float, default=120.0)
    args = ap.parse_args()

    out: Dict[str, Any] = {"stage": "wide_rows_4chip", "row_split_min_c": ops.ROW_SPLIT_MIN_C, "ops": {}}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with DeviceSession(deadline_s=args.deadline) as sess:
        md = sess.mesh_device
        for C in sorted(c for c in PREPARED_CHUNK_LADDER if c >= 128):
            row = run_ops(md, sess, C, args.reps)
            out["ops"][str(C)] = row
            print(f"[wide-rows-4chip] C={C}: {json.dumps(row)}", flush=True)
        pays = [int(c) for c, r in out["ops"].items() if r["ms_per_chunk"]["rows"] < r["ms_per_chunk"]["fused"]]
        out["split_pays_at"] = pays
        ok = all(r["bit_equal_all_chips"] and r["program_cache"][0] == r["program_cache"][1]
                 for r in out["ops"].values())
        path.write_text(json.dumps(out, indent=2))
        if not args.skip_slice:
            out["slice"] = run_slice(md, sess, Path(args.model_dir), args.lengths)
            ok = ok and all(r["bit_equal"] for r in out["slice"].values())
    out["all_pass"] = ok
    path.write_text(json.dumps(out, indent=2))
    print(f"[wide-rows-4chip] split pays at C={pays}; all_pass={ok} -> {path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
