#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage 1-chip check of device-side router candidates and host routing for MoE prefill (`PrefillRouterTopk`).

For C = 64, 512, 4096 on real op shapes, compares against `sigmoid_bias_topk` on the full logits:
  - raw device top-10 set per row, with the rank 10/11 key margin of every differing row;
  - final ids (order included), weight bits, and the metadata read back from the fixed device buffers;
  - gathered logits bit-equal, device key error against `PrefillRouterTopk.KEY_ERR`, no program-cache growth;
  - one forced key tie, which must re-read a single tile row through a `ttnn.narrow` view;
  - timing: device ops, readback of ids + logits, host build (selection, weights, metadata), upload; versus today's
    full readback, host top-k, host metadata and three allocating uploads. `*_done` includes a device sync.

`--logits` takes a torch file with real router logits [N, 512] (rows repeat if N < C) and `--biases` the matching
[512] router biases; both default to random values of a similar range.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nemochonk_ref import sigmoid_bias_topk  # noqa: E402
from ttmx.backend.ttnn.lifecycle import SingleDeviceSession  # noqa: E402
from ttmx.blocks.moe import PrefillRouterTopk  # noqa: E402
from ttmx.models.nemochonk.chunks import CHUNKS  # noqa: E402
from ttmx.kernels.grouped_experts import (  # noqa: E402
    PrefillRouteBuffers,
    build_group_metadata_cpu,
    moe_meta_backend,
    warn_if_numpy_moe_meta,
)

E, K, SCALE = 512, 10, 3.16
CHUNKS = (64, 512, 4096)
MAX_LISTED_ROWS = 20


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def _to_device(dev, logits: torch.Tensor):
    return ttnn.from_torch(
        logits[None, None], device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _host(t) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])[0, 0]


def _device_key_error(router: PrefillRouterTopk, rl_tt, host_keys: torch.Tensor) -> float:
    """Largest |device key - host key| over all experts, from the op's debug output of its sort keys."""
    keys_tt = ttnn.empty(
        list(rl_tt.shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=rl_tt.device(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    w_tt, ids_tt = ttnn.experimental.deepseek_prefill.moe_grouped_topk(
        rl_tt, router.bias_tt[rl_tt.shape[2]], n_groups=1, summed_experts_per_group=1, topk_groups=1,
        n_activated_experts=router.buffers.candidates, score_func="sigmoid", biased_scores=keys_tt,
    )
    err = float((_host(keys_tt).float() - host_keys).abs().max())
    for t in (w_tt, ids_tt, keys_tt):
        t.deallocate(True)
    return err


def run_chunk(dev, router: PrefillRouterTopk, logits: torch.Tensor, biases: torch.Tensor, reps: int) -> Dict[str, Any]:
    C = logits.shape[0]
    keys = torch.sigmoid(logits) + biases
    ranked = torch.topk(keys, router.buffers.candidates, dim=-1).values
    margin_10_11 = ranked[:, K - 1] - ranked[:, K]
    ref_ids, ref_w = sigmoid_bias_topk(logits, biases, topk=K, routed_scale=SCALE)

    rl_tt = _to_device(dev, logits)
    for t in router.launch_candidates(rl_tt):  # compile
        t.deallocate(True)
    ttnn.synchronize_device(dev)
    programs = int(dev.num_program_cache_entries())

    new_steps = ("device_ops", "readback_ids_logits", "host_build", "upload_done")
    today_steps = ("full_readback", "host_topk", "host_metadata", "upload_today_done")
    ms: Dict[str, list] = {k: [] for k in (*new_steps, "upload_call", *today_steps)}
    rereads = router.reread_rows
    for _ in range(reps):
        t0 = time.perf_counter()
        ids_tt, lg_tt = router.launch_candidates(rl_tt)
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        cand_ids, cand_logits = _host(ids_tt), _host(lg_tt)
        t2 = time.perf_counter()
        G = router.build(cand_ids, cand_logits, rl_tt)
        t3 = time.perf_counter()
        meta_tt = router.buffers.upload(C)
        t4 = time.perf_counter()
        ttnn.synchronize_device(dev)
        t5 = time.perf_counter()
        full = _host(rl_tt).float()
        t6 = time.perf_counter()
        full_ids, full_w = sigmoid_bias_topk(full, biases, topk=K, routed_scale=SCALE)
        t7 = time.perf_counter()
        *today_meta, today_G = build_group_metadata_cpu(full_ids, full_w, E)
        t8 = time.perf_counter()
        today_tt = [
            ttnn.from_torch(t, device=dev, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
            for t in today_meta
        ]
        ttnn.synchronize_device(dev)
        t9 = time.perf_counter()
        for t in (ids_tt, lg_tt, *today_tt):
            t.deallocate(True)
        for name, a, b in (("device_ops", t0, t1), ("readback_ids_logits", t1, t2), ("host_build", t2, t3),
                           ("upload_call", t3, t4), ("upload_done", t3, t5), ("full_readback", t5, t6),
                           ("host_topk", t6, t7), ("host_metadata", t7, t8), ("upload_today_done", t8, t9)):
            ms[name].append((b - a) * 1000.0)
    ids, w = router.buffers.ids[:C].to(torch.int64), router.buffers.weights[:C]
    cand_ids = cand_ids.to(torch.int64)
    metadata_equal = G == today_G and all(
        torch.equal(_host(dev_t).to(torch.int64)[: ref.shape[2]], ref[0, 0].to(torch.int64) & 0xFFFFFFFF)
        for dev_t, ref in zip(meta_tt, today_meta)
    )
    programs_after = int(dev.num_program_cache_entries())

    dev_top10 = cand_ids[:, :K].sort(dim=-1).values
    differs = (dev_top10 != ref_ids.sort(dim=-1).values).any(dim=-1).nonzero().flatten()
    missing = ~(ref_ids.unsqueeze(-1) == cand_ids.unsqueeze(1)).any(dim=-1).all(dim=-1)
    med = {k: round(statistics.median(v), 3) for k, v in ms.items()}
    key_err = _device_key_error(router, rl_tt, keys)
    rl_tt.deallocate(True)
    row = {
        "device_top10_set_differs_rows": int(differs.numel()),
        "differing_rows": [
            {"row": r, "margin_rank10_11": float(margin_10_11[r])} for r in differs[:MAX_LISTED_ROWS].tolist()
        ],
        "differing_max_margin": float(margin_10_11[differs].max()) if differs.numel() else None,
        "true_top10_outside_candidates_rows": int(missing.sum()),
        "min_margin_rank10_32": float((ranked[:, K - 1] - ranked[:, -1]).min()),
        "reread_rows_per_pass": (router.reread_rows - rereads) / reps,
        "device_key_max_abs_err": key_err,
        "key_err_bound": router.KEY_ERR,
        "ms_median": med,
        "ms_min": {k: round(min(v), 3) for k, v in ms.items()},
        "ms_new_total": round(sum(med[k] for k in new_steps), 3),
        "ms_today_total": round(sum(med[k] for k in today_steps), 3),
        "ms_new_after_readback": round(med["host_build"] + med["upload_done"], 3),
        "groups": G,
        "program_cache": [programs, programs_after],
        "checks": {
            "full_readback_exact": _bits_equal(full, logits),
            "gathered_logits_exact": _bits_equal(cand_logits, logits.gather(1, cand_ids)),
            "final_ids_equal": torch.equal(ids, full_ids) and torch.equal(ids, ref_ids),
            "final_weights_bit_equal": _bits_equal(w, full_w) and _bits_equal(w, ref_w),
            "device_metadata_equal": metadata_equal,
            "device_key_err_within_bound": key_err <= router.KEY_ERR,
            "no_program_cache_growth": programs_after == programs,
        },
    }
    return row


def run_forced_tie(dev, router: PrefillRouterTopk, logits: torch.Tensor, biases: torch.Tensor) -> Dict[str, Any]:
    """Tie ranks 9 and 10 of one row: the host must re-read that row's tile row and still match torch.topk."""
    C = logits.shape[0]
    r = C // 2 + 7
    keys = torch.sigmoid(logits[r]) + biases
    logits = logits.clone()
    a, b = torch.topk(keys, K).indices[-2:].tolist()
    biases = biases.clone()
    biases[b] = biases[a]
    logits[r, b] = logits[r, a]
    tie_router = PrefillRouterTopk(dev, biases, K, SCALE, router.buffers)
    rl_tt = _to_device(dev, logits)
    tie_router.build(*tie_router.read_candidates(rl_tt, C), rl_tt)
    ids, w = router.buffers.ids[:C].to(torch.int64), router.buffers.weights[:C]
    ref_ids, ref_w = sigmoid_bias_topk(logits, biases, topk=K, routed_scale=SCALE)
    rl_tt.deallocate(True)
    tie_router.deallocate()
    return {
        "row": r,
        "reread_rows": tie_router.reread_rows,
        "checks": {
            "tie_reread": tie_router.reread_rows >= 1,
            "final_ids_equal": torch.equal(ids, ref_ids),
            "final_weights_bit_equal": _bits_equal(w, ref_w),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", default="", help="torch file with router logits [N, 512]")
    ap.add_argument("--biases", default="", help="torch file with router biases [512]")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "raw" / "moe_device_topk_1chip.json"))
    ap.add_argument("--deadline", type=float, default=120.0)
    args = ap.parse_args()

    g = torch.Generator().manual_seed(42)
    if args.logits:
        src = torch.load(args.logits, map_location="cpu", weights_only=True).float()
        if src.ndim != 2 or src.shape[1] != E:
            raise SystemExit(f"--logits must hold a tensor [N, {E}], got {tuple(src.shape)}")
    else:
        src = torch.randn((max(CHUNKS), E), generator=g) * 1.5 - 2.5
    if args.biases:
        biases = torch.load(args.biases, map_location="cpu", weights_only=True).float().reshape(E)
    else:
        biases = torch.randn(E, generator=g) * 0.06

    out: Dict[str, Any] = {
        "stage": "moe_device_topk_1chip", "logits": args.logits or "random", "biases": args.biases or "random",
        "logit_rows": src.shape[0], "torch_threads": torch.get_num_threads(), "load_average": os.getloadavg(),
        "metadata_backend": moe_meta_backend(), "chunks": {},
    }
    warn_if_numpy_moe_meta()
    with SingleDeviceSession(device_id=0, deadline_s=args.deadline) as sess:
        dev = sess.device
        buffers = PrefillRouteBuffers(dev, E, K, chunk_sizes=CHUNKS.sizes)
        router = PrefillRouterTopk(dev, biases, K, SCALE, buffers)
        for C in CHUNKS:
            sess.check_health(f"C={C}")
            logits = src.repeat(-(-C // src.shape[0]), 1)[:C].contiguous()
            row = run_chunk(dev, router, logits, biases, args.reps)
            sess.check_health(f"C={C} forced tie")
            row["forced_tie"] = run_forced_tie(dev, router, logits, biases)
            row["pass"] = all(row["checks"].values()) and all(row["forced_tie"]["checks"].values())
            out["chunks"][str(C)] = row
            print(f"[moe-topk-1chip] C={C}: {json.dumps(row)}", flush=True)
        router.deallocate()
        buffers.deallocate()

    out["all_pass"] = all(r["pass"] for r in out["chunks"].values())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"[moe-topk-1chip] all_pass={out['all_pass']} -> {args.out}", flush=True)
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
