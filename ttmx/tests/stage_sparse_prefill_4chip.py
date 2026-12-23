#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check of sparse prefill (`TTMX_SPARSE_PREFILL`) on 4 chips, without a server.

1. The block copy kernel against the same copy on the host, for random lists of blocks.
2. Whole prompts with all fast prefill flags: scattered KV blocks must give the bits of contiguous ones, and after a
   first round no prompt may compile a program. Traces are live in a server when that happens.
3. For information: time, and logits against plain prefill. These may differ; the accuracy gates judge them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession  # noqa: E402
from ttmx.core.fast_prefill import FAST_PREFILL  # noqa: E402
from ttmx.kernels.kv_block_copy import copy_blocks  # noqa: E402
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES, DEFAULT_Q4_WEIGHTS_CANDIDATES  # noqa: E402
from ttmx.models.nemochonk.model import NemoChonkModelTT  # noqa: E402
from ttmx.tests.run_prefill_flag_gate import prefill  # noqa: E402
from ttmx.tests.stage_wide_rows_4chip import bits_equal  # noqa: E402


def check_copy(md) -> Dict[str, bool]:
    g = torch.Generator().manual_seed(0)
    rep = ttnn.ReplicateTensorToMesh(md)
    results = {}
    for width, dst_width, col, n in ((256, 512, 256, 64), (256, 512, 0, 3), (128, 128, 0, 500), (256, 256, 0, 64)):
        src = torch.randn((600, 1, 64, width), generator=g).to(torch.bfloat16)
        dst = torch.randn((1, 1, max(n, 64) * 64, dst_width), generator=g).to(torch.bfloat16)
        a, b = (ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in (src, dst))
        pairs = list(zip(torch.randperm(600, generator=g)[:n].tolist(), torch.randperm(max(n, 64), generator=g)[:n].tolist()))
        copy_blocks(a, b, pairs, dst_col=col)
        for s, d in pairs:
            dst[0, 0, d * 64 : (d + 1) * 64, col : col + width] = src[s, 0]
        results[f"{n} blocks of {width} into {dst_width}"] = all(
            torch.equal(ttnn.to_torch(t).view(torch.int16), dst.view(torch.int16)) for t in ttnn.get_device_tensors(b))
        a.deallocate(True); b.deallocate(True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=int, nargs="+", default=[4129, 8392, 13056, 32768])
    ap.add_argument("--deadline", type=float, default=900.0)
    ap.add_argument("--out", default=str(ROOT / "raw" / "sparse_prefill_4chip.json"))
    args = ap.parse_args()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(1)
    off = {name: "0" for name in FAST_PREFILL}
    res: Dict[str, Any] = {"flags": FAST_PREFILL, "lengths": {}}

    with DeviceSession(deadline_s=args.deadline) as sess:
        md = sess.mesh_device
        res["copy"] = check_copy(md)
        print(f"[sparse-prefill] copy: {json.dumps(res['copy'])}", flush=True)
        context = max(args.lengths) + 8192  # room for blocks that no prompt uses
        model = NemoChonkModelTT(
            md, Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")),
            cache_dir=os.environ.get("NEMOCHONK_STOCK_CACHE"), max_seq_len=context, session=sess,
            use_k1=True, k1_cache_dir=os.environ.get("NEMOCHONK_K1_CACHE"), bfp8_classes=set(DEFAULT_BFP8_CLASSES),
            q4_weights_path=next((c for c in DEFAULT_Q4_WEIGHTS_CANDIDATES if Path(c).is_file()), None),
        )
        init_states, blocks = model.init_states, context // 64

        def run(tokens: List[int], env: Dict[str, str], table: Optional[List[int]], capture: bool = True):
            def with_table(max_seq_len=None):
                states = init_states(max_seq_len=max_seq_len)
                for st in states.values():
                    if hasattr(st, "k_cache_paged"):
                        st.block_table = tuple(table) if table else None
                return states
            with patch.object(model, "init_states", with_table):
                return prefill(model, sess, tokens, env, capture)

        def scattered(n: int) -> List[int]:
            return (torch.randperm(blocks - 1, generator=g)[: (n + 63) // 64] + 1).tolist()

        prompts = {n: torch.randint(100, 30000, (n,), generator=g).tolist() for n in args.lengths}
        reference = {n: run(p, FAST_PREFILL, None)[1] for n, p in prompts.items()}  # compiles every program
        for n, p in prompts.items():
            before = md.num_program_cache_entries()
            differing: Dict[str, float] = {}
            for table in (scattered(n), scattered(n)):
                _, got = run(p, FAST_PREFILL, table)
                differing.update({k: float((reference[n][k].float() - got[k].float()).abs().max())
                                  for k in got if not bits_equal(reference[n][k], got[k])})
            new_programs = md.num_program_cache_entries() - before
            fast_ms = min(run(p, FAST_PREFILL, None, capture=False)[0] for _ in range(3))
            _, plain = run(p, off, None)
            plain_ms = min(run(p, off, None, capture=False)[0] for _ in range(2))
            a, b = reference[n]["logits"].float().flatten(), plain["logits"].float().flatten()
            res["lengths"][str(n)] = row = {
                "bit_equal_on_scattered_blocks": not differing, "differing": dict(list(differing.items())[:8]),
                "new_programs": new_programs, "ms": {"fast": round(fast_ms, 1), "plain": round(plain_ms, 1)},
                "against_plain": {"pcc": round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 6),
                                  "same_top1": bool(a.argmax() == b.argmax())},
            }
            path.write_text(json.dumps(res, indent=2))
            print(f"[sparse-prefill] {n} tokens: {json.dumps(row)}", flush=True)
        model.deallocate()
    res["all_pass"] = all(res["copy"].values()) and all(
        r["bit_equal_on_scattered_blocks"] and r["new_programs"] == 0 for r in res["lengths"].values())
    path.write_text(json.dumps(res, indent=2))
    print(f"[sparse-prefill] all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
