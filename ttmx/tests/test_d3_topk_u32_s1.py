#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""S1 1-chip 30s staged test for uint32 histogram fix in nemochonk_dsa_topk_mask at pos1=131,072."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import torch
import ttnn

from ttmx.kernels.dsa_topk_mask import run_dsa_topk_mask


def _alarm(s, f):
    raise TimeoutError("30s S1 deadline exceeded")


def main() -> int:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(30)
    t0 = time.perf_counter()
    dev = ttnn.open_device(device_id=0)
    try:
        # 32 query rows x 131,072 keys, with >80,000 exact zeros (would overflow uint16!)
        C, S, pos0, K = 32, 131072, 131072 - 32, 2048
        torch.manual_seed(77)
        sc = torch.zeros((1, 1, C, S), dtype=torch.bfloat16)
        # Put 1000 positive scores and 80,000 zeros and the rest negative -> top-2048 spans into the 0.0 bucket!
        sc[:, :, :, :1000] = torch.rand((1, 1, C, 1000), dtype=torch.bfloat16) * 2.0 + 0.1
        sc[:, :, :, 81000:] = -torch.rand((1, 1, C, S - 81000), dtype=torch.bfloat16) - 0.1

        sc_tt = ttnn.from_torch(sc, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        mask_tt = ttnn.empty([1, 1, C, S], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        run_dsa_topk_mask(sc_tt, mask_tt, pos0=pos0, K=K)
        ttnn.synchronize_device(dev)
        got = ttnn.to_torch(mask_tt)[0, 0]  # [C, S]

        # Verify every row selects EXACTLY K=2048 causal positions and ALL 1000 positive positions!
        counts = (got == 0.0).sum(dim=-1).tolist()
        pos_hits = (got[:, :1000] == 0.0).sum(dim=-1).tolist()
        neg_hits = (got[:, 81000:] == 0.0).sum(dim=-1).tolist()
        ok = all(c == K for c in counts) and all(p == 1000 for p in pos_hits) and all(n == 0 for n in neg_hits)
        res = {
            "stage": "S1_1chip_topk_u32_131k",
            "C": C, "S": S, "K": K,
            "min_selected": min(counts), "max_selected": max(counts),
            "min_pos_hits": min(pos_hits), "max_neg_hits": max(neg_hits),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "pass": ok,
        }
        Path("/home/ttuser/work/nemochonk/raw/d3_topk_u32_s1.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2), flush=True)
        return 0 if ok else 1
    finally:
        ttnn.close_device(dev)
        signal.alarm(0)


if __name__ == "__main__":
    raise SystemExit(main())
