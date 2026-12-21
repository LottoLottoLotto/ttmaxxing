#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""S2 1-chip 250K benchmark & exactness check for 110-core nemochonk_dsa_topk_mask.cpp."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import torch
import ttnn

from ttmx.kernels.dsa_topk_mask import run_dsa_topk_mask


def _alarm(s, f):
    raise TimeoutError("45s S2 deadline exceeded")


def main() -> int:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(45)
    dev = ttnn.open_device(device_id=0)
    try:
        torch.manual_seed(42)
        C, pos1, pos0, K = 512, 253952, 249856, 2048
        sc_pt = torch.randn(1, 1, C, pos1, dtype=torch.bfloat16)
        sc_tt = ttnn.from_torch(sc_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        m_tt = ttnn.from_torch(torch.zeros((1, 1, C, pos1), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        run_dsa_topk_mask(sc_tt, m_tt, pos0=pos0, K=K)
        ttnn.synchronize_device(dev)

        t0 = time.perf_counter()
        for _ in range(5):
            run_dsa_topk_mask(sc_tt, m_tt, pos0=pos0, K=K)
        ttnn.synchronize_device(dev)
        ms_sub = (time.perf_counter() - t0) * 1000.0 / 5.0

        m_h = ttnn.to_torch(m_tt)[0, 0]
        counts = (m_h == 0).sum(dim=-1)
        ok = bool((counts == K).all().item())
        res = {
            "C": C, "pos1": pos1,
            "ms_qsub512": round(ms_sub, 2),
            "ms_c4096_1layer": round(ms_sub * 8.0, 2),
            "ms_c4096_8layers": round(ms_sub * 64.0, 2),
            "old_c4096_1layer_ms": 2047.4,
            "speedup_x": round(2047.4 / (ms_sub * 8.0), 2),
            "all_rows_exact_2048": ok,
            "pass": ok,
        }
        Path("/home/ttuser/work/nemochonk/raw/topk_110c_s2_250k.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2), flush=True)
        return 0 if ok else 1
    finally:
        ttnn.close_device(dev)
        signal.alarm(0)


if __name__ == "__main__":
    raise SystemExit(main())
