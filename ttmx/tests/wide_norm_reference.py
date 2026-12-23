# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""What `NemoChonkWideRMSNorm` must compute, bit for bit, in FP32 steps that each round to nearest even.

The order of the additions is part of the definition: every decode path uses it, and so did the soft-float kernels before.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch


def wide_norm(
    data: Dict[str, torch.Tensor], cores: int, r0: Sequence[float], r1: Optional[Sequence[float]] = None,
    write: Optional[Tuple[Sequence[float], Sequence[float]]] = None, eps: float = 1e-5,
) -> Dict[str, torch.Tensor]:
    """`data`: s0, s1, s2, w0 and, if used, delta and w1, all [rows, dim] FP32 (weights: [1, dim]). `write` is (ws, rets).

    Returns the streams after the launch, and out0 (and out1 with `r1`).
    """
    f32 = lambda x: torch.tensor(x, dtype=torch.float32)
    streams = [data[n] for n in ("s0", "s1", "s2")]
    if write is not None:
        streams = [s * f32(ret) + data["delta"] * f32(w) for s, w, ret in zip(streams, *write)]
    out = dict(zip(("s0", "s1", "s2"), streams))
    rows, dim = streams[0].shape
    for name, weight, facs in (("out0", "w0", r0), ("out1", "w1", r1)):
        if facs is None:
            continue
        x = streams[0] * f32(facs[0]) + streams[1] * f32(facs[1])
        x = x + streams[2] * f32(facs[2])
        squares = (x * x).reshape(rows, cores, -1, 32)  # each core has whole tiles of 32 columns
        tile_sum = squares[:, :, 0]
        for t in range(1, squares.shape[2]):
            tile_sum = tile_sum + squares[:, :, t]
        core_sum = torch.zeros(rows, cores)
        for c in range(16):  # both faces of a column first
            core_sum = core_sum + (tile_sum[:, :, c] + tile_sum[:, :, 16 + c])
        total = torch.zeros(rows)
        for c in range(cores):
            total = total + core_sum[:, c]
        # numpy, because `torch.sqrt` on the CPU is one bit off for some values
        root = torch.from_numpy(np.sqrt((total * f32(1.0 / dim) + f32(eps)).numpy()))
        inverse = f32(1.0) / root
        out[name] = x * inverse[:, None] * data[weight][:1]
    return out
