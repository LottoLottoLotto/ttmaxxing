#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""nemochonk_row_kv_gather.cpp on the host: from a row-major pool it leaves every byte that today's gather leaves from tiles.

Both kernels run in the simulator with the same rows, lists and tables. The compute step between reader and writer, a tilize, is
done here; whether the hardware's is as exact is a question for a card (stage_row_kv_gather_1chip.py)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, List, Sequence, Tuple

from ttmx.tests.test_batched_drafts_cpu import compile_kernel, run_kernel, tiles  # installs the ttnn stub

import torch

from ttmx.tests.gather_cases import inputs, selections

KERNELS = Path(__file__).resolve().parents[1] / "kernels" / "src"
SOURCE, TODAY = ((KERNELS / name).read_text() for name in ("nemochonk_row_kv_gather.cpp", "nemochonk_sparse_kv_gather.cpp"))
WIDTH, UNIT = 256, 32768  # bytes of 32 rows of K and V
# The buffers between the RISCs are tensor 8: the rows as the reader hands them over, or the tiles that the writer gets.
READER = f'''#define COMPILE_FOR_NCRISC
inline uint32_t pushed;
inline void cb_push_back(uint32_t cb, uint32_t pages) {{
    if (cb != 0 || pages != 16) sim::fail("not a unit", cb, pages);
    std::memcpy(sim::tensors[8].data() + (get_arg_val<uint32_t>(8) + pushed) * {UNIT}ul,
                reinterpret_cast<void*>(uintptr_t(sim::cb_base[0] + pushed % 3 * {UNIT})), {UNIT});
    if (++pushed == get_arg_val<uint32_t>(9) - get_arg_val<uint32_t>(8)) pushed = 0;
}}'''
WRITER = f'''#define COMPILE_FOR_BRISC
inline uint32_t popped;
inline uint32_t get_read_ptr(uint32_t cb) {{ return sim::cb_base[cb] + popped % 2 * {UNIT}; }}
inline void cb_wait_front(uint32_t cb, uint32_t) {{
    std::memcpy(reinterpret_cast<void*>(uintptr_t(get_read_ptr(cb))), sim::tensors[8].data() + (get_arg_val<uint32_t>(8) + popped) * {UNIT}ul, {UNIT});
}}
inline void cb_pop_front(uint32_t cb, uint32_t) {{
    std::memset(reinterpret_cast<void*>(uintptr_t(get_read_ptr(cb))), 0x5A, {UNIT});
    if (++popped == get_arg_val<uint32_t>(9) - get_arg_val<uint32_t>(8)) popped = 0;
}}'''


def shares(units: int, cores: int) -> List[Tuple[int, int]]:
    base, extra, at, out = *divmod(units, cores), 0, []
    for core in range(cores):
        n = base + (core < extra)
        out.append((at, at + n))
        at += n
    return out


def compare(source: str, K: int, lanes: Sequence[Any], cores: int, *, stride: int, direct: bool = False, window: bool = False) -> str:
    """What differs. `lanes`: the selected rows of each lane, or with `direct` its position."""
    g = torch.Generator().manual_seed(2)
    B, blocks = len(lanes), 3 * stride
    idx, count, tables = inputs([torch.arange(0)] * B if direct else list(lanes), stride, blocks, K, g)
    if direct:
        count = torch.tensor([list(lanes)], dtype=torch.int32)
    pad = lambda t: torch.nn.functional.pad(t, (0, -t.shape[-1] % 16))
    pool = [torch.randn((blocks * 64, WIDTH), generator=g).to(torch.bfloat16) for _ in range(2)]
    fresh = lambda: [tiles(torch.full((B * K, WIDTH), 9.0, dtype=torch.bfloat16)), tiles(torch.full((B * K, WIDTH), 9.0, dtype=torch.bfloat16)),
                     tiles(torch.full((B * 32, K), 5.0))]
    lists = [pad(idx), pad(count), pad(tables)]
    units, table = B * K // 32, (stride * 4 + 63) // 64 * 64
    calls = [[*range(8), a, b, K // 32] for a, b in shares(units, min(cores, units)) if a < b]
    with tempfile.TemporaryDirectory() as tmp:
        want = [tiles(pool[0]), tiles(pool[1]), *lists, *fresh()]
        for core, sizes in (("BRISC", {0: 16384, 2: 4096, 3: K * 4, 4: table, 5: 64, 6: 2048}), ("NCRISC", {1: 16384, 7: K * 4, 8: table, 9: 64, 10: 2048})):
            exe = compile_kernel(Path(tmp), "today", TODAY, 8, [K, blocks, stride, *[1] * 8, int(direct), B, int(window)], sizes, f"#define COMPILE_FOR_{core}")
            want = run_kernel(exe, want, calls)
        args = [K, blocks, stride, B, int(direct), int(window)]
        rows = torch.zeros((units * 32, 2 * WIDTH), dtype=torch.bfloat16)
        got = [pool[0], pool[1], *lists, *fresh(), rows]
        got = run_kernel(compile_kernel(Path(tmp), "reader", source, 9, args, {0: 3 * UNIT, 2: K * 4, 3: table, 4: 64}, READER), got, calls)
        got[8] = tiles(got[8])
        got = run_kernel(compile_kernel(Path(tmp), "writer", source, 9, args, {1: 2 * UNIT, 5: 4096, 6: 64}, WRITER), got, calls)
    same = lambda a, b: torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    return " ".join(name for name, a, b in zip(("k", "v", "mask"), want[5:8], got[5:8]) if not same(a, b))


def test_the_bytes_of_today() -> None:
    for K, context, cores in ((256, 300, 1), (256, 5000, 11), (512, 513, 110), (2048, 2496, 110), (2048, 40000, 110)):
        found = list(selections(K, context, torch.Generator().manual_seed(K + context)).values())
        for first in range(0, len(found), 8):
            wrong = compare(SOURCE, K, found[first : first + 8], cores, stride=(context + 63) // 64 + 3)
            assert not wrong, (K, context, first, wrong)
    for positions in ([-1, 0, 31, 32, 63, 64, 500, 511], [2047], [600, 5000]):  # without a list: the lane's first rows
        for window in (False, True):
            wrong = compare(SOURCE, 512, positions, 7, stride=90, direct=True, window=window)
            assert not wrong, (positions, window, wrong)


def test_mistakes_are_noticed() -> None:
    found = selections(256, 5000, torch.Generator().manual_seed(5))
    chosen = [found[k] for k in ("all but one", "one row", "scattered", "33 rows", "31 rows", "odd rows", "nothing", "in runs")]
    for old, new in (
            ("(u - begin) % kRoom", "0"), ("+ j0 * 4, list_at + j0 * 4", ", list_at + j0 * 4"), ("(high * 4 + 4 + 63)", "(high * 4)"),
            ("e < low", "false"), ("block * 64 + (pos & 63)", "block * 64 + (pos & 31)"), ("rest[i] = 0", "(void)rest[i]"),
            ("get_noc_addr(page, values)", "get_noc_addr(page, keys)"), ("(8 + t) * kTile", "t * kTile"), ("c < valid", "c <= valid"),
            ("        noc_async_writes_flushed();", "        "), ("kind != built || kind == 2", "kind != built")):
        assert SOURCE.count(old) == 1, old
        try:
            if compare(SOURCE.replace(old, new), 256, chosen, 6, stride=82):
                continue
        except AssertionError:  # the simulator has stopped it
            continue
        raise RuntimeError(f"not noticed: {old!r} -> {new!r}")


def main() -> int:
    for test in (test_the_bytes_of_today, test_mistakes_are_noticed):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
