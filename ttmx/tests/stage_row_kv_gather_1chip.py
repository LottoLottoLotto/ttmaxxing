#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""The row-major KV pool on one chip, without the model: its gather and its copies against those of a pool of tiles.

    stage_row_kv_gather_1chip.py --selections raw/selections.pt --out raw/row_kv_gather.json

Both pools hold the same rows, of every 16-bit pattern: denormals, negative zeros, infinite values and every NaN too.

  first look  8 lanes, scattered rows: what the gather changes, counted by class of value, with examples before -> after, and
              whether today's gather itself leaves the bits that the host has put in
  copies      blocks and half blocks from tiles to rows and back, and the append of new rows, against the same on the host; and
              us per launch for the blocks of a chunk of 4,096 rows
  bits        every kind of selection in gather_cases.py, the rows that the model selected, and steps without a selection (up to
              2,048 tokens, and the draft head's window). K, V and mask must have the same bytes as after today's gather
  times       microseconds per gather in a trace, with the making of tiles, at 1, 2, 4 and 8 lanes

Rule: the bits are equal everywhere, and the gather takes less than half of today's time for 8 lanes at 30,016 tokens. Also
printed is what a step of the model gains or loses, 8 layers of it, against the limit of 0.3 ms at short contexts. A lone user up
to 2,048 tokens does not gather today but slices the pool twice, measured before at 13.7 us.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import ttnn  # noqa: E402

from ttmx.backend.ttnn.lifecycle import SingleDeviceSession  # noqa: E402
from ttmx.kernels.kv_block_copy import copy_blocks, copy_blocks_of  # noqa: E402
from ttmx.kernels.kv_row_append import append_kv_rows  # noqa: E402
from ttmx.kernels.row_kv_gather import gather_rows  # noqa: E402
from ttmx.kernels.sparse_kv_gather import run_sparse_kv_gather  # noqa: E402
from ttmx.tests.gather_cases import inputs, pool_rows, selections  # noqa: E402

K, WIDTH, BLOCKS, LAYERS = 2048, 256, 5828, 8
TODAY, ROWS, TWO_SLICES_US = "tiles", "rows", 13.7


def integers(t: torch.Tensor) -> torch.Tensor:
    """The bit patterns of a 16-bit tensor, as int32."""
    return t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def changes(before: torch.Tensor, after: torch.Tensor) -> Dict[str, Any]:
    """By class of value: how many there are, how many came out different, and examples."""
    size, sign = before & 0x7FFF, before >> 15
    classes = {
        "+0": (size == 0) & (sign == 0), "-0": (size == 0) & (sign == 1), "denormal": (size > 0) & (size < 0x80),
        "normal": (size >= 0x80) & (size < 0x7F80), "infinite": size == 0x7F80, "NaN": size > 0x7F80,
    }
    out: Dict[str, Any] = {"patterns": int(before.unique().numel())}
    for name, here in classes.items():
        wrong = here & (before != after)
        pairs = torch.stack([before[wrong], after[wrong]], 1)[:4].tolist()
        out[name] = {"values": int(here.sum()), "different": int(wrong.sum()), "before -> after": [f"{x:04x} -> {y:04x}" for x, y in pairs]}
    return out


class Pools:
    def __init__(self, sess: Any) -> None:
        self.sess, self.dev, g = sess, sess.device, torch.Generator().manual_seed(0)
        self.host: List[torch.Tensor] = []
        self.pools: Dict[Any, List[Any]] = {ttnn.TILE_LAYOUT: [], ttnn.ROW_MAJOR_LAYOUT: []}
        for _ in range(2):
            bits = torch.randint(-(1 << 15), 1 << 15, (BLOCKS * 64, WIDTH), dtype=torch.int32, generator=g).to(torch.int16)
            self.host.append(bits)
            for layout, pools in self.pools.items():
                pools.append(self.put(bits.view(torch.bfloat16).reshape(BLOCKS, 1, 64, WIDTH), ttnn.bfloat16, layout))

    def put(self, t: torch.Tensor, dtype: Any, layout: Any = None) -> Any:
        return ttnn.from_torch(t, dtype=dtype, layout=layout or ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def outputs(self, B: int) -> List[Any]:
        rows = torch.full((1, B, K, WIDTH), 0x4110, dtype=torch.int16).view(torch.bfloat16)
        return [self.put(rows, ttnn.bfloat16, ttnn.TILE_LAYOUT) for _ in range(2)] + [self.put(torch.full((1, B, 1, K), 5.0), ttnn.float32, ttnn.TILE_LAYOUT)]

    def lanes(self, chosen: Sequence[torch.Tensor], context: int, positions: Optional[List[int]] = None) -> List[Any]:
        """(list, count or position, block table) on the device; every lane has blocks of its own, anywhere."""
        used, B = min(-(-context // 64), BLOCKS // 8), len(positions or chosen)
        idx, count, tables = inputs(list(chosen) or [torch.arange(0)] * B, used, BLOCKS, K, torch.Generator().manual_seed(context))
        self.tables = tables
        full = torch.zeros((B, BLOCKS - 1), dtype=torch.int32)
        full[:, :used] = tables
        if positions is not None:
            count = torch.tensor([positions], dtype=torch.int32)
        return [self.put(idx, ttnn.uint32), self.put(count, ttnn.int32 if positions is not None else ttnn.uint32), self.put(full, ttnn.int32)]

    def run(self, way: str, lanes: List[Any], out: List[Any], B: int, **mode: bool) -> None:
        if way == TODAY:
            run_sparse_kv_gather(*self.pools[ttnn.TILE_LAYOUT], *lanes, *out, B=B, K=K, **mode)
        else:
            gather_rows(*self.pools[ttnn.ROW_MAJOR_LAYOUT], *lanes, *out, B=B, K=K, **mode)

    def result(self, way: str, lanes: List[Any], B: int, **mode: bool) -> List[torch.Tensor]:
        out = self.outputs(B)
        self.run(way, lanes, out, B, **mode)
        got = [ttnn.to_torch(t) for t in out]
        free(out)
        return [integers(got[0]), integers(got[1]), got[2].contiguous().view(torch.int32)]

    def microseconds(self, launch: Callable[[], None], launches: int = 20, runs: int = 20) -> float:
        launch()  # compiles
        ttnn.synchronize_device(self.dev)
        with self.sess.capture_trace("gather"):
            for _ in range(launches):
                launch()
        self.sess.execute_trace("gather", blocking=True)
        t0 = time.perf_counter()
        for _ in range(runs):
            self.sess.execute_trace("gather", blocking=True)
        us = (time.perf_counter() - t0) * 1e6 / runs / launches
        self.sess.release_trace("gather")
        return round(us, 1)


def free(tensors: Sequence[Any]) -> None:
    for t in tensors:
        t.deallocate(True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selections", required=True, help="raw/selections.pt of stage_record_selections_4chip.py")
    ap.add_argument("--out", default=str(ROOT / "raw" / "row_kv_gather.json"))
    args = ap.parse_args()
    recorded = torch.load(args.selections, weights_only=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"first look": {}, "copies": {}, "different": {}, "us": {}}

    def show(part: str, key: str, value: Any) -> None:
        res[part][key] = value
        path.write_text(json.dumps(res, indent=1))
        print(f"[row-kv-gather] {part}, {key}: {json.dumps(value)}", flush=True)

    with SingleDeviceSession(trace_region_size=32 * 2**20, deadline_s=900.0) as sess:
        p = Pools(sess)

        def cases() -> Iterator[Tuple[str, List[Any], int, Dict[str, bool]]]:
            for context in (2049, 2496, 30016):
                kinds = list(selections(K, context, torch.Generator().manual_seed(context)).items())
                for B in (1, 2, 4, 8):
                    for first in range(0, len(kinds) if B < 8 else 16, B if B > 1 else 3):
                        some = [kinds[(first + i) % len(kinds)] for i in range(B)]
                        yield f"{B} lanes, {context} tokens, {[name for name, _ in some]}", p.lanes([rows for _, rows in some], context), B, {}
            for name, layers in recorded.items():
                for i in (0, len(layers) - 1):
                    chosen = [rows.long() for rows in layers[i]]
                    yield f"selected by the model, {name}, layer {i}", p.lanes(chosen, int(name.split()[0]) + 64), len(chosen), {}
            for positions in ([-1, 0, 31, 32, 63, 64, 500, 2047], [2047], [100, -1], [1500, 700, 2047, 3], [9000, 2048]):
                for window in (False, True):
                    lanes = p.lanes([], max(positions) + 1, positions)
                    yield f"positions {positions}, window {window}", lanes, len(positions), {"direct_pos": True, "window": window}

        def first_look() -> bool:
            """Whether the gather from rows changes nothing."""
            chosen = [selections(K, 30016, torch.Generator().manual_seed(i))["scattered"] for i in range(8)]
            lanes = p.lanes(chosen, 30016)
            source = [pool_rows(rows, table) for rows, table in zip(chosen, p.tables)]
            put_in = torch.stack([torch.cat([integers(pool[rows]) for rows in source]) for pool in p.host])
            wrong = {}
            for way in (TODAY, ROWS):
                *kv, _ = p.result(way, lanes, 8)
                found = changes(put_in, torch.stack([t.reshape(-1, WIDTH) for t in kv]))
                show("first look", way, found)
                wrong[way] = sum(found[name]["different"] for name in found if name != "patterns")
            free(lanes)
            if wrong[TODAY]:
                raise RuntimeError("today's gather does not leave what the host has put in: the comparison means nothing")
            return not wrong[ROWS]

        def copies() -> bool:
            blocks, g = 64, torch.Generator().manual_seed(9)
            tiles, rows = (p.pools[layout][0] for layout in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT))
            host = integers(p.host[0]).reshape(BLOCKS, 64, WIDTH)
            fill = torch.full((1, 1, blocks * 64, WIDTH), 0x4110, dtype=torch.int16).view(torch.bfloat16)
            exact = True
            for name, src, layout in (("tiles to rows", tiles, ttnn.ROW_MAJOR_LAYOUT), ("rows to tiles", rows, ttnn.TILE_LAYOUT), ("rows to rows", rows, ttnn.ROW_MAJOR_LAYOUT),
                                      ("tiles to tiles", tiles, ttnn.TILE_LAYOUT)):
                pairs = list(zip(torch.randperm(BLOCKS, generator=g)[:blocks].tolist(), torch.randperm(blocks, generator=g).tolist()))
                for height in (64, 32):
                    dst, some = p.put(fill, ttnn.bfloat16, layout), pairs[: 64 if height == 64 else 40]
                    if height == 64:
                        copy_blocks(src, dst, some)
                    else:
                        copy_blocks_of([(src, dst, some)], rows=32)
                    want = integers(fill).reshape(-1, height, WIDTH)
                    want[[d for _, d in some]] = host.reshape(-1, height, WIDTH)[[s for s, _ in some]]
                    result = {"equal": torch.equal(integers(ttnn.to_torch(dst)).reshape(-1, height, WIDTH), want)}
                    if height == 64:
                        result["us"] = p.microseconds(lambda: copy_blocks(src, dst, some))
                    dst.deallocate(True)
                    exact &= result["equal"]
                    show("copies", f"{name}, {height} rows", result)
            new, positions = p.host[1][:8], torch.tensor([0, 63, 64, 700, 1023, 1024, -1, 3999], dtype=torch.int32)
            table = torch.stack([torch.randperm(blocks - 1, generator=g) + 1 for _ in range(8)]).to(torch.int32)
            inputs_ = [p.put(new.view(torch.bfloat16).reshape(1, 1, 8, WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT), p.put(positions, ttnn.int32), p.put(table, ttnn.int32)]
            for name, layout in (("append to rows", ttnn.ROW_MAJOR_LAYOUT), ("append to tiles", ttnn.TILE_LAYOUT)):
                dst = p.put(fill.reshape(blocks, 1, 64, WIDTH), ttnn.bfloat16, layout)
                append_kv_rows([(inputs_[0], dst)], inputs_[1], inputs_[2], rows=8)
                want = integers(fill).reshape(blocks, 64, WIDTH)
                for b, pos in enumerate(positions.tolist()):
                    if pos >= 0:
                        want[int(table[b, pos // 64]), pos % 64] = integers(new[b])
                result = {"equal": torch.equal(integers(ttnn.to_torch(dst)).reshape(want.shape), want), "us": p.microseconds(lambda: append_kv_rows([(inputs_[0], dst)], inputs_[1], inputs_[2], rows=8))}
                dst.deallocate(True)
                exact &= result["equal"]
                show("copies", name, result)
            free(inputs_)
            return exact

        def bits() -> bool:
            count = 0
            for name, lanes, B, mode in cases():
                pairs = zip(("K", "V", "mask"), p.result(TODAY, lanes, B, **mode), p.result(ROWS, lanes, B, **mode))
                parts = [part for part, a, b in pairs if not torch.equal(a, b)]
                if parts:
                    show("different", name, parts)
                free(lanes)
                count += 1
            print(f"[row-kv-gather] {len(res['different'])} of {count} cases differ", flush=True)
            return not res["different"]

        def times() -> None:
            def show_times(key: str, lanes: List[Any], B: int, **mode: bool) -> None:
                out = p.outputs(B)
                show("us", key, {way: p.microseconds(lambda: p.run(way, lanes, out, B, **mode)) for way in (TODAY, ROWS)})
                free([*lanes, *out])

            for context in (2496, 30016):
                eight = [rows.long() for rows in recorded[f"{context} tokens, 8 lanes"][-1]]
                for B in (1, 2, 4, 8):
                    show_times(f"{context} tokens, {B} lanes", p.lanes(eight[:B], context + 64), B)
            for position in (447, 2047):
                for B in (1, 2, 4, 8):
                    show_times(f"up to token {position}, {B} lanes", p.lanes([], position + 1, [position] * B), B, direct_pos=True)

        res["bits_equal"] = all([first_look(), copies(), bits()])
        times()

    decisive, saved = res["us"]["30016 tokens, 8 lanes"], {}
    for key, us in res["us"].items():
        today = TWO_SLICES_US if key.startswith("up to") and key.endswith(" 1 lanes") else us[TODAY]
        saved[key] = round((today - us[ROWS]) * LAYERS / 1000, 3)
    lost = round(max(0.0, -min(v for k, v in saved.items() if k.startswith("up to"))), 3)
    ratio = round(decisive[ROWS] / decisive[TODAY], 3)
    res.update({"ms saved per step": saved, "ratio": ratio, "short steps lose, ms": lost, "pass": res["bits_equal"] and ratio < 0.5 and lost <= 0.3})
    path.write_text(json.dumps(res, indent=1))
    print(f"[row-kv-gather] same bits {res['bits_equal']}, {ratio} of today's time (rule: below 0.5), short steps lose at most {lost} ms (limit 0.3), "
          f"8 lanes at 30,016 tokens save {saved['30016 tokens, 8 lanes']} ms per step: {'PASS' if res['pass'] else 'FAIL'} -> {path}", flush=True)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
