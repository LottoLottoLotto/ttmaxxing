#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the grouped prefill (`TTMX_GROUP_PREFILL`): several short prompts in one pass, each as if alone.

  host inputs      every place has the arrays of its prompt alone
  routing          every token has the experts and weights it has alone, and the metadata names its row of the chunk
  results          KV rows, recurrent states, first tokens and draft rows go to the right user
  engine           who is taken together, in which order, and that a failed or cancelled request does not disturb the others
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.tests import test_traced_prefill_cpu as traced  # noqa: E402  (installs the ttnn stub)
from ttmx.tests import test_moe_device_topk_cpu as routing  # noqa: E402

import torch  # noqa: E402

import ttmx.kernels.kv_block_copy as bc  # noqa: E402
import ttmx.kernels.pool_slot_op as slot_op  # noqa: E402
from ttmx.api.server import InProcessEngine  # noqa: E402
from ttmx.backend.fake.adapter import FakeModelAdapter  # noqa: E402
from ttmx.core.interfaces import GroupPrompt, SamplingConfig  # noqa: E402
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner  # noqa: E402
from ttmx.models.nemochonk.group_prefill import ROWS, GroupPrefill, group_inputs  # noqa: E402
from ttmx.models.nemochonk.traced_prefill import host_inputs  # noqa: E402

blocks, lone, ge, moe = traced.blocks, traced.lone, routing.ge, routing.moe_mod
MIXES = ((17, 64), (64, 17), (43, 18, 64, 33), (17, 17, 17), (64, 64, 64, 64))


def test_host_inputs() -> None:
    for mix in MIXES:
        places = 2 if len(mix) == 2 else 4
        prompts = [[100 * u + i for i in range(n)] for u, n in enumerate(mix, 1)]
        got = group_inputs(prompts, places, 128)
        rows = torch.arange(places * ROWS * 3, dtype=torch.float32).reshape(-1, 3)
        for u, p in enumerate(prompts):
            own, at = host_inputs(p, ROWS, 128), slice(u * ROWS, (u + 1) * ROWS)
            for name in ("tokens", "next_tokens"):
                assert torch.equal(got[name][:, at], own[name]), (mix, u, name)
            for name in ("mask_kv", "mask_ik"):
                assert torch.equal(got[name][:, :, at], own[name]), (mix, u, name)
            for name in ("mask_g", "mask_b"):
                for head in range(6):
                    assert torch.equal(got[name][0, 6 * u + head], own[name].expand(1, 6, ROWS, -1)[0, head]), (mix, u, name)
            assert torch.equal(got[f"history_sel{u}"], own["history_sel"])
            for row, token in ((u, len(p) - 1), (places + u, len(p) - 2)):
                assert torch.equal(got["last"][0, 0, row].float() @ rows, rows[u * ROWS + token])
        shapes = {name: t.shape for name, t in group_inputs([], places, 128).items()}
        assert shapes == {name: t.shape for name, t in got.items()}, "an empty place changes a shape"


def routed(logits: List[torch.Tensor], biases: torch.Tensor, places: int, together: bool) -> Tuple[Any, torch.Tensor, int]:
    """The routing of prompts with these router logits [n, 512] in a chunk of `places` * 64 rows."""
    tt, C = routing.FakeTTNN(), places * ROWS
    chunk = torch.full((C, routing.E), 9.0)  # padding rows would win if they were looked at
    for u, rows in enumerate(logits):
        chunk[u * ROWS : u * ROWS + len(rows)] = rows
    with patch.object(moe, "ttnn", tt), patch.object(ge, "ttnn", tt):
        buffers = ge.PrefillRouteBuffers("mesh", routing.E, routing.K, chunk_sizes=[C])
        router = moe.PrefillRouterTopk("mesh", biases, routing.K, routing.SCALE, buffers)
        rl = tt.new(chunk[None, None])
        where = torch.cat([torch.arange(u * ROWS, u * ROWS + len(rows)) for u, rows in enumerate(logits)])
        ids, cand = (t.data[0, 0][where].contiguous() for t in router.launch_candidates(rl))
        G = router.build(ids.to(torch.uint16), cand, rl, where if together else None)
    return router, where, G


def test_routing() -> None:
    g, reread = torch.Generator().manual_seed(3), 0
    for library in dict.fromkeys((ge._MOE_META_LIB, None)):
        with patch.object(ge, "_MOE_META_LIB", library):
            for mix in MIXES:
                for tie in (False, True):  # equal keys make the host read whole rows
                    biases = torch.randn(routing.E, generator=g) * 0.02
                    prompts = [torch.randn((n, routing.E), generator=g) * 3 for n in mix]
                    if tie:
                        biases, prompts = biases * 0, [(p * 4).round() / 4 for p in prompts]
                    places = 2 if len(mix) == 2 else 4
                    router, where, G = routed(prompts, biases, places, True)
                    b, start = router.buffers, 0
                    reread += router.reread_rows if tie else 0
                    for p in prompts:
                        one = routed([p], biases, 1, False)[0].buffers
                        at = slice(start, start + len(p))
                        assert torch.equal(b.ids[at], one.ids[: len(p)]), (mix, tie)
                        assert torch.equal(b.weights[at].view(torch.int32), one.weights[: len(p)].view(torch.int32)), (mix, tie)
                        start += len(p)
                    inverse, groups = b.inverse_idx[: places * ROWS], int(b.experts_meta[0, 0])
                    padding = torch.ones(places * ROWS, dtype=torch.bool)
                    padding[where] = False
                    assert inverse[padding].eq(-1).all() and groups <= G
                    seen = 0
                    for i, row in enumerate(where.tolist()):
                        for k in range(routing.K):
                            group, lane = divmod(int(inverse[row, k]), 32)
                            assert int(b.group_map[group, lane]) == row and int(b.experts_meta[0, 1 + group]) == int(b.ids[i, k])
                            seen += 1
                    assert int(b.group_map[:groups, :32].ne(-1).sum()) == seen, "a lane without a token is in use"
    assert reread, "no row was undecided"


def test_kv_copy() -> None:
    tt, runner = traced.ManyTensors(), blocks.make_runner(pooled=True)
    kv = {mi: [blocks.cache(200 + 3 * i + j, 4, 128 if j == 2 else 256) for j in range(3)] for i, mi in enumerate(runner.dsa_ids)}
    chunk = SimpleNamespace(kv=kv, out={"draft_k": blocks.cache(300, 4, 256), "draft_v": blocks.cache(301, 4, 256)})
    pools = (runner.mtp.k_cache_paged, runner.mtp.v_cache_paged)
    names = ("k_cache_paged", "v_cache_paged", "idx_k_cache_paged")
    group = SimpleNamespace(runner=runner, dsa_ids=runner.dsa_ids)
    with patch.object(bc, "ttnn", tt):
        for tables, drafting in (([[17, 40], [3]], (1,)), ([[5], [250, 6], [9], [1]], (0, 1, 2, 3)), ([[30], [31], [32]], ())):
            before = {t: t.pages.clone() for t in traced.self_targets(runner)}
            drafts = [(*pools, table) if u in drafting else None for u, table in enumerate(tables)]
            launches = getattr(tt, "launches", 0)
            GroupPrefill._copy_kv(group, chunk, tables, drafts)
            assert tt.launches == launches + 1
            moves = [(src, getattr(runner.states[mi], name), range(len(tables))) for mi in runner.dsa_ids for src, name in zip(kv[mi], names)]
            moves += [(chunk.out["draft_k"], pools[0], drafting), (chunk.out["draft_v"], pools[1], drafting)]
            for src, dst, places in moves:
                n, want = dst.pages.shape[1] // blocks.POOL, before[dst]
                for u in places:  # only the first block of each table, and nothing else
                    want[:, tables[u][0] * n : (tables[u][0] + 1) * n] = src.pages[:, u * n : (u + 1) * n]
                assert torch.equal(dst.pages, want)


class Tiles:
    """An FP32 tensor in DRAM; one number stands for a tile."""

    def __init__(self, address: int, tiles: int) -> None:
        self.address, self.tiles = address, torch.arange(tiles) + address * 1000

    def buffer_address(self) -> int:
        return self.address

    def device(self) -> Any:
        return SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))


class PoolSlotTT(SimpleNamespace):
    """Runs `nemochonk_pool_slot_op.cpp` for every core."""

    def __getattr__(self, name: str) -> Any:
        return lambda *a, **kw: SimpleNamespace(args=a, **kw)

    def generic_op(self, tensors, program) -> None:
        by_address = {t.address: t for t in tensors}
        cores = [core.args for core, _ in program.kernels[0].runtime_args]
        assert len(set(cores)) == len(cores) and all(x < 11 and y < 10 for x, y in cores)
        for _, (mode, src, dst, to, n, at) in program.kernels[0].runtime_args:
            by_address[dst].tiles[to : to + n] = by_address[src].tiles[at : at + n] if mode else 0


def test_recurrent_states() -> None:
    layers, slots = list(range(24)), 8
    S = {mi: Tiles(1 + mi, 4 * 48) for mi in layers}
    conv = {mi: [Tiles(100 + 4 * mi + u, 18) for u in range(4)] for mi in layers}
    batched = SimpleNamespace(_state_of={}, gdp_S_pool={mi: Tiles(300 + mi, slots * 48) for mi in layers},
                              gdp_conv_pool={mi: Tiles(400 + mi, slots * 18) for mi in layers})
    want = {t: t.tiles.clone() for pool in (batched.gdp_S_pool, batched.gdp_conv_pool) for t in pool.values()}
    with patch.object(slot_op, "ttnn", PoolSlotTT(buffer_address=None)), patch.object(slot_op, "_is_dram", lambda t: 1):
        for place, slot in enumerate((5, 0, 7, 2)):
            NemoChonkBatchedRunner.load_slot_from_group(batched, slot, {mi: (S[mi], conv[mi][place]) for mi in layers}, place)
            for mi in layers:
                want[batched.gdp_S_pool[mi]][slot * 48 : (slot + 1) * 48] = S[mi].tiles[place * 48 : (place + 1) * 48]
                want[batched.gdp_conv_pool[mi]][slot * 18 : (slot + 1) * 18] = conv[mi][place].tiles
            assert all(torch.equal(t.tiles, tiles) for t, tiles in want.items())
    assert batched._state_of == {s: s for s in (5, 0, 7, 2)}


def test_adapter() -> None:
    def body() -> None:
        a, _ = lone.make_adapter()
        log: List[Tuple] = []
        rows = torch.zeros(3, 8)
        rows[0, 3] = rows[1, 5] = rows[2, 1] = 1.0
        a._batched = SimpleNamespace(
            mtp_k_pool="k", mtp_v_pool="v", live_trace_names=lambda: [], load_slot_from_group=lambda slot, states, place: log.append(("load", slot, states, place)),
            drafts=SimpleNamespace(follow=lambda slot: log.append(("follow", slot)),
                                   start=lambda slot, n, h, token: log.append(("start", slot, n, float(h[0]), token))))
        assert a.prefill_group == 1 and not a.groups_prefill(40)
        a._group_prefill = SimpleNamespace(
            live=False, places=(2, 4), serves=GroupPrefill.serves, read_last_h=lambda: torch.arange(4.0)[:, None].expand(4, 3072),
            states=lambda prompts, place: (prompts, place),
            prefill=lambda prompts, tables, drafts, logit_rows: log.append(("run", [len(p) for p in prompts], tables, drafts)) or list(rows))
        assert a.prefill_group == 1
        a._group_prefill.live = True
        assert a.prefill_group == 4 and [n for n in range(1, 200) if a.groups_prefill(n)] == list(range(17, 65))
        got = a.prefill_together([GroupPrompt(6, (1,) * 17, (9,), SamplingConfig()), GroupPrompt(2, (1,) * 64, (4, 5), SamplingConfig(spec_k=0)),
                                  GroupPrompt(3, (1,) * 40, (7,), SamplingConfig())])
        assert [token for token, _ in got] == [3, 5, 1] and all(info["prefill_path"] == "group" for _, info in got)
        assert log == [
            ("run", [17, 64, 40], [(9,), (4, 5), (7,)], [("k", "v", (9,)), None, ("k", "v", (7,))]),
            ("load", 6, (3, 0), 0), ("follow", 6), ("start", 6, 17, 0.0, 3),
            ("load", 2, (3, 1), 1),
            ("load", 3, (3, 2), 2), ("follow", 3), ("start", 3, 40, 2.0, 1)], log
    lone.fake_device(body)


# --- engine ---


class Groups(FakeModelAdapter):
    prefill_group = 4

    def __init__(self, **kw: Any) -> None:
        super().__init__(max_seq_len=16384, **kw)
        self.taken: List[List[int]] = []  # lengths of the prompts of every prefill
        self.during: Any = lambda prompts: None

    def groups_prefill(self, tokens: int) -> bool:
        return 17 <= tokens <= 64

    def prefill_together(self, prompts: Sequence[GroupPrompt]) -> List[Tuple[int, Dict[str, Any]]]:
        assert 1 <= len(prompts) <= 4
        self._hold_event.wait(timeout=60.0)
        self.taken.append([len(p.tokens) for p in prompts])
        self.during(prompts)
        return [FakeModelAdapter.prefill_chunk(self, p.slot, p.tokens, 0, p.block_table, p.sampling, last_is_guess=p.last_is_guess) for p in prompts]

    def prefill_chunk(self, slot, token_ids, start_pos, block_table, sampling, **kw):
        self._hold_event.wait(timeout=60.0)
        self.taken.append([len(token_ids)])
        return super().prefill_chunk(slot, token_ids, start_pos, block_table, sampling, **kw)


def text(n: int) -> List[int]:
    return [500 * n + i for i in range(n)]


def alone(n: int, steps: int, **kw: Any) -> List[int]:
    engine = InProcessEngine(FakeModelAdapter(max_seq_len=16384), total_slots=1)
    out = [v for kind, v in engine.generate(text(n), steps, **kw) if kind == "tok"]
    engine.close()
    return out


def together(adapter: Groups, lengths: Sequence[int], steps: int = 6, cancel: Optional[int] = None, prefix: bool = False, slots: int = 8) -> Dict[int, Any]:
    """The first prompt is held in its prefill until all others are there. Returns tokens or the error by prompt length."""
    engine, got = InProcessEngine(adapter, total_slots=slots), {}
    free = engine._kv_pool.num_free_blocks

    def ask(n: int) -> None:
        got[n] = []
        try:
            gen = engine.generate(text(n), steps, temperature=0.7 * (n % 2), seed=n, tenant_id=f"t{n % 3}",
                                  prefix_reuse=prefix, spec_k=0)
            for kind, v in gen:
                if kind == "tok":
                    got[n].append(v)
                    if n == cancel:
                        gen.close()
                        break
        except Exception as exc:
            got[n] = exc

    adapter.hold()
    threads = []
    for n in lengths:
        threads.append(threading.Thread(target=ask, args=(n,)))
        threads[-1].start()
        until = time.monotonic() + 60
        while len(engine._req_meta) < len(threads) and time.monotonic() < until:
            time.sleep(0.001)
        time.sleep(0.01)
    adapter.release()
    for t in threads:
        t.join(timeout=60.0)
        assert not t.is_alive(), "a request hangs"
    until = time.monotonic() + 60
    while engine._kv_pool.num_free_blocks != free and not prefix and time.monotonic() < until:
        time.sleep(0.001)
    assert prefix or engine._kv_pool.num_free_blocks == free, "blocks are lost"
    assert not engine._sched.active, "a slot is lost"
    engine.close()
    return got


def right(got: Dict[int, Any], n: int, steps: int = 6) -> bool:
    return got[n] == alone(n, steps, temperature=0.7 * (n % 2), seed=n)


def test_engine_groups() -> None:
    for lengths, want in (
            ((30, 20, 21, 22, 23, 24, 25, 26), [[30], [20, 21, 22, 23], [24, 25, 26]]),
            ((30, 40), [[30], [40]]),  # nobody waits for a second one
            ((30, 40, 41), [[30], [40, 41]]),
            ((30, 65, 20, 300, 21), None),
            ((30, 16, 20, 21), None)):
        adapter = Groups()
        got = together(adapter, lengths)
        assert all(right(got, n) for n in lengths), (lengths, adapter.taken)
        if want is not None:
            assert adapter.taken == want, (lengths, adapter.taken)
        else:
            assert [t for t in adapter.taken if len(t) > 1] in ([[20, 21]], [[21, 20]]), adapter.taken  # the scheduler says whose turn it is
    off = Groups()
    off.prefill_group = 1
    got = together(off, (30, 20, 21, 22))
    assert all(right(got, n) for n in got) and off.taken == [[30], [20], [21], [22]], off.taken


def test_engine_wipe_limit() -> None:
    """The mates' blocks are wiped before the group starts, all of them, and together no more than one slice."""
    adapter, wiped = Groups(), []
    wipe = FakeModelAdapter.prepare_blocks

    def prepare_blocks(ids: Sequence[int]) -> None:
        wiped.extend(ids)
        wipe(adapter, ids)

    adapter.prepare_blocks = prepare_blocks
    sizes = []

    def check(prompts: Sequence[GroupPrompt]) -> None:
        assert {b for p in prompts for b in p.block_table} <= set(wiped)
        sizes.append([len(p.block_table) for p in prompts])

    adapter.during = check
    with patch.dict("os.environ", TTMX_WIPE_SLICE_BLOCKS="8"), patch("ttmx.api.server.SHORT_PREPARE_S", 0.0):  # not wiped before
        got = together(adapter, (30, 20, 21, 22, 23, 24), steps=200)
    assert all(right(got, n, 200) for n in got)
    assert sizes and all(len(s) == 3 and sum(s[1:]) <= 8 for s in sizes[:1]), sizes


def test_engine_failures() -> None:
    adapter = Groups()  # one leaves while the group runs
    leaving = {}

    def cancel_one(prompts) -> None:
        for r in leaving["engine"]._sched.active.values():
            if len(r.prompt_ids) == 21:
                r.cancelled = True

    adapter.during = cancel_one
    real = InProcessEngine._prefill_together
    with patch.object(InProcessEngine, "_prefill_together", lambda self, group: leaving.update(engine=self) or real(self, group)):
        got = together(adapter, (30, 20, 21, 22, 23))
    assert adapter.taken == [[30], [20, 21, 22, 23]] and all(right(got, n) for n in (30, 20, 22, 23)) and len(got[21]) <= 1, got

    adapter = Groups()  # one whose client leaves after the first token
    got = together(adapter, (30, 20, 21, 22, 23), cancel=22)
    assert all(right(got, n) for n in (30, 20, 21, 23)) and len(got[22]) == 1

    def one_bad(self, req, *a) -> None:
        if len(req.prompt_ids) == 21:
            raise RuntimeError("blocks")

    adapter = Groups()  # the block check fails for one
    with patch.object(InProcessEngine, "_assert_batched_prefill_blocks", one_bad):
        got = together(adapter, (30, 20, 21, 22, 23))
    assert isinstance(got[21], RuntimeError) and all(right(got, n) for n in (30, 20, 22, 23)) and adapter.taken[1] == [20, 22, 23]

    adapter = Groups()  # the device fails: all of the group, nobody else

    def fail(prompts) -> None:
        adapter.during = lambda prompts: None
        raise RuntimeError("device")

    adapter.during = fail
    got = together(adapter, (30, 20, 21, 22, 23, 24, 25))
    assert all(isinstance(got[n], RuntimeError) for n in (20, 21, 22, 23)) and all(right(got, n) for n in (30, 24, 25))


def test_engine_prefixes() -> None:
    """Requests that may reuse a saved prefix are answered the same."""
    adapter = Groups()
    got = together(adapter, (30, 20, 64, 22, 40), prefix=True)
    assert all(right(got, n) for n in got) and any(len(t) > 1 for t in adapter.taken), adapter.taken


def main() -> int:
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print(f"PASS {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
