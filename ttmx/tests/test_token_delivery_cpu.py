#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""When clients get their tokens. With several users a token waits for the launch of the next decode step, so that text and
sockets are handled while the device works. It must never wait for anything else: not for another request's prefill, not for a step
that does not come, and not for a step to end.

The model here runs its hooks inside the worker thread, so a hook that waits for a client proves that the client did not
need the worker to go on.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn
if "ttnn" not in sys.modules:
    sys.modules["ttnn"] = MagicMock()

from ttmx.api.server import InProcessEngine
from ttmx.backend.fake.adapter import FakeModelAdapter
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner

LONG = 2100  # tokens of a prompt that is prefilled in chunks, not row by row
WAIT_S = 5.0


class Model(FakeModelAdapter):
    """`before(cmd)` runs before the launch of a step, `during(cmd)` while the device works, `prefill` before a prefill."""

    def __init__(self, solo: bool = False) -> None:
        super().__init__(max_seq_len=8192, supports_solo_spec=solo)
        self.before = self.during = self.prefill = self.reset = lambda *_: None
        self.yields = 0

    def decode_step(self, cmd: Any) -> Any:
        self._hold_event.wait(10.0)
        self.before(cmd)
        launched = cmd.on_launched

        def on_launched() -> None:
            launched()
            self.during(cmd)

        cmd.on_launched = on_launched
        return super().decode_step(cmd)

    def prefill_chunk(self, slot: int, token_ids: Any, *a: Any, block_yield_cb: Optional[Callable[[], None]] = None, **k: Any) -> Any:
        self._hold_event.wait(10.0)
        self.prefill(token_ids)
        if block_yield_cb is not None:
            for _ in range(3):
                block_yield_cb()
                self.yields += 1
                self.prefill(token_ids)
        return super().prefill_chunk(slot, token_ids, *a, **k)

    def reset_slot(self, slot: int) -> None:
        self.reset(slot)
        super().reset_slot(slot)


class Client:
    def __init__(self, engine: InProcessEngine, prompt: List[int], n: int, stop_after: int = 0) -> None:
        self.prompt = prompt
        self.tokens: List[int] = []
        self.done: Optional[Dict[str, Any]] = None
        self.error: Optional[Exception] = None
        self._news = threading.Condition()
        self._thread = threading.Thread(target=self._run, args=(engine, prompt, n, stop_after), daemon=True)
        self._thread.start()

    def _run(self, engine: InProcessEngine, prompt: List[int], n: int, stop_after: int) -> None:
        stream = engine.generate(prompt, n, prefix_reuse=False)
        try:
            for kind, value in stream:
                with self._news:
                    if kind == "tok":
                        self.tokens.append(value)
                    elif kind == "done":
                        self.done = value
                    self._news.notify_all()
                if stop_after and len(self.tokens) == stop_after:
                    break
        except Exception as exc:
            self.error = exc
        finally:
            stream.close()

    def has(self, n: int) -> bool:
        """Whether the client gets its n-th token without any help from the thread that asks."""
        with self._news:
            return self._news.wait_for(lambda: len(self.tokens) >= n, WAIT_S)

    def ends(self) -> bool:
        with self._news:
            return self._news.wait_for(lambda: self.done is not None, WAIT_S)

    def join(self) -> "Client":
        self._thread.join(30.0)
        assert not self._thread.is_alive(), "the client still waits"
        return self


def prompt(seed: int, n: int = 5) -> List[int]:
    return [1] + [1000 + (seed * 7919 + i * 31) % 5000 for i in range(n - 1)]


def alone(seed: int, n: int, length: int = 5) -> List[int]:
    engine = InProcessEngine(FakeModelAdapter(max_seq_len=8192), total_slots=1)
    try:
        return [v for kind, v in engine.generate(prompt(seed, length), n, prefix_reuse=False) if kind == "tok"]
    finally:
        engine.close()


def run(model: Model, go: Callable[[InProcessEngine], None], slots: int = 4) -> None:
    """`go` with an engine; what a hook found wrong fails the test, and nothing may be left behind."""
    wrong: List[BaseException] = []

    def guarded(hook: Callable[..., None]) -> Callable[..., None]:
        def call(*a: Any) -> None:
            try:
                hook(*a)
            except AssertionError as exc:
                wrong.append(exc)
        return call

    for name in ("before", "during", "prefill", "reset"):
        setattr(model, name, guarded(getattr(model, name)))
    engine = InProcessEngine(model, total_slots=slots)
    free = engine._kv_pool.num_free_blocks
    try:
        go(engine)
        if wrong:
            raise wrong[0]
        with engine._sched_cond:
            engine._sched_cond.wait_for(lambda: not engine._sched.active, 0.5)
        assert not engine._sched.active and engine._kv_pool.num_free_blocks == free and not engine._holding
    finally:
        engine.close()


def made(engine: InProcessEngine, client: Client) -> int:
    """How many tokens the worker, which asks, has made for this client. 0: not started, or over."""
    with engine._sched_cond:
        return sum(len(r.generated_ids) for r in engine._sched.active.values() if r.prompt_ids == client.prompt)


def test_with_several_users_a_token_waits_for_the_next_launch_only() -> None:
    model, clients, checked, engines = Model(), [], [], []

    def before(cmd: Any) -> None:
        if len(cmd.slot_ids) < 2:
            return
        time.sleep(0.01)  # a client that was woken would run now
        for c in clients:
            n = made(engines[0], c)
            if n == 1:
                assert c.has(1), "a first token waited"
            elif n > 1:
                assert len(c.tokens) == n - 1, "a token woke its client before the launch"

    def during(cmd: Any) -> None:
        for c in clients:
            assert c.has(made(engines[0], c)), "a token waited for the step after its own to end"
        checked.append(len(cmd.slot_ids))

    model.before, model.during = before, during

    def go(engine: InProcessEngine) -> None:
        engines.append(engine)
        model.hold()
        clients.extend(Client(engine, prompt(i), 14) for i in range(3))
        with engine._sched_cond:
            assert engine._sched_cond.wait_for(lambda: len(engine._req_meta) == 3, WAIT_S)
        model.release()
        assert [c.join().tokens for c in clients] == [alone(i, 14) for i in range(3)]
        assert checked.count(3) >= 10, checked

    run(model, go)


def test_a_lone_user_gets_every_token_at_once() -> None:
    for solo in (False, True):
        model, clients, engines = Model(solo), [], []

        def before(cmd: Any) -> None:
            assert clients[0].has(made(engines[0], clients[0])), "a token waited for a step"

        model.before = before

        def go(engine: InProcessEngine) -> None:
            engines.append(engine)
            model.hold()  # until the hooks can see the client
            clients.append(Client(engine, prompt(1), 12))
            model.release()
            assert clients[0].join().tokens == alone(1, 12) and clients[0].done["finish_reason"] == "length"

        run(model, go)


def test_the_last_token_and_the_end_come_at_once() -> None:
    model, clients, ends = Model(), [], []

    def before(cmd: Any) -> None:
        # The short answer is over: its client must have everything before the other user's next launch.
        if len(clients) == 2 and len(cmd.slot_ids) == 1 and clients[0].tokens:
            assert clients[0].ends() and len(clients[0].tokens) == 4, "the end of an answer waited for another user's step"

    def reset(slot: int) -> None:
        if made(ends[0], clients[0]) == 4:
            ends.append(slot)
            assert clients[0].has(4), "the last token waited for the slot to be cleaned"

    model.before, model.reset = before, reset

    def go(engine: InProcessEngine) -> None:
        ends.append(engine)
        model.hold()
        clients.extend([Client(engine, prompt(1), 4), Client(engine, prompt(2), 40)])
        model.release()
        assert [c.join().tokens for c in clients] == [alone(1, 4), alone(2, 40)] and len(ends) == 2

    run(model, go)


def test_no_token_waits_for_a_prefill() -> None:
    model, clients, counts = Model(), [], []

    def prefill(token_ids: Any) -> None:
        counts.append(made(engines[0], clients[0]))
        assert counts[-1] and all(c.has(made(engines[0], c)) for c in clients[:2]), "a token waited for another user's prefill"

    def before(cmd: Any) -> None:
        if made(engines[0], clients[0]) == 3:
            with engines[0]._sched_cond:
                engines[0]._sched_cond.wait_for(lambda: len(engines[0]._req_meta) == 3, WAIT_S)

    model.prefill, model.before, engines = prefill, before, []

    def go(engine: InProcessEngine) -> None:
        engines.append(engine)
        model.hold()
        clients.extend([Client(engine, prompt(1), 400), Client(engine, prompt(3), 400)])
        with engine._sched_cond:
            assert engine._sched_cond.wait_for(lambda: len(engine._req_meta) == 2, WAIT_S)
        model.release()
        assert clients[0].has(1)
        clients.append(Client(engine, prompt(2, LONG), 5))
        assert [c.join().tokens for c in clients] == [alone(1, 400), alone(3, 400), alone(2, 5, LONG)]
        assert model.yields and len(set(counts)) > 3, f"no step ran within the prefill: {model.yields} {counts}"

    run(model, go)


def test_an_error_comes_after_the_tokens_before_it() -> None:
    model, clients, engines, counts = Model(), [], [], []

    def before(cmd: Any) -> None:
        if len(cmd.slot_ids) == 2 and cmd.logical_pos[0] == 5 + 6:
            counts.extend(made(engines[0], c) for c in clients)
            raise RuntimeError("card lost")

    model.before = before

    def go(engine: InProcessEngine) -> None:
        engines.append(engine)
        model.hold()
        clients.extend(Client(engine, prompt(i), 40) for i in range(2))
        with engine._sched_cond:
            assert engine._sched_cond.wait_for(lambda: len(engine._req_meta) == 2, WAIT_S)
        model.release()
        for i, c in enumerate(clients):
            c.join()
            assert counts[i] > 1 and c.tokens == alone(i, 40)[: counts[i]] and "card lost" in str(c.error), (c.tokens, counts, c.error)

    run(model, go)


def test_a_client_that_leaves_changes_nothing_for_others() -> None:
    def go(engine: InProcessEngine) -> None:
        a, b, c = Client(engine, prompt(1), 300, stop_after=5), Client(engine, prompt(2), 60), Client(engine, prompt(3), 9)
        assert a.join().tokens == alone(1, 300)[:5]
        assert b.join().tokens == alone(2, 60) and c.join().tokens == alone(3, 9)

    run(Model(), go)


def test_a_model_that_never_reports_a_launch() -> None:
    class Silent(Model):
        def decode_step(self, cmd: Any) -> Any:
            cmd.on_launched = lambda: None
            return super().decode_step(cmd)

    def go(engine: InProcessEngine) -> None:
        clients = [Client(engine, prompt(i), 30 + i) for i in range(6)]  # more users than slots
        assert [c.join().tokens for c in clients] == [alone(i, 30 + i) for i in range(6)]

    run(Silent(), go)


def test_the_model_reports_the_launch() -> None:
    """After the launch of a trace, and before a capture or a step without a trace, which keep the host busy."""
    class Read(Exception):
        pass

    def step(captured: bool, **kw: Any) -> List[str]:
        log: List[str] = []
        runner = NemoChonkBatchedRunner.__new__(NemoChonkBatchedRunner)
        names = {(2, 2048): "t"} if captured else {}
        vars(runner).update(
            _trace_names=names, rep=None, use_batched_paged_sdpa=True, _use_shared_dsa_pool=False,
            bufs={2: {"toks": None, "slot_ids": None, "pos_list": [None] * 2}},
            session=SimpleNamespace(execute_trace=lambda *a, **k: log.append("launch")),
            tier_for_step=lambda *a: 2048, steps_by_tier={2048: 0},
            ensure_trace=lambda B, tier: (log.append("capture"), names.update({(B, tier): "t"})),
            _run_batched_graph=lambda B, tier: log.append("untraced"),
            read_logits=MagicMock(side_effect=Read))
        try:
            runner.step_batched(2, [0, 1], [5, 6], [9, 9], return_logits=True, on_launched=lambda: log.append("told"), **kw)
        except Read:
            return log
        raise AssertionError("the result was not read")

    assert step(True) == ["launch", "told"]
    assert step(False) == ["told", "capture", "launch", "told"]
    assert step(True, skip_trace=True) == step(False, allow_capture=False) == ["told", "untraced"]


def main() -> int:
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS: {name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
