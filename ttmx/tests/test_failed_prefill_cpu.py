#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""An error in the middle of a prefill or a step, such as too little device memory: its request gets that error, the device
memory it held is free before the next piece of work, and the next requests are answered as if nothing had happened.

Also the check at the start that this memory is there.
"""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from typing import Any, List, Tuple
from unittest.mock import patch

from ttmx.tests import test_conv_history_cpu as device  # first: it installs the ttnn stub

import torch

from ttmx.api.server import InProcessEngine, TTMXHTTPServer
from ttmx.backend.fake.adapter import FakeModelAdapter, FakeTokenizer
from ttmx.models.nemochonk import adapter as adapter_mod
from ttmx.models.nemochonk.adapter import NemoChonkAdapter
from ttmx.models.nemochonk.prefill import prefill_chunked


class OutOfMemory(RuntimeError):
    pass


class Scratch:
    """Device memory that is free when the last reference is gone."""

    in_use = 0

    def __init__(self) -> None:
        Scratch.in_use += 1

    def __del__(self) -> None:
        Scratch.in_use -= 1


# --- the adapter ---

def test_the_first_allocation_fails() -> None:
    """The error itself must arrive, not one from the clean-up."""
    a, _ = device.make()
    with patch.object(adapter_mod.ttnn, "embedding", side_effect=OutOfMemory("full"), create=True):
        try:
            prefill_chunked(a.model, list(range(100)), {0: a._pf_gdp_pool[0]}, session=a.sess, pad_to_prepared_ladder=True)
        except OutOfMemory:
            return
    raise AssertionError("no error")


def test_a_failed_chunk_leaves_nothing() -> None:
    for traces in ({}, {2: "m3a_batched_2"}):
        a, gdp = device.make()
        a._batched._trace_names = traces
        a.sess.prog_cache_grew = lambda: 3
        device.run(a, 1, 6200, 0, 4096)  # another prompt, between two chunks: it must keep its state
        kept = set(map(id, device.Tensor.live))
        for stop in (4096, 4111):
            real = gdp.forward_k2_k3_inplace

            def layer(x: Any, state: Any, C: int, bufs: Any, **kw: Any) -> Any:
                scratch = Scratch()  # noqa: F841
                if C < 4096 or stop == 4096:
                    real(x, state, C, bufs, **kw)
                    raise OutOfMemory("full")
                return real(x, state, C, bufs, **kw)

            gdp.forward_k2_k3_inplace = layer
            caught: List[BaseException] = []
            try:
                if stop == 4111:
                    device.run(a, 2, 4111, 0, 4096)
                a.sess.acknowledge_verified_prefill_programs.reset_mock()
                device.run(a, 2, 4111, 0 if stop == 4096 else 4096, stop)
            except OutOfMemory as exc:
                caught.append(exc)  # as the server keeps it for the client
            gdp.forward_k2_k3_inplace = real
            assert caught and Scratch.in_use == 0, "the error still holds device tensors"
            assert set(map(id, device.Tensor.live)) == kept, (stop, len(device.Tensor.live), len(kept))
            assert set(a._slot_prefill_states) == {1} and set(a._slot_extra_live) <= {1}
            assert bool(traces) == bool(a.sess.acknowledge_verified_prefill_programs.call_count), "programs compiled before the error"
        gdp.kernels.clear()
        for start, stop in ((0, 4096), (4096, 4111)):
            device.run(a, 2, 4111, start, stop)
        assert [k for _, k in gdp.kernels] == ["parallel"] * 2


def test_check_at_the_start() -> None:
    a, _ = device.make()
    a.kv_pool_blocks = 6557
    need = NemoChonkAdapter._prefill_needs_mib() + 32
    for free, enough in ((need, True), (need - 1, False), (570, False)):  # 570: what the cards had left when they ran out
        with patch.object(adapter_mod, "get_free_dram_bytes", lambda md, free=free: free * 1024 ** 2):
            try:
                a._check_prefill_memory()
                assert enough, free
            except RuntimeError as exc:
                assert not enough and "--kv-pool-blocks" in str(exc), exc
    reserve = NemoChonkAdapter._prefill_reserve_bytes() // 1024 ** 2
    assert reserve - 32 - NemoChonkAdapter.START_NEEDS_MIB >= need + 40, "a server of the default size must pass with room to spare"


# --- the server ---

class Model(FakeModelAdapter):
    """Fails for prompts whose third token is 666 (prefill) or 667 (second decode step), with memory in its frames."""

    def _work(self, fail: bool) -> None:
        assert Scratch.in_use == 0, "memory of an earlier request is still in use"
        scratch = Scratch()  # noqa: F841

        def allocate() -> None:
            more = Scratch()  # noqa: F841
            if fail:
                raise KeyError("cause")

        try:
            allocate()
        except KeyError as exc:
            raise OutOfMemory("Out of Memory: not enough space") from exc

    def prefill_chunk(self, slot: int, token_ids: Any, *a: Any, **k: Any) -> Tuple[int, Any]:
        self._work((k.get("full_prompt_ids") or token_ids)[2] == 666)
        return super().prefill_chunk(slot, token_ids, *a, **k)

    def decode_step(self, cmd: Any) -> Any:
        self._work(any(self._slot_history.get(s, [0] * 3)[2:3] == [667] and p > 5000 for s, p in zip(cmd.slot_ids, cmd.logical_pos)))
        return super().decode_step(cmd)


def ask(port: int, third: int, n: int) -> Tuple[str, Any]:
    body = {"prompt_token_ids": [1, 9, third] + [20 + i % 50 for i in range(n - 3)], "max_tokens": 9, "stream": True, "temperature": 0,
            "prefix_reuse": False}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as r:
        lines = [line[6:] for line in r.read().decode().splitlines() if line.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    events = [json.loads(line) for line in lines[:-1]]
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events if "choices" in e)
    return text, next((e["error"] for e in events if "error" in e), None)


def test_the_server_goes_on() -> None:
    engine = InProcessEngine(Model(max_seq_len=8192), total_slots=4)
    server = TTMXHTTPServer(("127.0.0.1", 0), engine, FakeTokenizer(), "m")
    server.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port, free = server.server_address[1], engine._kv_pool.num_free_blocks
    try:
        with patch("traceback.print_exception"), patch("traceback.print_exc"):
            good = {n: ask(port, 5, n) for n in (20, 3000)}
            assert all(text and error is None for text, error in good.values()), good
            for third, n in ((666, 3000), (666, 4200), (667, 5001)):
                text, error = ask(port, third, n)
                assert error and "Out of Memory" in error["message"] and (third == 667) == bool(text), (third, n, text, error)
                assert {n: ask(port, 5, n) for n in good} == good
            got: List[Any] = [None] * 6
            threads = [threading.Thread(target=lambda i=i: got.__setitem__(i, ask(port, 666 if i % 3 == 0 else 5, 3000))) for i in range(6)]
            [t.start() for t in threads]
            [t.join(30) for t in threads]
            for i, answer in enumerate(got):
                assert (answer[1] is not None) if i % 3 == 0 else answer == good[3000], (i, answer)
        assert not engine._sched.active and engine._kv_pool.num_free_blocks == free and Scratch.in_use == 0
    finally:
        server.shutdown()
        engine.close()


def main() -> int:
    torch.set_num_threads(1)
    for test in (test_the_first_allocation_fails, test_a_failed_chunk_leaves_nothing):
        device.on_fake_device(test)
    for test in (test_check_at_the_start, test_the_server_goes_on):
        test()
        print(f"PASS {test.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
