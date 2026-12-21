# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
# Engine stdin/stdout protocol adapted from Strata (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors).
"""TTMaxxing (ttmx) resident engine process speaking Strata's stdin/stdout protocol.

stdout carries ONLY protocol lines (fd 1 is redirected to stderr at startup so ttnn/C++
library output never corrupts protocol lines):
  INFO engine=<ver> model=<id> startup_s=<f> spec_max=<k>
  READY <max_ctx> stop
  GEN <max_new> [key=val ...] <id,id,...>
    -> REUSED <n>
    -> PP <reached> <n> <ms> <tok_s>
    -> T <id>
    -> DONE <generated> <prompt_len> <prompt_ms> <decode_ms> <finish> <accepted> <drafted> <reused> <device_decode_ms> <cycles>
  STOP / QUIT
"""
from __future__ import annotations

import argparse
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ttmx import __version__
from ttmx.core.interfaces import (
    DeviceGroup,
    MemoryPlan,
    ModelInfo,
    SamplingConfig,
    StateSnapshot,
    StepCmd,
    StepResult,
    TTModelAdapter,
)
from ttmx.core.kv_pool import KVBlockPool
from ttmx.core.snapshots import SnapshotStore


class MockAdapter(TTModelAdapter):
    """Deterministic CPU-only mock adapter for testing the ttmx engine & server without cards."""

    def __init__(self, max_ctx: int = 8192) -> None:
        self.max_ctx = max_ctx
        self.startup_s = 0.01
        self._last_tok = 100

    def describe(self) -> ModelInfo:
        return ModelInfo(
            model_id="Mock-NemoChonk",
            vocab_size=262144,
            eos_token_ids=(2,),
            max_ctx=self.max_ctx,
            kv_block_size=64,
            n_kv_layers=8,
            has_mtp=True,
            max_draft_k=3,
        )

    def plan_memory(self, device_group: DeviceGroup, max_seqs: int, max_ctx: int) -> MemoryPlan:
        return MemoryPlan(
            n_chips=device_group.n_chips,
            weights_bytes_per_chip=0,
            state_bytes_per_slot_per_chip=0,
            kv_bytes_per_block_per_chip=0,
            trace_region_bytes=0,
            max_slots=max_seqs,
            num_kv_blocks=max(64, (max_ctx + 63) // 64 + max_seqs),
            free_margin_bytes_per_chip=device_group.geometry.dram_bytes_allocatable,
        )

    def prefill_chunk(
        self,
        slot: int,
        token_ids: Sequence[int],
        start_pos: int,
        block_table: Sequence[int],
        sampling: SamplingConfig,
        *,
        is_final: bool = True,
        full_prompt_ids: Optional[Sequence[int]] = None,
        snapshot_cb: Optional[Callable[[int, StateSnapshot], None]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        prompt = list(full_prompt_ids) if full_prompt_ids is not None else list(token_ids)
        if snapshot_cb is not None and len(prompt) >= 2:
            snapshot_cb(len(prompt), StateSnapshot(length=len(prompt), owner_tokens=tuple(prompt), payload=None))
        first = 1000 + (sum(prompt) % 500)
        self._last_tok = first
        return first, {"prefill_path": "mock", "prefill_ms": 0.5, "chunked_prefill_ms": 0.5, "trace_recapture_ms": 0.0}

    def decode_step(self, cmd: StepCmd) -> StepResult:
        t0 = time.perf_counter()
        cur = int(cmd.token_ids[0])
        nxt = 2 if (cur % 17 == 16) else (cur + 1)
        return StepResult(
            slot_ids=cmd.slot_ids,
            emitted_tokens=((nxt,),),
            drafted_counts=(0,),
            accepted_counts=(0,),
            next_draft_k=(0,),
            device_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def capture_state(self, slot: int, owner_tokens: Tuple[int, ...]) -> StateSnapshot:
        return StateSnapshot(length=len(owner_tokens), owner_tokens=owner_tokens, payload=None)

    def restore_state(self, slot: int, snap: StateSnapshot, new_tokens: Sequence[int], spec_k: int = -1) -> None:
        assert tuple(new_tokens[: snap.length]) == snap.owner_tokens

    def reset_slot(self, slot: int) -> None:
        pass

    def release_traces(self) -> None:
        pass


def _parse_gen_line(line: str) -> Tuple[int, Dict[str, str], List[int]]:
    parts = line.strip().split()
    if len(parts) < 3 or parts[0] != "GEN":
        raise ValueError(f"bad GEN command: {line!r}")
    max_new = int(parts[1])
    kv: Dict[str, str] = {}
    ids_part = parts[-1]
    for tok in parts[2:-1]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    prompt_ids = [int(x) for x in ids_part.split(",") if x]
    return max_new, kv, prompt_ids


def run_protocol_loop(adapter: TTModelAdapter, proto_in, proto_out) -> int:
    info = adapter.describe()
    eos_set = set(info.eos_token_ids)
    max_ctx = info.max_ctx
    kv_pool = KVBlockPool(num_blocks=max(64, (max_ctx + info.kv_block_size - 1) // info.kv_block_size + 4),
                          block_size=info.kv_block_size, assert_ownership=True)
    snap_store = SnapshotStore(align=2048, max_snapshots=8)
    # Single-slot live prefix snapshot (exact match to server/app.py M1 behavior)
    live_snap: Optional[Tuple[str, StateSnapshot]] = None  # (tenant_id, snap)

    stop_flag = threading.Event()
    quit_flag = threading.Event()
    cmd_q: "queue.Queue[Optional[str]]" = queue.Queue()

    def _emit(msg: str) -> None:
        proto_out.write(msg + "\n")
        proto_out.flush()

    def _reader() -> None:
        try:
            for raw in proto_in:
                s = raw.strip()
                if not s:
                    continue
                if s == "STOP":
                    stop_flag.set()
                    continue
                if s == "QUIT":
                    stop_flag.set()
                    quit_flag.set()
                    cmd_q.put(None)
                    return
                cmd_q.put(s)
        finally:
            stop_flag.set()
            quit_flag.set()
            cmd_q.put(None)

    def _on_sigterm(signum, frame) -> None:
        stop_flag.set()
        quit_flag.set()
        cmd_q.put(None)

    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigterm)

    rt = threading.Thread(target=_reader, name="ttmx-proto-reader", daemon=True)
    rt.start()

    startup_s = getattr(adapter, "startup_s", 0.0)
    _emit(f"INFO engine={__version__} model={info.model_id} startup_s={startup_s:.2f} spec_max={info.max_draft_k}")
    _emit(f"READY {max_ctx} stop")

    req_counter = 0
    while not quit_flag.is_set():
        line = cmd_q.get()
        if line is None:
            break
        if line.startswith("EVICT "):
            tenant = line.split(None, 1)[1].strip()
            n_s = snap_store.evict_tenant(tenant)
            n_b = kv_pool.evict_tenant(tenant)
            if live_snap is not None and live_snap[0] == tenant:
                live_snap = None
            _emit(f"EVICTED {tenant} {n_s} {n_b}")
            continue
        if not line.startswith("GEN "):
            _emit(f"ERR unsupported command: {line.split()[0]}")
            continue

        stop_flag.clear()
        req_counter += 1
        req_id = f"req-{req_counter}"
        alloc_blocks: List[int] = []
        try:
            max_new, kv, prompt_ids = _parse_gen_line(line)
            if len(prompt_ids) < 2:
                _emit("ERR prompt must have at least 2 tokens")
                continue
            if len(prompt_ids) + max_new > max_ctx:
                _emit(f"ERR prompt ({len(prompt_ids)}) + max_new ({max_new}) > max_ctx ({max_ctx})")
                continue

            tenant_id = kv.get("tenant", "default")
            prefix_reuse = kv.get("prefix_reuse", "1") != "0"
            sampling = SamplingConfig(
                temperature=float(kv.get("temp", kv.get("temperature", "0.0"))),
                top_p=float(kv.get("top_p", "1.0")),
                top_k=int(kv.get("top_k", "0")),
                min_p=float(kv.get("min_p", "0.005")),
                seed=int(kv.get("seed", "42")),
                spec_k=int(kv.get("spec_k", "-1")),
            )

            need_blocks = (len(prompt_ids) + max_new + info.kv_block_size - 1) // info.kv_block_size
            alloc_blocks = kv_pool.alloc_blocks(need_blocks, tenant_id, req_id)
            block_table = kv_pool.pad_block_table(alloc_blocks, need_blocks)
            kv_pool.assert_valid_step({req_id: (tenant_id, block_table, need_blocks)})

            t_pre0 = time.perf_counter()
            reused = 0
            if (
                prefix_reuse
                and live_snap is not None
                and live_snap[0] == tenant_id
                and len(prompt_ids) > live_snap[1].length
                and tuple(prompt_ids[: live_snap[1].length]) == live_snap[1].owner_tokens
            ):
                adapter.restore_state(0, live_snap[1], prompt_ids, spec_k=sampling.spec_k)
                reused = live_snap[1].length
            else:
                adapter.reset_slot(0)
                reused = 0

            _emit(f"REUSED {reused}")

            new_snap_holder: List[StateSnapshot] = []

            def _on_snap(boundary: int, snap: StateSnapshot) -> None:
                new_snap_holder.append(snap)

            first_tok, pf_meta = adapter.prefill_chunk(
                0,
                prompt_ids[reused:],
                reused,
                block_table,
                sampling,
                is_final=True,
                full_prompt_ids=prompt_ids,
                snapshot_cb=_on_snap,
            )
            if new_snap_holder:
                live_snap = (tenant_id, new_snap_holder[-1])

            prompt_ms = (time.perf_counter() - t_pre0) * 1000.0
            pf_toks = max(1, len(prompt_ids) - reused)
            _emit(f"PP {len(prompt_ids)} {len(prompt_ids)} {prompt_ms:.2f} {pf_toks / max(prompt_ms / 1000.0, 1e-6):.2f}")
            _emit(f"T {first_tok}")

            generated = 1
            cur_tok = first_tok
            cur_pos = len(prompt_ids)
            accepted_total = 0
            drafted_total = 0
            cycles = 0
            device_decode_ms = 0.0
            finish = "stop" if cur_tok in eos_set else ("length" if generated >= max_new else "")

            t_dec0 = time.perf_counter()
            while not finish:
                if stop_flag.is_set():
                    finish = "cancel"
                    break
                kv_pool.assert_valid_step({req_id: (tenant_id, block_table, need_blocks)})
                mode = "plain" if sampling.spec_k == 0 else "mtp_verify"
                res = adapter.decode_step(
                    StepCmd(
                        mode=mode,
                        slot_ids=(0,),
                        token_ids=(cur_tok,),
                        logical_pos=(cur_pos,),
                        block_tables=(block_table,),
                        sampling=(sampling,),
                        max_new_remaining=(max_new - generated,),
                    )
                )
                device_decode_ms += res.device_ms
                cycles += 1
                if res.drafted_counts:
                    drafted_total += res.drafted_counts[0]
                if res.accepted_counts:
                    accepted_total += res.accepted_counts[0]

                emitted = res.emitted_tokens[0]
                for tok_i in emitted:
                    _emit(f"T {tok_i}")
                    generated += 1
                    cur_tok = tok_i
                    if tok_i in eos_set:
                        finish = "stop"
                        break
                    if generated >= max_new:
                        finish = "length"
                        break
                cur_pos += len(emitted)

            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
            _emit(
                f"DONE {generated} {len(prompt_ids)} {prompt_ms:.2f} {decode_ms:.2f} "
                f"{finish} {accepted_total} {drafted_total} {reused} {device_decode_ms:.2f} {cycles}"
            )
        except Exception as exc:
            print(f"[ttmx.engine] error on {req_id}: {exc}", file=sys.stderr, flush=True)
            _emit(f"ERR {exc}")
        finally:
            if alloc_blocks:
                kv_pool.release_blocks(alloc_blocks, req_id)

    return 0


def main(argv: Optional[List[str]] = None) -> int:
    # Isolate protocol stdout (fd 1 -> dedicated handle, redirect fd 1 -> fd 2 for library chatter)
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "w", buffering=1, encoding="utf-8")

    p = argparse.ArgumentParser(description="TTMaxxing (ttmx) resident engine")
    p.add_argument("--adapter", choices=("nemochonk", "mock"), default="nemochonk")
    p.add_argument("--model-dir", default=os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    p.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    p.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    p.add_argument("--max-seq-len", type=int, default=int(os.environ.get("NEMOCHONK_MAX_SEQ_LEN", "32768")))
    p.add_argument("--no-warmup", action="store_true")
    args = p.parse_args(argv)

    adapter: Optional[TTModelAdapter] = None
    try:
        if args.adapter == "mock":
            adapter = MockAdapter(max_ctx=args.max_seq_len)
        else:
            from nemochonk_tt.ttmx_adapter import NemoChonkAdapter

            bfp8_env = os.environ.get("NEMOCHONK_BFP8_CLASSES", "").strip()
            bfp8_classes = {c.strip() for c in bfp8_env.split(",") if c.strip()} if bfp8_env else None
            rep_shared = os.environ.get("NEMOCHONK_REP_SHARED_BFP8", "0").strip() == "1"
            q4_weights = os.environ.get("NEMOCHONK_Q4_WEIGHTS", "").strip() or None
            adapter = NemoChonkAdapter(
                model_dir=args.model_dir,
                stock_cache=args.stock_cache,
                k1_cache=args.k1_cache,
                max_seq_len=args.max_seq_len,
                bfp8_classes=bfp8_classes,
                rep_shared_bfp8=rep_shared,
                q4_weights_path=q4_weights,
                warmup=not args.no_warmup,
            )
        return run_protocol_loop(adapter, sys.stdin, proto_out)
    finally:
        if adapter is not None:
            print("[ttmx.engine] closing adapter cleanly...", file=sys.stderr, flush=True)
            adapter.close()
        proto_out.close()


if __name__ == "__main__":
    raise SystemExit(main())
