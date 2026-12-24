# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
# Engine stdin/stdout protocol adapted from Strata (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors).
"""Strata-compatible stdin/stdout engine protocol loop (depends ONLY on ttmx.core)."""
from __future__ import annotations

import json
import queue
import signal
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from ttmx import __version__
from ttmx.core.chunk_plan import takes_guess
from ttmx.core.interfaces import SamplingConfig, StepCmd, TTModelAdapter
from ttmx.core.kv_pool import KVBlockPool
from ttmx.core.prefix_store import DEFAULT_BUDGET_GB, PrefixCache, PrefixStore
from ttmx.core.requests import check_size, check_tokens, finite


def parse_gen_line(line: str) -> Tuple[int, Dict[str, str], List[int]]:
    parts = line.strip().split()
    if len(parts) < 3 or parts[0] != "GEN":
        raise ValueError(f"bad GEN command: {line!r}")
    max_new = int(parts[1])
    kv: Dict[str, str] = {}
    for tok in parts[2:-1]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    prompt_ids = [int(x) for x in parts[-1].split(",") if x]
    return max_new, kv, prompt_ids


def run_protocol_loop(adapter: TTModelAdapter, proto_in, proto_out, *, prefix_cache_gb: float = DEFAULT_BUDGET_GB) -> int:
    info = adapter.describe()
    eos_set = set(info.eos_token_ids)
    max_ctx = info.max_ctx
    kv_pool = KVBlockPool(
        num_blocks=max(64, (max_ctx + info.kv_block_size - 1) // info.kv_block_size + 4),
        block_size=info.kv_block_size,
        assert_ownership=True,
    )
    prefixes = PrefixCache(PrefixStore(int(prefix_cache_gb * 1e9) if adapter.supports_prefix_cache else 0), adapter, kv_pool)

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

    threading.Thread(target=_reader, name="ttmx-proto-reader", daemon=True).start()

    startup_s = getattr(adapter, "startup_s", 0.0)
    rt_fn = getattr(adapter, "loaded_runtime_info", None)
    rt = rt_fn() if callable(rt_fn) else {}
    rt_prec = str(rt.get("precision", getattr(adapter, "precision", "unknown")))
    rt_cls = ",".join(str(c) for c in rt.get("bfp8_classes", [])) or "none"
    rt_sha = str(rt.get("weight_override_sha256") or "none")
    rt_slots = int(rt.get("total_slots", 1))
    rt_ver = str(rt.get("ttnn_version", "unknown"))
    rt_pin = str(rt.get("tt_metal_pin", "unknown"))
    _emit(
        f"INFO engine={__version__} model={info.model_id} startup_s={startup_s:.2f} "
        f"spec_max={info.max_draft_k} vocab_size={info.vocab_size} precision={rt_prec} bfp8_classes={rt_cls} "
        f"weight_override_sha256={rt_sha} total_slots={rt_slots} "
        f"ttnn_version={rt_ver} tt_metal_pin={rt_pin} "
        f"flags={json.dumps(rt.get('flags', {}), separators=(',', ':'))}"
    )
    _emit(f"READY {max_ctx} stop")

    req_counter = 0
    while not quit_flag.is_set():
        while cmd_q.empty() and prefixes.save_slice(urgent=True):
            pass
        line = cmd_q.get()
        if line is None:
            break
        if line.startswith("EVICT "):
            tenant = line.split(None, 1)[1].strip()
            n_s = prefixes.evict_tenant(tenant)
            n_b = kv_pool.evict_tenant(tenant)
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
            max_new, kv, prompt_ids = parse_gen_line(line)
            check_size(len(prompt_ids), max_new, max_ctx)
            check_tokens(prompt_ids, info.vocab_size)
            check_tokens([int(kv["guess"])] if "guess" in kv else [], info.vocab_size, "the guess")
            if int(kv.get("top_k", "0")) < 0:
                _emit("ERR top_k must be >= 0 (0 turns it off)")
                continue

            tenant_id = kv.get("tenant", "default")
            prefix_reuse = kv.get("prefix_reuse", "1") != "0"
            sampling = SamplingConfig(
                temperature=finite(kv.get("temp", kv.get("temperature", "0.0")), "temperature"),
                top_p=finite(kv.get("top_p", "1.0"), "top_p"),
                top_k=int(kv.get("top_k", "0")),
                min_p=finite(kv.get("min_p", "0.005"), "min_p"),
                seed=int(kv.get("seed", "42")),
                spec_k=int(kv.get("spec_k", "-1")),
            )

            guess = int(kv["guess"]) if "guess" in kv and adapter.takes_guesses and max_new >= 2 and takes_guess(len(prompt_ids)) else None
            while prefixes.save_slice(urgent=True):  # this request overwrites the rows of the last one
                pass
            need_blocks = (len(prompt_ids) + max_new + info.kv_block_size - 1) // info.kv_block_size
            if guess is not None:  # see InProcessEngine.generate
                prompt_ids = [*prompt_ids, guess]
            alloc_blocks = kv_pool.alloc_blocks(need_blocks, tenant_id, req_id)
            block_table = kv_pool.pad_block_table(alloc_blocks, need_blocks)
            kv_pool.assert_valid_step({req_id: (tenant_id, block_table, need_blocks)})

            t_pre0 = time.perf_counter()
            restore = prefixes.find(tenant_id, prompt_ids, alloc_blocks) if prefix_reuse else None
            reused = restore.prefix.cut if restore is not None else 0
            adapter.reset_slot(0)
            while restore is not None and restore.writes:
                prefixes.restore_slice(restore)
            cuts = prefixes.store.save_points(tenant_id, prompt_ids, reused) if prefix_reuse else ()

            def on_saved(cut: int, reads: List[Callable[[], Any]]) -> None:
                prefixes.start_save(tenant_id, prompt_ids, cut, alloc_blocks, reads)
                if cut != cuts[-1]:
                    prefixes.finish_state()  # the next one needs the buffer

            first_tok, chunk_info = adapter.prefill_chunk(
                0,
                prompt_ids[reused:],
                reused,
                block_table,
                sampling,
                is_final=True,
                full_prompt_ids=prompt_ids,
                prefix_state=restore.prefix.state if restore is not None else None,
                save_at=cuts,
                on_saved=on_saved,
                last_is_guess=guess is not None,
            )
            if guess is not None and chunk_info["before"] != guess:  # start over without it
                prefixes.finish_state()
                adapter.reset_slot(0)
                prompt_ids, guess, reused = prompt_ids[:-1], None, 0
                first_tok, _ = adapter.prefill_chunk(
                    0, prompt_ids, 0, block_table, sampling, is_final=True, full_prompt_ids=prompt_ids)
            _emit(f"REUSED {reused}")

            prompt_ms = (time.perf_counter() - t_pre0) * 1000.0
            pf_toks = max(1, len(prompt_ids) - reused)
            n_prompt = len(prompt_ids) - (guess is not None)
            _emit(f"PP {n_prompt} {n_prompt} {prompt_ms:.2f} {pf_toks / max(prompt_ms / 1000.0, 1e-6):.2f}")
            if guess is not None:
                _emit(f"T {guess}")
            _emit(f"T {first_tok}")

            generated = 1 if guess is None else 2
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
                prefixes.save_slice(urgent=False)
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
                f"DONE {generated} {n_prompt} {prompt_ms:.2f} {decode_ms:.2f} "
                f"{finish} {accepted_total} {drafted_total} {reused} {device_decode_ms:.2f} {cycles}"
            )
        except Exception as exc:
            print(f"[ttmx.protocol] error on {req_id}: {exc}", file=sys.stderr, flush=True)
            _emit("ERR " + " ".join(str(exc).split()))  # one line: the client takes the next ones for another answer
        finally:
            if alloc_blocks:
                kv_pool.release_blocks(alloc_blocks, req_id)

    return 0
