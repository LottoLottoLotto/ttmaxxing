#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Where the time of a batched decode step goes, on the cards and on the host, in an 8-slot server.

    run_batched_step_probe.py --fast-prefill --out raw/batched_step_probe.json

host     8 users decode real prompts, sampled. For steps with all 8: the time before the trace is launched, the launch, the
         wait for the result, choosing the tokens, and the time between two steps. In six situations with the same tokens:
           nobody reads      the tokens wait in their queues until everything is over
           engine            one thread per user takes its tokens, without text or HTTP
           http              chat streams over HTTP to a client in another process: what users get
           http, short GIL   the same, with Python's switch interval at 0.1 ms instead of 5
           http, both        and each token turned into text once, not the whole answer again for every token
           http, late        as `http`, but the tokens of a step go to their streams only when the next step has been
                             launched, so that text and sockets are handled while the cards work
         ttnn calls free Python's global lock and must wait to get it back while another thread runs. What `http` adds
         before the launch, compared with `nobody reads`, is that waiting.
device   Each part of the step as a trace of its own, on the inputs that every layer had in a real step, for prompts of
         less than 2,048 tokens and for long ones (every position of the KV pool is scored). A line `without x` leaves out
         one kernel; the difference is what it costs. The parts must add up to about the whole step.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import patch

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking
for name in ("TTMX_BATCHED_MINP", "TTMX_FUSED_KV_APPEND", "TTMX_PACK_LANES", "TTMX_COUPLED_DRAFTS"):
    os.environ.setdefault(name, "1")

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import ttmx.api.server as server_module  # noqa: E402
import ttmx.blocks.dsa as dsa_module  # noqa: E402
from ttmx.api.server import InProcessEngine, TTMXHTTPServer  # noqa: E402
from ttmx.blocks.ops import all_gather_tp, all_reduce_tp  # noqa: E402
from ttmx.core.chunk_plan import prefill_chunks  # noqa: E402
from ttmx.core.fast_prefill import enable_fast_prefill  # noqa: E402
from ttmx.core.interfaces import SamplingConfig, StepCmd  # noqa: E402
from ttmx.kernels.k1_moe import NemoChonkBatchedExperts  # noqa: E402
from ttmx.kernels.k2_gdp import NemoChonkGDPSuper  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15  # noqa: E402
from ttmx.tests.run_batched_decode_flag_gate import PROMPTS  # noqa: E402

USERS = 8
SAMPLING = dict(temperature=1.0, min_p=0.005)
median = lambda xs: round(statistics.median(xs), 3) if xs else None


# --- the host's side ---

class Clock:
    """Time stamps of every batched step."""

    def __init__(self, adapter: NemoChonkAdapter) -> None:
        self.adapter, self.steps, self.now = adapter, [], None

    @contextlib.contextmanager
    def running(self):
        step, execute, read = self.adapter.decode_step, self.adapter.sess.execute_trace, ttnn.to_torch
        self.steps = []

        def decode_step(cmd):
            self.now = {"users": len(cmd.slot_ids), "start": time.perf_counter()}
            out = step(cmd)
            self.now["end"] = time.perf_counter()
            self.steps.append(self.now)
            self.now = None
            return out

        def execute_trace(*a, **k):
            if self.now is not None:
                self.now["launch"] = time.perf_counter()
            out = execute(*a, **k)
            if self.now is not None:
                self.now["launched"] = time.perf_counter()
                LateQueue.deliver()
            return out

        def to_torch(*a, **k):
            out = read(*a, **k)
            if self.now is not None and "launched" in self.now:
                self.now["read"] = time.perf_counter()
            return out

        with patch.object(self.adapter, "decode_step", decode_step), patch.object(self.adapter.sess, "execute_trace", execute_trace), \
                patch.object(ttnn, "to_torch", to_torch):
            yield

    def result(self) -> Dict[str, Any]:
        rows = [(a, b) for a, b in zip(self.steps, self.steps[1:]) if a["users"] == b["users"] == USERS and "read" in a]
        ms = lambda x, y: median([(a[y] - a[x]) * 1e3 for a, _ in rows])
        whole = [(b["start"] - a["start"]) * 1e3 for a, b in rows]
        return {
            "steps": len(rows), "before_launch": ms("start", "launch"), "launch": ms("launch", "launched"),
            "wait_and_read": ms("launched", "read"), "choose": ms("read", "end"),
            "between_steps": median([(b["start"] - a["end"]) * 1e3 for a, b in rows]),
            "step": median(whole), "step_mean": round(statistics.fmean(whole), 3) if whole else None,
            "tok_s_all_users": round(USERS * 1e3 / statistics.fmean(whole), 1) if whole else None,
        }


CLIENT = """
import json, socket, sys, threading
port, tokens, prompts = int(sys.argv[1]), int(sys.argv[2]), json.loads(sys.argv[3])
def ask(i):
    body = json.dumps({"messages": [{"role": "user", "content": prompts[i]}], "max_tokens": tokens, "stream": True, "seed": i,
                       "prefix_reuse": False, **json.loads(sys.argv[4])}).encode()
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\\r\\nHost: x\\r\\nContent-Type: application/json\\r\\nConnection: close\\r\\n"
              + b"Content-Length: %d\\r\\n\\r\\n" % len(body) + body)
    data = b""
    while block := s.recv(65536):
        data += block
    assert b"200 OK" in data[:40] and b'"error"' not in data, data[:500]
    assert data.count(b"data: ") > 10, "the stream had no text"
threads = [threading.Thread(target=ask, args=(i,)) for i in range(len(prompts))]
[t.start() for t in threads]; [t.join() for t in threads]
"""


class LateQueue(queue.Queue):
    """A request's queue whose tokens wait for the launch of the next step. Everything else delivers what waits."""

    waiting: List[Tuple["LateQueue", Any]] = []
    put_now = queue.Queue.put  # `queue.Queue` itself is replaced by this class while it is in use

    def put(self, item: Any, *a: Any, **k: Any) -> None:
        if item is not None and item[0] == "tok":
            self.waiting.append((self, item))
        else:
            self.deliver()
            self.put_now(item, *a, **k)

    @classmethod
    def deliver(cls) -> None:
        waiting, cls.waiting = cls.waiting, []
        for q, item in waiting:
            q.put_now(item)


class OncePerToken:
    """The tokenizer, but a stream's answer is not decoded again from its start for every token."""

    def __init__(self, tok: FastTekkenV15) -> None:
        self._tok, self._seen = tok, threading.local()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tok, name)

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        n, text = getattr(self._seen, "state", (0, ""))
        if n > len(ids):
            n, text = 0, ""
        text += self._tok.decode(ids[n:], skip_special_tokens)
        self._seen.state = (len(ids), text)
        return text


def host_side(engine: InProcessEngine, tok: FastTekkenV15, tokens: int, save: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
    clock, out = Clock(engine.adapter), {}
    prompts = [tok.format_chat([{"role": "user", "content": p}]) for p in PROMPTS]

    def in_process(read_at_once: bool) -> None:
        over = threading.Barrier(USERS)

        def ask(i: int) -> None:
            stream = engine.generate(prompts[i], tokens, seed=i, prefix_reuse=False, **SAMPLING)
            next(stream)
            if not read_at_once:
                while engine._sched.active:
                    time.sleep(0.05)
            for _ in stream:
                pass
            over.wait(60.0)

        threads = [threading.Thread(target=ask, args=(i,), daemon=True) for i in range(USERS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(600.0)

    def over_http(tokenizer: Any) -> None:
        server = TTMXHTTPServer(("127.0.0.1", 0), engine, tokenizer, "nemochonk")
        server.RequestHandlerClass.log_message = lambda *a: None
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            subprocess.run([sys.executable, "-c", CLIENT, str(server.server_address[1]), str(tokens), json.dumps(PROMPTS),
                            json.dumps(SAMPLING)], check=True, timeout=600)
        finally:
            server.shutdown()

    def late(go: Callable[[], None]) -> None:
        with patch.object(server_module.queue, "Queue", LateQueue):
            go()

    situations = {
        "nobody reads": (lambda: in_process(False), 0.005), "engine": (lambda: in_process(True), 0.005),
        "http": (lambda: over_http(tok), 0.005), "http, short GIL": (lambda: over_http(tok), 0.0001),
        "http, both": (lambda: over_http(OncePerToken(tok)), 0.0001), "http, late": (lambda: late(lambda: over_http(tok)), 0.005),
    }
    normal = sys.getswitchinterval()
    for name, (go, interval) in situations.items():
        sys.setswitchinterval(interval)
        try:
            with clock.running():
                go()
        finally:
            sys.setswitchinterval(normal)
        out[name] = clock.result()
        save(out)
        print(f"[step-probe] host, {name}: {json.dumps(out[name])}", flush=True)
    return out


# --- the cards' side ---

class Parts:
    """The parts of the decode graph of B users, each on inputs of its own that a real step has left."""

    def __init__(self, adapter: NemoChonkAdapter, B: int, tier: int) -> None:
        self.r, self.m, self.sess, self.md = adapter._batched, adapter.model, adapter.sess, adapter.model.md
        self.B, self.tier, self.vb = B, tier, adapter._batched.bufs[B]
        self.inputs: Dict[Tuple[str, int], Tuple[Any, ...]] = {}
        self.experts: List[int] = []
        self.delta: Optional[Any] = None

    def record(self) -> None:
        """Run the step once more, untraced, and keep a copy of what goes into every layer."""
        def keep(layer: Any, method: str, key: Tuple[str, int], count: int):
            real = getattr(layer, method)

            def call(*args, **kw):
                self.inputs[key] = tuple(ttnn.clone(t) for t in args[:count])
                out = real(*args, **kw)
                if key[0] == "moe":
                    if self.delta is None:
                        self.delta = ttnn.clone(out)
                    chosen = ttnn.to_torch(ttnn.get_device_tensors(self.r.k1_bufs[self.B]["sel"])[0]).reshape(-1)
                    self.experts.append(int(chosen[-1]) & 0xFFFF)
                return out
            return patch.object(layer, method, call)

        with contextlib.ExitStack() as stack:
            for blk in self.m.blocks:
                if blk.mixer_type == "M":
                    stack.enter_context(keep(self.m.mixers[blk.mixer_idx], "forward_d3_batched_inplace", ("gdp", blk.mixer_idx), 1))
                else:
                    stack.enter_context(keep(self.m.mixers[blk.mixer_idx], "forward_sparse_decode_inplace", ("dsa", blk.mixer_idx), 1))
                if blk.ffn_type == "E":
                    stack.enter_context(keep(self.m.ffns[blk.ffn_idx], "forward_k1_verify_M_inplace", ("moe", blk.ffn_idx), 2))
                elif blk.ffn_idx is not None:
                    stack.enter_context(keep(self.m.ffns[blk.ffn_idx], "forward", ("dense", blk.ffn_idx), 1))
            self.whole()
        ttnn.synchronize_device(self.md)

    # the graphs, as in `_run_batched_graph`

    def whole(self) -> None:
        self.r._run_batched_graph(self.B, self.tier)

    def of(self, kind: str) -> List[Tuple[int, Tuple[Any, ...]]]:
        return [(i, x) for (k, i), x in self.inputs.items() if k == kind]

    def embed(self) -> None:
        sh = ttnn.embedding(self.vb["toks"], self.m.emb_w, layout=ttnn.TILE_LAYOUT)
        x = ttnn.reshape(sh, (1, 1, self.B, 768)); sh.deallocate(False)
        b16 = all_gather_tp(x, dim=3)
        f32 = ttnn.typecast(b16, ttnn.float32); b16.deallocate(True)
        for s in self.vb["streams"]:
            ttnn.copy(f32, s)
        f32.deallocate(True)

    def norms(self) -> None:
        m, k, streams, d = self.m, self.r.d2_k[self.B], self.vb["streams"], self.delta
        k["r1"].run(streams, m.attn_norm_w[m.blocks[0].mixer_idx], k["in0"], m.attn_read_facs[m.blocks[0].mixer_idx])
        facs = m.attn_write_facs[m.blocks[0].mixer_idx]
        for i, blk in enumerate(m.blocks):
            mi, fi = blk.mixer_idx, blk.ffn_idx
            if i and blk.ffn_type == "E":
                k["w2"].run(streams, m.attn_norm_w[mi], k["in0"], m.attn_read_facs[mi], delta=d, write_facs=facs,
                            w1=m.sc_norm_w[fi], out1=k["in1"], r1_facs=m.sc_read_facs[fi])
            elif i:
                k["w1"].run(streams, m.attn_norm_w[mi], k["in0"], m.attn_read_facs[mi], delta=d, write_facs=facs)
            facs = m.attn_write_facs[mi]
            if fi is not None:
                k["w1"].run(streams, m.ffn_norm_w[fi], k["in0"], m.ffn_read_facs[fi], delta=d, write_facs=facs)
                facs = m.ffn_write_facs[fi]
        k["w1"].run(streams, m.final_norm_w, self.vb["h_norm"], m.readout_facs, delta=d, write_facs=facs)

    def gdp(self) -> None:
        r, vb = self.r, self.vb
        for mi, (x,) in self.of("gdp"):
            self.m.mixers[mi].forward_d3_batched_inplace(
                x, r.gdp_S_pool[mi], r.gdp_conv_pool[mi], vb["slot_ids"], self.B, r.max_slots, r.k2_bufs[self.B]).deallocate(False)

    def dsa(self) -> None:
        r, vb = self.r, self.vb
        for mi, (x,) in self.of("dsa"):
            self.m.mixers[mi].forward_sparse_decode_inplace(
                x, r.dsa_k_pool[mi], r.dsa_v_pool[mi], r.dsa_idx_k_pool[mi], self.B, vb["pos_list"], vb["pt_rows"], vb["pos_B"],
                vb["pt_B"], r.lc1_bufs[self.B], kv_len_limit=2048 if self.tier <= 2048 else None, layer_key=mi,
                fused_append=r.use_fused_append).deallocate(False)

    def moe(self) -> None:
        for fi, (a, b) in self.of("moe"):
            self.m.ffns[fi].forward_k1_verify_M_inplace(a, b, self.B, self.r.k1_bufs[self.B]).deallocate(False)

    def dense(self) -> None:
        for fi, (x,) in self.of("dense"):
            self.m.ffns[fi].forward(x, cr2_k=self.r.cr2_dense_k[self.B], cr2_out=self.r.cr2_dense_out[self.B]).deallocate(False)

    def head(self) -> None:
        logits = ttnn.linear(self.vb["h_norm"], self.m.lm_head_w, dtype=ttnn.float32, program_config=self.m.pc_lm_head,
                             compute_kernel_config=self.m.cfgs["hifi4_fp32"])
        self.vb["pick_k"].run(logits, self.vb["pick_out"])
        ttnn.copy(logits, self.vb["logits"])
        logits.deallocate(True)

    def reduces(self) -> None:
        """The all-reduces that the other parts contain: two per MoE layer, one per other layer."""
        l1 = dict(num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=False)
        narrow = self.r.k1_bufs[self.B]["out"]
        for blk in self.m.blocks:
            all_reduce_tp(self.delta, **l1).deallocate(False)
            if blk.ffn_type == "E":
                all_reduce_tp(narrow, **l1).deallocate(False)
            if blk.ffn_idx is not None:
                all_reduce_tp(self.delta, **l1).deallocate(False)

    def ms(self, name: str, graph: Callable[[], None], repeats: int = 12) -> float:
        graph()  # compile
        ttnn.synchronize_device(self.md)
        with self.sess.capture_trace(name):
            graph()
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(repeats):
                self.sess.execute_trace(name, blocking=False)
            ttnn.synchronize_device(self.md)
            times.append((time.perf_counter() - t0) * 1e3 / repeats)
        self.sess.release_trace(name)
        return min(times)

    def measure(self) -> Dict[str, Any]:
        nothing = lambda *a, **k: None
        without = {
            "gdp": {"its kernel": (NemoChonkGDPSuper, "run")},
            "moe": {"experts": (NemoChonkBatchedExperts, "run")},
            "dsa": {"gather": (dsa_module, "run_sparse_kv_gather"), "append": (dsa_module, "append_kv_rows"),
                    **({"top-k": (dsa_module, "run_dsa_topk_pipeline")} if self.tier > 2048 else {})},
        }
        parts, inside = {}, {}
        whole = self.ms("probe_whole", self.whole)
        for part in ("embed", "norms", "gdp", "dsa", "moe", "dense", "head"):
            graph = getattr(self, part)
            parts[part] = self.ms(f"probe_{part}", graph)
            for what, (owner, attribute) in without.get(part, {}).items():
                with patch.object(owner, attribute, nothing):
                    inside[f"{part}: {what}"] = round(parts[part] - self.ms("probe_without", graph), 3)
        inside["all: all-reduces"] = round(self.ms("probe_reduces", self.reduces), 3)
        return {
            "whole": round(whole, 3), "parts": {k: round(v, 3) for k, v in parts.items()}, "sum_of_parts": round(sum(parts.values()), 3),
            "inside_parts": inside, "distinct_experts_per_layer": round(statistics.fmean(self.experts), 1),
        }

    def free(self) -> None:
        for tensors in self.inputs.values():
            for t in tensors:
                t.deallocate(True)
        self.delta.deallocate(True)


def real_steps(adapter: NemoChonkAdapter, prompts: List[List[int]], steps: int) -> None:
    """Prefill one user per prompt and decode together, untraced. The buffers of the last step keep what it was given."""
    sampling = [SamplingConfig(seed=i, spec_k=0, **SAMPLING) for i in range(len(prompts))]
    tables, last, free = [], [], 1
    for slot, text in enumerate(prompts):
        n = (len(text) + steps) // 64 + 1
        tables.append(tuple(range(free, free + n)))
        free += n
        adapter.prepare_blocks(tables[-1])
        for start, stop, _ in prefill_chunks(0, len(text)):
            token, _ = adapter.prefill_chunk(slot, text[start:stop], start, tables[-1], sampling[slot], is_final=stop == len(text),
                                             full_prompt_ids=text)
        last.append(token)
    slots = tuple(range(len(prompts)))
    for i in range(steps):
        out = adapter.decode_step(StepCmd(
            mode="plain_untraced", slot_ids=slots, token_ids=tuple(last), logical_pos=tuple(len(p) + i for p in prompts),
            block_tables=tuple(tables), sampling=tuple(sampling)))
        last = [tokens[0] for tokens in out.emitted_tokens]


def device_side(adapter: NemoChonkAdapter, tok: FastTekkenV15, buckets: List[int], long_tokens: int, save: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
    """The engine must be idle. Its traces are released, because the probe compiles programs and captures its own."""
    adapter._batched.release_all_traces()
    adapter.sess.release_all_traces()
    text = tok.encode_text((ROOT / "ttmx" / "api" / "server.py").read_text())
    short = [tok.format_chat([{"role": "user", "content": p}]) for p in PROMPTS]
    long = [[1, 3, *text[i * 700 : i * 700 + long_tokens], 4] for i in range(USERS)]
    out: Dict[str, Any] = {}
    for B in buckets:
        for name, tier, prompts in (("short", adapter._batched.kv_tiers[0], short),
                                    (f"{long_tokens} tokens", adapter._batched.kv_tiers[-1], long)):
            real_steps(adapter, prompts[:B], steps=12)
            parts = Parts(adapter, B, tier)
            parts.record()
            row = out[f"{B} users, {name}"] = parts.measure()
            parts.free()
            for slot in range(B):
                adapter.reset_slot(slot)
            save(out)
            print(f"[step-probe] device, {B} users, {name}: {json.dumps(row)}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--long-tokens", type=int, default=6000)
    ap.add_argument("--buckets", type=int, nargs="+", default=[8, 4])
    ap.add_argument("--fast-prefill", action="store_true")
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default=str(ROOT / "raw" / "batched_step_probe.json"))
    args = ap.parse_args()
    if args.fast_prefill:
        enable_fast_prefill()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"load_average": os.getloadavg()}

    def save(key: str, value: Any) -> None:
        res[key] = value
        path.write_text(json.dumps(res, indent=2))

    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    tok = FastTekkenV15(model_dir / "tekken.json")
    adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=args.max_seq_len,
                               max_slots=USERS)
    engine = InProcessEngine(adapter, total_slots=USERS, prefix_cache_gb=0)
    try:
        save("flags", adapter.loaded_runtime_info()["flags"])
        save("host_ms", host_side(engine, tok, args.tokens, lambda rows: save("host_ms", rows)))
        save("device_ms", device_side(adapter, tok, args.buckets, args.long_tokens, lambda rows: save("device_ms", rows)))
    finally:
        engine.close()
    alone, http = res["host_ms"]["nobody reads"], res["host_ms"]["http"]
    if alone["step"] and http["step"]:
        print(f"[step-probe] a step takes {alone['step']} ms if nobody reads and {http['step']} ms over HTTP -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
