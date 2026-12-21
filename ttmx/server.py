# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
# HTTP/1.1 + Strata engine protocol client adapted from Strata serve/server.py
# (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors).
"""Host-side HTTP server for TTMaxxing (ttmx) talking to the resident ttmx.engine over stdin/stdout."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from nemochonk_tt.tekken_fast import FastTekkenV15
from ttmx import __version__

EOS_ID = 2


class EngineClient:
    """Drives a resident ttmx.engine subprocess over Strata's stdin/stdout line protocol."""

    def __init__(self, cmd: List[str], env: Optional[Dict[str, str]] = None, ready_timeout_s: float = 300.0) -> None:
        self.cmd = list(cmd)
        self.env = env
        self.lock = threading.Lock()
        self.info: Dict[str, str] = {}
        self.max_ctx: int = 0
        self.can_stop: bool = False
        self.ready: bool = False
        self.requests_served: int = 0
        self._closed: bool = False

        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=self.env,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._wait_ready(ready_timeout_s)

    def _wait_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        assert self.proc.stdout is not None
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"ttmx.engine exited before READY (rc={rc})")
            s = line.strip()
            if s.startswith("INFO "):
                for part in s[5:].split():
                    if "=" in part:
                        k, v = part.split("=", 1)
                        self.info[k] = v
            elif s.startswith("READY "):
                parts = s.split()
                self.max_ctx = int(parts[1])
                self.can_stop = ("stop" in parts[2:])
                self.ready = True
                return
        raise TimeoutError(f"ttmx.engine did not emit READY within {timeout_s}s")

    def generate(
        self,
        prompt_ids: List[int],
        max_new: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        min_p: float = 0.005,
        seed: int = 42,
        spec_k: int = -1,
        prefix_reuse: bool = True,
        tenant_id: str = "default",
    ) -> Iterator[Tuple[str, Any]]:
        """Yields ('reused', int), ('pp', dict), ('tok', int), ('done', dict) under exclusive lock."""
        assert self.proc.stdin is not None and self.proc.stdout is not None
        with self.lock:
            if self._closed or self.proc.poll() is not None:
                raise RuntimeError("ttmx.engine is not running")
            ids_str = ",".join(str(int(t)) for t in prompt_ids)
            pr_flag = "1" if prefix_reuse else "0"
            cmd = (
                f"GEN {int(max_new)} temp={temperature} top_p={top_p} min_p={min_p} "
                f"seed={int(seed)} spec_k={int(spec_k)} prefix_reuse={pr_flag} tenant={tenant_id} {ids_str}\n"
            )
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()

            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("ttmx.engine closed stdout mid-request")
                s = line.strip()
                if s.startswith("T "):
                    yield ("tok", int(s[2:]))
                elif s.startswith("REUSED "):
                    yield ("reused", int(s[7:]))
                elif s.startswith("PP "):
                    parts = s.split()
                    yield ("pp", {"reached": int(parts[1]), "total": int(parts[2]), "ms": float(parts[3]), "tok_s": float(parts[4])})
                elif s.startswith("DONE "):
                    parts = s.split()
                    self.requests_served += 1
                    yield (
                        "done",
                        {
                            "generated": int(parts[1]),
                            "prompt_len": int(parts[2]),
                            "prompt_ms": float(parts[3]),
                            "decode_ms": float(parts[4]),
                            "finish_reason": parts[5],
                            "accepted": int(parts[6]),
                            "drafted": int(parts[7]),
                            "reused": int(parts[8]),
                            "device_decode_ms": float(parts[9]) if len(parts) > 9 else float(parts[4]),
                            "cycles": int(parts[10]) if len(parts) > 10 else max(0, int(parts[1]) - 1),
                        },
                    )
                    return
                elif s.startswith("ERR "):
                    raise RuntimeError(s[4:])

    def close(self, timeout_s: float = 60.0) -> None:
        if self._closed:
            return
        self._closed = True
        self.ready = False
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=30.0)


class TTMXHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: Tuple[str, int], engine: EngineClient, tok: FastTekkenV15, model_name: str) -> None:
        self.engine = engine
        self.tok = tok
        self.model_name = model_name
        super().__init__(addr, _Handler)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[ttmx.http] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        srv: TTMXHTTPServer = self.server  # type: ignore[assignment]
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/health":
            if not srv.engine.ready:
                self._send_json(503, {"status": "starting"})
                return
            self._send_json(
                200,
                {
                    "status": "ok",
                    "engine": "ttmx",
                    "version": __version__,
                    "model": srv.model_name,
                    "max_seq_len": srv.engine.max_ctx,
                    "startup_s": float(srv.engine.info.get("startup_s", "0.0")),
                    "requests_served": srv.engine.requests_served,
                },
            )
            return
        if path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": srv.model_name,
                            "object": "model",
                            "owned_by": "local",
                            "max_model_len": srv.engine.max_ctx,
                        }
                    ],
                },
            )
            return
        if path == "/slots":
            self._send_json(200, {"slots": [{"id": 0, "state": "idle" if not srv.engine.lock.locked() else "busy"}]})
            return
        if path == "/metrics":
            txt = (
                f"ttmx_requests_served_total {srv.engine.requests_served}\n"
                f"ttmx_max_model_len {srv.engine.max_ctx}\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(txt)))
            self.end_headers()
            self.wfile.write(txt)
            return
        self._send_json(404, {"error": {"message": f"unknown path {path}"}})

    def do_POST(self) -> None:
        srv: TTMXHTTPServer = self.server  # type: ignore[assignment]
        path = self.path.split("?", 1)[0].rstrip("/")
        if path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": f"unknown path {path}"}})
            return
        if not srv.engine.ready:
            self._send_json(503, {"error": {"message": "engine not ready"}})
            return

        length = int(self.headers.get("Content-Length", "0"))
        try:
            req = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"invalid JSON: {exc}"}})
            return

        t_req0 = time.perf_counter()
        if req.get("prompt_token_ids") is not None:
            prompt_ids = [int(x) for x in req["prompt_token_ids"]]
        else:
            msgs = req.get("messages") or []
            if not msgs:
                self._send_json(400, {"error": {"message": "Provide messages or prompt_token_ids"}})
                return
            prompt_ids = srv.tok.format_chat(msgs, reasoning_effort=req.get("reasoning_effort", "medium"))
        t_tok_ms = (time.perf_counter() - t_req0) * 1000.0

        max_tokens = int(req.get("max_tokens", 512))
        if len(prompt_ids) < 2 or len(prompt_ids) + max_tokens > srv.engine.max_ctx:
            self._send_json(
                400,
                {"error": {"message": f"invalid prompt ({len(prompt_ids)}) + max_tokens ({max_tokens}) vs max_ctx={srv.engine.max_ctx}"}},
            )
            return

        temperature = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 1.0))
        min_p = float(req.get("min_p", 0.005))
        seed = int(req.get("seed", 42))
        spec_k = -1 if req.get("spec_k") is None else int(req["spec_k"])
        prefix_reuse = bool(req.get("prefix_reuse", True))
        stream = bool(req.get("stream", False))
        tenant_id = self.headers.get("X-EMX-Tenant", "default").strip() or "default"
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

        if stream:
            self._handle_stream(
                srv, req_id, prompt_ids, max_tokens, temperature, top_p, min_p, seed, spec_k, prefix_reuse, tenant_id
            )
            return

        generated: List[int] = []
        done_meta: Dict[str, Any] = {}
        ttft_ms = 0.0
        t_first_tok = 0.0
        try:
            for kind, val in srv.engine.generate(
                prompt_ids,
                max_tokens,
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
                seed=seed,
                spec_k=spec_k,
                prefix_reuse=prefix_reuse,
                tenant_id=tenant_id,
            ):
                if kind == "tok":
                    if not generated:
                        t_first_tok = time.perf_counter()
                        ttft_ms = (t_first_tok - t_req0) * 1000.0
                    generated.append(int(val))
                elif kind == "done":
                    done_meta = val
        except Exception as exc:
            self._send_json(500, {"error": {"message": str(exc)}})
            return

        t_end = time.perf_counter()
        wall_decode_ms = (t_end - t_first_tok) * 1000.0 if t_first_tok > 0 else 0.0
        think_ids, final_ids = srv.tok.split_thinking_and_final(generated)
        content_full = srv.tok.decode(generated, skip_special_tokens=True)
        reasoning_text = srv.tok.decode(think_ids, skip_special_tokens=True)
        final_text = srv.tok.decode(final_ids, skip_special_tokens=True)

        n_gen = len(generated)
        n_dec = max(n_gen - 1, 0)
        engine_dec_ms = float(done_meta.get("decode_ms", 0.0))
        dev_dec_ms = float(done_meta.get("device_decode_ms", engine_dec_ms))
        cycles = int(done_meta.get("cycles", 0))
        reused = int(done_meta.get("reused", 0))

        self._send_json(
            200,
            {
                "id": req_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": srv.model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": final_text if final_ids else content_full,
                            "reasoning_content": reasoning_text,
                        },
                        "finish_reason": done_meta.get("finish_reason", "length"),
                    }
                ],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": n_gen,
                    "total_tokens": len(prompt_ids) + n_gen,
                    "prompt_tokens_details": {"cached_tokens": reused},
                    "prefix_reused_tokens": reused,
                },
                "token_ids": generated,
                "timings": {
                    "tokenize_ms": round(t_tok_ms, 2),
                    "prefill_ms": round(float(done_meta.get("prompt_ms", 0.0)), 2),
                    "ttft_ms": round(ttft_ms, 2),
                    "decode_ms": round(engine_dec_ms, 2),
                    "device_decode_ms": round(dev_dec_ms, 2),
                    "wall_decode_ms": round(wall_decode_ms, 2),
                    "host_loop_ms_per_cycle": round((wall_decode_ms - dev_dec_ms) / max(cycles, 1), 3) if cycles else 0.0,
                    "cycles": cycles,
                    "accepted": int(done_meta.get("accepted", 0)),
                    "drafted": int(done_meta.get("drafted", 0)),
                    "decode_tok_s": round(n_dec / (engine_dec_ms / 1000.0), 2) if engine_dec_ms > 0 and n_dec > 0 else 0.0,
                    "wall_decode_tok_s": round(n_dec / (wall_decode_ms / 1000.0), 2) if wall_decode_ms > 0 and n_dec > 0 else 0.0,
                },
            },
        )

    def _handle_stream(
        self,
        srv: TTMXHTTPServer,
        req_id: str,
        prompt_ids: List[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        min_p: float,
        seed: int,
        spec_k: int,
        prefix_reuse: bool,
        tenant_id: str,
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def _sse(payload: Dict[str, Any]) -> None:
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
            self.wfile.flush()

        generated: List[int] = []
        done_meta: Dict[str, Any] = {}
        prev_text = ""
        for kind, val in srv.engine.generate(
            prompt_ids,
            max_tokens,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            seed=seed,
            spec_k=spec_k,
            prefix_reuse=prefix_reuse,
            tenant_id=tenant_id,
        ):
            if kind == "tok":
                generated.append(int(val))
                full_text = srv.tok.decode(generated, skip_special_tokens=True)
                delta = full_text[len(prev_text) :]
                prev_text = full_text
                if delta:
                    _sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": srv.model_name,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }
                    )
            elif kind == "done":
                done_meta = val

        reused = int(done_meta.get("reused", 0))
        _sse(
            {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": srv.model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": done_meta.get("finish_reason", "length")}],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(generated),
                    "total_tokens": len(prompt_ids) + len(generated),
                    "prompt_tokens_details": {"cached_tokens": reused},
                },
            }
        )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def serve_forever(
    host: str,
    port: int,
    engine_cmd: List[str],
    tekken_path: Path,
    model_name: str = "NemoChonk-Nano-95B-A7B-Preview",
    env: Optional[Dict[str, str]] = None,
) -> int:
    tok = FastTekkenV15(tekken_path)
    engine = EngineClient(engine_cmd, env=env)
    httpd = TTMXHTTPServer((host, port), engine, tok, model_name=model_name)

    def _shutdown(signum, frame) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(f"ttmx server READY on http://{host}:{port} (model={model_name}, max_ctx={engine.max_ctx})", flush=True)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        engine.close()
    return 0
