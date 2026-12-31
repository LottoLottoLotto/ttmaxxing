# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Native ttmx bare-metal DiffusionGemma backend & OpenAI HTTP/SSE server (Blackhole P150a)."""
from __future__ import annotations

import ctypes
import json
import os
import signal
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from ttmx.api.tools import (
    parse_assistant_output,
    prepare_messages_with_tools,
    validate_tool_choice_param,
    validate_tools_param,
)


class DgCGenStats(ctypes.Structure):
    _fields_ = [
        ("num_canvases", ctypes.c_uint32),
        ("total_steps", ctypes.c_uint32),
        ("num_tokens", ctypes.c_uint32),
        ("encode_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("tok_per_s", ctypes.c_double),
        ("last_wall_ms", ctypes.c_double),
        ("last_dev_ms", ctypes.c_double),
        ("sc_ms", ctypes.c_double),
        ("qkv_ms", ctypes.c_double),
        ("fa_ms", ctypes.c_double),
        ("o_ms", ctypes.c_double),
        ("mlp_ms", ctypes.c_double),
        ("moe_rtr_ms", ctypes.c_double),
        ("moe_exp_ms", ctypes.c_double),
        ("lmh_ms", ctypes.c_double),
    ]


DG_CANVAS_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_void_p)


def load_dg_lib(so_path: str):
    lib = ctypes.CDLL(so_path)
    lib.dg_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.dg_open.restype = ctypes.c_void_p
    lib.dg_close.argtypes = [ctypes.c_void_p]
    lib.dg_close.restype = None
    lib.dg_boot_ms.argtypes = [ctypes.c_void_p]
    lib.dg_boot_ms.restype = ctypes.c_double
    lib.dg_generate_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_int,
        DG_CANVAS_CB,
        ctypes.c_void_p,
        ctypes.POINTER(DgCGenStats),
    ]
    lib.dg_generate_stream.restype = ctypes.c_int
    return lib


class DiffusionEngine:
    def __init__(
        self,
        *,
        model_id: str,
        dgq_path: str,
        emb_path: str,
        hf_dir: str,
        so_path: str,
        kv_blocks: int = 4096,
        steps: int = 48,
        t_max: float = 0.8,
        t_min: float = 0.4,
        entropy_bound: float = 0.1,
        conf_thresh: float = 0.005,
        sse_chunk_tokens: int = 1,
    ):
        from transformers import AutoTokenizer  # type: ignore

        self.model_id = model_id
        self.kv_blocks = max(64, min(4096, int(kv_blocks)))
        self.max_ctx = self.kv_blocks * 64
        self.steps = steps
        self.t_max = t_max
        self.t_min = t_min
        self.entropy_bound = entropy_bound
        self.conf_thresh = conf_thresh
        self.sse_chunk_tokens = max(1, int(sse_chunk_tokens))

        self.tok = AutoTokenizer.from_pretrained(hf_dir, local_files_only=True)
        self.lib = load_dg_lib(so_path)
        self.h = self.lib.dg_open(dgq_path.encode(), emb_path.encode(), self.kv_blocks)
        if not self.h:
            raise RuntimeError(f"dg_open failed for {dgq_path}")
        self.boot_ms = float(self.lib.dg_boot_ms(self.h))
        self.lock = threading.Lock()
        self.running = 0
        self.waiting = 0
        self.req_seq = 0
        self.total_requests = 0
        self.total_prompt_tokens = 0
        self.total_gen_tokens = 0
        self.total_canvases = 0
        self.total_steps = 0
        self.last_step_ms = 0.0
        self.last_tok_per_s = 0.0

    def close(self) -> None:
        if self.h:
            self.lib.dg_close(self.h)
            self.h = None


def serve_diffusion(
    *,
    host: str,
    port: int,
    model_id: str,
    dgq_path: str,
    emb_path: str,
    hf_dir: str,
    so_path: str,
    kv_blocks: int = 4096,
    steps: int = 48,
    t_max: float = 0.8,
    t_min: float = 0.4,
    entropy_bound: float = 0.1,
    conf_thresh: float = 0.005,
    sse_chunk_tokens: int = 1,
    api_key: str = "",
) -> int:
    engine = DiffusionEngine(
        model_id=model_id,
        dgq_path=dgq_path,
        emb_path=emb_path,
        hf_dir=hf_dir,
        so_path=so_path,
        kv_blocks=kv_blocks,
        steps=steps,
        t_max=t_max,
        t_min=t_min,
        entropy_bound=entropy_bound,
        conf_thresh=conf_thresh,
        sse_chunk_tokens=sse_chunk_tokens,
    )
    print(
        f"ttmx diffusion server READY on http://{host}:{port} "
        f"(model={engine.model_id}, max_ctx={engine.max_ctx}, kv_blocks={engine.kv_blocks}, boot={engine.boot_ms:.1f}ms)",
        flush=True,
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[ttmx.http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "")
            if auth == f"Bearer {api_key}":
                return True
            self._send_json(401, {"error": {"message": "Unauthorized", "type": "authentication_error"}})
            return False

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "engine": "ttmx", "backend": "bare-metal", "mode": "diffusion"})
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": engine.model_id,
                        "object": "model",
                        "owned_by": "ttmx",
                        "max_model_len": engine.max_ctx,
                    }],
                })
            elif self.path == "/v1/diffusion/stats":
                self._send_json(200, {
                    "engine": "ttmx",
                    "backend": "bare-metal",
                    "model": engine.model_id,
                    "max_ctx": engine.max_ctx,
                    "boot_ms": round(engine.boot_ms, 2),
                    "total_requests": engine.total_requests,
                    "total_prompt_tokens": engine.total_prompt_tokens,
                    "total_gen_tokens": engine.total_gen_tokens,
                    "total_canvases": engine.total_canvases,
                    "total_steps": engine.total_steps,
                    "last_step_ms": round(engine.last_step_ms, 2),
                    "last_tok_per_s": round(engine.last_tok_per_s, 1),
                })
            elif self.path == "/metrics":
                txt = (
                    "# TYPE vllm:num_requests_running gauge\n"
                    f'vllm:num_requests_running{{model_name="{engine.model_id}"}} {engine.running}\n'
                    "# TYPE vllm:num_requests_waiting gauge\n"
                    f'vllm:num_requests_waiting{{model_name="{engine.model_id}"}} {engine.waiting}\n'
                    "# TYPE vllm:prompt_tokens_total counter\n"
                    f'vllm:prompt_tokens_total{{model_name="{engine.model_id}"}} {engine.total_prompt_tokens}\n'
                    "# TYPE vllm:generation_tokens_total counter\n"
                    f'vllm:generation_tokens_total{{model_name="{engine.model_id}"}} {engine.total_gen_tokens}\n'
                    "# TYPE ttmx:diffusion_steps_total counter\n"
                    f'ttmx:diffusion_steps_total{{model_name="{engine.model_id}"}} {engine.total_steps}\n'
                    "# TYPE ttmx:diffusion_canvases_total counter\n"
                    f'ttmx:diffusion_canvases_total{{model_name="{engine.model_id}"}} {engine.total_canvases}\n'
                    "# TYPE ttmx:last_step_ms gauge\n"
                    f'ttmx:last_step_ms{{model_name="{engine.model_id}"}} {engine.last_step_ms:.3f}\n'
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(txt)))
                self.end_headers()
                self.wfile.write(txt)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            cl = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(cl) if cl > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
                return

            if self.path == "/tokenize":
                text = req.get("prompt", "")
                if "messages" in req:
                    text = engine.tok.apply_chat_template(req["messages"], tokenize=False, add_generation_prompt=True)
                ids = engine.tok.encode(text, add_special_tokens=False)
                self._send_json(200, {"count": len(ids), "max_model_len": engine.max_ctx, "tokens": ids})
                return

            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self.send_error(404)
                return

            req_tools = req.get("tools")
            req_tool_choice = req.get("tool_choice")
            err = validate_tools_param(req_tools) or validate_tool_choice_param(req_tool_choice)
            if err:
                self._send_json(400, {"error": {"message": err, "type": "invalid_request_error"}})
                return

            is_chat = self.path == "/v1/chat/completions"
            if is_chat:
                msgs = req.get("messages", [])
                norm_msgs = prepare_messages_with_tools(msgs, tools=req_tools, tool_choice=req_tool_choice)
                text = engine.tok.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
                prompt_ids = engine.tok.encode(text, add_special_tokens=False)
            else:
                prompt_ids = engine.tok.encode(req.get("prompt", ""), add_special_tokens=True)

            if len(prompt_ids) >= engine.max_ctx - 256:
                self._send_json(400, {"error": f"prompt ({len(prompt_ids)} tok) exceeds max_ctx ({engine.max_ctx})"})
                return

            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 256)
            max_tokens = max(1, min(max_tokens, engine.max_ctx - len(prompt_ids) - 256))
            stream = bool(req.get("stream", False))
            ignore_eos = 1 if req.get("ignore_eos", False) else 0
            include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))
            steps_req = int(req.get("diffusion_steps") or engine.steps)
            t_max_req = float(req.get("t_max") if req.get("t_max") is not None else engine.t_max)
            t_min_req = float(req.get("t_min") if req.get("t_min") is not None else engine.t_min)
            ent_b_req = float(req.get("entropy_bound") if req.get("entropy_bound") is not None else engine.entropy_bound)
            conf_t_req = float(req.get("conf_thresh") if req.get("conf_thresh") is not None else engine.conf_thresh)
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            engine.waiting += 1
            with engine.lock:
                engine.waiting -= 1
                engine.running += 1
                engine.req_seq += 1
                seed = int(req.get("seed") or (42 + engine.req_seq))
                try:
                    in_arr = (ctypes.c_uint32 * len(prompt_ids))(*prompt_ids)
                    st = DgCGenStats()
                    emitted_ids: List[int] = []

                    if stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        prev_text = ""
                        step_sz = engine.sse_chunk_tokens

                        def on_canvas_py(tok_ptr, n_toks, _ud):
                            nonlocal prev_text
                            canvas_ids = [tok_ptr[i] for i in range(n_toks)]
                            try:
                                for off in range(0, len(canvas_ids), step_sz):
                                    sub = canvas_ids[off:off + step_sz]
                                    emitted_ids.extend(sub)
                                    if req_tools and is_chat:
                                        continue
                                    full_text = engine.tok.decode(emitted_ids, skip_special_tokens=True)
                                    delta = full_text[len(prev_text):]
                                    prev_text = full_text
                                    if not delta:
                                        continue
                                    payload = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk" if is_chat else "text_completion",
                                        "created": created,
                                        "model": engine.model_id,
                                        "choices": [
                                            {"index": 0, "delta": {"content": delta}, "finish_reason": None}
                                            if is_chat
                                            else {"index": 0, "text": delta, "finish_reason": None}
                                        ],
                                    }
                                    self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                                return 1
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                return 0

                        cb = DG_CANVAS_CB(on_canvas_py)
                        engine.lib.dg_generate_stream(
                            engine.h, in_arr, len(prompt_ids), max_tokens, steps_req,
                            t_max_req, t_min_req, ent_b_req, conf_t_req,
                            seed, ignore_eos, cb, None, ctypes.byref(st),
                        )
                        try:
                            fin_reason = "length" if len(emitted_ids) >= max_tokens else "stop"
                            if req_tools and is_chat:
                                full_text = engine.tok.decode(emitted_ids, skip_special_tokens=True)
                                parsed = parse_assistant_output(full_text, tools=req_tools, parse_reasoning=True)
                                if parsed.reasoning_content:
                                    pkt_r = {
                                        "id": req_id, "object": "chat.completion.chunk", "created": created,
                                        "model": engine.model_id,
                                        "choices": [{"index": 0, "delta": {"reasoning_content": parsed.reasoning_content}, "finish_reason": None}],
                                    }
                                    self.wfile.write(f"data: {json.dumps(pkt_r)}\n\n".encode("utf-8"))
                                if parsed.content:
                                    pkt_c = {
                                        "id": req_id, "object": "chat.completion.chunk", "created": created,
                                        "model": engine.model_id,
                                        "choices": [{"index": 0, "delta": {"content": parsed.content}, "finish_reason": None}],
                                    }
                                    self.wfile.write(f"data: {json.dumps(pkt_c)}\n\n".encode("utf-8"))
                                if parsed.tool_calls:
                                    tc_deltas = [
                                        {"index": i, "id": tc["id"], "type": "function", "function": tc["function"]}
                                        for i, tc in enumerate(parsed.tool_calls)
                                    ]
                                    pkt_t = {
                                        "id": req_id, "object": "chat.completion.chunk", "created": created,
                                        "model": engine.model_id,
                                        "choices": [{"index": 0, "delta": {"tool_calls": tc_deltas}, "finish_reason": None}],
                                    }
                                    self.wfile.write(f"data: {json.dumps(pkt_t)}\n\n".encode("utf-8"))
                                    fin_reason = "tool_calls"
                            fin = {
                                "id": req_id,
                                "object": "chat.completion.chunk" if is_chat else "text_completion",
                                "created": created,
                                "model": engine.model_id,
                                "choices": [
                                    {"index": 0, "delta": {}, "finish_reason": fin_reason}
                                    if is_chat
                                    else {"index": 0, "text": "", "finish_reason": fin_reason}
                                ],
                            }
                            self.wfile.write(f"data: {json.dumps(fin)}\n\n".encode("utf-8"))
                            if include_usage:
                                usage_pkt = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk" if is_chat else "text_completion",
                                    "created": created,
                                    "model": engine.model_id,
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": len(prompt_ids),
                                        "completion_tokens": len(emitted_ids),
                                        "total_tokens": len(prompt_ids) + len(emitted_ids),
                                    },
                                }
                                self.wfile.write(f"data: {json.dumps(usage_pkt)}\n\n".encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            pass
                    else:
                        def on_canvas_collect(tok_ptr, n_toks, _ud):
                            for i in range(n_toks):
                                emitted_ids.append(tok_ptr[i])
                            return 1

                        cb = DG_CANVAS_CB(on_canvas_collect)
                        engine.lib.dg_generate_stream(
                            engine.h, in_arr, len(prompt_ids), max_tokens, steps_req,
                            t_max_req, t_min_req, ent_b_req, conf_t_req,
                            seed, ignore_eos, cb, None, ctypes.byref(st),
                        )
                        out_text = engine.tok.decode(emitted_ids, skip_special_tokens=True)
                        fin_reason = "length" if len(emitted_ids) >= max_tokens else "stop"
                        if is_chat:
                            parsed = parse_assistant_output(out_text, tools=req_tools, parse_reasoning=True)
                            msg: Dict[str, Any] = {"role": "assistant", "content": parsed.content}
                            if parsed.reasoning_content is not None:
                                msg["reasoning_content"] = parsed.reasoning_content
                            if parsed.tool_calls:
                                msg["tool_calls"] = parsed.tool_calls
                                fin_reason = "tool_calls"
                            resp = {
                                "id": req_id,
                                "object": "chat.completion",
                                "created": created,
                                "model": engine.model_id,
                                "system_fingerprint": f"fp_ttmx_dg_{engine.model_id[:24]}",
                                "choices": [{"index": 0, "message": msg, "finish_reason": fin_reason}],
                                "usage": {
                                    "prompt_tokens": len(prompt_ids),
                                    "completion_tokens": len(emitted_ids),
                                    "total_tokens": len(prompt_ids) + len(emitted_ids),
                                },
                            }
                        else:
                            resp = {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": engine.model_id,
                                "system_fingerprint": f"fp_ttmx_dg_{engine.model_id[:24]}",
                                "choices": [{"index": 0, "text": out_text, "finish_reason": fin_reason}],
                                "usage": {
                                    "prompt_tokens": len(prompt_ids),
                                    "completion_tokens": len(emitted_ids),
                                    "total_tokens": len(prompt_ids) + len(emitted_ids),
                                },
                            }
                        self._send_json(200, resp)

                    engine.total_requests += 1
                    engine.total_prompt_tokens += len(prompt_ids)
                    engine.total_gen_tokens += len(emitted_ids)
                    engine.total_canvases += st.num_canvases
                    engine.total_steps += st.total_steps
                    if st.last_wall_ms > 0.0:
                        engine.last_step_ms = st.last_wall_ms
                    if st.tok_per_s > 0.0:
                        engine.last_tok_per_s = st.tok_per_s
                finally:
                    engine.running -= 1

    srv = ThreadingHTTPServer((host, port), Handler)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        engine.close()
    return 0


def serve_diffusion_bundle(
    bundle_dir: Path,
    *,
    host: str,
    port: int,
    model_id: str = "",
    max_ctx: Optional[int] = None,
    api_key: str = "",
    so_override: str = "",
) -> int:
    """Launch native ttmx diffusion server directly from a ttx.bundle/v1 directory."""
    dgq = bundle_dir / "dg26b_bfp4.dgq"
    emb = bundle_dir / "embed_tokens.bf16"
    hf_dir = bundle_dir / "hf"
    so_path = Path(so_override) if so_override else (bundle_dir / "runtime" / "libdg_regen.so")
    if not dgq.is_file() or not emb.is_file():
        raise FileNotFoundError(f"Missing dg26b_bfp4.dgq or embed_tokens.bf16 in {bundle_dir}")
    if not so_path.is_file():
        raise FileNotFoundError(f"Missing libdg_regen.so at {so_path}")
    kv_blocks = ((max_ctx + 63) // 64) if max_ctx else 4096
    return serve_diffusion(
        host=host,
        port=port,
        model_id=model_id or "google/diffusiongemma-26B-A4B-it",
        dgq_path=str(dgq),
        emb_path=str(emb),
        hf_dir=str(hf_dir),
        so_path=str(so_path),
        kv_blocks=kv_blocks,
        api_key=api_key,
    )
