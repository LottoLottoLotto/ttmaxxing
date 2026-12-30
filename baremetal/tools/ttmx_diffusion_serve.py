#!/usr/bin/env python3
"""ttmx Diffusion Server — OpenAI-compatible HTTP/SSE server for bare-metal DiffusionGemma on Tenstorrent Blackhole P150a."""
import argparse
import ctypes
import json
import os
import signal
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from transformers import AutoTokenizer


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


def load_lib(so_path: str):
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


class TtmxDiffusionEngine:
    def __init__(self, args):
        self.model_id = args.model_id
        self.max_ctx = args.kv_blocks * 64
        self.steps = args.steps
        self.t_max = args.t_max
        self.t_min = args.t_min
        self.entropy_bound = args.entropy_bound
        self.conf_thresh = args.conf_thresh
        self.sse_chunk_tokens = max(1, args.sse_chunk_tokens)
        self.tok = AutoTokenizer.from_pretrained(args.hf_dir, local_files_only=True)
        self.lib = load_lib(args.so)
        self.h = self.lib.dg_open(args.dgq.encode(), args.emb.encode(), args.kv_blocks)
        if not self.h:
            raise RuntimeError("dg_open failed")
        self.boot_ms = self.lib.dg_boot_ms(self.h)
        self.lock = threading.Lock()
        self.running = 0
        self.waiting = 0
        self.req_seq = 0
        # Telemetry counters
        self.total_requests = 0
        self.total_prompt_tokens = 0
        self.total_gen_tokens = 0
        self.total_canvases = 0
        self.total_steps = 0
        self.last_step_ms = 0.0
        self.last_tok_per_s = 0.0
        print(
            f"ttmx diffusion server READY on http://{args.host}:{args.port} "
            f"(model={self.model_id}, max_ctx={self.max_ctx}, kv_blocks={args.kv_blocks}, boot={self.boot_ms:.1f}ms)",
            flush=True,
        )

    def close(self):
        if self.h:
            self.lib.dg_close(self.h)
            self.h = None


def make_handler(engine: TtmxDiffusionEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(f"[ttmx.http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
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

        def do_POST(self):
            cl = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(cl) if cl > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": str(e)})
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

            is_chat = (self.path == "/v1/chat/completions")
            if is_chat:
                msgs = req.get("messages", [])
                text = engine.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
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
            steps = int(req.get("diffusion_steps") or engine.steps)
            t_max = float(req.get("t_max") if req.get("t_max") is not None else engine.t_max)
            t_min = float(req.get("t_min") if req.get("t_min") is not None else engine.t_min)
            ent_b = float(req.get("entropy_bound") if req.get("entropy_bound") is not None else engine.entropy_bound)
            conf_t = float(req.get("conf_thresh") if req.get("conf_thresh") is not None else engine.conf_thresh)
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
                    emitted_ids = []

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
                                # Emit micro-chunks (default 1 token/SSE event) so streaming clients
                                # and lmx accurately count every generated token even on timed cutoffs!
                                for off in range(0, len(canvas_ids), step_sz):
                                    sub = canvas_ids[off:off + step_sz]
                                    emitted_ids.extend(sub)
                                    full_text = engine.tok.decode(emitted_ids, skip_special_tokens=True)
                                    delta = full_text[len(prev_text):]
                                    prev_text = full_text
                                    if not delta:
                                        continue
                                    if is_chat:
                                        payload = {
                                            "id": req_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": engine.model_id,
                                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                                        }
                                    else:
                                        payload = {
                                            "id": req_id,
                                            "object": "text_completion",
                                            "created": created,
                                            "model": engine.model_id,
                                            "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                                        }
                                    self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                                return 1
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                return 0

                        cb = DG_CANVAS_CB(on_canvas_py)
                        engine.lib.dg_generate_stream(
                            engine.h, in_arr, len(prompt_ids), max_tokens, steps,
                            t_max, t_min, ent_b, conf_t,
                            seed, ignore_eos, cb, None, ctypes.byref(st),
                        )
                        try:
                            fin_reason = "length" if len(emitted_ids) >= max_tokens else "stop"
                            if is_chat:
                                fin = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": engine.model_id,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": fin_reason}],
                                }
                            else:
                                fin = {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": engine.model_id,
                                    "choices": [{"index": 0, "text": "", "finish_reason": fin_reason}],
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
                            engine.h, in_arr, len(prompt_ids), max_tokens, steps,
                            t_max, t_min, ent_b, conf_t,
                            seed, ignore_eos, cb, None, ctypes.byref(st),
                        )
                        out_text = engine.tok.decode(emitted_ids, skip_special_tokens=True)
                        fin_reason = "length" if len(emitted_ids) >= max_tokens else "stop"
                        if is_chat:
                            resp = {
                                "id": req_id,
                                "object": "chat.completion",
                                "created": created,
                                "model": engine.model_id,
                                "choices": [{
                                    "index": 0,
                                    "message": {"role": "assistant", "content": out_text},
                                    "finish_reason": fin_reason,
                                }],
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
                                "choices": [{"index": 0, "text": out_text, "finish_reason": fin_reason}],
                                "usage": {
                                    "prompt_tokens": len(prompt_ids),
                                    "completion_tokens": len(emitted_ids),
                                    "total_tokens": len(prompt_ids) + len(emitted_ids),
                                },
                            }
                        self._send_json(200, resp)

                    # Update telemetry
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

    return Handler


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="ttmx Bare-Metal Diffusion Server (Blackhole P150a)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18098)
    ap.add_argument("--model-id", default="google/diffusiongemma-26B-A4B-it")
    ap.add_argument("--dgq", default="/var/tmp/diffusiongemma/dg26b_bfp4.dgq")
    ap.add_argument("--emb", default="/var/tmp/diffusiongemma/embed_tokens.bf16")
    ap.add_argument("--hf-dir", default="/var/tmp/diffusiongemma/hf")
    ap.add_argument("--so", default=os.path.join(repo_root, "_out", "libdg_regen.so"))
    ap.add_argument("--kv-blocks", type=int, default=2048, help="FA KV blocks (64 tok/blk; 2048=128K, 4096=256K)")
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--t-max", type=float, default=0.8)
    ap.add_argument("--t-min", type=float, default=0.4)
    ap.add_argument("--entropy-bound", type=float, default=0.1)
    ap.add_argument("--conf-thresh", type=float, default=0.005)
    ap.add_argument("--sse-chunk-tokens", type=int, default=1, help="Tokens per SSE chunk when flushing a canvas")
    args = ap.parse_args()

    engine = TtmxDiffusionEngine(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        engine.close()


if __name__ == "__main__":
    main()
