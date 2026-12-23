#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
# Prompts, filler and formulas follow sparkDash (https://github.com/MiaAI-Lab/sparkDash, Apache-2.0, commit e9504e53).
"""Measure a running server the way sparkDash measures the DGX Spark builds of this model.

    run_sparkdash_bench_http.py --label integration-1 --out raw/sparkdash_bench.json

Decode: 1, 2, 4 and 8 streams of one prose task start together, 400 tokens each, temperature 1, top_p 1, thinking on.
  per stream  (completion tokens - 1) / (last - first token)
  aggregate   the decode tokens of all streams / (last token of any stream - first token of any)
Prefill: one request at a time, a new salt at the start of every prompt, 8 tokens of answer.
  TTFT        request sent - first visible text
  tok/s       prompt tokens / (TTFT - overhead); the overhead is the median TTFT of three 16-token prompts, at most
              half of the TTFT. The rate without this correction is reported too.

What differs from sparkDash:
  * Three repeats everywhere, with median and range. It runs each concurrency once, and prefill 3 times up to 32K, twice
    up to 128K and once above; its prefill row is one of the samples (the lower middle one), here it is the median.
  * It asks the server to ignore the end token (ignore_eos, min_tokens). Ours rejects these fields, and sparkDash then
    repeats the request without them, as sent here. Streams that end before 400 tokens are counted in the output.
  * It switches thinking with chat_template_kwargs, which our server rejects. Here reasoning_effort does it: "high" for
    decode, "none" for prefill. sparkDash itself drops the field for decode, which gives our default "medium", and
    cannot run its prefill benchmark on our server at all.
  * min_p 0.005 is sent. sparkDash sends no min_p, so the server's default counts; ours is the same 0.005.
  * A fixed seed per repeat and stream, so that two builds draw the same noise. sparkDash sends none.
  * Prefix reuse is off by request, not only by salt: every repeat is cold.
  * A 256K prompt of sparkDash has 262,172 tokens. If the context is smaller, the prompt is shortened to fit.
  * Text is time-stamped when the socket returns it, and parsed after the stream has ended. sparkDash parses in between.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

PROSE = ("Write a detailed step-by-step explanation of how a hash map works, "
         "including collision handling, resizing, and time complexity. Be thorough.")
FILLER_WORDS = (
    "the of and to in is you that it he was for on are as with his they at be this have from or one had by word but not "
    "what all were we when your can said there use an each which she do how their if will up other about out many then "
    "them these so some her would make like him into time").split()
CONCURRENCY, SIZES = (1, 2, 4, 8), (4096, 8192, 16384, 32768, 65536, 131072, 262144)
ANSWER_TOKENS, OVERHEAD_TOKENS = 8, 16
TEMPLATE_ROOM = 96  # tokens that the chat template and the salt may add to the asked size

# https://mia-ai.net/models/NemoChonk-Nano-Mistral-5-Nano-DGX-Spark, read on 2026-12-23
SPARK_DECODE = {1: (72.3, 72.3, 47), 2: (109.8, 55.4, 80), 4: (162.6, 42.5, 273), 8: (281.4, 37.3, 309)}
SPARK_PREFILL = {4096: (3901.7, 1.27), 8192: (3700.3, 2.44), 16384: (3596.8, 4.78), 32768: (3556.4, 9.44),
                 65536: (3512.0, 18.89), 131072: (3494.1, 37.74), 262144: (3440.1, 76.43)}

Block = Tuple[float, bytes]


# --- prompts ---

def decode_prompts(n: int) -> List[str]:
    return [PROSE] if n == 1 else [f"Request ID: decode-{i + 1}\n{PROSE}" for i in range(n)]


def filler(count: int) -> str:
    words, state = [], 0x2545F491
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        words.append(FILLER_WORDS[(state >> 8) % len(FILLER_WORDS)])
    return " " + " ".join(words)


def prefill_prompt(tokens: int, salt: str) -> str:
    header = f"[prefill-bench {salt}]\nIgnore the filler below. Reply with the single word OK.\n"
    footer = "\nReply OK."
    reserved = max(1, int(len(header + footer) / 4 + 0.5))
    return header + filler(max(1, max(8, tokens) - reserved)) + footer


# --- one streamed request ---

def dechunked(blocks: Sequence[Block]) -> Iterator[Block]:
    """The payload of a chunked HTTP body, with the arrival time of each part."""
    data, left = b"", None  # `left`: bytes of the current chunk still to come, None while its size line is read
    for t, block in blocks:
        data += block
        while data:
            if left is None:
                line, sep, rest = data.partition(b"\r\n")
                if not sep:
                    break
                if line:  # otherwise the end of the chunk before
                    left = int(line.split(b";")[0], 16)
                    if left == 0:
                        return
                data = rest
            else:
                part, data = data[:left], data[left:]
                left = left - len(part) or None
                yield t, part


def parse(blocks: Sequence[Block]) -> Tuple[int, List[Tuple[float, Dict[str, Any]]], str]:
    """(HTTP status, (arrival time, event) of a server-sent event stream, body of an error response)."""
    raw = b""
    for i, (t, block) in enumerate(blocks):
        raw += block
        head, sep, rest = raw.partition(b"\r\n\r\n")
        if sep:
            break
    else:
        raise RuntimeError("the server closed the connection without an answer")
    lines = head.decode("latin-1").split("\r\n")
    headers = {k.strip().lower(): v.strip().lower() for k, _, v in (line.partition(":") for line in lines[1:])}
    body: List[Block] = [(t, rest), *blocks[i + 1 :]]
    if headers.get("transfer-encoding") == "chunked":
        body = list(dechunked(body))
    status = int(lines[0].split()[1])
    if status != 200:
        return status, [], b"".join(b for _, b in body).decode(errors="replace")
    events, text = [], b""
    for t, block in body:
        text = (text + block).replace(b"\r\n", b"\n")
        *complete, text = text.split(b"\n\n")
        for event in complete:
            for line in event.split(b"\n"):
                if line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]"):
                    events.append((t, json.loads(line[5:])))
    return status, events, ""


def visible(event: Dict[str, Any]) -> str:
    choice = (event.get("choices") or [{}])[0]
    delta = choice.get("delta") or {}
    return (delta.get("reasoning") or delta.get("reasoning_content") or "") + (delta.get("content") or choice.get("text") or "")


def measure(sent: float, blocks: Sequence[Block]) -> Dict[str, Any]:
    """The numbers of one request; raises if it has no usable measurement."""
    status, events, body = parse(blocks)
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {body[:300]}")
    for _, e in events:
        if "error" in e:
            raise RuntimeError(f"error in the stream: {json.dumps(e['error'])[:300]}")
    texts = [t for t, e in events if visible(e)]
    usage = next((e["usage"] for _, e in reversed(events) if e.get("usage")), None)
    if not texts or usage is None:
        raise RuntimeError(f"no {'token' if usage else 'usage'} in the stream ({len(events)} events)")
    first, last, made = texts[0], texts[-1], int(usage["completion_tokens"])
    return {
        "sent": sent, "first": first, "last": last, "ttft_s": first - sent, "completion_tokens": made,
        "decode_tokens": made - 1, "decode_tps": (made - 1) / (last - first) if last > first else 0.0,
        "prompt_tokens": int(usage["prompt_tokens"]),
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "text_starts": "".join(visible(e) for _, e in events)[:80],
    }


class Client:
    def __init__(self, base_url: str, api_key: str = "", timeout_s: float = 1800.0) -> None:
        host, _, port = base_url.split("//")[-1].rstrip("/").partition(":")
        self.address, self.base_url = (host, int(port or 80)), base_url.rstrip("/")
        self.api_key, self.timeout_s = api_key, timeout_s

    def health(self) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=30.0) as resp:
            return json.loads(resp.read())

    def wait_idle(self) -> None:
        """Until no request holds KV blocks, so that nobody else's work is measured."""
        for _ in range(600):
            h = self.health()
            if h.get("kv_blocks_free", -1) in (-1, h.get("kv_blocks_total")) or h.get("total_slots") == 1:
                return
            time.sleep(0.1)
        raise RuntimeError("the server is busy with other requests")

    def stream(self, prompt: str, **options: Any) -> Dict[str, Any]:
        body = json.dumps({
            "messages": [{"role": "user", "content": prompt}], "top_p": 1, "stream": True,
            "stream_options": {"include_usage": True}, "prefix_reuse": False, **options,
        }).encode()
        head = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {self.address[0]}\r\nContent-Type: application/json\r\n"
                f"Accept: text/event-stream\r\nConnection: close\r\nContent-Length: {len(body)}\r\n")
        if self.api_key:
            head += f"Authorization: Bearer {self.api_key}\r\n"
        blocks: List[Block] = []
        sent = time.perf_counter()
        with socket.create_connection(self.address, timeout=self.timeout_s) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(head.encode() + b"\r\n" + body)
            while block := sock.recv(1 << 16):
                blocks.append((time.perf_counter(), block))
        return measure(sent, blocks)

    def together(self, prompts: Sequence[str], options: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results: List[Any] = [None] * len(prompts)
        start = threading.Barrier(len(prompts))

        def run(i: int) -> None:
            start.wait()
            try:
                results[i] = self.stream(prompts[i], **options[i])
            except Exception as exc:
                results[i] = exc

        threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(len(prompts))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        failed = [r for r in results if isinstance(r, Exception)]
        if failed:
            raise RuntimeError(f"{len(failed)} of {len(prompts)} streams failed: {failed[0]}")
        return results


# --- the two benchmarks ---

def spread(values: Sequence[float], digits: int = 1) -> Dict[str, float]:
    return {"median": round(statistics.median(values), digits), "min": round(min(values), digits), "max": round(max(values), digits)}


def wave_numbers(streams: Sequence[Dict[str, Any]], asked: int) -> Dict[str, Any]:
    window = max(s["last"] for s in streams) - min(s["first"] for s in streams)
    return {
        "aggregate_tps": sum(s["decode_tokens"] for s in streams) / window,
        "stream_tps": statistics.mean(s["decode_tps"] for s in streams),
        "ttft_ms": statistics.mean(s["ttft_s"] for s in streams) * 1000.0,
        "ended_early": sum(s["completion_tokens"] < asked for s in streams),
    }


def rate(sample: Dict[str, Any], overhead_s: float) -> float:
    """Prompt tokens per second, without the overhead, which may explain at most half of the TTFT."""
    ttft = sample["ttft_s"]
    return (sample["prompt_tokens"] - sample["cached_tokens"]) / max(ttft - max(0.0, overhead_s), ttft / 2)


def load() -> Dict[str, Any]:
    return {"load_average": [round(x, 2) for x in os.getloadavg()], "cpus": os.cpu_count()}


def bench_decode(client: Client, levels: Sequence[int], repeats: int, tokens: int, effort: str) -> Dict[str, Any]:
    common = {"temperature": 1, "min_p": 0.005, "reasoning_effort": effort}
    client.stream(PROSE, max_tokens=32, seed=0, **common)  # warmup
    rows: Dict[str, Any] = {}
    for n in levels:
        runs = []
        for r in range(repeats):
            client.wait_idle()
            before = load()
            streams = client.together(
                decode_prompts(n), [{"max_tokens": tokens, "seed": 1000 * (r + 1) + i, **common} for i in range(n)])
            runs.append({**wave_numbers(streams, tokens), "load_before": before, "streams": streams})
        rows[str(n)] = row = {
            "aggregate_tps": spread([x["aggregate_tps"] for x in runs]), "stream_tps": spread([x["stream_tps"] for x in runs]),
            "ttft_ms": spread([x["ttft_ms"] for x in runs]), "ended_early": sum(x["ended_early"] for x in runs),
            "runs": runs,
        }
        print(f"[bench] decode x{n}: {json.dumps({k: v for k, v in row.items() if k != 'runs'})}", flush=True)
    return rows


def bench_prefill(client: Client, sizes: Sequence[int], repeats: int, context: int) -> Dict[str, Any]:
    def one(tokens: int) -> Dict[str, Any]:
        client.wait_idle()
        before = load()
        got = client.stream(prefill_prompt(tokens, str(uuid.uuid4())), max_tokens=ANSWER_TOKENS, temperature=0,
                            reasoning_effort="none")
        if got["cached_tokens"]:
            raise RuntimeError(f"{got['cached_tokens']} prompt tokens came from the prefix cache")
        return {**got, "load_before": before}

    for size in (512, 4096):  # warmup
        one(size)
    overhead = statistics.median(one(OVERHEAD_TOKENS)["ttft_s"] for _ in range(3))
    rows: Dict[str, Any] = {}
    for size in sizes:
        asked = min(size, context - ANSWER_TOKENS - TEMPLATE_ROOM)
        runs = [one(asked) for _ in range(repeats)]
        rows[str(size)] = row = {
            "tps": spread([rate(x, overhead) for x in runs]), "tps_uncorrected": spread([rate(x, 0.0) for x in runs]),
            "ttft_s": spread([x["ttft_s"] for x in runs], 3), "prompt_tokens": runs[0]["prompt_tokens"],
            "shortened": asked < size, "runs": runs,
        }
        print(f"[bench] prefill {size}: {json.dumps({k: v for k, v in row.items() if k != 'runs'})}", flush=True)
    return {"overhead_ms": round(overhead * 1000.0, 1), "sizes": rows}


# --- report ---

def cell(v: Dict[str, float], digits: int = 1) -> str:
    return f"{v['median']:,.{digits}f} ({v['min']:,.{digits}f}–{v['max']:,.{digits}f})"


def table(res: Dict[str, Any]) -> str:
    out: List[str] = []
    if "decode" in res:
        out += ["| Streams | Aggregate tok/s | Spark | Per stream tok/s | Spark | TTFT ms | Spark |", "|---|---|---|---|---|---|---|"]
        for n, row in res["decode"].items():
            agg, one, ttft = SPARK_DECODE.get(int(n), ("-",) * 3)
            early = f" ({row['ended_early']} streams ended early)" if row["ended_early"] else ""
            out.append(f"| {n}{early} | {cell(row['aggregate_tps'])} | {agg} | {cell(row['stream_tps'])} | {one} "
                       f"| {cell(row['ttft_ms'], 0)} | {ttft} |")
        out.append("")
    if "prefill" in res:
        out += ["| Context | Prompt tokens | Prefill tok/s | Spark | Without correction | TTFT s | Spark |", "|---|---|---|---|---|---|---|"]
        for size, row in res["prefill"]["sizes"].items():
            tps, ttft = SPARK_PREFILL.get(int(size), ("-",) * 2)
            short = " (shortened)" if row["shortened"] else ""
            out.append(f"| {int(size) // 1024}K{short} | {row['prompt_tokens']:,} | {cell(row['tps'])} | {tps} "
                       f"| {cell(row['tps_uncorrected'])} | {cell(row['ttft_s'], 2)} | {ttft} |")
        out.append(f"\nMedian (range). Overhead subtracted for prefill tok/s: {res['prefill']['overhead_ms']} ms.")
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8019")
    ap.add_argument("--api-key", default=os.environ.get("TTMX_API_KEY", ""))
    ap.add_argument("--label", default="")
    ap.add_argument("--only", choices=("decode", "prefill"))
    ap.add_argument("--concurrency", type=int, nargs="+", default=list(CONCURRENCY))
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--reasoning-effort", default="high", help="for the decode benchmark")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    client = Client(args.base_url, args.api_key)
    health = client.health()
    if args.only != "prefill" and max(args.concurrency) > health["total_slots"]:
        raise SystemExit(f"{max(args.concurrency)} streams need as many slots, the server has {health['total_slots']}")
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"label": args.label, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "health": health,
                           "arguments": vars(args) | {"api_key": bool(args.api_key)}, "load_at_start": load()}
    try:
        if args.only != "prefill":
            res["decode"] = bench_decode(client, args.concurrency, args.repeats, args.max_tokens, args.reasoning_effort)
        if args.only != "decode":
            res["prefill"] = bench_prefill(client, args.sizes, args.repeats, int(health["max_seq_len"]))
    finally:
        res["load_at_end"] = load()
        path.write_text(json.dumps(res, indent=2) + "\n")
    path.with_suffix(".md").write_text(table(res) + "\n")
    print(f"\n{table(res)}\n\n[bench] -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
