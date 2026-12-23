#!/usr/bin/env python3
"""Step B-2 same-session lone-request parity gate: 1-slot vs 8-slot at max_seq_len=262144.

Runs the exact same 8 prompts, max_tokens=256, greedy + sampled, on both a 1-slot and 8-slot
server in the same session, asserting:
  - /health precision == bfp8, max_seq_len == 262144, total_slots == 1 / 8
  - 8/8 exactness (k1 == plain, adaptive == plain, and 8-slot == 1-slot)
  - 0 allocator warnings
  - every decode mode within 2% of 1-slot
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ttmx.tests.run_p1_ttmx_server_bench import PROMPTS

REPO_ROOT = Path("/home/ttuser/work/nemochonk-step-b")
IMAGE = (
    "ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64"
    "@sha256:44e142d934b709a7a91290e68c2fc2d44aab2a601003bc865367fc2830b1bfd4"
)


def _get_json(url: str) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=15.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _run_server_bench(slots: int, port: int, log_path: Path, max_tokens: int = 256) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
    cname = f"ttmx-b2-parity-{slots}slot"
    subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [
        "docker", "run", "-d", "--rm", "--init", "--ipc=host",
        "--name", cname,
        "--publish", f"127.0.0.1:{port}:8000",
        "--device", "/dev/tenstorrent:/dev/tenstorrent",
        "-v", "/dev/hugepages-1G:/dev/hugepages-1G",
        "-v", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview:/model:ro",
        "-v", f"{REPO_ROOT}:/opt/ttmx:ro",
        "-v", "/home/ttuser/work/scratch/tt_cand_pydeps:/opt/pydeps:ro",
        "-v", "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt:/opt/q4_nonexpert_bfp8.pt:ro",
        "-v", "/home/ttuser/work/scratch/nemochonk_tt_cache_cand:/scratch/nemochonk_tt_cache",
        "-v", "/home/ttuser/work/scratch/nemochonk_k1_cache_cand:/k1_cache",
        "-v", "/home/ttuser/work/scratch/tt_metal_cand_cache:/root/.cache/tt-metal-cache",
        "-e", "ARCH_NAME=blackhole",
        "-e", "TT_MESH_GRAPH_DESC_PATH=/opt/venv/lib/python3.10/site-packages/ttnn/tt_metal/fabric/mesh_graph_descriptors/p300_x2_mesh_graph_descriptor.textproto",
        "-e", "PYTHONPATH=/opt/pydeps:/opt/ttmx",
        "-e", "NEMOCHONK_PRECISION=bfp8",
        "-e", "NEMOCHONK_Q4_WEIGHTS=/opt/q4_nonexpert_bfp8.pt",
        "-e", "TT_METAL_TRACE_ALLOC_TRACKING=1",
        "--entrypoint", "/opt/venv/bin/python3",
        IMAGE,
        "-m", "ttmx.cli", "serve", "--in-process",
        "--model", "/model", "--served-model-name", "nemochonk",
        "--stock-cache", "/scratch/nemochonk_tt_cache",
        "--k1-cache", "/k1_cache",
        "--max-seq-len", "262144",
        "--max-num-seqs", str(slots),
        "--host", "0.0.0.0", "--port", "8000",
    ]
    cid = subprocess.check_output(cmd, text=True).strip()
    log_f = open(log_path, "wb")
    log_p = subprocess.Popen(["docker", "logs", "-f", cid], stdout=log_f, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        health = None
        for _ in range(180):
            try:
                h = _get_json(f"{base}/health")
                if h.get("status") == "ok":
                    health = h
                    break
            except Exception:
                pass
            time.sleep(2)
        assert health is not None, f"Server {cname} failed to start"
        assert health["precision"] == "bfp8"
        assert health["total_slots"] == slots
        assert health["max_seq_len"] == 262144

        # Warmup 1 short call
        _post_json(f"{base}/v1/chat/completions", {
            "model": "nemochonk",
            "reasoning_effort": "medium", "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 8, "temperature": 0.0,
        })

        modes = [
            ("plain", {"temperature": 0.0, "spec_k": 0}),
            ("k1", {"temperature": 0.0, "spec_k": 1}),
            ("adaptive_greedy", {"temperature": 0.0, "spec_k": -1}),
            ("adaptive_sampled", {"temperature": 0.7, "top_p": 0.95, "min_p": 0.005, "seed": 42, "spec_k": -1}),
        ]
        decode_stats: Dict[str, Any] = {}
        texts_by_mode: Dict[str, List[str]] = {}
        for mname, extra in modes:
            tot_tok = 0
            tot_dec_s = 0.0
            outs: List[str] = []
            for _id, _tag, prompt in PROMPTS:
                body = {
                    "model": "nemochonk",
                    "reasoning_effort": "medium", "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    **extra,
                }
                resp = _post_json(f"{base}/v1/chat/completions", body)
                msg = resp["choices"][0]["message"]
                outs.append((msg.get("reasoning_content") or "") + "||" + (msg.get("content") or ""))
                u = resp.get("usage", {})
                t_info = resp.get("timings", {})
                ct = int(u.get("completion_tokens", 0))
                dec_ms = float(t_info.get("decode_ms", 0.0))
                tot_tok += ct
                tot_dec_s += dec_ms / 1000.0
            tok_s = round(tot_tok / max(tot_dec_s, 1e-6), 2)
            decode_stats[mname] = {"tok_s": tok_s, "tokens": tot_tok, "decode_s": round(tot_dec_s, 3)}
            texts_by_mode[mname] = outs
            print(f"[{slots}-slot {mname:16s}] {tok_s:6.2f} tok/s ({tot_tok} tok / {tot_dec_s:.3f}s)", flush=True)

        exact_k1 = (texts_by_mode["k1"] == texts_by_mode["plain"])
        exact_adap = (texts_by_mode["adaptive_greedy"] == texts_by_mode["plain"])
    finally:
        subprocess.run(["docker", "stop", "-t", "30", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log_p.terminate()
        log_p.wait(timeout=5)
        log_f.close()

    alloc_warns = log_path.read_text(errors="replace").count("allocator.cpp:110")
    res = {
        "slots": slots,
        "decode": decode_stats,
        "health": health,
        "exact_k1_8_of_8": exact_k1,
        "exact_adaptive_8_of_8": exact_adap,
        "alloc_warnings": alloc_warns,
    }
    return res, texts_by_mode


def main():
    r1, t1 = _run_server_bench(1, 8021, REPO_ROOT / "raw/step_b2_lone_parity_1slot_srv.log", max_tokens=256)
    r8, t8 = _run_server_bench(8, 8028, REPO_ROOT / "raw/step_b2_lone_parity_8slot_srv.log", max_tokens=256)

    comp = {}
    within_2pct = True
    for m in ("plain", "k1", "adaptive_greedy", "adaptive_sampled"):
        s1 = r1["decode"][m]["tok_s"]
        s8 = r8["decode"][m]["tok_s"]
        delta = round((s8 - s1) / s1 * 100.0, 2)
        comp[m] = {
            "slot1_tok_s": s1,
            "slot8_tok_s": s8,
            "slot1_tokens": r1["decode"][m]["tokens"],
            "slot8_tokens": r8["decode"][m]["tokens"],
            "delta_pct": delta,
        }
        if delta < -2.0:
            within_2pct = False

    cross_exact = all(t1[m] == t8[m] for m in ("plain", "k1", "adaptive_greedy", "adaptive_sampled"))
    alloc_w = r1["alloc_warnings"] + r8["alloc_warnings"]
    all_pass = (
        cross_exact
        and r1["exact_k1_8_of_8"]
        and r1["exact_adaptive_8_of_8"]
        and r8["exact_k1_8_of_8"]
        and r8["exact_adaptive_8_of_8"]
        and within_2pct
        and alloc_w == 0
    )
    git_commit = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()
    out = {
        "git_commit": git_commit,
        "max_seq_len": 262144,
        "max_tokens": 256,
        "health": r8["health"],
        "health_1slot": r1["health"],
        "slot1": r1,
        "slot8": r8,
        "comparison": comp,
        "cross_1slot_vs_8slot_exact_8_of_8": cross_exact,
        "exact_k1_8_of_8": r1["exact_k1_8_of_8"] and r8["exact_k1_8_of_8"],
        "exact_adaptive_8_of_8": r1["exact_adaptive_8_of_8"] and r8["exact_adaptive_8_of_8"],
        "within_2pct": within_2pct,
        "alloc_warnings": alloc_w,
        "all_pass": all_pass,
    }
    out_path = REPO_ROOT / "raw/step_b2_lone_parity.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"WROTE {out_path} all_pass={all_pass} within_2pct={within_2pct} cross_exact={cross_exact}", flush=True)
    print(json.dumps(comp, indent=2), flush=True)


if __name__ == "__main__":
    main()
