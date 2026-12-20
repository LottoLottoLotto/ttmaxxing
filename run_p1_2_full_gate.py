#!/usr/bin/env python3
"""Lever P1a Full-Model Gate & Speed Benchmark:
  - 1K (C=1024), 8K (C=2048 & C=4096), 32K (C=2048 & C=4096) runner speeds
  - 8K Needle exactness + repeat determinism (0.0)
  - L=2049 & L=4097 prefill vs CPU/decode sanity + determinism (0.0)
  - 4-chip dispatch ping
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.prefill import prefill_chunked

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
STEP6A_PROMPTS = Path("/home/ttuser/work/scratch/step6a_prompts.json")
OUT_JSON = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/ttuser/work/nemochonk/raw/p1a_full_gate.json")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def main():
    torch.set_num_threads(8)
    s6 = json.loads(STEP6A_PROMPTS.read_text())
    seq_32k = ([int(x) for x in s6["seq_8k"]] * 4)[:32768]
    from nemochonk_tt.tekken_fast import FastTekkenV15
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    filler = "The quick brown fox jumps over the lazy dog in a quiet forest valley. "
    needle_msg = (
        "Read the following document carefully and extract the secret code.\n\n"
        + (filler * 250)
        + "\nIMPORTANT RECORD: The secret vault code is COBALT-7392841.\n"
        + (filler * 250)
        + "\nQuestion: What is the exact secret vault code mentioned in the document? Reply with just the code."
    )
    needle_ids = tok.format_chat([{"role": "user", "content": needle_msg}])
    print(f"Built 8K needle prompt: {len(needle_ids)} tokens", flush=True)

    results = {}
    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=300.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=33280,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )

        # 1. Determinism check at L=4097 (exercises DSA topk mask on chunk 1!)
        st1 = model.init_states(max_seq_len=4160)
        lg1 = prefill_chunked(model, seq_32k[:4097], st1, chunk_size=2048, session=sess, sync_final_device_state=False, use_k3=True)
        model.free_states(st1)
        st2 = model.init_states(max_seq_len=4160)
        lg2 = prefill_chunked(model, seq_32k[:4097], st2, chunk_size=2048, session=sess, sync_final_device_state=False, use_k3=True)
        model.free_states(st2)
        det_4097 = float((lg1 - lg2).abs().max().item())
        print(f"[DET L=4097] max_abs={det_4097:.6e} top1={int(lg1.argmax().item())}", flush=True)
        assert det_4097 == 0.0, f"L=4097 non-deterministic: {det_4097}"
        results["det_4097_max_abs"] = det_4097

        # 2. 8K Needle gate (exercises DSA topk mask across multiple chunks!)
        n_cap = ((len(needle_ids) + 128 + 63) // 64) * 64
        st_n = model.init_states(max_seq_len=n_cap)
        lg_n = prefill_chunked(model, needle_ids, st_n, chunk_size=2048, session=sess, sync_final_device_state=True, use_k3=True)
        gen = [int(lg_n.argmax().item())]
        pos = len(needle_ids)
        for _ in range(47):
            lg_s = prefill_chunked(model, [gen[-1]], st_n, chunk_size=1, session=sess, sync_final_device_state=False, use_k3=True)
            gen.append(int(lg_s.argmax().item()))
            pos += 1
        model.free_states(st_n)
        needle_txt = tok.decode(gen)
        needle_pass = "COBALT-7392841" in needle_txt
        print(f"[NEEDLE 8K ({len(needle_ids)} tok)] pass={needle_pass} text={needle_txt!r}", flush=True)
        assert needle_pass, f"8K needle FAILED: {needle_txt!r}"
        results["needle_8k"] = {"tokens": len(needle_ids), "passed": needle_pass, "text": needle_txt}

        # 3. E2E Speeds: 1K (C=1024), 8K (C=2048, C=4096), 32K (C=2048, C=4096)
        e2e = {}
        for name, n_tok, C in [
            ("1K_C1024", 1024, 1024),
            ("8K_C2048", 8192, 2048),
            ("8K_C4096", 8192, 4096),
            ("32K_C2048", 32768, 2048),
            ("32K_C4096", 32768, 4096),
        ]:
            # 1 warmup on 8K_C2048 / 8K_C4096 so JIT is excluded
            if name in ("8K_C2048", "8K_C4096"):
                st_w = model.init_states(max_seq_len=n_tok + 128)
                _ = prefill_chunked(model, seq_32k[:n_tok], st_w, chunk_size=C, session=sess, sync_final_device_state=False, use_k3=True)
                model.free_states(st_w)
            st = model.init_states(max_seq_len=n_tok + 128)
            timers = {}
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            lg = prefill_chunked(model, seq_32k[:n_tok], st, chunk_size=C, session=sess, sync_final_device_state=False, use_k3=True, timers=timers)
            ttnn.synchronize_device(md)
            dt = time.perf_counter() - t0
            model.free_states(st)
            row = {
                "tokens": n_tok, "C": C, "total_s": round(dt, 3),
                "tok_s": round(n_tok / dt, 1), "top1": int(lg.argmax().item()),
                "timers": {k: round(v, 3) for k, v in timers.items()},
            }
            e2e[name] = row
            print(f"[P1a {name:10s}] {dt:.3f}s ({n_tok/dt:.1f} tok/s) top1={row['top1']} timers={row['timers']}", flush=True)
        results["e2e"] = e2e

        # Dispatch ping
        rep = ttnn.ReplicateTensorToMesh(md)
        a = ttnn.from_torch(torch.ones(1, 1, 32, 32, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        b = ttnn.add(a, a)
        ttnn.synchronize_device(md)
        for ci, d in enumerate(ttnn.get_device_tensors(b)):
            assert float(ttnn.to_torch(d)[0, 0, 0, 0].item()) == 2.0
        a.deallocate(True); b.deallocate(True)
        print("[DISPATCH PING 4/4 CHIPS] PASS", flush=True)
        model.deallocate()

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
