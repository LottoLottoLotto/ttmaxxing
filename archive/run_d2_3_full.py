"""D2.3: Full 95B 4-chip gate & benchmark for D2 (Fused FP32 Wide-Residual + Exact RMSNorm with RNE typecast + L1 streams)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_SHORT = Path("/home/ttuser/work/scratch/n3_ref_short.pt")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/d2_3_full.json")


def cmp_logits(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    pcc = float((da * db).sum() / (da.norm() * db.norm() + 1e-12))
    diff = (a - b).abs()
    return {
        "pcc": round(pcc, 7),
        "max_abs": round(float(diff.max().item()), 6),
        "mean_abs": round(float(diff.mean().item()), 6),
        "top1_match": bool(int(a.argmax().item()) == int(b.argmax().item())),
        "top5_exact": bool(a.topk(5).indices.tolist() == b.topk(5).indices.tolist()),
    }


def main():
    ref = torch.load(REF_SHORT, map_location="cpu", weights_only=False)
    prompt_16 = [int(x) for x in ref["prompt_ids"]]
    ref_lg = ref["prefill_logits"].float().reshape(-1)
    ref_rt = {int(k): v for k, v in ref["last_token_routing"].items()}
    assert len(ref_rt) == 28

    results = {"stage": "D2.3 full 95B 4-chip (RNE typecast_tile + L1 streams_buf)"}

    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=300) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR,
            cache_dir=STOCK_CACHE, use_k1=True, k1_cache_dir=K1_CACHE,
            session=sess,
        )
        r = NemoChonkK1MegaRunner(m, sess, max_seq_len=256, capture_now=False)

        for tag, use_k2, use_d2 in [("k2=0_d2=1", False, True), ("k2=1_d2=1", True, True)]:
            r.use_k2 = use_k2
            r.use_d2 = use_d2
            r.reset_states()
            lg_out, rmap_out = None, None
            for pos, tid in enumerate(prompt_16):
                _, lg, rmap = r.step(tid, pos, return_logits=(pos == len(prompt_16) - 1), record_routing=True)
                if pos == len(prompt_16) - 1:
                    lg_out, rmap_out = lg, rmap
            c = cmp_logits(lg_out, ref_lg)
            ov = sum(len(set(rmap_out[k]) & set(ref_rt[k])) for k in ref_rt)
            ex = sum(1 for k in ref_rt if set(rmap_out[k]) == set(ref_rt[k]))
            flips = [k for k in sorted(ref_rt) if set(rmap_out[k]) != set(ref_rt[k])]
            results[tag] = {**c, "routing_overlap": f"{ov}/280", "exact_layers": f"{ex}/28", "flips": flips}
            print(f"[{tag}] PCC={c['pcc']:.7f} max={c['max_abs']:.5f} top1={c['top1_match']} rt={ov}/280 ({ex}/28) flips={flips}", flush=True)

        # Capture mega trace for k2=1, d2=1 (includes zero-trace allocation audit)
        r.use_k2 = True
        r.use_d2 = True
        r.capture_mega_trace()
        results["capture_s"] = round(r.capture_s, 3)
        results["audit_all_zero"] = bool(r.audit_report.get("all_zero", False)) if r.audit_report else None

        # Traced vs untraced exactness on prompt_16
        r.reset_states()
        for pos, tid in enumerate(prompt_16):
            _, lg_tr, _ = r.step(tid, pos, return_logits=(pos == len(prompt_16) - 1), record_routing=False)
        r.reset_states()
        for pos, tid in enumerate(prompt_16):
            _, lg_ut, _ = r.step(tid, pos, return_logits=(pos == len(prompt_16) - 1), record_routing=True)
        diff_tu = float((lg_tr - lg_ut).abs().max().item())
        results["traced_vs_untraced_max_abs"] = diff_tu
        print(f"[traced vs untraced] max_abs={diff_tu:.8f}", flush=True)
        assert diff_tu == 0.0, f"Traced vs untraced mismatch: {diff_tu}"

        # Benchmark 64 traced decode steps (after 5 warmup steps)
        r.reset_states()
        for i in range(5):
            r.step(prompt_16[i % len(prompt_16)], i, return_logits=False, record_routing=False)
        ttnn.synchronize_device(md)
        N = 64
        t0 = time.perf_counter()
        tok = prompt_16[0]
        for i in range(N):
            tok, _, _ = r.step(tok, 5 + i, return_logits=False, record_routing=False)
        ttnn.synchronize_device(md)
        dt = time.perf_counter() - t0
        ms_tok = dt * 1000.0 / N
        tok_s = N / dt
        results["bench_traced_64"] = {"ms_tok": round(ms_tok, 3), "tok_s": round(tok_s, 2)}
        print(f"[D2.3 traced M=1] {ms_tok:.3f} ms/tok ({tok_s:.2f} tok/s) audit_all_zero={results['audit_all_zero']}", flush=True)

        r.close()

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
