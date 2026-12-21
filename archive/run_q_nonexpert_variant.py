"""Card variant gate for flagged non-expert BFP8 & replicated-shared-expert BFP8 builds.

Release precision remains DEFAULT; this script activates a variant ONLY via env vars:
  - NEMOCHONK_BFP8_CLASSES: comma-separated class names (e.g. "gdp_qkvgdb")
  - NEMOCHONK_REP_SHARED_BFP8: "1" to replicate shared_ffn in BFP8 (drops 28 all_reduce_tp)
  - VARIANT_OUT: output JSON path
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import ttnn

from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.mtp import MTPHeadTT
from nemochonk_tt.spec_runner import NemoChonkSpecRunner
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_PT = Path("/home/ttuser/work/scratch/audit_cpu_ref_256.pt")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", type=str, default=os.environ.get("NEMOCHONK_BFP8_CLASSES", ""))
    ap.add_argument("--rep-shared", action="store_true", default=(os.environ.get("NEMOCHONK_REP_SHARED_BFP8", "0") == "1"))
    ap.add_argument("--q4-weights", type=str, default=os.environ.get("NEMOCHONK_Q4_WEIGHTS", ""))
    ap.add_argument("--out", type=str, default=os.environ.get("VARIANT_OUT", "/home/ttuser/work/nemochonk/raw/q_variant.json"))
    args = ap.parse_args()

    bfp8_classes = {c.strip() for c in args.classes.split(",") if c.strip()} if args.classes.strip() else set()
    rep_shared = bool(args.rep_shared)
    q4_weights = args.q4_weights.strip() or None
    out_path = Path(args.out)

    ref_all = torch.load(REF_PT, map_location="cpu", weights_only=False)
    results = {
        "variant": {
            "bfp8_classes": sorted(bfp8_classes),
            "rep_shared_bfp8": rep_shared,
            "q4_weights": q4_weights,
        }
    }

    with DeviceSession(trace_region_size=512 * 1024 * 1024, deadline_s=420) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=bfp8_classes, rep_shared_bfp8=rep_shared,
            q4_weights_path=q4_weights,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=2048, k1_cache_dir=K1_CACHE,
            use_bfp8=("mtp_head" in bfp8_classes),
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))
        toks = [1, 100, 200, 300, 400, 500, 600, 700]

        # 1. Exactness: verify M=4 == plain & rollback == plain
        sr.reset_states()
        plain_lgs = []
        for p, tid in enumerate(toks):
            _, lg = sr.step_m1(tid, p, return_logits=True)
            plain_lgs.append(lg.clone())

        sr.reset_states()
        for p in range(4):
            sr.step_m1(toks[p], p, return_logits=False)
        _, ver_lgs = sr.step_verify_M(toks[4:8], 4, 4, return_logits=True)
        m4_max = max(float((ver_lgs[i] - plain_lgs[4 + i]).abs().max().item()) for i in range(4))

        sr.rollback_gdp(1)
        _, lg_rb = sr.step_m1(toks[6], 6, return_logits=True)
        rb_max = float((lg_rb - plain_lgs[6]).abs().max().item())

        # 2. Latency (M=1, M=2, M=4)
        sr.reset_states()
        for p in range(8):
            sr.step_m1(toks[p], p, return_logits=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for i in range(50):
            sr.step_m1(toks[i % 8], 8 + i, return_logits=False)
        ttnn.synchronize_device(md)
        m1_ms = (time.perf_counter() - t0) * 1e3 / 50.0

        sr.reset_states()
        for p in range(8):
            sr.step_m1(toks[p], p, return_logits=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for i in range(25):
            sr.step_verify_M(toks[:2], 8 + i * 2, 2, return_logits=False)
        ttnn.synchronize_device(md)
        m2_ms = (time.perf_counter() - t0) * 1e3 / 25.0

        sr.reset_states()
        for p in range(8):
            sr.step_m1(toks[p], p, return_logits=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for i in range(25):
            sr.step_verify_M(toks[:4], 8 + i * 4, 4, return_logits=False)
        ttnn.synchronize_device(md)
        m4_ms = (time.perf_counter() - t0) * 1e3 / 25.0

        # Pure device trace latencies (immune to background CPU load!)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for _ in range(50):
            sess.execute_trace("decode_m1", cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        dev_m1_ms = (time.perf_counter() - t0) * 1e3 / 50.0

        t0 = time.perf_counter()
        for _ in range(25):
            sess.execute_trace("verify_m4", cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        dev_m4_ms = (time.perf_counter() - t0) * 1e3 / 25.0

        t0 = time.perf_counter()
        for _ in range(50):
            sess.execute_trace("mtp_step", cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        dev_mtp_ms = (time.perf_counter() - t0) * 1e3 / 50.0

        results["speed_and_exactness"] = {
            "dev_m1_ms": round(dev_m1_ms, 3),
            "dev_m1_tok_s": round(1000.0 / dev_m1_ms, 2),
            "dev_m4_ms": round(dev_m4_ms, 3),
            "dev_mtp_ms": round(dev_mtp_ms, 3),
            "m1_ms": round(m1_ms, 3),
            "m1_tok_s": round(1000.0 / m1_ms, 2),
            "m2_ms": round(m2_ms, 3),
            "m4_ms": round(m4_ms, 3),
            "verify_m4_vs_plain_max_abs": m4_max,
            "rollback_max_abs": rb_max,
        }
        print(
            f"[VARIANT classes={sorted(bfp8_classes)} rep_sh={rep_shared}] "
            f"dev_M1={dev_m1_ms:.3f}ms ({1000/dev_m1_ms:.2f} tok/s) dev_M4={dev_m4_ms:.3f}ms dev_MTP={dev_mtp_ms:.3f}ms | "
            f"M=1={m1_ms:.3f}ms | M=2={m2_ms:.3f}ms | M=4={m4_ms:.3f}ms | ver_max={m4_max:.1e} | rb_max={rb_max:.1e}",
            flush=True,
        )
        assert m4_max == 0.0 and rb_max == 0.0, f"Exactness failed: ver={m4_max}, rb={rb_max}"
        sr.close()

        # 3. Statistical routing gate on p256_inst + p256 haystack
        r = NemoChonkK1MegaRunner(m, sess, max_seq_len=2048, capture_now=False)
        r.use_k2 = True; r.use_d2 = True; r.use_d3_gdp = True
        tot_ov, tot_picks = 0, 0
        stat = {}
        for pname in ("p256_inst", "p256"):
            rd = ref_all[pname]
            ptoks = [int(x) for x in rd["token_ids"]]
            ref_lg = rd["logits"].float().reshape(-1)
            ref_rt_all = rd["routing_all"]

            r.reset_states()
            ov_all, picks_all = 0, 0
            last_lg = None
            for pos, tid in enumerate(ptoks):
                is_last = (pos == len(ptoks) - 1)
                _, lg, rmap = r.step(tid, pos, return_logits=is_last, record_routing=True)
                for fi, ids in rmap.items():
                    ref_set = set(int(x) for x in ref_rt_all[fi][pos])
                    ov_all += len(set(int(x) for x in ids) & ref_set)
                    picks_all += 10
                if is_last:
                    last_lg = lg.float().reshape(-1)
            tot_ov += ov_all; tot_picks += picks_all
            stat[pname] = {
                "last_pcc": round(pcc(last_lg, ref_lg), 6),
                "top1_match": int(last_lg.argmax().item()) == int(ref_lg.argmax().item()),
                "routing_pct": round(100.0 * ov_all / max(picks_all, 1), 3),
            }
            print(f"  [stat {pname}] {stat[pname]}", flush=True)
        stat["aggregate_routing_pct"] = round(100.0 * tot_ov / max(tot_picks, 1), 3)
        results["stat_gate_256"] = stat
        r.close()
        mtp.deallocate()
        m.deallocate()

    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
