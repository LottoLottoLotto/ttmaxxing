"""Step 4.1: MTP-3 Draft Head Gate (MTPHeadTT on 4 chips vs MTPHeadRef CPU FP32).

Checks:
  1. 3 chained draft steps (depth=1, 2, 3): full-vocab [262,144] logits PCC, top-1, top-5 exact order
  2. Zero-trace TraceAllocationAuditor (max_dram_delta == 0, max_l1_delta == 0)
  3. Traced speed (100 iterations): ms per draft step
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import WeightStore
from nemochonk_tt.lifecycle import DeviceSession, TraceAllocationAuditor
from nemochonk_tt.mtp import MTPHeadRef, MTPHeadTT
from nemochonk_tt.ops import (
    col_mapper,
    compare_tensors,
    make_1d_mcast_cfg,
    make_compute_configs,
    rep_mapper,
    to_weight_tile,
)

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/step4_1_mtp_head.json")


def main():
    t0 = time.perf_counter()
    params = json.loads((MODEL_DIR / "params.json").read_text())
    store = WeightStore(MODEL_DIR)

    # 1. CPU reference for 3 chained MTP steps
    ref = MTPHeadRef(store, params)
    torch.manual_seed(2026)
    h0 = torch.randn(3072, dtype=torch.bfloat16) * 0.5
    toks = [1001, 2002, 3003]
    ref_steps = []
    h_cur = h0.float()
    for d in range(3):
        h_cur, lg = ref.step(toks[d], h_cur)
        ref_steps.append((h_cur.clone(), lg.clone()))
    print("CPU MTPHeadRef 3-step reference computed.", flush=True)

    results = {"stage": "Step 4.1", "depths": {}, "alloc_audit": {}, "traced_ms_per_draft": None}

    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=240) as sess:
        md = sess.mesh_device
        cfgs = make_compute_configs(md)
        rep = rep_mapper(md)

        emb_w = ttnn.from_torch(
            store.get("tok_embeddings.weight"),
            device=md, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=col_mapper(md), memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        lm_head_w = to_weight_tile(
            md, None, shard="col", dtype=ttnn.bfloat16,
            cache_file_name=f"{STOCK_CACHE}/lm_head",
            loader_fn=lambda: store.get("output.weight"),
        )
        pc_lm_head = make_1d_mcast_cfg(3072, 65536, in0_block_w=2)

        mtp = MTPHeadTT(
            md, store, params, cfgs, emb_w, lm_head_w, pc_lm_head,
            k1_cache_dir=K1_CACHE, max_seq_len=2048,
        )

        # Pre-allocate buffers
        tok_buf = ttnn.from_torch(torch.zeros((1, 1), dtype=torch.int32), device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        pos_buf = ttnn.from_torch(torch.zeros((1,), dtype=torch.int32), device=md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        mask_buf = ttnn.from_torch(torch.full((1, 1, 1, 2048), -1e9, dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        h_in_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 3072), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        h_out_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 3072), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        logits_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 262144), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_mapper(md))
        am_idx_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.int32), device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        am_val_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        sel_buf, rw_buf = mtp.k1_router.alloc_outputs()
        h_buf, out_buf = mtp.k1_experts.alloc_buffers()
        k1_bufs = {
            "scores": ttnn.empty([1, 1, 1, 512], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG),
            "keys": ttnn.empty([1, 1, 1, 512], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG),
            "sel": sel_buf, "rw": rw_buf, "h": h_buf, "out": out_buf,
        }

        def _mtp_step():
            mtp.forward_step_inplace(
                tok_buf, h_in_buf, pos_buf, mask_buf, k1_bufs,
                h_out_buf, logits_buf, am_idx_buf, am_val_buf,
            )

        # Accuracy check over 3 chained steps
        mtp.reset_state()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(h0.view(1, 1, 1, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
            h_in_buf,
        )
        mask_pt = torch.full((1, 1, 1, 2048), -1e9, dtype=torch.float32)
        for d in range(3):
            mask_pt[0, 0, 0, : d + 1] = 0.0
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([[toks[d]]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), tok_buf)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([d], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), pos_buf)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(mask_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep), mask_buf)

            _mtp_step()
            ttnn.synchronize_device(md)

            got_h = ttnn.to_torch(ttnn.get_device_tensors(h_out_buf)[0])[0, 0, 0, :].float()
            got_lg = torch.cat([ttnn.to_torch(dt)[0, 0, 0, :].float() for dt in ttnn.get_device_tensors(logits_buf)], dim=-1)
            ref_h, ref_lg = ref_steps[d]
            ch = compare_tensors(got_h, ref_h)
            cl = compare_tensors(got_lg, ref_lg)
            r5 = ref_lg.topk(5).indices.tolist()
            g5 = got_lg.topk(5).indices.tolist()
            results["depths"][f"depth_{d+1}"] = {
                "h_metrics": ch,
                "logits_metrics": cl,
                "top1_match": (g5[0] == r5[0]),
                "top5_exact": (g5 == r5),
                "ref_top5": r5,
                "tt_top5": g5,
                "pass": bool(cl["pcc"] >= 0.999 and g5[0] == r5[0]),
            }
            print(f"[Step 4.1 MTP depth={d+1}] h_PCC={ch['pcc']:.7f} lg_PCC={cl['pcc']:.7f} "
                  f"top1={g5[0]==r5[0]} top5_exact={g5==r5}", flush=True)
            # Chain h_out -> h_in for next depth
            ttnn.copy(h_out_buf, h_in_buf)

        # Zero-trace allocation audit
        aud = TraceAllocationAuditor(sess, "mtp_step", _mtp_step)
        aud.check_op("mtp_step", _mtp_step)
        audit_rep = aud.finalize(Path("/home/ttuser/work/nemochonk/raw/alloc_audit_mtp.json"))
        results["alloc_audit"] = audit_rep
        print(f"[Step 4.1 MTP audit] max_dram_delta={audit_rep['max_dram_delta_per_bank']} "
              f"max_l1_delta={audit_rep['max_l1_delta_per_bank']} passed={audit_rep['passed']}", flush=True)

        # Traced draft step speed
        with sess.capture_trace("mtp_step", cq_id=0):
            _mtp_step()
        tid = sess.get_trace_id("mtp_step")
        for _ in range(10):
            ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        N = 100
        ts = time.perf_counter()
        for _ in range(N):
            ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ms = (time.perf_counter() - ts) * 1000.0 / N
        results["traced_ms_per_draft"] = round(ms, 3)
        print(f"[Step 4.1 MTP traced speed] {ms:.3f} ms / draft step", flush=True)

        sess.release_all_traces()
        for t in (tok_buf, pos_buf, mask_buf, h_in_buf, h_out_buf, logits_buf, am_idx_buf, am_val_buf, *k1_bufs.values(), emb_w, lm_head_w):
            t.deallocate(True)
        mtp.deallocate()

    results["all_pass"] = all(v["pass"] for v in results["depths"].values()) and results["alloc_audit"].get("passed", False)
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH}; all_pass={results['all_pass']} ({results['elapsed_s']}s)", flush=True)
    if not results["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
