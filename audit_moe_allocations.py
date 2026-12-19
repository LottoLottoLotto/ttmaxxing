"""Zero-Hang-Risk Full-Scale Allocation Audit for ShortcutMoETT.run_dynamic_experts_batched.

Runs at FULL model dims (layers.5, 512 BFP8 experts, [768, 10240] / [10240, 768]) with NO traces active,
measuring per-op DRAM and L1 allocator deltas across all 4 chips. Writes:
  /workspace/nemochonk/raw/alloc_audit_moe_dynamic.json
stamped with the SHA-256 of ShortcutMoETT.run_dynamic_experts_batched.
NemoChonkTracedRunner mechanically requires this file to exist, match the current source hash, and pass
(max_dram_delta == 0) before capturing or executing any trace.
Internal deadline: 90s. (Do NOT run while card work is stopped!)
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import ttnn

from nemochonk_ref import WeightStore
from nemochonk_tt.lifecycle import DeviceSession, TraceAllocationAuditor
from nemochonk_tt.moe import ShortcutMoETT
from nemochonk_tt.ops import make_compute_configs, rep_mapper


def main():
    model_dir = Path("/models/NemoChonk-Nano-95B-A7B-Preview")
    params = json.loads((model_dir / "params.json").read_text())
    store = WeightStore(model_dir=model_dir)

    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=0,  # NO trace region — zero hang risk!
        deadline_s=90,
    ) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        cfgs = make_compute_configs(md)

        moe5 = ShortcutMoETT(md, store, 5, params, cfgs, cache_dir="/scratch/nemochonk_tt_cache")
        z_buf = ttnn.from_torch(torch.randn((1, 1, 1, 768), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        r_logits_buf = ttnn.from_torch(torch.randn((1, 1, 1, 512), dtype=torch.float32) * 0.1, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        acc_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 768), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        w_moe_buf = ttnn.from_torch(torch.zeros((1, 1, 10, 1), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        w1_cat_buf = ttnn.from_torch(torch.zeros((1, 1, 768, 10240), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        w2_cat_buf = ttnn.from_torch(torch.zeros((1, 1, 10240, 768), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        # Warmup 1 pass (compiles kernels cleanly with NO traces active)
        moe5.run_dynamic_experts_batched(z_buf, r_logits_buf, acc_buf, w_moe_buf, rep, w1_cat_buf=w1_cat_buf, w2_cat_buf=w2_cat_buf)
        ttnn.synchronize_device(md)

        # Audited pass: measure exact per-op DRAM and L1 deltas across all 4 chips
        auditor = TraceAllocationAuditor(sess, "ShortcutMoETT.run_dynamic_experts_batched", ShortcutMoETT.run_dynamic_experts_batched)
        moe5.run_dynamic_experts_batched(
            z_buf, r_logits_buf, acc_buf, w_moe_buf, rep,
            w1_cat_buf=w1_cat_buf, w2_cat_buf=w2_cat_buf, auditor=auditor,
        )
        # Strict check: DRAM delta MUST be 0 on every op; L1 scratch is also reported per op!
        report = auditor.finalize(Path("/workspace/nemochonk/raw/alloc_audit_moe_dynamic.json"), allow_l1_scratch=False)
        print("ALLOCATION AUDIT REPORT:", json.dumps(report, indent=2), flush=True)

        for t in (z_buf, r_logits_buf, acc_buf, w_moe_buf, w1_cat_buf, w2_cat_buf):
            t.deallocate(True)
        moe5.deallocate()


if __name__ == "__main__":
    main()
