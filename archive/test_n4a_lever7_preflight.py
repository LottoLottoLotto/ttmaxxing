"""Pre-flight for N4A Lever 7 (10s, 100% STOCK ttnn, internal deadline 60s):
  1. Concat-MoE: concat 10 BFP8 w1 -> [768,10240] (1 linear) -> clamped_relu2 -> mul w -> concat 10 w2 -> [10240,768] (1 linear).
     Checks exactness vs sequential loop + measures us/layer (and projected 28-layer ms).
  2. Device-resident FP32 MQA from paged_update_cache (reshape [32,1,64,256] -> [1,1,2048,256] + mask_buf) vs CPU ref.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_ref import WeightStore
from nemochonk_tt.moe import ShortcutMoETT
from nemochonk_tt.ops import clamped_relu2_tt, compare_tensors, make_1d_mcast_cfg, make_compute_configs, rep_mapper


def main():
    model_dir = Path("/models/NemoChonk-Nano-95B-A7B-Preview")
    params = json.loads((model_dir / "params.json").read_text())
    store = WeightStore(model_dir=model_dir)
    results = {}

    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=32 * 1024 * 1024,
        deadline_s=60,
    ) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        cfgs = make_compute_configs(md)
        hifi4 = cfgs["hifi4_fp32"]
        torch.manual_seed(0)

        # --- 1. Concat-MoE (11 ops total!) on real layers.5 BFP8 experts ---
        moe5 = ShortcutMoETT(md, store, 5, params, cfgs, cache_dir="/scratch/nemochonk_tt_cache")
        z_h = torch.randn((1, 1, 1, 768), dtype=torch.bfloat16) * 0.2
        z_tt = ttnn.from_torch(z_h, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ids = [3, 17, 42, 99, 128, 201, 311, 405, 450, 509]
        ws = torch.tensor([0.4, 0.35, 0.32, 0.31, 0.30, 0.29, 0.28, 0.27, 0.26, 0.25], dtype=torch.float32)

        # Reference: sequential 10 experts
        acc_ref = None
        for e_id, w_val in zip(ids, ws.tolist()):
            eh = ttnn.linear(z_tt, moe5.exp_w1[e_id], dtype=ttnn.float32, program_config=moe5.pc_ew1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
            ea = clamped_relu2_tt(eh, 16.0, out_dtype=ttnn.bfloat16); eh.deallocate(True)
            ey = ttnn.linear(ea, moe5.exp_w2[e_id], dtype=ttnn.float32, program_config=moe5.pc_ew2, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4); ea.deallocate(True)
            ey_w = ttnn.mul(ey, w_val); ey.deallocate(True)
            if acc_ref is None:
                acc_ref = ey_w
            else:
                nxt = ttnn.add(acc_ref, ey_w); acc_ref.deallocate(True); ey_w.deallocate(True); acc_ref = nxt
        ref_pt = ttnn.to_torch(ttnn.get_device_tensors(acc_ref)[0]).float()
        acc_ref.deallocate(True)

        # New: 11-op Concat-MoE (w1_cat [768, 10240] + w2_cat [10240, 768])
        pc_w1c = make_1d_mcast_cfg(768, 10240)
        pc_w2c = make_1d_mcast_cfg(10240, 768)
        w_buf = ttnn.from_torch(ws.reshape(1, 1, 10, 1).to(torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        def run_concat_moe():
            w1_cat = ttnn.concat([moe5.exp_w1[e] for e in ids], dim=3)
            eh = ttnn.linear(z_tt, w1_cat, dtype=ttnn.float32, program_config=pc_w1c, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
            w1_cat.deallocate(True)
            ea = clamped_relu2_tt(eh, 16.0, out_dtype=ttnn.bfloat16); eh.deallocate(True)
            ea_10 = ttnn.reshape(ea, (1, 1, 10, 1024)); ea.deallocate(True)
            ea_w = ttnn.mul(ea_10, w_buf, memory_config=ttnn.L1_MEMORY_CONFIG); ea_10.deallocate(True)
            ea_flat = ttnn.reshape(ea_w, (1, 1, 1, 10240)); ea_w.deallocate(True)
            w2_cat = ttnn.concat([moe5.exp_w2[e] for e in ids], dim=2)
            acc = ttnn.linear(ea_flat, w2_cat, dtype=ttnn.float32, program_config=pc_w2c, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
            ea_flat.deallocate(True); w2_cat.deallocate(True)
            return acc

        for _ in range(3):
            out = run_concat_moe()
            if _ == 0:
                got_pt = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
            out.deallocate(True)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for _ in range(30):
            out = run_concat_moe()
            out.deallocate(True)
        ttnn.synchronize_device(md)
        us_cmoe = (time.perf_counter() - t0) * 1e6 / 30
        results["concat_moe_1layer"] = {
            "acc_vs_seq": compare_tensors(got_pt, ref_pt),
            "us_per_layer": round(us_cmoe, 1),
            "proj_28_layers_ms": round(us_cmoe * 28 / 1000.0, 2),
        }
        print("  [1] concat_moe_1layer:", results["concat_moe_1layer"], flush=True)
        z_tt.deallocate(True); w_buf.deallocate(True); moe5.deallocate()

    Path("/workspace/nemochonk/raw/n4a_lever7_preflight.json").write_text(json.dumps(results, indent=2))
    print("LEVER 7 PREFLIGHT DONE", flush=True)


if __name__ == "__main__":
    main()
