import json, sys, torch, ttnn
from pathlib import Path
sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.ops import all_reduce_tp, init_oneshot_ar_pool, deallocate_oneshot_ar_pool

with DeviceSession(trace_region_size=16*1024*1024, deadline_s=60) as sess:
    md = sess.mesh_device
    rep = ttnn.ReplicateTensorToMesh(md)
    g = torch.Generator().manual_seed(123)
    x_cpu = torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32) * 10.0
    x_tt = ttnn.from_torch(x_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep)
    # 1. Interleaved FP32 (pool not initialized yet)
    y_il = all_reduce_tp(x_tt, consume_input=False, num_links=2, memory_config=ttnn.L1_MEMORY_CONFIG)
    ttnn.synchronize_device(md)
    y_il_c = ttnn.to_torch(ttnn.get_device_tensors(y_il)[0]).float()
    y_il.deallocate(True)
    # 2. One-shot FP32
    init_oneshot_ar_pool(md)
    y_os = all_reduce_tp(x_tt, consume_input=False, num_links=2, memory_config=ttnn.L1_MEMORY_CONFIG)
    ttnn.synchronize_device(md)
    y_os_c = ttnn.to_torch(ttnn.get_device_tensors(y_os)[0]).float()
    y_os.deallocate(True)
    deallocate_oneshot_ar_pool(md)
    x_tt.deallocate(True)
    diff = (y_os_c - y_il_c).abs()
    res = {"op_max_abs_oneshot_vs_interleaved_fp32": float(diff.max().item()), "op_mean_abs": float(diff.mean().item()), "bit_exact": bool(float(diff.max().item()) == 0.0)}
    Path("/home/ttuser/work/nemochonk/raw/q2b_op_exact.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
