#!/usr/bin/env python3
"""Staged check for widened NemoChonkShardArgmax (rows in 1, 2, 4, 8): 100% exact vs torch.argmax."""
import json
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.kernels.d3_ops import NemoChonkShardArgmax

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/m3a_argmax8_check.json")


def main() -> int:
    g = torch.Generator().manual_seed(42)
    res = {}
    all_pass = True
    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=30) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        for B in (1, 2, 4, 8):
            x = torch.randn(1, 1, B, 65536, generator=g, dtype=torch.float32) * 5.0
            tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
            tout = ttnn.from_torch(torch.zeros(1, 1, 1, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
            op = NemoChonkShardArgmax(md, vocab_shard=65536, rows=B, grid_x=8, grid_y=2)
            op.run(tx, tout)
            ttnn.synchronize_device(md)
            arr = ttnn.to_torch(ttnn.get_device_tensors(tout)[0]).reshape(-1).tolist()
            got = [int(arr[2 * r]) & 0xFFFFFFFF for r in range(B)]
            ref = [int(x[0, 0, r, :].argmax().item()) for r in range(B)]
            ok = (got == ref)
            all_pass = all_pass and ok
            res[f"B{B}"] = {"exact": ok, "got": got, "ref": ref}
            tx.deallocate(True); tout.deallocate(True)
    res["all_pass"] = all_pass
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
