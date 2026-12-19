"""Post-reset 4-chip dispatch ping (stock ttnn.add with checked result + clean DeviceSession close)."""
from __future__ import annotations

import torch
import ttnn
from glimmer_tt.lifecycle import DeviceSession


def main():
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=16 * 1024 * 1024,
        deadline_s=60,
    ) as sess:
        rep = ttnn.ReplicateTensorToMesh(sess.mesh_device)
        a_h = torch.full((1, 1, 32, 32), 1.5, dtype=torch.float32)
        b_h = torch.full((1, 1, 32, 32), 2.25, dtype=torch.float32)
        a = ttnn.from_torch(a_h, device=sess.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        b = ttnn.from_torch(b_h, device=sess.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        c = ttnn.add(a, b)
        devs = ttnn.get_device_tensors(c)
        assert len(devs) == 4
        for i, d in enumerate(devs):
            out = ttnn.to_torch(d)
            max_err = float((out - 3.75).abs().max().item())
            print(f"  chip{i}: max_err={max_err:.6f} OK", flush=True)
            assert max_err == 0.0
        a.deallocate(True); b.deallocate(True); c.deallocate(True)
    print("POST_RESET_PING_4CHIP: PASS", flush=True)


if __name__ == "__main__":
    main()
