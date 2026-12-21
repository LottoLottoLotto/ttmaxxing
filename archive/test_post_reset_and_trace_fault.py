"""Post-reset 4-chip dispatch ping + tiny-config exception-inside-capture lifecycle unit test."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import ttnn

from nemochonk_tt.lifecycle import DeviceSession

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/post_reset_and_trace_fault.json")


def main():
    res = {"stage": "Post-reset 4-chip dispatch ping + exception-inside-capture cleanup test"}
    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=60) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)

        # 1. Post-reset dispatch ping on all 4 chips
        a = ttnn.from_torch(torch.full((1, 1, 32, 32), 1.5, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        b = ttnn.from_torch(torch.full((1, 1, 32, 32), 2.25, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        c = ttnn.add(a, b)
        ttnn.synchronize_device(md)
        chips_ok = []
        for idx, dt in enumerate(ttnn.get_device_tensors(c)):
            v = float(ttnn.to_torch(dt)[0, 0, 0, 0].item())
            assert abs(v - 3.75) < 1e-3, f"chip {idx} ping mismatch: {v}"
            chips_ok.append(v)
        c.deallocate(True)
        res["dispatch_ping_4chip"] = {"pass": True, "values": chips_ok}
        print(f"[Post-reset ping] PASS: {chips_ok}", flush=True)

        # 2. Fault injection: raise inside capture_trace, verify wrapper unwinds & device stays healthy
        caught = False
        try:
            with sess.capture_trace("fault_inject", cq_id=0):
                _ = ttnn.add(a, b)
                raise ValueError("DELIBERATE_INJECTED_FAULT_INSIDE_CAPTURE")
        except ValueError as e:
            if "DELIBERATE_INJECTED_FAULT_INSIDE_CAPTURE" in str(e):
                caught = True
            else:
                raise
        assert caught, "Injected ValueError was not caught!"
        assert not sess.has_active_trace(), "DeviceSession still reports an active trace after aborted capture!"

        # 3. Verify follow-up device op works cleanly after aborted capture
        c2 = ttnn.add(a, b)
        ttnn.synchronize_device(md)
        post_vals = [float(ttnn.to_torch(dt)[0, 0, 0, 0].item()) for dt in ttnn.get_device_tensors(c2)]
        assert all(abs(v - 3.75) < 1e-3 for v in post_vals), f"post-fault op mismatch: {post_vals}"
        c2.deallocate(True); a.deallocate(True); b.deallocate(True)
        res["fault_inject_capture_cleanup"] = {"pass": True, "has_active_trace_after": False, "post_vals": post_vals}
        print(f"[Fault-inject capture cleanup] PASS: post_vals={post_vals}", flush=True)

    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n")
    print("POST-RESET PING + TRACE FAULT CLEANUP TEST PASSED!", flush=True)


if __name__ == "__main__":
    main()
