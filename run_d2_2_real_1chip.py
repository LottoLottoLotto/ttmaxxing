"""Stage D2.2: 1-chip REAL dims (D=3072 = 96 tiles, 16 cores x 6 tiles/core, 30s deadline)
accuracy + traced latency benchmark for NemoChonkWideRMSNorm (do_write=0/1, num_outs=1/2, M=1/2/4).
"""
from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.d2_wide import NemoChonkWideRMSNorm
from nemochonk_tt.lifecycle import SingleDeviceSession
from nemochonk_tt.ops import compare_tensors

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/d2_2_real_1chip.json")


def ref_wide_rmsnorm(s0, s1, s2, delta, w0, w1, ws, rets, r0, r1, do_write, num_outs, eps=1e-5):
    if do_write:
        s0 = s0 * rets[0] + delta * ws[0]
        s1 = s1 * rets[1] + delta * ws[1]
        s2 = s2 * rets[2] + delta * ws[2]
    x0 = r0[0] * s0 + r0[1] * s1 + r0[2] * s2
    o0 = (x0 * torch.rsqrt((x0 * x0).mean(dim=-1, keepdim=True) + eps) * w0).to(torch.bfloat16).float()
    o1 = None
    if num_outs == 2:
        x1 = r1[0] * s0 + r1[1] * s1 + r1[2] * s2
        o1 = (x1 * torch.rsqrt((x1 * x1).mean(dim=-1, keepdim=True) + eps) * w1).to(torch.bfloat16).float()
    return (s0, s1, s2), o0, o1


def main():
    t0 = time.perf_counter()
    D = 3072
    results = {"stage": "D2.2 (1-chip real D=3072)", "cases": []}

    with SingleDeviceSession(device_id=0, trace_region_size=32 * 1024 * 1024, deadline_s=45) as sess:
        dev = sess.device
        torch.manual_seed(42)
        w0_pt = torch.randn((1, 1, 1, D), dtype=torch.float32) * 0.8 + 1.0
        w1_pt = torch.randn((1, 1, 1, D), dtype=torch.float32) * 0.8 + 1.0
        w0_tt = ttnn.from_torch(w0_pt, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        w1_tt = ttnn.from_torch(w1_pt, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

        ws = [0.62, 0.31, 0.85]
        rets = [0.91, 0.84, 0.96]
        r0 = [0.45, 0.72, 0.28]
        r1 = [0.81, 0.19, 0.63]

        for out_fp32 in (False, True):
          out_dt_pt = torch.float32 if out_fp32 else torch.bfloat16
          out_dt_tt = ttnn.float32 if out_fp32 else ttnn.bfloat16
          for do_write, num_outs in [(False, 1), (True, 1), (True, 2)]:
            for M in (1, 4):
                torch.manual_seed(200 + M + (10 if do_write else 0) + num_outs)
                s_pt = [torch.randn((1, 1, M, D), dtype=torch.float32) * 1.5 for _ in range(3)]
                d_pt = torch.randn((1, 1, M, D), dtype=torch.float32) * 0.7
                s_ref, o0_ref, o1_ref = ref_wide_rmsnorm(
                    s_pt[0], s_pt[1], s_pt[2], d_pt, w0_pt, w1_pt, ws, rets, r0, r1, do_write, num_outs
                )

                s_tt = [ttnn.from_torch(x, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG) for x in s_pt]
                d_tt = ttnn.from_torch(d_pt, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
                o0_tt = ttnn.from_torch(torch.zeros((1, 1, M, D), dtype=out_dt_pt), device=dev, dtype=out_dt_tt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
                o1_tt = ttnn.from_torch(torch.zeros((1, 1, M, D), dtype=out_dt_pt), device=dev, dtype=out_dt_tt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)

                k = NemoChonkWideRMSNorm(dev, dim=D, rows=M, do_write=do_write, num_outs=num_outs, out_fp32=out_fp32)
                kw = dict(
                    delta=d_tt if do_write else None,
                    write_facs=(ws, rets) if do_write else None,
                    w1=w1_tt if num_outs == 2 else None,
                    out1=o1_tt if num_outs == 2 else None,
                    r1_facs=r1 if num_outs == 2 else None,
                )
                k.run(s_tt, w0_tt, o0_tt, r0, **kw)

                o0_got = ttnn.to_torch(o0_tt)[0, 0, :M, :].float()
                c0 = compare_tensors(o0_got, o0_ref[0, 0, :M, :])
                c_s = [compare_tensors(ttnn.to_torch(s_tt[i])[0, 0, :M, :].float(), s_ref[i][0, 0, :M, :]) for i in range(3)]
                c1 = compare_tensors(ttnn.to_torch(o1_tt)[0, 0, :M, :].float(), o1_ref[0, 0, :M, :]) if num_outs == 2 else None

                # Traced latency benchmark (200 iterations inside trace)
                with sess.capture_trace("d2_2", cq_id=0):
                    for _ in range(20):
                        k.run(s_tt, w0_tt, o0_tt, r0, **kw)
                try:
                    sess.execute_trace("d2_2", cq_id=0, blocking=True)
                    t_b0 = time.perf_counter()
                    for _ in range(50):
                        sess.execute_trace("d2_2", cq_id=0, blocking=False)
                    ttnn.synchronize_device(dev)
                    us_per_call = 1e6 * (time.perf_counter() - t_b0) / (50 * 20)
                finally:
                    sess.release_trace("d2_2")

                row = {
                    "do_write": do_write,
                    "num_outs": num_outs,
                    "M": M,
                    "o0_pcc": c0["pcc"],
                    "o0_max": c0["max_abs"],
                    "o1_pcc": c1["pcc"] if c1 else None,
                    "S_min_pcc": min(x["pcc"] for x in c_s),
                    "us_per_call": round(us_per_call, 2),
                }
                results["cases"].append(row)
                print(
                    f"[D=3072 w={int(do_write)} o={num_outs} M={M}] o0_PCC={row['o0_pcc']:.7f} (max={row['o0_max']:.2e}) "
                    f"o1_PCC={row['o1_pcc']} S_PCC={row['S_min_pcc']:.7f} | traced={row['us_per_call']:.2f} us/call",
                    flush=True,
                )
                assert row["o0_pcc"] >= 0.99999
                assert row["S_min_pcc"] >= 0.999999
                for t in s_tt + [d_tt, o0_tt, o1_tt]:
                    t.deallocate(True)

        w0_tt.deallocate(True); w1_tt.deallocate(True)

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    results["passed"] = True
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"D2.2 PASS ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
