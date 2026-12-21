"""Stage D2.1: 1-chip tiny dims (D=512 = 16 tiles, 16 cores x 1 tile/core, 30s internal deadline)
preflight for NemoChonkWideRMSNorm (do_write=0/1, num_outs=1/2, M=1 and M=4 bit-exact vs M=1).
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
from nemochonk_tt.ops import compare_tensors

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/d2_1_tiny.json")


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
    D = 512
    results = {"stage": "D2.1 (1-chip tiny D=512)", "cases": []}

    signal.alarm(30)
    dev = ttnn.open_device(device_id=0)
    try:
        torch.manual_seed(42)
        w0_pt = torch.randn((1, 1, 1, D), dtype=torch.float32) * 0.8 + 1.0
        w1_pt = torch.randn((1, 1, 1, D), dtype=torch.float32) * 0.8 + 1.0
        w0_tt = ttnn.from_torch(w0_pt, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        w1_tt = ttnn.from_torch(w1_pt, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

        ws = [0.62, 0.31, 0.85]
        rets = [0.91, 0.84, 0.96]
        r0 = [0.45, 0.72, 0.28]
        r1 = [0.81, 0.19, 0.63]

        for do_write, num_outs in [(False, 1), (True, 1), (True, 2)]:
            for M in (1, 4):
                torch.manual_seed(100 + M + (10 if do_write else 0) + num_outs)
                s_pt = [torch.randn((1, 1, M, D), dtype=torch.float32) * 1.5 for _ in range(3)]
                d_pt = torch.randn((1, 1, M, D), dtype=torch.float32) * 0.7
                s_ref, o0_ref, o1_ref = ref_wide_rmsnorm(
                    s_pt[0], s_pt[1], s_pt[2], d_pt, w0_pt, w1_pt, ws, rets, r0, r1, do_write, num_outs
                )

                s_tt = [ttnn.from_torch(x, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG) for x in s_pt]
                d_tt = ttnn.from_torch(d_pt, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
                o0_tt = ttnn.from_torch(torch.zeros((1, 1, M, D), dtype=torch.bfloat16), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
                o1_tt = ttnn.from_torch(torch.zeros((1, 1, M, D), dtype=torch.bfloat16), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)

                k = NemoChonkWideRMSNorm(dev, dim=D, rows=M, do_write=do_write, num_outs=num_outs)
                k.run(
                    s_tt, w0_tt, o0_tt, r0,
                    delta=d_tt if do_write else None,
                    write_facs=(ws, rets) if do_write else None,
                    w1=w1_tt if num_outs == 2 else None,
                    out1=o1_tt if num_outs == 2 else None,
                    r1_facs=r1 if num_outs == 2 else None,
                )

                o0_got = ttnn.to_torch(o0_tt)[0, 0, :M, :].float()
                c0 = compare_tensors(o0_got, o0_ref[0, 0, :M, :])
                c_s = [compare_tensors(ttnn.to_torch(s_tt[i])[0, 0, :M, :].float(), s_ref[i][0, 0, :M, :]) for i in range(3)]
                c1 = compare_tensors(ttnn.to_torch(o1_tt)[0, 0, :M, :].float(), o1_ref[0, 0, :M, :]) if num_outs == 2 else None

                # Check M=4 bit-exact vs M=1 on row 2
                m4_vs_m1_max = None
                if M == 4:
                    k1 = NemoChonkWideRMSNorm(dev, dim=D, rows=1, do_write=do_write, num_outs=num_outs)
                    s1_tt = [ttnn.from_torch(x[:, :, 2:3, :].contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG) for x in s_pt]
                    d1_tt = ttnn.from_torch(d_pt[:, :, 2:3, :].contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
                    o0_1 = ttnn.from_torch(torch.zeros((1, 1, 1, D), dtype=torch.bfloat16), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
                    o1_1 = ttnn.from_torch(torch.zeros((1, 1, 1, D), dtype=torch.bfloat16), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
                    k1.run(
                        s1_tt, w0_tt, o0_1, r0,
                        delta=d1_tt if do_write else None,
                        write_facs=(ws, rets) if do_write else None,
                        w1=w1_tt if num_outs == 2 else None,
                        out1=o1_1 if num_outs == 2 else None,
                        r1_facs=r1 if num_outs == 2 else None,
                    )
                    m4_vs_m1_max = float((o0_got[2] - ttnn.to_torch(o0_1)[0, 0, 0, :].float()).abs().max().item())
                    for t in s1_tt + [d1_tt, o0_1, o1_1]:
                        t.deallocate(True)

                row = {
                    "do_write": do_write,
                    "num_outs": num_outs,
                    "M": M,
                    "o0_pcc": c0["pcc"],
                    "o0_max": c0["max_abs"],
                    "o1_pcc": c1["pcc"] if c1 else None,
                    "S_min_pcc": min(x["pcc"] for x in c_s),
                    "S_max_abs": max(x["max_abs"] for x in c_s),
                    "m4_vs_m1_max": m4_vs_m1_max,
                }
                results["cases"].append(row)
                print(
                    f"[w={int(do_write)} o={num_outs} M={M}] o0_PCC={row['o0_pcc']:.7f} (max={row['o0_max']:.2e}) "
                    f"o1_PCC={row['o1_pcc']} S_PCC={row['S_min_pcc']:.7f} (max={row['S_max_abs']:.2e}) m4_vs_m1={m4_vs_m1_max}",
                    flush=True,
                )
                assert row["o0_pcc"] >= 0.99998
                assert row["S_min_pcc"] >= 0.999999
                if m4_vs_m1_max is not None:
                    assert m4_vs_m1_max == 0.0, f"M=4 vs M=1 not bit-exact: {m4_vs_m1_max}"
                for t in s_tt + [d_tt, o0_tt, o1_tt]:
                    t.deallocate(True)

        w0_tt.deallocate(True); w1_tt.deallocate(True)
    finally:
        ttnn.close_device(dev)
        signal.alarm(0)

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    results["passed"] = True
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"D2.1 PASS ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
