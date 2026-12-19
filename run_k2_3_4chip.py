"""K2.3 (Fused Conv + Recurrence): 4-Chip Single-Layer (layers.0, H=24 TP=4) Gate + Audit + Speed."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import NemoChonkRef, WeightStore
from nemochonk_tt.gdp import GDPLayerTT
from nemochonk_tt.lifecycle import DeviceSession, TraceAllocationAuditor
from nemochonk_tt.ops import compare_tensors, make_compute_configs, rep_mapper

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/k2_3_4chip.json")


def _reset_gdp_state(md, st, rep):
    z_S = ttnn.from_torch(torch.zeros((1, 6, 128, 64), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    z_cp = ttnn.from_torch(torch.zeros((1, 6, 96, 32), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    ttnn.copy_host_to_device_tensor(z_S, st.S)
    ttnn.copy_host_to_device_tensor(z_cp, st.conv_packed)
    ttnn.synchronize_device(md)


def _alloc_bufs(md, rep, M: int) -> dict:
    return {
        "q_c": ttnn.from_torch(torch.zeros((1, 6, M, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "k_c": ttnn.from_torch(torch.zeros((1, 6, M * 3, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "v_c": ttnn.from_torch(torch.zeros((1, 6, M * 3, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "k2_out": ttnn.from_torch(torch.zeros((1, 6, M, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
    }


def main():
    t0 = time.perf_counter()
    params = json.loads((MODEL_DIR / "params.json").read_text())
    store = WeightStore(MODEL_DIR)
    ref = NemoChonkRef(params, store)

    torch.manual_seed(99)
    x4 = torch.randn((4, 3072), dtype=torch.bfloat16) * 0.5
    ref_st = ref.init_states()[0]
    ref_y4 = ref._gdp_forward(0, x4.float(), ref_st)
    ref_S4 = ref_st.ssm_state.clone()

    results = {"stage": "K2.3 (fused conv + recurrence)", "layer": "layers.0 (H=24 TP=4)", "gates": {}, "audit": {}, "speed_us": {}}

    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=120) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        cfgs = make_compute_configs(md)
        gdp0 = GDPLayerTT(md, store, 0, params, cfgs)
        st0 = gdp0.init_state()

        bufs = {M: _alloc_bufs(md, rep, M) for M in (1, 2, 4)}
        sn_S = {
            M: ttnn.from_torch(torch.zeros((M - 1, 6, 128, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            for M in (2, 4)
        }
        sn_C = {
            M: ttnn.from_torch(torch.zeros((M - 1, 6, 96, 32), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            for M in (2, 4)
        }

        try:
            # --- 1. 4 sequential K2 M=1 steps vs nemochonk_ref.py ---
            _reset_gdp_state(md, st0, rep)
            seq_y, seq_S, seq_C = [], [], []
            for r in range(4):
                xr = ttnn.from_torch(x4[r : r + 1].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                yr = gdp0.forward_k2_k3_inplace(xr, st0, 1, bufs[1], save_snaps=False)
                seq_y.append(ttnn.to_torch(ttnn.get_device_tensors(yr)[0])[0, 0, 0, :].float())
                seq_S.append(torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st0.S)], dim=0))
                seq_C.append(torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st0.conv_packed)], dim=0))
                xr.deallocate(True); yr.deallocate(True)
            seq_y4 = torch.stack(seq_y, dim=0)
            c_y_ref = compare_tensors(seq_y4, ref_y4)
            c_S_ref = compare_tensors(seq_S[3], ref_S4)
            results["gates"]["M1_4steps_vs_ref"] = {"out": c_y_ref, "S": c_S_ref}
            print(f"[K2.3 4x M=1 vs Ref] out_PCC={c_y_ref['pcc']:.7f} max={c_y_ref['max_abs']:.2e} | "
                  f"S_PCC={c_S_ref['pcc']:.7f} max={c_S_ref['max_abs']:.2e}", flush=True)

            # --- 2. M=2 and M=4 verify vs sequential M=1 (bit-exact check!) ---
            for M in (2, 4):
                _reset_gdp_state(md, st0, rep)
                xm = ttnn.from_torch(x4[:M].reshape(1, 1, M, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                ym = gdp0.forward_k2_k3_inplace(xm, st0, M, bufs[M], save_snaps=True, snaps_S=sn_S[M], snaps_conv=sn_C[M])
                got_y = ttnn.to_torch(ttnn.get_device_tensors(ym)[0])[0, 0, :M, :].float()
                got_S = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st0.S)], dim=0)
                got_C = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st0.conv_packed)], dim=0)
                got_snS = [torch.cat([ttnn.to_torch(d)[r].float() for d in ttnn.get_device_tensors(sn_S[M])], dim=0) for r in range(M - 1)]
                got_snC = [torch.cat([ttnn.to_torch(d)[r].float() for d in ttnn.get_device_tensors(sn_C[M])], dim=0) for r in range(M - 1)]
                xm.deallocate(True); ym.deallocate(True)
                cy = compare_tensors(got_y, seq_y4[:M])
                cS = compare_tensors(got_S, seq_S[M - 1])
                cC = compare_tensors(got_C, seq_C[M - 1])
                snS_max = max(compare_tensors(got_snS[r], seq_S[r])["max_abs"] for r in range(M - 1))
                snC_max = max(compare_tensors(got_snC[r], seq_C[r])["max_abs"] for r in range(M - 1))
                results["gates"][f"M{M}_verify_vs_M1"] = {"out": cy, "S_max": cS["max_abs"], "C_max": cC["max_abs"], "snaps_S_max": snS_max, "snaps_C_max": snC_max}
                print(f"[K2.3 M={M} vs seq M=1] out_PCC={cy['pcc']:.7f} out_max={cy['max_abs']:.2e} "
                      f"S_max={cS['max_abs']:.2e} C_max={cC['max_abs']:.2e} snS={snS_max:.2e} snC={snC_max:.2e}", flush=True)

            # --- 3. Zero-trace allocation audit + Traced speed (us/layer) for M=1, M=2, M=4 ---
            for M, iters in ((1, 300), (2, 200), (4, 150)):
                xm = ttnn.from_torch(x4[:M].reshape(1, 1, M, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                def _run_fn(M=M, xm=xm):
                    y = gdp0.forward_k2_k3_inplace(
                        xm, st0, M, bufs[M],
                        save_snaps=(M > 1),
                        snaps_S=sn_S.get(M),
                        snaps_conv=sn_C.get(M),
                    )
                    y.deallocate(True)

                _run_fn()
                ttnn.synchronize_device(md)

                aud = TraceAllocationAuditor(sess, f"k2_3_M{M}", _run_fn)
                aud.check_op(f"gdp_k2_M{M}", _run_fn)
                rep_aud = aud.finalize(Path(f"/home/ttuser/work/nemochonk/raw/alloc_audit_k2_3_M{M}.json"))
                results["audit"][f"M{M}"] = {
                    "passed": rep_aud["passed"],
                    "max_dram_delta": rep_aud["max_dram_delta_per_bank"],
                    "max_l1_delta": rep_aud["max_l1_delta_per_bank"],
                }

                with sess.capture_trace(f"k2_3_M{M}", cq_id=0):
                    _run_fn()
                tid = sess.get_trace_id(f"k2_3_M{M}")
                for _ in range(5):
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                ts = time.perf_counter()
                for _ in range(iters):
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                us = (time.perf_counter() - ts) * 1e6 / iters
                sess.release_all_traces()
                xm.deallocate(True)
                results["speed_us"][f"M{M}"] = {"us_per_layer": round(us, 1), "ms_32_layers": round(us * 32.0 / 1000.0, 2)}
                print(f"[K2.3 Traced Full GDP M={M}] {us:6.1f} us/L | 32L = {us*32/1000:.2f} ms | audit={rep_aud['passed']}", flush=True)
        finally:
            for d in bufs.values():
                for t in d.values():
                    t.deallocate(True)
            for t in (*sn_S.values(), *sn_C.values()):
                t.deallocate(True)
            st0.deallocate()
            gdp0.deallocate()

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
