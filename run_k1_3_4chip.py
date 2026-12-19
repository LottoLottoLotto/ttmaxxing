"""Stage K1.3: 4-chip (1x4 mesh, TP=4), 1 full MoE layer (layers.5) with K1.

Tests:
  1. Full TP=4 ShortcutMoEK1 (router + K1 experts + all_reduce_tp + routed_norm + up_proj + shared_expert)
     vs PyTorch FP32 reference (rows=1 and rows=2)
  2. Zero-trace TraceAllocationAuditor check (max_dram_delta == 0)
  3. Traced 4-chip execution speed (100 iters, full MoE layer incl. all_reduces + shared expert)
Uses DeviceSession with internal deadline_s=150.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import WeightStore, decode_mxfp4, rms_norm, sigmoid_bias_topk
from nemochonk_tt.k1_moe import (
    NemoChonkBatchedExperts,
    NemoChonkTopKRouting,
    shuffle_for_banks,
    to_bank_sharded_bfp8,
)
from nemochonk_tt.lifecycle import DeviceSession, TraceAllocationAuditor
from nemochonk_tt.ops import (
    all_reduce_tp,
    clamped_relu2_tt,
    exact_rmsnorm,
    make_1d_mcast_cfg,
    make_compute_configs,
    to_norm_weight_fp32,
    to_weight_tile,
)

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")


def clamped_relu2_ref(x: torch.Tensor, scale: float = 16.0) -> torch.Tensor:
    y = torch.relu(scale * torch.tanh(x.float() / scale))
    return y * y


def metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
    af, bf = a.float().flatten(), b.float().flatten()
    diff = (af - bf).abs()
    pcc = float(torch.corrcoef(torch.stack([af, bf]))[0, 1].item())
    return {
        "pcc": round(pcc, 7),
        "max_abs": round(float(diff.max().item()), 6),
        "mean_abs": round(float(diff.mean().item()), 6),
        "ref_rms": round(float(bf.pow(2).mean().sqrt().item()), 6),
        "tt_rms": round(float(af.pow(2).mean().sqrt().item()), 6),
    }


def main():
    t0 = time.perf_counter()
    params = json.loads((MODEL_DIR / "params.json").read_text())
    store = WeightStore(MODEL_DIR)
    p = "layers.5"
    E, TOPK, LATENT, INTER_TOTAL, INTER_LOCAL = 512, 10, 768, 4096, 1024
    ROUTED_SCALE = params["moe"]["routed_scale"]
    CLAMP_SCALE = params["squared_relu_tanh_clamp_scale"]
    NORM_EPS = params["norm_eps"]

    # Decode all 512 experts (4 chips -> [4, E*LATENT, INTER_LOCAL] and [4, E*INTER_LOCAL, LATENT])
    t_dec = time.perf_counter()
    w1_full = torch.empty((E, LATENT, INTER_TOTAL), dtype=torch.float32)
    w2_full = torch.empty((E, INTER_TOTAL, LATENT), dtype=torch.float32)
    for e in range(E):
        r1 = store.get(f"{p}.experts.{e}.w1.weight")
        w1 = decode_mxfp4(r1, store.get(f"{p}.experts.{e}.w1.weight_scale")) if r1.dtype == torch.uint8 else r1.float()
        w1_full[e] = w1.t()
        r2 = store.get(f"{p}.experts.{e}.w2.weight")
        w2 = decode_mxfp4(r2, store.get(f"{p}.experts.{e}.w2.weight_scale")) if r2.dtype == torch.uint8 else r2.float()
        w2_full[e] = w2.t()

    # Concatenate each chip's bank-shuffled TP=4 slice along dim=1 (2D!) so ShardTensor2dMesh(dims=(None, 1))
    # gives every chip an exact 2D [E*K, N_local] tensor, identical to single-chip K1.2.
    w1_per_chip = torch.cat(
        [shuffle_for_banks(w1_full[:, :, c * INTER_LOCAL : (c + 1) * INTER_LOCAL], banks=8) for c in range(4)],
        dim=1,
    )  # [E*768, 4096] -> [E*768, 1024]/chip
    w2_per_chip = torch.cat(
        [shuffle_for_banks(w2_full[:, c * INTER_LOCAL : (c + 1) * INTER_LOCAL, :], banks=8) for c in range(4)],
        dim=1,
    )  # [E*1024, 3072] -> [E*1024, 768]/chip

    sh_w1_fp = store.get(f"{p}.shared_experts.w1.weight").float()
    sh_w2_fp = store.get(f"{p}.shared_experts.w2.weight").float()
    gate_w_fp = store.get(f"{p}.gate.weight").float()
    biases_fp = store.get(f"{p}.router_biases").float()
    down_proj_fp = store.get(f"{p}.routed_expert_down_proj.weight").float()
    routed_norm_fp = store.get(f"{p}.routed_expert_norm.weight").float()
    up_proj_fp = store.get(f"{p}.routed_expert_up_proj.weight").float()
    print(f"Decoded & bank-shuffled 4-chip layers.5 weights in {time.perf_counter() - t_dec:.2f}s")

    # CPU reference for rows=1 and rows=2
    torch.manual_seed(77)
    ffn_in_2 = torch.randn(2, 3072, dtype=torch.bfloat16) * 0.5
    sc_in_2 = torch.randn(2, 3072, dtype=torch.bfloat16) * 0.5

    ref_outs = {}
    ref_parts = {}
    ref_unions = {}
    for rows in (1, 2):
        fi = ffn_in_2[:rows].float()
        si = sc_in_2[:rows].float()
        sh_out = clamped_relu2_ref(fi @ sh_w1_fp.t(), CLAMP_SCALE) @ sh_w2_fp.t()
        logits = si @ gate_w_fp.t()
        ids, rw = sigmoid_bias_topk(logits, biases_fp, topk=TOPK, routed_scale=ROUTED_SCALE)
        lat = (si @ down_proj_fp.t()).bfloat16().float()
        routed_lat = torch.zeros(rows, LATENT, dtype=torch.float32)
        chip0_lat = torch.zeros(rows, LATENT, dtype=torch.float32)
        for r in range(rows):
            for k in range(TOPK):
                e = int(ids[r, k].item())
                w = float(rw[r, k].item())
                routed_lat[r] += (clamped_relu2_ref(lat[r] @ w1_full[e], CLAMP_SCALE) * w) @ w2_full[e]
                chip0_lat[r] += (clamped_relu2_ref(lat[r] @ w1_full[e, :, :INTER_LOCAL], CLAMP_SCALE) * w) @ w2_full[e, :INTER_LOCAL, :]
        routed_normed = rms_norm(routed_lat, routed_norm_fp, NORM_EPS)
        routed_out = routed_normed @ up_proj_fp.t()
        ref_outs[rows] = routed_out + sh_out
        ref_parts[rows] = {"sh_out": sh_out, "chip0_lat": chip0_lat, "routed_lat": routed_lat, "routed_out": routed_out}
        ref_unions[rows] = sorted(set(ids.reshape(-1).tolist()))

    results = {"stage": "K1.3", "accuracy": {}, "alloc_audit": {}, "speed_traced_us": {}}

    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=150) as sess:
        md = sess.mesh_device
        cfgs = make_compute_configs(md)
        rep_mapper = ttnn.ReplicateTensorToMesh(md)
        shard_col_mapper = ttnn.ShardTensor2dMesh(md, dims=(None, 1), mesh_shape=tuple(md.shape))

        w1_tt = to_bank_sharded_bfp8(
            md, w1_per_chip, num_experts=E, k_dim=LATENT, n_local=INTER_LOCAL, mesh_mapper=shard_col_mapper
        )
        w2_tt = to_bank_sharded_bfp8(
            md, w2_per_chip, num_experts=E, k_dim=INTER_LOCAL, n_local=LATENT, mesh_mapper=shard_col_mapper
        )
        print("w1_tt chip addrs:", [t.buffer_address() for t in ttnn.get_device_tensors(w1_tt)],
              "shapes:", [tuple(t.shape) for t in ttnn.get_device_tensors(w1_tt)])
        sh_w1 = to_weight_tile(md, sh_w1_fp, shard="col", dtype=ttnn.bfloat16)
        sh_w2 = to_weight_tile(md, sh_w2_fp, shard="row", dtype=ttnn.bfloat16)
        gate_w = to_weight_tile(md, gate_w_fp, shard="rep", dtype=ttnn.bfloat16)
        biases_tt = ttnn.from_torch(
            biases_fp.view(1, 1, 1, E), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep_mapper,
        )
        down_proj = to_weight_tile(md, down_proj_fp, shard="rep", dtype=ttnn.bfloat16)
        routed_norm_w = to_norm_weight_fp32(md, routed_norm_fp)
        up_proj = to_weight_tile(md, up_proj_fp, shard="rep", dtype=ttnn.bfloat16)

        pc_sh1 = make_1d_mcast_cfg(3072, 1024)
        pc_sh2 = make_1d_mcast_cfg(1024, 3072)
        pc_gate = make_1d_mcast_cfg(3072, 512)
        pc_down = make_1d_mcast_cfg(3072, 768)
        pc_up = make_1d_mcast_cfg(768, 3072)
        ttnn.synchronize_device(md)

        for rows in (1, 2):
            fi_tt = ttnn.from_torch(
                ffn_in_2[:rows].view(1, 1, rows, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep_mapper,
            )
            si_tt = ttnn.from_torch(
                sc_in_2[:rows].view(1, 1, rows, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep_mapper,
            )
            router = NemoChonkTopKRouting(md, num_experts=E, top_k=TOPK, rows=rows, routed_scale=ROUTED_SCALE)
            sel_tt, rw_tt = router.alloc_outputs()
            k1 = NemoChonkBatchedExperts(
                md, w1_tt, w2_tt, latent=LATENT, intermediate=INTER_LOCAL,
                num_experts=E, top_k=TOPK, rows=rows, up_splits=2, down_splits=1,
            )
            h_buf, out_buf = k1.alloc_buffers()
            scores_buf = ttnn.empty([1, 1, rows, E], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG)
            keys_buf = ttnn.empty([1, 1, rows, E], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG)

            def _run_layer():
                cfg = cfgs["hifi4_fp32"]
                pc1 = pc_sh1 if rows == 1 else None
                pc2 = pc_sh2 if rows == 1 else None
                pcg = pc_gate if rows == 1 else None
                pcd = pc_down if rows == 1 else None
                pcu = pc_up if rows == 1 else None

                # Shared expert
                sh_h = ttnn.linear(fi_tt, sh_w1, dtype=ttnn.float32, program_config=pc1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                sh_a = clamped_relu2_tt(sh_h, clamp_scale=CLAMP_SCALE, out_dtype=ttnn.bfloat16)
                sh_h.deallocate(True)
                sh_p = ttnn.linear(sh_a, sh_w2, dtype=ttnn.float32, program_config=pc2, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                sh_a.deallocate(True)
                sh_out = all_reduce_tp(sh_p, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

                # Router + K1 experts
                lg = ttnn.linear(si_tt, gate_w, dtype=ttnn.float32, program_config=pcg, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                ttnn.sigmoid(lg, output_tensor=scores_buf)
                lg.deallocate(True)
                ttnn.add(scores_buf, biases_tt, output_tensor=keys_buf)
                router.run(keys_buf, scores_buf, sel_tt, rw_tt)

                lat = ttnn.linear(si_tt, down_proj, dtype=ttnn.bfloat16, program_config=pcd, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfgs["hifi2_fp32"])
                k1.run(lat, sel_tt, rw_tt, h_buf, out_buf)
                lat.deallocate(True)

                routed_lat = ttnn.all_reduce(
                    out_buf, cluster_axis=1, num_links=2, topology=ttnn.Topology.Ring, memory_config=ttnn.L1_MEMORY_CONFIG
                )
                routed_normed = exact_rmsnorm(routed_lat, routed_norm_w, NORM_EPS, out_dtype=ttnn.bfloat16)
                routed_lat.deallocate(True)
                routed_out = ttnn.linear(routed_normed, up_proj, dtype=ttnn.float32, program_config=pcu, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                routed_normed.deallocate(True)

                total = ttnn.add(routed_out, sh_out, memory_config=ttnn.L1_MEMORY_CONFIG)
                routed_out.deallocate(True)
                sh_out.deallocate(True)
                return total

            # Warm + accuracy check
            out_tt = _run_layer()
            ttnn.synchronize_device(md)
            chip0_out = ttnn.to_torch(ttnn.get_device_tensors(out_tt)[0]).reshape(rows, 3072).float()
            chip0_k1 = ttnn.to_torch(ttnn.get_device_tensors(out_buf)[0]).reshape(rows, LATENT).float()
            chip0_sel = ttnn.to_torch(ttnn.get_device_tensors(sel_tt)[0]).reshape(-1).to(torch.int64)
            ucnt = int(chip0_sel[-1].item())
            uids = chip0_sel[:ucnt].tolist()
            ids_match = (uids == ref_unions[rows])
            m = metrics(chip0_out, ref_outs[rows])
            m_k1 = metrics(chip0_k1, ref_parts[rows]["chip0_lat"])
            print(f"[K1.3 4-chip rows={rows}] ids_match={ids_match} chip0_k1_PCC={m_k1['pcc']:.7f} "
                  f"total_PCC={m['pcc']:.7f} max_abs={m['max_abs']:.6f}")
            results["accuracy"][f"rows_{rows}"] = {
                "union_count": ucnt,
                "ids_exact_match": ids_match,
                "chip0_k1_metrics": m_k1,
                "metrics": m,
                "pass": bool(ids_match and m["pcc"] >= 0.9998),
            }
            out_tt.deallocate(True)

            # Zero-trace allocation audit + traced timing on rows=1
            if rows == 1:
                aud = TraceAllocationAuditor(sess, "k1_3_full_moe_layer", _run_layer)
                def _audit_thunk():
                    o = _run_layer()
                    o.deallocate(True)
                aud.check_op("k1_3_step", _audit_thunk)
                audit_summary = aud.finalize(Path("/home/ttuser/work/nemochonk/raw/alloc_audit_k1_3.json"))
                results["alloc_audit"] = audit_summary
                print(f"[K1.3 alloc_audit] max_dram_delta={audit_summary['max_dram_delta_per_bank']} "
                      f"max_l1_delta={audit_summary['max_l1_delta_per_bank']} passed={audit_summary['passed']}")

                out_persistent = ttnn.empty([1, 1, 1, 3072], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG)
                # Warm ttnn.copy before trace capture
                o_warm = _run_layer()
                ttnn.copy(o_warm, out_persistent)
                o_warm.deallocate(True)
                ttnn.synchronize_device(md)

                with sess.capture_trace("k1_3", cq_id=0):
                    o = _run_layer()
                    ttnn.copy(o, out_persistent)
                    o.deallocate(True)
                tid = sess.get_trace_id("k1_3")

                for _ in range(10):
                    sess.execute_trace(tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                N_ITERS = 100
                ts = time.perf_counter()
                for _ in range(N_ITERS):
                    sess.execute_trace(tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                us = (time.perf_counter() - ts) * 1e6 / N_ITERS
                results["speed_traced_us"]["rows_1_full_moe_4chip"] = {
                    "us_per_layer": round(us, 2),
                    "proj_28_layers_ms": round(us * 28 / 1000.0, 2),
                }
                print(f"[K1.3 4-chip traced full MoE layer] {us:.1f} us/layer ({us*28/1000:.2f} ms/28L)")
                sess.release_trace("k1_3")
                out_persistent.deallocate(True)

            for t in (fi_tt, si_tt, sel_tt, rw_tt, h_buf, out_buf, scores_buf, keys_buf):
                t.deallocate(True)

        for t in (w1_tt, w2_tt, sh_w1, sh_w2, gate_w, biases_tt, down_proj, routed_norm_w, up_proj):
            t.deallocate(True)

    results["all_pass"] = (
        all(v["pass"] for v in results["accuracy"].values())
        and results["alloc_audit"].get("passed", False)
    )
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = Path("/home/ttuser/work/nemochonk/raw/k1_3_4chip.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {out_path}; all_pass={results['all_pass']} ({results['elapsed_s']}s)")
    if not results["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
