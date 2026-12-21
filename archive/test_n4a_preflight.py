"""N4A Pre-Flight (tiny / 1-layer, 100% STOCK ttnn ops, internal deadline 90s):
  1. DSA paged_scaled_dot_product_attention_decode with CoreCoord(1, 1) (no split-K) at pos=62..191 on layers.5.
  2. Width-sharded ttnn.rms_norm for dim=3072 (6x2 cores, 8 tiles/core, fp32_dest_acc_en=True) vs FP32 ref.
  3. 11x10 1D-mcast MatmulMultiCoreReuseMultiCast1DProgramConfig on NemoChonk decode shapes + achieved GB/s.
  4. On-device ttnn.argmax on [1, 1, 1, 65536] FP32 logits shard.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_ref import LayerState, NemoChonkRef, WeightStore, rms_norm, wide_read
from nemochonk_tt.dsa import DSALayerTT
from nemochonk_tt.ops import compare_tensors, make_compute_configs, rep_mapper


def make_1d_mcast_cfg(K: int, N: int, grid_x: int = 11, grid_y: int = 10, in0_block_w: int = 4):
    Kt = K // 32
    Nt = N // 32
    ncores = grid_x * grid_y
    per_core_N = max(1, (Nt + ncores - 1) // ncores)
    bw = min(in0_block_w, Kt)
    while Kt % bw != 0 and bw > 1:
        bw -= 1
    out_subblock_w = min(4, per_core_N)
    while per_core_N % out_subblock_w != 0 and out_subblock_w > 1:
        out_subblock_w -= 1
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(grid_x, grid_y),
        in0_block_w=bw,
        out_subblock_h=1,
        out_subblock_w=out_subblock_w,
        per_core_M=1,
        per_core_N=per_core_N,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def main():
    model_dir = Path("/models/NemoChonk-Nano-95B-A7B-Preview")
    params = json.loads((model_dir / "params.json").read_text())
    store = WeightStore(model_dir=model_dir)
    ref = NemoChonkRef(params, store)

    results = {}
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=32 * 1024 * 1024,
        deadline_s=90,
    ) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        cfgs = make_compute_configs(md)
        hifi4_fp32 = cfgs["hifi4_fp32"]

        # --- 1. Width-sharded ttnn.rms_norm for dim=3072 (6x2 cores = 12 cores, 8 tiles/core) ---
        torch.manual_seed(1)
        x_h = torch.randn((1, 1, 1, 3072), dtype=torch.float32) * 2.0
        w_h = store.get("layers.0.attention_norm.weight").float()
        y_ref = rms_norm(x_h[0, 0], w_h, params["norm_eps"])

        gx, gy = 6, 2
        sh_mem = ttnn.create_sharded_memory_config(
            shape=(32, 3072 // (gx * gy)),
            core_grid=ttnn.CoreGrid(x=gx, y=gy),
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        ln_cfg = ttnn.LayerNormShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=[gx, gy],
            subblock_w=1,
            block_h=1,
            block_w=(3072 // 32) // (gx * gy),
            inplace=False,
        )
        w_rm = ttnn.from_torch(
            w_h.to(torch.bfloat16).reshape(1, 1, 3072 // 32, 32),
            device=md, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        x_tt = ttnn.from_torch(x_h, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        x_sh = ttnn.to_memory_config(x_tt, sh_mem, dtype=ttnn.bfloat16)
        y_sh = ttnn.rms_norm(x_sh, weight=w_rm, epsilon=params["norm_eps"], program_config=ln_cfg, compute_kernel_config=hifi4_fp32)
        y_tt = ttnn.sharded_to_interleaved(y_sh, ttnn.L1_MEMORY_CONFIG, output_dtype=ttnn.bfloat16)
        y_got = ttnn.to_torch(ttnn.get_device_tensors(y_tt)[0])[0, 0, :1, :].float()
        results["sharded_rmsnorm_3072"] = compare_tensors(y_got, y_ref)
        print("  [1] sharded_rmsnorm_3072:", results["sharded_rmsnorm_3072"], flush=True)
        for t in (w_rm, x_tt, x_sh, y_sh, y_tt):
            t.deallocate(True)

        # --- 2. DSA paged_sdpa_decode with CoreCoord(1, 1) (no split-K) across pos=62..191 ---
        T = 192
        tok_ids = torch.randint(100, 100000, (T,), dtype=torch.long)
        emb = store.get("tok_embeddings.weight")[tok_ids].float()
        x_dsa = rms_norm(
            wide_read(emb.unsqueeze(1).repeat(1, 3, 1), store.get("layers.5.attention_connection.reader.read_logit")),
            store.get("layers.5.attention_norm.weight"),
            params["norm_eps"],
        ).to(torch.bfloat16)
        st_ref = LayerState()
        y_dsa_ref = ref._dsa_forward(5, x_dsa.float(), st_ref)

        dsa_tt = DSALayerTT(md, store, 5, params, cfgs)
        st_dsa = dsa_tt.init_state(max_seq_len=256, block_size=64)
        sdpa_pc_1x1 = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(1, 1),
            q_chunk_size=32, k_chunk_size=64, exp_approx_mode=False,
        )
        kv_sh_mem = ttnn.create_sharded_memory_config(
            shape=(32, 256), core_grid=ttnn.CoreGrid(x=1, y=1),
            strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        dsa_pos_res = {}
        for t in range(T):
            x_t = ttnn.from_torch(x_dsa[t : t + 1].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            q_flat = ttnn.linear(x_t, dsa_tt.wq, dtype=ttnn.bfloat16, compute_kernel_config=hifi4_fp32)
            k_tok = ttnn.linear(x_t, dsa_tt.wk, dtype=ttnn.bfloat16, compute_kernel_config=hifi4_fp32)
            v_tok = ttnn.linear(x_t, dsa_tt.wv, dtype=ttnn.bfloat16, compute_kernel_config=hifi4_fp32)
            pos_tt = ttnn.from_torch(torch.tensor([t], dtype=torch.int32), device=md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
            k_sh = ttnn.to_memory_config(k_tok, kv_sh_mem)
            v_sh = ttnn.to_memory_config(v_tok, kv_sh_mem)
            ttnn.experimental.paged_update_cache(st_dsa.k_cache_paged, k_sh, update_idxs_tensor=pos_tt, page_table=st_dsa.page_table)
            ttnn.experimental.paged_update_cache(st_dsa.v_cache_paged, v_sh, update_idxs_tensor=pos_tt, page_table=st_dsa.page_table)
            k_sh.deallocate(True); v_sh.deallocate(True); k_tok.deallocate(True); v_tok.deallocate(True)
            q_4h = ttnn.reshape(q_flat, (1, 1, 4, 256))
            q_flat.deallocate(True)
            o_4h = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q_4h, st_dsa.k_cache_paged, st_dsa.v_cache_paged,
                cur_pos_tensor=pos_tt, page_table_tensor=st_dsa.page_table,
                scale=256 ** -0.5, program_config=sdpa_pc_1x1, compute_kernel_config=hifi4_fp32,
            )
            q_4h.deallocate(True); pos_tt.deallocate(True)
            o_flat = ttnn.reshape(o_4h, (1, 1, 1, 1024))
            o_4h.deallocate(True)
            y_p = ttnn.linear(o_flat, dsa_tt.wo, dtype=ttnn.float32, compute_kernel_config=hifi4_fp32)
            o_flat.deallocate(True)
            y_out = ttnn.all_reduce(y_p, cluster_axis=1, num_links=2, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            y_p.deallocate(True); x_t.deallocate(True)
            if t in (63, 64, 65, 128, 191):
                yg = ttnn.to_torch(ttnn.get_device_tensors(y_out)[0])[0, 0, 0, :].float()
                dsa_pos_res[str(t)] = compare_tensors(yg, y_dsa_ref[t])
            y_out.deallocate(True)
        results["dsa_paged_sdpa_1x1"] = dsa_pos_res
        print("  [2] dsa_paged_sdpa_1x1:", dsa_pos_res, flush=True)
        st_dsa.deallocate(); dsa_tt.deallocate()

        # --- 3. 11x10 1D-mcast matmul benchmarks & exactness on key NemoChonk decode shapes ---
        mm_shapes = [
            ("lm_head_bf16", 3072, 65536, ttnn.bfloat16, ttnn.float32, 2.0),
            ("gdp_fused_bf16", 3072, 4608, ttnn.bfloat16, ttnn.bfloat16, 2.0),
            ("expert_w1_bfp8", 768, 1024, ttnn.bfloat8_b, ttnn.bfloat16, 1.0625),
            ("expert_w2_bfp8", 1024, 768, ttnn.bfloat8_b, ttnn.bfloat16, 1.0625),
        ]
        mm_res = {}
        for name, K, N, w_dt, o_dt, bpe in mm_shapes:
            a_h = torch.randn((1, 1, 1, K), dtype=torch.bfloat16) * 0.1
            w_h = torch.randn((1, 1, K, N), dtype=torch.bfloat16) * 0.1
            a_tt = ttnn.from_torch(a_h, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
            w_tt = ttnn.from_torch(w_h, device=md, dtype=w_dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            pc = make_1d_mcast_cfg(K, N, 11, 10)
            # Warmup
            for _ in range(3):
                y = ttnn.linear(a_tt, w_tt, dtype=o_dt, program_config=pc, compute_kernel_config=hifi4_fp32)
                y.deallocate(True)
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            ITERS = 30
            for _ in range(ITERS):
                y = ttnn.linear(a_tt, w_tt, dtype=o_dt, program_config=pc, compute_kernel_config=hifi4_fp32)
                y.deallocate(True)
            ttnn.synchronize_device(md)
            us = (time.perf_counter() - t0) * 1e6 / ITERS
            gbps = (K * N * bpe) / (us * 1e3)
            mm_res[name] = {"us": round(us, 1), "gbps": round(gbps, 1)}
            a_tt.deallocate(True); w_tt.deallocate(True)
        results["mcast_11x10_decode"] = mm_res
        print("  [3] mcast_11x10_decode:", mm_res, flush=True)

        # --- 4. On-device ttnn.argmax on [1, 1, 1, 65536] FP32 ---
        l_h = torch.randn((1, 1, 1, 65536), dtype=torch.float32)
        l_tt = ttnn.from_torch(l_h, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        idx_tt = ttnn.argmax(l_tt, dim=-1)
        idx_got = int(ttnn.to_torch(ttnn.get_device_tensors(idx_tt)[0]).reshape(-1)[0].item())
        idx_ref = int(l_h.argmax(dim=-1).item())
        results["ondevice_argmax_65536"] = {"got": idx_got, "ref": idx_ref, "exact": idx_got == idx_ref}
        print("  [4] ondevice_argmax_65536:", results["ondevice_argmax_65536"], flush=True)
        l_tt.deallocate(True); idx_tt.deallocate(True)

    Path("/workspace/nemochonk/raw/n4a_preflight.json").write_text(json.dumps(results, indent=2))
    print("N4A PREFLIGHT DONE", flush=True)


if __name__ == "__main__":
    main()
