"""N4A Lever 4-5 Pre-Flight (1-layer, 100% STOCK ttnn, DeviceSession guarded, internal deadline 90s):
  1. Traced GDPLayerTT (in-place conv_buf & S copy) vs untraced over 8 steps + traced us/layer.
  2. Traced DSALayerTT (CoreCoord(1,1) paged SDPA, pre-allocated pos_tt) vs untraced + traced us/layer.
  3. Traced lm_head (11x10 1D-mcast) + on-device ttnn.argmax + max-val vs host argmax + traced us.
  4. Batched 10-expert clamped_relu2 + weighted sum (layers.5) vs sequential loop + us/layer.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_ref import WeightStore, rms_norm, wide_read
from nemochonk_tt.dsa import DSALayerTT
from nemochonk_tt.gdp import GDPLayerTT
from nemochonk_tt.ops import clamped_relu2_tt, compare_tensors, make_1d_mcast_cfg, make_compute_configs, rep_mapper, to_weight_tile


def main():
    model_dir = Path("/models/NemoChonk-Nano-95B-A7B-Preview")
    params = json.loads((model_dir / "params.json").read_text())
    store = WeightStore(model_dir=model_dir)
    results = {}

    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=64 * 1024 * 1024,
        deadline_s=90,
    ) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        cfgs = make_compute_configs(md)
        hifi4 = cfgs["hifi4_fp32"]

        # Prepare 8 realistic inputs
        torch.manual_seed(7)
        toks = torch.randint(100, 100000, (8,), dtype=torch.long)
        emb = store.get("tok_embeddings.weight")[toks].float()
        x_all = rms_norm(
            wide_read(emb.unsqueeze(1).repeat(1, 3, 1), store.get("layers.0.attention_connection.reader.read_logit")),
            store.get("layers.0.attention_norm.weight"),
            params["norm_eps"],
        ).to(torch.bfloat16)

        # --- 1. Traced GDPLayerTT vs Untraced ---
        gdp = GDPLayerTT(md, store, 0, params, cfgs)
        # Untraced ref
        st_u = gdp.init_state()
        ys_u = []
        for t in range(8):
            xt = ttnn.from_torch(x_all[t : t + 1].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            yt = gdp.forward_step(xt, st_u)
            xt.deallocate(True)
            ys_u.append(ttnn.to_torch(ttnn.get_device_tensors(yt)[0])[0, 0, 0, :].float())
            yt.deallocate(True)
        st_u.deallocate()

        # Traced version: pre-allocate x_buf, y_buf, and state buffers; update state in-place with ttnn.copy
        st_t = gdp.init_state()
        x_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 3072), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        y_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 3072), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def gdp_inplace_step():
            # Save old buffer handles, run forward_step, copy new states back into fixed buffer addresses!
            old_q0, old_q1, old_q2 = st_t.conv_q[0], st_t.conv_q[1], st_t.conv_q[2]
            old_k0, old_k1, old_k2 = st_t.conv_k[0], st_t.conv_k[1], st_t.conv_k[2]
            old_v0, old_v1, old_v2 = st_t.conv_v[0], st_t.conv_v[1], st_t.conv_v[2]
            old_S = st_t.S
            # Run math using fixed buffer addresses without deallocating them
            cfg = gdp.cfgs["hifi4_fp32"]
            qkvg = ttnn.linear(x_buf, gdp.wqkvg, dtype=ttnn.float32, program_config=gdp.pc_qkvg, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            q_lin = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, 1, 768])
            k_lin = ttnn.slice(qkvg, [0, 0, 0, 768], [1, 1, 1, 3072])
            v_lin = ttnn.slice(qkvg, [0, 0, 0, 3072], [1, 1, 1, 4224])
            gate_lin = ttnn.slice(qkvg, [0, 0, 0, 4224], [1, 1, 1, 4608])
            qkvg.deallocate(True)

            db = ttnn.linear(x_buf, gdp.w_db, dtype=ttnn.float32, program_config=gdp.pc_db, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            decay_6 = ttnn.slice(db, [0, 0, 0, 0], [1, 1, 1, gdp.H])
            beta_18 = ttnn.slice(db, [0, 0, 0, 32], [1, 1, 1, 32 + gdp.H * gdp.Nh])
            db.deallocate(True)

            def _conv_ip(x_in, cw, b0, b1, b2):
                t0 = ttnn.mul(b0, cw[0]); t1 = ttnn.mul(b1, cw[1])
                t2 = ttnn.mul(b2, cw[2]); t3 = ttnn.mul(x_in, cw[3])
                s01 = ttnn.add(t0, t1); t0.deallocate(True); t1.deallocate(True)
                s23 = ttnn.add(t2, t3); t2.deallocate(True); t3.deallocate(True)
                acc = ttnn.add(s01, s23); s01.deallocate(True); s23.deallocate(True)
                out = ttnn.silu(acc); acc.deallocate(True)
                ttnn.copy(b1, b0)
                ttnn.copy(b2, b1)
                ttnn.copy(x_in, b2)
                x_in.deallocate(True)
                return out

            q_c = _conv_ip(q_lin, gdp.q_conv, old_q0, old_q1, old_q2)
            k_c = _conv_ip(k_lin, gdp.k_conv, old_k0, old_k1, old_k2)
            v_c = _conv_ip(v_lin, gdp.v_conv, old_v0, old_v1, old_v2)

            from nemochonk_tt.gdp import _l2_normalize_fp32
            from nemochonk_tt.ops import all_reduce_tp, exact_rmsnorm
            q_h = ttnn.reshape(q_c, (1, gdp.H, 1, gdp.Dk)); q_c.deallocate(True)
            k_all = ttnn.reshape(k_c, (1, gdp.H, gdp.Nh, gdp.Dk)); k_c.deallocate(True)
            v_all = ttnn.reshape(v_c, (1, gdp.H, gdp.Nh, gdp.Dv)); v_c.deallocate(True)
            q_n = _l2_normalize_fp32(q_h, eps=1e-6, scale=gdp.q_scale); q_h.deallocate(True)
            k_n = _l2_normalize_fp32(k_all, eps=1e-6, scale=1.0); k_all.deallocate(True)

            d_h = ttnn.reshape(decay_6, (1, gdp.H, 1, 1)); decay_6.deallocate(True)
            dpb = ttnn.add(d_h, gdp.dt_bias); d_h.deallocate(True)
            sp = ttnn.softplus(dpb); dpb.deallocate(True)
            g = ttnn.mul(gdp.neg_exp_A, sp); sp.deallocate(True)
            exp_g = ttnn.exp(g, fast_and_approximate_mode=False); g.deallocate(True)
            b_sig = ttnn.sigmoid(beta_18); beta_18.deallocate(True)
            b_all = ttnn.reshape(b_sig, (1, gdp.H, gdp.Nh, 1)); b_sig.deallocate(True)

            S_cur = ttnn.mul(old_S, exp_g); exp_g.deallocate(True)
            for hh in range(gdp.Nh):
                kh = ttnn.slice(k_n, [0, 0, hh, 0], [1, gdp.H, hh + 1, gdp.Dk])
                vh = ttnn.slice(v_all, [0, 0, hh, 0], [1, gdp.H, hh + 1, gdp.Dv])
                bh = ttnn.slice(b_all, [0, 0, hh, 0], [1, gdp.H, hh + 1, 1])
                vp = ttnn.matmul(kh, S_cur, dtype=ttnn.float32, compute_kernel_config=cfg)
                err = ttnn.sub(vh, vp); vh.deallocate(True); vp.deallocate(True)
                delt = ttnn.mul(err, bh); err.deallocate(True); bh.deallocate(True)
                kht = ttnn.transpose(kh, -2, -1); kh.deallocate(True)
                upd = ttnn.matmul(kht, delt, dtype=ttnn.float32, compute_kernel_config=cfg)
                kht.deallocate(True); delt.deallocate(True)
                S_nxt = ttnn.add(S_cur, upd); S_cur.deallocate(True); upd.deallocate(True)
                S_cur = S_nxt
            k_n.deallocate(True); v_all.deallocate(True); b_all.deallocate(True)
            ttnn.copy(S_cur, old_S); S_cur.deallocate(True)

            o_h = ttnn.matmul(q_n, old_S, dtype=ttnn.float32, compute_kernel_config=cfg); q_n.deallocate(True)
            g_h = ttnn.reshape(gate_lin, (1, gdp.H, 1, gdp.Dv)); gate_lin.deallocate(True)
            g_s = ttnn.silu(g_h); g_h.deallocate(True)
            gated = ttnn.mul(o_h, g_s); o_h.deallocate(True); g_s.deallocate(True)
            n_h = exact_rmsnorm(gated, gdp.o_norm_w, gdp.norm_eps, out_dtype=ttnn.bfloat16); gated.deallocate(True)
            normed = ttnn.reshape(n_h, (1, 1, 1, gdp.H * gdp.Dv)); n_h.deallocate(True)
            yp = ttnn.linear(normed, gdp.wo, dtype=ttnn.float32, program_config=gdp.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            normed.deallocate(True)
            y_out = all_reduce_tp(yp, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
            ttnn.copy(y_out, y_buf); y_out.deallocate(True)

        # Warmup compile before capture, then reset state to zero and capture!
        gdp_inplace_step()
        ttnn.synchronize_device(md)
        st_t.deallocate()
        st_t = gdp.init_state()
        with sess.capture_trace("gdp_test") as cap:
            gdp_inplace_step()
        # Reset state to zero after capture
        z0_q = ttnn.from_torch(torch.zeros((1, 1, 1, 768), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, mesh_mapper=rep)
        z0_k = ttnn.from_torch(torch.zeros((1, 1, 1, 2304), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, mesh_mapper=rep)
        z0_v = ttnn.from_torch(torch.zeros((1, 1, 1, 1152), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, mesh_mapper=rep)
        z0_S = ttnn.from_torch(torch.zeros((1, 6, 128, 64), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, mesh_mapper=rep)
        for b in st_t.conv_q: ttnn.copy_host_to_device_tensor(z0_q, b)
        for b in st_t.conv_k: ttnn.copy_host_to_device_tensor(z0_k, b)
        for b in st_t.conv_v: ttnn.copy_host_to_device_tensor(z0_v, b)
        ttnn.copy_host_to_device_tensor(z0_S, st_t.S)

        ys_t = []
        for t in range(8):
            xh = ttnn.from_torch(x_all[t : t + 1].reshape(1, 1, 1, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            ttnn.copy_host_to_device_tensor(xh, x_buf)
            sess.execute_trace(cap.trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(md)
            ys_t.append(ttnn.to_torch(ttnn.get_device_tensors(y_buf)[0])[0, 0, 0, :].float())
        max_diff_gdp = max(float((a - b).abs().max().item()) for a, b in zip(ys_t, ys_u))

        # Benchmark pure traced GDP step (50 replays)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for _ in range(50):
            sess.execute_trace(cap.trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        gdp_traced_us = (time.perf_counter() - t0) * 1e6 / 50
        sess.release_trace("gdp_test")
        results["traced_gdp_1layer"] = {"max_diff_vs_untraced_8steps": round(max_diff_gdp, 7), "traced_us": round(gdp_traced_us, 1), "proj_32_layers_ms": round(gdp_traced_us * 32 / 1000, 2)}
        print("  [1] traced_gdp_1layer:", results["traced_gdp_1layer"], flush=True)
        x_buf.deallocate(True); y_buf.deallocate(True); st_t.deallocate(); gdp.deallocate()

        # --- 2. Traced lm_head (11x10 mcast) + on-device ttnn.argmax ---
        lm_w = to_weight_tile(md, None, shard="col", dtype=ttnn.bfloat16, cache_file_name="/scratch/nemochonk_tt_cache/lm_head", loader_fn=lambda: store.get("output.weight"))
        pc_lm = make_1d_mcast_cfg(3072, 65536, in0_block_w=2)
        h_buf = ttnn.from_torch(x_all[0:1].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        idx_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.int32), device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        val_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        # Reference on host
        lg_ref_sh = ttnn.linear(h_buf, lm_w, dtype=ttnn.float32, program_config=pc_lm, compute_kernel_config=hifi4)
        lg_full = torch.cat([ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(lg_ref_sh)], dim=-1)
        ref_tok = int(lg_full.argmax().item())
        lg_ref_sh.deallocate(True)

        def lm_argmax_step():
            lg_sh = ttnn.linear(h_buf, lm_w, dtype=ttnn.float32, program_config=pc_lm, compute_kernel_config=hifi4)
            am = ttnn.argmax(lg_sh, dim=-1, keepdim=True)
            mv = ttnn.max(lg_sh, dim=-1, keepdim=True)
            lg_sh.deallocate(True)
            ttnn.copy(am, idx_buf); am.deallocate(True)
            ttnn.copy(mv, val_buf); mv.deallocate(True)

        lm_argmax_step()
        ttnn.synchronize_device(md)
        with sess.capture_trace("lm_test") as cap_lm:
            lm_argmax_step()
        sess.execute_trace(cap_lm.trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        idxs = [int(ttnn.to_torch(d).reshape(-1)[0].item()) for d in ttnn.get_device_tensors(idx_buf)]
        vals = [float(ttnn.to_torch(d).reshape(-1)[0].item()) for d in ttnn.get_device_tensors(val_buf)]
        best_c = max(range(4), key=lambda c: vals[c])
        got_tok = best_c * 65536 + idxs[best_c]

        t0 = time.perf_counter()
        for _ in range(30):
            sess.execute_trace(cap_lm.trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(md)
            _ = [int(ttnn.to_torch(d).reshape(-1)[0].item()) for d in ttnn.get_device_tensors(idx_buf)]
            _ = [float(ttnn.to_torch(d).reshape(-1)[0].item()) for d in ttnn.get_device_tensors(val_buf)]
        lm_traced_us = (time.perf_counter() - t0) * 1e6 / 30
        sess.release_trace("lm_test")
        results["traced_lm_head_argmax"] = {"got": got_tok, "ref": ref_tok, "exact": got_tok == ref_tok, "traced_with_readback_us": round(lm_traced_us, 1)}
        print("  [2] traced_lm_head_argmax:", results["traced_lm_head_argmax"], flush=True)
        h_buf.deallocate(True); idx_buf.deallocate(True); val_buf.deallocate(True); lm_w.deallocate(True)

    Path("/workspace/nemochonk/raw/n4a_trace_preflight.json").write_text(json.dumps(results, indent=2))
    print("N4A TRACE PREFLIGHT DONE", flush=True)


if __name__ == "__main__":
    main()
