"""N2.3: One DSA Sparse-Attention Layer (layers.5) + Top-2048 Indexer (4 chips, STOCK ttnn).

Tests on real layers.5 weights vs nemochonk_ref.py (UNVALIDATED):
  1. Short context (T=64 <= 2048): paged_scaled_dot_product_attention_decode vs exact FP32 MQA vs CPU ref.
  2. Sparse context (T=2500 > topk=2048): pre-populate 2,499 tokens of KV + indexer K cache, then run
     token 2,500 through the full top-2048 indexer + sparse MQA path; report indexer score PCC,
     top-2048 index overlap (/2048), and layer output PCC/max_abs/rms_ratio.
Internal deadline: 180s.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_ref import LayerState, NemoChonkRef, WeightStore, rms_norm, wide_read
from nemochonk_tt.dsa import DSALayerTT
from nemochonk_tt.ops import compare_tensors, make_compute_configs, rep_mapper


def main():
    model_dir = Path("/models/NemoChonk-Nano-95B-A7B-Preview")
    params = json.loads((model_dir / "params.json").read_text())
    store = WeightStore(model_dir=model_dir)
    ref = NemoChonkRef(params, store)

    T_LONG = 2500
    torch.manual_seed(555)
    tok_ids = torch.randint(100, 100000, (T_LONG,), dtype=torch.long)
    emb = store.get("tok_embeddings.weight")[tok_ids].float()
    streams0 = emb.unsqueeze(1).repeat(1, 3, 1)
    x_in_all = rms_norm(
        wide_read(streams0, store.get("layers.5.attention_connection.reader.read_logit")),
        store.get("layers.5.attention_norm.weight"),
        params["norm_eps"],
    )
    x_in_bf16 = x_in_all.to(torch.bfloat16)

    # --- CPU Ref (UNVALIDATED) ---
    # Test 1: T=64 short context
    st_ref_short = LayerState()
    y_ref_short = ref._dsa_forward(5, x_in_bf16[:64].float(), st_ref_short)  # [64, 3072]

    # Test 2: T=2500 sparse context (compute prefix K/V/idx_K directly then step 2499 with indexer topk=2048)
    p = "layers.5.attention"
    ip = f"{p}.indexer"
    x_f = x_in_bf16.float()
    k_all_ref = F.linear(x_f, store.get(f"{p}.wk.weight").float())  # [2500, 256]
    v_all_ref = F.linear(x_f, store.get(f"{p}.wv.weight").float())  # [2500, 256]
    idx_nh = params["dsa"]["n_heads"]
    idx_hd = params["dsa"]["head_dim"]
    ik_all_ref = F.layer_norm(
        F.linear(x_f, store.get(f"{ip}.wk.weight").float()),
        (idx_hd,),
        store.get(f"{ip}.k_norm.weight").float(),
        store.get(f"{ip}.k_norm.bias").float(),
        params["dsa"]["norm_eps"],
    )  # [2500, idx_hd]

    # Reference indexer scores & output at last position (pos=2499, cur_len=2500)
    x_last = x_f[T_LONG - 1 : T_LONG]
    qn_ref = F.layer_norm(
        x_last, (3072,),
        store.get(f"{ip}.q_input_norm.weight").float(),
        store.get(f"{ip}.q_input_norm.bias").float(),
        params["dsa"]["norm_eps"],
    )
    iq_ref = F.linear(qn_ref, store.get(f"{ip}.wq_b.weight").float()).view(idx_nh, idx_hd)
    iw_ref = F.linear(x_last, store.get(f"{ip}.weights_proj.weight").float()).view(idx_nh)
    sc_ref = torch.einsum("h,hs->s", iw_ref, F.relu(torch.einsum("hd,sd->hs", iq_ref, ik_all_ref)))  # [2500]
    sel_ref = torch.topk(sc_ref, k=2048, dim=-1).indices

    st_ref_long = LayerState(
        k_cache=k_all_ref[: T_LONG - 1].clone(),
        v_cache=v_all_ref[: T_LONG - 1].clone(),
        idx_k_cache=ik_all_ref[: T_LONG - 1].clone(),
    )
    y_ref_last = ref._dsa_forward(5, x_last, st_ref_long)[0]  # [3072]

    results = {
        "component": "N2.3_dsa_layer5_indexer",
        "reference_status": "UNVALIDATED",
        "T_short": 64,
        "T_long": T_LONG,
        "topk": 2048,
    }

    t0 = time.perf_counter()
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=32 * 1024 * 1024,
        deadline_s=180,
    ) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        cfgs = make_compute_configs(md)

        dsa_tt = DSALayerTT(md, store, 5, params, cfgs)

        # --- Test 1: T=64 sequential decode via paged_scaled_dot_product_attention_decode ---
        st_short = dsa_tt.init_state(max_seq_len=128, block_size=64)
        ys_short = []
        for t in range(64):
            x_t = ttnn.from_torch(
                x_in_bf16[t : t + 1].reshape(1, 1, 1, 3072),
                device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep,
            )
            y_t = dsa_tt.forward_decode_step(x_t, st_short, use_paged_sdpa_if_short=True)
            x_t.deallocate(True)
            ys_short.append(ttnn.to_torch(ttnn.get_device_tensors(y_t)[0])[0, 0, 0, :].float())
            y_t.deallocate(True)
        y_short_got = torch.stack(ys_short, dim=0)
        results["short_T64_paged_sdpa"] = compare_tensors(y_short_got, y_ref_short)
        results["short_T64_last_pos"] = compare_tensors(y_short_got[-1], y_ref_short[-1])
        print("  [1] short_T64_paged_sdpa:", results["short_T64_paged_sdpa"], flush=True)
        st_short.deallocate()

        # --- Test 2: T=2500 (> topk=2048) full indexer + sparse MQA ---
        st_long = dsa_tt.init_state(max_seq_len=2560, block_size=64)
        # Pre-populate prefix [0..2498] using device projections in batches of 128 so KV & idx_K come from device!
        for start in range(0, T_LONG - 1, 128):
            end = min(start + 128, T_LONG - 1)
            x_b = ttnn.from_torch(
                x_in_bf16[start:end].reshape(1, 1, end - start, 3072),
                device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep,
            )
            kb = ttnn.linear(x_b, dsa_tt.wk, dtype=ttnn.bfloat16, compute_kernel_config=cfgs["hifi4_fp32"])
            vb = ttnn.linear(x_b, dsa_tt.wv, dtype=ttnn.bfloat16, compute_kernel_config=cfgs["hifi4_fp32"])
            ikb = dsa_tt.compute_indexer_k(x_b)
            st_long.k_flat_host[start:end] = ttnn.to_torch(ttnn.get_device_tensors(kb)[0])[0, 0, : end - start, :].to(torch.bfloat16)
            st_long.v_flat_host[start:end] = ttnn.to_torch(ttnn.get_device_tensors(vb)[0])[0, 0, : end - start, :].to(torch.bfloat16)
            st_long.idx_k_cache[start:end] = ttnn.to_torch(ttnn.get_device_tensors(ikb)[0])[0, 0, : end - start, :].float()
            x_b.deallocate(True); kb.deallocate(True); vb.deallocate(True); ikb.deallocate(True)
        st_long.cur_len = T_LONG - 1

        # Now run final token (pos=2499, cur_len=2500 > 2048) through full indexer + sparse MQA
        x_last_tt = ttnn.from_torch(
            x_in_bf16[T_LONG - 1 : T_LONG].reshape(1, 1, 1, 3072),
            device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep,
        )
        y_last_tt, dbg = dsa_tt.forward_decode_step(x_last_tt, st_long, return_debug=True)
        x_last_tt.deallocate(True)
        y_last_got = ttnn.to_torch(ttnn.get_device_tensors(y_last_tt)[0])[0, 0, 0, :].float()
        y_last_tt.deallocate(True)

        sc_got = dbg["indexer_scores"]
        sel_got = dbg["topk_indices"]
        overlap = len(set(sel_got.tolist()) & set(sel_ref.tolist()))
        results["long_T2500_indexer_scores"] = compare_tensors(sc_got, sc_ref)
        results["long_T2500_topk_overlap"] = f"{overlap}/2048 ({100.0 * overlap / 2048:.2f}%)"
        results["long_T2500_output"] = compare_tensors(y_last_got, y_ref_last)
        print("  [2] long_T2500_indexer_scores:", results["long_T2500_indexer_scores"], flush=True)
        print("  [2] long_T2500_topk_overlap  :", results["long_T2500_topk_overlap"], flush=True)
        print("  [2] long_T2500_output        :", results["long_T2500_output"], flush=True)

        st_long.deallocate()
        dsa_tt.deallocate()

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = Path("/workspace/nemochonk/raw/n2_3_dsa_indexer.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"N2.3 DONE in {results['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
