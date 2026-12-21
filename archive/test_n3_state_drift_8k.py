"""N3 Step 3a: 8,192-Token State-Carrying Layer Drift Gate (GDP layers.0 + DSA layers.5 + top-2048 indexer).

Compares TT 4-chip sequential state carry vs nemochonk_ref.py (UNVALIDATED) at depths 256..8192.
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
from nemochonk_tt.gdp import GDPLayerTT
from nemochonk_tt.ops import compare_tensors, make_compute_configs, rep_mapper


def main():
    model_dir = Path("/models/NemoChonk-Nano-95B-A7B-Preview")
    params = json.loads((model_dir / "params.json").read_text())
    store = WeightStore(model_dir=model_dir)
    ref = NemoChonkRef(params, store)

    T = 8192
    gdp_cps = [256, 1024, 2048, 4096, 6144, 8192]
    dsa_cps = [2048, 4096, 8192]

    torch.manual_seed(8192)
    tok_ids = torch.randint(100, 100000, (T,), dtype=torch.long)
    emb = store.get("tok_embeddings.weight")[tok_ids].float()
    streams0 = emb.unsqueeze(1).repeat(1, 3, 1)

    x_gdp_bf16 = rms_norm(
        wide_read(streams0, store.get("layers.0.attention_connection.reader.read_logit")),
        store.get("layers.0.attention_norm.weight"),
        params["norm_eps"],
    ).to(torch.bfloat16)

    x_dsa_bf16 = rms_norm(
        wide_read(streams0, store.get("layers.5.attention_connection.reader.read_logit")),
        store.get("layers.5.attention_norm.weight"),
        params["norm_eps"],
    ).to(torch.bfloat16)

    # --- CPU Ref: GDP layers.0 over 8,192 tokens ---
    st_gdp_ref = LayerState()
    gdp_y_ref = {}
    gdp_S_ref = {}
    prev = 0
    for cp in gdp_cps:
        yc = ref._gdp_forward(0, x_gdp_bf16[prev:cp].float(), st_gdp_ref)
        gdp_y_ref[cp] = yc[-1].clone()
        gdp_S_ref[cp] = st_gdp_ref.ssm_state.clone()
        prev = cp

    # --- CPU Ref: DSA layers.5 at depths 2048, 4096, 8192 ---
    p = "layers.5.attention"
    ip = f"{p}.indexer"
    xf = x_dsa_bf16.float()
    k_all_ref = F.linear(xf, store.get(f"{p}.wk.weight").float())
    v_all_ref = F.linear(xf, store.get(f"{p}.wv.weight").float())
    ik_all_ref = F.layer_norm(
        F.linear(xf, store.get(f"{ip}.wk.weight").float()),
        (params["dsa"]["head_dim"],),
        store.get(f"{ip}.k_norm.weight").float(),
        store.get(f"{ip}.k_norm.bias").float(),
        params["dsa"]["norm_eps"],
    )
    dsa_ref_at = {}
    for cp in dsa_cps:
        st_d = LayerState(
            k_cache=k_all_ref[: cp - 1].clone(),
            v_cache=v_all_ref[: cp - 1].clone(),
            idx_k_cache=ik_all_ref[: cp - 1].clone(),
        )
        y_cp = ref._dsa_forward(5, xf[cp - 1 : cp], st_d)[0]
        qn = F.layer_norm(
            xf[cp - 1 : cp], (3072,),
            store.get(f"{ip}.q_input_norm.weight").float(),
            store.get(f"{ip}.q_input_norm.bias").float(),
            params["dsa"]["norm_eps"],
        )
        iq = F.linear(qn, store.get(f"{ip}.wq_b.weight").float()).view(params["dsa"]["n_heads"], params["dsa"]["head_dim"])
        iw = F.linear(xf[cp - 1 : cp], store.get(f"{ip}.weights_proj.weight").float()).view(params["dsa"]["n_heads"])
        sc = torch.einsum("h,hs->s", iw, F.relu(torch.einsum("hd,sd->hs", iq, ik_all_ref[:cp])))
        sel = torch.topk(sc, k=min(cp, 2048), dim=-1).indices
        dsa_ref_at[cp] = {"y": y_cp, "sc": sc, "sel": sel}

    results = {"stage": "N3_state_drift_8192", "reference_status": "UNVALIDATED", "gdp_layer0": {}, "dsa_layer5": {}}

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

        # 1. GDP layers.0 over 8,192 sequential tokens
        gdp_tt = GDPLayerTT(md, store, 0, params, cfgs)
        st_gdp = gdp_tt.init_state()
        for t in range(T):
            if t % 512 == 0:
                sess.check_health(f"gdp8k_{t}")
            x_t = ttnn.from_torch(x_gdp_bf16[t : t + 1].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            y_t = gdp_tt.forward_step(x_t, st_gdp)
            x_t.deallocate(True)
            step = t + 1
            if step in gdp_cps:
                y_got = ttnn.to_torch(ttnn.get_device_tensors(y_t)[0])[0, 0, 0, :].float()
                S_got = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st_gdp.S)], dim=0)
                yc = compare_tensors(y_got, gdp_y_ref[step])
                sc = compare_tensors(S_got, gdp_S_ref[step])
                results["gdp_layer0"][str(step)] = {"y": yc, "state_S": sc}
                print(f"  [GDP 8K step={step:4d}] y_pcc={yc['pcc']:.7f} S_pcc={sc['pcc']:.7f} S_max={sc['max_abs']:.6f} S_rms={sc['rms_ratio']:.6f}", flush=True)
            y_t.deallocate(True)
        st_gdp.deallocate()
        gdp_tt.deallocate()

        # 2. DSA layers.5 + top-2048 indexer at 2048, 4096, 8192
        dsa_tt = DSALayerTT(md, store, 5, params, cfgs)
        st_dsa = dsa_tt.init_state(max_seq_len=T, block_size=64)
        # Populate KV & idx_K via device projections in batches of 256 up to each checkpoint
        filled = 0
        for cp in dsa_cps:
            sess.check_health(f"dsa8k_{cp}")
            while filled < cp - 1:
                end = min(filled + 256, cp - 1)
                x_b = ttnn.from_torch(x_dsa_bf16[filled:end].reshape(1, 1, end - filled, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                kb = ttnn.linear(x_b, dsa_tt.wk, dtype=ttnn.bfloat16, compute_kernel_config=cfgs["hifi4_fp32"])
                vb = ttnn.linear(x_b, dsa_tt.wv, dtype=ttnn.bfloat16, compute_kernel_config=cfgs["hifi4_fp32"])
                ikb = dsa_tt.compute_indexer_k(x_b)
                st_dsa.k_flat_host[filled:end] = ttnn.to_torch(ttnn.get_device_tensors(kb)[0])[0, 0, : end - filled, :].to(torch.bfloat16)
                st_dsa.v_flat_host[filled:end] = ttnn.to_torch(ttnn.get_device_tensors(vb)[0])[0, 0, : end - filled, :].to(torch.bfloat16)
                st_dsa.idx_k_cache[filled:end] = ttnn.to_torch(ttnn.get_device_tensors(ikb)[0])[0, 0, : end - filled, :].float()
                x_b.deallocate(True); kb.deallocate(True); vb.deallocate(True); ikb.deallocate(True)
                filled = end
            st_dsa.cur_len = cp - 1
            x_cp = ttnn.from_torch(x_dsa_bf16[cp - 1 : cp].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            y_cp_tt, dbg = dsa_tt.forward_decode_step(x_cp, st_dsa, use_paged_sdpa_if_short=False, return_debug=True)
            x_cp.deallocate(True)
            y_cp_got = ttnn.to_torch(ttnn.get_device_tensors(y_cp_tt)[0])[0, 0, 0, :].float()
            y_cp_tt.deallocate(True)
            filled = cp

            rec = {"y": compare_tensors(y_cp_got, dsa_ref_at[cp]["y"])}
            if cp > 2048:
                ov = len(set(dbg["topk_indices"].tolist()) & set(dsa_ref_at[cp]["sel"].tolist()))
                rec["indexer_scores"] = compare_tensors(dbg["indexer_scores"], dsa_ref_at[cp]["sc"])
                rec["topk_overlap"] = f"{ov}/2048 ({100.0 * ov / 2048:.2f}%)"
            results["dsa_layer5"][str(cp)] = rec
            print(f"  [DSA 8K step={cp:4d}] y_pcc={rec['y']['pcc']:.7f} y_max={rec['y']['max_abs']:.6f} topk={rec.get('topk_overlap', 'dense')}", flush=True)

        st_dsa.deallocate()
        dsa_tt.deallocate()

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = Path("/workspace/nemochonk/raw/n3_state_drift_8k.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"N3 STATE DRIFT 8K DONE in {results['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
