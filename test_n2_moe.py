"""N2.4: One Shortcut MoE Block (layers.5, all 512 MXFP4->BFP8_B experts TP=4) + One Dense FFN (layers.1).

Compares against nemochonk_ref.py (UNVALIDATED) on T=16 real-like inputs:
  - layers.1 dense_ffn: PCC, max_abs, mean_abs, rms_ratio.
  - layers.5 shortcut_moe: router top-10 agreement (exact set, exact order, overlap/160),
    shared expert PCC, routed latent PCC, and full output PCC/max_abs/rms_ratio.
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
from nemochonk_ref import NemoChonkRef, WeightStore, rms_norm, sigmoid_bias_topk, wide_read
from nemochonk_tt.moe import DenseFFNTT, ShortcutMoETT
from nemochonk_tt.ops import compare_tensors, make_compute_configs, rep_mapper


def main():
    model_dir = Path("/models/NemoChonk-Nano-95B-A7B-Preview")
    params = json.loads((model_dir / "params.json").read_text())
    store = WeightStore(model_dir=model_dir)
    ref = NemoChonkRef(params, store)

    T = 16
    torch.manual_seed(2026)
    tok_ids = torch.randint(100, 100000, (T,), dtype=torch.long)
    emb = store.get("tok_embeddings.weight")[tok_ids].float()
    streams0 = emb.unsqueeze(1).repeat(1, 3, 1)

    # Realistic inputs for layers.1 dense FFN
    x_dense_in = rms_norm(
        wide_read(streams0, store.get("layers.1.ffn_connection.reader.read_logit")),
        store.get("layers.1.ffn_norm.weight"),
        params["norm_eps"],
    ).to(torch.bfloat16)
    y_dense_ref = ref._dense_ffn(1, x_dense_in.float())

    # Realistic inputs for layers.5 shortcut MoE (distinct shortcut_in and ffn_in)
    shortcut_in = rms_norm(
        wide_read(streams0, store.get("layers.5.shortcut_moe_reader.read_logit")),
        store.get("layers.5.shortcut_moe_pre_norm.weight"),
        params["norm_eps"],
    ).to(torch.bfloat16)
    streams1 = streams0 + torch.randn_like(streams0) * 0.1
    ffn_in = rms_norm(
        wide_read(streams1, store.get("layers.5.ffn_connection.reader.read_logit")),
        store.get("layers.5.ffn_norm.weight"),
        params["norm_eps"],
    ).to(torch.bfloat16)

    # CPU reference routing & output
    r_logits_ref = F.linear(shortcut_in.float(), store.get("layers.5.gate.weight").float())
    topk_ids_ref, _ = sigmoid_bias_topk(
        r_logits_ref,
        store.get("layers.5.router_biases").float(),
        topk=params["moe"]["num_experts_per_tok"],
        routed_scale=params["moe"]["routed_scale"],
    )
    y_moe_ref = ref._shortcut_moe(5, ffn_in.float(), shortcut_in.float())

    results = {"component": "N2.4_shortcut_moe_layer5_dense_ffn_layer1", "reference_status": "UNVALIDATED", "T": T}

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

        # 1. Dense FFN (layers.1)
        dense_tt = DenseFFNTT(md, store, 1, params, cfgs)
        x_d_tt = ttnn.from_torch(x_dense_in.reshape(1, 1, T, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        y_d_tt = dense_tt.forward(x_d_tt)
        y_d_got = ttnn.to_torch(ttnn.get_device_tensors(y_d_tt)[0])[0, 0, :T, :].float()
        x_d_tt.deallocate(True); y_d_tt.deallocate(True); dense_tt.deallocate()
        results["dense_ffn_layer1"] = compare_tensors(y_d_got, y_dense_ref)
        print("  [1] dense_ffn_layer1:", results["dense_ffn_layer1"], flush=True)

        # 2. Shortcut MoE (layers.5, all 512 MXFP4 -> BFP8_B experts loaded on device)
        t_load0 = time.perf_counter()
        moe_tt = ShortcutMoETT(md, store, 5, params, cfgs)
        load_s = round(time.perf_counter() - t_load0, 2)
        results["moe_512_experts_load_s"] = load_s
        print(f"  [2] Loaded 512 MXFP4->BFP8_B experts (TP=4) in {load_s}s", flush=True)

        ys_moe = []
        exact_set = 0
        exact_order = 0
        total_overlap = 0
        r_logits_got_list = []

        t_run0 = time.perf_counter()
        for t in range(T):
            f_tt = ttnn.from_torch(ffn_in[t : t + 1].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            s_tt = ttnn.from_torch(shortcut_in[t : t + 1].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            y_tt, dbg = moe_tt.forward_step(f_tt, s_tt, return_debug=True)
            f_tt.deallocate(True); s_tt.deallocate(True)
            ys_moe.append(ttnn.to_torch(ttnn.get_device_tensors(y_tt)[0])[0, 0, 0, :].float())
            y_tt.deallocate(True)

            r_logits_got_list.append(dbg["router_logits"])
            got_ids = dbg["topk_ids"]
            ref_ids = topk_ids_ref[t].tolist()
            ov = len(set(got_ids) & set(ref_ids))
            total_overlap += ov
            if set(got_ids) == set(ref_ids):
                exact_set += 1
            if got_ids == ref_ids:
                exact_order += 1

        run_s = round(time.perf_counter() - t_run0, 2)
        y_moe_got = torch.stack(ys_moe, dim=0)
        r_logits_got = torch.stack(r_logits_got_list, dim=0)

        results["shortcut_moe_layer5"] = {
            "router_logits": compare_tensors(r_logits_got, r_logits_ref),
            "routing_exact_set": f"{exact_set}/{T}",
            "routing_exact_order": f"{exact_order}/{T}",
            "routing_overlap": f"{total_overlap}/{T * 10} ({100.0 * total_overlap / (T * 10):.2f}%)",
            "output": compare_tensors(y_moe_got, y_moe_ref),
            "run_s_16tok": run_s,
        }
        print("  [2] router_logits:", results["shortcut_moe_layer5"]["router_logits"], flush=True)
        print(
            f"  [2] routing: exact_set={exact_set}/{T}, exact_order={exact_order}/{T}, "
            f"overlap={results['shortcut_moe_layer5']['routing_overlap']}",
            flush=True,
        )
        print("  [2] shortcut_moe_output:", results["shortcut_moe_layer5"]["output"], flush=True)

        moe_tt.deallocate()

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = Path("/workspace/nemochonk/raw/n2_4_moe_dense.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"N2.4 DONE in {results['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
