"""Bisect the exact pos=64 bug in DSALayerTT (layers.5, T=96: crossing block_size=64).
Compares: (a) paged_update_cache contents at pos=64, (b) paged_sdpa_decode at pos=63, 64, 65, 95,
and (c) exact FP32 MQA path at pos=63, 64, 65, 95 against nemochonk_ref.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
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

    T = 96
    torch.manual_seed(555)
    tok_ids = torch.randint(100, 100000, (T,), dtype=torch.long)
    emb = store.get("tok_embeddings.weight")[tok_ids].float()
    streams0 = emb.unsqueeze(1).repeat(1, 3, 1)
    x_in_bf16 = rms_norm(
        wide_read(streams0, store.get("layers.5.attention_connection.reader.read_logit")),
        store.get("layers.5.attention_norm.weight"),
        params["norm_eps"],
    ).to(torch.bfloat16)

    st_ref = LayerState()
    y_ref = ref._dsa_forward(5, x_in_bf16.float(), st_ref)  # [96, 3072]

    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=32 * 1024 * 1024,
        deadline_s=90,
    ) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        cfgs = make_compute_configs(md)
        dsa_tt = DSALayerTT(md, store, 5, params, cfgs)

        # Path A: paged_sdpa_decode (current default)
        st_a = dsa_tt.init_state(max_seq_len=256, block_size=64)
        ys_a = []
        for t in range(T):
            x_t = ttnn.from_torch(x_in_bf16[t : t + 1].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            y_t = dsa_tt.forward_decode_step(x_t, st_a, use_paged_sdpa_if_short=True)
            x_t.deallocate(True)
            ys_a.append(ttnn.to_torch(ttnn.get_device_tensors(y_t)[0])[0, 0, 0, :].float())
            y_t.deallocate(True)
        # Check k_cache_paged block 1 row 0 (pos=64) vs k_flat_host[64]
        k_paged_host = ttnn.to_torch(ttnn.get_device_tensors(st_a.k_cache_paged)[0])  # [4, 1, 64, 256]
        print("k_cache block 0 row 63 vs host:", compare_tensors(k_paged_host[0, 0, 63], st_a.k_flat_host[63]), flush=True)
        print("k_cache block 1 row  0 vs host:", compare_tensors(k_paged_host[1, 0, 0], st_a.k_flat_host[64]), flush=True)
        for pos in (62, 63, 64, 65, 95):
            print(f"  [paged_sdpa pos={pos:2d}]", compare_tensors(ys_a[pos], y_ref[pos]), flush=True)
        st_a.deallocate()

        # Path B: exact FP32 MQA (use_paged_sdpa_if_short=False)
        st_b = dsa_tt.init_state(max_seq_len=256, block_size=64)
        ys_b = []
        for t in range(T):
            x_t = ttnn.from_torch(x_in_bf16[t : t + 1].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            y_t = dsa_tt.forward_decode_step(x_t, st_b, use_paged_sdpa_if_short=False)
            x_t.deallocate(True)
            ys_b.append(ttnn.to_torch(ttnn.get_device_tensors(y_t)[0])[0, 0, 0, :].float())
            y_t.deallocate(True)
        for pos in (62, 63, 64, 65, 95):
            print(f"  [exact_fp32 pos={pos:2d}]", compare_tensors(ys_b[pos], y_ref[pos]), flush=True)
        st_b.deallocate()
        dsa_tt.deallocate()


if __name__ == "__main__":
    main()
