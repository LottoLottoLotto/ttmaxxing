"""N2.1: Embedding + Wide Residual + Final RMSNorm + Untied LM Head on 4 chips (100% stock ttnn ops).

Compares each sub-op on real NemoChonk-Nano-95B weights against nemochonk_ref.py (UNVALIDATED).
Internal deadline: 120s.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_ref import WeightStore, rms_norm, wide_read, wide_write
from nemochonk_tt.ops import (
    all_gather_tp,
    col_mapper,
    compare_tensors,
    exact_rmsnorm,
    make_compute_configs,
    precompute_read_factors,
    precompute_write_factors,
    rep_mapper,
    to_norm_weight_fp32,
    to_weight_tile,
    wide_read_tt,
    wide_write_tt,
)


def main():
    model_dir = Path("/models/NemoChonk-Nano-95B-A7B-Preview")
    params = json.loads((model_dir / "params.json").read_text())
    store = WeightStore(model_dir=model_dir)
    norm_eps = params["norm_eps"]
    max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]

    # 16 real-like token IDs (including BOS=1, [THINK]=32, normal vocab IDs up to 260000)
    token_ids = [1, 32, 100, 1234, 5678, 12000, 45000, 99999, 150000, 200000, 250000, 262143, 42, 777, 8888, 2]
    T = len(token_ids)

    # --- CPU Reference (UNVALIDATED) ---
    tok_emb_w = store.get("tok_embeddings.weight")  # [262144, 3072] BF16
    emb_ref = tok_emb_w[torch.tensor(token_ids, dtype=torch.long)].float()  # [T, 3072]
    streams_ref = emb_ref.unsqueeze(1).repeat(1, 3, 1)  # [T, 3, 3072]

    # Exercise wide_write with real layer 0 attention_connection weights and a realistic random update
    torch.manual_seed(42)
    fake_upd = torch.randn((T, 3072), dtype=torch.float32) * 0.5
    w_logit = store.get("layers.0.attention_connection.writer.write_logit")
    ret_logit = store.get("layers.0.attention_connection.writer.discount.retention_logit")
    streams_ref = wide_write(streams_ref, fake_upd, w_logit, ret_logit, max_forget=max_forget)

    ro_logit = store.get("wide_residual_readout.read_logit")
    h_read_ref = wide_read(streams_ref, ro_logit)  # [T, 3072]
    norm_w = store.get("norm.weight")
    h_norm_ref = rms_norm(h_read_ref, norm_w, norm_eps)  # [T, 3072]
    out_w = store.get("output.weight")  # [262144, 3072] BF16
    logits_ref = F.linear(h_norm_ref.float(), out_w.float())  # [T, 262144] FP32

    results = {"component": "N2.1_embed_wide_residual_lmhead", "reference_status": "UNVALIDATED", "T": T, "subops": {}}

    t0 = time.perf_counter()
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=32 * 1024 * 1024,
        deadline_s=120,
    ) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        cfgs = make_compute_configs(md)

        # Upload weights
        emb_w_tt = ttnn.from_torch(
            tok_emb_w,
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=col_mapper(md),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        norm_w_tt = to_norm_weight_fp32(md, norm_w)
        lm_head_w_tt = to_weight_tile(md, out_w, shard="col", dtype=ttnn.bfloat16, transpose=True)

        # 1. Embedding lookup + all_gather
        ids_tt = ttnn.from_torch(
            torch.tensor([token_ids], dtype=torch.int32),
            device=md,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=rep,
        )
        emb_shard = ttnn.embedding(ids_tt, emb_w_tt, layout=ttnn.TILE_LAYOUT)  # [1, T, 768]
        emb_shard_4d = ttnn.reshape(emb_shard, (1, 1, T, 768))
        emb_tt = all_gather_tp(emb_shard_4d, dim=3)  # [1, 1, T, 3072] BF16
        emb_got = ttnn.to_torch(ttnn.get_device_tensors(emb_tt)[0])[0, 0, :T, :].float()
        results["subops"]["tok_embeddings"] = compare_tensors(emb_got, emb_ref)
        print("  [1] tok_embeddings:", results["subops"]["tok_embeddings"], flush=True)

        # 2. Wide residual init + write + readout (all FP32)
        emb_fp32 = ttnn.typecast(emb_tt, ttnn.float32)
        emb_tt.deallocate(True)
        streams_tt = [ttnn.clone(emb_fp32) for _ in range(3)]
        emb_fp32.deallocate(True)

        upd_tt = ttnn.from_torch(
            fake_upd.reshape(1, 1, T, 3072),
            device=md,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=rep,
        )
        ws, rets = precompute_write_factors(w_logit, ret_logit, max_forget=max_forget)
        streams_tt = wide_write_tt(streams_tt, upd_tt, ws, rets)
        upd_tt.deallocate(True)

        ro_facs = precompute_read_factors(ro_logit)
        h_read_tt = wide_read_tt(streams_tt, ro_facs)
        h_read_got = ttnn.to_torch(ttnn.get_device_tensors(h_read_tt)[0])[0, 0, :T, :].float()
        results["subops"]["wide_residual_write_read"] = compare_tensors(h_read_got, h_read_ref)
        print("  [2] wide_residual_write_read:", results["subops"]["wide_residual_write_read"], flush=True)

        # 3. Final RMSNorm (FP32 -> BF16)
        h_norm_tt = exact_rmsnorm(h_read_tt, norm_w_tt, norm_eps, out_dtype=ttnn.bfloat16)
        h_norm_got = ttnn.to_torch(ttnn.get_device_tensors(h_norm_tt)[0])[0, 0, :T, :].float()
        results["subops"]["final_rmsnorm"] = compare_tensors(h_norm_got, h_norm_ref)
        print("  [3] final_rmsnorm:", results["subops"]["final_rmsnorm"], flush=True)

        # 4. Untied LM Head (BF16 weights, FP32 output logits, TP=4 col-sharded)
        logits_shard_tt = ttnn.linear(
            h_norm_tt,
            lm_head_w_tt,
            dtype=ttnn.float32,
            compute_kernel_config=cfgs["hifi4_fp32"],
        )
        # Gather 4 shards on host: each chip holds [1, 1, T, 65536]
        shards = [ttnn.to_torch(d)[0, 0, :T, :].float() for d in ttnn.get_device_tensors(logits_shard_tt)]
        logits_got = torch.cat(shards, dim=-1)  # [T, 262144]
        lm_cmp = compare_tensors(logits_got, logits_ref)
        # Check top-1 and top-5 agreement across all T positions
        top1_match = int((logits_got.argmax(dim=-1) == logits_ref.argmax(dim=-1)).sum().item())
        top5_got = logits_got.topk(5, dim=-1).indices
        top5_ref = logits_ref.topk(5, dim=-1).indices
        top5_exact = int((top5_got == top5_ref).all(dim=-1).sum().item())
        lm_cmp["top1_match"] = f"{top1_match}/{T}"
        lm_cmp["top5_exact_order"] = f"{top5_exact}/{T}"
        results["subops"]["lm_head_fp32"] = lm_cmp
        print("  [4] lm_head_fp32:", lm_cmp, flush=True)

        # Cleanup
        for s in streams_tt:
            s.deallocate(True)
        for t in (ids_tt, emb_w_tt, norm_w_tt, lm_head_w_tt, h_read_tt, h_norm_tt, logits_shard_tt):
            t.deallocate(True)

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = Path("/workspace/nemochonk/raw/n2_1_embed_lmhead.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"N2.1 DONE in {results['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
