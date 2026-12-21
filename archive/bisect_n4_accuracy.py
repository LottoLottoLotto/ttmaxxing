"""Finding 1 + Finding 3 Bisection (4 chips, 100% STOCK ttnn, internal deadline 180s):
  1. Bisect exact cause of 0.99924 (N3) -> 0.99866 (traced 29-seg) -> 0.99721 (Lever 6) -> 0.99642 (prefill_chunked)
     on /scratch/n3_ref_short.pt, reporting PCC, max_abs, routing/280, and exact router key margin at every miss.
  2. Finding 3: Benchmark concatenating 10 active BFP8 expert weights into [768, 10240] + [10240, 768] vs 10 separate linears.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_ref import WeightStore, sigmoid_bias_topk
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.ops import compare_tensors, make_1d_mcast_cfg
from nemochonk_tt.prefill import prefill_chunked
from nemochonk_tt.traced_runner import NemoChonkTracedRunner


def eval_logits_and_routing(lg: torch.Tensor, routing: dict, ref_logits: torch.Tensor, ref_routing: dict, store: WeightStore):
    cmp = compare_tensors(lg, ref_logits)
    t5_tt = lg.topk(5).indices.tolist()
    t5_ref = ref_logits.topk(5).indices.tolist()
    cmp["top1_match"] = t5_tt[0] == t5_ref[0]
    cmp["top5_exact_order"] = t5_tt == t5_ref
    tot_ov = 0
    exact_l = 0
    misses = []
    for fi in sorted(ref_routing.keys()):
        ov = len(set(routing[fi]) & set(ref_routing[fi]))
        tot_ov += ov
        if ov == 10:
            exact_l += 1
        else:
            misses.append({"layer": fi, "ov": ov, "tt_only": sorted(set(routing[fi]) - set(ref_routing[fi])), "ref_only": sorted(set(ref_routing[fi]) - set(routing[fi]))})
    return {
        "logits": cmp,
        "routing_exact": f"{exact_l}/{len(ref_routing)}",
        "routing_overlap": f"{tot_ov}/{len(ref_routing)*10} ({100.0*tot_ov/(len(ref_routing)*10):.2f}%)",
        "misses": misses,
    }


def main():
    ref_data = torch.load("/scratch/n3_ref_short.pt", map_location="cpu", weights_only=False)
    prompt_ids = ref_data["prompt_ids"]
    ref_logits = ref_data["prefill_logits"].float()
    ref_routing = ref_data["last_token_routing"]
    store = WeightStore(model_dir=Path("/models/NemoChonk-Nano-95B-A7B-Preview"))

    results = {}
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=128 * 1024 * 1024,
        deadline_s=180,
    ) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, Path("/models/NemoChonk-Nano-95B-A7B-Preview"),
            cache_dir="/scratch/nemochonk_tt_cache", max_seq_len=2048, session=sess,
        )

        # A. Untraced model.forward_token (exact_rmsnorm, fused GDP 11x10, DSA CoreCoord(1,1) paged_sdpa, sequential MoE mul+add)
        st = model.init_states(max_seq_len=2048)
        lg_a, r_a = None, {}
        for i, tid in enumerate(prompt_ids):
            is_last = i == len(prompt_ids) - 1
            lg_a, r = model.forward_token(tid, st, compute_logits=is_last, record_routing=is_last)
            if is_last: r_a = r
        results["A_untraced_paged_sdpa_1x1_seq_moe"] = eval_logits_and_routing(lg_a, r_a, ref_logits, ref_routing, store)
        print("A (untraced, paged_sdpa_1x1, seq_moe):", results["A_untraced_paged_sdpa_1x1_seq_moe"]["logits"]["pcc"], results["A_untraced_paged_sdpa_1x1_seq_moe"]["routing_overlap"], flush=True)
        model.free_states(st)

        # B. Untraced model.forward_token with DSA exact_fp32 (use_paged_sdpa_if_short=False)
        st = model.init_states(max_seq_len=2048)
        orig_dsa_fn = {}
        for blk in model.blocks:
            if blk.mixer_type == "*":
                mi = blk.mixer_idx
                orig_dsa_fn[mi] = model.mixers[mi].forward_decode_step
                model.mixers[mi].forward_decode_step = lambda x, s, _fn=orig_dsa_fn[mi]: _fn(x, s, use_paged_sdpa_if_short=False)
        lg_b, r_b = None, {}
        for i, tid in enumerate(prompt_ids):
            is_last = i == len(prompt_ids) - 1
            lg_b, r = model.forward_token(tid, st, compute_logits=is_last, record_routing=is_last)
            if is_last: r_b = r
        for mi, fn in orig_dsa_fn.items():
            model.mixers[mi].forward_decode_step = fn
        results["B_untraced_exact_fp32_dsa_seq_moe"] = eval_logits_and_routing(lg_b, r_b, ref_logits, ref_routing, store)
        print("B (untraced, exact_fp32_dsa, seq_moe):", results["B_untraced_exact_fp32_dsa_seq_moe"]["logits"]["pcc"], results["B_untraced_exact_fp32_dsa_seq_moe"]["routing_overlap"], flush=True)
        model.free_states(st)

        # C. Traced 29-seg with matmul-reduce MoE (current Lever 6)
        runner = NemoChonkTracedRunner(model, sess, max_seq_len=2048)
        lg_c, r_c = None, {}
        for pos, tid in enumerate(prompt_ids):
            is_last = pos == len(prompt_ids) - 1
            _, lg, r = runner.step(tid, pos, return_logits=is_last, record_routing=is_last)
            if is_last: lg_c, r_c = lg, r
        results["C_traced_29seg_matmul_moe"] = eval_logits_and_routing(lg_c, r_c, ref_logits, ref_routing, store)
        print("C (traced_29seg, matmul_moe):", results["C_traced_29seg_matmul_moe"]["logits"]["pcc"], results["C_traced_29seg_matmul_moe"]["routing_overlap"], flush=True)
        runner.close()

        # D. Finding 3: Benchmark concat 10 BFP8 experts into [768, 10240] + [10240, 768] vs 10 separate linears (layers.5)
        moe5 = model.ffns[5]
        z_t = ttnn.from_torch(torch.randn((1, 1, 1, 768), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md), memory_config=ttnn.L1_MEMORY_CONFIG)
        eids = list(range(10))
        cfg = model.cfgs["hifi4_fp32"]

        # 10 separate w1 linears
        for _ in range(3):
            ls = [ttnn.linear(z_t, moe5.exp_w1[e], dtype=ttnn.float32, program_config=moe5.pc_ew1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg) for e in eids]
            for x in ls: x.deallocate(True)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for _ in range(20):
            ls = [ttnn.linear(z_t, moe5.exp_w1[e], dtype=ttnn.float32, program_config=moe5.pc_ew1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg) for e in eids]
            for x in ls: x.deallocate(True)
        ttnn.synchronize_device(md)
        us_10sep = (time.perf_counter() - t0) * 1e6 / 20

        # Concat 10 w1 [1,1,768,1024] -> [1,1,768,10240] + 1 linear
        pc_cat = make_1d_mcast_cfg(768, 10240)
        for _ in range(3):
            w_cat = ttnn.concat([moe5.exp_w1[e] for e in eids], dim=3)
            y_cat = ttnn.linear(z_t, w_cat, dtype=ttnn.float32, program_config=pc_cat, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            w_cat.deallocate(True); y_cat.deallocate(True)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for _ in range(20):
            w_cat = ttnn.concat([moe5.exp_w1[e] for e in eids], dim=3)
            y_cat = ttnn.linear(z_t, w_cat, dtype=ttnn.float32, program_config=pc_cat, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            w_cat.deallocate(True); y_cat.deallocate(True)
        ttnn.synchronize_device(md)
        us_concat1 = (time.perf_counter() - t0) * 1e6 / 20
        z_t.deallocate(True)

        results["F3_moe_w1_10sep_vs_concat"] = {
            "10_separate_linears_us": round(us_10sep, 1),
            "concat_plus_1_linear_us": round(us_concat1, 1),
            "winner": "10_separate" if us_10sep < us_concat1 else "concat_1",
        }
        print("F3 MoE w1:", results["F3_moe_w1_10sep_vs_concat"], flush=True)

        model.deallocate()

    Path("/workspace/nemochonk/raw/n4_bisect_accuracy.json").write_text(json.dumps(results, indent=2))
    print("BISECT DONE", flush=True)


if __name__ == "__main__":
    main()
