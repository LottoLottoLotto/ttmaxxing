"""N3 Step 1: Full 72-Sublayer NemoChonk-Nano-95B Text Stack on 4 Chips (Layout A, 100% STOCK ttnn).

Tests:
  1. Full 95B text-stack load in Layout A (22.31 GiB/chip BFP8_B experts + 2.42 GiB/chip BF16 non-experts),
     with persistent tensor cache under /scratch/nemochonk_tt_cache/.
  2. Short-prompt (16 tokens) prefill last-position FP32 logits vs nemochonk_ref.py (UNVALIDATED):
     PCC, max_abs, mean_abs, rms_ratio, KL(ref||tt), top-1, top-5, and per-layer MoE routing overlap (28 layers).
  3. Greedy decode (48 tokens, stop at EOS=2) with all 32 GDP + 8 DSA states carried; exact token comparison
     against the 12 CPU-ref greedy tokens from N0.
Internal deadline: 1500s (first run builds /scratch/nemochonk_tt_cache; subsequent runs load in ~25s).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.ops import compare_tensors


def kl_div_logits(ref_logits: torch.Tensor, tt_logits: torch.Tensor) -> float:
    p = F.softmax(ref_logits.double(), dim=-1)
    log_p = F.log_softmax(ref_logits.double(), dim=-1)
    log_q = F.log_softmax(tt_logits.double(), dim=-1)
    return float((p * (log_p - log_q)).sum().clamp_min(0.0).item())


def main():
    ref_data = torch.load("/scratch/n3_ref_short.pt", map_location="cpu", weights_only=False)
    prompt_ids = ref_data["prompt_ids"]
    ref_logits = ref_data["prefill_logits"].float()
    ref_routing = ref_data["last_token_routing"]
    ref_gen_ids = ref_data["ref_generated_ids"]

    results = {
        "stage": "N3_full_72sublayer_short",
        "reference_status": "UNVALIDATED",
        "prompt_len": len(prompt_ids),
    }

    t0 = time.perf_counter()
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=64 * 1024 * 1024,
        deadline_s=1500,
    ) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device,
            Path("/models/NemoChonk-Nano-95B-A7B-Preview"),
            cache_dir="/scratch/nemochonk_tt_cache",
            max_seq_len=2048,
            session=sess,
        )
        results["load_s"] = model.load_s
        states = model.init_states(max_seq_len=2048)

        # 1. Prefill (token-by-token through full 72 sublayers, recording routing on last prompt token)
        t_pf0 = time.perf_counter()
        last_logits = None
        last_routing = {}
        for idx, tid in enumerate(prompt_ids):
            sess.check_health(f"prefill_{idx}")
            is_last = idx == len(prompt_ids) - 1
            last_logits, routing = model.forward_token(
                tid, states, compute_logits=is_last, record_routing=is_last
            )
            if is_last:
                last_routing = routing
        pf_s = round(time.perf_counter() - t_pf0, 2)

        cmp_logits = compare_tensors(last_logits, ref_logits)
        cmp_logits["kl_ref_tt"] = round(kl_div_logits(ref_logits, last_logits), 7)
        top5_tt = last_logits.topk(5).indices.tolist()
        top5_ref = ref_logits.topk(5).indices.tolist()
        cmp_logits["top1_match"] = top5_tt[0] == top5_ref[0]
        cmp_logits["top5_tt"] = top5_tt
        cmp_logits["top5_ref"] = top5_ref
        cmp_logits["top5_exact_order"] = top5_tt == top5_ref

        # Per-layer MoE routing agreement across all 28 layers
        per_layer_ov = {}
        tot_ov = 0
        exact_layers = 0
        for fi in sorted(ref_routing.keys()):
            ov = len(set(last_routing[fi]) & set(ref_routing[fi]))
            per_layer_ov[str(fi)] = ov
            tot_ov += ov
            if set(last_routing[fi]) == set(ref_routing[fi]):
                exact_layers += 1

        results["prefill_s"] = pf_s
        results["prefill_logits"] = cmp_logits
        results["routing_agreement"] = {
            "exact_set_layers": f"{exact_layers}/{len(ref_routing)}",
            "total_overlap": f"{tot_ov}/{len(ref_routing) * 10} ({100.0 * tot_ov / (len(ref_routing) * 10):.2f}%)",
            "per_layer_overlap_out_of_10": per_layer_ov,
        }
        print("PREFILL LOGITS:", cmp_logits, flush=True)
        print("ROUTING:", results["routing_agreement"]["exact_set_layers"], results["routing_agreement"]["total_overlap"], flush=True)

        # 2. Greedy decode (48 tokens, stop at EOS=2)
        gen_ids = [int(last_logits.argmax().item())]
        t_dec0 = time.perf_counter()
        max_new = 48
        for step in range(1, max_new):
            sess.check_health(f"decode_{step}")
            if gen_ids[-1] == 2:
                break
            logits_s, _ = model.forward_token(gen_ids[-1], states, compute_logits=True, record_routing=False)
            gen_ids.append(int(logits_s.argmax().item()))
        dec_s = round(time.perf_counter() - t_dec0, 2)
        n_dec_steps = max(len(gen_ids) - 1, 1)

        match_12 = sum(1 for a, b in zip(gen_ids[: len(ref_gen_ids)], ref_gen_ids) if a == b)
        results["greedy_decode"] = {
            "generated_ids": gen_ids,
            "n_tokens": len(gen_ids),
            "decode_s": dec_s,
            "ms_per_tok_untraced": round(dec_s * 1000.0 / n_dec_steps, 2),
            "tok_per_s_untraced": round(n_dec_steps / dec_s, 2) if dec_s > 0 else 0.0,
            "match_vs_cpu_ref_first12": f"{match_12}/{len(ref_gen_ids)}",
            "ref_first12_ids": ref_gen_ids,
        }
        print("GREEDY DECODE:", results["greedy_decode"], flush=True)

        model.free_states(states)
        model.deallocate()

    results["total_s"] = round(time.perf_counter() - t0, 2)
    out_path = Path("/workspace/nemochonk/raw/n3_full_short.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"N3 SHORT DONE in {results['total_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
