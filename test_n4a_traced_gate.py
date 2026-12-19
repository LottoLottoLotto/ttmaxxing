"""N4A Lever 4+5 Gate & Benchmark: 29-Segment Traced Full 95B Decode + Batched MoE Activation + On-Device Argmax.

Gates:
  1. Prefill logits + 28-layer MoE routing overlap vs /scratch/n3_ref_short.pt.
  2. 48-token greedy decode (on-device argmax): exact 12/12 match vs N0 CPU ref + wall-clock ms/tok & tok/s.
  3. Breakdown: 29 static traces vs 28 dynamic MoE expert steps vs argmax readback.
  4. All 4 model-card example prompts hitting EOS=2 cleanly with zero trace recapture between prompts.
Internal deadline: 300s.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.ops import compare_tensors
from nemochonk_tt.traced_runner import NemoChonkTracedRunner


def kl_div(ref_l: torch.Tensor, tt_l: torch.Tensor) -> float:
    p = F.softmax(ref_l.double(), dim=-1)
    lp = F.log_softmax(ref_l.double(), dim=-1)
    lq = F.log_softmax(tt_l.double(), dim=-1)
    return float((p * (lp - lq)).sum().clamp_min(0.0).item())


def sample_min_p(logits: torch.Tensor, temperature: float = 1.0, min_p: float = 0.005, gen: torch.Generator = None) -> int:
    probs = F.softmax(logits.float() / temperature, dim=-1)
    probs = probs.masked_fill(probs < (min_p * probs.max()), 0.0)
    probs = probs / probs.sum()
    return int(torch.multinomial(probs, num_samples=1, generator=gen).item())


def main():
    ref_data = torch.load("/scratch/n3_ref_short.pt", map_location="cpu", weights_only=False)
    prompt_ids = ref_data["prompt_ids"]
    ref_logits = ref_data["prefill_logits"].float()
    ref_routing = ref_data["last_token_routing"]
    ref_gen_ids = ref_data["ref_generated_ids"]
    examples = json.loads(Path("/scratch/n3_example_prompts.json").read_text())

    results = {"stage": "N4A_lever4_5_traced_29seg"}
    t0 = time.perf_counter()

    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=128 * 1024 * 1024,
        deadline_s=300,
    ) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device,
            Path("/models/NemoChonk-Nano-95B-A7B-Preview"),
            cache_dir="/scratch/nemochonk_tt_cache",
            max_seq_len=2048,
            session=sess,
        )
        results["warm_load_s"] = model.load_s
        runner = NemoChonkTracedRunner(model, sess, max_seq_len=2048)
        results["trace_capture_s"] = runner.capture_s

        # 1. Prefill gate (16 tokens)
        last_logits, last_routing = None, {}
        first_tok = None
        for pos, tid in enumerate(prompt_ids):
            is_last = pos == len(prompt_ids) - 1
            tok_out, lg, r = runner.step(tid, pos, return_logits=is_last, record_routing=is_last)
            if is_last:
                first_tok = tok_out
                last_logits = lg
                last_routing = r

        cmp_l = compare_tensors(last_logits, ref_logits)
        cmp_l["kl_ref_tt"] = round(kl_div(ref_logits, last_logits), 7)
        t5_tt = last_logits.topk(5).indices.tolist()
        t5_ref = ref_logits.topk(5).indices.tolist()
        cmp_l["top1_match"] = t5_tt[0] == t5_ref[0]
        cmp_l["top5_exact_order"] = t5_tt == t5_ref
        tot_ov = sum(len(set(last_routing[fi]) & set(ref_routing[fi])) for fi in ref_routing)
        exact_l = sum(1 for fi in ref_routing if set(last_routing[fi]) == set(ref_routing[fi]))
        results["prefill_gate"] = {
            "logits": cmp_l,
            "routing_exact_layers": f"{exact_l}/{len(ref_routing)}",
            "routing_overlap": f"{tot_ov}/{len(ref_routing)*10} ({100.0*tot_ov/(len(ref_routing)*10):.2f}%)",
        }
        print("TRACED PREFILL GATE:", cmp_l, results["prefill_gate"]["routing_overlap"], flush=True)

        # 2. 48-token greedy decode (on-device argmax)
        gen_ids = [first_tok]
        cur_pos = len(prompt_ids)
        for step in range(1, 48):
            if step == 3:
                ttnn.synchronize_device(sess.mesh_device)
                t_d0 = time.perf_counter()
            nxt, _, _ = runner.step(gen_ids[-1], cur_pos, return_logits=False)
            gen_ids.append(nxt)
            cur_pos += 1
        ttnn.synchronize_device(sess.mesh_device)
        dec_s = time.perf_counter() - t_d0
        ms_tok = dec_s * 1000.0 / (48 - 3)
        m12 = sum(1 for a, b in zip(gen_ids[: len(ref_gen_ids)], ref_gen_ids) if a == b)
        results["greedy_gate"] = {
            "match_first12": f"{m12}/{len(ref_gen_ids)}",
            "ms_per_tok": round(ms_tok, 2),
            "tok_per_s": round(1000.0 / ms_tok, 2),
        }
        print("TRACED GREEDY GATE:", results["greedy_gate"], flush=True)

        # 3. Breakdown: 29 static traces vs 28 dynamic MoE steps vs argmax readback (10 tokens)
        t_tr, t_moe, t_am = 0.0, 0.0, 0.0
        N_B = 10
        for b in range(N_B):
            th = ttnn.from_torch(torch.tensor([[gen_ids[-1]]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=runner.rep)
            ph = ttnn.from_torch(torch.tensor([cur_pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=runner.rep)
            mh_pt = torch.full((1, 1, 1, runner.max_seq_len), -1e9, dtype=torch.float32)
            mh_pt[0, 0, 0, : cur_pos + 1] = 0.0
            mh = ttnn.from_torch(mh_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=runner.rep)
            ttnn.copy_host_to_device_tensor(th, runner.tok_id_buf)
            ttnn.copy_host_to_device_tensor(ph, runner.pos_buf)
            ttnn.copy_host_to_device_tensor(mh, runner.mask_buf)
            for k, fi in enumerate(runner.moe_layer_ids):
                ttnn.synchronize_device(sess.mesh_device)
                ta = time.perf_counter()
                ttnn.execute_trace(sess.mesh_device, sess.get_trace_id(runner.seg_trace_names[k]), cq_id=0, blocking=False)
                ttnn.synchronize_device(sess.mesh_device)
                tb = time.perf_counter()
                t_tr += tb - ta
                model.ffns[fi].run_dynamic_experts_batched(
                    runner.z_buf, runner.r_logits_buf, runner.acc_buf, runner.w_moe_buf, runner.rep,
                    w1_cat_buf=runner.w1_cat_buf, w2_cat_buf=runner.w2_cat_buf,
                )
                ttnn.synchronize_device(sess.mesh_device)
                t_moe += time.perf_counter() - tb
            ta = time.perf_counter()
            ttnn.execute_trace(sess.mesh_device, sess.get_trace_id(runner.seg_trace_names[-1]), cq_id=0, blocking=False)
            ttnn.synchronize_device(sess.mesh_device)
            tb = time.perf_counter()
            t_tr += tb - ta
            _ = [int(ttnn.to_torch(d).reshape(-1)[0].item()) for d in ttnn.get_device_tensors(runner.argmax_idx_buf)]
            _ = [float(ttnn.to_torch(d).reshape(-1)[0].item()) for d in ttnn.get_device_tensors(runner.argmax_val_buf)]
            t_am += time.perf_counter() - tb
            cur_pos += 1
        results["traced_breakdown_ms"] = {
            "static_traces_29": round(t_tr * 1000.0 / N_B, 2),
            "dynamic_moe_28": round(t_moe * 1000.0 / N_B, 2),
            "argmax_readback": round(t_am * 1000.0 / N_B, 2),
            "sum_ms": round((t_tr + t_moe + t_am) * 1000.0 / N_B, 2),
        }
        print("TRACED BREAKDOWN (ms/tok):", results["traced_breakdown_ms"], flush=True)

        # 4. All 4 model-card example prompts to EOS=2 (zero trace recapture!)
        ex_res = []
        for item in examples:
            sess.check_health(item["name"])
            runner.reset_states()
            pids = item["token_ids"]
            mode = item["mode"]
            gen = torch.Generator().manual_seed(42)
            tok0, ll = None, None
            for p_idx, tid in enumerate(pids):
                is_last = p_idx == len(pids) - 1
                tok0, ll, _ = runner.step(tid, p_idx, return_logits=(is_last and mode != "greedy"))
            if mode != "greedy":
                tok0 = sample_min_p(ll, 1.0, 0.005, gen)
            gids = [tok0]
            hit_eos = tok0 == 2
            cpos = len(pids)
            t_e0 = time.perf_counter()
            for step in range(1, item["max_new_tokens"]):
                if hit_eos:
                    break
                if mode == "greedy":
                    nxt, _, _ = runner.step(gids[-1], cpos, return_logits=False)
                else:
                    _, lg, _ = runner.step(gids[-1], cpos, return_logits=True)
                    nxt = sample_min_p(lg, 1.0, 0.005, gen)
                gids.append(nxt)
                cpos += 1
                if nxt == 2:
                    hit_eos = True
            dt_e = time.perf_counter() - t_e0
            rec = {
                "name": item["name"],
                "n_gen": len(gids),
                "hit_eos": hit_eos,
                "ms_per_tok": round(dt_e * 1000.0 / max(len(gids) - 1, 1), 2),
                "tok_per_s": round(max(len(gids) - 1, 1) / dt_e, 2) if dt_e > 0 else 0.0,
            }
            ex_res.append(rec)
            print("  [example]", rec, flush=True)
        results["examples_4"] = ex_res

        runner.close()
        model.deallocate()

    results["total_s"] = round(time.perf_counter() - t0, 2)
    Path("/workspace/nemochonk/raw/n4a_traced_29seg.json").write_text(json.dumps(results, indent=2))
    print(f"N4A TRACED DONE in {results['total_s']}s", flush=True)


if __name__ == "__main__":
    main()
