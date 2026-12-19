"""N4A Levers 1-3 Gate & Benchmark (4 chips, 100% STOCK ttnn):
  - Lever 1: DSA device-resident CoreCoord(1, 1) paged SDPA (zero host KV copy for cur_len <= 2048)
  - Lever 2: Width-sharded ttnn.rms_norm (6x2 cores, fp32_dest_acc_en=True) for all 100 dim=3072 norms
  - Lever 3: Fused GDP projections (wqkvg + w_db) + 11x10 1D-mcast + L1 residency across all matmuls

Gates:
  1. Prefill logits + 28-layer MoE routing overlap vs /scratch/n3_ref_short.pt (ref status: see N0_LLAMA_VALIDATION_RESULTS.md).
  2. 48-token greedy decode (12/12 exact vs N0 CPU ref) + unsynced ms/tok & tok/s.
  3. Synced per-component step breakdown (8 tokens) comparing directly against the 328.29 ms baseline.
  4. All 4 model-card example prompts hitting EOS=2 cleanly.
Internal deadline: 300s.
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
from nemochonk_tt.ops import all_gather_tp, compare_tensors, rep_mapper, sharded_rmsnorm_decode, wide_read_tt, wide_write_tt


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


def timed_step(model: NemoChonkModelTT, token_id: int, states: dict, timers: dict):
    md = model.md
    rep = rep_mapper(md)
    norm_cfg = model.cfgs["hifi4_fp32"]
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    ids_tt = ttnn.from_torch(torch.tensor([[token_id]], dtype=torch.int32), device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    emb_sh = ttnn.embedding(ids_tt, model.emb_w, layout=ttnn.TILE_LAYOUT)
    ids_tt.deallocate(True)
    emb_4d = ttnn.reshape(emb_sh, (1, 1, 1, 768))
    emb_sh.deallocate(True)
    emb_bf16 = all_gather_tp(emb_4d, dim=3)
    emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32)
    emb_bf16.deallocate(True)
    streams = [emb_fp32, ttnn.clone(emb_fp32), ttnn.clone(emb_fp32)]
    ttnn.synchronize_device(md)
    timers["embed"] += time.perf_counter() - t0

    for blk in model.blocks:
        mi = blk.mixer_idx
        t1 = time.perf_counter()
        a_read = wide_read_tt(streams, model.attn_read_facs[mi])
        attn_in = sharded_rmsnorm_decode(a_read, model.attn_norm_w[mi], model.norm_eps, model.sh_norm_mem, model.sh_norm_cfg, norm_cfg)
        a_read.deallocate(True)
        shortcut_in = None
        if blk.ffn_type == "E":
            fi = blk.ffn_idx
            sc_read = wide_read_tt(streams, model.sc_read_facs[fi])
            shortcut_in = sharded_rmsnorm_decode(sc_read, model.sc_norm_w[fi], model.norm_eps, model.sh_norm_mem, model.sh_norm_cfg, norm_cfg)
            sc_read.deallocate(True)
        ttnn.synchronize_device(md)
        timers["wide_norm"] += time.perf_counter() - t1

        t2 = time.perf_counter()
        if blk.mixer_type == "M":
            mixer_out = model.mixers[mi].forward_step(attn_in, states[mi])
            ttnn.synchronize_device(md)
            timers["gdp_32"] += time.perf_counter() - t2
        else:
            mixer_out = model.mixers[mi].forward_decode_step(attn_in, states[mi])
            ttnn.synchronize_device(md)
            timers["dsa_8"] += time.perf_counter() - t2
        attn_in.deallocate(True)

        t3 = time.perf_counter()
        ws, rets = model.attn_write_facs[mi]
        streams = wide_write_tt(streams, mixer_out, ws, rets)
        mixer_out.deallocate(True)
        ttnn.synchronize_device(md)
        timers["wide_norm"] += time.perf_counter() - t3

        if blk.ffn_idx is not None:
            fi = blk.ffn_idx
            t4 = time.perf_counter()
            f_read = wide_read_tt(streams, model.ffn_read_facs[fi])
            ffn_in = sharded_rmsnorm_decode(f_read, model.ffn_norm_w[fi], model.norm_eps, model.sh_norm_mem, model.sh_norm_cfg, norm_cfg)
            f_read.deallocate(True)
            ttnn.synchronize_device(md)
            timers["wide_norm"] += time.perf_counter() - t4

            t5 = time.perf_counter()
            if blk.ffn_type == "-":
                ffn_out = model.ffns[fi].forward(ffn_in)
                ttnn.synchronize_device(md)
                timers["dense_4"] += time.perf_counter() - t5
            else:
                ffn_out = model.ffns[fi].forward_step(ffn_in, shortcut_in)
                shortcut_in.deallocate(True)
                ttnn.synchronize_device(md)
                timers["moe_28"] += time.perf_counter() - t5
            ffn_in.deallocate(True)

            t6 = time.perf_counter()
            ws_f, rets_f = model.ffn_write_facs[fi]
            streams = wide_write_tt(streams, ffn_out, ws_f, rets_f)
            ffn_out.deallocate(True)
            ttnn.synchronize_device(md)
            timers["wide_norm"] += time.perf_counter() - t6

    t7 = time.perf_counter()
    h_read = wide_read_tt(streams, model.readout_facs)
    for s in streams:
        s.deallocate(True)
    h_norm = sharded_rmsnorm_decode(h_read, model.final_norm_w, model.norm_eps, model.sh_norm_mem, model.sh_norm_cfg, norm_cfg)
    h_read.deallocate(True)
    h_norm_d = ttnn.to_memory_config(h_norm, ttnn.DRAM_MEMORY_CONFIG)
    h_norm.deallocate(True)
    logits_sh = ttnn.linear(h_norm_d, model.lm_head_w, dtype=ttnn.float32, program_config=model.pc_lm_head, compute_kernel_config=norm_cfg)
    h_norm_d.deallocate(True)
    shards = [ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(logits_sh)]
    logits_sh.deallocate(True)
    logits = torch.cat(shards, dim=-1)
    ttnn.synchronize_device(md)
    timers["lm_head"] += time.perf_counter() - t7
    return logits


def main():
    ref_data = torch.load("/scratch/n3_ref_short.pt", map_location="cpu", weights_only=False)
    prompt_ids = ref_data["prompt_ids"]
    ref_logits = ref_data["prefill_logits"].float()
    ref_routing = ref_data["last_token_routing"]
    ref_gen_ids = ref_data["ref_generated_ids"]
    examples = json.loads(Path("/scratch/n3_example_prompts.json").read_text())

    results = {"stage": "N4A_levers_1_to_3"}
    t0 = time.perf_counter()
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=64 * 1024 * 1024,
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

        # 1. Gate: short prefill logits + 28-layer routing + 48-tok greedy
        states = model.init_states(max_seq_len=2048)
        last_logits, last_routing = None, {}
        for i, tid in enumerate(prompt_ids):
            is_last = i == len(prompt_ids) - 1
            last_logits, r = model.forward_token(tid, states, compute_logits=is_last, record_routing=is_last)
            if is_last:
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
        print("GATE PREFILL:", cmp_l, results["prefill_gate"]["routing_overlap"], flush=True)

        # Warmup 2 steps, then measure 46 greedy decode steps
        gen_ids = [int(last_logits.argmax().item())]
        for step in range(1, 48):
            if step == 3:
                ttnn.synchronize_device(sess.mesh_device)
                t_d0 = time.perf_counter()
            lg, _ = model.forward_token(gen_ids[-1], states, compute_logits=True)
            gen_ids.append(int(lg.argmax().item()))
        ttnn.synchronize_device(sess.mesh_device)
        dec_s = time.perf_counter() - t_d0
        n_m = 48 - 3
        ms_tok = dec_s * 1000.0 / n_m
        m12 = sum(1 for a, b in zip(gen_ids[: len(ref_gen_ids)], ref_gen_ids) if a == b)
        results["greedy_gate"] = {
            "match_first12": f"{m12}/{len(ref_gen_ids)}",
            "ms_per_tok": round(ms_tok, 2),
            "tok_per_s": round(1000.0 / ms_tok, 2),
        }
        print("GATE GREEDY:", results["greedy_gate"], flush=True)
        model.free_states(states)

        # 2. Synced breakdown (8 tokens)
        st_p = model.init_states(max_seq_len=128)
        for w in range(2):
            model.forward_token(prompt_ids[w], st_p, compute_logits=True)
        timers = {k: 0.0 for k in ("embed", "wide_norm", "gdp_32", "dsa_8", "moe_28", "dense_4", "lm_head")}
        N_P = 8
        t_p0 = time.perf_counter()
        for i in range(N_P):
            timed_step(model, prompt_ids[2 + i], st_p, timers)
        t_p_tot = time.perf_counter() - t_p0
        model.free_states(st_p)
        bd = {k: round(v * 1000.0 / N_P, 2) for k, v in timers.items()}
        bd["sum_ms"] = round(sum(bd.values()), 2)
        bd["wall_ms"] = round(t_p_tot * 1000.0 / N_P, 2)
        results["breakdown_ms"] = bd
        print("BREAKDOWN (ms/tok):", bd, flush=True)

        # 3. All 4 model-card example prompts to EOS=2
        ex_res = []
        for item in examples:
            sess.check_health(item["name"])
            st_e = model.init_states(max_seq_len=2048)
            pids = item["token_ids"]
            mode = item["mode"]
            gen = torch.Generator().manual_seed(42)
            ll = None
            for i, tid in enumerate(pids):
                ll, _ = model.forward_token(tid, st_e, compute_logits=(i == len(pids) - 1))
            tok0 = int(ll.argmax().item()) if mode == "greedy" else sample_min_p(ll, 1.0, 0.005, gen)
            gids = [tok0]
            hit_eos = tok0 == 2
            t_e0 = time.perf_counter()
            for step in range(1, item["max_new_tokens"]):
                if hit_eos:
                    break
                lg, _ = model.forward_token(gids[-1], st_e, compute_logits=True)
                nxt = int(lg.argmax().item()) if mode == "greedy" else sample_min_p(lg, 1.0, 0.005, gen)
                gids.append(nxt)
                if nxt == 2:
                    hit_eos = True
            dt_e = time.perf_counter() - t_e0
            model.free_states(st_e)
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
        model.deallocate()

    results["total_s"] = round(time.perf_counter() - t0, 2)
    Path("/workspace/nemochonk/raw/n4a_levers_1_to_3.json").write_text(json.dumps(results, indent=2))
    print(f"N4A LEVERS 1-3 DONE in {results['total_s']}s", flush=True)


if __name__ == "__main__":
    main()
