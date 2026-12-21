"""N3 Step 3b: Full 72-sublayer 2,424-token Needle-in-a-Haystack Retrieval (crossing DSA topk=2048)
+ per-component decode-step timing breakdown for N4 planning (4 chips, 100% STOCK ttnn).
Internal deadline: 1500s.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.ops import all_gather_tp, exact_rmsnorm, rep_mapper, wide_read_tt, wide_write_tt


def timed_forward_token(model: NemoChonkModelTT, token_id: int, states: dict, timers: dict):
    """Same as model.forward_token with per-component wall-clock timing (synchronized per group)."""
    md = model.md
    rep = rep_mapper(md)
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
        attn_in = exact_rmsnorm(a_read, model.attn_norm_w[mi], model.norm_eps, out_dtype=ttnn.bfloat16)
        a_read.deallocate(True)
        shortcut_in = None
        if blk.ffn_type == "E":
            fi = blk.ffn_idx
            sc_read = wide_read_tt(streams, model.sc_read_facs[fi])
            shortcut_in = exact_rmsnorm(sc_read, model.sc_norm_w[fi], model.norm_eps, out_dtype=ttnn.bfloat16)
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
            ffn_in = exact_rmsnorm(f_read, model.ffn_norm_w[fi], model.norm_eps, out_dtype=ttnn.bfloat16)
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
    h_norm = exact_rmsnorm(h_read, model.final_norm_w, model.norm_eps, out_dtype=ttnn.bfloat16)
    h_read.deallocate(True)
    logits_sh = ttnn.linear(h_norm, model.lm_head_w, dtype=ttnn.float32, compute_kernel_config=model.cfgs["hifi4_fp32"])
    h_norm.deallocate(True)
    shards = [ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(logits_sh)]
    logits_sh.deallocate(True)
    logits = torch.cat(shards, dim=-1)
    ttnn.synchronize_device(md)
    timers["lm_head"] += time.perf_counter() - t7

    for s in streams:
        s.deallocate(True)
    return logits


def main():
    needle_data = json.loads(Path("/scratch/n3_needle_2450.json").read_text())
    pids = needle_data["token_ids"]
    T = len(pids)
    results = {"stage": "N3_needle_2424_and_profile", "prompt_len": T, "expected": needle_data["expected"]}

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
            max_seq_len=3072,
            session=sess,
        )
        results["warm_load_s"] = model.load_s

        # 1. Per-component decode-step timing breakdown (2 warmup + 8 measured tokens)
        st_prof = model.init_states(max_seq_len=128)
        for w in range(2):
            model.forward_token(pids[w], st_prof, compute_logits=True)
        timers = {k: 0.0 for k in ("embed", "wide_norm", "gdp_32", "dsa_8", "moe_28", "dense_4", "lm_head")}
        N_PROF = 8
        t_p0 = time.perf_counter()
        for i in range(N_PROF):
            timed_forward_token(model, pids[2 + i], st_prof, timers)
        t_p_tot = time.perf_counter() - t_p0
        model.free_states(st_prof)
        breakdown_ms = {k: round(v * 1000.0 / N_PROF, 2) for k, v in timers.items()}
        breakdown_ms["sum_ms"] = round(sum(breakdown_ms.values()), 2)
        breakdown_ms["wall_ms"] = round(t_p_tot * 1000.0 / N_PROF, 2)
        results["decode_step_breakdown_ms"] = breakdown_ms
        print("DECODE BREAKDOWN (ms/tok):", breakdown_ms, flush=True)

        # 2. Full 72-sublayer 2,424-token needle-in-a-haystack (crossing topk=2048 on all 8 DSA layers)
        states = model.init_states(max_seq_len=3072)
        t_pf0 = time.perf_counter()
        gdp_norms = {}
        last_logits = None
        for i, tid in enumerate(pids):
            if i % 128 == 0:
                sess.check_health(f"needle_pf_{i}")
            is_last = i == T - 1
            last_logits, _ = model.forward_token(tid, states, compute_logits=is_last)
            step = i + 1
            if step in (512, 1024, 2048, T):
                s0 = ttnn.to_torch(ttnn.get_device_tensors(states[0].S)[0]).float()
                s68 = ttnn.to_torch(ttnn.get_device_tensors(states[68].S)[0]).float()
                gdp_norms[str(step)] = {
                    "L0_S_rms": round(float(s0.pow(2).mean().sqrt().item()), 6),
                    "L68_S_rms": round(float(s68.pow(2).mean().sqrt().item()), 6),
                    "L0_finite": bool(torch.isfinite(s0).all().item()),
                    "L68_finite": bool(torch.isfinite(s68).all().item()),
                    "elapsed_s": round(time.perf_counter() - t_pf0, 1),
                }
                print(f"  [needle pf {step}/{T}] {gdp_norms[str(step)]}", flush=True)

        pf_s = round(time.perf_counter() - t_pf0, 2)
        gen_ids = [int(last_logits.argmax().item())]
        t_dec0 = time.perf_counter()
        hit_eos = gen_ids[0] == 2
        for step in range(1, 160):
            if hit_eos:
                break
            sess.check_health(f"needle_dec_{step}")
            lg, _ = model.forward_token(gen_ids[-1], states, compute_logits=True)
            nxt = int(lg.argmax().item())
            gen_ids.append(nxt)
            if nxt == 2:
                hit_eos = True
        dec_s = round(time.perf_counter() - t_dec0, 2)
        model.free_states(states)

        results["needle"] = {
            "prefill_s": pf_s,
            "decode_s": dec_s,
            "n_generated": len(gen_ids),
            "hit_eos": hit_eos,
            "gdp_state_norms": gdp_norms,
            "generated_ids": gen_ids,
        }
        print(f"NEEDLE DONE: pf={pf_s}s dec={dec_s}s n_gen={len(gen_ids)} hit_eos={hit_eos}", flush=True)
        model.deallocate()

    results["total_s"] = round(time.perf_counter() - t0, 2)
    out_path = Path("/workspace/nemochonk/raw/n3_needle_2424.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"ALL DONE in {results['total_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
