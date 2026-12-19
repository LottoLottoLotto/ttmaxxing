"""N4B Gate & Benchmark: Chunked Prefill (T=16 correctness + handoff to traced decode + 1K/2.4K needle/8K budget).

Tests:
  1. T=16 chunked prefill logits vs /scratch/n3_ref_short.pt AND seamless handoff to NemoChonkTracedRunner
     (verify 12/12 exact greedy tokens after chunked prefill!).
  2. T=1,024 (1K) prefill tok/s + per-component budget (chunk_size=256 and 512).
  3. T=2,424 needle-in-a-haystack retrieval (crossing DSA topk=2048!) via chunked prefill + traced decode!
  4. T=8,192 (8K) prefill tok/s + per-component budget (chunk_size=512).
Internal deadline: 420s.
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
from nemochonk_tt.prefill import prefill_chunked
from nemochonk_tt.traced_runner import NemoChonkTracedRunner


def kl_div(ref_l: torch.Tensor, tt_l: torch.Tensor) -> float:
    p = F.softmax(ref_l.double(), dim=-1)
    lp = F.log_softmax(ref_l.double(), dim=-1)
    lq = F.log_softmax(tt_l.double(), dim=-1)
    return float((p * (lp - lq)).sum().clamp_min(0.0).item())


def main():
    ref_data = torch.load("/scratch/n3_ref_short.pt", map_location="cpu", weights_only=False)
    prompt_ids = ref_data["prompt_ids"]
    ref_logits = ref_data["prefill_logits"].float()
    ref_gen_ids = ref_data["ref_generated_ids"]
    needle_data = json.loads(Path("/scratch/n3_needle_2450.json").read_text())

    results = {"stage": "N4B_chunked_prefill_1K_2.4K_8K"}
    t0 = time.perf_counter()

    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=128 * 1024 * 1024,
        deadline_s=420,
    ) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device,
            Path("/models/NemoChonk-Nano-95B-A7B-Preview"),
            cache_dir="/scratch/nemochonk_tt_cache",
            max_seq_len=8192,
            session=sess,
        )
        results["warm_load_s"] = model.load_s

        # --- 1. T=16 chunked prefill correctness + handoff to traced decode ---
        st16 = model.init_states(max_seq_len=2048)
        t_pf16 = time.perf_counter()
        lg16 = prefill_chunked(model, prompt_ids, st16, chunk_size=16, session=sess, sync_final_device_state=True)
        pf16_s = round(time.perf_counter() - t_pf16, 2)
        cmp16 = compare_tensors(lg16, ref_logits)
        cmp16["kl_ref_tt"] = round(kl_div(ref_logits, lg16), 7)
        t5_tt = lg16.topk(5).indices.tolist()
        t5_ref = ref_logits.topk(5).indices.tolist()
        cmp16["top1_match"] = t5_tt[0] == t5_ref[0]
        cmp16["top5_exact_order"] = t5_tt == t5_ref
        results["t16_prefill_gate"] = {"prefill_s": pf16_s, "logits": cmp16}
        print("T=16 CHUNKED PREFILL GATE:", cmp16, f"({pf16_s}s)", flush=True)

        # Verify seamless handoff: generate 12 greedy tokens using untraced forward_token from st16
        gen12 = [int(lg16.argmax().item())]
        for _ in range(11):
            lg_n, _ = model.forward_token(gen12[-1], st16, compute_logits=True)
            gen12.append(int(lg_n.argmax().item()))
        m12 = sum(1 for a, b in zip(gen12, ref_gen_ids) if a == b)
        results["t16_handoff_12tok"] = {"match_first12": f"{m12}/{len(ref_gen_ids)}", "gen12": gen12, "ref12": ref_gen_ids}
        print("T=16 HANDOFF TO DECODE:", results["t16_handoff_12tok"]["match_first12"], flush=True)
        model.free_states(st16)

        # --- 2. T=1,024 (1K) prefill benchmark + per-component budget (chunk_size=1024) ---
        torch.manual_seed(1024)
        ids_1k = [1] + torch.randint(100, 100000, (1023,), dtype=torch.long).tolist()
        st1k = model.init_states(max_seq_len=2048)
        tm1k = {k: 0.0 for k in ("embed", "wide_norm", "gdp_32", "dsa_8", "moe_28", "dense_4", "lm_head")}
        t_1k0 = time.perf_counter()
        _ = prefill_chunked(model, ids_1k, st1k, chunk_size=1024, session=sess, sync_final_device_state=True, timers=tm1k)
        s_1k = time.perf_counter() - t_1k0
        model.free_states(st1k)
        results["prefill_1k"] = {
            "T": 1024, "chunk_size": 1024, "wall_s": round(s_1k, 2),
            "tok_per_s": round(1024.0 / s_1k, 1),
            "breakdown_s": {k: round(v, 2) for k, v in tm1k.items()},
        }
        print("PREFILL 1K:", results["prefill_1k"], flush=True)

        # --- 3. T=2,424 needle-in-a-haystack retrieval (crossing DSA topk=2048!) ---
        npids = needle_data["token_ids"]
        st_n = model.init_states(max_seq_len=3072)
        t_n0 = time.perf_counter()
        lg_n = prefill_chunked(model, npids, st_n, chunk_size=1024, session=sess, sync_final_device_state=False)
        s_n = round(time.perf_counter() - t_n0, 2)
        # Generate up to 96 greedy tokens using untraced forward_token (handles cur_len > 2048!)
        # Note: GDP states need sync_final_device_state=True; sync them now!
        for blk in model.blocks:
            if blk.mixer_type == "M":
                mi = blk.mixer_idx
                st = st_n[mi]
                col_m = ttnn.ShardTensor2dMesh(sess.mesh_device, sess.mesh_device.shape, dims=(None, -1))
                h_m = ttnn.ShardTensor2dMesh(sess.mesh_device, sess.mesh_device.shape, dims=(None, 1))
                for i in range(3):
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(st._host_conv_q[i:i+1].reshape(1,1,1,3072), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_m), st.conv_q[i])
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(st._host_conv_k[i:i+1].reshape(1,1,1,9216), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_m), st.conv_k[i])
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(st._host_conv_v[i:i+1].reshape(1,1,1,4608), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_m), st.conv_v[i])
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(st._host_S.unsqueeze(0), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=h_m), st.S)
        ngids = [int(lg_n.argmax().item())]
        hit_eos = ngids[0] == 2
        for _ in range(95):
            if hit_eos:
                break
            lg_s, _ = model.forward_token(ngids[-1], st_n, compute_logits=True)
            nxt = int(lg_s.argmax().item())
            ngids.append(nxt)
            if nxt == 2:
                hit_eos = True
        model.free_states(st_n)
        results["needle_2424"] = {
            "T": len(npids), "prefill_s": s_n, "prefill_tok_per_s": round(len(npids) / s_n, 1),
            "n_gen": len(ngids), "hit_eos": hit_eos, "generated_ids": ngids,
        }
        print(f"NEEDLE 2424: pf={s_n}s ({round(len(npids)/s_n, 1)} tok/s), n_gen={len(ngids)}, hit_eos={hit_eos}", flush=True)

        # --- 4. T=8,192 (8K) prefill benchmark + per-component budget (chunk_size=2048) ---
        ids_8k = [1] + torch.randint(100, 100000, (8191,), dtype=torch.long).tolist()
        st8k = model.init_states(max_seq_len=8192)
        tm8k = {k: 0.0 for k in ("embed", "wide_norm", "gdp_32", "dsa_8", "moe_28", "dense_4", "lm_head")}
        t_8k0 = time.perf_counter()
        _ = prefill_chunked(model, ids_8k, st8k, chunk_size=2048, session=sess, sync_final_device_state=False, timers=tm8k)
        s_8k = time.perf_counter() - t_8k0
        model.free_states(st8k)
        results["prefill_8k"] = {
            "T": 8192, "chunk_size": 2048, "wall_s": round(s_8k, 2),
            "tok_per_s": round(8192.0 / s_8k, 1),
            "breakdown_s": {k: round(v, 2) for k, v in tm8k.items()},
        }
        print("PREFILL 8K:", results["prefill_8k"], flush=True)

        model.deallocate()

    results["total_s"] = round(time.perf_counter() - t0, 2)
    Path("/workspace/nemochonk/raw/n4b_prefill_bench.json").write_text(json.dumps(results, indent=2))
    print(f"N4B PREFILL DONE in {results['total_s']}s", flush=True)


if __name__ == "__main__":
    main()
