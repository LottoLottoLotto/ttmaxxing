#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3a Scaling Diagnosis: Itemise B=1, B=2, B=4, B=8 decode step per sublayer type
(GDP, DSA, MoE, Dense, WideNorm, Embed+LMHead) + expert-union count + host H2D/D2H."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.ops import all_gather_tp
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache_cand")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache_cand")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/m3a_b8_step_breakdown.json")

PROMPTS = [
    "Explain why TCP uses a 3-way handshake.",
    "Write a Python function to compute the nth Fibonacci number.",
    "What is the capital of France?",
    "Solve for x: 3x + 7 = 22.",
    "List three differences between processes and threads.",
    "Explain how a hash table resolves collisions.",
    "What causes ocean tides on Earth?",
    "Summarize the difference between BFS and DFS.",
]


def main() -> int:
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    pids = [tok.format_chat([{"role": "user", "content": p}], reasoning_effort="medium") for p in PROMPTS]
    res: dict = {"batches": {}}

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=300) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        br = NemoChonkBatchedRunner(m, sess, max_slots=8, slot_ctx_len=2048, batch_buckets=(2, 4, 8))

        # Measure per-sublayer synchronised breakdown for B in (2, 4, 8) (and B=2 padded-to-1 for B=1 ref)
        for B in (2, 4, 8):
            vb = br.bufs[B]
            dk = br.d2_k[B]
            r1, w1, w2, in0, in1 = dk["r1"], dk["w1"], dk["w2"], dk["in0"], dk["in1"]

            # Populate realistic tokens & positions
            tok_h = ttnn.from_torch(
                torch.tensor([[pids[b][0] for b in range(B)]], dtype=torch.int32),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=br.rep,
            )
            ttnn.copy_host_to_device_tensor(tok_h, vb["toks"])
            sids_arr = torch.full((1, 1, 1, 32), -1, dtype=torch.int32)
            for b in range(B):
                sids_arr[0, 0, 0, b] = b
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(sids_arr, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=br.rep),
                vb["slot_ids"],
            )
            for b in range(B):
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(torch.tensor([128], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=br.rep),
                    vb["pos_list"][b],
                )
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(torch.full((1, 1, 1, 1), 128.0, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=br.rep),
                    vb["pos_f_list"][b],
                )

            # Release traces before running synchronised untrace breakdown
            br.release_all_traces()

            # Warm 1 pass
            br._run_batched_graph(B)
            ttnn.synchronize_device(md)

            cats = {"mask_emb": 0.0, "wide_norm": 0.0, "gdp": 0.0, "dsa": 0.0, "moe": 0.0, "dense": 0.0, "lm_head": 0.0}
            unique_experts = []

            t0 = time.perf_counter()
            for b in range(B):
                gt_v = ttnn.gt(vb["arange"], vb["pos_f_list"][b])
                ttnn.mul(gt_v, -1e9, output_tensor=vb["mask_list"][b])
                gt_v.deallocate(True)
            emb_sh = ttnn.embedding(vb["toks"], m.emb_w, layout=ttnn.TILE_LAYOUT)
            emb_4d = ttnn.reshape(emb_sh, (1, 1, B, 768)); emb_sh.deallocate(False)
            emb_bf16 = all_gather_tp(emb_4d, dim=3)
            emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
            for i in range(3):
                ttnn.copy(emb_fp32, vb["streams"][i])
            emb_fp32.deallocate(True)
            ttnn.synchronize_device(md)
            cats["mask_emb"] += (time.perf_counter() - t0) * 1000.0

            pending_delta = None
            pending_wfacs = None
            for blk in m.blocks:
                mi = blk.mixer_idx
                has_sc = (blk.ffn_type == "E")
                t0 = time.perf_counter()
                if pending_delta is None:
                    r1.run(vb["streams"], m.attn_norm_w[mi], in0, m.attn_read_facs[mi])
                    if has_sc:
                        r1.run(vb["streams"], m.sc_norm_w[blk.ffn_idx], in1, m.sc_read_facs[blk.ffn_idx])
                else:
                    if has_sc:
                        fi = blk.ffn_idx
                        w2.run(
                            vb["streams"], m.attn_norm_w[mi], in0, m.attn_read_facs[mi],
                            delta=pending_delta, write_facs=pending_wfacs,
                            w1=m.sc_norm_w[fi], out1=in1, r1_facs=m.sc_read_facs[fi],
                        )
                    else:
                        w1.run(
                            vb["streams"], m.attn_norm_w[mi], in0, m.attn_read_facs[mi],
                            delta=pending_delta, write_facs=pending_wfacs,
                        )
                    pending_delta.deallocate(False)
                    pending_delta = None
                ttnn.synchronize_device(md)
                cats["wide_norm"] += (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                if blk.mixer_type == "M":
                    mixer_out = m.mixers[mi].forward_d3_batched_inplace(
                        in0, br.gdp_S_pool[mi], br.gdp_conv_pool[mi], vb["slot_ids"],
                        B, br.max_slots, br.k2_bufs[B],
                    )
                    ttnn.synchronize_device(md)
                    cats["gdp"] += (time.perf_counter() - t0) * 1000.0
                else:
                    slot_states = [br.dsa_states[b][mi] for b in range(B)]
                    mixer_out = m.mixers[mi].forward_batched_decode_inplace(
                        in0, slot_states, B, vb["pos_list"], vb["mask_list"], vb["dsa_o_flat"],
                        kv_len_limit=br.slot_ctx_len,
                    )
                    ttnn.synchronize_device(md)
                    cats["dsa"] += (time.perf_counter() - t0) * 1000.0

                if blk.ffn_idx is not None:
                    fi = blk.ffn_idx
                    t0 = time.perf_counter()
                    w1.run(
                        vb["streams"], m.ffn_norm_w[fi], in0, m.ffn_read_facs[fi],
                        delta=mixer_out, write_facs=m.attn_write_facs[mi],
                    )
                    mixer_out.deallocate(False)
                    ttnn.synchronize_device(md)
                    cats["wide_norm"] += (time.perf_counter() - t0) * 1000.0

                    t0 = time.perf_counter()
                    if blk.ffn_type == "-":
                        ffn_out = m.ffns[fi].forward(in0, cr2_k=br.cr2_dense_k[B], cr2_out=br.cr2_dense_out[B])
                        ttnn.synchronize_device(md)
                        cats["dense"] += (time.perf_counter() - t0) * 1000.0
                    else:
                        ffn_out = m.ffns[fi].forward_k1_verify_M_inplace(in0, in1, B, br.k1_bufs[B])
                        ttnn.synchronize_device(md)
                        cats["moe"] += (time.perf_counter() - t0) * 1000.0
                        sel_c = ttnn.to_torch(ttnn.get_device_tensors(br.k1_bufs[B]["sel"])[0]).reshape(-1)
                        unique_experts.append(int(sel_c[-1].item()) & 0xFFFF)
                    pending_delta = ffn_out
                    pending_wfacs = m.ffn_write_facs[fi]
                else:
                    pending_delta = mixer_out
                    pending_wfacs = m.attn_write_facs[mi]

            t0 = time.perf_counter()
            w1.run(vb["streams"], m.final_norm_w, vb["h_norm"], m.readout_facs, delta=pending_delta, write_facs=pending_wfacs)
            pending_delta.deallocate(False)
            ttnn.synchronize_device(md)
            cats["wide_norm"] += (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            lg_sh = ttnn.linear(vb["h_norm"], m.lm_head_w, dtype=ttnn.float32, program_config=m.pc_lm_head, compute_kernel_config=m.cfgs["hifi4_fp32"])
            ttnn.copy(lg_sh, vb["logits"])
            lg_sh.deallocate(True)
            ttnn.synchronize_device(md)
            cats["lm_head"] += (time.perf_counter() - t0) * 1000.0

            # Measure traced step time + host H2D/D2H time
            br.ensure_trace(B)
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            for _ in range(20):
                sess.execute_trace(br._trace_names[B], blocking=False)
            ttnn.synchronize_device(md)
            traced_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

            t0 = time.perf_counter()
            for _ in range(10):
                br.step_batched(B, list(range(B)), [100] * B, [128] * B, return_logits=False)
            full_step_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

            res["batches"][f"B{B}"] = {
                "traced_device_ms": round(traced_ms, 3),
                "full_step_with_host_d2h_ms": round(full_step_ms, 3),
                "host_h2d_d2h_overhead_ms": round(full_step_ms - traced_ms, 3),
                "sync_sublayer_ms": {k: round(v, 3) for k, v in cats.items()},
                "sync_sum_ms": round(sum(cats.values()), 3),
                "moe_unique_experts_mean": round(sum(unique_experts) / max(len(unique_experts), 1), 1),
                "moe_unique_experts_max": max(unique_experts) if unique_experts else 0,
            }
            print(f"[B={B}] traced={traced_ms:.2f}ms full={full_step_ms:.2f}ms sync={res['batches'][f'B{B}']['sync_sublayer_ms']} uniq_exp={res['batches'][f'B{B}']['moe_unique_experts_mean']}", flush=True)
        br.close()

    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved -> {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
