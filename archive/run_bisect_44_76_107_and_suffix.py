#!/usr/bin/env python3
"""Focused 2-minute card check:
  1. Verify GDP parallel conv1d suffix fix on S = 63, 64, 65, 95, 96, 97, 127, 128, 129 (after 300-tok prefix).
  2. Reproduce & pinpoint L = 44, 76, 107 (run 43->44->45, 75->76->77, 106->107->108, and 107 repeated,
     checking per-layer routing vs CPU FP32 ref).
"""
import json, sys, time, torch, ttnn
from pathlib import Path

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.prefill import prefill_chunked
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
cpu_ref = torch.load("/home/ttuser/work/scratch/length_sweep_cpu_ref_256.pt", map_location="cpu", weights_only=False)
s6 = json.loads(Path("/home/ttuser/work/scratch/step6a_prompts.json").read_text())
seq = [int(x) for x in s6["seq_8k"][:512]]


def pcc(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def rt_pct(rlog, ref_rt, moe_layers, L):
    hits = sum(len(set(rlog[fi][t]) & set(ref_rt[fi][t])) for fi in moe_layers for t in range(L))
    return round(100.0 * hits / (len(moe_layers) * L * 10), 3)


with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=360.0) as sess:
    md = sess.mesh_device
    m = NemoChonkModelTT(
        md, MODEL_DIR, cache_dir="/home/ttuser/work/scratch/nemochonk_tt_cache",
        max_seq_len=512, session=sess, use_k1=True, k1_cache_dir="/home/ttuser/work/scratch/nemochonk_k1_cache",
    )
    moe_layers = sorted(blk.ffn_idx for blk in m.blocks if blk.ffn_type == "E")
    gdp_layers = sorted(blk.mixer_idx for blk in m.blocks if blk.mixer_type == "M")
    dsa_layers = sorted(blk.mixer_idx for blk in m.blocks if blk.mixer_type != "M")

    # 1. Test L = 43, 44, 45, 75, 76, 77, 106, 107, 108, 107 (repeat) vs CPU FP32 ref
    cpu_rt = {fi: [cpu_ref["routing"][fi][t].tolist() for t in range(256)] for fi in moe_layers}
    print("=== 1. PREFIX 43..45, 75..77, 106..108, 107_rep vs CPU FP32 REF ===", flush=True)
    for tag, L in [("43", 43), ("44", 44), ("44_rep", 44), ("45", 45), ("75", 75), ("76", 76), ("76_rep", 76), ("77", 77), ("106", 106), ("107", 107), ("107_rep", 107), ("108", 108)]:
        st = m.init_states(max_seq_len=512)
        rlog = {fi: [] for fi in moe_layers}
        lg = prefill_chunked(m, seq[:L], st, chunk_size=2048, session=sess, sync_final_device_state=False, routing_log_by_layer=rlog, use_k3=True)
        m.free_states(st)
        clg = cpu_ref["logits"][L - 1].float()
        rp = rt_pct(rlog, cpu_rt, moe_layers, L)
        print(f"  [prefix {tag:7s}] pcc={pcc(lg, clg):.5f} top1={int(lg.argmax())==int(clg.argmax())} rt={rp:.2f}%", flush=True)

    # 2. Verify suffix fix for S = 63, 64, 65, 95, 96, 97, 127, 128, 129 (after 300-tok prefix) vs decode
    print("=== 2. SUFFIX (300 + S) VERIFICATION ===", flush=True)
    runner = NemoChonkK1MegaRunner(m, sess, max_seq_len=512, capture_now=True)
    runner.reset_states()
    target_end = {300 + s for s in (44, 63, 64, 65, 76, 95, 96, 97, 107, 127, 128, 129)}
    dec_lg = {}
    dec_rt = {fi: [] for fi in moe_layers}
    for pos in range(430):
        need_lg = (pos + 1) in target_end
        need_rt = pos >= 300
        _, lg, rp = runner.step(seq[pos], pos, return_logits=need_lg, record_routing=need_rt)
        if need_lg:
            dec_lg[pos + 1] = lg.clone()
        if need_rt:
            for fi in moe_layers:
                dec_rt[fi].append(rp[fi])
    runner.close()

    st_b = m.init_states(max_seq_len=512)
    _ = prefill_chunked(m, seq[:300], st_b, chunk_size=2048, session=sess, sync_final_device_state=True, use_k3=True)
    h_m = ttnn.ShardTensor2dMesh(md, md.shape, dims=(None, 1))
    snap_S = {mi: torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st_b[mi].S)], dim=0).unsqueeze(0).contiguous() for mi in gdp_layers}
    snap_cp = {mi: torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st_b[mi].conv_packed)], dim=0).unsqueeze(0).contiguous() for mi in gdp_layers}
    snap_dsa = {mi: (st_b[mi].k_flat_host[:300].clone(), st_b[mi].v_flat_host[:300].clone(), st_b[mi].idx_k_cache[:300].clone()) for mi in dsa_layers}

    for S in (44, 63, 64, 65, 76, 95, 96, 97, 107, 127, 128, 129):
        for mi in gdp_layers:
            st_g = st_b[mi]
            st_g.pos = 300
            if st_g.conv_tail3_rm is not None:
                st_g.conv_tail3_rm.deallocate(True); st_g.conv_tail3_rm = None
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(snap_S[mi], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=h_m), st_g.S)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(snap_cp[mi], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=h_m), st_g.conv_packed)
        for mi in dsa_layers:
            st_d = st_b[mi]; st_d.cur_len = 300
            st_d.k_flat_host[:300], st_d.v_flat_host[:300], st_d.idx_k_cache[:300] = snap_dsa[mi]
        rlog = {fi: [] for fi in moe_layers}
        lg = prefill_chunked(m, seq[300 : 300 + S], st_b, chunk_size=2048, session=sess, sync_final_device_state=False, routing_log_by_layer=rlog, use_k3=True)
        rlg = dec_lg[300 + S]
        rp = rt_pct(rlog, dec_rt, moe_layers, S)
        print(f"  [suffix 300+{S:3d}] pcc={pcc(lg, rlg):.5f} top1={int(lg.argmax())==int(rlg.argmax())} rt={rp:.2f}%", flush=True)
    m.free_states(st_b)
