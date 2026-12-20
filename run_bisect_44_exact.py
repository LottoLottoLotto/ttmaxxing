import sys, torch
from pathlib import Path
sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.prefill import prefill_chunked

cpu_ref = torch.load("/home/ttuser/work/scratch/length_sweep_cpu_ref_256.pt", map_location="cpu", weights_only=False)
seq = cpu_ref["seq_256"]

with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=180.0) as sess:
    m = NemoChonkModelTT(sess.mesh_device, Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"),
                         cache_dir="/home/ttuser/work/scratch/nemochonk_tt_cache", max_seq_len=512,
                         session=sess, use_k1=True, k1_cache_dir="/home/ttuser/work/scratch/nemochonk_k1_cache")
    moe_layers = sorted(blk.ffn_idx for blk in m.blocks if blk.ffn_type == "E")

    for tag, L, use_k3 in [("44_k3", 44, True), ("43_k3", 43, True), ("43_host_gdp", 43, False)]:
        st = m.init_states(max_seq_len=512)
        rlog = {fi: [] for fi in moe_layers}
        lg = prefill_chunked(m, seq[:L], st, chunk_size=2048, session=sess, sync_final_device_state=False, routing_log_by_layer=rlog, use_k3=use_k3)
        m.free_states(st)
        clg = cpu_ref["logits"][L - 1].float()
        a, b = lg - lg.mean(), clg - clg.mean()
        pcc = float((a * b).sum() / (a.norm() * b.norm() + 1e-12))
        per_l = [(fi, round(100.0 * sum(len(set(rlog[fi][t]) & set(cpu_ref["routing"][fi][t].tolist())) for t in range(L)) / (L * 10), 1)) for fi in moe_layers]
        bad_l = [x for x in per_l if x[1] < 92.0]
        print(f"[{tag:14s}] pcc={pcc:.5f} | n_bad_L={len(bad_l)} first_bad={bad_l[:3]}", flush=True)
