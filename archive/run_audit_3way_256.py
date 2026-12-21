"""Fable's 3-Way T=256 Prefill (K3) vs Decode (M=1 K2) vs CPU FP32 Reference Audit.

Pre-stated pass criterion (from reviewer audit, before running):
  - For both p256_inst and p256: prefill-vs-ref (1 - PCC) <= 2.0 * decode-vs-ref (1 - PCC)
    on last-position logits (or both <= 0.005).
  - Report per-block residual PCC & rms_ratio, per-MoE-layer routing agreement (pos=255 and
    mean over all 256 positions), and 10th-vs-11th reference router key margin at every flip.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.ops import all_gather_tp, compare_tensors, exact_rmsnorm, rep_mapper, wide_read_tt, wide_write_tt
from nemochonk_tt.prefill import _dsa_chunk_prefill, _moe_chunk_prefill
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_PT = Path("/home/ttuser/work/scratch/audit_cpu_ref_256.pt")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/audit_3way_256.json")


def _t_row(t, row_idx: int) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])[0, 0, row_idx, :].float()


def _run_prefill_k3_instrumented(model, runner, token_ids: list[int], rep):
    md = model.md
    C = len(token_ids)
    runner.reset_states()
    from nemochonk_tt.moe import ShortcutMoETT
    first_moe = next(m for m in model.ffns.values() if isinstance(m, ShortcutMoETT))
    r8, e8 = first_moe.get_k1_for_rows(8)
    sel_b, rw_b = r8.alloc_outputs()
    h_b, out_b = e8.alloc_buffers()
    k1_bufs = {"sel": sel_b, "rw": rw_b, "h": h_b, "out": out_b}
    k3_bufs = {
        "q_c": ttnn.from_torch(torch.zeros((1, 6, C, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "k_c": ttnn.from_torch(torch.zeros((1, 6, C * 3, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "v_c": ttnn.from_torch(torch.zeros((1, 6, C * 3, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "k2_out": ttnn.from_torch(torch.zeros((1, 6, C, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
    }

    ids_tt = ttnn.from_torch(torch.tensor([token_ids], dtype=torch.int32), device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    emb_sh = ttnn.embedding(ids_tt, model.emb_w, layout=ttnn.TILE_LAYOUT); ids_tt.deallocate(True)
    emb_4d = ttnn.reshape(emb_sh, (1, 1, C, 768)); emb_sh.deallocate(True)
    emb_bf16 = all_gather_tp(emb_4d, dim=3)
    emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
    streams = [emb_fp32, ttnn.clone(emb_fp32), ttnn.clone(emb_fp32)]

    blk_s0_last = {}
    routing_all = {}
    for bi, blk in enumerate(model.blocks):
        mi = blk.mixer_idx
        a_read = wide_read_tt(streams, model.attn_read_facs[mi])
        attn_in = exact_rmsnorm(a_read, model.attn_norm_w[mi], model.norm_eps, out_dtype=ttnn.bfloat16)
        a_read.deallocate(True)
        shortcut_in = None
        if blk.ffn_type == "E":
            fi = blk.ffn_idx
            sc_read = wide_read_tt(streams, model.sc_read_facs[fi])
            shortcut_in = exact_rmsnorm(sc_read, model.sc_norm_w[fi], model.norm_eps, out_dtype=ttnn.bfloat16)
            sc_read.deallocate(True)
        if blk.mixer_type == "M":
            mixer_out = model.mixers[mi].forward_k2_k3_inplace(attn_in, runner.states[mi], C, k3_bufs, save_snaps=False)
        else:
            mixer_out = _dsa_chunk_prefill(model.mixers[mi], attn_in, runner.states[mi], C, rep, write_paged_kv=False)
        attn_in.deallocate(True)
        ws, rets = model.attn_write_facs[mi]
        streams = wide_write_tt(streams, mixer_out, ws, rets)
        mixer_out.deallocate(True)

        if blk.ffn_idx is not None:
            fi = blk.ffn_idx
            f_read = wide_read_tt(streams, model.ffn_read_facs[fi])
            ffn_in = exact_rmsnorm(f_read, model.ffn_norm_w[fi], model.norm_eps, out_dtype=ttnn.bfloat16)
            f_read.deallocate(True)
            if blk.ffn_type == "-":
                ffn_out = model.ffns[fi].forward(ffn_in)
            else:
                rlog = []
                ffn_out = _moe_chunk_prefill(model.ffns[fi], ffn_in, shortcut_in, C, rep, k1_prefill_bufs=k1_bufs, routing_log=rlog)
                routing_all[fi] = rlog
                shortcut_in.deallocate(True)
            ffn_in.deallocate(True)
            ws_f, rets_f = model.ffn_write_facs[fi]
            streams = wide_write_tt(streams, ffn_out, ws_f, rets_f)
            ffn_out.deallocate(True)
        blk_s0_last[bi] = _t_row(streams[0], C - 1)

    last_s = [ttnn.slice(s, [0, 0, C - 1, 0], [1, 1, C, 3072]) for s in streams]
    for s in streams:
        s.deallocate(True)
    h_read = wide_read_tt(last_s, model.readout_facs)
    for s in last_s:
        s.deallocate(True)
    h_norm = exact_rmsnorm(h_read, model.final_norm_w, model.norm_eps, out_dtype=ttnn.bfloat16); h_read.deallocate(True)
    lg_sh = ttnn.linear(h_norm, model.lm_head_w, dtype=ttnn.float32, program_config=model.pc_lm_head, compute_kernel_config=model.cfgs["hifi4_fp32"])
    h_norm.deallocate(True)
    logits = torch.cat([ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(lg_sh)], dim=-1)
    lg_sh.deallocate(True)
    for t in (*k1_bufs.values(), *k3_bufs.values()):
        t.deallocate(True)
    return logits, blk_s0_last, routing_all


def _run_decode_k2_instrumented(model, runner, sess, token_ids: list[int], rep):
    md = model.md
    C = len(token_ids)
    # Run 0..C-2 untraced with routing recorded (fast enough: 256 steps x 140ms? Actually capture mega-trace for 0..C-2 and record last-pos routing + run untraced on C-1!)
    # To also get all-256-pos routing, run untraced with record_routing=True (takes ~35s for 256 steps!)
    runner.reset_states()
    routing_all = {blk.ffn_idx: [] for blk in model.blocks if blk.ffn_type == "E"}
    for pos in range(C - 1):
        _, _, rmap = runner.step(token_ids[pos], pos, return_logits=False, record_routing=True)
        for fi, ids in rmap.items():
            routing_all[fi].append(ids)

    # Last step (pos = C - 1) instrumented per block
    pos = C - 1
    tid = token_ids[pos]
    ids_tt = ttnn.from_torch(torch.tensor([[tid]], dtype=torch.int32), device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), runner.pos_buf)
    mask = torch.full(tuple(runner.mask_buf.shape), -1e9, dtype=torch.float32)
    mask[:, :, :, : pos + 1] = 0.0
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(mask, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep), runner.mask_buf)

    emb_sh = ttnn.embedding(ids_tt, model.emb_w, layout=ttnn.TILE_LAYOUT); ids_tt.deallocate(True)
    emb_4d = ttnn.reshape(emb_sh, (1, 1, 1, 768)); emb_sh.deallocate(True)
    emb_bf16 = all_gather_tp(emb_4d, dim=3)
    emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
    streams = [emb_fp32, ttnn.clone(emb_fp32), ttnn.clone(emb_fp32)]

    blk_s0_last = {}
    for bi, blk in enumerate(model.blocks):
        mi = blk.mixer_idx
        a_read = wide_read_tt(streams, model.attn_read_facs[mi])
        attn_in = exact_rmsnorm(a_read, model.attn_norm_w[mi], model.norm_eps, out_dtype=ttnn.bfloat16)
        a_read.deallocate(True)
        shortcut_in = None
        if blk.ffn_type == "E":
            fi = blk.ffn_idx
            sc_read = wide_read_tt(streams, model.sc_read_facs[fi])
            shortcut_in = exact_rmsnorm(sc_read, model.sc_norm_w[fi], model.norm_eps, out_dtype=ttnn.bfloat16)
            sc_read.deallocate(True)
        if blk.mixer_type == "M":
            mixer_out = model.mixers[mi].forward_k2_k3_inplace(attn_in, runner.states[mi], 1, runner.k2_bufs, save_snaps=False)
        else:
            mixer_out = model.mixers[mi].forward_decode_inplace(attn_in, runner.states[mi], runner.pos_buf, runner.mask_buf)
        attn_in.deallocate(True)
        ws, rets = model.attn_write_facs[mi]
        streams = wide_write_tt(streams, mixer_out, ws, rets)
        mixer_out.deallocate(True)
        if blk.ffn_idx is not None:
            fi = blk.ffn_idx
            f_read = wide_read_tt(streams, model.ffn_read_facs[fi])
            ffn_in = exact_rmsnorm(f_read, model.ffn_norm_w[fi], model.norm_eps, out_dtype=ttnn.bfloat16)
            f_read.deallocate(True)
            if blk.ffn_type == "-":
                ffn_out = model.ffns[fi].forward(ffn_in)
            else:
                ffn_out = model.ffns[fi].forward_k1_inplace(ffn_in, shortcut_in, runner.k1_bufs)
                sel_h = ttnn.to_torch(ttnn.get_device_tensors(runner.k1_bufs["sel"])[0]).reshape(-1).to(torch.int64)
                cnt = int(sel_h[-1].item())
                routing_all[fi].append(sel_h[:cnt].tolist())
                shortcut_in.deallocate(True)
            ffn_in.deallocate(True)
            ws_f, rets_f = model.ffn_write_facs[fi]
            streams = wide_write_tt(streams, ffn_out, ws_f, rets_f)
            ffn_out.deallocate(True)
        blk_s0_last[bi] = _t_row(streams[0], 0)

    h_read = wide_read_tt(streams, model.readout_facs)
    for s in streams:
        s.deallocate(True)
    h_norm = exact_rmsnorm(h_read, model.final_norm_w, model.norm_eps, out_dtype=ttnn.bfloat16); h_read.deallocate(True)
    lg_sh = ttnn.linear(h_norm, model.lm_head_w, dtype=ttnn.float32, program_config=model.pc_lm_head, compute_kernel_config=model.cfgs["hifi4_fp32"])
    h_norm.deallocate(True)
    logits = torch.cat([ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(lg_sh)], dim=-1)
    lg_sh.deallocate(True)
    return logits, blk_s0_last, routing_all


def main():
    t0 = time.perf_counter()
    ref_all = torch.load(REF_PT, map_location="cpu", weights_only=False)
    results = {"stage": "3-way T=256 Audit (K3 prefill vs K2 decode vs CPU FP32 ref)", "prompts": {}}

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=360) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=512,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=512, capture_now=False)
        try:
            for pname in ("p256_inst", "p256"):
                ref = ref_all[pname]
                tids = [int(x) for x in ref["token_ids"]]
                print(f"\n=== 3-Way Audit on {pname} (T={len(tids)}) ===", flush=True)
                pre_lg, pre_s0, pre_rt = _run_prefill_k3_instrumented(model, runner, tids, rep)
                dec_lg, dec_s0, dec_rt = _run_decode_k2_instrumented(model, runner, sess, tids, rep)

                ref_lg = ref["logits"].float()
                c_pr = compare_tensors(pre_lg, ref_lg)
                c_dr = compare_tensors(dec_lg, ref_lg)
                c_pd = compare_tensors(pre_lg, dec_lg)

                e_pr = 1.0 - c_pr["pcc"]
                e_dr = 1.0 - c_dr["pcc"]
                ratio = (e_pr / max(e_dr, 1e-9))
                passed = (e_pr <= 2.0 * e_dr) or (e_pr <= 0.005 and e_dr <= 0.005)

                print(f"  prefill(K3) vs ref: PCC={c_pr['pcc']:.7f} (1-PCC={e_pr:.2e}) top1={int(pre_lg.argmax())}=={int(ref_lg.argmax())}", flush=True)
                print(f"  decode(K2)  vs ref: PCC={c_dr['pcc']:.7f} (1-PCC={e_dr:.2e}) top1={int(dec_lg.argmax())}=={int(ref_lg.argmax())}", flush=True)
                print(f"  prefill(K3) vs dec: PCC={c_pd['pcc']:.7f} | err_ratio={ratio:.2f}x | PASS={passed}", flush=True)

                # Per-block residual stream comparison
                blk_rows = []
                for bi in range(40):
                    r_s0 = ref["blk_s0_last"][bi].float()
                    blk_rows.append({
                        "blk": bi,
                        "pre_vs_ref_pcc": compare_tensors(pre_s0[bi], r_s0)["pcc"],
                        "dec_vs_ref_pcc": compare_tensors(dec_s0[bi], r_s0)["pcc"],
                        "pre_vs_dec_pcc": compare_tensors(pre_s0[bi], dec_s0[bi])["pcc"],
                    })

                # Per-MoE-layer routing agreement (pos=255 and mean over all 256 positions) + margins at flips
                rt_summary = []
                pre_last_ov, dec_last_ov = 0, 0
                pre_all_ov, dec_all_ov = 0, 0
                flips_pre = []
                flips_dec = []
                for fi in sorted(ref["routing_last"].keys()):
                    r_last = set(ref["routing_last"][fi])
                    p_last = set(pre_rt[fi][-1])
                    d_last = set(dec_rt[fi][-1])
                    ov_p = len(p_last & r_last)
                    ov_d = len(d_last & r_last)
                    pre_last_ov += ov_p
                    dec_last_ov += ov_d
                    m_last = ref["margin_last"][fi]
                    if ov_p < 10:
                        flips_pre.append({"layer": fi, "overlap": ov_p, "ref_margin_10_11": round(m_last, 6)})
                    if ov_d < 10:
                        flips_dec.append({"layer": fi, "overlap": ov_d, "ref_margin_10_11": round(m_last, 6)})

                    r_all = ref["routing_all"][fi]  # [256, 10]
                    p_all_l, d_all_l = 0, 0
                    for t_i in range(len(tids)):
                        rs = set(r_all[t_i].tolist())
                        p_all_l += len(set(pre_rt[fi][t_i]) & rs)
                        d_all_l += len(set(dec_rt[fi][t_i]) & rs)
                    pre_all_ov += p_all_l
                    dec_all_ov += d_all_l
                    rt_summary.append({
                        "layer": fi,
                        "pre_last_ov": ov_p,
                        "dec_last_ov": ov_d,
                        "pre_256_ov_pct": round(100.0 * p_all_l / (len(tids) * 10), 2),
                        "dec_256_ov_pct": round(100.0 * d_all_l / (len(tids) * 10), 2),
                        "ref_margin_10_11": round(m_last, 6),
                    })

                tot_all = len(tids) * 280
                print(
                    f"  Routing last-pos: pre={pre_last_ov}/280 dec={dec_last_ov}/280 | "
                    f"All-256 mean: pre={100*pre_all_ov/tot_all:.2f}% dec={100*dec_all_ov/tot_all:.2f}%",
                    flush=True,
                )
                results["prompts"][pname] = {
                    "logits_pre_vs_ref": c_pr,
                    "logits_dec_vs_ref": c_dr,
                    "logits_pre_vs_dec": c_pd,
                    "error_ratio_pre_over_dec": round(ratio, 3),
                    "passed_criterion": passed,
                    "top5_ref": ref_lg.topk(5).indices.tolist(),
                    "top5_pre": pre_lg.topk(5).indices.tolist(),
                    "top5_dec": dec_lg.topk(5).indices.tolist(),
                    "routing_last_pre": f"{pre_last_ov}/280",
                    "routing_last_dec": f"{dec_last_ov}/280",
                    "routing_all256_pre_pct": round(100.0 * pre_all_ov / tot_all, 3),
                    "routing_all256_dec_pct": round(100.0 * dec_all_ov / tot_all, 3),
                    "flips_pre_last": flips_pre,
                    "flips_dec_last": flips_dec,
                    "blocks": blk_rows,
                    "per_layer_routing": rt_summary,
                }
        finally:
            runner.close()
            model.deallocate()

    results["all_passed"] = all(v["passed_criterion"] for v in results["prompts"].values())
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {OUT_PATH} | all_passed={results['all_passed']} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
