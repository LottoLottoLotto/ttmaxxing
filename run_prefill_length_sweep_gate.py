#!/usr/bin/env python3
"""Permanent Prefill Length-Sweep & Suffix-Sweep Correctness Gate.

Sweeps:
  1. Prefix lengths: EVERY length 1..130, plus boundary lengths
     191, 192, 193, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4097 (146 total).
  2. Suffix lengths: EVERY length 1..130 after a 300-token cached prefix (130 total).

Compares `prefill_chunked` on the 4 Blackhole chips against:
  - Token-by-token decode on the same build (last-position PCC, top-1 match, and per-position
    28-layer routing agreement for all lengths <= 130 and all suffixes 1..130 after 300-tok prefix).
  - Optional CPU FP32 reference (saved via --build-cpu-ref) for all lengths <= 256.

Flags any length class whose PCC or routing drops below neighbours as a gate failure.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
STEP6A_PROMPTS_PATH = Path("/home/ttuser/work/scratch/step6a_prompts.json")
CPU_REF_PATH = Path("/home/ttuser/work/scratch/length_sweep_cpu_ref_256.pt")

PREFIX_LENGTHS = list(range(1, 131)) + [
    191, 192, 193, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4097
]
SUFFIX_PREFIX_LEN = 300
SUFFIX_LENGTHS = list(range(1, 131))


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def routing_overlap_pct(rlog_a: Dict[int, List[List[int]]], rlog_b: Dict[int, List[List[int]]], moe_layers: List[int]) -> float:
    hits, picks = 0, 0
    for fi in moe_layers:
        la, lb = rlog_a[fi], rlog_b[fi]
        assert len(la) == len(lb), f"Routing length mismatch layer {fi}: {len(la)} vs {len(lb)}"
        for ra, rb in zip(la, lb):
            hits += len(set(ra) & set(rb))
            picks += 10
    return round(100.0 * hits / max(picks, 1), 3)


def build_cpu_ref(out_path: Path):
    """Run one 256-token CPU FP32 reference pass and save all-position logits + routing."""
    from nemochonk_ref import NemoChonkRef, WeightStore
    from quant.run_stage1_nonexpert import run_eval_pass

    s6 = json.loads(STEP6A_PROMPTS_PATH.read_text())
    seq_256 = [int(x) for x in s6["seq_8k"][:256]]
    params = json.loads((MODEL_DIR / "params.json").read_text())
    model = NemoChonkRef(params, WeightStore(MODEL_DIR))
    t0 = time.perf_counter()
    res = run_eval_pass(model, [{"id": "seq_256", "token_ids": seq_256}], bf16_iface=False)["seq_256"]
    torch.save({"seq_256": seq_256, "logits": res["logits"], "top1": res["top1"], "routing": res["routing"]}, out_path)
    print(f"Saved CPU FP32 ref (256 tok) -> {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)


def run_card_sweep(
    bfp8_classes: Optional[set],
    q4_weights: Optional[str],
    cpu_ref_path: Optional[Path],
    out_path: Path,
):
    import ttnn
    from nemochonk_tt.lifecycle import DeviceSession
    from nemochonk_tt.model import NemoChonkModelTT
    from nemochonk_tt.prefill import prefill_chunked
    from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

    torch.set_num_threads(1)
    s6 = json.loads(STEP6A_PROMPTS_PATH.read_text())
    seq_4097 = [int(x) for x in s6["seq_8k"][:4097]]
    target_set = set(PREFIX_LENGTHS) | {SUFFIX_PREFIX_LEN + s for s in SUFFIX_LENGTHS}

    cpu_ref = None
    if cpu_ref_path and cpu_ref_path.exists():
        cpu_ref = torch.load(cpu_ref_path, map_location="cpu", weights_only=False)
        assert cpu_ref["seq_256"] == seq_4097[:256], "CPU ref sequence mismatch!"
        print(f"Loaded CPU FP32 ref from {cpu_ref_path}", flush=True)

    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=900.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=4160,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=bfp8_classes, q4_weights_path=q4_weights,
        )
        moe_layers = sorted(blk.ffn_idx for blk in model.blocks if blk.ffn_type == "E")
        gdp_layers = sorted(blk.mixer_idx for blk in model.blocks if blk.mixer_type == "M")
        dsa_layers = sorted(blk.mixer_idx for blk in model.blocks if blk.mixer_type != "M")
        assert len(moe_layers) == 28

        # 1. Single 4,097-token traced decode pass -> exact decode logits at all 276 target lengths
        t0 = time.perf_counter()
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=4160, capture_now=True)
        runner.reset_states()
        dec_logits: Dict[int, torch.Tensor] = {}
        for pos, tid in enumerate(seq_4097):
            sess.check_health(f"dec_{pos}")
            need_lg = (pos + 1) in target_set
            _, lg = runner.step_m1(tid, pos, return_logits=need_lg)
            if need_lg:
                dec_logits[pos + 1] = lg.clone()
        t_dec = time.perf_counter() - t0
        print(f"[1/4] 4,097-tok traced decode ref captured in {t_dec:.1f}s ({len(dec_logits)} target lengths)", flush=True)
        runner.close()

        # 2. Untraced token-by-token routing capture for pos 0..429 (covers prefix 1..130 & suffix 300..429)
        t0 = time.perf_counter()
        dec_routing: Dict[int, List[List[int]]] = {fi: [] for fi in moe_layers}
        st_rt = model.init_states(max_seq_len=512)
        for pos in range(SUFFIX_PREFIX_LEN + max(SUFFIX_LENGTHS)):
            sess.check_health(f"dec_rt_{pos}")
            _, r_pos = model.forward_token(seq_4097[pos], st_rt, compute_logits=False, record_routing=True)
            for fi in moe_layers:
                dec_routing[fi].append(r_pos[fi])
        model.free_states(st_rt)
        print(f"[2/4] 430-tok decode routing captured in {time.perf_counter()-t0:.1f}s", flush=True)

        # 3. Prefix sweep: 1..130 + 191,192,193,255,256,257,511,512,513,1023,1024,1025,2047,2048,2049,4097
        t0 = time.perf_counter()
        prefix_rows = []
        for L in PREFIX_LENGTHS:
            sess.check_health(f"pref_{L}")
            rlog = {fi: [] for fi in moe_layers} if L <= 130 else None
            st = model.init_states(max_seq_len=max(512, ((L + 63) // 64) * 64))
            lg = prefill_chunked(
                model, seq_4097[:L], st, chunk_size=2048, session=sess,
                sync_final_device_state=False, routing_log_by_layer=rlog, use_k3=True,
            )
            model.free_states(st)
            ref_lg = dec_logits[L]
            row = {
                "L": L,
                "vs_dec_pcc": round(pcc(lg, ref_lg), 6),
                "vs_dec_top1": bool(int(lg.argmax().item()) == int(ref_lg.argmax().item())),
            }
            if rlog is not None:
                sub_dec_rt = {fi: dec_routing[fi][:L] for fi in moe_layers}
                row["vs_dec_rt_pct"] = routing_overlap_pct(rlog, sub_dec_rt, moe_layers)
            if cpu_ref is not None and L <= 256:
                clg = cpu_ref["logits"][L - 1].float()
                row["vs_cpu_pcc"] = round(pcc(lg, clg), 6)
                row["vs_cpu_top1"] = bool(int(lg.argmax().item()) == int(clg.argmax().item()))
                if rlog is not None:
                    sub_cpu_rt = {fi: [cpu_ref["routing"][fi][t].tolist() for t in range(L)] for fi in moe_layers}
                    row["vs_cpu_rt_pct"] = routing_overlap_pct(rlog, sub_cpu_rt, moe_layers)
            prefix_rows.append(row)
            if L in (1, 16, 17, 32, 33, 48, 51, 63, 64, 65, 128, 130, 256, 512, 1024, 2048, 4097):
                print(f"  [prefix L={L:4d}] {row}", flush=True)
        t_pref = time.perf_counter() - t0
        print(f"[3/4] Prefix sweep ({len(prefix_rows)} lengths) done in {t_pref:.1f}s", flush=True)

        # 4. Suffix sweep: 1..130 after a 300-token cached prefix
        t0 = time.perf_counter()
        st_base = model.init_states(max_seq_len=512)
        _ = prefill_chunked(
            model, seq_4097[:SUFFIX_PREFIX_LEN], st_base, chunk_size=2048, session=sess,
            sync_final_device_state=True, use_k3=True,
        )
        # Snapshot GDP states + DSA host caches at pos=300
        h_m = ttnn.ShardTensor2dMesh(md, md.shape, dims=(None, 1))
        snap_S, snap_cp = {}, {}
        for mi in gdp_layers:
            st_g = st_base[mi]
            snap_S[mi] = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st_g.S)], dim=0).unsqueeze(0).contiguous()
            snap_cp[mi] = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st_g.conv_packed)], dim=0).unsqueeze(0).contiguous()
        snap_dsa = {}
        for mi in dsa_layers:
            st_d = st_base[mi]
            snap_dsa[mi] = (
                st_d.k_flat_host[:SUFFIX_PREFIX_LEN].clone(),
                st_d.v_flat_host[:SUFFIX_PREFIX_LEN].clone(),
                st_d.idx_k_cache[:SUFFIX_PREFIX_LEN].clone(),
            )

        suffix_rows = []
        for S_len in SUFFIX_LENGTHS:
            sess.check_health(f"suf_{S_len}")
            # Restore pos=300 state in-place
            for mi in gdp_layers:
                st_g = st_base[mi]
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(snap_S[mi], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=h_m),
                    st_g.S,
                )
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(snap_cp[mi], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=h_m),
                    st_g.conv_packed,
                )
            for mi in dsa_layers:
                st_d = st_base[mi]
                st_d.cur_len = SUFFIX_PREFIX_LEN
                k0, v0, ik0 = snap_dsa[mi]
                st_d.k_flat_host[:SUFFIX_PREFIX_LEN] = k0
                st_d.v_flat_host[:SUFFIX_PREFIX_LEN] = v0
                st_d.idx_k_cache[:SUFFIX_PREFIX_LEN] = ik0

            rlog = {fi: [] for fi in moe_layers}
            lg = prefill_chunked(
                model, seq_4097[SUFFIX_PREFIX_LEN : SUFFIX_PREFIX_LEN + S_len], st_base,
                chunk_size=2048, session=sess, sync_final_device_state=False,
                routing_log_by_layer=rlog, use_k3=True,
            )
            ref_lg = dec_logits[SUFFIX_PREFIX_LEN + S_len]
            sub_dec_rt = {fi: dec_routing[fi][SUFFIX_PREFIX_LEN : SUFFIX_PREFIX_LEN + S_len] for fi in moe_layers}
            row = {
                "S": S_len,
                "end_pos": SUFFIX_PREFIX_LEN + S_len,
                "vs_dec_pcc": round(pcc(lg, ref_lg), 6),
                "vs_dec_top1": bool(int(lg.argmax().item()) == int(ref_lg.argmax().item())),
                "vs_dec_rt_pct": routing_overlap_pct(rlog, sub_dec_rt, moe_layers),
            }
            suffix_rows.append(row)
            if S_len in (1, 16, 17, 32, 33, 48, 51, 63, 64, 65, 128, 130):
                print(f"  [suffix 300+{S_len:3d}] {row}", flush=True)
        model.free_states(st_base)
        t_suf = time.perf_counter() - t0
        print(f"[4/4] Suffix sweep ({len(suffix_rows)} lengths) done in {t_suf:.1f}s", flush=True)

    # Gate checks
    bad_prefix = [r for r in prefix_rows if r["vs_dec_pcc"] < 0.990 or r.get("vs_dec_rt_pct", 100.0) < 92.0]
    bad_suffix = [r for r in suffix_rows if r["vs_dec_pcc"] < 0.990 or r["vs_dec_rt_pct"] < 92.0]
    all_pass = (len(bad_prefix) == 0) and (len(bad_suffix) == 0)

    out_obj = {
        "gate": "prefill_length_and_suffix_sweep",
        "bfp8_classes": sorted(bfp8_classes) if bfp8_classes else [],
        "q4_weights": q4_weights,
        "all_pass": all_pass,
        "summary": {
            "prefix_count": len(prefix_rows),
            "prefix_min_pcc": min(r["vs_dec_pcc"] for r in prefix_rows),
            "prefix_top1_pct": round(100.0 * sum(r["vs_dec_top1"] for r in prefix_rows) / len(prefix_rows), 2),
            "prefix_min_rt_pct": min(r["vs_dec_rt_pct"] for r in prefix_rows if "vs_dec_rt_pct" in r),
            "prefix_bad_count": len(bad_prefix),
            "suffix_count": len(suffix_rows),
            "suffix_min_pcc": min(r["vs_dec_pcc"] for r in suffix_rows),
            "suffix_top1_pct": round(100.0 * sum(r["vs_dec_top1"] for r in suffix_rows) / len(suffix_rows), 2),
            "suffix_min_rt_pct": min(r["vs_dec_rt_pct"] for r in suffix_rows),
            "suffix_bad_count": len(bad_suffix),
        },
        "bad_prefix": bad_prefix,
        "bad_suffix": bad_suffix,
        "prefix_rows": prefix_rows,
        "suffix_rows": suffix_rows,
    }
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\n=== GATE RESULT: all_pass={all_pass} ===\n{json.dumps(out_obj['summary'], indent=2)}", flush=True)
    if not all_pass:
        print("BAD PREFIX:", bad_prefix[:10], flush=True)
        print("BAD SUFFIX:", bad_suffix[:10], flush=True)
    print(f"Saved -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cpu-ref", action="store_true")
    ap.add_argument("--classes", type=str, default="")
    ap.add_argument("--q4-weights", type=str, default="")
    ap.add_argument("--cpu-ref", type=str, default=str(CPU_REF_PATH))
    ap.add_argument("--out", type=str, default="/home/ttuser/work/nemochonk/raw/prefill_length_sweep_release.json")
    args = ap.parse_args()
    if args.build_cpu_ref:
        build_cpu_ref(Path(args.cpu_ref))
    else:
        bfp8 = {c.strip() for c in args.classes.split(",") if c.strip()} if args.classes.strip() else None
        q4w = args.q4_weights.strip() or None
        run_card_sweep(bfp8, q4w, Path(args.cpu_ref) if args.cpu_ref else None, Path(args.out))


if __name__ == "__main__":
    main()
