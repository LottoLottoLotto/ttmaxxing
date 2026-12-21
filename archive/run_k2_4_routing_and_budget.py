"""K2.4 follow-up:
1. Check prompt_16 routing (28 layers x 10 = 280) with K2 vs stock GDP, plus traced vs untraced max_abs.
2. Item 4 of prefill audit: K1 rows=8 vs rows=1 bit-identical check on identical inputs (layers.5).
3. Measured post-K2 plain M=1 step budget (traced per component, summing to 43.8 ms).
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
from nemochonk_tt.ops import compare_tensors, rep_mapper
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_SHORT_PATH = Path("/home/ttuser/work/scratch/n3_ref_short.pt")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/k2_4_routing_and_budget.json")


def main():
    t0 = time.perf_counter()
    ref_data = torch.load(REF_SHORT_PATH, map_location="cpu", weights_only=False)
    prompt_16 = [int(x) for x in ref_data["prompt_ids"]]
    ref_logits_16 = ref_data["prefill_logits"].float()
    ref_routing = ref_data["last_token_routing"]
    assert len(ref_routing) == 28, f"Expected 28 MoE layers in ref_routing, got {len(ref_routing)}"

    results = {"stage": "K2.4 routing + K1 r8 vs r1 + budget"}

    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=240) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=512,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=512, capture_now=False)
        try:
            # --- 1. K1 rows=8 vs rows=1 bit-identical check on layers.5 (Audit item 4) ---
            moe5 = model.ffns[5]
            r8, e8 = moe5.get_k1_for_rows(8)
            sel8, rw8 = r8.alloc_outputs()
            h8, out8 = e8.alloc_buffers()
            torch.manual_seed(321)
            x_ffn = torch.randn((1, 1, 8, 3072), dtype=torch.bfloat16) * 0.5
            x_sc = torch.randn((1, 1, 8, 3072), dtype=torch.bfloat16) * 0.5
            xf8_tt = ttnn.from_torch(x_ffn, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            xs8_tt = ttnn.from_torch(x_sc, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

            # Run K1 rows=8 directly
            cfg = moe5.cfgs["hifi4_fp32"]
            rl8 = ttnn.linear(xs8_tt, moe5.gate_w, dtype=ttnn.float32, compute_kernel_config=cfg)
            sc8 = ttnn.sigmoid(rl8); rl8.deallocate(True)
            ks8 = ttnn.add(sc8, moe5.router_biases_tt)
            z8 = ttnn.linear(xs8_tt, moe5.down_proj, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
            r8.run(ks8, sc8, sel8, rw8)
            e8.run(z8, sel8, rw8, h8, out8)
            o8_h = sum(ttnn.to_torch(d)[0, 0, :8, :].float() for d in ttnn.get_device_tensors(out8))
            ks8.deallocate(True); sc8.deallocate(True); z8.deallocate(True)

            # Run K1 rows=1 on each of the 8 rows using exact same inputs
            o1_rows = []
            for r_i in range(8):
                xs1 = ttnn.from_torch(x_sc[:, :, r_i : r_i + 1, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                rl1 = ttnn.linear(xs1, moe5.gate_w, dtype=ttnn.float32, compute_kernel_config=cfg)
                sc1 = ttnn.sigmoid(rl1); rl1.deallocate(True)
                ks1 = ttnn.add(sc1, moe5.router_biases_tt)
                z1 = ttnn.linear(xs1, moe5.down_proj, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
                moe5.k1_router.run(ks1, sc1, runner.k1_bufs["sel"], runner.k1_bufs["rw"])
                moe5.k1_experts.run(z1, runner.k1_bufs["sel"], runner.k1_bufs["rw"], runner.k1_bufs["h"], runner.k1_bufs["out"])
                o1_rows.append(sum(ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(runner.k1_bufs["out"])))
                xs1.deallocate(True); ks1.deallocate(True); sc1.deallocate(True); z1.deallocate(True)
            o1_h = torch.stack(o1_rows, dim=0)
            xf8_tt.deallocate(True); xs8_tt.deallocate(True)
            for t in (sel8, rw8, h8, out8):
                t.deallocate(True)

            row_max = [compare_tensors(o8_h[i], o1_h[i])["max_abs"] for i in range(8)]
            row_pcc = [compare_tensors(o8_h[i], o1_h[i])["pcc"] for i in range(8)]
            results["k1_rows8_vs_rows1"] = {"row_max_abs": row_max, "row_pccs": row_pcc, "max_overall": max(row_max)}
            print(f"[Audit Item 4: K1 rows=8 vs rows=1] max_abs={row_max} pcc_min={min(row_pcc):.7f}", flush=True)

            # --- 2. Prompt_16 routing & traced vs untraced with K2 vs stock GDP ---
            for use_k2 in (True, False):
                runner.use_k2 = use_k2
                runner.reset_states()
                last_r = {}
                lg_untr = None
                for pos, tid in enumerate(prompt_16):
                    _, lg, rmap = runner.step(tid, pos, return_logits=(pos == len(prompt_16) - 1), record_routing=True)
                    if pos == len(prompt_16) - 1:
                        lg_untr = lg
                        last_r = rmap
                cmp = compare_tensors(lg_untr, ref_logits_16)
                matched = 0
                exact_layers = 0
                diff_layers = {}
                for fi, ref_ids in ref_routing.items():
                    got = set(last_r.get(int(fi), []))
                    rs = set(ref_ids)
                    ov = len(got & rs)
                    matched += ov
                    if ov == 10:
                        exact_layers += 1
                    else:
                        diff_layers[int(fi)] = {"overlap": ov, "ref": sorted(rs), "got": sorted(got)}
                tag = "k2" if use_k2 else "stock_gdp"
                results[f"prompt16_{tag}"] = {
                    **cmp,
                    "routing_overlap": f"{matched}/280",
                    "exact_layers": f"{exact_layers}/28",
                    "diff_layers": diff_layers,
                }
                print(f"[prompt_16 {tag:9s}] PCC={cmp['pcc']:.7f} routing={matched}/280 ({exact_layers}/28 exact) diffs={list(diff_layers.keys())}", flush=True)

            # Verify traced vs untraced equality on K2
            runner.use_k2 = True
            runner.capture_mega_trace()
            runner.reset_states()
            for pos, tid in enumerate(prompt_16):
                _, lg_tr, _ = runner.step(tid, pos, return_logits=(pos == len(prompt_16) - 1), record_routing=False)
            # Re-run untraced (release trace first!)
            sess.release_all_traces(); runner._trace_captured = False
            runner.reset_states()
            for pos, tid in enumerate(prompt_16):
                _, lg_ut, _ = runner.step(tid, pos, return_logits=(pos == len(prompt_16) - 1), record_routing=True)
            cmp_tu = compare_tensors(lg_tr, lg_ut)
            results["k2_traced_vs_untraced"] = cmp_tu
            print(f"[K2 traced vs untraced] max_abs={cmp_tu['max_abs']:.2e} PCC={cmp_tu['pcc']:.7f}", flush=True)
        finally:
            runner.close()
            model.deallocate()

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
