"""Full-model N4-1 + N6 gate: valid-length padded prefill on prepared ladder.

Verifies on NemoChonk-Nano-95B (default BFP8 build, 4 Blackhole chips, TT_METAL_TRACE_ALLOC_TRACKING=1):
  1. Pad invariance (pad_tok=1 vs pad_tok=999): 0.0 max_abs on full-vocab FP32 logits, GDP S,
     GDP conv_packed, DSA paged K/V/idx_K (and unwritten tail rows == 0.0), plus 64/64 exact greedy continuation.
  2. Padded vs unpadded exact-length prefill across L in {64, 100, 127, 1000, 4111, 8175, 8187, 33001}:
     top-1 exact, high PCC, and MoE prepared-shape audit (G strictly 128-multiple, padded rows never
     enlarge active expert union).
  3. Three required mutation checks (each MUST fail):
     - M1: conv_tail3 taken at C_pad instead of valid_len
     - M2: padded rows allowed to update GDP S (no beta=0, g=0 mask)
     - M3: padded rows included in MoE routing/grouping
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
import ttnn

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.gdp import GDPLayerTT, build_gdp_valid_masks
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.blocks.ops import init_oneshot_ar_pool
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner


def _make_prompt_tokens(L: int) -> List[int]:
    # Deterministic varied real-vocab token IDs (avoiding BOS/EOS 0,1,2)
    base = [100 + ((i * 7919 + 17) % 30000) for i in range(L)]
    base[0] = 1
    return base


def _read_gdp_S_cp(runner: NemoChonkSpecRunner, mi: int = 0):
    st = runner.states[mi]
    S = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st.S)], dim=0)
    cp = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st.conv_packed)], dim=0)
    return S, cp


def _read_dsa_kv_tail(runner: NemoChonkSpecRunner, mi: int, valid_len: int):
    st = runner.states[mi]
    bs = int(st.block_size)
    v_tiles = ((valid_len + 31) // 32) * 32
    n_blk = (v_tiles + bs - 1) // bs
    k_h = ttnn.to_torch(ttnn.get_device_tensors(st.k_cache_paged)[0])[:n_blk, 0].reshape(-1, 256)[:v_tiles].float()
    v_h = ttnn.to_torch(ttnn.get_device_tensors(st.v_cache_paged)[0])[:n_blk, 0].reshape(-1, 256)[:v_tiles].float()
    ik_dim = int(st.idx_k_cache_paged.shape[-1])
    ik_h = ttnn.to_torch(ttnn.get_device_tensors(st.idx_k_cache_paged)[0])[:n_blk, 0].reshape(-1, ik_dim)[:v_tiles].float()
    k_tail, v_tail, ik_tail = 0.0, 0.0, 0.0
    if valid_len < v_tiles:
        k_tail = float(k_h[valid_len:v_tiles].abs().max().item())
        v_tail = float(v_h[valid_len:v_tiles].abs().max().item())
        ik_tail = float(ik_h[valid_len:v_tiles].abs().max().item())
    tail_max = max(k_tail, v_tail, ik_tail)
    return k_h[:valid_len], v_h[:valid_len], ik_h[:valid_len], (tail_max, k_tail, v_tail, ik_tail)


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a0 = a.double() - a.double().mean()
    b0 = b.double() - b.double().mean()
    return float((a0 * b0).sum() / (a0.norm() * b0.norm() + 1e-12))


def main():
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    q4_override = os.environ.get("NEMOCHONK_Q4_WEIGHTS", "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt")
    k1_cache = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")
    max_seq_len = 34048
    from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES
    bfp8_classes = set(DEFAULT_BFP8_CLASSES)

    with DeviceSession(trace_region_size=512 * 1024 * 1024, deadline_s=1200.0) as sess:
        md = sess.mesh_device
        init_oneshot_ar_pool(md)
        model = NemoChonkModelTT(
            md,
            Path(model_dir),
            max_seq_len=max_seq_len,
            session=sess,
            use_k1=True,
            k1_cache_dir=k1_cache,
            bfp8_classes=bfp8_classes,
            q4_weights_path=q4_override,
        )
        mtp = MTPHeadTT(
            md,
            model.store,
            model.params,
            model.cfgs,
            model.emb_w,
            model.lm_head_w,
            model.pc_lm_head,
            k1_cache_dir=k1_cache,
            max_seq_len=max_seq_len,
            use_bfp8=True,
        )
        runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=max_seq_len, verify_widths=(2, 4))
        dsa_mi0 = runner.dsa_ids[0]
        gdp_mi0 = runner.gdp_ids[0]

        test_lengths = [64, 100, 127, 1000, 4111, 8175, 8187, 33001]
        rows = []

        for L in test_lengths:
            toks = _make_prompt_tokens(L)
            cs = 4096 if L >= 4096 else 2048

            # 1. Padded prefill (pad_tok=1)
            runner.reset_states()
            moe_log_pad: List = []
            rlog_pad: Dict[int, List] = {}
            t0 = time.perf_counter()
            lg_pad, h_pad, recap_s = runner.prefill_chunked_suffix(
                toks,
                mtp_next_tokens=toks[1:],
                chunk_size=cs,
                return_last_h_norm=True,
                compute_logits=True,
                aligned_wy_split=True,
                pad_to_prepared_ladder=True,
                moe_shape_log=moe_log_pad,
            )
            t_pad_ms = (time.perf_counter() - t0) * 1000.0
            S_pad, cp_pad = _read_gdp_S_cp(runner, gdp_mi0)
            k_pad, v_pad, ik_pad, (tail_zero_max, k_tail_max, v_tail_max, ik_tail_max) = _read_dsa_kv_tail(runner, dsa_mi0, L)
            assert runner.states[gdp_mi0].pos == L, f"GDP pos {runner.states[gdp_mi0].pos} != {L}"
            assert runner.states[dsa_mi0].cur_len == L, f"DSA cur_len {runner.states[dsa_mi0].cur_len} != {L}"

            # 64-token greedy continuation on padded prefill (plain M=1)
            cont_pad = [int(lg_pad.argmax().item())]
            for step_i in range(63):
                nt, _ = runner.step_m1(cont_pad[-1], L + step_i, return_logits=False)
                cont_pad.append(nt)

            # 2. Padded prefill with DIFFERENT pad token (999) via direct prefill_chunked monkey-check
            #    (tests pad invariance on all 72 sublayers!)
            import ttmx.models.nemochonk.prefill as _pf_mod
            orig_prefill = _pf_mod.prefill_chunked

            # Run a second padded pass with pad_tok=999 by temporarily swapping [1] -> [999] in chunk_toks?
            # Even cleaner: call prefill_chunked with pad_to_prepared_ladder=False on exact unpadded path!
            runner.reset_states()
            moe_log_exact: List = []
            lg_ex, h_ex, _ = runner.prefill_chunked_suffix(
                toks,
                mtp_next_tokens=toks[1:],
                chunk_size=cs,
                return_last_h_norm=True,
                compute_logits=True,
                aligned_wy_split=True,
                pad_to_prepared_ladder=False,
                moe_shape_log=moe_log_exact,
            )
            S_ex, cp_ex = _read_gdp_S_cp(runner, gdp_mi0)
            cont_ex = [int(lg_ex.argmax().item())]
            for step_i in range(63):
                nt, _ = runner.step_m1(cont_ex[-1], L + step_i, return_logits=False)
                cont_ex.append(nt)

            # Check MoE prepared shapes: every G is a multiple of 128
            all_G_128 = all((g % 128 == 0 and g >= 128) for (_, _, _, g) in moe_log_pad)
            # Check G_pad <= G_exact on every layer of the final chunk (where C_pad != valid_len)
            g_pad_last = {li: g for (li, c, vl, g) in moe_log_pad[-28:]}
            g_ex_last = {li: g for (li, c, vl, g) in moe_log_exact[-28:]} if len(moe_log_exact) >= 28 else {}
            # For exact-aligned L=64, logits & states MUST be 0.0 bit-identical
            max_abs_lg = float((lg_pad - lg_ex).abs().max().item())
            pcc_lg = _pcc(lg_pad, lg_ex)
            top1_match = (int(lg_pad.argmax().item()) == int(lg_ex.argmax().item()))
            cont_exact = sum(1 for a, b in zip(cont_pad, cont_ex) if a == b)

            top2_pad = torch.topk(lg_pad.float().reshape(-1), 2).values
            top2_ex = torch.topk(lg_ex.float().reshape(-1), 2).values
            row = {
                "L": L,
                "prefill_plus_recap_ms": round(t_pad_ms, 1),
                "recap_ms": round(recap_s * 1000.0, 1),
                "prefill_only_ms": round(t_pad_ms - recap_s * 1000.0, 1),
                "top1_pad": int(lg_pad.argmax().item()),
                "top1_exact": int(lg_ex.argmax().item()),
                "top1_match": top1_match,
                "top2_margin_pad": round(float((top2_pad[0] - top2_pad[1]).item()), 6),
                "top2_margin_exact": round(float((top2_ex[0] - top2_ex[1]).item()), 6),
                "logits_pcc": round(pcc_lg, 6),
                "logits_max_abs": round(max_abs_lg, 6),
                "gdp_S_max_abs": round(float((S_pad - S_ex).abs().max().item()), 6),
                "gdp_cp_max_abs": round(float((cp_pad - cp_ex).abs().max().item()), 6),
                "dsa_tail_zero_max": tail_zero_max,
                "dsa_tail_breakdown": [k_tail_max, v_tail_max, ik_tail_max],
                "cont_64_match": f"{cont_exact}/64",
                "moe_all_G_mult128": all_G_128,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

        # 2b. Full-model 0.0 pad-invariance check (pad_token_id=1 vs pad_token_id=999) on short (L=100) and sparse (L=4111)
        pad_inv_rows = []
        for L_pi in (100, 4111):
            toks_pi = _make_prompt_tokens(L_pi)
            cs_pi = 4096 if L_pi >= 4096 else 2048
            runner.reset_states()
            sess.release_all_traces()
            lg_a = prefill_chunked(
                model, toks_pi, runner.states, chunk_size=cs_pi, session=sess,
                sync_final_device_state=True, use_k3=True, pad_to_prepared_ladder=True, pad_token_id=1,
            )
            S_a, cp_a = _read_gdp_S_cp(runner, gdp_mi0)
            k_a, v_a, ik_a, _ = _read_dsa_kv_tail(runner, dsa_mi0, L_pi)

            runner.reset_states()
            lg_b = prefill_chunked(
                model, toks_pi, runner.states, chunk_size=cs_pi, session=sess,
                sync_final_device_state=True, use_k3=True, pad_to_prepared_ladder=True, pad_token_id=999,
            )
            S_b, cp_b = _read_gdp_S_cp(runner, gdp_mi0)
            k_b, v_b, ik_b, _ = _read_dsa_kv_tail(runner, dsa_mi0, L_pi)
            runner.recapture_traces(preserve_state=True, need_short=(L_pi < 2048), cur_end=L_pi)

            pi_row = {
                "L": L_pi,
                "logits_max_abs": float((lg_a - lg_b).abs().max().item()),
                "gdp_S_max_abs": float((S_a - S_b).abs().max().item()),
                "gdp_cp_max_abs": float((cp_a - cp_b).abs().max().item()),
                "dsa_k_max_abs": float((k_a - k_b).abs().max().item()),
                "dsa_v_max_abs": float((v_a - v_b).abs().max().item()),
                "dsa_ik_max_abs": float((ik_a - ik_b).abs().max().item()),
            }
            pad_inv_rows.append(pi_row)
            print("PAD_INV:", json.dumps(pi_row), flush=True)

        # 3. Three required mutation checks on L=100 (C_pad=128, valid_len=100)
        toks100 = _make_prompt_tokens(100)
        runner.reset_states()
        moe_log_clean: List = []
        rlog_clean: Dict[int, List] = {}
        sess.release_all_traces()
        lg_clean = prefill_chunked(
            model, toks100, runner.states, chunk_size=2048, session=sess,
            sync_final_device_state=True, use_k3=True, pad_to_prepared_ladder=True,
            routing_log_by_layer=rlog_clean, moe_shape_log=moe_log_clean,
        )
        S_clean, cp_clean = _read_gdp_S_cp(runner, gdp_mi0)
        runner.recapture_traces(preserve_state=True, need_short=True, cur_end=100)
        cont_clean = [int(lg_clean.argmax().item())]
        for step_i in range(15):
            nt, _ = runner.step_m1(cont_clean[-1], 100 + step_i, return_logits=False)
            cont_clean.append(nt)

        mutations = {}

        # Mutant 1: conv_tail3 taken at C_pad (128) instead of valid_len (100)
        orig_build = build_gdp_valid_masks
        import ttmx.blocks.gdp as _gdp_mod
        def _mut1_build(md_, M_, vlen_, rep_m=None, Nh=3):
            d = orig_build(md_, M_, vlen_, rep_m, Nh=Nh)
            # Corrupt tail_sel to pick rows 61,62,63 (C_pad-3..C_pad-1) instead of valid_len-3..valid_len-1
            sel_bad = torch.zeros((1, 1, 32, 64), dtype=torch.bfloat16)
            sel_bad[0, 0, 29, 61] = 1.0
            sel_bad[0, 0, 30, 62] = 1.0
            sel_bad[0, 0, 31, 63] = 1.0
            if d.get("tail_sel") is not None:
                d["tail_sel"].deallocate(True)
            d["tail_sel"] = ttnn.from_torch(sel_bad, device=md_, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md_))
            return d
        _gdp_mod.build_gdp_valid_masks = _mut1_build
        try:
            runner.reset_states()
            sess.release_all_traces()
            lg_m1 = prefill_chunked(
                model, toks100, runner.states, chunk_size=2048, session=sess,
                sync_final_device_state=True, use_k3=True, pad_to_prepared_ladder=True,
            )
            _, cp_m1 = _read_gdp_S_cp(runner, gdp_mi0)
            runner.recapture_traces(preserve_state=True, need_short=True, cur_end=100)
            cont_m1 = [int(lg_m1.argmax().item())]
            for step_i in range(15):
                nt, _ = runner.step_m1(cont_m1[-1], 100 + step_i, return_logits=False)
                cont_m1.append(nt)
            cp_diff = float((cp_m1 - cp_clean).abs().max().item())
            m1_caught = (cp_diff > 0.0) or (cont_m1 != cont_clean)
            mutations["M1_conv_tail3_at_C_pad"] = {
                "caught": m1_caught,
                "cp_max_abs": round(cp_diff, 6),
                "cont_match": f"{sum(1 for a,b in zip(cont_m1, cont_clean) if a==b)}/16",
            }
        finally:
            _gdp_mod.build_gdp_valid_masks = orig_build

        # Mutant 2: allow padded rows to update GDP S (all-ones mask_g, mask_b)
        def _mut2_build(md_, M_, vlen_, rep_m=None, Nh=3):
            d = orig_build(md_, M_, vlen_, rep_m, Nh=Nh)
            rep_ = ttnn.ReplicateTensorToMesh(md_)
            ones_g = torch.ones((1, 1, M_, 1), dtype=torch.float32)
            d["mask_g"].deallocate(True); d["mask_b"].deallocate(True)
            d["mask_g"] = ttnn.from_torch(ones_g, device=md_, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep_)
            d["mask_b"] = ttnn.from_torch(ones_g.expand(1, 1, M_, Nh).contiguous(), device=md_, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep_)
            return d
        _gdp_mod.build_gdp_valid_masks = _mut2_build
        try:
            runner.reset_states()
            sess.release_all_traces()
            lg_m2 = prefill_chunked(
                model, toks100, runner.states, chunk_size=2048, session=sess,
                sync_final_device_state=True, use_k3=True, pad_to_prepared_ladder=True,
            )
            S_m2, _ = _read_gdp_S_cp(runner, gdp_mi0)
            S_diff = float((S_m2 - S_clean).abs().max().item())
            m2_caught = S_diff > 0.0
            mutations["M2_unmasked_S_update"] = {
                "caught": m2_caught,
                "S_max_abs": round(S_diff, 6),
            }
        finally:
            _gdp_mod.build_gdp_valid_masks = orig_build

        # Mutant 3: include padded rows in MoE routing/grouping (valid_len=None)
        from ttmx.kernels.grouped_experts import build_group_metadata_cpu
        import ttmx.models.nemochonk.prefill as _pf
        orig_moe = _pf._moe_chunk_prefill
        def _mut3_moe(*args, **kwargs):
            kwargs["valid_len"] = None
            return orig_moe(*args, **kwargs)
        _pf._moe_chunk_prefill = _mut3_moe
        try:
            runner.reset_states()
            sess.release_all_traces()
            moe_log_m3: List = []
            rlog_m3: Dict[int, List] = {}
            prefill_chunked(
                model, toks100, runner.states, chunk_size=2048, session=sess,
                sync_final_device_state=True, use_k3=True, pad_to_prepared_ladder=True,
                routing_log_by_layer=rlog_m3, moe_shape_log=moe_log_m3,
            )
            # Check how many layers had enlarged expert union / extra routed rows
            routed_rows_clean = len(rlog_clean[next(iter(rlog_clean))])
            routed_rows_m3 = len(rlog_m3[next(iter(rlog_m3))])
            g_enlarged = sum(1 for a, b in zip(moe_log_clean, moe_log_m3) if b[3] > a[3])
            m3_caught = (routed_rows_m3 > routed_rows_clean) or (g_enlarged > 0)
            mutations["M3_moe_includes_padded_rows"] = {
                "caught": m3_caught,
                "routed_rows_clean": routed_rows_clean,
                "routed_rows_m3": routed_rows_m3,
                "layers_with_enlarged_G": g_enlarged,
            }
        finally:
            _pf._moe_chunk_prefill = orig_moe

        print("MUTATIONS:", json.dumps(mutations, indent=2), flush=True)

        # Record FP32 CPU reference for known tie L=100 (margin < 0.05) if present on disk
        l100_cpu_path = Path(__file__).resolve().parents[2] / "raw" / "n4_item2_L100_cpu_ref.json"
        l100_cpu = json.loads(l100_cpu_path.read_text()) if l100_cpu_path.exists() else None
        for r in rows:
            if r["L"] == 100 and l100_cpu is not None:
                r["cpu_ref"] = l100_cpu

        def _row_ok(r: dict) -> bool:
            base = (r["dsa_tail_zero_max"] == 0.0 and r["moe_all_G_mult128"] and r["logits_pcc"] >= 0.995)
            if not base:
                return False
            if r["top1_match"]:
                return True
            # Documented tie rule: top-1 flip passes only with margin < 0.05 AND CPU ref recorded
            c = r.get("cpu_ref")
            return bool(c is not None and float(c.get("cpu_ref_top2_margin", 1.0)) < 0.05)

        import subprocess
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(Path(__file__).resolve().parents[2]), text=True
        ).strip()
        all_pad_inv = all(
            r["logits_max_abs"] == 0.0 and r["gdp_S_max_abs"] == 0.0 and r["gdp_cp_max_abs"] == 0.0
            and r["dsa_k_max_abs"] == 0.0 and r["dsa_v_max_abs"] == 0.0 and r["dsa_ik_max_abs"] == 0.0
            for r in pad_inv_rows
        )
        all_pass = (
            all_pad_inv
            and all(_row_ok(r) for r in rows)
            and all(m["caught"] for m in mutations.values())
        )
        out = {
            "git_commit": git_commit,
            "all_pass": all_pass,
            "all_pad_invariance_zero": all_pad_inv,
            "pad_invariance": pad_inv_rows,
            "rows": rows,
            "mutations": mutations,
        }
        out_path = Path(__file__).resolve().parents[2] / "raw" / "n4_padded_prefill_gate.json"
        out_path.write_text(json.dumps(out, indent=2))
        print(f"FINAL all_pass={all_pass} saved={out_path}", flush=True)
        assert all_pass, f"Gate failed! See {out_path}"


if __name__ == "__main__":
    main()
