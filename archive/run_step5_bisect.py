"""40s full 40-block bisect of Gate 5.3 (256-tok prefill vs M=1 decode)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.ops import all_gather_tp, compare_tensors, exact_rmsnorm, rep_mapper, wide_read_tt, wide_write_tt
from nemochonk_tt.prefill import _dsa_chunk_prefill, _gdp_chunk_prefill, _moe_chunk_prefill
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
NEEDLE_PATH = Path("/home/ttuser/work/scratch/step5_needle.json")


def _t_row(t, row_idx: int) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])[0, 0, row_idx, :].float()


def main():
    needle_meta = json.loads(NEEDLE_PATH.read_text())
    p256 = [int(x) for x in needle_meta["token_ids"][:256]]

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=240) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=512,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=512, capture_now=False)
        try:
            # 1) Prefill C=256 capturing per-block mixer_out and ffn_out at pos=255
            runner.reset_states()
            for blk in model.blocks:
                if blk.mixer_type == "M":
                    runner.states[blk.mixer_idx]._host_S = None
            from nemochonk_tt.moe import ShortcutMoETT
            first_moe = next(m for m in model.ffns.values() if isinstance(m, ShortcutMoETT))
            r8, e8 = first_moe.get_k1_for_rows(8)
            sel_b, rw_b = r8.alloc_outputs()
            h_b, out_b = e8.alloc_buffers()
            k1_bufs = {"sel": sel_b, "rw": rw_b, "h": h_b, "out": out_b}

            C = 256
            ids_tt = ttnn.from_torch(torch.tensor([p256], dtype=torch.int32), device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
            emb_sh = ttnn.embedding(ids_tt, model.emb_w, layout=ttnn.TILE_LAYOUT); ids_tt.deallocate(True)
            emb_4d = ttnn.reshape(emb_sh, (1, 1, C, 768)); emb_sh.deallocate(True)
            emb_bf16 = all_gather_tp(emb_4d, dim=3)
            emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
            streams = [emb_fp32, ttnn.clone(emb_fp32), ttnn.clone(emb_fp32)]

            pre_mix = {}
            pre_ffn = {}
            pre_s0 = {}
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
                    mixer_out = _gdp_chunk_prefill(model.mixers[mi], attn_in, runner.states[mi], C, rep, write_device_state=False)
                else:
                    mixer_out = _dsa_chunk_prefill(model.mixers[mi], attn_in, runner.states[mi], C, rep, write_paged_kv=False)
                attn_in.deallocate(True)
                pre_mix[bi] = _t_row(mixer_out, 255)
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
                        ffn_out = _moe_chunk_prefill(model.ffns[fi], ffn_in, shortcut_in, C, rep, k1_prefill_bufs=k1_bufs)
                        shortcut_in.deallocate(True)
                    ffn_in.deallocate(True)
                    pre_ffn[bi] = _t_row(ffn_out, 255)
                    ws_f, rets_f = model.ffn_write_facs[fi]
                    streams = wide_write_tt(streams, ffn_out, ws_f, rets_f)
                    ffn_out.deallocate(True)
                pre_s0[bi] = _t_row(streams[0], 255)
            for s in streams:
                s.deallocate(True)
            for t in k1_bufs.values():
                t.deallocate(True)

            # 2) Run 255 traced steps (0..254), then release trace, then run untraced pos=255 capturing every block!
            runner.capture_mega_trace()
            runner.reset_states()
            for pos in range(255):
                runner.step(p256[pos], pos, return_logits=False)
            sess.release_all_traces()
            runner._trace_captured = False

            # Now run step 255 untraced using the exact same decode ops!
            pos = 255
            tid = p256[255]
            ids_tt = ttnn.from_torch(
                torch.tensor([[tid]], dtype=torch.int32),
                device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep),
                runner.pos_buf,
            )
            mask = torch.full(tuple(runner.mask_buf.shape), -1e9, dtype=torch.float32)
            mask[:, :, :, : pos + 1] = 0.0
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(mask, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
                runner.mask_buf,
            )

            emb_sh = ttnn.embedding(ids_tt, model.emb_w, layout=ttnn.TILE_LAYOUT); ids_tt.deallocate(True)
            emb_4d = ttnn.reshape(emb_sh, (1, 1, 1, 768)); emb_sh.deallocate(True)
            emb_bf16 = all_gather_tp(emb_4d, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
            emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
            streams = [emb_fp32, ttnn.clone(emb_fp32), ttnn.clone(emb_fp32)]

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
                    mixer_out = model.mixers[mi].forward_step_inplace(attn_in, runner.states[mi])
                else:
                    mixer_out = model.mixers[mi].forward_decode_inplace(attn_in, runner.states[mi], runner.pos_buf, runner.mask_buf)
                attn_in.deallocate(True)
                dm = _t_row(mixer_out, 0)
                c_mix = compare_tensors(pre_mix[bi], dm)
                ws, rets = model.attn_write_facs[mi]
                streams = wide_write_tt(streams, mixer_out, ws, rets)
                mixer_out.deallocate(True)

                c_ffn_str = "-"
                if blk.ffn_idx is not None:
                    fi = blk.ffn_idx
                    f_read = wide_read_tt(streams, model.ffn_read_facs[fi])
                    ffn_in = exact_rmsnorm(f_read, model.ffn_norm_w[fi], model.norm_eps, out_dtype=ttnn.bfloat16)
                    f_read.deallocate(True)
                    if blk.ffn_type == "-":
                        ffn_out = model.ffns[fi].forward(ffn_in)
                    else:
                        ffn_out = model.ffns[fi].forward_k1_inplace(ffn_in, shortcut_in, runner.k1_bufs)
                        shortcut_in.deallocate(True)
                    ffn_in.deallocate(True)
                    df = _t_row(ffn_out, 0)
                    c_ffn = compare_tensors(pre_ffn[bi], df)
                    c_ffn_str = f"{c_ffn['pcc']:.6f} (max={c_ffn['max_abs']:.4f})"
                    ws_f, rets_f = model.ffn_write_facs[fi]
                    streams = wide_write_tt(streams, ffn_out, ws_f, rets_f)
                    ffn_out.deallocate(True)
                ds0 = _t_row(streams[0], 0)
                c_s0 = compare_tensors(pre_s0[bi], ds0)
                print(
                    f"blk {bi:2d} ({blk.mixer_type}{blk.ffn_type or ' '}) "
                    f"mix_PCC={c_mix['pcc']:.6f} (max={c_mix['max_abs']:.4f}) | "
                    f"ffn_PCC={c_ffn_str:24s} | s0_PCC={c_s0['pcc']:.6f}",
                    flush=True,
                )
            for s in streams:
                s.deallocate(True)
            # Also check prefill vs decode logits on p256 and benign needle!
            needle_benign = json.loads(Path("/home/ttuser/work/scratch/step5_needle_benign.json").read_text())
            nb_ids = [int(x) for x in needle_benign["token_ids"]]
            nb_toks = [int(x) for x in needle_benign["needle_token_ids"]]
            print(f"\nChecking benign needle (len={len(nb_ids)}, needle_toks={nb_toks})...", flush=True)
        finally:
            runner.close()
            model.deallocate()


if __name__ == "__main__":
    main()
