"""35s diagnostic:
1. Unit check _dsa_chunk_prefill(C=256) vs M=1 forward_decode_inplace on identical inputs (layers.4).
2. Compare prefill_chunked(C=16) vs prefill_chunked(C=256) vs M=1 decode on p64, p128, p256.
3. Also print top-5 decoded tokens for p256 and check if ' north' (29487) is top-1!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.ops import compare_tensors, rep_mapper
from nemochonk_tt.prefill import _dsa_chunk_prefill, prefill_chunked
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
NEEDLE_BENIGN_PATH = Path("/home/ttuser/work/scratch/step5_needle_benign.json")


def main():
    nb_meta = json.loads(NEEDLE_BENIGN_PATH.read_text())
    nb_ids = [int(x) for x in nb_meta["token_ids"]]

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=240) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=512,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=512, capture_now=False)
        try:
            # --- 1. Unit check _dsa_chunk_prefill(C=256) vs M=1 forward_decode_inplace ---
            dsa_mi = next(blk.mixer_idx for blk in model.blocks if blk.mixer_type == "*")
            dsa4 = model.mixers[dsa_mi]
            st4 = runner.states[dsa_mi]
            torch.manual_seed(7)
            x256 = torch.randn((1, 1, 256, 3072), dtype=torch.bfloat16) * 0.5
            x256_tt = ttnn.from_torch(x256, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            st4.cur_len = 0
            y_pre_tt = _dsa_chunk_prefill(dsa4, x256_tt, st4, 256, rep, write_paged_kv=True)
            y_pre_255 = ttnn.to_torch(ttnn.get_device_tensors(y_pre_tt)[0])[0, 0, 255, :].float()
            k_pre_paged = ttnn.to_torch(ttnn.get_device_tensors(st4.k_cache_paged)[0]).reshape(-1, 256)[:256].float()
            x256_tt.deallocate(True); y_pre_tt.deallocate(True)

            # Now run M=1 forward_decode_inplace for pos=0..255 on identical x256!
            st4.cur_len = 0
            mask_pt = torch.full((1, 1, 1, 512), -1e9, dtype=torch.float32)
            for pos in range(256):
                x1_tt = ttnn.from_torch(x256[:, :, pos : pos + 1, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep),
                    runner.pos_buf,
                )
                mask_pt[0, 0, 0, : pos + 1] = 0.0
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(mask_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
                    runner.mask_buf,
                )
                y1_tt = dsa4.forward_decode_inplace(x1_tt, st4, runner.pos_buf, runner.mask_buf)
                if pos == 255:
                    y_dec_255 = ttnn.to_torch(ttnn.get_device_tensors(y1_tt)[0])[0, 0, 0, :].float()
                x1_tt.deallocate(True); y1_tt.deallocate(True)
            k_dec_paged = ttnn.to_torch(ttnn.get_device_tensors(st4.k_cache_paged)[0]).reshape(-1, 256)[:256].float()
            print("[Unit DSA C=256 vs M=1] k_paged:", compare_tensors(k_pre_paged, k_dec_paged), flush=True)
            print("[Unit DSA C=256 vs M=1] y_255:  ", compare_tensors(y_pre_255, y_dec_255), flush=True)

            # --- 2. Check full model prefill C=16 vs C=T vs M=1 decode on T=64 and T=256 ---
            for T in (64, 256):
                toks = nb_ids[:T]
                runner.reset_states()
                lg_c16 = prefill_chunked(model, toks, runner.states, chunk_size=16, session=sess, sync_final_device_state=False)
                runner.reset_states()
                lg_cT = prefill_chunked(model, toks, runner.states, chunk_size=T, session=sess, sync_final_device_state=False)
                print(
                    f"[T={T}] pre(C=16) vs pre(C={T}): PCC={compare_tensors(lg_c16, lg_cT)['pcc']:.7f} "
                    f"top1_c16={int(lg_c16.argmax())} top1_cT={int(lg_cT.argmax())} "
                    f"top5_cT={lg_cT.topk(5).indices.tolist()}",
                    flush=True,
                )
        finally:
            runner.close()
            model.deallocate()


if __name__ == "__main__":
    main()
