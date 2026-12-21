"""25s bisect: C=256 BEFORE C=16 vs C=256 AFTER C=16 on p256."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.ops import compare_tensors
from nemochonk_tt.prefill import prefill_chunked
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
NEEDLE_BENIGN_PATH = Path("/home/ttuser/work/scratch/step5_needle_benign.json")


def main():
    nb_meta = json.loads(NEEDLE_BENIGN_PATH.read_text())
    p256 = [int(x) for x in nb_meta["token_ids"][:256]]

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=180) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=512,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=512, capture_now=False)
        try:
            runner.reset_states()
            lg_a = prefill_chunked(model, p256, runner.states, chunk_size=256, session=sess, sync_final_device_state=False)
            runner.reset_states()
            lg_16 = prefill_chunked(model, p256, runner.states, chunk_size=16, session=sess, sync_final_device_state=False)
            runner.reset_states()
            lg_b = prefill_chunked(model, p256, runner.states, chunk_size=256, session=sess, sync_final_device_state=False)
            print("A (C=256 first) vs B (C=256 after C=16):", compare_tensors(lg_a, lg_b),
                  "top1:", int(lg_a.argmax()), int(lg_b.argmax()), flush=True)
            print("A (C=256 first) vs C=16:                ", compare_tensors(lg_a, lg_16),
                  "top1:", int(lg_a.argmax()), int(lg_16.argmax()), flush=True)
        finally:
            runner.close()
            model.deallocate()


if __name__ == "__main__":
    main()
