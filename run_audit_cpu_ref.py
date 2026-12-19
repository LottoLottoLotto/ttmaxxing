"""CPU FP32 reference dump for fable's 3-way T=256 prefill-vs-decode-vs-ref audit."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import NemoChonkRef, WeightStore, rms_norm, wide_read, wide_write

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
NEEDLE_BENIGN_PATH = Path("/home/ttuser/work/scratch/step5_needle_benign.json")
OUT_PT = Path("/home/ttuser/work/scratch/audit_cpu_ref_256.pt")


def run_ref_trace(ref: NemoChonkRef, token_ids: list[int]) -> dict:
    t0 = time.perf_counter()
    states = ref.init_states()
    ids = torch.tensor(token_ids, dtype=torch.long)
    emb = ref.store.get("tok_embeddings.weight")[ids].float()
    streams = emb.unsqueeze(1).repeat(1, ref.num_residuals, 1)  # [T, 3, dim]

    blk_s0_last = {}
    routing_all = {}
    routing_last = {}
    margin_last = {}

    for bi, blk in enumerate(ref.blocks):
        mi = blk.mixer_idx
        attn_in = rms_norm(
            wide_read(streams, ref.store.get(f"layers.{mi}.attention_connection.reader.read_logit")),
            ref.store.get(f"layers.{mi}.attention_norm.weight"),
            ref.norm_eps,
        )
        shortcut_in = None
        if blk.ffn_type == "E":
            fi = blk.ffn_idx
            shortcut_in = rms_norm(
                wide_read(streams, ref.store.get(f"layers.{fi}.shortcut_moe_reader.read_logit")),
                ref.store.get(f"layers.{fi}.shortcut_moe_pre_norm.weight"),
                ref.norm_eps,
            )

        if blk.mixer_type == "M":
            mixer_out = ref._gdp_forward(mi, attn_in, states[mi])
        else:
            mixer_out = ref._dsa_forward(mi, attn_in, states[mi])

        streams = wide_write(
            streams,
            mixer_out,
            ref.store.get(f"layers.{mi}.attention_connection.writer.write_logit"),
            ref.store.get(f"layers.{mi}.attention_connection.writer.discount.retention_logit"),
            ref.max_forget,
        )

        if blk.ffn_idx is not None:
            fi = blk.ffn_idx
            ffn_in = rms_norm(
                wide_read(streams, ref.store.get(f"layers.{fi}.ffn_connection.reader.read_logit")),
                ref.store.get(f"layers.{fi}.ffn_norm.weight"),
                ref.norm_eps,
            )
            if blk.ffn_type == "-":
                ffn_out = ref._dense_ffn(fi, ffn_in)
            else:
                r_logits = F.linear(shortcut_in.float(), ref.store.get(f"layers.{fi}.gate.weight").float())
                r_biases = ref.store.get(f"layers.{fi}.router_biases").float()
                scores = torch.sigmoid(r_logits)
                keys = scores + r_biases.unsqueeze(0)
                top11_vals, top11_ids = torch.topk(keys, k=11, dim=-1)
                routing_all[fi] = top11_ids[:, :10].to(torch.int16).cpu()
                routing_last[fi] = top11_ids[-1, :10].tolist()
                margin_last[fi] = float((top11_vals[-1, 9] - top11_vals[-1, 10]).item())
                ffn_out = ref._shortcut_moe(fi, ffn_in, shortcut_in)

            streams = wide_write(
                streams,
                ffn_out,
                ref.store.get(f"layers.{fi}.ffn_connection.writer.write_logit"),
                ref.store.get(f"layers.{fi}.ffn_connection.writer.discount.retention_logit"),
                ref.max_forget,
            )

        blk_s0_last[bi] = streams[-1, 0, :].clone().cpu()
        if (bi + 1) % 10 == 0:
            print(f"  ref block {bi+1}/40 ({time.perf_counter()-t0:.1f}s)", flush=True)

    h_read = wide_read(streams[-1:], ref.store.get("wide_residual_readout.read_logit"))
    h_norm = rms_norm(h_read, ref.store.get("norm.weight"), ref.norm_eps)
    logits = F.linear(h_norm, ref.store.get("output.weight").float()).squeeze(0).cpu()
    print(f"  ref done in {time.perf_counter()-t0:.1f}s, top5={logits.topk(5).indices.tolist()}", flush=True)
    return {
        "token_ids": token_ids,
        "logits": logits,
        "blk_s0_last": blk_s0_last,
        "routing_all": routing_all,
        "routing_last": routing_last,
        "margin_last": margin_last,
        "L0_S": states[0].ssm_state.clone().cpu(),
    }


def main():
    torch.set_num_threads(16)
    params = json.loads((MODEL_DIR / "params.json").read_text())
    store = WeightStore(MODEL_DIR)
    ref = NemoChonkRef(params, store)

    nb_meta = json.loads(NEEDLE_BENIGN_PATH.read_text())
    nb_ids = [int(x) for x in nb_meta["token_ids"]]
    p256 = nb_ids[:256]
    p256_inst = nb_ids[:240] + nb_ids[-16:]

    print("Running CPU FP32 ref on p256_inst...", flush=True)
    r_inst = run_ref_trace(ref, p256_inst)
    print("Running CPU FP32 ref on p256 (haystack)...", flush=True)
    r_hay = run_ref_trace(ref, p256)

    torch.save({"p256_inst": r_inst, "p256": r_hay}, OUT_PT)
    print(f"Saved {OUT_PT}", flush=True)


if __name__ == "__main__":
    main()
