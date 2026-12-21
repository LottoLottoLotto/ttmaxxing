"""Generate CPU reference logits + per-layer MoE routing for N3 short prompt (UNVALIDATED)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nemochonk_ref import NemoChonkRef, WeightStore, rms_norm, sigmoid_bias_topk, wide_read, wide_write


def main():
    model_dir = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    params = json.loads((model_dir / "params.json").read_text())
    store = WeightStore(model_dir=model_dir)
    ref = NemoChonkRef(params, store)

    smoke = json.loads(Path("/home/ttuser/work/nemochonk/raw/n0_cpu_smoke.json").read_text())
    prompt_ids = smoke["prompt_ids"]
    t0 = time.perf_counter()

    # Instrument _shortcut_moe to capture last-token topk_ids per MoE layer
    last_routing = {}
    orig_moe = ref._shortcut_moe

    def wrapped_moe(idx, ffn_in, shortcut_in):
        p = f"layers.{idx}"
        rl = F.linear(shortcut_in[-1:].float(), store.get(f"{p}.gate.weight").float())
        tk, _ = sigmoid_bias_topk(rl, store.get(f"{p}.router_biases").float(), params["moe"]["num_experts_per_tok"], params["moe"]["routed_scale"])
        last_routing[idx] = tk[0].tolist()
        return orig_moe(idx, ffn_in, shortcut_in)

    ref._shortcut_moe = wrapped_moe
    logits, states = ref.forward(prompt_ids)
    dt = round(time.perf_counter() - t0, 2)

    out_pt = Path("/home/ttuser/work/scratch/n3_ref_short.pt")
    torch.save(
        {
            "prompt_ids": prompt_ids,
            "prefill_logits": logits.cpu(),
            "last_token_routing": last_routing,
            "ref_generated_ids": smoke["generated_ids"],
            "prefill_s": dt,
        },
        out_pt,
    )
    print(f"Saved N3 CPU ref -> {out_pt} in {dt}s (top5={logits.topk(5).indices.tolist()}, layers={len(last_routing)})", flush=True)


if __name__ == "__main__":
    main()
