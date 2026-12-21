#!/usr/bin/env python3
"""Evaluate 6-layer EXL3/FITQ blend (fitq_blend_ce1_gr1) vs 6-layer plain min-MSE BFP4 on eval_set_v1."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import NemoChonkRef, WeightStore, decode_mxfp4
from quant.bfp_sim import quantize_bfp4_b
from quant.run_stage1_nonexpert import (
    EVAL_SET,
    MODEL_DIR,
    REF_CACHE,
    compute_metrics,
    run_eval_pass,
)

SOLVE_DIR = Path("/home/ttuser/work/scratch/q4_exl3_6layer")
LAYERS = {5, 16, 27, 34, 50, 66}
OUT_PATH = Path("/home/ttuser/work/nemochonk/quant/exl3_6layer_eval_v1.json")


class SixLayerStore:
    def __init__(self, base: WeightStore, mode: str):
        self.base = base
        self.mode = mode  # "exl3_blend" or "plain_bfp4"
        self._cache: Dict[int, dict] = {}
        self._order: list[int] = []

    def _get_layer(self, fi: int) -> dict:
        if fi not in self._cache:
            if self.mode == "exl3_blend":
                ld = torch.load(SOLVE_DIR / f"layer_{fi:02d}.pt", map_location="cpu", weights_only=False)
                self._cache[fi] = ld
            else:
                self._cache[fi] = {}
            self._order.append(fi)
            if len(self._order) > 2:
                old = self._order.pop(0)
                self._cache.pop(old, None)
        return self._cache[fi]

    def has(self, name: str) -> bool:
        return self.base.has(name)

    def keys(self):
        return self.base.keys()

    def get(self, name: str) -> torch.Tensor:
        if ".experts." in name and name.endswith(".weight"):
            parts = name.split(".")
            fi = int(parts[1])
            if fi in LAYERS:
                e = int(parts[3])
                which = parts[4]  # w1 or w2
                if self.mode == "exl3_blend":
                    ld = self._get_layer(fi)
                    if which == "w1":
                        return ld["w1_q"][e].float()
                    g = float(ld["gains"][e].item())
                    return ld["w2_q"][e].float() * g
                else:
                    raw = self.base.get(name)
                    w = decode_mxfp4(raw, self.base.get(name + "_scale")) if raw.dtype == torch.uint8 else raw.float()
                    return quantize_bfp4_b(w, block_dim=1, min_mse=True)
        return self.base.get(name)


def main() -> int:
    prompts = json.loads(Path(EVAL_SET).read_text())["prompts"]
    params = json.loads((MODEL_DIR / "params.json").read_text())
    cache = torch.load(REF_CACHE, map_location="cpu", weights_only=False)
    ref_fp32 = cache["ref_fp32"]
    ref_bf16 = cache["ref_bf16"]
    base = WeightStore(MODEL_DIR)

    out = {"eval_set": str(EVAL_SET), "layers": sorted(LAYERS), "variants": {}}
    for mode in ("exl3_blend", "plain_bfp4"):
        t0 = time.perf_counter()
        model = NemoChonkRef(params, SixLayerStore(base, mode))
        cand = run_eval_pass(model, prompts, bf16_iface=False)
        m_fp32 = compute_metrics(ref_fp32, cand)
        m_bf16 = compute_metrics(ref_bf16, cand)
        dt = time.perf_counter() - t0
        out["variants"][mode] = {
            "vs_fp32": m_fp32,
            "vs_bf16_iface": m_bf16,
            "elapsed_s": round(dt, 1),
        }
        print(
            f"[{mode}] vs_fp32: rt={m_fp32['routing_agree_pct']}% top1={m_fp32['tf_top1_pct']}% "
            f"kl={m_fp32['mean_kl']} p95={m_fp32['p95_kl']} pcc_med={m_fp32['last_pcc_med']} | "
            f"vs_bf16: rt={m_bf16['routing_agree_pct']}% kl={m_bf16['mean_kl']} ({dt:.1f}s)",
            flush=True,
        )
        OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
