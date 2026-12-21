"""Compare GPU reference outputs (gpu_ref_outputs.pt) against 4-chip Blackhole or CPU reference outputs."""
from __future__ import annotations

import argparse
import json
import torch
import torch.nn.functional as F


def compare_logits(a: torch.Tensor, b: torch.Tensor) -> dict:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    diff = (a - b).abs()
    ac = a - a.mean()
    bc = b - b.mean()
    pcc = float((ac * bc).sum() / (ac.norm() * bc.norm() + 1e-12))
    p = F.softmax(b.double(), dim=-1)
    kl = float((p * (F.log_softmax(b.double(), dim=-1) - F.log_softmax(a.double(), dim=-1))).sum().clamp(min=0.0).item())
    return {
        "pcc": round(pcc, 7),
        "kl": round(kl, 6),
        "max_abs": round(float(diff.max().item()), 6),
        "mean_abs": round(float(diff.mean().item()), 6),
        "top1_eq": int(a.argmax()) == int(b.argmax()),
        "top5_eq": a.topk(5).indices.tolist() == b.topk(5).indices.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-ref", required=True)
    ap.add_argument("--device-out", required=True)
    ap.add_argument("--out-json", default="gpu_ref_comparison.json")
    args = ap.parse_args()

    gref = torch.load(args.gpu_ref, map_location="cpu", weights_only=False)
    dout = torch.load(args.device_out, map_location="cpu", weights_only=False)

    report = {"prompts": {}}
    for name, gv in gref["prompts"].items():
        if name not in dout["prompts"]:
            continue
        dv = dout["prompts"][name]
        row = {"prompt_len": len(gv["token_ids"])}
        if gv.get("last_logits") is not None and dv.get("last_logits") is not None:
            row["logits"] = compare_logits(dv["last_logits"], gv["last_logits"])
        gg = gv.get("greedy_ids", [])
        dg = dv.get("greedy_ids", [])
        first_div = None
        margin_at_div = None
        for i in range(min(len(gg), len(dg))):
            if gg[i] != dg[i]:
                first_div = i
                margins = gv.get("step_top2_margins", [])
                margin_at_div = round(margins[i], 4) if i < len(margins) else None
                break
        row["greedy"] = {
            "exact_match": gg[:128] == dg[:128],
            "first_div": first_div,
            "ref_top2_margin_at_div": margin_at_div,
            "gpu_len": len(gg),
            "dev_len": len(dg),
        }
        report["prompts"][name] = row
        print(f"[{name:26s}] logits={row.get('logits')} greedy={row['greedy']}")

    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {args.out_json}")


if __name__ == "__main__":
    main()
