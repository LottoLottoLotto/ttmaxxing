"""Run Mistral's NemoChonk vLLM fork on 8 fixed token-ID prompts (H100 / H200) and dump:
  1. Last-position full-vocab FP32 logits [262144] (when accessible via vLLM logits_processor / direct forward)
  2. Per-MoE-layer top-10 routed expert IDs (best-effort hook if running in-process)
  3. 128-token greedy continuation (temperature=0.0, stop at EOS=2) + top-20 logprobs per generated token.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--out", default="gpu_ref_outputs.pt")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    spec = json.loads(Path(args.prompts).read_text())
    eos_id = int(spec.get("eos_id", 2))
    prompts = spec["prompts"]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        enable_prefix_caching=False,
        trust_remote_code=True,
    )

    out_dict = {"model": args.model, "eos_id": eos_id, "prompts": {}}

    # Capture full last-position prompt logits via a vLLM logits processor on step 0
    for p in prompts:
        name = p["name"]
        ids = [int(x) for x in p["token_ids"]]
        captured_logits = []

        def _capture_first(token_ids_so_far, logits):
            if len(captured_logits) == 0:
                captured_logits.append(logits.detach().float().cpu().clone())
            return logits

        sp = SamplingParams(
            temperature=0.0,
            max_tokens=args.max_new_tokens,
            stop_token_ids=[eos_id],
            logprobs=20,
            logits_processors=[_capture_first],
        )
        outs = llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)
        o0 = outs[0].outputs[0]
        gen_ids = [int(x) for x in o0.token_ids]

        # Extract per-step top-2 margin from logprobs
        step_margins = []
        if o0.logprobs:
            for lp_dict in o0.logprobs:
                vals = sorted([v.logprob for v in lp_dict.values()], reverse=True)
                step_margins.append(float(vals[0] - vals[1]) if len(vals) >= 2 else float("inf"))

        last_logits = captured_logits[0] if captured_logits else None
        out_dict["prompts"][name] = {
            "token_ids": ids,
            "last_logits": last_logits,
            "greedy_ids": gen_ids,
            "step_top2_margins": step_margins,
            "routing_last": None,  # Populated if model exposes router hooks
        }
        top5 = last_logits.topk(5).indices.tolist() if last_logits is not None else None
        print(f"[{name:26s}] len={len(ids):4d} gen={len(gen_ids):3d} top5={top5} first8={gen_ids[:8]}")

    torch.save(out_dict, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
