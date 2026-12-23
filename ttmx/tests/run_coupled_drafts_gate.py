#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Full-model check of coupled sampled drafts (`TTMX_COUPLED_DRAFTS`) for a single user on 4 chips.

The same chat prompts are generated plainly and with MTP K=1, with and without the flag, through the decode cycle the
server uses. For every prompt and seed the three outputs must be identical. Reports tokens per cycle, ms per cycle and
tok/s for greedy, sampled, top_p and top_k requests.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession  # noqa: E402
from ttmx.blocks.mtp import MTPHeadTT  # noqa: E402
from ttmx.blocks.spec_dispatch import execute_spec_decode_step  # noqa: E402
from ttmx.core.interfaces import SamplingConfig  # noqa: E402
from ttmx.core.lookup_drafter import DraftDepthPolicy, DraftStats, SuffixLookupDrafter  # noqa: E402
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES, DEFAULT_Q4_WEIGHTS_CANDIDATES  # noqa: E402
from ttmx.models.nemochonk.model import NemoChonkModelTT  # noqa: E402
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner  # noqa: E402
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15  # noqa: E402
from ttmx.tests.run_batched_decode_flag_gate import PROMPTS  # noqa: E402


def generate(runner, prompt: List[int], sc: SamplingConfig, mode: str, tokens: int) -> Dict[str, Any]:
    """`tokens` tokens after the first one, which is always the greedy one."""
    runner.reset_states()
    for pos, tok in enumerate(prompt):
        cur, _ = runner.step_m1(tok, pos)
        if pos < len(prompt) - 1:
            runner._set_mtp_h_from_m1()
            runner.step_mtp(prompt[pos + 1], pos)
    out, pos, cycles, primed = [cur], len(prompt), 0, False
    drafter, policy, stats = SuffixLookupDrafter(), DraftDepthPolicy(enable_lookup=False), DraftStats()
    t0 = time.perf_counter()
    while len(out) <= tokens:
        new, _, _, _, _, primed, _ = execute_spec_decode_step(
            runner, drafter, policy, stats, cur_tok=out[-1], cur_pos=pos, max_seq_len=2048, sampling=sc, mode=mode,
            cur_mtp_k=1, adaptive_k=False, mtp_h_primed=primed, supported_verify_k=(1,))
        out += new
        pos += len(new)
        cycles += 1
    return {"tokens": out[: tokens + 1], "made": len(out) - 1, "cycles": cycles, "s": time.perf_counter() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--out", default=str(ROOT / "raw" / "coupled_drafts_gate.json"))
    ap.add_argument("--deadline", type=float, default=900.0)
    args = ap.parse_args()

    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    k1_cache = os.environ.get("NEMOCHONK_K1_CACHE")
    tok = FastTekkenV15(model_dir / "tekken.json")
    prompts = [tok.format_chat([{"role": "user", "content": p}], reasoning_effort="medium") for p in PROMPTS]
    requests = {"greedy": [SamplingConfig(temperature=0.0, spec_k=1)],
                "sampled": [SamplingConfig(temperature=1.0, min_p=0.005, seed=s, spec_k=1) for s in args.seeds],
                "top_p": [SamplingConfig(temperature=1.0, min_p=0.005, top_p=0.9, seed=args.seeds[0], spec_k=1)],
                "top_k": [SamplingConfig(temperature=1.0, min_p=0.0, top_k=k, top_p=0.9, seed=args.seeds[0], spec_k=1)
                          for k in (5, 200)]}
    outputs: Dict[str, List[Any]] = {}
    res: Dict[str, Any] = {"runs": {}}
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=args.deadline) as sess:
        model = NemoChonkModelTT(
            sess.mesh_device, model_dir, cache_dir=os.environ.get("NEMOCHONK_STOCK_CACHE"), max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=k1_cache, bfp8_classes=set(DEFAULT_BFP8_CLASSES),
            q4_weights_path=next((c for c in DEFAULT_Q4_WEIGHTS_CANDIDATES if Path(c).is_file()), None),
        )
        mtp = MTPHeadTT(sess.mesh_device, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w,
                        model.pc_lm_head, max_seq_len=2048, k1_cache_dir=k1_cache)
        for flag, modes in (("0", ("plain", "spec")), ("1", ("spec",))):
            with patch.dict("os.environ", {"TTMX_COUPLED_DRAFTS": flag}):
                runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=2048)
            for mode in modes:
                name = "plain" if mode == "plain" else ("coupled" if flag == "1" else "argmax")
                for kind, configs in requests.items():
                    runs = [generate(runner, p, sc, mode, args.tokens) for sc in configs for p in prompts]
                    sess.check_health(f"{name} {kind}")
                    outputs.setdefault(kind, []).append([r["tokens"] for r in runs])
                    made, cycles, s = (sum(r[k] for r in runs) for k in ("made", "cycles", "s"))
                    res["runs"][f"{kind} {name}"] = row = {
                        "tokens_per_cycle": round(made / cycles, 3), "ms_per_cycle": round(s / cycles * 1000.0, 2),
                        "tok_s": round(made / s, 2), "identical_to_plain": outputs[kind][0] == outputs[kind][-1],
                    }
                    print(f"[coupled-drafts] {kind} {name}: {json.dumps(row)}", flush=True)
            runner.close()
    res["all_pass"] = all(r["identical_to_plain"] for r in res["runs"].values())
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2))
    print(f"[coupled-drafts] all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
