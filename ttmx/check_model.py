# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""`ttmx check-model <name>` — reusable conformance harness for any registered model plugin."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer
from ttmx.core.eval_stats import (
    DocEvalRow,
    LogprobToken,
    compare_logprob_sequences,
    compare_paired_reports,
    compute_doc_set_hash,
)
from ttmx.core.interfaces import DeviceGroup, SamplingConfig, StepCmd
from ttmx.core.registry import default_registry


def check_model(name: str, mode: str = "fake") -> Dict[str, object]:
    reg = default_registry()
    manifest = reg.get(name)
    dg = DeviceGroup.p300x2()
    report: Dict[str, object] = {
        "model": manifest.name,
        "arch": manifest.arch,
        "interface_version": manifest.interface_version,
        "mode": mode,
        "checks": {},
    }
    checks: Dict[str, bool] = {}

    if mode == "fake":
        adapter = FakeModelAdapter(max_seq_len=min(manifest.max_ctx, 8192), model_id=manifest.name)
        tok = FakeTokenizer()
        info = adapter.describe()
        plan = adapter.plan_memory(dg, max_seqs=1, max_ctx=info.max_ctx)
        checks["describe_and_plan_memory"] = (plan.free_margin_bytes_per_chip >= 0 and info.kv_block_size == manifest.kv_block_size)

        # Determinism & verify == plain check on fake backend
        ids = tok.format_chat([{"role": "user", "content": "Hello ttmx check-model"}], reasoning_effort="medium")
        t0, _ = adapter.prefill_chunk(0, ids, 0, (1,), SamplingConfig(spec_k=0))
        res_plain = adapter.decode_step(StepCmd(mode="plain", slot_ids=(0,), token_ids=(t0,), logical_pos=(len(ids),)))
        t1, _ = adapter.prefill_chunk(0, ids, 0, (1,), SamplingConfig(spec_k=-1))
        res_mtp = adapter.decode_step(StepCmd(mode="mtp_verify", slot_ids=(0,), token_ids=(t1,), logical_pos=(len(ids),)))
        checks["verify_eq_plain"] = (t0 == t1 and res_plain.emitted_tokens == res_mtp.emitted_tokens)

        # Determinism: same build twice -> identical tokens & logits across prefill + decode
        run_a, run_b = [], []
        for out_list in (run_a, run_b):
            ta, _ = adapter.prefill_chunk(0, ids, 0, (1,), SamplingConfig(spec_k=0))
            out_list.append(ta)
            cur = ta
            for s in range(7):
                r_s = adapter.decode_step(StepCmd(mode="plain", slot_ids=(0,), token_ids=(cur,), logical_pos=(len(ids) + s,)))
                cur = r_s.emitted_tokens[0][0]
                out_list.append(cur)
        checks["same_build_twice_identical"] = (run_a == run_b)

        # VerifyMaxxing (vmx) symmetric near-tie logprob gate check
        lp_cfg = SamplingConfig(spec_k=0, top_logprobs=5)
        seq_lps = []
        for _ in range(2):
            ta_lp, info_lp = adapter.prefill_chunk(0, ids, 0, (1,), lp_cfg)
            c_lp, alts_lp = info_lp["first_logprob"]
            rows = [LogprobToken(f"t{ta_lp}", c_lp, tuple((f"t{k}", v) for k, v in alts_lp))]
            cur_lp = ta_lp
            for s in range(7):
                r_lp = adapter.decode_step(
                    StepCmd(mode="plain", slot_ids=(0,), token_ids=(cur_lp,), logical_pos=(len(ids) + s,), sampling=(lp_cfg,))
                )
                cur_lp = r_lp.emitted_tokens[0][0]
                c_s, alts_s = r_lp.token_logprobs[0][0]
                rows.append(LogprobToken(f"t{cur_lp}", c_s, tuple((f"t{k}", v) for k, v in alts_s)))
            seq_lps.append(rows)
        lp_cmp = compare_logprob_sequences(seq_lps[0], seq_lps[1], near_tie_nats=0.25)
        checks["vmx_near_tie_logprob_gate"] = (not lp_cmp["diverged"] and (lp_cmp["mean_delta"] or 0.0) == 0.0)

        adapter.close()
        checks["clean_close"] = True
        checks["long_context_semantics_gate_registered"] = (
            (Path(__file__).resolve().parent / "tests" / "run_lc_semantics_gate.py").is_file()
        )
    else:
        raise NotImplementedError(
            "Run ttmx/tests/run_m1_gate.py and ttmx/tests/run_lc_semantics_gate.py for full 4-chip card check-model execution"
        )

    report["checks"] = checks
    report["all_pass"] = all(checks.values())
    return report


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "nemochonk"
    mode = sys.argv[2] if len(sys.argv) > 2 else "fake"
    rep = check_model(model, mode=mode)
    print(json.dumps(rep, indent=2))
    raise SystemExit(0 if rep["all_pass"] else 1)
