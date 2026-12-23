#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Scores above 2,048 tokens in L1 instead of DRAM (TTMX_L1_SCORES): room, bits and time. 4 chips.

    stage_scoring_l1_4chip.py --slots 8 --out raw/scoring_l1.json              then --slots 1 (room only)

room       with every trace of the server captured, also those of the traced and the grouped prefill: every graph runs once, and
           for each one that scores it is recorded how many bytes per core lie between the circular buffers and the scores
decision   L1 is filled until the largest tier no longer fits. The decision of the start must then leave this tier in DRAM, all
           graphs must run, and a step of eight users must give the bits it gives otherwise
steps      one, four and eight users at 2,496 and 30,016 tokens, scored in DRAM and in L1 from the same states: selected rows,
           hidden state, logits and a recurrent state must be equal. And ms of the whole step as a trace, in turn
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.tests.stage_step_profile_4chip import Profile  # noqa: E402

import torch  # noqa: E402
import ttnn  # noqa: E402

from ttmx.blocks import dsa  # noqa: E402
from ttmx.core.fast_prefill import SERVE_DECODE, SERVE_PREFILL  # noqa: E402
from ttmx.kernels.dsa_topk_indices import topk_l1_bytes  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15  # noqa: E402

Graph = Callable[[], None]
Bits = Dict[str, List[torch.Tensor]]


def read(t: Any, rows: Optional[int] = None) -> List[torch.Tensor]:
    return [ttnn.to_torch(d)[0, 0, :rows].float() if rows else ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def differ(a: List[torch.Tensor], b: List[torch.Tensor]) -> bool:
    return any(not torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32)) for x, y in zip(a, b, strict=True))


def spare_bytes(adapter: NemoChonkAdapter) -> Dict[str, Any]:
    """Runs every graph of the server. For each (lanes, scored rows): where the scores were, and the least bytes per core that
    were free in one piece below them, without what the top-k then takes for its circular buffers."""
    found: Dict[str, Any] = {}
    topk = dsa.run_dsa_topk_pipeline

    def spy(scores: Any, *a: Any, **kw: Any) -> None:
        free, _ = adapter._free_l1()
        in_l1 = scores.memory_config().buffer_type == ttnn.BufferType.L1
        row = found.setdefault(f"{kw['B']} lanes, {int(scores.shape[-1])} rows", {"in_L1": in_l1, "spare_bytes_per_core": free})
        row["spare_bytes_per_core"] = min(row["spare_bytes_per_core"], free - topk_l1_bytes())
        topk(scores, *a, **kw)

    with patch.object(dsa, "run_dsa_topk_pipeline", spy):
        adapter._run_all_graphs()
    ttnn.synchronize_device(adapter.sess.mesh_device)
    return found


def room(adapter: NemoChonkAdapter) -> Dict[str, Any]:
    free, cores = adapter._free_l1()
    traces = sorted(adapter.sess._captured_traces)
    graphs = spare_bytes(adapter)
    limit = adapter.l1_scores["rows"]
    out = {"decided_at_start": adapter.l1_scores, "free_now": free, "cores": cores, "live_traces": len(traces),
           "prefill_traces": sum(any(k in t for k in ("prefill", "group")) for t in traces), "graphs": graphs,
           "least_spare_bytes_per_core": min(g["spare_bytes_per_core"] for g in graphs.values())}
    out["pass"] = (out["least_spare_bytes_per_core"] > 0 and limit > 0 and free == adapter.l1_scores["free_bytes_per_core"]
                   and all(g["in_L1"] == (int(name.split()[2]) <= limit) for name, g in graphs.items()))
    return out


class Steps(Profile):
    @contextlib.contextmanager
    def scored_in_l1(self, on: bool) -> Iterator[None]:
        layers = [self.ad.model.mixers[mi] for mi in self.r.dsa_ids]
        before = [layer.l1_score_rows for layer in layers]
        for layer in layers:
            layer.l1_score_rows = before[0] if on else 0
        try:
            yield
        finally:
            for layer, rows in zip(layers, before):
                layer.l1_score_rows = rows

    def compare(self, graph: Graph, outputs: Callable[[], Bits], steps: int, runs: int, write: Callable[[int], Any],
                save_states: Graph = lambda: None, restore: Callable[[int], None] = lambda i: None) -> Dict[str, Any]:
        def run(on: bool) -> None:
            with self.scored_in_l1(on):
                graph()

        ms = self.replay({"DRAM": lambda: run(False), "L1": lambda: run(True), "DRAM again": lambda: run(False)}, runs, lambda: restore(0))
        out: Dict[str, Any] = {"ms": {k: round(v, 3) for k, v in ms.items()}, "saved": round((ms["DRAM"] + ms["DRAM again"]) / 2 - ms["L1"], 3),
                               "steps": steps, "different": {}, "steps_like_the_one_before": 0}
        last = None
        for i in range(steps):
            write(i)
            save_states()
            run(True)
            ours = outputs()
            restore(i)
            run(False)
            today = outputs()
            for name in today:
                if differ(ours[name], today[name]):
                    out["different"][name] = out["different"].get(name, 0) + 1
            out["steps_like_the_one_before"] += last is not None and not differ(last, today["hidden state"])
            last = today["hidden state"]
        out["pass"] = not out["different"] and not out["steps_like_the_one_before"]
        return out

    def run(self, context: int, steps: int, runs: int, save: Callable[[str, Any], None]) -> None:
        r, b, mi = self.r, self.b, self.r.gdp_ids[-1]
        first, others, join = self.profile_users(context, 8)
        start, plan = first.pos, self.lone_graphs(first.pos)
        for prefix, rows in (("verify_m2", 2), ("decode_m1", 1)):  # ends with the states of the prompt again
            name = next((n for n in plan if n.startswith(prefix)), None)
            if name is None:
                continue
            h, logits = (r.h_norm_m1, r.logits_m1) if rows == 1 else (r.vbufs[2]["h_norm"], r.vbufs[2]["logits"])
            chosen = r.lc1_bufs[rows]
            r.snapshot_gdp_on_device()
            kept = [(st, ttnn.clone(st.S), ttnn.clone(st.conv_packed)) for st in (r.states[i] for i in r.gdp_ids)]
            self.lone_inputs(start, first.token, first.text[0])
            result = self.compare(
                plan[name], lambda: {"selected rows": read(chosen["out_idx"]), "how many": read(chosen["out_len"]), "hidden state": read(h, rows),
                                     "logits": read(logits, rows), "recurrent state": read(r.states[mi].S)}, steps, runs,
                write=lambda i: self.lone_inputs(start + rows * i, first.text[rows * i], first.text[rows * i + 1]),
                save_states=r.snapshot_gdp_on_device, restore=lambda i: r.restore_gdp_on_device(start + rows * i))
            for st, S, conv in kept:
                ttnn.copy(S, st.S)
                ttnn.copy(conv, st.conv_packed)
                S.deallocate(True); conv.deallocate(True)
            save(f"{context} tokens, 1 user, {'plain' if rows == 1 else 'drafts'}", {"trace": name, **result})
        join()
        users = [first, *others]
        for n in (4, 8):
            drafts = b.drafts is not None and n in b.drafts.sizes
            rows, tier = self.batch_inputs(users[:n], drafts)
            result = self.compare(lambda: b._run_batched_graph(rows, tier, users=n if drafts else None), lambda: self.batch_bits(rows), steps, runs,
                                  write=lambda i: self.batch_inputs(users[:n], drafts, keep=True))
            save(f"{context} tokens, {n} users, {'drafts' if drafts else 'plain'}", {"rows": rows, "tier": tier, **result})
        self.users = users

    def batch_bits(self, rows: int) -> Bits:
        b, chosen = self.b, self.b.lc1_bufs[rows]
        return {"selected rows": read(chosen["out_idx"]), "how many": read(chosen["out_len"]), "hidden state": read(b.bufs[rows]["h_norm"], rows),
                "logits": read(b.bufs[rows]["logits"], rows), "recurrent state": read(b.gdp_S_pool[self.r.gdp_ids[-1]])}

    def decision(self) -> Dict[str, Any]:
        """After `run`, whose users it continues with."""
        ad, usual = self.ad, dict(self.ad.l1_scores)
        self.no_traces()
        too_much = usual["free_bytes_per_core"] - usual["needed_bytes_per_core"]
        _, cores = ad._free_l1()
        tiles = cores * -(-too_much // 2048)
        filler = ttnn.zeros((1, 1, 32, 32 * tiles), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG)
        ad._place_scores()
        out: Dict[str, Any] = {"usual": usual, "with_less_room": dict(ad.l1_scores)}
        rows, tier = self.batch_inputs(self.users, False)
        graph = lambda: self.b._run_batched_graph(rows, tier)
        self.sess.compile_for_capture(lambda: [self.b._run_batched_graph(B, k) for B in self.b.batch_buckets for k in self.b.kv_tiers])
        rows, tier = self.batch_inputs(self.users, False)
        graph()
        less = self.batch_bits(rows)
        filler.deallocate(True)
        ad._place_scores()
        graph()
        full = self.batch_bits(rows)
        out["different"] = [name for name in full if differ(less[name], full[name])]
        out["back"] = ad.l1_scores == usual
        out["pass"] = 0 < out["with_less_room"]["rows"] < usual["rows"] == usual["largest_tier"] and not out["different"] and out["back"]
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=int, choices=(1, 8), default=8)
    ap.add_argument("--contexts", type=int, nargs="+", choices=(2496, 30016), default=[2496, 30016])
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    os.environ.update({**SERVE_PREFILL, **SERVE_DECODE})
    path = Path(args.out or ROOT / "raw" / f"scoring_l1_{args.slots}slot.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"load_average": os.getloadavg()}

    def save(key: str, value: Any) -> None:
        res[key] = value
        path.write_text(json.dumps(res, indent=1))
        print(f"[scoring-l1] {key}: {json.dumps(value)}", flush=True)

    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    adapter: Optional[NemoChonkAdapter] = None
    try:
        adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=args.max_seq_len, max_slots=args.slots)
        save("room", room(adapter))
        if args.slots == 8:
            tok = FastTekkenV15(model_dir / "tekken.json")
            corpus: List[int] = []
            for file in [ROOT / "STATUS.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "ttmx").rglob("*.py"))]:
                if len(corpus) < 40_000 + 8 * 7001:
                    corpus += tok.encode_text(file.read_text(encoding="utf-8", errors="replace"))
            stage = Steps(adapter, corpus, time.monotonic() + 3600)
            for context in args.contexts:
                stage.run(context, args.steps, args.runs, save)
            save("decision", stage.decision())
        res["all_pass"] = all(v["pass"] for v in res.values() if isinstance(v, dict))
        path.write_text(json.dumps(res, indent=1))
    finally:
        if adapter is not None:
            adapter.sess.release_all_traces()
            adapter.close()
    print(f"[scoring-l1] all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
