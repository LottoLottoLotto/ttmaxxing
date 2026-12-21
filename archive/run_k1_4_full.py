"""Stage K1.4: Full 72-sublayer NemoChonk-Nano-95B on 4 Blackhole chips with K1 + ONE SINGLE MEGA-TRACE.

Tests & Gates:
  1. Build/load bank-shuffled K1 BFP8_B weight cache (/home/ttuser/work/scratch/nemochonk_k1_cache)
  2. Zero-trace TraceAllocationAuditor on full 72-sublayer K1 step (max_dram_delta == 0, max_l1_delta == 0)
  3. Capture ONE single mega-trace covering all 72 sublayers + lm_head + argmax
  4. Gate 1: n3_ref_short.pt (16-tok prompt) -> full-vocab PCC, KL, top-1, top-5, 28-layer routing,
     traced == untraced check, 12-tok greedy equality vs CPU ref
  5. Gate 2: 4 model-card prompts to EOS=2 (greedy + sampled) + wall-clock ms/tok & tok/s
  6. Pure steady-state 100-token decode timing (greedy + sampled)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.ops import compare_tensors
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE_DIR = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE_DIR = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_SHORT_PATH = Path("/home/ttuser/work/scratch/n3_ref_short.pt")
PROMPTS_PATH = Path("/home/ttuser/work/scratch/n3_example_prompts.json")
AUDIT_PATH = Path("/home/ttuser/work/nemochonk/raw/alloc_audit_k1_mega.json")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/k1_4_full.json")
EOS_ID = 2


def kl_div(ref_logits: torch.Tensor, tt_logits: torch.Tensor) -> float:
    p = F.softmax(ref_logits.double(), dim=-1)
    log_p = F.log_softmax(ref_logits.double(), dim=-1)
    log_q = F.log_softmax(tt_logits.double(), dim=-1)
    return float((p * (log_p - log_q)).sum().clamp(min=0.0).item())


def sample_min_p(logits: torch.Tensor, temperature: float = 1.0, min_p: float = 0.005, gen=None) -> int:
    if temperature <= 0.0:
        return int(logits.argmax().item())
    probs = F.softmax(logits.float() / temperature, dim=-1)
    max_p = probs.max()
    probs = torch.where(probs >= min_p * max_p, probs, torch.zeros_like(probs))
    probs = probs / probs.sum()
    return int(torch.multinomial(probs, num_samples=1, generator=gen).item())


def main():
    t0 = time.perf_counter()
    ref_data = torch.load(REF_SHORT_PATH, map_location="cpu", weights_only=False)
    prompts_data = json.loads(PROMPTS_PATH.read_text())

    results = {
        "stage": "K1.4",
        "k1_cache_dir": K1_CACHE_DIR,
        "load_s": None,
        "capture_s": None,
        "alloc_audit": None,
        "gate1_ref_short": {},
        "gate2_model_card_prompts": {},
        "steady_state_100": {},
    }

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=900) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md,
            MODEL_DIR,
            cache_dir=STOCK_CACHE_DIR,
            max_seq_len=2048,
            session=sess,
            use_k1=True,
            k1_cache_dir=K1_CACHE_DIR,
        )
        results["load_s"] = model.load_s

        runner = NemoChonkK1MegaRunner(
            model, sess, max_seq_len=2048, audit_out_path=AUDIT_PATH, capture_now=False
        )

        try:
            # --- Gate 1a: Untraced K1 with routing recording BEFORE trace capture (ZERO allocator.cpp:110!) ---
            prompt_ids = [int(x) for x in ref_data["prompt_ids"]]
            ref_last_logits = ref_data["prefill_logits"].float()
            ref_routing = ref_data["last_token_routing"]
            ref_greedy_12 = [int(x) for x in ref_data["ref_generated_ids"][:12]]

            runner.reset_states()
            last_untraced_logits = None
            last_routing = {}
            for pos, tid in enumerate(prompt_ids):
                is_last = (pos == len(prompt_ids) - 1)
                _, lg, rt = runner.step(tid, pos, return_logits=is_last, record_routing=True)
                if is_last:
                    last_untraced_logits = lg
                    last_routing = rt

            # Now run zero-trace audit + capture ONE SINGLE MEGA-TRACE!
            runner.capture_mega_trace()
            results["capture_s"] = runner.capture_s
            results["alloc_audit"] = runner.audit_report

            # --- Gate 1b: Single Mega-Trace on 16-tok ref prompt + 12 greedy tokens ---
            runner.reset_states()
            last_traced_logits = None
            nxt = -1
            for pos, tid in enumerate(prompt_ids):
                is_last = (pos == len(prompt_ids) - 1)
                nxt, lg, _ = runner.step(tid, pos, return_logits=is_last, record_routing=False)
                if is_last:
                    last_traced_logits = lg

            # Traced vs untraced check
            tr_vs_un = compare_tensors(last_traced_logits, last_untraced_logits)

            # Traced vs CPU ref check
            cmp_ref = compare_tensors(last_traced_logits, ref_last_logits)
            kl = kl_div(ref_last_logits, last_traced_logits)
            ref_top5 = ref_last_logits.topk(5).indices.tolist()
            tt_top5 = last_traced_logits.topk(5).indices.tolist()

            # Routing overlap vs CPU ref across all 28 MoE layers
            total_ov = 0
            exact_layers = 0
            for fi_k, ref_ids_list in ref_routing.items():
                fi = int(fi_k)
                got_set = set(last_routing.get(fi, []))
                ref_set = set(int(x) for x in ref_ids_list)
                ov = len(got_set & ref_set)
                total_ov += ov
                if got_set == ref_set:
                    exact_layers += 1

            # 12 greedy tokens using mega-trace
            gen_12 = [nxt]
            cur_pos = len(prompt_ids)
            for _ in range(11):
                nxt, _, _ = runner.step(nxt, cur_pos, return_logits=False)
                gen_12.append(nxt)
                cur_pos += 1
            greedy_eq = sum(1 for a, b in zip(gen_12, ref_greedy_12) if a == b)

            results["gate1_ref_short"] = {
                "traced_vs_untraced": tr_vs_un,
                "vs_ref": cmp_ref,
                "kl": round(kl, 7),
                "top1_match": (tt_top5[0] == ref_top5[0]),
                "top5_exact_order": (tt_top5 == ref_top5),
                "ref_top5": ref_top5,
                "tt_top5": tt_top5,
                "routing_overlap": f"{total_ov}/280",
                "routing_exact_layers": f"{exact_layers}/28",
                "greedy_12_match": f"{greedy_eq}/12",
                "gen_12": gen_12,
                "ref_12": ref_greedy_12,
            }
            print(
                f"[K1.4 Gate 1] PCC={cmp_ref['pcc']:.7f} KL={kl:.7f} top1={tt_top5[0]==ref_top5[0]} "
                f"top5_exact={tt_top5==ref_top5} routing={total_ov}/280 ({exact_layers}/28) "
                f"greedy12={greedy_eq}/12 traced_vs_untraced_max={tr_vs_un['max_abs']:.6f}",
                flush=True,
            )

            # --- Gate 2: 4 model-card prompts to EOS=2 ---
            for pinfo in prompts_data:
                name = pinfo["name"]
                sess.check_health(f"prompt_{name}")
                pids = [int(x) for x in pinfo["token_ids"]]
                is_sampled = (pinfo.get("mode") == "sampled") or ("sampled" in name)
                max_new = int(pinfo.get("max_new_tokens", 512))
                runner.reset_states()

                # Prefill via mega-trace step (short prompts)
                t_pre = time.perf_counter()
                nxt_tok = -1
                lg = None
                for pos, tid in enumerate(pids):
                    is_last = (pos == len(pids) - 1)
                    nxt_tok, lg, _ = runner.step(tid, pos, return_logits=(is_last and is_sampled))
                pre_s = time.perf_counter() - t_pre

                gen = torch.Generator().manual_seed(42)
                if is_sampled:
                    nxt_tok = sample_min_p(lg, temperature=1.0, min_p=0.005, gen=gen)

                gen_toks = [nxt_tok]
                t_dec = time.perf_counter()
                cur_pos = len(pids)
                while nxt_tok != EOS_ID and len(gen_toks) < max_new:
                    nxt_tok, lg, _ = runner.step(nxt_tok, cur_pos, return_logits=is_sampled)
                    if is_sampled:
                        nxt_tok = sample_min_p(lg, temperature=1.0, min_p=0.005, gen=gen)
                    gen_toks.append(nxt_tok)
                    cur_pos += 1
                dec_s = time.perf_counter() - t_dec
                n_dec = max(len(gen_toks) - 1, 1)
                ms_tok = dec_s * 1000.0 / n_dec
                tok_s = n_dec / dec_s if dec_s > 0 else 0.0
                hit_eos = (gen_toks[-1] == EOS_ID)

                results["gate2_model_card_prompts"][name] = {
                    "prompt_len": len(pids),
                    "gen_len": len(gen_toks),
                    "hit_eos": hit_eos,
                    "prefill_s": round(pre_s, 3),
                    "decode_s": round(dec_s, 3),
                    "ms_per_tok": round(ms_tok, 2),
                    "tok_per_s": round(tok_s, 2),
                    "gen_ids_head": gen_toks[:20],
                }
                print(
                    f"[K1.4 Prompt {name}] gen={len(gen_toks)} eos={hit_eos} "
                    f"{ms_tok:.2f} ms/tok ({tok_s:.2f} tok/s)",
                    flush=True,
                )

            # --- Pure steady-state 100-token decode timing (greedy & sampled) ---
            for mode_name, ret_lg in (("greedy", False), ("sampled_logits", True)):
                runner.reset_states()
                tok = prompt_ids[0]
                for pos in range(5):
                    tok, _, _ = runner.step(tok, pos, return_logits=ret_lg)
                ttnn.synchronize_device(md)
                ts = time.perf_counter()
                for pos in range(5, 105):
                    tok, _, _ = runner.step(tok, pos, return_logits=ret_lg)
                ttnn.synchronize_device(md)
                dt = time.perf_counter() - ts
                ms_tok = dt * 1000.0 / 100.0
                tok_s = 100.0 / dt
                results["steady_state_100"][mode_name] = {
                    "ms_per_tok": round(ms_tok, 2),
                    "tok_per_s": round(tok_s, 2),
                }
                print(f"[K1.4 Steady-State 100 ({mode_name})] {ms_tok:.2f} ms/tok ({tok_s:.2f} tok/s)", flush=True)

        finally:
            runner.close()
            model.deallocate()

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
