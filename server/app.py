"""Minimal OpenAI-compatible HTTP server for NemoChonk-Nano-95B on 2x P300c (4 Blackhole chips).

Features:
  - Bound to 127.0.0.1 only (enforced by start_server.sh); one request at a time (strict lock).
  - DeviceSession lifecycle (clean SIGTERM close, zero allocations under active traces).
  - K1 custom MoE mega-trace + MTP speculative decode (K=1 greedy default, K=3 sampled default,
    or K=0 plain M=1 via extra_body={"spec_k": 0}) with exact min_p=0.005 sampling.
  - Prefix reuse with full 32-layer GDP state snapshot + DSA/MTP KV ownership assertions
    (toggleable per-request via extra_body={"prefix_reuse": false}).
  - Reports server-side timings (tokenize, prefill, ttft, decode, cycles, tok/cycle, tok/s,
    prefix_reused_tokens) in response JSON under `timings`.
"""
from __future__ import annotations

import math
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import ttnn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.mtp import MTPHeadTT
from nemochonk_tt.ops import rep_mapper
from nemochonk_tt.spec_runner import NemoChonkSpecRunner
from nemochonk_tt.spec_sample import (
    filter_logits_to_probs,
    sample_from_probs,
    verify_draft_sampled,
    verify_draft_sampled_sparse,
)
from nemochonk_tt.tekken_fast import FastTekkenV15

MODEL_DIR = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")
MAX_SEQ_LEN = int(os.environ.get("NEMOCHONK_MAX_SEQ_LEN", "4096"))
PREFILL_CHUNKED_CROSSOVER = int(os.environ.get("NEMOCHONK_PREFILL_CROSSOVER", "65"))
PREFILL_CHUNK_SIZE = int(os.environ.get("NEMOCHONK_PREFILL_CHUNK_SIZE", "2048"))
PREFILL_LARGE_CHUNK_SIZE = int(os.environ.get("NEMOCHONK_PREFILL_LARGE_CHUNK_SIZE", "4096"))


def _choose_chunk_size(suffix_len: int) -> int:
    if suffix_len >= PREFILL_LARGE_CHUNK_SIZE and MAX_SEQ_LEN >= PREFILL_LARGE_CHUNK_SIZE:
        return PREFILL_LARGE_CHUNK_SIZE
    return PREFILL_CHUNK_SIZE
MODEL_NAME = "NemoChonk-Nano-95B-A7B-Preview"
EOS_ID = 2


@dataclass
class PrefixSnapshot:
    owner_tokens: Tuple[int, ...]
    length: int
    mtp_mask_pt: torch.Tensor
    last_h_norm: torch.Tensor  # [1, 1, 1, 3072] BF16 at pos = length - 1


class ChatMessage(BaseModel):
    role: str
    content: str = ""


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_NAME
    messages: List[ChatMessage] = Field(default_factory=list)
    prompt_token_ids: Optional[List[int]] = None
    max_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    min_p: float = 0.005
    seed: int = 42
    reasoning_effort: str = "medium"
    spec_k: Optional[int] = None        # None -> auto (K=1 greedy, K=3 sampled); 0 -> plain M=1
    prefix_reuse: bool = True
    force_decode_prefill: bool = False
    stream: bool = False


class _ServerState:
    sess: Optional[DeviceSession] = None
    model: Optional[NemoChonkModelTT] = None
    mtp: Optional[MTPHeadTT] = None
    runner: Optional[NemoChonkSpecRunner] = None
    tok: Optional[FastTekkenV15] = None
    lock: threading.Lock = threading.Lock()
    prefix_snap: Optional[PrefixSnapshot] = None
    requests_served: int = 0
    startup_s: float = 0.0


S = _ServerState()


def _snapshot_prefix(runner: NemoChonkSpecRunner, tokens: List[int], last_h_override: Optional[torch.Tensor] = None) -> PrefixSnapshot:
    """Capture all 32 GDP recurrent states ON DEVICE (zero D2H, zero allocation) + tiny MTP h_norm."""
    runner.snapshot_gdp_on_device()
    if last_h_override is not None:
        last_h = last_h_override.to(torch.bfloat16).reshape(1, 1, 1, 3072).contiguous()
    else:
        last_h = ttnn.to_torch(ttnn.get_device_tensors(runner.h_norm_m1)[0])[0, 0, :1, :].to(torch.bfloat16).reshape(1, 1, 1, 3072).contiguous()
    return PrefixSnapshot(
        owner_tokens=tuple(tokens),
        length=len(tokens),
        mtp_mask_pt=runner._mtp_mask_pt.clone(),
        last_h_norm=last_h,
    )


def _restore_prefix(runner: NemoChonkSpecRunner, snap: PrefixSnapshot, new_tokens: List[int]) -> None:
    """Restore GDP states ON DEVICE + DSA/MTP masks with strict ownership assertions (zero H2D, zero alloc)."""
    assert len(new_tokens) > snap.length, f"Cannot restore prefix len={snap.length} for prompt len={len(new_tokens)}"
    assert tuple(new_tokens[: snap.length]) == snap.owner_tokens, "Prefix ownership mismatch!"
    assert snap.length <= runner.max_seq_len, f"Snapshot len {snap.length} exceeds max_seq_len {runner.max_seq_len}"

    runner.restore_gdp_on_device(snap.length)
    for mi in runner.dsa_ids:
        runner.states[mi].cur_len = snap.length
        runner.states[mi]._host_synced_len = 0
    runner._mask_m1_pt.fill_(-1e9)
    runner._mask_m1_pt[0, 0, 0, : snap.length] = 0.0
    runner._mtp_mask_pt.copy_(snap.mtp_mask_pt)
    runner._mtp_mask_pt[0, 0, 0, snap.length - 1 :] = -1e9
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(snap.last_h_norm, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=runner.rep),
        runner.mtp_h_in,
    )
    ttnn.synchronize_device(runner.md)


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    S.tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    import signal
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    S.sess = DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=None)
    S.sess.__enter__()
    # Preserve uvicorn's SIGTERM handler so `stop_server.sh` (SIGTERM) triggers FastAPI lifespan shutdown cleanly
    signal.signal(signal.SIGTERM, prev_sigterm)
    try:
        md = S.sess.mesh_device
        bfp8_env = os.environ.get("NEMOCHONK_BFP8_CLASSES", "").strip()
        bfp8_classes = {c.strip() for c in bfp8_env.split(",") if c.strip()} if bfp8_env else None
        rep_shared = os.environ.get("NEMOCHONK_REP_SHARED_BFP8", "0").strip() == "1"
        q4_weights = os.environ.get("NEMOCHONK_Q4_WEIGHTS", "").strip() or None
        S.model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=MAX_SEQ_LEN,
            session=S.sess, use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=bfp8_classes, rep_shared_bfp8=rep_shared,
            q4_weights_path=q4_weights,
        )
        S.mtp = MTPHeadTT(
            md, S.model.store, S.model.params, S.model.cfgs,
            S.model.emb_w, S.model.lm_head_w, S.model.pc_lm_head,
            max_seq_len=MAX_SEQ_LEN, k1_cache_dir=K1_CACHE,
            use_bfp8=bool(bfp8_classes and "mtp_head" in bfp8_classes),
        )
        S.runner = NemoChonkSpecRunner(S.model, S.mtp, S.sess, max_seq_len=MAX_SEQ_LEN, verify_widths=(2, 4))
        # Warm chunked prefill kernel cache in DESCENDING order so the last warmup (64) ends with need_short=True
        # (keeping verify_m4_short / decode_m1_short captured for <=560ms short-prompt TTFT!)
        for warm_L in (4096, 2048, 1024, 512, 64):
            if warm_L <= MAX_SEQ_LEN - 4:
                S.runner.reset_states()
                S.runner.prefill_chunked_suffix(
                    [1] * warm_L,
                    mtp_next_tokens=[1] * (warm_L - 1),
                    chunk_size=_choose_chunk_size(warm_L),
                    return_last_h_norm=True,
                    compute_logits=True,
                    aligned_wy_split=True,
                )
        S.runner.reset_states()
        S.startup_s = round(time.perf_counter() - t0, 2)
        print(f"NemoChonk server READY in {S.startup_s}s (max_seq_len={MAX_SEQ_LEN}).", flush=True)
        yield
    finally:
        print("NemoChonk server shutting down cleanly...", flush=True)
        if S.runner is not None:
            S.runner.close()
        if S.mtp is not None:
            S.mtp.deallocate()
        if S.model is not None:
            S.model.deallocate()
        if S.sess is not None:
            S.sess.__exit__(None, None, None)


app = FastAPI(title="NemoChonk-Nano-95B Server", lifespan=lifespan)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "max_seq_len": MAX_SEQ_LEN,
        "startup_s": S.startup_s,
        "requests_served": S.requests_served,
        "prefix_cache_len": S.prefix_snap.length if S.prefix_snap is not None else 0,
    }


@app.get("/v1/models")
def list_models() -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest) -> Dict[str, Any]:
    if req.stream:
        raise HTTPException(status_code=400, detail="Streaming SSE not implemented in minimal server; set stream=false.")
    if S.runner is None or S.tok is None:
        raise HTTPException(status_code=503, detail="Server not initialized.")

    t_req0 = time.perf_counter()
    if req.prompt_token_ids is not None:
        prompt_ids = [int(x) for x in req.prompt_token_ids]
    else:
        if not req.messages:
            raise HTTPException(status_code=400, detail="Provide either messages or prompt_token_ids.")
        prompt_ids = S.tok.format_chat([m.model_dump() for m in req.messages], reasoning_effort=req.reasoning_effort)
    t_tok_s = time.perf_counter() - t_req0

    if len(prompt_ids) + req.max_tokens > MAX_SEQ_LEN:
        raise HTTPException(
            status_code=400,
            detail=f"prompt ({len(prompt_ids)}) + max_tokens ({req.max_tokens}) exceeds MAX_SEQ_LEN={MAX_SEQ_LEN}.",
        )
    if len(prompt_ids) < 2:
        raise HTTPException(status_code=400, detail="Prompt must have at least 2 tokens.")

    sampled = req.temperature > 0.0
    adaptive_k = False
    if req.spec_k is None or int(req.spec_k) == -1:
        adaptive_k = True
        K = 3
    else:
        K = int(req.spec_k)
        if K not in (0, 1, 2, 3):
            raise HTTPException(status_code=400, detail="spec_k must be in {-1 (adaptive), 0, 1, 2, 3}.")

    with S.lock:
        runner = S.runner
        gen = torch.Generator().manual_seed(req.seed)
        reused = 0
        t_pre0 = time.perf_counter()

        # Check prefix reuse (exact snapshot match with strict ownership assertion)
        t_pr0 = time.perf_counter()
        snap = S.prefix_snap
        if (
            req.prefix_reuse
            and snap is not None
            and len(prompt_ids) > snap.length
            and tuple(prompt_ids[: snap.length]) == snap.owner_tokens
        ):
            _restore_prefix(runner, snap, prompt_ids)
            reused = snap.length
            # Feed the boundary MTP KV step for pos = reused - 1 using prompt_ids[reused]
            if K > 0:
                runner.step_mtp_kv_only(prompt_ids[reused], reused - 1)
        else:
            runner.reset_states()
            reused = 0
        t_pr_ms = (time.perf_counter() - t_pr0) * 1000.0

        # Prefill suffix [reused .. len(prompt_ids) - 1]:
        # Above PREFILL_CHUNKED_CROSSOVER, run untraced prefill_chunked (releases traces, runs
        # chunked GDP/DSA/MoE + MTP KV prefill, recaptures traces preserving all state).
        # Below crossover (or when force_decode_prefill=True), run traced 4-row verify_m4 steps.
        cur_tok = -1
        last_lg = None
        snap_point = len(prompt_ids) - 1  # used only by decode_m4 path
        pos = reused
        full_suffix_len = len(prompt_ids) - reused
        prefill_path = "decode_m4"
        recap_ms = 0.0
        chunked_prefill_ms = 0.0
        snap_ms = 0.0
        pf_timers: Dict[str, float] = {
            "embed": 0.0, "wide_norm": 0.0, "gdp_32": 0.0, "dsa_8": 0.0,
            "dense_4": 0.0, "moe_28": 0.0, "lm_head": 0.0, "write_paged_kv": 0.0,
            "mtp_prefill": 0.0,
        }
        if (not req.force_decode_prefill) and full_suffix_len >= PREFILL_CHUNKED_CROSSOVER:
            prefill_path = "chunked"
            mtp_next = prompt_ids[reused + 1 :] if K > 0 else None
            t_cp0 = time.perf_counter()
            last_lg, last_h_pt, recap_s = runner.prefill_chunked_suffix(
                prompt_ids[reused:],
                mtp_next_tokens=mtp_next,
                chunk_size=_choose_chunk_size(full_suffix_len),
                return_last_h_norm=True,
                compute_logits=True,
                aligned_wy_split=True,
                timers=pf_timers,
            )
            recap_ms = recap_s * 1000.0
            chunked_prefill_ms = (time.perf_counter() - t_cp0) * 1000.0 - recap_ms
            cur_tok = int(last_lg.argmax().item())
            # Seed runner.h_norm_m1 so runner._set_mtp_h_from_m1() works seamlessly for MTP drafting
            h_dt = runner.h_norm_m1.dtype
            h_pt = last_h_pt.float() if h_dt == ttnn.float32 else last_h_pt.to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(h_pt, dtype=h_dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=runner.rep),
                runner.h_norm_m1,
            )
            pos = len(prompt_ids)
            t_sn0 = time.perf_counter()
            S.prefix_snap = _snapshot_prefix(runner, prompt_ids, last_h_override=last_h_pt)
            snap_ms = (time.perf_counter() - t_sn0) * 1000.0
        t_tail0 = time.perf_counter()
        while pos + 4 <= snap_point:
            # Leave at least 1 token before snap_point if we want snapshot at snap_point - 1,
            # or snapshot right after a 4-token batch that ends exactly at snap_point.
            runner.step_verify_M(prompt_ids[pos : pos + 4], pos, 4, return_logits=False)
            if K > 0:
                for r_i in range(4):
                    runner._set_mtp_h_from_verify(4, r_i)
                    runner.step_mtp_kv_only(prompt_ids[pos + r_i + 1], pos + r_i)
            pos += 4
            if pos == snap_point:
                t_sn0 = time.perf_counter()
                S.prefix_snap = _snapshot_prefix(runner, prompt_ids[:snap_point])
                snap_ms += (time.perf_counter() - t_sn0) * 1000.0
        while pos < len(prompt_ids):
            is_last = (pos == len(prompt_ids) - 1)
            cur_tok, last_lg = runner.step_m1(prompt_ids[pos], pos, return_logits=(is_last and sampled))
            if pos == snap_point - 1:
                t_sn0 = time.perf_counter()
                S.prefix_snap = _snapshot_prefix(runner, prompt_ids[:snap_point])
                snap_ms += (time.perf_counter() - t_sn0) * 1000.0
            if not is_last and K > 0:
                runner._set_mtp_h_from_m1()
                runner.step_mtp_kv_only(prompt_ids[pos + 1], pos)
            pos += 1
        tail_and_first_ms = (time.perf_counter() - t_tail0) * 1000.0 - (snap_ms if prefill_path == "decode_m4" else 0.0)
        t_pre_s = time.perf_counter() - t_pre0

        if sampled:
            p0 = filter_logits_to_probs(last_lg, temperature=req.temperature, top_p=req.top_p, min_p=req.min_p)
            cur_tok = sample_from_probs(p0, gen)

        ttft_s = time.perf_counter() - t_req0
        generated: List[int] = [cur_tok]
        cur_pos = len(prompt_ids)
        cycles = 0
        acc_hist: Dict[int, int] = {i: 0 for i in range(K + 1)} if K > 0 else {}

        t_dec0 = time.perf_counter()
        if cur_tok != EOS_ID and req.max_tokens > 1:
            if K == 0:
                # Plain M=1 decode
                while len(generated) < req.max_tokens and generated[-1] != EOS_ID:
                    nxt, lg = runner.step_m1(cur_tok, cur_pos, return_logits=sampled)
                    if sampled:
                        p = filter_logits_to_probs(lg, temperature=req.temperature, top_p=req.top_p, min_p=req.min_p)
                        nxt = sample_from_probs(p, gen)
                    generated.append(nxt)
                    cur_tok = nxt
                    cur_pos += 1
                    cycles += 1
            else:
                cur_K = K
                ema_acc = 0.72
                runner._set_mtp_h_from_m1()
                while len(generated) < req.max_tokens and generated[-1] != EOS_ID:
                    M = 2 if cur_K == 1 else 4
                    drafts: List[int] = []
                    d_in = cur_tok
                    for d_i in range(cur_K):
                        d_tok = runner.step_mtp(d_in, cur_pos - 1 + d_i)
                        drafts.append(d_tok)
                        if d_i + 1 < cur_K:
                            runner._chain_mtp_h()
                            d_in = d_tok

                    v_in = [cur_tok] + drafts
                    while len(v_in) < M:
                        v_in.append(EOS_ID)
                    use_fast_minp = (
                        sampled
                        and (req.min_p > 0.0)
                        and (req.temperature > 0.0)
                        and (req.temperature * (-math.log(req.min_p)) <= runner._minp_margin)
                    )
                    if use_fast_minp:
                        top1s, v_payload = runner.step_verify_M(v_in, cur_pos, M, return_minp=True)
                    else:
                        top1s, v_logits = runner.step_verify_M(v_in, cur_pos, M, return_logits=sampled)

                    if not sampled:
                        n_acc = 0
                        for d_i in range(cur_K):
                            if top1s[d_i] == drafts[d_i]:
                                n_acc += 1
                            else:
                                break
                        committed = drafts[:n_acc] + [top1s[n_acc]]
                    elif use_fast_minp and v_payload[0] == "sparse":
                        committed, n_acc = verify_draft_sampled_sparse(
                            drafts, v_payload[1][: cur_K + 1], gen,
                            temperature=req.temperature, top_p=req.top_p, min_p=req.min_p,
                        )
                    else:
                        lg_dense = v_payload[1] if use_fast_minp else v_logits
                        committed, n_acc = verify_draft_sampled(
                            drafts, lg_dense[: cur_K + 1], gen,
                            temperature=req.temperature, top_p=req.top_p, min_p=req.min_p,
                        )
                    acc_hist[n_acc] = acc_hist.get(n_acc, 0) + 1
                    cycles += 1
                    if adaptive_k:
                        ema_acc = 0.75 * ema_acc + 0.25 * (n_acc / float(cur_K))
                        if cur_K == 3 and ema_acc < 0.58:
                            cur_K = 1
                        elif cur_K == 1 and ema_acc >= 0.68:
                            cur_K = 3

                    if n_acc < M - 1:
                        runner.rollback_gdp(n_acc)

                    stop = False
                    for tok_i in committed:
                        generated.append(tok_i)
                        if tok_i == EOS_ID or len(generated) >= req.max_tokens:
                            stop = True
                            break
                    if stop:
                        break

                    runner._mtp_mask_pt[0, 0, 0, cur_pos + n_acc :] = -1e9
                    runner._set_mtp_h_from_verify(M, n_acc)
                    cur_tok = committed[-1]
                    cur_pos += n_acc + 1

        t_dec_s = time.perf_counter() - t_dec0
        S.requests_served += 1

    # Split thinking vs final answer and decode text
    think_ids, final_ids = S.tok.split_thinking_and_final(generated)
    content_full = S.tok.decode(generated, skip_special_tokens=True)
    reasoning_text = S.tok.decode(think_ids, skip_special_tokens=True)
    final_text = S.tok.decode(final_ids, skip_special_tokens=True)
    n_gen = len(generated)
    n_dec = max(n_gen - 1, 0)
    total_s = time.perf_counter() - t_req0

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": final_text if final_ids else content_full,
                    "reasoning_content": reasoning_text,
                },
                "finish_reason": "stop" if (generated and generated[-1] == EOS_ID) else "length",
            }
        ],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": n_gen,
            "thinking_tokens": len(think_ids),
            "final_tokens": len(final_ids),
            "total_tokens": len(prompt_ids) + n_gen,
            "prefix_reused_tokens": reused,
        },
        "token_ids": generated,
        "timings": {
            "spec_k": K,
            "sampled": sampled,
            "prefill_path": prefill_path,
            "trace_recapture_ms": round(recap_ms, 2),
            "timeline": {
                "tokenize_ms": round(t_tok_s * 1000.0, 2),
                "prefix_or_reset_ms": round(t_pr_ms, 2),
                "chunked_prefill_ms": round(chunked_prefill_ms, 2),
                "trace_recapture_ms": round(recap_ms, 2),
                "snapshot_prefix_ms": round(snap_ms, 2),
                "tail_and_first_tok_ms": round(tail_and_first_ms, 2),
                "prefill_breakdown_ms": {k: round(v * 1000.0, 2) for k, v in pf_timers.items()},
            },
            "tokenize_ms": round(t_tok_s * 1000.0, 2),
            "prefill_ms": round(t_pre_s * 1000.0, 2),
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "decode_ms": round(t_dec_s * 1000.0, 2),
            "total_ms": round(total_s * 1000.0, 2),
            "cycles": cycles,
            "tok_per_cycle": round(n_dec / max(cycles, 1), 3) if cycles else 0.0,
            "accepted_hist": acc_hist,
            "decode_tok_s": round(n_dec / t_dec_s, 2) if t_dec_s > 0 and n_dec > 0 else 0.0,
            "wall_gen_tok_s": round(n_gen / max(t_dec_s, 1e-6), 2) if t_dec_s > 0 else 0.0,
        },
    }
