# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Canonical TTModelAdapter for NemoChonk-Nano-95B-A7B-Preview on 4x Blackhole (TP=4)."""
from __future__ import annotations

import math
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import ttnn

from ttmx.core.scheduler import select_batch_bucket
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.backend.ttnn import ChipLockManager, DeviceSession
from ttmx.blocks import sampling as _sampling
from ttmx.core.interfaces import (
    DeviceGroup,
    MemoryPlan,
    ModelInfo,
    SamplingConfig,
    StateSnapshot,
    StepCmd,
    StepResult,
    TTModelAdapter,
)

EOS_ID = 2
MODEL_ID = "NemoChonk-Nano-95B-A7B-Preview"
PREFILL_CHUNKED_CROSSOVER = 65
PREFILL_CHUNK_SIZE = 2048
PREFILL_LARGE_CHUNK_SIZE = 4096
DEFAULT_BFP8_CLASSES = frozenset({
    "lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn",
    "dsa_proj", "latent_proj", "gdp_wo", "router_gate", "mtp_head",
})
DEFAULT_Q4_WEIGHTS_CANDIDATES = (
    "/opt/q4_nonexpert_bfp8.pt",
    "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt",
)


@dataclass
class _NemoPrefixPayload:
    mtp_mask_pt: torch.Tensor
    last_h_norm: torch.Tensor  # [1, 1, 1, 3072] BF16


@dataclass
class _SlotDecodeState:
    gen: Optional[torch.Generator] = None
    cur_k: int = 3
    adaptive_k: bool = True
    ema_acc: float = 0.72
    mtp_h_primed: bool = False
    sampling: SamplingConfig = SamplingConfig()


class NemoChonkAdapter(TTModelAdapter):
    """Wraps our verified NemoChonk runtime behind TTModelAdapter (single source of truth)."""

    def __init__(
        self,
        model_dir: Path | str,
        stock_cache: str,
        k1_cache: str,
        max_seq_len: int = 32768,
        device_group: Optional[DeviceGroup] = None,
        lock_mode: str = "self",
        bfp8_classes: Optional[set[str]] = None,
        rep_shared_bfp8: bool = False,
        q4_weights_path: Optional[str] = None,
        warmup: bool = True,
        max_slots: int = 1,
        precision: Optional[str] = None,
    ) -> None:
        eff_prec = (precision or os.environ.get("NEMOCHONK_PRECISION", "bfp8")).strip().lower()
        if eff_prec not in ("bfp8", "release"):
            raise ValueError(f"Unsupported NemoChonk precision {eff_prec!r}; expected 'bfp8' or 'release'")
        self.precision = eff_prec

        if bfp8_classes is None:
            env_bfp8 = os.environ.get("NEMOCHONK_BFP8_CLASSES", "").strip()
            if env_bfp8:
                bfp8_classes = {c.strip() for c in env_bfp8.split(",") if c.strip()}
            elif eff_prec == "bfp8":
                bfp8_classes = set(DEFAULT_BFP8_CLASSES)
        if q4_weights_path is None:
            env_q4 = os.environ.get("NEMOCHONK_Q4_WEIGHTS", "").strip()
            if env_q4:
                q4_weights_path = env_q4
            elif eff_prec == "bfp8":
                for cand in DEFAULT_Q4_WEIGHTS_CANDIDATES:
                    if Path(cand).is_file():
                        q4_weights_path = cand
                        break
        if max_slots == 1:
            env_slots = os.environ.get("NEMOCHONK_MAX_SLOTS", "").strip()
            if env_slots.isdigit() and int(env_slots) > 1:
                max_slots = int(env_slots)

        self.model_dir = Path(model_dir)
        self.stock_cache = stock_cache
        self.k1_cache = k1_cache
        self.max_seq_len = int(max_seq_len)
        self.max_slots = max(1, int(max_slots))
        self.device_group = device_group or DeviceGroup.p300x2()
        self._lock_mgr = ChipLockManager(self.device_group.chip_ids, lock_mode=lock_mode)  # type: ignore[arg-type]
        self._lock_mgr.acquire()

        t0 = time.perf_counter()
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        self.sess = DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=None)
        self.sess.__enter__()
        signal.signal(signal.SIGTERM, prev_sigterm)

        md = self.sess.mesh_device
        self.model = NemoChonkModelTT(
            md,
            self.model_dir,
            cache_dir=self.stock_cache,
            max_seq_len=self.max_seq_len,
            session=self.sess,
            use_k1=True,
            k1_cache_dir=self.k1_cache,
            bfp8_classes=bfp8_classes,
            rep_shared_bfp8=rep_shared_bfp8,
            q4_weights_path=q4_weights_path,
        )
        self._batched: Optional[NemoChonkBatchedRunner] = None
        self._slot_prefill_states: Dict[int, dict] = {}
        if self.max_slots > 1:
            self.runner = None
            self.mtp = None
            slot_ctx = min(self.max_seq_len, 33024)
            self.max_seq_len = slot_ctx
            if warmup:
                # Warm prefill_chunked(4096) + sparse C=512 (>2048) BEFORE batched trace capture so solo 8K/32K and concurrent prefill have zero JIT spike!
                st_w = self.model.init_states(max_seq_len=min(slot_ctx, 5120))
                prefill_chunked(self.model, [1] * 4096, st_w, chunk_size=4096, session=self.sess, sync_final_device_state=False, compute_logits=False, aligned_wy_split=True)
                prefill_chunked(self.model, [1] * 512, st_w, chunk_size=512, session=self.sess, sync_final_device_state=True, compute_logits=True, aligned_wy_split=True)
                self.model.free_states(st_w)
            buckets = tuple(b for b in (2, 4, 8) if b <= max(2, self.max_slots))
            self._batched = NemoChonkBatchedRunner(
                self.model, self.sess, max_slots=self.max_slots, slot_ctx_len=slot_ctx, batch_buckets=buckets,
            )
            self._slot_state: Dict[int, _SlotDecodeState] = {s: _SlotDecodeState() for s in range(self.max_slots)}
        else:
            self.mtp = MTPHeadTT(
                md,
                self.model.store,
                self.model.params,
                self.model.cfgs,
                self.model.emb_w,
                self.model.lm_head_w,
                self.model.pc_lm_head,
                max_seq_len=self.max_seq_len,
                k1_cache_dir=self.k1_cache,
                use_bfp8=bool(bfp8_classes and "mtp_head" in bfp8_classes),
            )
            self.runner = NemoChonkSpecRunner(
                self.model,
                self.mtp,
                self.sess,
                max_seq_len=self.max_seq_len,
                verify_widths=(2, 4),
            )
            self._slot_state = {0: _SlotDecodeState()}
        self._closed = False

        if warmup and self._batched is None:
            for warm_L in (4096, 2048, 1024, 512, 64):
                if warm_L <= self.max_seq_len - 4:
                    self.runner.reset_states()
                    self.runner.prefill_chunked_suffix(
                        [1] * warm_L,
                        mtp_next_tokens=[1] * (warm_L - 1),
                        chunk_size=self._choose_chunk_size(warm_L),
                        return_last_h_norm=True,
                        compute_logits=True,
                        aligned_wy_split=True,
                    )
            self.runner.reset_states()

        self.startup_s = round(time.perf_counter() - t0, 2)

    def _choose_chunk_size(self, suffix_len: int) -> int:
        if suffix_len >= PREFILL_LARGE_CHUNK_SIZE and self.max_seq_len >= PREFILL_LARGE_CHUNK_SIZE:
            return PREFILL_LARGE_CHUNK_SIZE
        return PREFILL_CHUNK_SIZE

    def describe(self) -> ModelInfo:
        return ModelInfo(
            model_id=MODEL_ID,
            vocab_size=262144,
            eos_token_ids=(EOS_ID,),
            max_ctx=self.max_seq_len,
            kv_block_size=64,
            n_kv_layers=8,
            has_mtp=True,
            max_draft_k=3,
            has_vision=False,
            dram_weights_bytes=int(99.6 * (1024**3)),
        )

    def plan_memory(self, device_group: DeviceGroup, max_seqs: int, max_ctx: int) -> MemoryPlan:
        n = device_group.n_chips
        weights_per_chip = int(99.6 * (1024**3)) // n
        state_per_slot = int(49.5 * (1024**2))
        kv_per_block = 288 * 1024
        trace_bytes = 512 * (1024**2)
        num_blocks = max(64, (max_ctx + 63) // 64 + max_seqs)
        used = weights_per_chip + max_seqs * state_per_slot + num_blocks * kv_per_block + trace_bytes
        margin = device_group.geometry.dram_bytes_allocatable - used
        if margin < 0:
            raise RuntimeError(f"NemoChonk MemoryPlan exceeds chip DRAM by {-margin / (1024**3):.2f} GiB")
        return MemoryPlan(
            n_chips=n,
            weights_bytes_per_chip=weights_per_chip,
            state_bytes_per_slot_per_chip=state_per_slot,
            kv_bytes_per_block_per_chip=kv_per_block,
            trace_region_bytes=trace_bytes,
            max_slots=max_seqs,
            num_kv_blocks=num_blocks,
            free_margin_bytes_per_chip=margin,
        )

    def _free_gdp_only_states(self, st_pf: Dict[int, object]) -> None:
        for blk in self.model.blocks:
            if blk.mixer_type == "M":
                st = st_pf.get(blk.mixer_idx)
                if st is not None:
                    st.S.deallocate(True)
                    st.conv_packed.deallocate(True)

    def reset_slot(self, slot: int) -> None:
        if self._batched is not None:
            st = self._slot_prefill_states.pop(slot, None)
            if st is not None:
                self._free_gdp_only_states(st)
            self._batched.zero_slot(slot)
            self._slot_state[slot] = _SlotDecodeState()
            return
        if slot != 0:
            raise NotImplementedError("Single-slot NemoChonkAdapter supports slot 0 only; pass max_slots>1 for batched")
        self.runner.reset_states()
        self._slot_state[slot] = _SlotDecodeState()

    def ensure_short_traces(self) -> None:
        if self.runner._short_kv_len is not None and "decode_m1_short" not in self.sess._captured_traces:
            self.sess.release_all_traces()
            self.runner.recapture_traces(preserve_state=False, need_short=True)

    def capture_state(
        self,
        slot: int,
        owner_tokens: Tuple[int, ...],
        last_h_override: Optional[torch.Tensor] = None,
        skip_gdp_snap: bool = False,
    ) -> StateSnapshot:
        if not skip_gdp_snap:
            self.runner.snapshot_gdp_on_device()
        if last_h_override is not None:
            last_h = last_h_override.to(torch.bfloat16).reshape(1, 1, 1, 3072).contiguous()
        else:
            last_h = (
                ttnn.to_torch(ttnn.get_device_tensors(self.runner.h_norm_m1)[0])[0, 0, :1, :]
                .to(torch.bfloat16)
                .reshape(1, 1, 1, 3072)
                .contiguous()
            )
        payload = _NemoPrefixPayload(mtp_mask_pt=self.runner._mtp_mask_pt.clone(), last_h_norm=last_h)
        return StateSnapshot(length=len(owner_tokens), owner_tokens=owner_tokens, payload=payload, nbytes=last_h.nbytes)

    def restore_state(self, slot: int, snap: StateSnapshot, new_tokens: Sequence[int], spec_k: int = -1) -> None:
        assert len(new_tokens) > snap.length
        assert tuple(new_tokens[: snap.length]) == snap.owner_tokens, "Prefix ownership mismatch!"
        payload: _NemoPrefixPayload = snap.payload
        self.runner.restore_gdp_on_device(snap.length)
        for mi in self.runner.dsa_ids:
            self.runner.states[mi].cur_len = snap.length
            self.runner.states[mi]._host_synced_len = 0
        self.runner._mask_m1_pt.fill_(-1e9)
        self.runner._mask_m1_pt[0, 0, 0, : snap.length] = 0.0
        self.runner._mtp_mask_pt.copy_(payload.mtp_mask_pt)
        self.runner._mtp_mask_pt[0, 0, 0, snap.length - 1 :] = -1e9
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(payload.last_h_norm, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.runner.rep),
            self.runner.mtp_h_in,
        )
        ttnn.synchronize_device(self.runner.md)
        if spec_k != 0:
            self.runner.step_mtp_kv_only(int(new_tokens[snap.length]), snap.length - 1)

    def prefill_chunk(
        self,
        slot: int,
        token_ids: Sequence[int],
        start_pos: int,
        block_table: Sequence[int],
        sampling: SamplingConfig,
        *,
        is_final: bool = True,
        full_prompt_ids: Optional[Sequence[int]] = None,
        snapshot_cb: Optional[Callable[[int, StateSnapshot], None]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        if self._batched is not None:
            t_pre0 = time.perf_counter()
            toks_chunk = list(token_ids)
            sampled = sampling.temperature > 0.0
            recap_ms = 0.0
            chunked_prefill_ms = 0.0
            full_len = len(full_prompt_ids) if full_prompt_ids is not None else (start_pos + len(toks_chunk))
            if full_len <= 48:
                B_pre = select_batch_bucket(max(2, slot + 1), self._batched.batch_buckets)
                recap_ms = self._batched.ensure_trace(B_pre) * 1000.0
                if start_pos == 0:
                    self._batched.zero_slot(slot)
                cur_tok = -1
                last_lg = None
                for i, tid in enumerate(toks_chunk):
                    pos_i = start_pos + i
                    is_last = is_final and (i == len(toks_chunk) - 1)
                    sids = [-1] * B_pre; sids[slot] = slot
                    t_in = [0] * B_pre; t_in[slot] = tid
                    p_in = [0] * B_pre; p_in[slot] = pos_i
                    out_t, lg_b = self._batched.step_batched(B_pre, sids, t_in, p_in, return_logits=(is_last and sampled))
                    cur_tok = out_t[slot]
                    if is_last and sampled:
                        last_lg = lg_b[slot]
                if is_final and sampled and last_lg is not None:
                    p0 = _sampling.filter_logits_to_probs(last_lg, temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p)
                    cur_tok = _sampling.sample_position_keyed(p0, seed=sampling.seed, abs_pos=full_len - 1)
                return cur_tok, {
                    "prefill_path": "batched_traced",
                    "prefill_ms": (time.perf_counter() - t_pre0) * 1000.0,
                    "chunked_prefill_ms": 0.0,
                    "trace_recapture_ms": recap_ms,
                }

            self._batched.release_all_traces()
            t_cp0 = time.perf_counter()
            if start_pos == 0 or slot not in self._slot_prefill_states:
                old = self._slot_prefill_states.pop(slot, None)
                if old is not None:
                    self._free_gdp_only_states(old)
                self._batched.zero_slot(slot)
                # Reuse slot's persistent DSA KV cache directly in-place (zero 258 MB temp KV alloc/copy!)
                st_new: Dict[int, object] = {}
                for blk in self.model.blocks:
                    mi = blk.mixer_idx
                    if blk.mixer_type == "M":
                        st_new[mi] = self.model.mixers[mi].init_state()
                    else:
                        st_new[mi] = self._batched.dsa_states[slot][mi]
                self._slot_prefill_states[slot] = st_new
            st_pf = self._slot_prefill_states[slot]
            lg = prefill_chunked(
                self.model, toks_chunk, st_pf,
                chunk_size=min(len(toks_chunk), 4096),
                session=self.sess,
                sync_final_device_state=is_final,
                compute_logits=is_final,
                aligned_wy_split=True,
            )
            chunked_prefill_ms = (time.perf_counter() - t_cp0) * 1000.0
            cur_tok = -1
            if is_final:
                self._batched.load_slot_from_states(slot, st_pf, copy_dsa=False)
                self._free_gdp_only_states(st_pf)
                self._slot_prefill_states.pop(slot, None)
                if sampled:
                    p0 = _sampling.filter_logits_to_probs(lg.float(), temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p)
                    cur_tok = _sampling.sample_position_keyed(p0, seed=sampling.seed, abs_pos=start_pos + len(toks_chunk) - 1)
                else:
                    cur_tok = int(lg.argmax().item())
            return cur_tok, {
                "prefill_path": "batched_chunked",
                "prefill_ms": (time.perf_counter() - t_pre0) * 1000.0,
                "chunked_prefill_ms": chunked_prefill_ms,
                "trace_recapture_ms": recap_ms,
            }

        if slot != 0:
            raise NotImplementedError("Single-slot NemoChonkAdapter supports slot 0 only")

        prompt_ids = list(full_prompt_ids) if full_prompt_ids is not None else list(token_ids)
        reused = int(start_pos)
        full_suffix_len = len(prompt_ids) - reused
        sampled = sampling.temperature > 0.0
        adaptive_k = (sampling.spec_k < 0)
        K = 3 if adaptive_k else int(sampling.spec_k)

        st = _SlotDecodeState(
            gen=torch.Generator().manual_seed(sampling.seed),
            cur_k=K,
            adaptive_k=adaptive_k,
            ema_acc=0.72,
            mtp_h_primed=False,
            sampling=sampling,
        )
        self._slot_state[slot] = st

        t_pre0 = time.perf_counter()
        cur_tok = -1
        last_lg = None
        snap_point = len(prompt_ids) - 1
        pos = reused
        prefill_path = "decode_m4"
        recap_ms = 0.0
        chunked_prefill_ms = 0.0

        if full_suffix_len < PREFILL_CHUNKED_CROSSOVER and len(prompt_ids) < 2048:
            self.ensure_short_traces()

        if full_suffix_len >= PREFILL_CHUNKED_CROSSOVER:
            prefill_path = "chunked"
            mtp_next = prompt_ids[reused + 1 :] if K > 0 else None
            t_cp0 = time.perf_counter()
            last_lg, last_h_pt, recap_s = self.runner.prefill_chunked_suffix(
                prompt_ids[reused:],
                mtp_next_tokens=mtp_next,
                chunk_size=self._choose_chunk_size(full_suffix_len),
                return_last_h_norm=True,
                compute_logits=True,
                aligned_wy_split=True,
                snapshot_gdp=(snapshot_cb is not None),
            )
            recap_ms = recap_s * 1000.0
            chunked_prefill_ms = (time.perf_counter() - t_cp0) * 1000.0 - recap_ms
            cur_tok = int(last_lg.argmax().item())
            h_dt = self.runner.h_norm_m1.dtype
            h_pt = last_h_pt.float() if h_dt == ttnn.float32 else last_h_pt.to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(h_pt, dtype=h_dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.runner.rep),
                self.runner.h_norm_m1,
            )
            pos = len(prompt_ids)
            if snapshot_cb is not None:
                snapshot_cb(
                    len(prompt_ids),
                    self.capture_state(slot, tuple(prompt_ids), last_h_override=last_h_pt, skip_gdp_snap=True),
                )

        while pos + 4 <= snap_point:
            self.runner.step_verify_M(prompt_ids[pos : pos + 4], pos, 4, return_logits=False)
            if K > 0:
                for r_i in range(4):
                    self.runner._set_mtp_h_from_verify(4, r_i)
                    self.runner.step_mtp_kv_only(prompt_ids[pos + r_i + 1], pos + r_i)
            pos += 4
            if pos == snap_point and snapshot_cb is not None:
                snapshot_cb(snap_point, self.capture_state(slot, tuple(prompt_ids[:snap_point])))

        while pos < len(prompt_ids):
            is_last = (pos == len(prompt_ids) - 1)
            cur_tok, last_lg = self.runner.step_m1(prompt_ids[pos], pos, return_logits=(is_last and sampled))
            if pos == snap_point - 1 and snapshot_cb is not None:
                snapshot_cb(snap_point, self.capture_state(slot, tuple(prompt_ids[:snap_point])))
            if not is_last and K > 0:
                self.runner._set_mtp_h_from_m1()
                self.runner.step_mtp_kv_only(prompt_ids[pos + 1], pos)
            pos += 1

        if sampled:
            p0 = _sampling.filter_logits_to_probs(
                last_lg, temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p
            )
            cur_tok = _sampling.sample_position_keyed(p0, seed=sampling.seed, abs_pos=len(prompt_ids) - 1)

        return cur_tok, {
            "prefill_path": prefill_path,
            "prefill_ms": (time.perf_counter() - t_pre0) * 1000.0,
            "chunked_prefill_ms": chunked_prefill_ms,
            "trace_recapture_ms": recap_ms,
        }

    def decode_step(self, cmd: StepCmd) -> StepResult:
        if self._batched is not None:
            t0 = time.perf_counter()
            max_slot_needed = max(cmd.slot_ids) + 1
            B = select_batch_bucket(max(2, max_slot_needed), self._batched.batch_buckets)
            sids = [-1] * B
            tids = [0] * B
            poss = [0] * B
            any_sampled = any(s.temperature > 0.0 for s in cmd.sampling)
            for i, s in enumerate(cmd.slot_ids):
                sids[s] = s
                tids[s] = int(cmd.token_ids[i])
                poss[s] = int(cmd.logical_pos[i])
            out_toks, lgs = self._batched.step_batched(B, sids, tids, poss, return_logits=any_sampled)
            emitted: List[Tuple[int, ...]] = []
            for i, s in enumerate(cmd.slot_ids):
                sc = cmd.sampling[i] if i < len(cmd.sampling) else SamplingConfig()
                if sc.temperature > 0.0 and lgs is not None:
                    p0 = _sampling.filter_logits_to_probs(lgs[s], temperature=sc.temperature, top_p=sc.top_p, min_p=sc.min_p)
                    tok = _sampling.sample_position_keyed(p0, seed=sc.seed, abs_pos=int(cmd.logical_pos[i]))
                else:
                    tok = int(out_toks[s])
                emitted.append((tok,))
            return StepResult(
                slot_ids=tuple(cmd.slot_ids),
                emitted_tokens=tuple(emitted),
                drafted_counts=(0,) * len(cmd.slot_ids),
                accepted_counts=(0,) * len(cmd.slot_ids),
                next_draft_k=(0,) * len(cmd.slot_ids),
                device_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if len(cmd.slot_ids) != 1 or cmd.slot_ids[0] != 0:
            raise NotImplementedError("Single-slot NemoChonkAdapter supports slot 0 only")

        slot = cmd.slot_ids[0]
        cur_tok = int(cmd.token_ids[0])
        cur_pos = int(cmd.logical_pos[0])
        st = self._slot_state[slot]
        sampling = cmd.sampling[0] if cmd.sampling else st.sampling
        sampled = sampling.temperature > 0.0

        t0 = time.perf_counter()
        # LC1 MTP crossover guard (grounded in measured cycle costs from raw/lc1_missing_gates.json):
        #   <= 16K: K=1/3 adaptive faster than plain;
        #   16K..32K: K=1 faster than plain (48.4 vs 42.5 tok/s), K=3 break-even -> cap at K=1;
        #   >= 32K: fall back to plain M=1 (zero logit change).
        if st.adaptive_k and cur_pos >= 16384 and st.cur_k > 1:
            st.cur_k = 1
        mtp_crossover_plain = st.adaptive_k and (cur_pos >= 32768)
        if st.cur_k == 0 or cmd.mode == "plain" or mtp_crossover_plain:
            use_fast_minp_m1 = (
                sampled
                and (sampling.min_p > 0.0)
                and (sampling.temperature > 0.0)
                and (sampling.temperature * (-math.log(sampling.min_p)) <= self.runner._minp_margin)
            )
            if use_fast_minp_m1:
                nxt, m1_pay = self.runner.step_m1(cur_tok, cur_pos, return_minp=True)
                if m1_pay[0] == "sparse":
                    c_ids, c_vals = m1_pay[1]
                    ids_t, p_t = _sampling.filter_sparse_to_probs(
                        c_ids, c_vals, temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p
                    )
                    nxt = _sampling.sample_position_keyed_sparse(ids_t, p_t, seed=sampling.seed, abs_pos=cur_pos)
                else:
                    p = _sampling.filter_logits_to_probs(
                        m1_pay[1], temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p
                    )
                    nxt = _sampling.sample_position_keyed(p, seed=sampling.seed, abs_pos=cur_pos)
            else:
                nxt, lg = self.runner.step_m1(cur_tok, cur_pos, return_logits=sampled)
                if sampled:
                    p = _sampling.filter_logits_to_probs(
                        lg, temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p
                    )
                    nxt = _sampling.sample_position_keyed(p, seed=sampling.seed, abs_pos=cur_pos)
            return StepResult(
                slot_ids=(slot,),
                emitted_tokens=((nxt,),),
                drafted_counts=(0,),
                accepted_counts=(0,),
                next_draft_k=(0,),
                device_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if not st.mtp_h_primed:
            self.runner._set_mtp_h_from_m1()
            st.mtp_h_primed = True

        cur_K = st.cur_k
        M = 2 if cur_K == 1 else 4
        drafts: List[int] = []
        d_in = cur_tok
        for d_i in range(cur_K):
            d_tok = self.runner.step_mtp(d_in, cur_pos - 1 + d_i)
            drafts.append(d_tok)
            if d_i + 1 < cur_K:
                self.runner._chain_mtp_h()
                d_in = d_tok

        v_in = [cur_tok] + drafts
        while len(v_in) < M:
            v_in.append(EOS_ID)

        use_fast_minp = (
            sampled
            and (sampling.min_p > 0.0)
            and (sampling.temperature > 0.0)
            and (sampling.temperature * (-math.log(sampling.min_p)) <= self.runner._minp_margin)
        )
        if use_fast_minp:
            top1s, v_payload = self.runner.step_verify_M(v_in, cur_pos, M, return_minp=True)
        else:
            top1s, v_logits = self.runner.step_verify_M(v_in, cur_pos, M, return_logits=sampled)

        if not sampled:
            n_acc = 0
            for d_i in range(cur_K):
                if top1s[d_i] == drafts[d_i]:
                    n_acc += 1
                else:
                    break
            committed = drafts[:n_acc] + [top1s[n_acc]]
        elif use_fast_minp and v_payload[0] == "sparse":
            committed, n_acc = _sampling.verify_draft_position_keyed_sparse(
                drafts, v_payload[1][: cur_K + 1], seed=sampling.seed, start_pos=cur_pos,
                temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p,
            )
        else:
            lg_dense = v_payload[1] if use_fast_minp else v_logits
            committed, n_acc = _sampling.verify_draft_position_keyed(
                drafts, lg_dense[: cur_K + 1], seed=sampling.seed, start_pos=cur_pos,
                temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p,
            )

        if st.adaptive_k:
            st.ema_acc = 0.75 * st.ema_acc + 0.25 * (n_acc / float(cur_K))
            if st.cur_k == 3 and st.ema_acc < 0.58:
                st.cur_k = 1
            elif st.cur_k == 1 and st.ema_acc >= 0.68:
                st.cur_k = 3

        if n_acc < M - 1:
            self.runner.rollback_gdp(n_acc)

        self.runner._mtp_mask_pt[0, 0, 0, cur_pos + n_acc :] = -1e9
        self.runner._set_mtp_h_from_verify(M, n_acc)

        return StepResult(
            slot_ids=(slot,),
            emitted_tokens=(tuple(committed),),
            drafted_counts=(cur_K,),
            accepted_counts=(n_acc,),
            next_draft_k=(st.cur_k,),
            device_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def release_traces(self) -> None:
        if getattr(self, "_batched", None) is not None and not self._closed:
            self._batched.release_all_traces()
        if getattr(self, "runner", None) is not None and not self._closed:
            self.runner.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if getattr(self, "_batched", None) is not None:
                self._batched.close()
            if getattr(self, "runner", None) is not None:
                self.runner.close()
            if getattr(self, "mtp", None) is not None:
                self.mtp.deallocate()
            if getattr(self, "model", None) is not None:
                self.model.deallocate()
            if getattr(self, "sess", None) is not None:
                self.sess.__exit__(None, None, None)
        finally:
            self._lock_mgr.release()
