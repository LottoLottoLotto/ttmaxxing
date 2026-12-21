#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3a Step 1 CPU/Fake-Backend tests: B in {1,2,4,8} batch buckets, DRR tenant fairness,
concurrent prefill 512-tok cap, and 5-schedule no-timing-dependence invariance."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.backend.fake.adapter import FakeModelAdapter
from ttmx.core.interfaces import SamplingConfig, StepCmd
from ttmx.core.scheduler import HybridScheduler, ScheduledRequest, plan_step, select_batch_bucket


def test_batch_buckets_and_concurrent_prefill_cap() -> None:
    assert select_batch_bucket(0) == 0
    assert select_batch_bucket(1) == 1
    assert select_batch_bucket(2) == 2
    assert select_batch_bucket(3) == 4
    assert select_batch_bucket(4) == 4
    assert select_batch_bucket(5) == 8
    assert select_batch_bucket(8) == 8

    # 3 decoding requests + 1 prefilling request (4096 tokens remaining)
    reqs = [
        ScheduledRequest("d0", "t1", [1, 2, 3], 16, SamplingConfig(), slot=0, prefill_pos=3),
        ScheduledRequest("d1", "t1", [1, 2, 3], 16, SamplingConfig(), slot=1, prefill_pos=3),
        ScheduledRequest("d2", "t2", [1, 2, 3], 16, SamplingConfig(), slot=2, prefill_pos=3),
        ScheduledRequest("p0", "t3", list(range(4096)), 16, SamplingConfig(), slot=3, prefill_pos=0),
    ]
    # Decode turn picks bucket 4 for 3 active decoding slots
    sp_dec = plan_step(
        reqs, decode_turns_since_prefill=0, decode_steps_per_prefill_chunk=4,
        chunk_align=2048, solo_large_chunk=4096, max_seq_len=33024, chunk_align_concurrent=512,
    )
    assert sp_dec.kind == "decode"
    assert sp_dec.slot_ids == (0, 1, 2)
    assert sp_dec.batch_bucket == 4

    # When prefill turn triggers with active decode, chunk is capped to 512 (p99 ITL <= 600 ms)
    sp_pf = plan_step(
        reqs, decode_turns_since_prefill=4, decode_steps_per_prefill_chunk=4,
        chunk_align=2048, solo_large_chunk=4096, max_seq_len=33024, chunk_align_concurrent=512,
    )
    assert sp_pf.kind == "prefill"
    assert sp_pf.slot_ids == (3,)
    assert sp_pf.chunk_sizes == (512,)
    assert sp_pf.batch_bucket == 1

    # Solo prefill (no active decode) gets full 4096 chunk
    sp_solo = plan_step(
        [reqs[3]], decode_turns_since_prefill=0, decode_steps_per_prefill_chunk=4,
        chunk_align=2048, solo_large_chunk=4096, max_seq_len=33024, chunk_align_concurrent=512,
    )
    assert sp_solo.kind == "prefill"
    assert sp_solo.chunk_sizes == (4096,)


def test_drr_tenant_fairness() -> None:
    sched = HybridScheduler(max_slots=4)
    # Tenant A floods 6 requests, Tenant B submits 2
    for i in range(6):
        sched.submit(ScheduledRequest(f"a{i}", "tenant_a", [10, 20], 8, SamplingConfig()))
    for i in range(2):
        sched.submit(ScheduledRequest(f"b{i}", "tenant_b", [10, 20], 8, SamplingConfig()))

    kind, admitted = sched.next_turn()
    assert kind == "prefill"
    tenants_active = [r.tenant_id for r in sched.active.values()]
    # Both tenant_a (2 slots) and tenant_b (2 slots) admitted — tenant_b NOT starved!
    assert tenants_active.count("tenant_a") == 2, f"Expected 2 tenant_a, got {tenants_active}"
    assert tenants_active.count("tenant_b") == 2, f"Expected 2 tenant_b, got {tenants_active}"


def test_five_schedule_no_timing_dependence() -> None:
    """Core exactness contract: same request under 5 different schedules/loads/cache states
    must produce 100% identical tokens."""
    prompt = [101, 202, 303, 404, 505, 606, 707, 808]
    n_gen = 24
    sampling = SamplingConfig(temperature=0.7, min_p=0.05, seed=12345)

    def run_solo() -> list[int]:
        ad = FakeModelAdapter(max_seq_len=4096)
        ad.reset_slot(0)
        first, _ = ad.prefill_chunk(0, prompt, start_pos=0, block_table=(0,), sampling=sampling)
        out = [first]
        for i in range(1, n_gen):
            r = ad.decode_step(
                StepCmd(
                    mode="decode",
                    slot_ids=(0,),
                    token_ids=(out[-1],),
                    logical_pos=(len(prompt) + i - 1,),
                    block_tables=((0,),),
                    sampling=(sampling,),
                )
            )
            out.extend(r.emitted_tokens[0])
        return out[:n_gen]

    ref_tokens = run_solo()

    def run_in_batch(target_slot: int, batch_size: int, drop_neighbour_at: int = -1, use_prefix_snap: bool = False) -> list[int]:
        ad = FakeModelAdapter(max_seq_len=4096)
        active_slots = list(range(batch_size))
        seqs = {s: ([1000 + s * 17 + k for k in range(6 + s)] if s != target_slot else list(prompt)) for s in active_slots}
        outs = {s: [] for s in active_slots}

        for s in active_slots:
            ad.reset_slot(s)

        if use_prefix_snap:
            ad.prefill_chunk(target_slot, prompt[:4], start_pos=0, block_table=(target_slot,), sampling=sampling)
            snap = ad.capture_state(target_slot, tuple(prompt[:4]))
            ad.reset_slot(target_slot)
            ad.restore_state(target_slot, snap, prompt)
            first, _ = ad.prefill_chunk(
                target_slot, prompt[4:], start_pos=4, block_table=(target_slot,),
                sampling=sampling, full_prompt_ids=prompt,
            )
            outs[target_slot].append(first)
        else:
            first, _ = ad.prefill_chunk(target_slot, prompt, start_pos=0, block_table=(target_slot,), sampling=sampling)
            outs[target_slot].append(first)

        for s in active_slots:
            if s != target_slot:
                fs, _ = ad.prefill_chunk(s, seqs[s], start_pos=0, block_table=(s,), sampling=sampling)
                outs[s].append(fs)

        live = list(active_slots)
        for i in range(1, n_gen):
            if drop_neighbour_at == i:
                for s in list(live):
                    if s != target_slot:
                        ad.reset_slot(s)
                        live.remove(s)
                        break
            r = ad.decode_step(
                StepCmd(
                    mode="decode",
                    slot_ids=tuple(live),
                    token_ids=tuple(outs[s][-1] for s in live),
                    logical_pos=tuple(len(seqs[s]) + i - 1 for s in live),
                    block_tables=tuple((s,) for s in live),
                    sampling=tuple(sampling for _ in live),
                )
            )
            for idx_s, s in enumerate(live):
                outs[s].extend(r.emitted_tokens[idx_s])
        return outs[target_slot][:n_gen]

    schedules = {
        "B2_lane0": run_in_batch(target_slot=0, batch_size=2),
        "B4_lane3": run_in_batch(target_slot=3, batch_size=4),
        "B8_lane7_midstream_drop": run_in_batch(target_slot=7, batch_size=8, drop_neighbour_at=10),
        "B4_lane2_prefix_snap": run_in_batch(target_slot=2, batch_size=4, use_prefix_snap=True),
    }
    for name, toks in schedules.items():
        assert toks == ref_tokens, f"Schedule {name} diverged from solo: {toks} != {ref_tokens}"


def test_inprocess_engine_8_concurrent_clients() -> None:
    import threading
    from ttmx.api.server import InProcessEngine

    prompts = [[100 + i * 31 + k for k in range(10 + i * 2)] for i in range(8)]
    n_gen = 20

    # Solo reference tokens for each of the 8 prompts
    eng1 = InProcessEngine(FakeModelAdapter(max_seq_len=4096), total_slots=1)
    solo_refs = []
    for p in prompts:
        toks = [v for k, v in eng1.generate(p, n_gen, temperature=0.0, seed=7) if k == "tok"]
        solo_refs.append(toks)
    eng1.close()

    # 8 concurrent threads on total_slots=8
    eng8 = InProcessEngine(FakeModelAdapter(max_seq_len=4096), total_slots=8)
    init_free = len(eng8._kv_pool._free)
    got = [None] * 8
    errs = []

    def worker(idx: int):
        try:
            toks = [v for k, v in eng8.generate(prompts[idx], n_gen, temperature=0.0, seed=7, tenant_id=f"t{idx%3}") if k == "tok"]
            got[idx] = toks
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert not errs, f"Concurrent worker errors: {errs}"
    for i in range(8):
        assert got[i] == solo_refs[i], f"Client {i} diverged: {got[i]} != {solo_refs[i]}"
    assert len(eng8._kv_pool._free) == init_free, f"KV block leak after 8 concurrent clients: {len(eng8._kv_pool._free)} != {init_free}"
    eng8.close()


if __name__ == "__main__":
    test_batch_buckets_and_concurrent_prefill_cap()
    test_drr_tenant_fairness()
    test_five_schedule_no_timing_dependence()
    test_inprocess_engine_8_concurrent_clients()
    print("ALL M3A STEP 1 SCHEDULER + DRR + 5-SCHEDULE + 8-CLIENT ENGINE TESTS PASSED")
