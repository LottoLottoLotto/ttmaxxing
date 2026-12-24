#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Step B-1 Page-Table & Block-Indexed KV Tests (CPU + Lint):
  1. Lint: ZERO slot-derived physical blocks in batched_runner.py, prefill.py, adapter.py, spec_runner.py.
  2. coalesce_block_runs: raises ValueError on sentinel/invalid block_id <= 0 (never silently shifts).
  3. KVBlockPool contiguous-run preference & fragmented fallback.
  4. Real block-indexed FakeModelAdapter KV storage tests driven through InProcessEngine:
     a. 8 concurrent clients with STAGGERED finishes (short clients finish & call reset_slot
        while long clients continue 80+ tokens across block boundaries) -> all 8 == solo exact!
     b. Unaligned tails (prompts of length 67, 133, 199 across 4 concurrent clients) -> all == solo exact!
     c. Solo -> demotion with a NON-EMPTY pool (blocks 1..4 occupied, solo gets 5.., second client
        joins and demotes solo -> batched) -> both == solo exact!
     d. Cancelled client mid-stream -> remaining clients finish == solo exact, zero leaked blocks!
"""
from __future__ import annotations

import re
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.api.server import InProcessEngine
from ttmx.backend.fake.adapter import FakeModelAdapter, FakeTokenizer
from ttmx.tests.steady import until
from ttmx.core.interfaces import StepCmd, StepResult
from ttmx.core.kv_pool import KVBlockPool, coalesce_block_runs


def test_lint_no_slot_derived_physical_blocks() -> None:
    """Lint: NO code in NemoChonk runners/prefill/adapter may derive a physical block from a slot number."""
    forbidden_patterns = [
        r"\bdsa_pt_rows\b",
        r"\bslot_row_offset\b",
        r"slot\s*\*\s*self\._blocks_per_slot",
        r"slot\s*\*\s*self\._aligned_slot_len",
        r"\bes\s*\*\s*bps\b",
        r"\bb\s*\*\s*self\._blocks_per_slot\b",
    ]
    targets = [
        ROOT / "ttmx/models/nemochonk/batched_runner.py",
        ROOT / "ttmx/models/nemochonk/prefill.py",
        ROOT / "ttmx/models/nemochonk/adapter.py",
        ROOT / "ttmx/models/nemochonk/spec_runner.py",
    ]
    hits: List[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            code = line.split("#", 1)[0]
            for pat in forbidden_patterns:
                if re.search(pat, code):
                    hits.append(f"{path.name}:{lineno}: matches /{pat}/ -> {line.strip()}")
    assert not hits, "Forbidden slot-derived physical block addressing found:\n" + "\n".join(hits)


def test_coalesce_block_runs_strict() -> None:
    assert coalesce_block_runs([]) == []
    assert coalesce_block_runs([5]) == [(5, 1)]
    assert coalesce_block_runs([3, 4, 5, 6]) == [(3, 4)]
    assert coalesce_block_runs([10, 11, 2, 3, 4, 9, 15]) == [(10, 2), (2, 3), (9, 1), (15, 1)]
    assert coalesce_block_runs([5, 4, 3]) == [(5, 1), (4, 1), (3, 1)]
    # Finding 5: sentinel 0 or negative block_id MUST raise ValueError (never silently shift!)
    for bad in ([0], [1, 0, 2], [-1, 3]):
        try:
            coalesce_block_runs(bad)
            raise RuntimeError(f"Expected ValueError for {bad}")
        except ValueError:
            pass


def test_contiguous_run_preference_and_fragmented_fallback() -> None:
    pool = KVBlockPool(num_blocks=16, block_size=64, assert_ownership=True)
    b1 = pool.alloc_blocks(4, "ta", "r1")
    b2 = pool.alloc_blocks(4, "tb", "r2")
    b3 = pool.alloc_blocks(4, "ta", "r3")
    assert b1 == [1, 2, 3, 4] and b2 == [5, 6, 7, 8] and b3 == [9, 10, 11, 12]

    pool.release_blocks(b2, "r2")
    b4 = pool.alloc_blocks(3, "tc", "r4")
    assert b4 == [5, 6, 7], f"Expected contiguous run [5,6,7], got {b4}"
    pool.release_blocks(b4, "r4")

    b5 = pool.alloc_blocks(6, "td", "r5")
    assert b5 == [5, 6, 7, 8, 13, 14], f"Expected fragmented fallback [5,6,7,8,13,14], got {b5}"
    assert coalesce_block_runs(b5) == [(5, 4), (13, 2)]

    pool.release_blocks(b1, "r1")
    pool.release_blocks(b3, "r3")
    pool.release_blocks(b5, "r5")
    assert pool.num_free_blocks == 15


def _solo_reference(prompt: Sequence[int], max_new: int) -> List[int]:
    ad = FakeModelAdapter(max_seq_len=1024)
    eng = InProcessEngine(ad, total_slots=1)
    try:
        return [int(v) for k, v in eng.generate(list(prompt), max_new, temperature=0.0, prefix_reuse=False) if k == "tok"]
    finally:
        eng.close()


def test_block_indexed_8client_staggered_tails_demotion_and_cancel() -> None:
    # --- 4a. 8 clients with STAGGERED finishes (short clients finish & call reset_slot while long clients continue 80+ tokens) ---
    prompts_8 = [[10 + i, 20 + i, 30 + i, 40 + i] + [50 + (j % 7) for j in range(60 + i * 3)] for i in range(8)]
    lens_8 = [4, 80, 6, 84, 5, 88, 7, 92]  # odd clients cross multiple block boundaries while even clients finish & reset_slot!
    refs_8 = [_solo_reference(p, n) for p, n in zip(prompts_8, lens_8)]

    ad8 = FakeModelAdapter(max_seq_len=1024)
    eng8 = InProcessEngine(ad8, total_slots=8)
    free0 = eng8._kv_pool.num_free_blocks
    try:
        got_8: Dict[int, List[int]] = {}
        errs_8: List[Exception] = []

        def _run_c(idx: int):
            try:
                got_8[idx] = [
                    int(v)
                    for k, v in eng8.generate(prompts_8[idx], lens_8[idx], temperature=0.0, tenant_id=f"t{idx}", prefix_reuse=False)
                    if k == "tok"
                ]
            except Exception as e:
                errs_8.append(e)

        threads = [threading.Thread(target=_run_c, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60.0)
        assert not errs_8, f"8-client staggered errors: {errs_8}"
        for i in range(8):
            assert got_8[i] == refs_8[i], f"Client {i} (len={lens_8[i]}) diverged from solo!"
        until(lambda: eng8._kv_pool.num_free_blocks == free0, "blocks are lost")
        assert eng8._kv_pool.num_free_blocks == free0, "KV block leak after 8-client staggered finishes!"
    finally:
        eng8.close()

    # --- 4b. Unaligned tails (67, 133, 199, 71 tokens — non-multiples of 32 and 64) ---
    tail_prompts = [
        [100 + (j % 19) for j in range(67)],
        [200 + (j % 23) for j in range(133)],
        [300 + (j % 29) for j in range(199)],
        [400 + (j % 31) for j in range(71)],
    ]
    tail_refs = [_solo_reference(p, 24) for p in tail_prompts]
    ad_t = FakeModelAdapter(max_seq_len=1024)
    eng_t = InProcessEngine(ad_t, total_slots=4)
    free_t0 = eng_t._kv_pool.num_free_blocks
    try:
        got_t: Dict[int, List[int]] = {}
        errs_t: List[Exception] = []

        def _run_t(idx: int):
            try:
                got_t[idx] = [
                    int(v)
                    for k, v in eng_t.generate(tail_prompts[idx], 24, temperature=0.0, tenant_id=f"tail_{idx}", prefix_reuse=False)
                    if k == "tok"
                ]
            except Exception as e:
                errs_t.append(e)

        threads = [threading.Thread(target=_run_t, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60.0)
        assert not errs_t, f"Unaligned tail errors: {errs_t}"
        for i in range(4):
            assert got_t[i] == tail_refs[i], f"Unaligned tail client {i} (len={len(tail_prompts[i])}) diverged from solo!"
        until(lambda: eng_t._kv_pool.num_free_blocks == free_t0, "blocks are lost")
        assert eng_t._kv_pool.num_free_blocks == free_t0, "KV block leak after unaligned tail test!"
    finally:
        eng_t.close()

    # --- 4c. Solo -> demotion with a NON-EMPTY pool (blocks 1..4 occupied, solo gets 5.., second client joins!) ---
    p_solo = [500 + (j % 17) for j in range(70)]
    p_join = [600 + (j % 13) for j in range(70)]
    ref_solo = _solo_reference(p_solo, 32)
    ref_join = _solo_reference(p_join, 32)

    class _SlowSoloAdapter(FakeModelAdapter):
        def __init__(self) -> None:
            super().__init__(max_seq_len=1024, supports_solo_spec=True)
            self.saw_solo = False
            self.saw_demote = False
            self.solo_bt: Tuple[int, ...] = ()

        def prefill_chunk(self, slot, token_ids, start_pos, block_table, sampling, **kwargs):
            if kwargs.get("use_solo_spec"):
                self.saw_solo = True
                self.solo_bt = tuple(int(x) for x in block_table)
            return super().prefill_chunk(slot, token_ids, start_pos, block_table, sampling, **kwargs)

        def demote_solo_spec_to_batched(self) -> None:
            self.saw_demote = True
            super().demote_solo_spec_to_batched()

        def decode_step(self, cmd: StepCmd) -> StepResult:
            time.sleep(0.002 if self.saw_demote else 0.05)  # the other user comes in time
            return super().decode_step(cmd)

    ad_d = _SlowSoloAdapter()
    eng_d = InProcessEngine(ad_d, total_slots=4)
    # Occupy blocks 1..4 (simulating pinned cached snapshot blocks!) so solo client MUST get blocks >= 5!
    pinned_dummy = eng_d._kv_pool.alloc_blocks(4, "cached_tenant", "cached_snap")
    assert pinned_dummy == [1, 2, 3, 4]
    free_d0 = eng_d._kv_pool.num_free_blocks
    try:
        out_solo: List[int] = []
        out_join: List[int] = []
        errs_d: List[Exception] = []

        def _r1():
            try:
                for k, v in eng_d.generate(p_solo, 32, temperature=0.0, tenant_id="t_solo", prefix_reuse=False):
                    if k == "tok":
                        out_solo.append(int(v))
            except Exception as e:
                errs_d.append(e)

        def _r2():
            until(lambda: out_solo)  # arrive while solo is mid-decode -> triggers demotion!
            try:
                for k, v in eng_d.generate(p_join, 32, temperature=0.0, tenant_id="t_join", prefix_reuse=False):
                    if k == "tok":
                        out_join.append(int(v))
            except Exception as e:
                errs_d.append(e)

        t1 = threading.Thread(target=_r1)
        t2 = threading.Thread(target=_r2)
        t1.start(); t2.start()
        t1.join(timeout=60.0); t2.join(timeout=60.0)
        assert not errs_d, f"Solo->demotion errors: {errs_d}"
        assert ad_d.saw_solo and ad_d.saw_demote, f"Expected solo+demote, got solo={ad_d.saw_solo} demote={ad_d.saw_demote}"
        assert min(ad_d.solo_bt) >= 5, f"Expected solo blocks >= 5 with non-empty pool, got {ad_d.solo_bt}"
        assert out_solo == ref_solo, "Solo client diverged after demotion with non-empty pool!"
        assert out_join == ref_join, "Joining client diverged after demotion!"
        until(lambda: eng_d._kv_pool.num_free_blocks == free_d0, "blocks are lost")
        assert eng_d._kv_pool.num_free_blocks == free_d0, "KV block leak after solo->demotion!"
    finally:
        eng_d._kv_pool.release_blocks(pinned_dummy, "cached_snap")
        eng_d.close()

    # --- 4d. Cancelled client mid-stream -> remaining clients finish exact, zero leaked blocks ---
    p_keep = [700 + (j % 11) for j in range(68)]
    p_drop = [800 + (j % 11) for j in range(68)]
    ref_keep = _solo_reference(p_keep, 32)
    ad_c = FakeModelAdapter(max_seq_len=1024)
    eng_c = InProcessEngine(ad_c, total_slots=4)
    free_c0 = eng_c._kv_pool.num_free_blocks
    try:
        out_keep: List[int] = []
        errs_c: List[Exception] = []

        def _keep():
            try:
                for k, v in eng_c.generate(p_keep, 32, temperature=0.0, tenant_id="t_keep", prefix_reuse=False):
                    if k == "tok":
                        out_keep.append(int(v))
            except Exception as e:
                errs_c.append(e)

        def _cancel():
            gen = eng_c.generate(p_drop, 32, temperature=0.0, tenant_id="t_cancel", prefix_reuse=False)
            try:
                seen = 0
                for k, _ in gen:
                    if k == "tok":
                        seen += 1
                        if seen >= 3:
                            break
            finally:
                gen.close()

        tk = threading.Thread(target=_keep)
        tc = threading.Thread(target=_cancel)
        tk.start(); tc.start()
        tk.join(timeout=60.0); tc.join(timeout=60.0)
        assert not errs_c, f"Keep client error on sibling cancel: {errs_c}"
        assert out_keep == ref_keep, "Keep client diverged when sibling cancelled mid-stream!"
        until(lambda: eng_c._kv_pool.num_free_blocks == free_c0, "blocks are lost")
        assert eng_c._kv_pool.num_free_blocks == free_c0, "KV block leak after mid-stream cancel!"
    finally:
        eng_c.close()


def test_tenant_wipe_on_reallocation_and_unwritten_tail() -> None:
    """Tenant A fills blocks and finishes; Tenant B gets the same block IDs.
    Assert:
      1. Before Tenant B's first write, every row (0..63) of B's allocated blocks is 0.
      2. After Tenant B finishes, unwritten tail rows of B's last block are still 0 (no Tenant A leakage).
    Tested on BOTH single-slot (total_slots=1) and batched (total_slots=4) paths.
    """
    class _WipeCheckAdapter(FakeModelAdapter):
        def __init__(self) -> None:
            super().__init__(max_seq_len=512)
            self.check_zero_before_write = False
            self.saw_non_zero_before_write = False
            self.last_bt: Tuple[int, ...] = ()

        def prefill_chunk(self, slot, token_ids, start_pos, block_table, sampling, **kwargs):
            self.last_bt = tuple(int(b) for b in block_table if int(b) > 0)
            if self.check_zero_before_write and start_pos == 0:
                for bid in self.last_bt:
                    for off in range(64):
                        if self._kv_mem.get((bid, off), 0) != 0:
                            self.saw_non_zero_before_write = True
                            raise AssertionError(
                                f"Tenant leak! Block {bid} row {off} had stale value {self._kv_mem[(bid, off)]} before Tenant B wrote"
                            )
            return super().prefill_chunk(slot, token_ids, start_pos, block_table, sampling, **kwargs)

    for slots in (1, 4):
        ad = _WipeCheckAdapter()
        eng = InProcessEngine(ad, total_slots=slots)
        try:
            # Tenant A fills 2 full blocks (128 tokens) with non-zero token IDs [100..227]
            prompt_a = [100 + i for i in range(128)]
            _ = list(eng.generate(prompt_a, 2, temperature=0.0, tenant_id="tenant_a", prefix_reuse=False))
            bt_a = ad.last_bt
            assert len(bt_a) >= 2 and bt_a[0] == 1
            # Confirm Tenant A's non-zero data is still in block 1 after reset_slot (reset_slot does NOT wipe KV!)
            assert ad._kv_mem.get((bt_a[0], 0), 0) == 100 and ad._kv_mem.get((bt_a[0], 63), 0) == 163

            # Tenant B runs a short 64-token? Use 10-token prompt + 2 gen -> only rows 0..11 of block 1 written!
            # Wait: on total_slots=4, prompts < 64 go through decode_step (not prefill_chunk), so also check decode_step!
            ad.check_zero_before_write = True
            # Use 66-token prompt (writes block 1 completely + rows 0..1 of block 2; rows 4..63 of block 2 unwritten!)
            prompt_b = [300 + i for i in range(66)]
            _ = list(eng.generate(prompt_b, 2, temperature=0.0, tenant_id="tenant_b", prefix_reuse=False))
            bt_b = ad.last_bt
            assert bt_b[0] == bt_a[0] and bt_b[1] == bt_a[1], f"Expected Tenant B to reuse blocks {bt_a[:2]}, got {bt_b}"
            assert not ad.saw_non_zero_before_write
            # Unwritten tail rows (10..63) of Tenant B's last block MUST be 0 (no Tenant A tokens!)
            for off in range(10, 64):
                val = ad._kv_mem.get((bt_b[1], off), 0)
                assert val == 0, f"Tenant leak in unwritten tail (slots={slots}): block {bt_b[1]} row {off} = {val} != 0"
        finally:
            eng.close()


def test_loaded_runtime_info_and_flag_mismatch_fails_startup() -> None:
    """Action 2 & 3: /health and /props report actual loaded state; mismatched flags or
    --max-num-seqs > 1 without --in-process refuse to start loudly."""
    import json
    import subprocess
    import urllib.request
    from ttmx.api.server import TTMXHTTPServer, verify_loaded_config

    class _LoadedAdapter(FakeModelAdapter):
        def loaded_runtime_info(self):
            return {
                "precision": "bfp8",
                "bfp8_classes": ["dsa_proj", "gdp_proj", "lm_head", "moe_shared", "mtp_head"],
                "weight_override_sha256": "deadbeef1234",
                "total_slots": 4,
                "max_ctx": 33024,
                "ttnn_version": "0.86.0",
                "tt_metal_pin": "cand",
            }

    ad = _LoadedAdapter(max_seq_len=33024)
    eng = InProcessEngine(ad, total_slots=4)
    srv = TTMXHTTPServer(("127.0.0.1", 0), eng, FakeTokenizer(), model_name="fake-model")
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=60.0) as r:
            h = json.loads(r.read().decode("utf-8"))
        with urllib.request.urlopen(f"{base}/props", timeout=60.0) as r:
            p = json.loads(r.read().decode("utf-8"))
        for obj in (h, p):
            assert obj["precision"] == "bfp8"
            assert obj["bfp8_classes"] == ["dsa_proj", "gdp_proj", "lm_head", "moe_shared", "mtp_head"]
            assert obj["weight_override_sha256"] == "deadbeef1234"
            assert obj["total_slots"] == 4
            assert obj["ttnn_version"] == "0.86.0"
            assert obj["tt_metal_pin"] == "cand"
        assert h["max_seq_len"] == 33024 and p["default_generation_settings"]["n_ctx"] == 33024

        # Exact match passes
        verify_loaded_config(eng, expected_precision="bfp8", expected_slots=4, expected_max_ctx=33024, expected_pin="cand")

        # Flag that did not reach the engine (incl. max_ctx capped 262144 -> 33024!) MUST fail startup loudly!
        for kw in (
            {"expected_precision": "release"},
            {"expected_slots": 8},
            {"expected_max_ctx": 262144},
            {"expected_pin": "pinned"},
        ):
            try:
                verify_loaded_config(eng, **kw)
                raise RuntimeError(f"Expected RuntimeError for mismatch {kw}")
            except RuntimeError:
                pass
    finally:
        srv.shutdown()
        srv.server_close()
        eng.close()

    # CLI refuses --max-num-seqs > 1 without --in-process!
    r = subprocess.run(
        [sys.executable, str(ROOT / "ttmx/cli.py"), "serve", "--model", "nemochonk", "--max-num-seqs", "8"],
        capture_output=True, text=True, env={"PYTHONPATH": str(ROOT)},
    )
    assert r.returncode != 0 and "--in-process" in (r.stderr + r.stdout), (
        f"Expected non-zero exit mentioning --in-process, got rc={r.returncode} out={r.stderr!r}"
    )


if __name__ == "__main__":
    test_lint_no_slot_derived_physical_blocks()
    test_coalesce_block_runs_strict()
    test_contiguous_run_preference_and_fragmented_fallback()
    test_tenant_wipe_on_reallocation_and_unwritten_tail()
    test_loaded_runtime_info_and_flag_mismatch_fails_startup()
    test_block_indexed_8client_staggered_tails_demotion_and_cancel()
    print("ALL STEP B-1 PAGE-TABLE + BLOCK-INDEXED KV + LINT TESTS PASSED")
