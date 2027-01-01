# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""TTMaxxing (ttmx) CLI: `ttmx serve | check-model | list-models`."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from ttmx import __version__
from ttmx.api.server import serve_in_process, serve_subprocess
from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer
from ttmx.core import chips, doctor
from ttmx.core.bundles import (
    HF_SYNC_AUTHORS,
    build_bundle_serve_cmd,
    bundle_weights_args,
    ensure_bundle_venv,
    list_bundles,
    list_catalog,
    load_synced_catalog,
    lookup_catalog,
    pull_bundle,
    remove_bundle,
    resolve_bundle,
    sync_hf_catalog,
)
from ttmx.core.emx import emx_model_name_for_bundle, render_emx_manifest, setup_emx_engine, sync_bundles_to_emx
from ttmx.core.fast_prefill import SERVE_DECODE, SERVE_PREFILL, set_server_flags
from ttmx.core.prefix_store import DEFAULT_BUDGET_GB
from ttmx.core.rapidtt import (
    build_rapidtt_env,
    build_rapidtt_get_cmd,
    build_rapidtt_levels_cmd,
    build_rapidtt_serve_cmd,
    check_rapidtt_iommu,
    ensure_rapidtt_installed,
    format_iommu_error,
    format_rapidtt_model_arg,
    has_rapidtt_runtime,
    list_rapidtt_catalog,
    resolve_rapidtt_target,
    run_rapidtt_setup,
)
from ttmx.core.registry import default_registry
from ttmx.core.update import run_update


def _newest_covered_code_mtime(root: Path, covers: Sequence[str]) -> Tuple[float, str]:
    """Return (newest_mtime, rel_path) across covered source files (excluding ttmx/tests)."""
    exts = {".py", ".cpp", ".h", ".hpp", ".toml"}
    best_m = 0.0
    best_p = ""
    for rel in covers:
        base = Path(rel) if Path(rel).is_absolute() else (root / rel)
        if base.is_file():
            m = base.stat().st_mtime
            if m > best_m:
                best_m, best_p = m, str(rel)
        elif base.is_dir():
            for fp in base.rglob("*"):
                if not fp.is_file() or fp.suffix not in exts:
                    continue
                if "tests" in fp.parts or "__pycache__" in fp.parts:
                    continue
                m = fp.stat().st_mtime
                if m > best_m:
                    best_m = m
                    try:
                        best_p = str(fp.relative_to(root))
                    except ValueError:
                        best_p = str(fp)
    return best_m, best_p


def verify_premerge_artifacts(
    root: Path,
    art_paths: Sequence[Path],
    *,
    head_full: str,
    covers: Sequence[str] = ("ttmx/core", "ttmx/api", "ttmx/backend/ttnn", "ttmx/models", "ttmx/cli.py"),
    require_commit: bool = True,
) -> List[str]:
    """Verify gate artifacts: all_pass=True, /health valid, commit matches HEAD (ON by default),
    and artifact mtime >= newest covered code file mtime (no stale artifacts)."""
    failures: List[str] = []
    if not art_paths:
        return ["no gate artifacts specified (pass --manifest <step.json> or --artifact <path>)"]
    head_short = head_full[:7]
    newest_code_m, newest_code_p = _newest_covered_code_mtime(root, covers)
    for ap in art_paths:
        if not ap.is_file():
            failures.append(f"missing artifact: {ap}")
            continue
        art_m = ap.stat().st_mtime
        if newest_code_m > 0.0 and art_m < newest_code_m:
            failures.append(
                f"{ap.name}: stale artifact (mtime {art_m:.1f} < newest covered code {newest_code_p} mtime {newest_code_m:.1f})"
            )
        try:
            data = json.loads(ap.read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append(f"invalid JSON {ap}: {exc}")
            continue
        if "all_pass" in data:
            if data["all_pass"] is not True:
                failures.append(f"{ap.name}: all_pass={data['all_pass']!r} (expected True)")
        elif "passed" in data:
            if data["passed"] is not True:
                failures.append(f"{ap.name}: passed={data['passed']!r} (expected True)")
        elif "exact_k1_8_of_8" in data and "exact_adaptive_8_of_8" in data:
            if not (data["exact_k1_8_of_8"] is True and data["exact_adaptive_8_of_8"] is True):
                failures.append(f"{ap.name}: exactness flags false")
        else:
            failures.append(f"{ap.name}: missing all_pass/passed flag")
        if "health" in data:
            h = data["health"] or {}
            if h.get("status") != "ok" or not h.get("precision") or not h.get("tt_metal_pin"):
                failures.append(f"{ap.name}: invalid embedded /health: {h}")
        art_commit = data.get("git_commit") or data.get("master_commit")
        if art_commit is not None:
            if not (head_full.startswith(str(art_commit)) or str(art_commit).startswith(head_short)):
                failures.append(f"{ap.name}: commit={art_commit!r} != HEAD {head_short!r}")
        elif require_commit:
            failures.append(f"{ap.name}: missing git_commit/master_commit field (commit check ON by default)")
    return failures


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="ttmx", description="TTMaxxing Tenstorrent inference engine")
    p.add_argument("--version", action="version", version=f"ttmx {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("serve", aliases=["switch"], help="Start the ttmx HTTP server (registered plugin or ttx.bundle/v1 bare-metal bundle). `switch` takes the same options and stops the running model first")
    sp.add_argument("target", nargs="?", default="", help="Optional bundle dir, cached bundle name, or HF repo_id (e.g. Lottolabs/DiffusionGemma-26B-A4B-TT-Baremetal-P150)")
    sp.add_argument("--model", default="nemochonk", help="Registered model plugin name, local bundle dir, or HF repo_id")
    sp.add_argument("--model-dir", default="")
    sp.add_argument("--served-model-name", default="")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8010)
    sp.add_argument("--max-seq-len", "--max-ctx", dest="max_seq_len", type=int, default=None)
    sp.add_argument("--max-num-seqs", type=int, default=1)
    sp.add_argument("--tp", type=int, default=4)
    sp.add_argument("--backend", choices=("ttnn", "baremetal", "diffusion", "rapidtt", "fake"), default="ttnn")
    sp.add_argument("--baremetal-lib", default="", help="Path to lib*_regen.so: overrides a diffusion bundle's own; with --backend baremetal, the engine library (libhy41_regen.so, libling_regen.so) that serves the packed model dir --model")
    sp.add_argument("--baremetal-dspark", action=argparse.BooleanOptionalAction, default=True, help="Speculative drafting with --backend baremetal (default: on)")
    sp.add_argument("--kv-ram-gb", type=float, default=None, help="Host RAM for saved prompts of Hy4.1 with --backend baremetal, 0 = off (default: a quarter of the free RAM, at most 32)")
    sp.add_argument("--pull", action="store_true", help="Auto-pull HF ttx.bundle/v1 repo if not cached locally")
    sp.add_argument("--cache-dir", default="", help="Bundle cache directory (default: ~/.cache/ttmx/bundles)")
    sp.add_argument("--cards", type=int, default=None, help="Number of Blackhole P150a cards (RapidTT backend)")
    sp.add_argument("--rapidtt-dir", default="", help="Path to RapidTT checkout (default: $RAPIDTT_DIR or ~/.local/share/ttmx/rapidtt)")
    sp.add_argument("--rapidtt-home", default="", help="RapidTT runtime/weights dir (default: $RAPIDTT_HOME or ~/.local/share/rapidtt)")
    sp.add_argument("--rapidtt-hosts", default="", help="Comma-separated RapidTT hosts (e.g. localhost,you@host2)")
    sp.add_argument("--rapidtt-machine", default="", help="Path to RapidTT machine.json")
    sp.add_argument("--kv-pool", default="", help="RapidTT KV pool size (e.g. 256k, 2m)")
    sp.add_argument("--no-images", action="store_true", help="Disable RapidTT vision encoder to keep more experts on card")
    sp.add_argument("--weights", default="", help="Where the weights of a bundle are, if not in its default place. Remembered for the next start")
    sp.add_argument(
        "--chip-reset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reset the boards when another model's firmware ran on them last (default: on; takes about a minute)",
    )
    sp.add_argument("--in-process", action="store_true", help="Run engine in-process (used inside Docker / emx)")
    sp.add_argument("--lock-mode", choices=("self", "emx", "none"), default=os.environ.get("TTMX_LOCK_MODE", "self"))
    sp.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", str(Path.home() / ".cache" / "ttmx" / "nemochonk_tt_cache")))
    sp.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", str(Path.home() / ".cache" / "ttmx" / "nemochonk_k1_cache")))
    sp.add_argument("--no-warmup", action="store_true")
    sp.add_argument(
        "--fast-prefill",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Turn on/off the approved prefill flags, and prefill of short prompts from traces and in groups, together (default: on; --no-fast-prefill turns all off)",
    )
    sp.add_argument(
        "--fast-decode",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Turn on/off the decode flags, with drafts for two to four users, together (default: on; --no-fast-decode turns all off)",
    )
    sp.add_argument("--precision", choices=("bfp8", "release"), default=os.environ.get("NEMOCHONK_PRECISION", "bfp8"))
    sp.add_argument("--tt-metal-pin", choices=("pinned", "cand"), default=os.environ.get("TTMX_TT_METAL_PIN", "cand"))
    sp.add_argument("--kv-pool-blocks", type=int, default=None, help="Cap shared KV pool usable blocks (default: auto from live GetMemoryView DRAM)")
    sp.add_argument("--max-queue-depth", type=int, default=64, help="Max waiting requests before HTTP 429 (default: 64)")
    sp.add_argument("--queue-timeout-s", type=float, default=300.0, help="Max wait seconds in queue before HTTP 429 (default: 300.0)")
    sp.add_argument(
        "--concurrent-decode-share",
        type=float,
        default=0.50,
        help="Target chip time share [0.10, 0.85] for active decoders during concurrent prefill (default: 0.50)",
    )
    sp.add_argument(
        "--prefix-cache-gb",
        type=float,
        default=float(os.environ.get("TTMX_PREFIX_CACHE_GB", DEFAULT_BUDGET_GB)),
        help="Host memory for prompt prefixes that later prompts can start from (default: 64; 0 turns it off)",
    )
    sp.add_argument(
        "--reasoning-effort",
        default=os.environ.get("TTMX_REASONING_EFFORT"),
        help="reasoning_effort of requests that leave it out (default: the model's own; for nemochonk high, as in the model card)",
    )

    dr = sub.add_parser("doctor", help="Find missing or changed files of installed bundles and their weights")
    dr.add_argument("model", nargs="?", default="", help="Only this one (default: all)")
    dr.add_argument("--accept", action="store_true", help="Take the weights as they are now for the next comparison")
    dr.add_argument("--json", action="store_true")
    dr.add_argument("--cache-dir", default="")
    sub.add_parser("stop", help="Stop the model that `ttmx serve` or `ttmx switch` runs")
    ch = sub.add_parser("chips", help="Board resets between models with different firmware")
    ch_sub = ch.add_subparsers(dest="chips_cmd", required=True)
    ch_sub.add_parser("status", help="Show what ttmx started last and who uses the chips")
    ch_sub.add_parser("reset", help="Reset all boards now, for example after a hang")
    ch_prep = ch_sub.add_parser("prepare", help="Reset the boards if something other than ENGINE ran last (for launchers such as emx)")
    ch_prep.add_argument("engine", help=f"{chips.TT_METAL} for TT-NN models")
    ch_prep.add_argument("--devices", type=int, default=4, help="Chips that it uses (default: 4)")

    pl = sub.add_parser("pull", help="Pull a bare-metal bundle (ttx.bundle/v1, tt-regen/v1) or RapidTT model weights")
    pl.add_argument("repo_id", help="Catalog alias, HF repo ID, or rapidtt/<model>[:<level>]")
    pl.add_argument("--revision", default=None, help="Optional git branch/tag/commit")
    pl.add_argument("--with-weights", action="store_true", help="Also pre-download paired .ttq weights into the shared HF Hub cache")
    pl.add_argument("--cache-dir", default="", help="Bundle cache directory (default: ~/.cache/ttmx/bundles)")
    pl.add_argument("--cards", type=int, default=None, help="Number of P150a cards (RapidTT weights)")
    pl.add_argument("--host-rank", type=int, default=None, help="Multi-host rank 0 or 1 (RapidTT weights)")
    pl.add_argument("--jobs", type=int, default=None, help="Parallel download jobs (RapidTT weights, default: 4)")
    pl.add_argument("--rapidtt-dir", default="", help="Path to RapidTT checkout")
    pl.add_argument("--rapidtt-home", default="", help="RapidTT runtime/weights dir")
    pl.add_argument("--rapidtt-machine", default="", help="Path to RapidTT machine.json")

    rt = sub.add_parser("rapidtt", help="Manage and run Drednauts RapidTT models on 1/2/4x Blackhole P150a")
    rt_sub = rt.add_subparsers(dest="rapidtt_cmd", required=True)

    rt_list = rt_sub.add_parser("list", help="List built-in RapidTT models, precision levels, and install status")
    rt_list.add_argument("--rapidtt-dir", default="", help="Path to RapidTT checkout")
    rt_list.add_argument("--home", default="", help="RapidTT home dir (default: ~/.local/share/rapidtt)")

    rt_setup = rt_sub.add_parser("setup", help="Clone/install RapidTT and run `bin/rapidtt setup`")
    rt_setup.add_argument("--rapidtt-dir", default="", help="Path to RapidTT checkout")
    rt_setup.add_argument("--home", default="", help="RapidTT home dir (default: ~/.local/share/rapidtt)")
    rt_setup.add_argument("--hosts", default="", help="Comma-separated hosts (e.g. localhost,you@host2)")
    rt_setup.add_argument("--machine", default="", help="Path to machine.json")

    rt_levels = rt_sub.add_parser("levels", help="Show which RapidTT precision levels fit on this machine")
    rt_levels.add_argument("model", help="RapidTT model name (e.g. qwen4-35b-a3b)")
    rt_levels.add_argument("--cards", type=int, default=None)
    rt_levels.add_argument("--rapidtt-dir", default="")
    rt_levels.add_argument("--home", default="")
    rt_levels.add_argument("--hosts", default="")
    rt_levels.add_argument("--machine", default="")

    rt_get = rt_sub.add_parser("get", help="Download RapidTT converted weights (`bin/rapidtt get`)")
    rt_get.add_argument("model", help="RapidTT model[:level] (e.g. qwen4-35b-a3b or deepseek-v4.1-flash-1214:compact)")
    rt_get.add_argument("--cards", type=int, default=None)
    rt_get.add_argument("--host-rank", type=int, default=None, help="Multi-host rank (0 or 1)")
    rt_get.add_argument("--jobs", type=int, default=None, help="Parallel download jobs (default: 4)")
    rt_get.add_argument("--list", dest="list_only", action="store_true", help="List files and total size without downloading")
    rt_get.add_argument("--check", dest="check_sha", action="store_true", help="Verify SHA-256 of downloaded files")
    rt_get.add_argument("--rapidtt-dir", default="")
    rt_get.add_argument("--home", default="")
    rt_get.add_argument("--machine", default="")

    rt_serve = rt_sub.add_parser("serve", help="Serve a RapidTT model (`bin/rapidtt serve`)")
    rt_serve.add_argument("model", help="RapidTT model[:level] (e.g. qwen4-35b-a3b or mistral-5-nano:compact)")
    rt_serve.add_argument("--host", default="127.0.0.1")
    rt_serve.add_argument("--port", type=int, default=8010)
    rt_serve.add_argument("--cards", type=int, default=None)
    rt_serve.add_argument("--hosts", default="", help="Comma-separated hosts (e.g. localhost,you@host2)")
    rt_serve.add_argument("--batch", type=int, default=None, help="Max concurrent requests (default: 8, up to 32)")
    rt_serve.add_argument("--kv-pool", default="", help="Total KV pool size (e.g. 256k, 2m)")
    rt_serve.add_argument("--max-model-len", "--max-ctx", dest="max_model_len", type=int, default=None)
    rt_serve.add_argument("--no-images", action="store_true", help="Disable vision encoder to keep more experts on card")
    rt_serve.add_argument("--rapidtt-dir", default="")
    rt_serve.add_argument("--home", default="")
    rt_serve.add_argument("--machine", default="")
    rt_serve.add_argument("extra", nargs=argparse.REMAINDER, help="Extra RapidTT server/engine flags (after --)")

    lb = sub.add_parser("list-bundles", help="List locally cached ttx.bundle/v1 bare-metal bundles")
    lb.add_argument("--cache-dir", default="", help="Bundle cache directory (default: ~/.cache/ttmx/bundles)")

    rb = sub.add_parser("remove-bundle", help="Remove a locally cached ttx.bundle/v1 bundle")
    rb.add_argument("name", help="Bundle name or HF repo ID")
    rb.add_argument("--cache-dir", default="", help="Bundle cache directory (default: ~/.cache/ttmx/bundles)")

    cp = sub.add_parser("check-model", help="Run reusable conformance harness for a registered model")
    cp.add_argument("name", help="Registered model name (e.g. nemochonk)")
    cp.add_argument("--mode", choices=("fake", "card"), default="fake")

    sc = sub.add_parser("sync-catalog", help="Sync live Tenstorrent regen, tt-model-catalog, and .ttq repos from Hugging Face Hub")
    sc.add_argument("--cache-dir", default="", help="Bundle cache directory (default: ~/.cache/ttmx/bundles)")
    sc.add_argument("--out", default="", help="Output JSON path (default: ~/.cache/ttmx/hf-catalog.json)")
    sc.add_argument("--authors", default=",".join(HF_SYNC_AUTHORS), help="Comma-separated HF authors to sync")
    sc.add_argument("--include-community", action="store_true", help="Also include Xylolabs community Tensix/tt-model repos")
    sc.add_argument("--json", action="store_true", help="Print full synced catalog JSON to stdout")

    up = sub.add_parser("update", help="Update ttmx (and optionally refresh HF catalog and RapidTT)")
    up.add_argument("--check", action="store_true", help="Check current vs latest GitHub release without modifying anything")
    up.add_argument("--catalog", action="store_true", help="Also refresh the cached HuggingFace model catalog")
    up.add_argument("--include-community", action="store_true", help="Include Xylolabs community repos when --catalog is set")
    up.add_argument("--rapidtt", action="store_true", help="Also pull latest Drednauts RapidTT checkout if installed")
    up.add_argument("--rapidtt-dir", default="", help="Optional path to RapidTT checkout")
    up.add_argument("--ref", default="", help="Optional git tag/branch/commit to update ttmx to (e.g. v0.3.2)")

    emx_p = sub.add_parser("emx", help="Register ttmx and its pulled bundles natively with EndpointMaxxing (emx)")
    emx_sub = emx_p.add_subparsers(dest="emx_cmd", required=True)
    emx_man = emx_sub.add_parser("manifest", help="Print the native emx.engine/v1 YAML manifest for ttmx")
    emx_man.add_argument("--devices", type=int, default=0, help="Tenstorrent chip count (0 = auto-detect, e.g. 1 on P150, 4 on QB2)")
    emx_setup = emx_sub.add_parser("setup", help="Validate and register ttmx as a native emx engine")
    emx_setup.add_argument("--emx-bin", default="", help="Explicit path to emx binary")
    emx_setup.add_argument("--devices", type=int, default=0, help="Tenstorrent chip count (0 = auto-detect)")
    emx_setup.add_argument("--no-force", action="store_true", help="Do not overwrite an existing ttmx engine manifest in emx")
    emx_setup.add_argument("--dry-run", action="store_true", help="Print what would be registered without calling emx")
    emx_sync = emx_sub.add_parser("sync", help="Register locally installed ttmx bundles in emx (auto-detected as tt-bundle)")
    emx_sync.add_argument("models", nargs="*", help="Optional subset of bundle aliases/names to register (default: all installed)")
    emx_sync.add_argument("--cache-dir", default="", help="Bundle cache directory (default: ~/.cache/ttmx/bundles)")
    emx_sync.add_argument("--emx-bin", default="", help="Explicit path to emx binary")
    emx_sync.add_argument("--no-force", action="store_true", help="Do not overwrite existing emx model entries")
    emx_sync.add_argument("--dry-run", action="store_true", help="Print the emx model add commands without running them")

    lm = sub.add_parser("list-models", help="List registered model plugins, curated bundles, and synced HF catalog")
    lm.add_argument("--group", default="", choices=("", "baremetal-regen", "official-catalog", "community-xylolabs"), help="Filter catalog bundles by group")
    lm.add_argument("--include-synced", action="store_true", help="Include cached Hugging Face sync entries from `ttmx sync-catalog`")
    sub.add_parser("test", help="Run all cardless CPU test suites, import lint, and preflight_check")
    pm = sub.add_parser("premerge", help="Full CPU suite + preflight + gate artifact verification (commit + staleness ON by default)")
    pm.add_argument("--manifest", default="", help="Per-step gate manifest JSON (e.g. ttmx/gates/step_b2.json)")
    pm.add_argument("--artifact", action="append", default=[], help="Required gate artifact JSON path (repeatable)")
    pm.add_argument("--no-require-commit", action="store_true", help="Allow artifacts without git_commit field (default: require commit)")

    args = p.parse_args(argv)
    reg = default_registry()

    def reasoning_effort(tok) -> str:
        """The default effort of the server, checked before the model is loaded."""
        effort = tok.default_reasoning_effort if args.reasoning_effort is None else args.reasoning_effort
        if effort not in tok.reasoning_efforts:
            p.error(f"--reasoning-effort (TTMX_REASONING_EFFORT) {effort!r}: expected one of {', '.join(tok.reasoning_efforts)}")
        return effort

    def _run_cpu_suites(root: Path) -> Tuple[int, int]:
        import subprocess

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{root}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(root)
        suites = [
            ("host_kernels_build", [sys.executable, str(root / "ttmx/kernels/host_build.py")]),
            ("import_lint", [sys.executable, str(root / "ttmx/tests/test_import_lint.py")]),
            ("core_and_mock", [sys.executable, str(root / "ttmx/tests/test_core_and_mock.py")]),
            ("m2_contract", [sys.executable, str(root / "ttmx/tests/test_m2_contract.py")]),
            ("m2_borrowed_design", [sys.executable, str(root / "ttmx/tests/test_m2_borrowed_design.py")]),
            ("m3_scheduler_fake", [sys.executable, str(root / "ttmx/tests/test_m3_scheduler_fake.py")]),
            ("kernel_standalone", [sys.executable, str(root / "ttmx/tests/test_kernel_standalone.py")]),
            ("planner_and_eval", [sys.executable, str(root / "ttmx/tests/test_planner_and_eval.py")]),
            ("idx_k_tail_sync", [sys.executable, str(root / "ttmx/tests/test_idx_k_tail_sync_regression.py")]),
            ("step_a_serving", [sys.executable, str(root / "ttmx/tests/test_step_a_serving_fixes.py")]),
            ("stream_text", [sys.executable, str(root / "ttmx/tests/test_stream_text_cpu.py")]),
            ("token_delivery", [sys.executable, str(root / "ttmx/tests/test_token_delivery_cpu.py")]),
            ("failed_prefill", [sys.executable, str(root / "ttmx/tests/test_failed_prefill_cpu.py")]),
            ("reasoning_effort", [sys.executable, str(root / "ttmx/tests/test_reasoning_effort_cpu.py")]),
            ("step_b1_page_tables", [sys.executable, str(root / "ttmx/tests/test_step_b1_page_tables_cpu.py")]),
            ("step_b2_shared_262k", [sys.executable, str(root / "ttmx/tests/test_step_b2_shared_262k_cpu.py")]),
            ("padded_prefill", [sys.executable, str(root / "ttmx/tests/test_padded_prefill_cpu.py")]),
            ("moe_device_topk", [sys.executable, str(root / "ttmx/tests/test_moe_device_topk_cpu.py")]),
            ("fused_wide_prefill", [sys.executable, str(root / "ttmx/tests/test_fused_wide_prefill_cpu.py")]),
            ("wide_rows_prefill", [sys.executable, str(root / "ttmx/tests/test_wide_rows_prefill_cpu.py")]),
            ("fused_gdp_prefill", [sys.executable, str(root / "ttmx/tests/test_fused_gdp_prefill_cpu.py")]),
            ("batched_drafts", [sys.executable, str(root / "ttmx/tests/test_batched_drafts_cpu.py")]),
            ("prefix_store", [sys.executable, str(root / "ttmx/tests/test_prefix_store_cpu.py")]),
            ("prefix_io", [sys.executable, str(root / "ttmx/tests/test_prefix_io_cpu.py")]),
            ("sparse_prefill", [sys.executable, str(root / "ttmx/tests/test_sparse_prefill_cpu.py")]),
            ("sparkdash_bench", [sys.executable, str(root / "ttmx/tests/test_sparkdash_bench_cpu.py")]),
            ("integration_pairs", [sys.executable, str(root / "ttmx/tests/test_integration_pairs_cpu.py")]),
            ("fast_prefill", [sys.executable, str(root / "ttmx/tests/test_fast_prefill_cpu.py")]),
            ("expert_batches", [sys.executable, str(root / "ttmx/tests/test_expert_batches_cpu.py")]),
            ("fused_ffn_act", [sys.executable, str(root / "ttmx/tests/test_fused_ffn_act_cpu.py")]),
            ("lookup_drafter", [sys.executable, str(root / "ttmx/tests/test_lookup_drafter.py")]),
            ("wide_norm", [sys.executable, str(root / "ttmx/tests/test_wide_norm_cpu.py")]),
            ("draws", [sys.executable, str(root / "ttmx/tests/test_draws_cpu.py")]),
            ("batched_minp", [sys.executable, str(root / "ttmx/tests/test_batched_minp_cpu.py")]),
            ("lane_packing", [sys.executable, str(root / "ttmx/tests/test_lane_packing_cpu.py")]),
            ("kv_row_append", [sys.executable, str(root / "ttmx/tests/test_kv_row_append_cpu.py")]),
            ("tile_copy", [sys.executable, str(root / "ttmx/tests/test_tile_copy_cpu.py")]),
            ("mock_server_cpu", [sys.executable, str(root / "ttmx/tests/test_mock_server_cpu.py")]),
            ("no_new_programs", [sys.executable, str(root / "ttmx/tests/test_no_new_programs_mock.py")]),
            ("row_kv_gather", [sys.executable, str(root / "ttmx/tests/test_row_kv_gather_cpu.py")]),
            ("l1_scores", [sys.executable, str(root / "ttmx/tests/test_l1_scores_cpu.py")]),
            ("coupled_drafts", [sys.executable, str(root / "ttmx/tests/test_coupled_drafts_cpu.py")]),
            ("dsa_topk", [sys.executable, str(root / "ttmx/tests/test_dsa_topk_cpu.py")]),
            ("trace_prog_cache_guard", [sys.executable, str(root / "ttmx/tests/test_trace_prog_cache_guard.py")]),
            ("dangling_solo_trace_fix", [sys.executable, str(root / "ttmx/tests/test_dangling_solo_trace_fix.py")]),
            ("traced_prefill_cpu", [sys.executable, str(root / "ttmx/tests/test_traced_prefill_cpu.py")]),
            ("group_prefill_cpu", [sys.executable, str(root / "ttmx/tests/test_group_prefill_cpu.py")]),
            ("guess_thinking_cpu", [sys.executable, str(root / "ttmx/tests/test_guess_thinking_cpu.py")]),
            ("short_prompt_traces_cpu", [sys.executable, str(root / "ttmx/tests/test_short_prompt_traces_cpu.py")]),
            ("chunk_plan_cpu", [sys.executable, str(root / "ttmx/tests/test_chunk_plan_cpu.py")]),
            ("conv_history_cpu", [sys.executable, str(root / "ttmx/tests/test_conv_history_cpu.py")]),
            ("batched_tiers", [sys.executable, str(root / "ttmx/tests/test_batched_tiers_cpu.py")]),
            ("decode_tier_cpu", [sys.executable, str(root / "ttmx/tests/test_decode_tier_cpu.py")]),
            ("kv_wipe_cpu", [sys.executable, str(root / "ttmx/tests/test_kv_wipe_cpu.py")]),
            ("bundles_and_tools_cpu", [sys.executable, str(root / "ttmx/tests/test_bundles_and_tools_cpu.py")]),
            ("rapidtt_cpu", [sys.executable, str(root / "ttmx/tests/test_rapidtt_cpu.py")]),
            ("update_cpu", [sys.executable, str(root / "ttmx/tests/test_update_cpu.py")]),
            ("emx_cpu", [sys.executable, str(root / "ttmx/tests/test_emx_cpu.py")]),
            ("neighbour_gate_cpu", [sys.executable, str(root / "ttmx/tests/test_neighbour_gate_cpu.py")]),
            ("soak_cpu", [sys.executable, str(root / "ttmx/tests/test_soak_cpu.py")]),
            ("chips_cpu", [sys.executable, str(root / "ttmx/tests/test_chips_cpu.py")]),
            ("doctor_cpu", [sys.executable, str(root / "ttmx/tests/test_doctor_cpu.py")]),
            ("baremetal_backend_cpu", [sys.executable, str(root / "ttmx/tests/test_baremetal_backend_cpu.py")]),
            ("api_checks_cpu", [sys.executable, str(root / "ttmx/tests/test_api_checks_cpu.py")]),
            ("prefill_turns_cpu", [sys.executable, str(root / "ttmx/tests/test_prefill_turns_cpu.py")]),
            ("one_long_slot_cpu", [sys.executable, str(root / "ttmx/tests/test_one_long_slot_cpu.py")]),
            ("solo_traces_cpu", [sys.executable, str(root / "ttmx/tests/test_solo_traces_cpu.py")]),
            ("master_followup_cpu", [sys.executable, str(root / "ttmx/tests/test_master_followup_cpu.py")]),
            ("b7_trace_arena_cpu", [sys.executable, str(root / "ttmx/tests/test_b7_trace_arena_cpu.py")]),
            ("bundles_and_tools_cpu", [sys.executable, str(root / "ttmx/tests/test_bundles_and_tools_cpu.py")]),
            ("rapidtt_cpu", [sys.executable, str(root / "ttmx/tests/test_rapidtt_cpu.py")]),
            ("update_cpu", [sys.executable, str(root / "ttmx/tests/test_update_cpu.py")]),
            ("preflight_check", [sys.executable, str(root / "preflight_check.py")]),
        ]
        for name, cmd in suites:
            print(f"=== ttmx test: {name} ===", flush=True)
            t0 = time.monotonic()
            rc = subprocess.call(cmd, cwd=str(root), env=env)
            if rc != 0:
                how = f"rc={rc}"
                if rc < 0:
                    sent = signal.Signals(-rc)
                    outside = sent in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGKILL)
                    how += f", ended by {sent.name}" + (" from outside, no check failed" if outside else "")
                print(f"FAILED: {name} ({how}) after {time.monotonic() - t0:.0f} s", flush=True)
                return rc, len(suites)
        return 0, len(suites)

    if args.cmd == "test":
        root = Path(__file__).resolve().parent.parent
        rc, _ = _run_cpu_suites(root)
        if rc == 0:
            print("ALL TTMX CPU SUITES + PREFLIGHT PASSED", flush=True)
        return rc

    if args.cmd == "premerge":
        import subprocess

        root = Path(__file__).resolve().parent.parent
        rc, n_suites = _run_cpu_suites(root)
        if rc != 0:
            print("PREMERGE FAILED: CPU suites / preflight failed", flush=True)
            return rc

        head_full = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        head_short = head_full[:7]
        covers: Sequence[str] = ("ttmx/core", "ttmx/api", "ttmx/backend/ttnn", "ttmx/models", "ttmx/cli.py")
        art_paths: List[Path] = []
        carried_over: List[dict] = []
        if args.manifest:
            mf = Path(args.manifest) if Path(args.manifest).is_absolute() else (root / args.manifest)
            if not mf.is_file():
                print(f"PREMERGE FAILED: missing manifest {mf}", flush=True)
                return 1
            mdata = json.loads(mf.read_text(encoding="utf-8"))
            covers = tuple(mdata.get("covers", covers))
            art_paths.extend(Path(a) if Path(a).is_absolute() else (root / a) for a in mdata.get("artifacts", []))
            carried_over = list(mdata.get("carried_over", []))
        art_paths.extend(Path(a) if Path(a).is_absolute() else (root / a) for a in args.artifact)
        failures = verify_premerge_artifacts(
            root,
            art_paths,
            head_full=head_full,
            covers=covers,
            require_commit=not args.no_require_commit,
        )
        # Verify carried-over artifacts: commit matches entry.commit, all_pass=True, AND git diff on entry.covers is empty!
        for co in carried_over:
            co_p = Path(co["path"]) if Path(co["path"]).is_absolute() else (root / co["path"])
            co_commit = str(co.get("commit", ""))
            co_covers = list(co.get("covers", []))
            if not co_p.is_file():
                failures.append(f"missing carried-over artifact: {co_p}")
                continue
            try:
                co_data = json.loads(co_p.read_text(encoding="utf-8"))
            except Exception as exc:
                failures.append(f"invalid carried-over JSON {co_p}: {exc}")
                continue
            if co_data.get("all_pass") is not True:
                failures.append(f"{co_p.name} (carried_over): all_pass={co_data.get('all_pass')!r} (expected True)")
            art_c = str(co_data.get("git_commit", ""))
            if not co_commit or not (art_c.startswith(co_commit[:7]) or co_commit.startswith(art_c[:7])):
                failures.append(f"{co_p.name} (carried_over): commit={art_c!r} != declared {co_commit!r}")
            if not co_covers:
                failures.append(f"{co_p.name} (carried_over): non-empty 'covers' list is mandatory")
            else:
                diff_out = subprocess.check_output(
                    ["git", "-C", str(root), "diff", "--name-only", f"{co_commit}..HEAD", "--", *co_covers],
                    text=True,
                ).strip()
                if diff_out:
                    failures.append(f"{co_p.name} (carried_over): covered files changed since {co_commit}: {diff_out.splitlines()}")
        if failures:
            print("PREMERGE FAILED:", flush=True)
            for f in failures:
                print(f"  - {f}", flush=True)
            return 1
        print(
            f"PREMERGE PASS (commit={head_short}, suites={n_suites}/{n_suites}, "
            f"artifacts={len(art_paths)}/{len(art_paths)}, carried_over={len(carried_over)}/{len(carried_over)})",
            flush=True,
        )
        return 0

    if args.cmd == "rapidtt":
        import subprocess

        def _call_clean(cmd: List[str], env: dict) -> int:
            try:
                return subprocess.call(cmd, env=env)
            except KeyboardInterrupt:
                return 130

        rdir = Path(args.rapidtt_dir).expanduser() if getattr(args, "rapidtt_dir", "") else None
        rhome = Path(args.home).expanduser() if getattr(args, "home", "") else None
        rmachine = Path(args.machine).expanduser() if getattr(args, "machine", "") else None
        if args.rapidtt_cmd == "list":
            print(json.dumps(list_rapidtt_catalog(rapidtt_dir=rdir, home=rhome), indent=2))
            return 0
        if args.rapidtt_cmd == "setup":
            bin_path, rc = run_rapidtt_setup(
                rapidtt_dir=rdir,
                home=rhome,
                hosts=args.hosts,
                machine=rmachine,
            )
            if rc == 0:
                print(json.dumps({"rapidtt_bin": str(bin_path), "status": "ok"}, indent=2))
            return rc
        resolved = resolve_rapidtt_target(args.model, allow_bare=True)
        if resolved is None:
            p.error(f"Unknown RapidTT model {args.model!r}; run `ttmx rapidtt list` to see supported models")
        spec, level = resolved
        model_arg = format_rapidtt_model_arg(spec, level)
        bin_path = ensure_rapidtt_installed(rapidtt_dir=rdir)
        env = build_rapidtt_env(home=rhome)
        if args.rapidtt_cmd == "levels":
            cmd = build_rapidtt_levels_cmd(
                bin_path,
                spec.model_id,
                cards=args.cards,
                home=rhome,
                hosts=args.hosts,
                machine=rmachine,
            )
            return _call_clean(cmd, env)
        if args.rapidtt_cmd == "get":
            cmd = build_rapidtt_get_cmd(
                bin_path,
                model_arg,
                cards=args.cards,
                host_rank=args.host_rank,
                jobs=args.jobs,
                list_only=args.list_only,
                check_sha=args.check_sha,
                home=rhome,
                machine=rmachine,
            )
            return _call_clean(cmd, env)
        if args.rapidtt_cmd == "serve":
            if not has_rapidtt_runtime(home=rhome):
                print("ttmx: RapidTT runtime not found; run `ttmx rapidtt setup` first.", file=sys.stderr)
                return 1
            if not args.hosts:
                bad_iommu = check_rapidtt_iommu()
                if bad_iommu:
                    print(format_iommu_error(bad_iommu), file=sys.stderr)
                    return 1
            extra = list(args.extra or [])
            if extra and extra[0] == "--":
                extra = extra[1:]
            cmd = build_rapidtt_serve_cmd(
                bin_path,
                model_arg,
                host=args.host,
                port=args.port,
                cards=args.cards,
                hosts=args.hosts,
                batch=args.batch,
                kv_pool=args.kv_pool,
                max_model_len=args.max_model_len,
                home=rhome,
                machine=rmachine,
                no_images=args.no_images,
                extra_args=extra,
            )
            return _call_clean(cmd, env)

    if args.cmd == "pull":
        rt_resolved = resolve_rapidtt_target(args.repo_id, allow_bare=False)
        if rt_resolved is not None:
            import subprocess

            spec, level = rt_resolved
            rdir = Path(args.rapidtt_dir).expanduser() if args.rapidtt_dir else None
            rhome = Path(args.rapidtt_home).expanduser() if args.rapidtt_home else None
            rmachine = Path(args.rapidtt_machine).expanduser() if args.rapidtt_machine else None
            bin_path = ensure_rapidtt_installed(rapidtt_dir=rdir)
            cmd = build_rapidtt_get_cmd(
                bin_path,
                format_rapidtt_model_arg(spec, level),
                cards=args.cards,
                host_rank=args.host_rank,
                jobs=args.jobs,
                home=rhome,
                machine=rmachine,
            )
            try:
                return subprocess.call(cmd, env=build_rapidtt_env(home=rhome))
            except KeyboardInterrupt:
                return 130
        cdir = Path(args.cache_dir).expanduser() if args.cache_dir else None
        manifest = pull_bundle(args.repo_id, cache_dir=cdir, revision=args.revision, with_weights=bool(args.with_weights))
        print(json.dumps(manifest.to_summary(), indent=2))
        return 0

    if args.cmd == "list-bundles":
        cdir = Path(args.cache_dir).expanduser() if args.cache_dir else None
        print(json.dumps([b.to_summary() for b in list_bundles(cache_dir=cdir)], indent=2))
        return 0

    if args.cmd == "remove-bundle":
        cdir = Path(args.cache_dir).expanduser() if args.cache_dir else None
        gone = resolve_bundle(args.name, cache_dir=cdir)
        ok = remove_bundle(args.name, cache_dir=cdir)
        if ok and gone is not None:
            doctor.forget(gone.bundle_dir)
        if not ok:
            print(f"Bundle not found in cache: {args.name}", file=sys.stderr)
            return 1
        print(f"Removed bundle: {args.name}")
        return 0

    if args.cmd == "update":
        rdir = Path(args.rapidtt_dir).expanduser() if args.rapidtt_dir else None
        rep = run_update(
            check_only=bool(args.check),
            update_catalog=bool(args.catalog),
            include_community=bool(args.include_community),
            update_rapidtt=bool(args.rapidtt),
            target_ref=str(args.ref or ""),
            rapidtt_dir=rdir,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("status") == "ok" else 1

    if args.cmd == "emx":
        if args.emx_cmd == "manifest":
            sys.stdout.write(render_emx_manifest(devices=args.devices))
            return 0
        if args.emx_cmd == "setup":
            rep = setup_emx_engine(
                emx_bin=args.emx_bin or None,
                devices=args.devices,
                force=not bool(args.no_force),
                dry_run=bool(args.dry_run),
            )
            print(json.dumps(rep, indent=2))
            return 0 if rep.get("status") == "ok" else 1
        if args.emx_cmd == "sync":
            cdir = Path(args.cache_dir).expanduser() if args.cache_dir else None
            rep = sync_bundles_to_emx(
                emx_bin=args.emx_bin or None,
                cache_dir=cdir,
                models=args.models or None,
                force=not bool(args.no_force),
                dry_run=bool(args.dry_run),
            )
            print(json.dumps(rep, indent=2))
            return 0 if rep.get("status") == "ok" else 1
        return 2

    if args.cmd == "sync-catalog":
        cdir = Path(args.cache_dir).expanduser() if args.cache_dir else None
        out_p = Path(args.out).expanduser() if args.out else None
        authors = [a.strip() for a in str(args.authors).split(",") if a.strip()]
        rep = sync_hf_catalog(
            cache_dir=cdir,
            out_path=out_p,
            authors=authors,
            include_community=bool(args.include_community),
        )
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            summary = {
                "synced_at": rep["synced_at"],
                "path": rep["path"],
                "total": rep["total"],
                "new_count": rep["new_count"],
                "errors": rep["errors"],
            }
            print(json.dumps(summary, indent=2))
        return 0 if not rep["errors"] or rep["total"] > 0 else 1

    if args.cmd == "list-models":
        plugins = [
            {
                "name": m.name,
                "arch": m.arch,
                "interface_version": m.interface_version,
                "supported_chips": list(m.supported_chips),
                "formats": list(m.formats),
                "max_ctx": m.max_ctx,
                "kind": "plugin",
            }
            for m in reg.list_models()
        ]
        if args.group:
            out: Dict[str, Any] = {
                "group": args.group,
                "bundles": list_catalog(group=args.group),
            }
        else:
            out = {
                "plugins": plugins,
                "baremetal_bundles": list_catalog(group="baremetal-regen"),
                "official_catalog": list_catalog(group="official-catalog"),
                "community_bundles": list_catalog(group="community-xylolabs"),
                "rapidtt_models": list_rapidtt_catalog(),
            }
        if args.include_synced:
            out["synced_hf_catalog"] = load_synced_catalog()
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "check-model":
        from ttmx.check_model import check_model

        rep = check_model(args.name, mode=args.mode)
        print(json.dumps(rep, indent=2))
        return 0 if rep["all_pass"] else 1

    if args.cmd == "doctor":
        reports = doctor.check_all(args.model, accept=args.accept, cache_dir=Path(args.cache_dir) if args.cache_dir else None)
        if args.model and not reports:
            print(f"ttmx: no installed bundle {args.model}: see `ttmx list-bundles`", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps([{**vars(r), "ok": r.ok} for r in reports], indent=2))
        for r in [] if args.json else reports:
            print(f"{r.model}: {'CANNOT START' if r.blocking else 'ok' if r.ok else 'CHECK'}")
            for title, lines in (("missing", r.missing), ("changed", r.changed), ("", r.notes)):
                for line in lines:
                    print(f"  {title + ': ' if title else ''}{line}")
        return 0 if all(r.ok for r in reports) else 1

    if args.cmd == "stop":
        try:
            stopped = chips.stop_server()
        except RuntimeError as exc:
            print(f"ttmx: {exc}", file=sys.stderr)
            return 1
        print("ttmx: stopped" if stopped else "ttmx: no model is running that `ttmx serve` started")
        return 0

    if args.cmd == "chips":
        if args.chips_cmd == "status":
            print(json.dumps({"chips": len(chips.present()), "last_model": chips.last_model(), "last_engine": chips.last_engine(), "server_pid": chips.server_pid(), "in_use_by": chips.users()}, indent=2))
            return 0
        try:
            chips.reset() if args.chips_cmd == "reset" else chips.prepare(args.engine, args.devices)
        except RuntimeError as exc:
            print(f"ttmx: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.cmd in ("serve", "switch"):

        def prepare_chips(engine: str, devices: int, model: str) -> None:
            try:
                chips.prepare(engine, devices, model=model, server=True, replace=args.cmd == "switch", may_reset=args.chip_reset)
            except RuntimeError as exc:
                raise SystemExit(f"ttmx: {exc}")

        set_server_flags(SERVE_PREFILL, args.fast_prefill)
        set_server_flags(SERVE_DECODE, args.fast_decode)
        api_key = os.environ.get("TTMX_API_KEY", "")

        if args.backend == "baremetal" and args.baremetal_lib:
            from ttmx.backend.baremetal import BaremetalCLibAdapter, BaremetalTokenizer, Hy41Tokenizer

            model_dir = args.model_dir or args.model
            served_name = args.served_model_name or args.model
            tok_json = Path(model_dir) / "tokenizer.json"
            if hasattr(ctypes.CDLL(args.baremetal_lib), "hy41_engine_create"):
                if not tok_json.is_file():
                    p.error(f"{tok_json} is missing: copy it from the tencent/Hy4.1-flash checkpoint")
                tok = Hy41Tokenizer(args.baremetal_lib, tok_json)
            else:
                tok = BaremetalTokenizer(args.baremetal_lib, tok_json if tok_json.is_file() else None)
            effort = reasoning_effort(tok)
            prepare_chips(Path(args.baremetal_lib).name, args.tp, served_name)
            adapter = BaremetalCLibAdapter(
                args.baremetal_lib,
                model_dir,
                model_id=served_name,
                num_chips=args.tp,
                max_seq_len=int(args.max_seq_len) if args.max_seq_len is not None else 8192,
                enable_dspark=args.baremetal_dspark,
                kv_ram_gb=args.kv_ram_gb,
            )
            return serve_in_process(
                args.host,
                args.port,
                adapter,
                tok,
                model_name=served_name,
                total_slots=1,
                api_key=api_key,
                max_queue_depth=args.max_queue_depth,
                queue_timeout_s=args.queue_timeout_s,
                concurrent_decode_share=args.concurrent_decode_share,
                prefix_cache_gb=args.prefix_cache_gb,
                default_reasoning_effort=effort,
            )

        # Check if user passed a RapidTT target (`rapidtt/<model>[:<level>]`, `Drednauts/rapidtt-*`, or `--backend rapidtt`)
        registered_names = {m.name for m in reg.list_models()}
        bundle_target = args.target or (args.model if args.model not in registered_names else "")
        if bundle_target and args.backend != "fake":
            rt_resolved = resolve_rapidtt_target(bundle_target, allow_bare=(args.backend == "rapidtt"))
            if rt_resolved is not None:
                import subprocess

                spec, level = rt_resolved
                rdir = Path(args.rapidtt_dir).expanduser() if args.rapidtt_dir else None
                rhome = Path(args.rapidtt_home).expanduser() if args.rapidtt_home else None
                rmachine = Path(args.rapidtt_machine).expanduser() if args.rapidtt_machine else None
                bin_path = ensure_rapidtt_installed(rapidtt_dir=rdir)
                if not has_rapidtt_runtime(home=rhome):
                    print("ttmx: RapidTT runtime not found; run `ttmx rapidtt setup` first.", file=sys.stderr)
                    return 1
                if not args.rapidtt_hosts:
                    bad_iommu = check_rapidtt_iommu()
                    if bad_iommu:
                        print(format_iommu_error(bad_iommu), file=sys.stderr)
                        return 1
                cmd = build_rapidtt_serve_cmd(
                    bin_path,
                    format_rapidtt_model_arg(spec, level),
                    host=args.host,
                    port=args.port,
                    cards=args.cards,
                    hosts=args.rapidtt_hosts,
                    batch=args.max_num_seqs if args.max_num_seqs > 1 else None,
                    kv_pool=args.kv_pool,
                    max_model_len=args.max_seq_len,
                    home=rhome,
                    machine=rmachine,
                    no_images=args.no_images,
                )
                if not args.rapidtt_hosts:
                    prepare_chips("rapidtt", args.cards or len(chips.present()), bundle_target)
                try:
                    return subprocess.call(cmd, env=build_rapidtt_env(api_key=api_key, home=rhome))
                except KeyboardInterrupt:
                    return 130
            if args.backend == "rapidtt":
                p.error(f"Unknown RapidTT model {bundle_target!r}; run `ttmx rapidtt list` to see supported models")

        # Check if user passed a ttx.bundle/v1 target (local bundle dir, catalog alias, cached bundle, or HF repo_id)
        if bundle_target and args.backend != "fake":
            cdir = Path(args.cache_dir).expanduser() if args.cache_dir else None
            is_catalog = lookup_catalog(bundle_target) is not None
            auto_pull = bool(args.pull or is_catalog or ("/" in bundle_target and not Path(bundle_target).exists()))
            manifest_b = resolve_bundle(bundle_target, cache_dir=cdir, auto_pull=auto_pull)
            if manifest_b is not None:
                served_name = args.served_model_name or manifest_b.weights_repo_id or manifest_b.name
                eff_ctx = args.max_seq_len if args.max_seq_len is not None else manifest_b.max_model_len
                if manifest_b.is_diffusion or args.backend == "diffusion":
                    prepare_chips(manifest_b.chip_engine, manifest_b.devices, emx_model_name_for_bundle(manifest_b))
                    from ttmx.backend.diffusion import serve_diffusion_bundle

                    return serve_diffusion_bundle(
                        manifest_b.bundle_dir,
                        host=args.host,
                        port=args.port,
                        model_id=served_name,
                        max_ctx=eff_ctx,
                        api_key=api_key,
                        so_override=args.baremetal_lib,
                    )
                import shutil
                import subprocess

                if manifest_b.kind == "tt-model-container" and not manifest_b.serve_command:
                    tt_cli = shutil.which("tt-model") or shutil.which("tt")
                    if tt_cli:
                        prepare_chips(manifest_b.chip_engine, manifest_b.devices, emx_model_name_for_bundle(manifest_b))
                        cat_e = lookup_catalog(bundle_target)
                        target_id = cat_e.repo_id if cat_e is not None else str(manifest_b.bundle_dir)
                        try:
                            return subprocess.call([tt_cli, "serve", target_id, "--port", str(args.port)])
                        except KeyboardInterrupt:
                            return 130
                    print(
                        f"ttmx: {manifest_b.name} ({manifest_b.spec}) is an OCI container bundle (no run.sh).\n"
                        f"      Install Tenstorrent's `tt` / `tt-model` CLI to run container bundles, or use a\n"
                        f"      standalone v6 TT-NN bundle (e.g. `ttmx serve xylo-ornith-1.5-9b`) or bare-metal bundle.",
                        file=sys.stderr,
                    )
                    return 1

                if manifest_b.needs_install:
                    print(f"ttmx: provisioning isolated venv for {manifest_b.name} via install.sh ...", file=sys.stderr, flush=True)
                    irc = ensure_bundle_venv(manifest_b)
                    if irc != 0:
                        print(f"ttmx: install.sh failed (rc={irc}) in {manifest_b.bundle_dir}", file=sys.stderr)
                        return irc

                cmd = build_bundle_serve_cmd(
                    manifest_b,
                    host=args.host,
                    port=args.port,
                    served_name=served_name,
                    max_ctx=eff_ctx,
                )
                try:
                    cmd += bundle_weights_args(manifest_b, args.weights)
                except ValueError as exc:
                    print(f"ttmx: {exc}", file=sys.stderr)
                    return 1
                health = doctor.check(manifest_b)
                for line in health.changed:
                    print(f"ttmx: WARNING: changed: {line}", file=sys.stderr)
                if health.blocking:
                    for line in health.blocking:
                        print(f"ttmx: missing: {line}", file=sys.stderr)
                    print(f"ttmx: not starting {health.model}. If it does not need these weights any more: `ttmx doctor --accept {args.target or args.model}`", file=sys.stderr)
                    return 1
                if api_key and manifest_b.ignores_api_key:
                    print(
                        f"ttmx: WARNING: this version of {emx_model_name_for_bundle(manifest_b)} has no API key support, so TTMX_API_KEY does not protect it. "
                        "Anyone who can reach its port can use it: keep --host 127.0.0.1.",
                        file=sys.stderr,
                    )
                prepare_chips(manifest_b.chip_engine, manifest_b.devices, emx_model_name_for_bundle(manifest_b))
                try:
                    # tt-lab engines read the key from TTX_API_KEY
                    return subprocess.call(cmd, env={**os.environ, "TTX_API_KEY": api_key} if api_key else None)
                except KeyboardInterrupt:
                    return 130

        if args.backend == "fake":
            served_name = args.served_model_name or args.model
            adapter = FakeModelAdapter(max_seq_len=args.max_seq_len, model_id=served_name)
            tok = FakeTokenizer()
            return serve_in_process(
                args.host,
                args.port,
                adapter,
                tok,
                model_name=served_name,
                total_slots=args.max_num_seqs,
                api_key=api_key,
                max_queue_depth=args.max_queue_depth,
                queue_timeout_s=args.queue_timeout_s,
                concurrent_decode_share=args.concurrent_decode_share,
                prefix_cache_gb=args.prefix_cache_gb,
                default_reasoning_effort=reasoning_effort(tok),
            )

        # Resolve registered model plugin (or infer 'nemochonk' when a model dir is passed by emx)
        model_key = args.model
        model_dir = args.model_dir
        if model_key not in {m.name for m in reg.list_models()} and Path(model_key).is_dir():
            model_dir = model_key
            model_key = "nemochonk"
        manifest = reg.get(model_key)
        model_dir = model_dir or manifest.default_model_dir
        served_name = args.served_model_name or manifest.name

        if not args.in_process and args.max_num_seqs > 1:
            raise SystemExit(
                f"ERROR: --max-num-seqs {args.max_num_seqs} is not supported without --in-process "
                "(the subprocess stdio protocol serves 1 slot at a time). Pass --in-process for multi-slot."
            )

        tok_cls = reg.load_tokenizer_cls(manifest.name)
        tok = tok_cls(model_dir)
        default_effort = reasoning_effort(tok)

        eff_max_seq_len = int(args.max_seq_len) if args.max_seq_len is not None else int(manifest.max_ctx)
        exp_max_ctx = int(args.max_seq_len) if args.max_seq_len is not None else None
        if args.lock_mode != "emx":  # emx has done it before the launch, see launch.prepare in deploy/emx/ttmx.yaml
            prepare_chips(manifest.name if "baremetal" in manifest.arch else chips.TT_METAL, max(manifest.supported_chips), served_name)
        if args.in_process:
            adapter_cls = reg.load_adapter_cls(manifest.name)
            adapter = adapter_cls(
                model_dir=model_dir,
                stock_cache=args.stock_cache,
                k1_cache=args.k1_cache,
                max_seq_len=eff_max_seq_len,
                lock_mode=args.lock_mode,
                warmup=not args.no_warmup,
                max_slots=args.max_num_seqs,
                precision=args.precision,
                kv_pool_blocks=args.kv_pool_blocks,
                tt_metal_pin=args.tt_metal_pin,
            )
            return serve_in_process(
                args.host,
                args.port,
                adapter,
                tok,
                model_name=served_name,
                total_slots=args.max_num_seqs,
                api_key=api_key,
                expected_precision=args.precision,
                expected_max_ctx=exp_max_ctx,
                expected_pin=args.tt_metal_pin,
                max_queue_depth=args.max_queue_depth,
                queue_timeout_s=args.queue_timeout_s,
                concurrent_decode_share=args.concurrent_decode_share,
                prefix_cache_gb=args.prefix_cache_gb,
                default_reasoning_effort=default_effort,
                default_sampling=manifest.default_sampling,
            )

        env = os.environ.copy()
        env["NEMOCHONK_MAX_SEQ_LEN"] = str(eff_max_seq_len)
        env["NEMOCHONK_MAX_SLOTS"] = str(args.max_num_seqs)
        env["NEMOCHONK_MODEL_DIR"] = str(model_dir)
        env["TTMX_LOCK_MODE"] = args.lock_mode
        env["NEMOCHONK_PRECISION"] = args.precision
        env["TTMX_TT_METAL_PIN"] = args.tt_metal_pin
        env["TTMX_PREFIX_CACHE_GB"] = str(args.prefix_cache_gb)
        script = Path(__file__).resolve().parent / "scripts" / "ttmx_engine.sh"
        return serve_subprocess(
            args.host,
            args.port,
            [str(script)],
            tok,
            model_name=served_name,
            env=env,
            api_key=api_key,
            expected_precision=args.precision,
            expected_slots=args.max_num_seqs,
            expected_max_ctx=exp_max_ctx,
            expected_pin=args.tt_metal_pin,
            default_reasoning_effort=default_effort,
            default_sampling=manifest.default_sampling,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
