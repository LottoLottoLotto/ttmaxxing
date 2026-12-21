# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""TTMaxxing (ttmx) CLI: `ttmx serve | check-model | list-models`."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from ttmx import __version__
from ttmx.api.server import serve_in_process, serve_subprocess
from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer
from ttmx.core.registry import default_registry


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="ttmx", description="TTMaxxing Tenstorrent inference engine")
    p.add_argument("--version", action="version", version=f"ttmx {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("serve", help="Start the ttmx HTTP server")
    sp.add_argument("--model", default="nemochonk", help="Registered model plugin name or local model dir")
    sp.add_argument("--model-dir", default="")
    sp.add_argument("--served-model-name", default="")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8010)
    sp.add_argument("--max-seq-len", type=int, default=None)
    sp.add_argument("--max-num-seqs", type=int, default=1)
    sp.add_argument("--tp", type=int, default=4)
    sp.add_argument("--backend", choices=("ttnn", "fake"), default="ttnn")
    sp.add_argument("--in-process", action="store_true", help="Run engine in-process (used inside Docker / emx)")
    sp.add_argument("--lock-mode", choices=("self", "emx", "none"), default=os.environ.get("TTMX_LOCK_MODE", "self"))
    sp.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    sp.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    sp.add_argument("--no-warmup", action="store_true")
    sp.add_argument("--precision", choices=("bfp8", "release"), default=os.environ.get("NEMOCHONK_PRECISION", "bfp8"))
    sp.add_argument("--tt-metal-pin", choices=("pinned", "cand"), default=os.environ.get("TTMX_TT_METAL_PIN", "cand"))

    cp = sub.add_parser("check-model", help="Run reusable conformance harness for a registered model")
    cp.add_argument("name", help="Registered model name (e.g. nemochonk)")
    cp.add_argument("--mode", choices=("fake", "card"), default="fake")

    sub.add_parser("list-models", help="List registered model plugins from model.toml manifests")
    sub.add_parser("test", help="Run all cardless CPU test suites, import lint, and preflight_check")

    args = p.parse_args(argv)
    reg = default_registry()

    if args.cmd == "test":
        import subprocess

        root = Path(__file__).resolve().parent.parent
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{root}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(root)
        suites = [
            ("import_lint", [sys.executable, str(root / "ttmx/tests/test_import_lint.py")]),
            ("core_and_mock", [sys.executable, str(root / "ttmx/tests/test_core_and_mock.py")]),
            ("m2_contract", [sys.executable, str(root / "ttmx/tests/test_m2_contract.py")]),
            ("m2_borrowed_design", [sys.executable, str(root / "ttmx/tests/test_m2_borrowed_design.py")]),
            ("m3_scheduler_fake", [sys.executable, str(root / "ttmx/tests/test_m3_scheduler_fake.py")]),
            ("kernel_standalone", [sys.executable, str(root / "ttmx/tests/test_kernel_standalone.py")]),
            ("planner_and_eval", [sys.executable, str(root / "ttmx/tests/test_planner_and_eval.py")]),
            ("idx_k_tail_sync", [sys.executable, str(root / "ttmx/tests/test_idx_k_tail_sync_regression.py")]),
            ("step_a_serving", [sys.executable, str(root / "ttmx/tests/test_step_a_serving_fixes.py")]),
            ("step_b1_page_tables", [sys.executable, str(root / "ttmx/tests/test_step_b1_page_tables_cpu.py")]),
            ("preflight_check", [sys.executable, str(root / "preflight_check.py")]),
        ]
        for name, cmd in suites:
            print(f"=== ttmx test: {name} ===", flush=True)
            rc = subprocess.call(cmd, cwd=str(root), env=env)
            if rc != 0:
                print(f"FAILED: {name} (rc={rc})", flush=True)
                return rc
        print("ALL TTMX CPU SUITES + PREFLIGHT PASSED", flush=True)
        return 0

    if args.cmd == "list-models":
        out = [
            {
                "name": m.name,
                "arch": m.arch,
                "interface_version": m.interface_version,
                "supported_chips": list(m.supported_chips),
                "formats": list(m.formats),
                "max_ctx": m.max_ctx,
            }
            for m in reg.list_models()
        ]
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "check-model":
        from ttmx.check_model import check_model

        rep = check_model(args.name, mode=args.mode)
        print(json.dumps(rep, indent=2))
        return 0 if rep["all_pass"] else 1

    if args.cmd == "serve":
        api_key = os.environ.get("TTMX_API_KEY", "")
        if args.backend == "fake":
            served_name = args.served_model_name or args.model
            adapter = FakeModelAdapter(max_seq_len=args.max_seq_len, model_id=served_name)
            tok = FakeTokenizer()
            return serve_in_process(
                args.host, args.port, adapter, tok, model_name=served_name, total_slots=args.max_num_seqs, api_key=api_key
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

        tok_cls = reg.load_tokenizer_cls(manifest.name)
        tok = tok_cls(model_dir)

        eff_max_seq_len = int(args.max_seq_len) if args.max_seq_len is not None else (33024 if args.max_num_seqs > 1 else 262144)
        exp_max_ctx = int(args.max_seq_len) if args.max_seq_len is not None else None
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
            )

        if args.max_num_seqs > 1:
            raise SystemExit(
                f"ERROR: --max-num-seqs {args.max_num_seqs} is not supported without --in-process "
                "(the subprocess stdio protocol serves 1 slot at a time). Pass --in-process for multi-slot."
            )

        env = os.environ.copy()
        env["NEMOCHONK_MAX_SEQ_LEN"] = str(eff_max_seq_len)
        env["NEMOCHONK_MAX_SLOTS"] = str(args.max_num_seqs)
        env["NEMOCHONK_MODEL_DIR"] = str(model_dir)
        env["TTMX_LOCK_MODE"] = args.lock_mode
        env["NEMOCHONK_PRECISION"] = args.precision
        env["TTMX_TT_METAL_PIN"] = args.tt_metal_pin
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
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
