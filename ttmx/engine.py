# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""TTMaxxing (ttmx) resident engine subprocess speaking Strata's stdin/stdout protocol."""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

from ttmx.api.protocol import run_protocol_loop
from ttmx.backend.fake import FakeModelAdapter
from ttmx.core.interfaces import TTModelAdapter
from ttmx.core.prefix_store import DEFAULT_BUDGET_GB
from ttmx.core.registry import default_registry


def main(argv: Optional[List[str]] = None) -> int:
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "w", buffering=1, encoding="utf-8")

    p = argparse.ArgumentParser(description="TTMaxxing (ttmx) resident engine")
    p.add_argument("--adapter", default="nemochonk")
    p.add_argument("--model-dir", default=os.environ.get("NEMOCHONK_MODEL_DIR", ""))
    p.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    p.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    p.add_argument("--max-seq-len", type=int, default=int(os.environ.get("NEMOCHONK_MAX_SEQ_LEN", "32768")))
    p.add_argument("--lock-mode", choices=("self", "emx", "none"), default=os.environ.get("TTMX_LOCK_MODE", "self"))
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--prefix-cache-gb", type=float, default=float(os.environ.get("TTMX_PREFIX_CACHE_GB", DEFAULT_BUDGET_GB)))
    args = p.parse_args(argv)

    adapter: Optional[TTModelAdapter] = None
    try:
        if args.adapter in ("mock", "fake"):
            adapter = FakeModelAdapter(max_seq_len=args.max_seq_len)
        else:
            reg = default_registry()
            manifest = reg.get(args.adapter)
            adapter_cls = reg.load_adapter_cls(manifest.name)
            model_dir = args.model_dir or manifest.default_model_dir
            adapter = adapter_cls(
                model_dir=model_dir,
                stock_cache=args.stock_cache,
                k1_cache=args.k1_cache,
                max_seq_len=args.max_seq_len,
                lock_mode=args.lock_mode,
                warmup=not args.no_warmup,
            )
        return run_protocol_loop(adapter, sys.stdin, proto_out, prefix_cache_gb=args.prefix_cache_gb)
    finally:
        if adapter is not None:
            print("[ttmx.engine] closing adapter cleanly...", file=sys.stderr, flush=True)
            adapter.close()
        proto_out.close()


if __name__ == "__main__":
    raise SystemExit(main())
