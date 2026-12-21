# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""TTMaxxing (ttmx) CLI entry point."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

from ttmx.server import serve_forever


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="ttmx", description="TTMaxxing Tenstorrent inference engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("serve", help="Start the ttmx HTTP server + resident engine")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8010)
    sp.add_argument("--adapter", choices=("nemochonk", "mock"), default="nemochonk")
    sp.add_argument("--model-dir", default=os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    sp.add_argument("--max-seq-len", type=int, default=int(os.environ.get("NEMOCHONK_MAX_SEQ_LEN", "32768")))
    args = p.parse_args(argv)

    if args.cmd == "serve":
        tekken = Path(args.model_dir) / "tekken.json"
        env = os.environ.copy()
        env["NEMOCHONK_MAX_SEQ_LEN"] = str(args.max_seq_len)
        env["NEMOCHONK_MODEL_DIR"] = str(args.model_dir)
        if args.adapter == "mock":
            engine_cmd = [sys.executable, "-m", "ttmx.engine", "--adapter", "mock", "--max-seq-len", str(args.max_seq_len)]
            model_name = "Mock-NemoChonk"
        else:
            script = Path(__file__).resolve().parent / "scripts" / "ttmx_engine.sh"
            engine_cmd = [str(script)]
            model_name = "NemoChonk-Nano-95B-A7B-Preview"
        return serve_forever(args.host, args.port, engine_cmd, tekken, model_name=model_name, env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
