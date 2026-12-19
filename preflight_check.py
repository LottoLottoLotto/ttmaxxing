#!/usr/bin/env python3
"""Static pre-flight gate for NemoChonk-TT card scripts and server.

Refuses to launch if ANY checked .py file (outside nemochonk_tt/lifecycle.py):
  1. Calls raw ttnn.begin_trace_capture / end_trace_capture / release_trace / execute_trace.
  2. Has a bare `except:` or `except Exception:` around device/trace calls that does not re-raise.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent
ALLOW_RAW_TRACE = {
    (REPO_ROOT / "nemochonk_tt" / "lifecycle.py").resolve(),
    Path(__file__).resolve(),
}

RAW_TRACE_RE = re.compile(r"\bttnn\.(begin_trace_capture|end_trace_capture|release_trace|execute_trace)\b")
DEVICE_CALL_HINTS = (
    "ttnn.",
    "capture_trace",
    "execute_trace",
    "release_trace",
    "bench_traced",
    "all_reduce_tp",
    "verify_step",
    "prefill_chunked",
)


def _node_has_raise(nodes: List[ast.stmt]) -> bool:
    for n in ast.walk(ast.Module(body=nodes, type_ignores=[])):
        if isinstance(n, ast.Raise):
            return True
    return False


def _try_has_device_call(src_lines: List[str], node: ast.Try) -> bool:
    start = node.lineno - 1
    end = max((getattr(s, "end_lineno", s.lineno) for s in node.body), default=node.lineno)
    snippet = "\n".join(src_lines[start:end])
    return any(h in snippet for h in DEVICE_CALL_HINTS)


def check_file(path: Path) -> List[str]:
    rp = path.resolve()
    if rp in ALLOW_RAW_TRACE or not rp.exists():
        return []
    text = rp.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    errors: List[str] = []

    for lineno, line in enumerate(lines, 1):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        m = RAW_TRACE_RE.search(line)
        if m:
            errors.append(
                f"{rp}:{lineno}: forbidden raw '{m.group(0)}' outside nemochonk_tt/lifecycle.py "
                f"(use DeviceSession/SingleDeviceSession)"
            )

    try:
        tree = ast.parse(text, filename=str(rp))
    except SyntaxError as e:
        errors.append(f"{rp}:{e.lineno}: SyntaxError: {e.msg}")
        return errors

    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and _try_has_device_call(lines, node):
            for h in node.handlers:
                is_broad = (
                    h.type is None
                    or (isinstance(h.type, ast.Name) and h.type.id in ("Exception", "BaseException"))
                )
                if is_broad and not _node_has_raise(h.body):
                    errors.append(
                        f"{rp}:{h.lineno}: broad 'except' around device/trace call without re-raise "
                        f"(swallowing device errors risks leaking open trace/device state)"
                    )
    return errors


def collect_files(args: List[str]) -> List[Path]:
    files: List[Path] = []
    if "--all" in args:
        for p in sorted(REPO_ROOT.rglob("*.py")):
            if "__pycache__" not in p.parts:
                files.append(p)
        return files

    # Always check all importable package & server modules
    for sub in ("nemochonk_tt", "server"):
        d = REPO_ROOT / sub
        if d.exists():
            for p in sorted(d.rglob("*.py")):
                if "__pycache__" not in p.parts:
                    files.append(p)
    # Plus any explicitly named script(s)
    for a in args:
        if a.startswith("-"):
            continue
        p = Path(a)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.exists() and p.suffix == ".py" and p not in files:
            files.append(p)
    return files


def main() -> int:
    files = collect_files(sys.argv[1:])
    all_errors: List[str] = []
    for f in files:
        all_errors.extend(check_file(f))
    if all_errors:
        print(f"PREFLIGHT FAILED ({len(all_errors)} violation(s)):", file=sys.stderr)
        for err in all_errors:
            print(f"  {err}", file=sys.stderr)
        return 1
    print(f"PREFLIGHT OK ({len(files)} files checked, 0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
