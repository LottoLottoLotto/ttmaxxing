#!/usr/bin/env python3
"""Verify all custom kernels and Python op modules are standalone (no models/demos/*,
models/tt_transformers, or deepseek_v3_b1 includes/imports on either tt-metal pin)."""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS_DIR = REPO_ROOT / "nemochonk_tt" / "kernels"

FORBIDDEN_RE = re.compile(
    r"(models/demos/|models\.demos\.|models/tt_transformers|models\.tt_transformers|\bdeepseek_v3_b1\b)"
)


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"//.*", "", text)


def test_kernels_and_ops_have_no_forbidden_includes_or_imports() -> None:
    violations: list[str] = []

    for ext in ("*.cpp", "*.h", "*.hpp"):
        for p in sorted(KERNELS_DIR.rglob(ext)):
            clean = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
            for lineno, line in enumerate(clean.splitlines(), 1):
                m = FORBIDDEN_RE.search(line)
                if m:
                    violations.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {m.group(0)}")

    for pkg in ("nemochonk_tt", "ttmx"):
        base = REPO_ROOT / pkg
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts or p.name == "test_kernel_standalone.py":
                continue
            for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                m = FORBIDDEN_RE.search(line)
                if m:
                    violations.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {m.group(0)}")

    assert not violations, "Forbidden model-tree include/import found:\n" + "\n".join(violations)


if __name__ == "__main__":
    test_kernels_and_ops_have_no_forbidden_includes_or_imports()
    print("test_kernel_standalone: PASS (0 forbidden includes/imports)")
