# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""AST import-lint test enforcing strict one-way package boundaries in ttmx/.

Rules enforced:
  - ttmx.core    must NOT import: ttnn, torch, ttmx.api, ttmx.backend, ttmx.blocks, ttmx.models, nemochonk_tt
  - ttmx.api     must NOT import: ttnn, torch, ttmx.backend, ttmx.blocks, ttmx.models, nemochonk_tt
  - ttmx.blocks  must NOT import: ttmx.api, ttmx.models
  - ttmx.models.<A> must NOT import: ttmx.api, ttmx.models.<B> (for B != A)
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import List, Set, Tuple

TTMX_ROOT = Path(__file__).resolve().parents[1]


def _imported_modules(py_file: Path) -> Set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    mods: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def _matches(mod: str, forbidden: Sequence[str]) -> bool:
    for f in forbidden:
        if mod == f or mod.startswith(f + "."):
            return True
    return False


from typing import Sequence  # noqa: E402


def check_imports() -> List[Tuple[str, str]]:
    violations: List[Tuple[str, str]] = []
    for py in sorted(TTMX_ROOT.rglob("*.py")):
        rel = py.relative_to(TTMX_ROOT)
        parts = rel.parts
        if parts[0] == "tests":
            continue
        mods = _imported_modules(py)
        if parts[0] == "core":
            bad = ("ttnn", "torch", "ttmx.api", "ttmx.backend", "ttmx.blocks", "ttmx.models", "nemochonk_tt")
            for m in mods:
                if _matches(m, bad):
                    violations.append((str(rel), m))
        elif parts[0] == "api":
            bad = ("ttnn", "torch", "ttmx.backend", "ttmx.blocks", "ttmx.models", "nemochonk_tt")
            for m in mods:
                if _matches(m, bad):
                    violations.append((str(rel), m))
        elif parts[0] == "blocks":
            bad = ("ttmx.api", "ttmx.models")
            for m in mods:
                if _matches(m, bad):
                    violations.append((str(rel), m))
        elif parts[0] == "models" and len(parts) >= 2:
            model_name = parts[1]
            for m in mods:
                if _matches(m, ("ttmx.api",)):
                    violations.append((str(rel), m))
                if m.startswith("ttmx.models.") and not m.startswith(f"ttmx.models.{model_name}"):
                    violations.append((str(rel), m))
    return violations


if __name__ == "__main__":
    v = check_imports()
    if v:
        for f, m in v:
            print(f"IMPORT LINT VIOLATION: {f} imports {m}")
        raise SystemExit(1)
    print("IMPORT LINT OK (all one-way layer boundaries verified)")
