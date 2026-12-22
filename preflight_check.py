#!/usr/bin/env python3
"""Static pre-flight gate for NemoChonk-TT card scripts, server, and custom RISC-V kernels.

Refuses to launch if:
  1. ANY checked .py file (outside nemochonk_tt/lifecycle.py) calls raw
     ttnn.begin_trace_capture / end_trace_capture / release_trace / execute_trace.
  2. ANY checked .py file has a bare `except:` or `except Exception:` around device/trace calls
     that does not re-raise.
  3. ANY custom kernel source under nemochonk_tt/kernels/ declares a local stack array or struct
     larger than 256 B on a data-movement RISC (BRISC / NCRISC, whose LDM is only 8 KB total).
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent
KERNELS_DIR = REPO_ROOT / "ttmx" / "kernels" / "src"
MAX_DM_RISC_LOCAL_BYTES = 256

TYPE_SIZES: Dict[str, int] = {
    "bool": 1, "char": 1, "signed char": 1, "unsigned char": 1, "int8_t": 1, "uint8_t": 1,
    "short": 2, "unsigned short": 2, "int16_t": 2, "uint16_t": 2,
    "int": 4, "unsigned": 4, "unsigned int": 4, "int32_t": 4, "uint32_t": 4, "float": 4,
    "long": 4, "unsigned long": 4, "size_t": 4,
    "long long": 8, "unsigned long long": 8, "int64_t": 8, "uint64_t": 8, "double": 8,
}

CONST_INT_RE = re.compile(
    r"(?:static\s+)?constexpr\s+(?:uint32_t|int32_t|uint16_t|int|size_t|unsigned)\s+(\w+)\s*=\s*(\d+)\s*;"
)
ARRAY_DECL_RE = re.compile(
    r"^\s*(?!return\b|for\b|while\b|if\b|else\b|case\b|static\b|constexpr\b|typedef\b|using\b)"
    r"(?:volatile\s+|const\s+)?"
    r"((?:unsigned\s+|signed\s+)?(?:long\s+long|long|short|char|int|float|double|bool|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|size_t|\w+))"
    r"\s+(\w+)\s*(\[[^\]]+\](?:\s*\[[^\]]+\])*)\s*(?:=|;)"
)
STD_ARRAY_RE = re.compile(
    r"^\s*(?!static\b|constexpr\b)std::array\s*<\s*([^,>]+?)\s*,\s*([^>]+?)\s*>\s+(\w+)\s*(?:=|;|\{)"
)
STRUCT_START_RE = re.compile(r"^\s*struct\s+(\w+)\s*\{")
STRUCT_VAR_RE = re.compile(r"^\s*(?!struct\b|static\b|constexpr\b)(\w+)\s+(\w+)\s*(?:=|;|\{)")


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"//.*", "", text)


def _eval_dim(expr: str, consts: Dict[str, int]) -> int:
    expr = expr.strip()
    if expr.isdigit():
        return int(expr)
    if expr in consts:
        return consts[expr]
    # Simple arithmetic with known constexprs (e.g. kMaxRows * 2)
    tokens = re.findall(r"\w+|\d+|[+\-*/()]", expr)
    if not tokens:
        return 0
    resolved = []
    for t in tokens:
        if t.isdigit() or t in "+-*/()":
            resolved.append(t)
        elif t in consts:
            resolved.append(str(consts[t]))
        else:
            return 0
    try:
        return int(eval("".join(resolved), {"__builtins__": {}}, {}))
    except Exception:
        return 0


def check_kernel_file(path: Path) -> Tuple[List[str], dict]:
    """Static check of a C++ kernel file for local stack arrays/structs > 256 B on BRISC/NCRISC."""
    rp = path.resolve()
    raw = rp.read_text(encoding="utf-8", errors="replace")
    clean = _strip_cpp_comments(raw)
    lines = clean.splitlines()

    consts: Dict[str, int] = {}
    for m in CONST_INT_RE.finditer(clean):
        consts[m.group(1)] = int(m.group(2))

    # First pass: estimate struct sizes defined in this file
    struct_sizes: Dict[str, int] = {}
    in_struct = None
    cur_struct_bytes = 0
    for line in lines:
        if in_struct is None:
            ms = STRUCT_START_RE.match(line)
            if ms:
                in_struct = ms.group(1)
                cur_struct_bytes = 0
        else:
            if "}" in line:
                struct_sizes[in_struct] = max(cur_struct_bytes, 4)
                in_struct = None
                continue
            ma = ARRAY_DECL_RE.match(line)
            if ma:
                tname, _, dims_s = ma.group(1).strip(), ma.group(2), ma.group(3)
                tsize = TYPE_SIZES.get(tname, struct_sizes.get(tname, 4))
                prod = 1
                for d in re.findall(r"\[([^\]]+)\]", dims_s):
                    prod *= max(_eval_dim(d, consts), 1)
                cur_struct_bytes += tsize * prod
            else:
                for tn, sz in TYPE_SIZES.items():
                    if re.match(rf"^\s*(?:volatile\s+|const\s+)?{re.escape(tn)}\s+\w+\s*;", line):
                        cur_struct_bytes += sz
                        break

    is_compute_only_file = rp.name.endswith("_compute.cpp")
    # Track preprocessor conditional stack: each entry is (is_dm_risc_branch, seen_dm_branch)
    # None means neutral/unknown (treated as DM RISC unless file is *_compute.cpp)
    pp_stack: List[Tuple[str, bool]] = []  # (mode: 'dm'|'trisc'|'other', active_is_dm)
    brace_depth = 0
    errors: List[str] = []
    max_local_bytes = 0
    max_local_desc = "none"
    total_dm_array_bytes = 0

    def _in_dm_risc() -> bool:
        if is_compute_only_file:
            return False
        for mode, is_dm in pp_stack:
            if mode == "trisc":
                return False
            if mode == "dm" and not is_dm:
                return False
        return True

    for lineno, line in enumerate(lines, 1):
        fm = FORBIDDEN_MODEL_TREE_RE.search(line)
        if fm:
            errors.append(
                f"{rp}:{lineno}: forbidden upstream model-tree include/reference '{fm.group(0)}' "
                f"(kernels must be standalone)"
            )
        s = line.strip()
        if s.startswith("#if"):
            has_brisc_ncrisc = ("COMPILE_FOR_BRISC" in s) or ("COMPILE_FOR_NCRISC" in s)
            has_trisc = ("COMPILE_FOR_TRISC" in s) or ("TRISC" in s)
            if has_brisc_ncrisc:
                pp_stack.append(("dm", True))
            elif has_trisc:
                pp_stack.append(("trisc", False))
            else:
                pp_stack.append(("other", True))
            continue
        elif s.startswith("#elif"):
            if pp_stack:
                has_brisc_ncrisc = ("COMPILE_FOR_BRISC" in s) or ("COMPILE_FOR_NCRISC" in s)
                has_trisc = ("COMPILE_FOR_TRISC" in s) or ("TRISC" in s)
                if has_brisc_ncrisc:
                    pp_stack[-1] = ("dm", True)
                elif has_trisc:
                    pp_stack[-1] = ("trisc", False)
                else:
                    pp_stack[-1] = ("other", True)
            continue
        elif s.startswith("#else"):
            if pp_stack:
                mode, is_dm = pp_stack[-1]
                if mode == "dm":
                    pp_stack[-1] = ("trisc", False)
                elif mode == "trisc":
                    pp_stack[-1] = ("dm", True)
            continue
        elif s.startswith("#endif"):
            if pp_stack:
                pp_stack.pop()
            continue

        # Only check local declarations inside function bodies (brace_depth >= 1)
        if brace_depth >= 1 and _in_dm_risc():
            # Skip pointer declarations (e.g. float* p = ...)
            if "*" not in s.split("=")[0]:
                ma = ARRAY_DECL_RE.match(line)
                if ma:
                    tname, vname, dims_s = ma.group(1).strip(), ma.group(2), ma.group(3)
                    tsize = TYPE_SIZES.get(tname, struct_sizes.get(tname, 0))
                    if tsize > 0:
                        dims = re.findall(r"\[([^\]]+)\]", dims_s)
                        prod = 1
                        ok = True
                        for d in dims:
                            val = _eval_dim(d, consts)
                            if val <= 0:
                                ok = False
                                break
                            prod *= val
                        if ok:
                            nbytes = tsize * prod
                            total_dm_array_bytes += nbytes
                            if nbytes > max_local_bytes:
                                max_local_bytes = nbytes
                                max_local_desc = f"{tname} {vname}{dims_s} ({nbytes} B, L{lineno})"
                            if nbytes > MAX_DM_RISC_LOCAL_BYTES:
                                errors.append(
                                    f"{rp}:{lineno}: DM-RISC (BRISC/NCRISC) stack array "
                                    f"'{tname} {vname}{dims_s}' is {nbytes} B > {MAX_DM_RISC_LOCAL_BYTES} B limit "
                                    f"(8 KB LDM overflow risk; move scratchpad to an L1 CB)"
                                )
                else:
                    msa = STD_ARRAY_RE.match(line)
                    if msa:
                        tname, dim_s, vname = msa.group(1).strip(), msa.group(2).strip(), msa.group(3)
                        tsize = TYPE_SIZES.get(tname, struct_sizes.get(tname, 0))
                        dim_v = _eval_dim(dim_s, consts)
                        if tsize > 0 and dim_v > 0:
                            nbytes = tsize * dim_v
                            total_dm_array_bytes += nbytes
                            if nbytes > max_local_bytes:
                                max_local_bytes = nbytes
                                max_local_desc = f"std::array<{tname},{dim_v}> {vname} ({nbytes} B, L{lineno})"
                            if nbytes > MAX_DM_RISC_LOCAL_BYTES:
                                errors.append(
                                    f"{rp}:{lineno}: DM-RISC stack std::array '{vname}' is {nbytes} B > {MAX_DM_RISC_LOCAL_BYTES} B limit"
                                )
                    else:
                        msv = STRUCT_VAR_RE.match(line)
                        if msv and msv.group(1) in struct_sizes:
                            sname, vname = msv.group(1), msv.group(2)
                            nbytes = struct_sizes[sname]
                            total_dm_array_bytes += nbytes
                            if nbytes > max_local_bytes:
                                max_local_bytes = nbytes
                                max_local_desc = f"{sname} {vname} ({nbytes} B, L{lineno})"
                            if nbytes > MAX_DM_RISC_LOCAL_BYTES:
                                errors.append(
                                    f"{rp}:{lineno}: DM-RISC stack struct '{sname} {vname}' is {nbytes} B > {MAX_DM_RISC_LOCAL_BYTES} B limit"
                                )

        brace_depth += line.count("{") - line.count("}")
        if brace_depth < 0:
            brace_depth = 0

    # Static check: any kernel reading a loop-bound `count` from L1/CB memory must clamp it
    # (prevents HANG #8 class: out-of-bounds/corrupt L1 count causing unbounded device loop).
    raw_mem_count_re = re.compile(
        r"const\s+uint32_t\s+count\s*=\s*(?:\*?\s*reinterpret_cast|read_tile_value|ids\s*\[)"
    )
    for lineno, line in enumerate(lines, 1):
        if raw_mem_count_re.search(line):
            errors.append(
                f"{rp}:{lineno}: unclamped memory-read loop bound 'const uint32_t count = ...' "
                f"(read into raw_count and clamp against a compile-time/runtime max before looping)"
            )

    info = {
        "file": rp.name,
        "role": "TRISC-only" if is_compute_only_file else "DM/Unified",
        "max_local_bytes": max_local_bytes,
        "max_local_desc": max_local_desc,
        "total_dm_array_bytes": total_dm_array_bytes,
    }
    return errors, info
ALLOW_RAW_TRACE = {
    (REPO_ROOT / "ttmx" / "backend" / "ttnn" / "lifecycle.py").resolve(),
    Path(__file__).resolve(),
}

RAW_TRACE_RE = re.compile(r"\bttnn\.(begin_trace_capture|end_trace_capture|release_trace|execute_trace)\b")
FORBIDDEN_MODEL_TREE_RE = re.compile(
    r"(models/demos/|models\.demos\.|models/tt_transformers|models\.tt_transformers|\bdeepseek_v3_b1\b)"
)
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
                f"{rp}:{lineno}: forbidden raw '{m.group(0)}' outside ttmx/backend/ttnn/lifecycle.py "
                f"(use DeviceSession/SingleDeviceSession)"
            )
        fm = FORBIDDEN_MODEL_TREE_RE.search(line)
        if fm and "preflight_check.py" not in rp.name and "test_kernel_standalone.py" not in rp.name:
            errors.append(
                f"{rp}:{lineno}: forbidden upstream model-tree import/reference '{fm.group(0)}' "
                f"(kernels and ops must be standalone; vendor helpers under ttmx/kernels/src/vendor/)"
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
    for sub in ("ttmx",):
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
    report_kernels = "--report-kernels" in sys.argv[1:]
    files = collect_files(sys.argv[1:])
    all_errors: List[str] = []
    for f in files:
        all_errors.extend(check_file(f))

    kernel_files = sorted(KERNELS_DIR.glob("*.cpp")) if KERNELS_DIR.exists() else []
    kernel_headers = (
        sorted(list(KERNELS_DIR.rglob("*.h")) + list(KERNELS_DIR.rglob("*.hpp")))
        if KERNELS_DIR.exists()
        else []
    )
    kernel_infos = []
    for kf in kernel_files:
        kerrs, kinfo = check_kernel_file(kf)
        all_errors.extend(kerrs)
        kernel_infos.append(kinfo)
    for kh in kernel_headers:
        clean_h = _strip_cpp_comments(kh.read_text(encoding="utf-8", errors="replace"))
        for lineno, line in enumerate(clean_h.splitlines(), 1):
            fm = FORBIDDEN_MODEL_TREE_RE.search(line)
            if fm:
                all_errors.append(
                    f"{kh.resolve()}:{lineno}: forbidden upstream model-tree include/reference '{fm.group(0)}'"
                )

    if report_kernels:
        print(f"{'Kernel':42s} {'Role':10s} {'MaxLocalB':>9s} {'TotalArrB':>9s}  Largest Local")
        print("-" * 105)
        for ki in kernel_infos:
            print(
                f"{ki['file']:42s} {ki['role']:10s} {ki['max_local_bytes']:9d} "
                f"{ki['total_dm_array_bytes']:9d}  {ki['max_local_desc']}"
            )

    # Enforce that every ttmx/tests/test_*.py file is either registered in ttmx/cli.py (`ttmx test`)
    # or explicitly listed in CARD_ONLY_TESTS (no orphaned/unrun CPU tests!).
    CARD_ONLY_TESTS = {
        "test_d3_topk_u32_s1.py",
        "test_gdp_valid_len_card.py",
        "test_grouped_moe_rt_4chip.py",
        "test_grouped_moe_rt_staged.py",
        "test_lc1_fast_probe.py",
        "test_lc1_idx_matmul_bench.py",
        "test_lc1_itemise.py",
        "test_lc1_s2_s3_real_dims.py",
        "test_lc1_sparse_kv_gather_s1.py",
        "test_lc1_tau17_512step_exactness.py",
        "test_lc1_topk_indices_s1.py",
        "test_pool_slot_op_s1.py",
        "test_topk_110c_s2_250k.py",
    }
    _pf_root = Path(__file__).resolve().parent
    cli_py = _pf_root / "ttmx" / "cli.py"
    tests_dir = _pf_root / "ttmx" / "tests"
    if cli_py.is_file() and tests_dir.is_dir():
        cli_text = cli_py.read_text(encoding="utf-8", errors="replace")
        registered_tests = set(re.findall(r"ttmx/tests/(test_[A-Za-z0-9_]+\.py)", cli_text))
        for tf in sorted(tests_dir.glob("test_*.py")):
            if tf.name not in registered_tests and tf.name not in CARD_ONLY_TESTS:
                all_errors.append(
                    f"{tf.resolve()}:1: unregistered test file '{tf.name}' — register it in ttmx/cli.py (`ttmx test`) or add to CARD_ONLY_TESTS in preflight_check.py"
                )

    if all_errors:
        print(f"PREFLIGHT FAILED ({len(all_errors)} violation(s)):", file=sys.stderr)
        for err in all_errors:
            print(f"  {err}", file=sys.stderr)
        return 1
    print(f"PREFLIGHT OK ({len(files)} py files + {len(kernel_files)} kernels checked, 0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
