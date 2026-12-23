# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Build the host-side C helper `_moe_meta_fast.so` (git-ignored): `make host-kernels`."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

_DIR = Path(__file__).resolve().parent
SOURCE = _DIR / "moe_meta_fast.c"
LIBRARY = _DIR / "_moe_meta_fast.so"
# No -march=native (the library is built on the host and loaded in the container), no -ffast-math and no FMA
# contraction (results must match torch bit for bit).
CFLAGS = ("-std=c11", "-O3", "-ffp-contract=off", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror")


def build() -> Path:
    # Replace atomically: a running engine may have the old library mapped.
    tmp = LIBRARY.with_name(f"{LIBRARY.name}.{os.getpid()}.tmp")
    subprocess.run([os.environ.get("CC", "cc"), *CFLAGS, "-o", str(tmp), str(SOURCE)], check=True)
    os.replace(tmp, LIBRARY)
    return LIBRARY


if __name__ == "__main__":
    print(f"built {build()}")
