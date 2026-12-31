# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""`ttmx doctor` on a small bundle: what is missing, what changed, and what stops a start."""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from ttmx import cli
from ttmx.core import chips, doctor


@contextlib.contextmanager
def installed():
    """(home, bundle, weights) with a bundle as the Hugging Face download leaves it."""
    with tempfile.TemporaryDirectory() as td:
        home = Path(td).resolve()
        bundle, weights = home / ".cache/ttmx/bundles/org--m", home / "weights"
        (bundle / "runtime").mkdir(parents=True)
        weights.mkdir()
        (bundle / "tt-bundle.yaml").write_text('spec: ttx.bundle/v1\nname: m\nserve:\n  command: ["{bundle_dir}/run.sh"]\n')
        (bundle / "run.sh").write_text(f"#!/bin/sh\ncase x in\n  --model-dir) ;;\nesac\necho started >> {home}/starts\n")
        (bundle / "run.sh").chmod(0o755)
        (bundle / "runtime/engine.bin").write_bytes(b"engine")
        (bundle / "README.md").write_text("read me")
        for name in ("tt-bundle.yaml", "run.sh", "runtime/engine.bin", "README.md"):
            data = (bundle / name).read_bytes()
            etag = hashlib.sha256(data).hexdigest() if name.endswith(".bin") else hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            meta = bundle / ".cache/huggingface/download" / f"{name}.metadata"
            meta.parent.mkdir(parents=True, exist_ok=True)
            meta.write_text(f"commit\n{etag}\n1.0\n")
        for name in ("a.ttq", "b.ttq", "original.safetensors"):
            (weights / name).write_bytes(b"12345678")
        with patch.dict(os.environ, {"HOME": str(home)}), patch.object(chips, "PROC", home / "no-chips"):
            yield home, bundle, weights


def run(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = cli.main(list(argv))
    return code, out.getvalue()


def starts(home: Path) -> int:
    return len((home / "starts").read_text().splitlines()) if (home / "starts").exists() else 0


def test_untouched_files_are_ok() -> None:
    with installed() as (home, _, weights):
        assert run("serve", "m", "--weights", str(weights))[0] == 0 and starts(home) == 1
        code, text = run("doctor")
        assert code == 0 and "m: ok" in text and "4 bundle files" in text and "2 weight files compared" in text
        (weights / "original.safetensors").unlink()  # not used once the .ttq files exist
        assert run("doctor", "m")[0] == 0
        assert run("doctor", "other")[0] == 2


def test_missing_weights_stop_the_start_until_accepted() -> None:
    with installed() as (home, _, weights):
        run("serve", "m", "--weights", str(weights))
        (weights / "b.ttq").unlink()
        code, text = run("doctor")
        assert code == 1 and "CANNOT START" in text and str(weights / "b.ttq") in text and "a.ttq" not in text
        code, text = run("switch", "m")
        assert code == 1 and "b.ttq" in text and starts(home) == 1
        assert run("doctor", "m", "--accept")[0] == 0
        assert run("switch", "m")[0] == 0 and starts(home) == 2
        for p in weights.iterdir():
            p.unlink()
        assert "no files in it" in run("doctor", "--accept")[1]
        weights.rmdir()
        assert "no such directory" in run("doctor")[1]


def test_changed_files_warn_but_start() -> None:
    with installed() as (home, bundle, weights):
        run("serve", "m", "--weights", str(weights))
        (weights / "a.ttq").write_bytes(b"longer than before")
        os.utime(weights / "b.ttq", (1, 1))
        (bundle / "runtime/engine.bin").write_bytes(b"ENGINE")
        code, text = run("doctor")
        assert code == 1 and "m: CHECK" in text and "size was 8, is 18" in text and "same size" in text and "published" in text
        code, text = run("serve", "m")
        assert code == 0 and text.count("WARNING: changed") == 3 and starts(home) == 2


def test_missing_bundle_files() -> None:
    with installed() as (home, bundle, _):
        (bundle / "README.md").unlink()
        assert "m: CHECK" in run("doctor")[1] and run("serve", "m")[0] == 0
        (bundle / "runtime/engine.bin").unlink()
        assert "CANNOT START" in run("doctor")[1] and run("serve", "m")[0] == 1 and starts(home) == 1


def test_bundle_outside_the_cache_is_followed_until_it_is_gone() -> None:
    with installed() as (home, bundle, _):
        elsewhere = home / "own"
        bundle.rename(elsewhere)
        assert run("doctor") == (0, "")
        assert run("serve", str(elsewhere))[0] == 0
        assert "m: ok" in run("doctor")[1]
        elsewhere.rename(home / "moved")
        code, text = run("doctor")
        assert code == 1 and "CANNOT START" in text and str(elsewhere) in text
        run("doctor", str(elsewhere), "--accept")
        assert run("doctor") == (0, "")


def test_removed_bundle_is_forgotten() -> None:
    with installed() as (home, _, weights):
        run("serve", "m", "--weights", str(weights))
        assert run("remove-bundle", "m")[0] == 0 and run("doctor") == (0, "")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
    print("DOCTOR CPU TESTS PASSED")
