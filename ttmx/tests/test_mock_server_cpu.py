#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""A container of the mock server never outlives its test, and the test says who ended it. With a `docker` that only pretends."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

from ttmx.tests.steady import until

ROOT = Path(__file__).resolve().parents[2]
DOCKER = """#!/bin/sh
echo "$@" >> "$CALLS"
[ "$1" = run ] || exit 0
echo $$ > "$CALLS.pid"
%s
"""
RUN = "from pathlib import Path; from ttmx.tests import mock_server as m; m.run_in_image(m.ROOT / 'ttmx/tests/x.py', '8', timeout_s=%s)"


def run(container: str, end: int = 0, limit_s: float = 100.0) -> Tuple[int, List[str], str]:
    """(exit code, calls of docker, what it said) of a test whose container does this; `end` is a signal to the test."""
    with tempfile.TemporaryDirectory() as tmp:
        docker, calls = Path(tmp) / "docker", Path(tmp) / "calls"
        docker.write_text(DOCKER % container)
        docker.chmod(0o755)
        env = {**os.environ, "PATH": f"{tmp}:{os.environ['PATH']}", "CALLS": str(calls), "PYTHONPATH": str(ROOT)}
        test = subprocess.Popen([sys.executable, "-c", RUN % limit_s], env=env, stderr=subprocess.PIPE, text=True)
        if end:
            until(lambda: Path(f"{calls}.pid").exists() and Path(f"{calls}.pid").read_text().strip())
            test.send_signal(end)
        said = test.communicate(timeout=60.0)[1]
        return test.returncode, calls.read_text().splitlines(), said


def name_of(call: str) -> str:
    return call.split("--name ")[1].split()[0]


def test_it_ends_with_its_test() -> None:
    for sent in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        code, calls, said = run("exec sleep 1000", end=sent)
        assert code == -sent and calls[1:] == [f"rm -f {name_of(calls[0])}"], (code, calls)
        assert f"ended from outside by {sent.name}" in said, said
    # killed without notice: all that is left is the end of the container's standard input
    code, calls, said = run('cat > /dev/null; echo "gone" >> "$CALLS"; echo gone >&2', end=signal.SIGKILL)
    assert code == -signal.SIGKILL and calls[-1] == "gone" and " -i " in calls[0], (code, calls)


def test_it_says_who_ended_it() -> None:
    for container, limit_s, words, removed in (
            ("exit 0", 100.0, "", False), ("exit 1", 100.0, "failed in its container with exit code 1", False),
            ("exit 137", 100.0, "was ended from outside or ran out of memory", False), ("exec sleep 1000", 0.5, "its own limit", True)):
        code, calls, said = run(container, limit_s=limit_s)
        assert code == bool(words) and words in said and len(calls) == 1 + removed, (container, code, calls, said)


def test_two_runs_have_two_names() -> None:
    assert name_of(run("exit 0")[1][0]) != name_of(run("exit 0")[1][0])


def main() -> int:
    for test in (test_it_ends_with_its_test, test_it_says_who_ended_it, test_two_runs_have_two_names):
        test()
        print(f"PASS {test.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
