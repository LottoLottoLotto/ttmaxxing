# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""When ttmx resets the boards, with a fake driver and a fake tt-smi."""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from ttmx import cli
from ttmx.core import chips
from ttmx.core.bundles import BundleManifest, build_bundle_serve_cmd, bundle_weights_args


@contextlib.contextmanager
def machine(n_chips: int = 4, code: int = 0):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i in range(n_chips):
            (root / "proc" / str(i)).mkdir(parents=True)
            (root / "proc" / str(i) / "pids").write_text("")
        (root / "boot").write_text("boot-1\n")
        smi = root / "tt-smi"
        smi.write_text(f'#!/bin/sh\necho "$@" >> {root}/resets\necho broken board\nexit {code}\n')
        smi.chmod(0o755)
        env = {"HOME": td, "TT_SMI": str(smi), "TTMX_CHIP_STATE": str(root / "state" / "chips.json")}
        with patch.object(chips, "PROC", root / "proc"), patch.object(chips, "BOOT_ID", root / "boot"), patch.object(chips, "SETTLE_S", 0), patch.object(chips, "GRACE_S", 0), patch.dict(os.environ, env):
            os.environ.pop(chips.CLAIMED, None)
            yield root


def start(root: Path, engine: str, devices: int = 4, **kw) -> tuple[int, str]:
    """(resets that this start did, what it said)"""
    log = root / "resets"
    before = len(log.read_text().splitlines()) if log.exists() else 0
    os.environ.pop(chips.CLAIMED, None)
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        chips.prepare(engine, devices, **kw)
    return (len(log.read_text().splitlines()) if log.exists() else 0) - before, err.getvalue()


def refused(root: Path, engine: str) -> str:
    try:
        start(root, engine)
    except RuntimeError as exc:
        return str(exc)
    raise AssertionError(f"{engine} started")


def test_only_another_engine_needs_a_reset() -> None:
    with machine() as root:
        assert start(root, "a.so")[0] == 1  # unknown what ran before
        assert start(root, "a.so") == (0, "")
        resets, said = start(root, chips.TT_METAL)
        assert resets == 1 and "last ran a.so" in said and "reset" in said
        assert start(root, "a.so")[0] == 1
        (root / "boot").write_text("boot-2")
        assert start(root, "a.so")[0] == 1
        assert (root / "resets").read_text().split() == ["-r"] * 4


def test_chips_in_use_are_not_reset() -> None:
    with machine() as root:
        start(root, "a.so")
        (root / "proc" / "2" / "pids").write_text("4242\n")
        assert "4242" in refused(root, "b.so")
        assert chips.last_engine() == "a.so" and len((root / "resets").read_text().split()) == 1


def test_failed_reset_stops_the_start_and_the_next_one_tries_again() -> None:
    with machine(code=3) as root:
        assert "broken board" in refused(root, "a.so")
        assert "broken board" in refused(root, "a.so")


def test_no_reset_on_request_for_some_chips_and_without_tt_smi() -> None:
    with machine() as root:
        start(root, "a.so")
        resets, said = start(root, "b.so", may_reset=False)
        assert resets == 0 and "ttmx chips reset" in said and chips.last_engine() == "b.so"
        resets, said = start(root, "b.so", 1)
        assert resets == 0 and "1 of 4 chips" in said
        assert start(root, "b.so", 1) == (0, "")
        assert start(root, "b.so")[0] == 1  # other chips may have run something else
        with patch.object(chips, "find_tt_smi", lambda: None):
            assert "tt-smi was not found" in start(root, "c.so")[1]
    with machine(0) as root:
        assert start(root, "a.so") == (0, "") and not chips.state_file().exists()


def test_bundle_is_prepared_once_and_its_run_sh_inherits_that() -> None:
    with machine() as root:
        bundle = root / "bundle"
        bundle.mkdir()
        (bundle / "tt-bundle.yaml").write_text('''spec: ttx.bundle/v1
name: some-model
devices: 4
runtime:
  binary: runtime/libsome.so
serve:
  command:
    - "{bundle_dir}/run.sh"
''')
        run = bundle / "run.sh"
        run.write_text(f'#!/bin/sh\necho "$TTMX_CHIPS_PREPARED" > {root}/seen\n')
        run.chmod(0o755)
        with contextlib.redirect_stderr(io.StringIO()):
            assert cli.main(["serve", str(bundle)]) == 0
        assert (root / "seen").read_text().strip() == "1" and chips.last_engine() == "libsome.so"
        chips.prepare("inner", 4)
        assert chips.last_engine() == "libsome.so"
        assert len((root / "resets").read_text().splitlines()) == 1


def test_switch_stops_the_engine_behind_a_shell_and_serve_refuses() -> None:
    """The launcher waits for its child like run.sh does: only a signal to the child ends both."""
    with machine() as root:
        code = (
            "import subprocess,sys; from pathlib import Path; from ttmx.core import chips; root=Path(sys.argv[1]);"
            "chips.PROC=root/'proc'; chips.BOOT_ID=root/'boot'; chips.SETTLE_S=0;"
            "chips.prepare('a.so',4,model='model-a',server=True); subprocess.call(['sh','-c',"
            "f'echo $$ > {root}/proc/0/pids; trap \"echo clean > {root}/end; : > {root}/proc/0/pids; exit 0\" TERM; while :; do sleep 0.1; done'])"
        )
        env = {k: v for k, v in os.environ.items() if k != chips.CLAIMED}
        server = subprocess.Popen([sys.executable, "-c", code, str(root)], env=env, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                if chips.users():
                    break
                time.sleep(0.1)
            assert chips.server_pid() == server.pid
            message = refused(root, "b.so")
            assert "model-a is running" in message and "ttmx switch" in message and server.poll() is None
            resets, said = start(root, "b.so", model="model-b", replace=True)
            assert resets == 1 and "stopping model-a" in said and "last ran model-a. Switching to model-b" in said
            assert (root / "end").read_text() == "clean\n" and server.wait(5) == 0
            assert chips.server_pid() is None and chips.stop_server() is False
        finally:
            server.kill()


def test_switch_leaves_a_foreign_process_alone() -> None:
    with machine() as root:
        start(root, "a.so")
        other = subprocess.Popen(["sleep", "60"])
        try:
            (root / "proc" / "0" / "pids").write_text(str(other.pid))
            try:
                start(root, "b.so", replace=True)
                raise AssertionError("started")
            except RuntimeError as exc:
                assert "did not start" in str(exc) and str(other.pid) in str(exc)
            assert other.poll() is None
        finally:
            other.kill()


def test_a_server_without_key_support_is_noticed() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for name, content in (("old", b"\x7fELF no key"), ("new", b"\x7fELF\0TTX_API_KEY\0"), ("lib.so", b"\x7fELF")):
            (root / name).write_bytes(content)
        noticed = [BundleManifest(spec="", name="m", bundle_dir=root, runtime_binary=b).ignores_api_key for b in ("old", "new", "lib.so", "", "missing")]
        assert noticed == [True, False, False, False, False]


def test_deep_idle_is_switched_off_where_it_exists() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "with").write_bytes(b"\x7fELF\0--idle-stage2-sec\0")
        (root / "without").write_bytes(b"\x7fELF\0--port\0")
        for binary, want in (("with", ["--idle-stage2-sec", "0", "--model-dir", "w"]), ("without", ["--model-dir", "w"])):
            m = BundleManifest(spec="", name="m", bundle_dir=root, runtime_binary=binary, serve_command=["run"])
            assert build_bundle_serve_cmd(m, host="h", port=1, extra_args=["--model-dir", "w"]) == ["run", *want]


def test_weights_are_remembered() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "w").mkdir()
        run = root / "run.sh"
        run.write_text("case $1 in\n    --packed-dir) P=$2 ;;\nesac\n")
        bundle, store = BundleManifest(spec="", name="m", bundle_dir=root), root / "c" / "weights.json"
        assert bundle_weights_args(bundle, store=store) == []
        expected = ["--packed-dir", str((root / "w").resolve())]
        assert bundle_weights_args(bundle, str(root / "w"), store) == expected == bundle_weights_args(bundle, store=store)
        run.write_text("case $1 in\n    --port) P=$2 ;;\nesac\n")
        for weights in (str(root / "missing"), str(root / "w")):
            try:
                bundle_weights_args(bundle, weights, store)
                raise AssertionError(weights)
            except ValueError:
                pass


def test_command() -> None:
    with machine() as root, contextlib.redirect_stderr(io.StringIO()) as err:
        assert cli.main(["chips", "prepare", "tt-metal"]) == 0 and chips.last_engine() == "tt-metal"
        assert cli.main(["chips", "reset"]) == 0 and chips.last_engine() is None
        (root / "proc" / "0" / "pids").write_text("7")
        assert cli.main(["chips", "reset"]) == 1 and "PID 7" in err.getvalue()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
    print("CHIPS CPU TESTS PASSED")
