# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""The real server's adapter on tt-metal's mock device: four Blackhole chips that exist only for the host side.

Everything the host does is real: tt-metal's allocators, its program cache, the checks of every op. Nothing is computed, so
weights are empty buffers of the right size, whatever is read is zero, and traces are not recorded. Use it for questions of
memory, programs and control flow, never for values or times. It needs no card.

`run_in_image` starts a script in tt-metal's image; there, call `start` before anything else opens a device.
"""
from __future__ import annotations

import contextlib
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
IMAGE = os.environ.get("TTMX_MOCK_IMAGE", "ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64"
                       "@sha256:44e142d934b709a7a91290e68c2fc2d44aab2a601003bc865367fc2830b1bfd4")
MODEL = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
PACKAGES = Path(os.environ.get("TTMX_MOCK_PACKAGES", "/home/ttuser/work/scratch/tt_cand_pydeps"))  # torch and others for the image
CACHE = Path(os.environ.get("TTMX_MOCK_CACHE", "/home/ttuser/work/scratch/ttmx_mock_cache"))  # compiled kernels
# Several containers may use the cache at once: tt-metal writes every file under a name of its own and then renames it.
ENDS_WITH_STDIN = "TTMX_MOCK_ENDS_WITH_STDIN"


def missing() -> Optional[str]:
    """What this machine lacks to run the mock device, or None."""
    for path in (MODEL, PACKAGES):
        if not path.is_dir():
            return f"{path} is missing"
    try:
        found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"docker does not answer: {exc}"
    return None if found else f"the image {IMAGE} is not on this machine"


class _Stopped(BaseException):
    """This process was asked to end."""


def run_in_image(script: Path, *args: str, timeout_s: float) -> None:
    """Run a script of this repository in the image, without network and without any device. Its output goes to ours.

    Raises if it fails, and says who ended it. The container never outlives this process: a signal stops it, and if this
    process is killed without notice, the container sees the end of its standard input (`start`)."""
    name = f"ttmx-mock-{os.getpid()}-{secrets.token_hex(3)}"
    # The same places in every checkout: the cached kernels remember the paths of their sources.
    command = ["docker", "run", "--rm", "--init", "-i", "--name", name, "--network", "none", "--cpus", "3", "-v", f"{ROOT}:/repo:ro", "-v", f"{MODEL}:/model:ro",
               "-v", f"{PACKAGES}:/packages:ro", "-v", f"{CACHE}:/cache", "-e", f"{ENDS_WITH_STDIN}=1", "-e", "PYTHONPATH=/packages:/repo", "-e", "PYTHONDONTWRITEBYTECODE=1",
               "-e", "NEMOCHONK_MODEL_DIR=/model", "-e", "TT_METAL_CACHE=/cache", "-e", "TT_METAL_LOGGER_LEVEL=ERROR",
               "-e", "TT_METAL_MOCK_CLUSTER_DESC_PATH=/repo/ttmx/tests/mock_cluster.yaml", "--entrypoint", "/opt/venv/bin/python3",
               IMAGE, "-u", f"/repo/{script.relative_to(ROOT)}", *args]

    def stop(signum: int, _: Any) -> None:
        raise _Stopped(signum)

    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    before = {s: signal.signal(s, stop) for s in signals}
    child: Optional[subprocess.Popen] = None
    stopped = 0
    try:
        child = subprocess.Popen(command, stdin=subprocess.PIPE)
        code = child.wait(timeout_s)
    except _Stopped as exc:
        stopped = exc.args[0]
    except subprocess.TimeoutExpired:
        raise AssertionError(f"{script.name} {' '.join(args)}: not ready after its own limit of {timeout_s:.0f} s; its container is stopped") from None
    finally:
        for s in signals:
            signal.signal(s, signal.SIG_IGN)  # nothing interrupts the cleaning
        if child is not None and child.poll() is None:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            child.kill()
            child.wait()
        for s, handler in before.items():
            signal.signal(s, handler)
    if stopped:
        print(f"{script.name} {' '.join(args)}: this test was ended from outside by {signal.Signals(stopped).name}; its container {name} is stopped",
              file=sys.stderr, flush=True)
        signal.signal(stopped, signal.SIG_DFL)
        os.kill(os.getpid(), stopped)
    if code in (137, 143):
        raise AssertionError(f"{script.name} {' '.join(args)}: its container {name} was ended from outside or ran out of memory (exit code {code})")
    if code != 0:
        raise AssertionError(f"{script.name} {' '.join(args)}: failed in its container with exit code {code}, see above")


def _end_with_stdin() -> None:
    sys.stdin.buffer.read()
    print("the test that started this container is gone", file=sys.stderr, flush=True)
    os._exit(1)


def start(slots: int = 8, *options: str) -> Any:
    """The adapter that `ttmx serve` starts, with its default flags and these options. Only in the image."""
    if "TT_METAL_MOCK_CLUSTER_DESC_PATH" not in os.environ:
        raise RuntimeError("this would open the real cards")
    if ENDS_WITH_STDIN in os.environ:
        threading.Thread(target=_end_with_stdin, daemon=True).start()
    import torch
    import ttnn

    import nemochonk_ref
    import ttmx.blocks.moe as moe
    import ttmx.blocks.mtp as mtp
    import ttmx.cli as cli
    import ttmx.kernels.k1_moe as k1_moe
    import ttmx.models.nemochonk.adapter as adapter_module
    from ttmx.backend.ttnn.lifecycle import DeviceSession

    # --- transfers: a large upload is an empty buffer of its size on each chip, and a read is zeros ---
    split_dims: Dict[int, tuple] = {}  # by id of the mapper or composer, which is kept alive with its dimension

    def remember(name: str, dim_of) -> None:
        real = getattr(ttnn, name)

        def make(*a: Any, **k: Any) -> Any:
            out = real(*a, **k)
            split_dims[id(out)] = (out, dim_of(a, k))
            return out

        setattr(ttnn, name, make)

    for name in ("ShardTensorToMesh", "ConcatMeshToTensor"):
        remember(name, lambda a, k: k["dim"])
    remember("ShardTensor2dMesh", lambda a, k: k["dims"][1])
    from_torch, to_torch = ttnn.from_torch, ttnn.to_torch

    def upload(t: Any, *a: Any, device: Any = None, **k: Any) -> Any:
        if device is None or t.numel() <= 300_000:
            return from_torch(t, *a, device=device, **k)
        shape = list(t.shape)
        if id(k.get("mesh_mapper")) in split_dims:
            shape[split_dims[id(k["mesh_mapper"])][1]] //= 4
        return ttnn.empty(shape, dtype=k.get("dtype"), layout=k.get("layout") or ttnn.ROW_MAJOR_LAYOUT, device=device,
                          memory_config=k.get("memory_config") or ttnn.DRAM_MEMORY_CONFIG)

    types = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.uint32: torch.int64, ttnn.int32: torch.int32}

    def read(t: Any, *a: Any, mesh_composer: Any = None, **k: Any) -> Any:
        if t.dtype not in types or not ttnn.is_tensor_storage_on_device(t):
            return to_torch(t, *a, **k, **({} if mesh_composer is None else {"mesh_composer": mesh_composer}))
        shape = list(t.shape)
        if mesh_composer is not None:
            shape[split_dims[id(mesh_composer)][1]] *= 4
        return torch.zeros(shape, dtype=types[t.dtype])

    ttnn.from_torch, ttnn.to_torch = upload, read

    # --- weights: one tensor of each kind is read, and serves all layers and experts ---
    read_weight, kinds = nemochonk_ref.WeightStore.get, {}

    def weight(self: Any, name: str) -> Any:
        if "attention" in name:
            return read_weight(self, name)
        kind = re.sub(r"layers\.\d+\.", "layers.N.", name)
        if "shared" not in name:
            kind = re.sub(r"experts\.\d+\.", "experts.N.", kind)
        if kind not in kinds:
            kinds[kind] = read_weight(self, name)
        return kinds[kind]

    def bank(device: Any, w: Any, *, num_experts: int, k_dim: int, n_local: int, **_: Any) -> Any:
        rows = num_experts * k_dim
        return ttnn.empty([1, 1, rows, n_local], dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device,
                          memory_config=k1_moe.make_dram_bank_sharded_config(device, rows, n_local))

    # --- traces: a capture runs its graph, which must find every program compiled, as on cards ---
    @contextlib.contextmanager
    def capture(self: Any, name: str, cq_id: int = 0):
        before = self._read_prog_cache_entries()
        yield
        if self._read_prog_cache_entries() != before:
            raise RuntimeError(f"the capture of {name} compiled a program")
        self._captured_traces[name] = 1
        if self._trace_prog_cache_baseline is None:
            self._trace_prog_cache_baseline = before

    def release_all(self: Any, *a: Any, **k: Any) -> None:
        self._captured_traces.clear()
        self._trace_prog_cache_baseline = None

    real_init, made = adapter_module.NemoChonkAdapter.__init__, []

    def init(self: Any, *a: Any, **k: Any) -> None:
        real_init(self, *a, **{**k, "stock_cache": None, "k1_cache": None})

    for target, name, new in (
            (nemochonk_ref.WeightStore, "get", weight), (moe, "to_bank_sharded_bfp8", bank), (mtp, "to_bank_sharded_bfp8", bank),
            (adapter_module, "ChipLockManager", lambda *a, **k: type("Lock", (), {"acquire": lambda s: None, "release": lambda s: None})()),
            (adapter_module, "DEFAULT_Q4_WEIGHTS_CANDIDATES", ()), (adapter_module.NemoChonkAdapter, "__init__", init),
            (DeviceSession, "capture_trace", capture), (DeviceSession, "release_all_traces", release_all),
            (DeviceSession, "release_trace", lambda self, name, *a, **k: self._captured_traces.pop(name, None)),
            (DeviceSession, "execute_trace", lambda self, name, *a, **k: self._check_prog_cache_guard(f"execute_trace({name})"))):
        if hasattr(target, name):
            setattr(target, name, new)
    with patch.object(cli, "serve_in_process", lambda host, port, adapter, *a, **k: made.append(adapter) or 0):
        cli.main(["serve", "--model", str(MODEL), "--in-process", "--max-num-seqs", str(slots), *options])
    return made[0]
