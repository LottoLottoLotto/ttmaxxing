# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""RapidTT (https://github.com/drednauts-engineering/rapidtt) integration for ttmx.

RapidTT is an Apache-2.0 inference engine by Drednauts for 1, 2, or 4 Tenstorrent
Blackhole P150a cards (across 1 or 2 hosts) serving OpenAI + Anthropic APIs with
text + image support, continuous batching, and host-RAM expert offloading.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

RAPIDTT_REPO_URL = "https://github.com/drednauts-engineering/rapidtt"


@dataclass(frozen=True)
class RapidTTModelSpec:
    model_id: str
    repo_id: str
    base_model: str
    default_level: str
    levels: Tuple[str, ...]
    cards: Tuple[int, ...]
    max_ctx: int = 1048576
    modalities: Tuple[str, ...] = ("text", "image")
    aliases: Tuple[str, ...] = ()

    @property
    def ttmx_alias(self) -> str:
        return f"rapidtt/{self.model_id}"

    def to_dict(self, installed: bool = False, weights_installed: bool = False) -> Dict[str, Any]:
        return {
            "name": self.ttmx_alias,
            "model_id": self.model_id,
            "aliases": list(self.aliases),
            "repo_id": self.repo_id,
            "base_model": self.base_model,
            "default_level": self.default_level,
            "levels": list(self.levels),
            "cards": list(self.cards),
            "hardware": f"{'/'.join(str(c) for c in self.cards)}x Blackhole P150a",
            "max_ctx": self.max_ctx,
            "modalities": list(self.modalities),
            "kind": "rapidtt",
            "engine_installed": installed,
            "weights_installed": weights_installed,
        }


RAPIDTT_MODELS: Tuple[RapidTTModelSpec, ...] = (
    RapidTTModelSpec(
        model_id="qwen4-35b-a3b",
        repo_id="Drednauts/rapidtt-qwen4-35b-a3b",
        base_model="Qwen/Qwen4-35B-A3B",
        default_level="standard",
        levels=("standard", "high"),
        cards=(1, 2, 4),
        aliases=("rapidtt/qwen4-35b", "qwen4-35b-a3b"),
    ),
    RapidTTModelSpec(
        model_id="muse-glimmer-1.5",
        repo_id="Drednauts/rapidtt-muse-glimmer-1.5",
        base_model="meta-llama/Muse-Glimmer-1.5-30B",
        default_level="standard",
        levels=("standard", "high"),
        cards=(1, 2, 4),
        aliases=("rapidtt/glimmer-1.5", "muse-glimmer-1.5"),
    ),
    RapidTTModelSpec(
        model_id="deepseek-v4.1-flash-1214",
        repo_id="Drednauts/rapidtt-deepseek-v4.1-flash-1214",
        base_model="deepseek-ai/DeepSeek-V4.1",
        default_level="standard",
        levels=("compact", "standard", "high", "max"),
        cards=(1, 2, 4),
        aliases=("rapidtt/deepseek-v4.1-flash", "rapidtt/deepseek-v4.1", "deepseek-v4.1-flash-1214"),
    ),
    RapidTTModelSpec(
        model_id="mistral-5-nano",
        repo_id="Drednauts/rapidtt-mistral-5-nano",
        base_model="mistralai/Mistral-5-Nano",
        default_level="standard",
        levels=("compact", "standard"),
        cards=(1, 2, 4),
        aliases=("mistral-5-nano",),
    ),
    RapidTTModelSpec(
        model_id="mistral-5-flash",
        repo_id="Drednauts/rapidtt-mistral-5-flash",
        base_model="mistralai/Mistral-5-Flash",
        default_level="standard",
        levels=("compact", "standard"),
        cards=(4,),
        aliases=("mistral-5-flash",),
    ),
)


def default_rapidtt_repo_dir() -> Path:
    env = os.environ.get("RAPIDTT_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local" / "share" / "ttmx" / "rapidtt"


def default_rapidtt_home() -> Path:
    env = os.environ.get("RAPIDTT_HOME", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local" / "share" / "rapidtt"


def find_rapidtt_bin(rapidtt_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate `bin/rapidtt` from explicit dir, env, PATH, or standard install locations."""
    candidates: List[Path] = []
    if rapidtt_dir is not None:
        candidates.append(Path(rapidtt_dir).expanduser() / "bin" / "rapidtt")
    env_dir = os.environ.get("RAPIDTT_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser() / "bin" / "rapidtt")
    which_bin = shutil.which("rapidtt")
    if which_bin:
        candidates.append(Path(which_bin))
    candidates.extend(
        [
            Path.home() / ".local" / "share" / "ttmx" / "rapidtt" / "bin" / "rapidtt",
            Path.home() / "RapidTT" / "bin" / "rapidtt",
            Path.home() / "rapidtt" / "bin" / "rapidtt",
            Path.home() / "work" / "RapidTT" / "bin" / "rapidtt",
            Path.home() / "work" / "rapidtt" / "bin" / "rapidtt",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def resolve_rapidtt_target(
    target: str,
    *,
    allow_bare: bool = False,
) -> Optional[Tuple[RapidTTModelSpec, str]]:
    """Parse a RapidTT target into `(RapidTTModelSpec, level)`.

    Accepted forms:
      - `rapidtt/<model>[:<level>]` (always accepted)
      - `Drednauts/rapidtt-<model>[:<level>]` (always accepted)
      - `<model>[:<level>]` (accepted when `allow_bare=True`, e.g. `--backend rapidtt` or `ttmx rapidtt ...`)
    """
    raw = target.strip()
    if not raw:
        return None
    name_part, sep, level_part = raw.partition(":")
    level = level_part.strip().lower() if sep else ""
    key = name_part.strip().lower()

    is_explicit_rapidtt = key.startswith("rapidtt/") or key.startswith("drednauts/rapidtt-")
    if not is_explicit_rapidtt and not allow_bare:
        return None

    for spec in RAPIDTT_MODELS:
        matched = (
            key == spec.ttmx_alias.lower()
            or key == spec.repo_id.lower()
            or (allow_bare and key == spec.model_id.lower())
            or key in {a.lower() for a in spec.aliases if is_explicit_rapidtt or allow_bare}
        )
        if matched:
            if level and level not in spec.levels:
                raise ValueError(
                    f"RapidTT model {spec.model_id!r} does not support precision level {level!r}; "
                    f"supported levels: {', '.join(spec.levels)}"
                )
            return spec, level
    return None


def format_rapidtt_model_arg(spec: RapidTTModelSpec, level: str = "") -> str:
    return f"{spec.model_id}:{level}" if level else spec.model_id


def has_rapidtt_weights(model_id: str, home: Optional[Path] = None) -> bool:
    """True if converted weights for `model_id` appear to be present under `home`."""
    root = (home or default_rapidtt_home()).expanduser()
    mdir = root / model_id
    if not mdir.is_dir():
        return False
    return any(mdir.iterdir())


def has_rapidtt_runtime(home: Optional[Path] = None) -> bool:
    root = (home or default_rapidtt_home()).expanduser()
    return (root / "runtime" / "python").is_file()


def check_rapidtt_iommu(sysfs_root: Optional[Path] = None) -> List[Tuple[str, str]]:
    """Return list of `(card_id, iommu_type)` for local Blackhole cards lacking DMA IOMMU.

    RapidTT uses `tt_pin_pages()` (`TENSTORRENT_IOCTL_PIN_PAGES`) for its per-step
    mailbox and host-RAM reads, which TT-KMD rejects with `EINVAL` when Linux is
    booted with `iommu=pt` (`identity`) or IOMMU disabled.
    """
    base = Path(sysfs_root) if sysfs_root is not None else Path("/sys/class/tenstorrent")
    if not base.is_dir():
        return []
    bad: List[Tuple[str, str]] = []
    for entry in sorted(base.iterdir()):
        name = entry.name
        if not name.startswith("tenstorrent!"):
            continue
        card_id = name.split("!", 1)[1]
        iommu_file = entry / "device" / "iommu_group" / "type"
        if not iommu_file.is_file():
            bad.append((card_id, "off"))
            continue
        mode = iommu_file.read_text(encoding="utf-8", errors="replace").strip()
        if not mode.startswith("DMA"):
            bad.append((card_id, mode or "unknown"))
    return bad


def format_iommu_error(bad_cards: Sequence[Tuple[str, str]]) -> str:
    details = ", ".join(f"card {cid} ({mode})" for cid, mode in bad_cards)
    return (
        f"ttmx: RapidTT requires IOMMU DMA translation (not passthrough/off), "
        f"but detected: {details}.\n"
        f"      RapidTT's host<->card mailbox (tt_pin_pages) fails with EINVAL under `iommu=pt`.\n"
        f"      Fix: enable IOMMU in BIOS, remove `iommu=pt` from /etc/default/grub, "
        f"run `sudo update-grub`, and reboot."
    )


def list_rapidtt_catalog(
    rapidtt_dir: Optional[Path] = None,
    home: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    installed = find_rapidtt_bin(rapidtt_dir) is not None
    return [
        spec.to_dict(
            installed=installed,
            weights_installed=has_rapidtt_weights(spec.model_id, home=home),
        )
        for spec in RAPIDTT_MODELS
    ]


def ensure_rapidtt_installed(
    *,
    rapidtt_dir: Optional[Path] = None,
) -> Path:
    """Return path to `bin/rapidtt`, cloning the official repo if not yet installed."""
    existing = find_rapidtt_bin(rapidtt_dir)
    if existing is not None:
        return existing

    dest = (rapidtt_dir or default_rapidtt_repo_dir()).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", RAPIDTT_REPO_URL, str(dest)], check=True)
    bin_path = dest / "bin" / "rapidtt"
    if not bin_path.is_file():
        raise RuntimeError(f"Cloned RapidTT into {dest}, but {bin_path} is missing")
    bin_path.chmod(bin_path.stat().st_mode | 0o111)
    return bin_path.resolve()


def run_rapidtt_setup(
    *,
    rapidtt_dir: Optional[Path] = None,
    home: Optional[Path] = None,
    hosts: str = "",
    machine: Optional[Path] = None,
) -> Tuple[Path, int]:
    """Ensure RapidTT is cloned and run `bin/rapidtt setup`, returning `(bin_path, exit_code)`."""
    bin_path = ensure_rapidtt_installed(rapidtt_dir=rapidtt_dir)
    cmd = build_rapidtt_setup_cmd(bin_path, home=home, hosts=hosts, machine=machine)
    rc = subprocess.call(cmd, env=build_rapidtt_env(home=home))
    return bin_path, rc


def _append_common_flags(
    cmd: List[str],
    *,
    home: Optional[Path] = None,
    machine: Optional[Path] = None,
    hosts: str = "",
) -> None:
    if home is not None:
        cmd.extend(["--home", str(Path(home).expanduser())])
    if machine is not None:
        cmd.extend(["--machine", str(Path(machine).expanduser())])
    if hosts:
        cmd.extend(["--hosts", hosts])


def build_rapidtt_setup_cmd(
    bin_path: Path,
    *,
    home: Optional[Path] = None,
    hosts: str = "",
    machine: Optional[Path] = None,
) -> List[str]:
    cmd = [str(bin_path), "setup"]
    _append_common_flags(cmd, home=home, machine=machine, hosts=hosts)
    return cmd


def build_rapidtt_levels_cmd(
    bin_path: Path,
    model_id: str,
    *,
    cards: Optional[int] = None,
    home: Optional[Path] = None,
    hosts: str = "",
    machine: Optional[Path] = None,
) -> List[str]:
    cmd = [str(bin_path), "levels", model_id]
    _append_common_flags(cmd, home=home, machine=machine, hosts=hosts)
    if cards is not None:
        cmd.extend(["--cards", str(cards)])
    return cmd


def build_rapidtt_get_cmd(
    bin_path: Path,
    model_arg: str,
    *,
    cards: Optional[int] = None,
    host_rank: Optional[int] = None,
    jobs: Optional[int] = None,
    list_only: bool = False,
    check_sha: bool = False,
    home: Optional[Path] = None,
    machine: Optional[Path] = None,
    extra_args: Optional[Sequence[str]] = None,
) -> List[str]:
    cmd = [str(bin_path), "get", model_arg]
    _append_common_flags(cmd, home=home, machine=machine)
    if cards is not None:
        cmd.extend(["--cards", str(cards)])
    if host_rank is not None:
        cmd.extend(["--host", str(host_rank)])
    if jobs is not None:
        cmd.extend(["--jobs", str(jobs)])
    if list_only:
        cmd.append("--list")
    if check_sha:
        cmd.append("--check")
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_rapidtt_serve_cmd(
    bin_path: Path,
    model_arg: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8010,
    cards: Optional[int] = None,
    hosts: str = "",
    batch: Optional[int] = None,
    kv_pool: str = "",
    max_model_len: Optional[int] = None,
    home: Optional[Path] = None,
    machine: Optional[Path] = None,
    no_images: bool = False,
    extra_args: Optional[Sequence[str]] = None,
) -> List[str]:
    cmd = [str(bin_path), "serve", model_arg, "--host", host, "--port", str(port)]
    _append_common_flags(cmd, home=home, machine=machine, hosts=hosts)
    if cards is not None:
        cmd.extend(["--cards", str(cards)])
    if batch is not None:
        cmd.extend(["--batch", str(batch)])
    if kv_pool:
        cmd.extend(["--kv-pool", kv_pool])
    if max_model_len is not None:
        cmd.extend(["--max-model-len", str(max_model_len)])
    if no_images:
        cmd.append("--no-images")
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_rapidtt_env(
    base_env: Optional[Dict[str, str]] = None,
    *,
    api_key: str = "",
    home: Optional[Path] = None,
) -> Dict[str, str]:
    """Build subprocess environment forwarding TTMX_API_KEY -> RAPIDTT_API_KEY."""
    env = dict(os.environ if base_env is None else base_env)
    effective_key = api_key or env.get("TTMX_API_KEY", "")
    if effective_key and not env.get("RAPIDTT_API_KEY"):
        env["RAPIDTT_API_KEY"] = effective_key
    if home is not None:
        env["RAPIDTT_HOME"] = str(Path(home).expanduser())
    return env
