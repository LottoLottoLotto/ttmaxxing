# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""ttx.bundle/v1 bundle management for ttmx (pull, list, resolve, remove)."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


def default_bundle_cache() -> Path:
    env = os.environ.get("TTMX_BUNDLE_CACHE", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "ttmx" / "bundles"


def repo_id_to_dirname(repo_id: str) -> str:
    return repo_id.strip().strip("/").replace("/", "--")


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Minimal dependency-free YAML parser covering ttx.bundle/v1 manifests.

    Uses PyYAML if installed, otherwise parses nested mappings and lists cleanly.
    """
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        pass

    root: Dict[str, Any] = {}
    stack: List[tuple[int, Any]] = [(-1, root)]

    def _coerce(val: str) -> Any:
        s = val.strip()
        if not s:
            return ""
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return s[1:-1]
        low = s.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low in ("null", "~"):
            return None
        try:
            return int(s)
        except ValueError:
            pass
        try:
            return float(s)
        except ValueError:
            pass
        return s

    lines = text.splitlines()
    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if stripped.startswith("- "):
            item = _coerce(stripped[2:])
            if isinstance(parent, list):
                parent.append(item)
            continue

        if ":" not in stripped:
            continue
        key, _, rest = stripped.partition(":")
        key = key.strip()
        rest = rest.strip()
        if rest:
            if isinstance(parent, dict):
                parent[key] = _coerce(rest)
        else:
            # Peek next non-empty line to decide list vs dict
            next_is_list = False
            for nxt in lines[idx + 1:]:
                ns = nxt.strip()
                if not ns or ns.startswith("#"):
                    continue
                next_is_list = ns.startswith("- ")
                break
            container: Any = [] if next_is_list else {}
            if isinstance(parent, dict):
                parent[key] = container
            stack.append((indent, container))
    return root


@dataclass
class BundleManifest:
    spec: str
    name: str
    bundle_dir: Path
    description: str = ""
    homepage: str = ""
    kind: str = "baremetal"
    arch: str = "blackhole"
    devices: int = 1
    topology: str = "P150"
    max_model_len: int = 32768
    max_num_seqs: int = 1
    weights_repo_id: str = ""
    runtime_binary: str = ""
    default_profile: str = ""
    serve_command: List[str] = field(default_factory=list)
    health_path: str = "/health"
    ctx_flag: str = "--max-ctx"
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_diffusion(self) -> bool:
        rb = self.runtime_binary.lower()
        if "libdg_regen.so" in rb or "dg-run" in rb:
            return True
        if (self.bundle_dir / "runtime" / "libdg_regen.so").is_file():
            return True
        return "diffusion" in self.name.lower()

    def to_summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "spec": self.spec,
            "kind": self.kind,
            "arch": self.arch,
            "devices": self.devices,
            "topology": self.topology,
            "max_model_len": self.max_model_len,
            "is_diffusion": self.is_diffusion,
            "weights_repo_id": self.weights_repo_id,
            "bundle_dir": str(self.bundle_dir),
        }


def load_bundle_manifest(bundle_dir: Path) -> BundleManifest:
    manifest_path = bundle_dir / "tt-bundle.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing tt-bundle.yaml in {bundle_dir}")
    data = _parse_simple_yaml(manifest_path.read_text(encoding="utf-8"))
    weights = data.get("weights") if isinstance(data.get("weights"), dict) else {}
    runtime = data.get("runtime") if isinstance(data.get("runtime"), dict) else {}
    serve = data.get("serve") if isinstance(data.get("serve"), dict) else {}
    cmd_raw = serve.get("command")
    serve_cmd = [str(x) for x in cmd_raw] if isinstance(cmd_raw, list) else []
    return BundleManifest(
        spec=str(data.get("spec", "ttx.bundle/v1")),
        name=str(data.get("name", bundle_dir.name)),
        bundle_dir=bundle_dir.resolve(),
        description=str(data.get("description", "")),
        homepage=str(data.get("homepage", "")),
        kind=str(data.get("kind", "baremetal")),
        arch=str(data.get("arch", "blackhole")),
        devices=int(data.get("devices", 1)),
        topology=str(data.get("topology", "P150")),
        max_model_len=int(data.get("max_model_len", 32768)),
        max_num_seqs=int(data.get("max_num_seqs", 1)),
        weights_repo_id=str(weights.get("repo_id", "")),
        runtime_binary=str(runtime.get("binary", "")),
        default_profile=str(data.get("default_profile", "")),
        serve_command=serve_cmd,
        health_path=str(serve.get("health_path", "/health")),
        ctx_flag=str(serve.get("ctx_flag", "--max-ctx")),
        raw=data,
    )


def pull_bundle(
    repo_id: str,
    *,
    cache_dir: Optional[Path] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> BundleManifest:
    """Download a ttx.bundle/v1 bare-metal model bundle from HuggingFace."""
    base = (cache_dir or default_bundle_cache()).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    dest = base / repo_id_to_dirname(repo_id)
    dest.mkdir(parents=True, exist_ok=True)

    downloaded = False
    try:
        from huggingface_hub import snapshot_download  # type: ignore

        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(dest),
            token=token,
        )
        downloaded = True
    except ImportError:
        pass

    if not downloaded:
        hf_bin = shutil.which("hf") or shutil.which("huggingface-cli")
        if not hf_bin:
            raise RuntimeError(
                "Neither huggingface_hub Python package nor 'hf' CLI is available; "
                "install huggingface_hub (`pip install huggingface_hub`)."
            )
        cmd = [hf_bin, "download", repo_id, "--local-dir", str(dest)]
        if revision:
            cmd.extend(["--revision", revision])
        subprocess.run(cmd, check=True)

    run_sh = dest / "run.sh"
    if run_sh.is_file():
        run_sh.chmod(run_sh.stat().st_mode | 0o111)
    for exe in (dest / "runtime").glob("*"):
        if exe.is_file() and not exe.name.endswith(".so"):
            exe.chmod(exe.stat().st_mode | 0o111)

    return load_bundle_manifest(dest)


def list_bundles(cache_dir: Optional[Path] = None) -> List[BundleManifest]:
    base = (cache_dir or default_bundle_cache()).expanduser()
    if not base.is_dir():
        return []
    out: List[BundleManifest] = []
    for child in sorted(base.iterdir()):
        if child.is_dir() and (child / "tt-bundle.yaml").is_file():
            try:
                out.append(load_bundle_manifest(child))
            except Exception:
                continue
    return out


def resolve_bundle(
    target: str,
    *,
    cache_dir: Optional[Path] = None,
    auto_pull: bool = False,
    revision: Optional[str] = None,
) -> Optional[BundleManifest]:
    """Resolve a local bundle dir, cached bundle name/repo_id, or pull from HF if auto_pull=True."""
    p = Path(target).expanduser()
    if p.is_dir() and (p / "tt-bundle.yaml").is_file():
        return load_bundle_manifest(p)

    base = (cache_dir or default_bundle_cache()).expanduser()
    cand = base / repo_id_to_dirname(target)
    if cand.is_dir() and (cand / "tt-bundle.yaml").is_file():
        return load_bundle_manifest(cand)

    for b in list_bundles(base):
        if b.name == target or b.weights_repo_id == target:
            return b

    if auto_pull and "/" in target and not target.startswith(("/", ".", "~")):
        return pull_bundle(target, cache_dir=base, revision=revision)
    return None


def remove_bundle(target: str, *, cache_dir: Optional[Path] = None) -> bool:
    base = (cache_dir or default_bundle_cache()).expanduser()
    b = resolve_bundle(target, cache_dir=base, auto_pull=False)
    if b is None:
        return False
    # Safety: only delete inside cache_dir
    try:
        b.bundle_dir.resolve().relative_to(base.resolve())
    except ValueError:
        return False
    shutil.rmtree(b.bundle_dir)
    return True


def build_bundle_serve_cmd(
    manifest: BundleManifest,
    *,
    host: str,
    port: int,
    served_name: str = "",
    max_ctx: Optional[int] = None,
    extra_args: Optional[List[str]] = None,
) -> List[str]:
    """Expand tt-bundle.yaml serve.command placeholders."""
    name = served_name or manifest.weights_repo_id or manifest.name
    subs = {
        "bundle_dir": str(manifest.bundle_dir),
        "cache_dir": str(manifest.bundle_dir),
        "host": host,
        "port": str(port),
        "name": name,
    }
    if manifest.serve_command:
        cmd = [part.format(**subs) for part in manifest.serve_command]
    else:
        cmd = [
            str(manifest.bundle_dir / "run.sh"),
            "--host",
            host,
            "--port",
            str(port),
            "--model-name",
            name,
            "--model-dir",
            str(manifest.bundle_dir),
        ]
    if max_ctx is not None and manifest.ctx_flag:
        cmd.extend([manifest.ctx_flag, str(max_ctx)])
    if extra_args:
        cmd.extend(extra_args)
    return cmd
