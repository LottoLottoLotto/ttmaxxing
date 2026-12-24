# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Model plugin registry and model.toml manifest loader with strict interface_version checks."""
from __future__ import annotations

import ast
import importlib
try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 container
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]


def _loads_toml(text: str) -> Dict[str, Any]:
    if tomllib is not None:
        return tomllib.loads(text)
    root: Dict[str, Any] = {}
    cur = root
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sec = line[1:-1].strip()
            cur = root.setdefault(sec, {})
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if v == "true":
                cur[k] = True
            elif v == "false":
                cur[k] = False
            else:
                cur[k] = ast.literal_eval(v)
    return root
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

from .interfaces import INTERFACE_VERSION, SamplingConfig, TTModelAdapter


@dataclass(frozen=True)
class ModelManifest:
    name: str
    arch: str
    interface_version: int
    adapter_qualname: str
    tokenizer_qualname: str
    supported_chips: Tuple[int, ...]
    formats: Tuple[str, ...]
    recurrent_state: bool
    spec_decode: bool
    vision: bool
    max_ctx: int
    kv_block_size: int
    weights_gib_total: float
    default_sampling: SamplingConfig  # for requests that say nothing
    default_model_dir: str = ""
    manifest_path: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_toml(cls, path: Path) -> "ModelManifest":
        data = _loads_toml(path.read_text(encoding="utf-8"))
        m = data["model"]
        cap = data["capabilities"]
        mem = data.get("memory_plan", {})
        iv = int(m["interface_version"])
        if iv != INTERFACE_VERSION:
            raise ValueError(
                f"Model {m['name']!r} ({path}) requires interface_version={iv}, "
                f"but ttmx.core provides INTERFACE_VERSION={INTERFACE_VERSION}"
            )
        return cls(
            name=str(m["name"]),
            arch=str(m["arch"]),
            interface_version=iv,
            adapter_qualname=str(m["adapter"]),
            tokenizer_qualname=str(m["tokenizer"]),
            supported_chips=tuple(int(x) for x in m["supported_chips"]),
            formats=tuple(str(x) for x in m["formats"]),
            recurrent_state=bool(cap.get("recurrent_state", False)),
            spec_decode=bool(cap.get("spec_decode", False)),
            vision=bool(cap.get("vision", False)),
            max_ctx=int(cap["max_ctx"]),
            kv_block_size=int(cap.get("kv_block_size", 64)),
            weights_gib_total=float(mem.get("weights_gib_total", 0.0)),
            default_sampling=SamplingConfig(**data["default_sampling"]),
            default_model_dir=str(m.get("default_model_dir", "")),
            manifest_path=str(path),
            raw=data,
        )


def _resolve_qualname(qualname: str) -> Any:
    mod_name, cls_name = qualname.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)


class ModelRegistry:
    """Discovers and loads model plugins declared via ttmx/models/<name>/model.toml."""

    def __init__(self) -> None:
        self._manifests: Dict[str, ModelManifest] = {}

    def register_manifest(self, manifest: ModelManifest) -> None:
        if manifest.interface_version != INTERFACE_VERSION:
            raise ValueError(
                f"Refusing model {manifest.name!r}: interface_version={manifest.interface_version} != {INTERFACE_VERSION}"
            )
        self._manifests[manifest.name] = manifest

    def discover_dir(self, models_root: Path) -> None:
        if not models_root.is_dir():
            return
        for toml_path in sorted(models_root.glob("*/model.toml")):
            self.register_manifest(ModelManifest.from_toml(toml_path))

    def list_models(self) -> List[ModelManifest]:
        return [self._manifests[k] for k in sorted(self._manifests)]

    def get(self, name: str) -> ModelManifest:
        if name not in self._manifests:
            avail = ", ".join(sorted(self._manifests)) or "(none)"
            raise KeyError(f"Unknown ttmx model {name!r}; registered: {avail}")
        return self._manifests[name]

    def load_adapter_cls(self, name: str) -> Type[TTModelAdapter]:
        return _resolve_qualname(self.get(name).adapter_qualname)

    def load_tokenizer_cls(self, name: str) -> Any:
        return _resolve_qualname(self.get(name).tokenizer_qualname)


def default_registry() -> ModelRegistry:
    reg = ModelRegistry()
    models_root = Path(__file__).resolve().parents[1] / "models"
    reg.discover_dir(models_root)
    return reg
