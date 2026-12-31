# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Finds missing and changed files of installed bundles and their weights.

Bundle files are compared with the published ones: by the hashes that the Hugging Face download leaves in `.cache/huggingface`,
or by the bundle's SHA256SUMS. Weights are too big for that. Their names, sizes and dates are compared with those of the first
check or start, which `~/.cache/ttmx/files.json` keeps.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ttmx.core.bundles import BundleManifest, is_bundle_dir, list_bundles, load_bundle_manifest, remembered_weights
from ttmx.core.emx import emx_model_name_for_bundle

NEEDED = ("run.sh", "install.sh", "tt-bundle.yaml", "tt_kernel_manifest.json", "runtime/", "bin/")  # to start


@dataclass
class Report:
    model: str
    bundle_dir: str
    weights_dir: str = ""
    missing: List[str] = field(default_factory=list)
    changed: List[str] = field(default_factory=list)
    blocking: List[str] = field(default_factory=list)  # the missing ones that it cannot start without
    notes: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing and not self.changed


def default_store() -> Path:
    return Path("~/.cache/ttmx/files.json").expanduser()


def _load(store: Path) -> Dict[str, Any]:
    return json.loads(store.read_text(encoding="utf-8")) if store.is_file() else {}


def _save(store: Path, known: Dict[str, Any]) -> None:
    store.parent.mkdir(parents=True, exist_ok=True)
    new = store.with_suffix(".new")
    new.write_text(json.dumps(known, indent=1), encoding="utf-8")
    new.replace(store)


def _digest(path: Path, published: str) -> str:
    """SHA-256, or git's blob hash if `published` has that length."""
    if len(published) == 40:
        h = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    else:
        h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def published_hashes(bundle_dir: Path) -> Dict[str, str]:
    meta = bundle_dir / ".cache" / "huggingface" / "download"
    hashes = {str(p.relative_to(meta))[: -len(".metadata")]: p.read_text().split("\n")[1].strip() for p in meta.rglob("*.metadata")}
    if not hashes and (bundle_dir / "SHA256SUMS").is_file():
        lines = (bundle_dir / "SHA256SUMS").read_text().splitlines()
        hashes = {name.strip().lstrip("*"): digest for digest, name in (line.split(maxsplit=1) for line in lines if line.strip())}
    return hashes


def weight_files(weights: Path) -> Dict[str, Tuple[int, int]]:
    """Name -> size and date. In a directory with .ttq files only those count: the original checkpoint may lie next to them."""
    files = [p for p in weights.rglob("*") if p.is_file() and not any(part.startswith(".") for part in p.relative_to(weights).parts)]
    packed = [p for p in files if p.suffix == ".ttq"]
    return {str(p.relative_to(weights)): (p.stat().st_size, p.stat().st_mtime_ns) for p in packed or files}


def check(bundle: BundleManifest, *, weights: str = "", accept: bool = False, store: Optional[Path] = None, weights_store: Optional[Path] = None) -> Report:
    store = store or default_store()
    known = _load(store)
    key = str(bundle.bundle_dir.resolve())
    report = Report(emx_model_name_for_bundle(bundle), key)

    hashes = published_hashes(bundle.bundle_dir)
    for name, published in sorted(hashes.items()):
        path = bundle.bundle_dir / name
        if not path.is_file():
            report.missing.append(str(path))
            if name.startswith(NEEDED):
                report.blocking.append(str(path))
        elif _digest(path, published) != published:
            report.changed.append(f"{path} (differs from the published file)")
    report.notes.append(f"{len(hashes)} bundle files compared with the published ones" if hashes else "bundle: no published hashes to compare with")

    record = known.get(key, {})
    where = weights or remembered_weights(bundle, weights_store)
    if not where:
        report.notes.append("weights: in the bundle's own default place, not checked (--weights DIR on a start tells ttmx where they are)")
    else:
        folder = Path(where).expanduser().resolve()
        report.weights_dir = str(folder)
        files = weight_files(folder) if folder.is_dir() else {}
        same_folder = record.get("weights_dir") == str(folder)
        if not files:
            gone = f"{folder} ({'no files in it' if folder.is_dir() else 'no such directory'})"
            report.missing.append(gone)
            report.blocking.append(gone)
        elif accept or not same_folder:
            record = {"weights_dir": str(folder), "files": files, "since": time.strftime("%Y-%m-%d %H:%M")}
            report.notes.append(f"{len(files)} weight files recorded for later checks")
        else:
            for name, (size, date) in sorted(record["files"].items()):
                if name not in files:
                    report.missing.append(str(folder / name))
                    report.blocking.append(str(folder / name))
                elif files[name][0] != size:
                    report.changed.append(f"{folder / name} (size was {size}, is {files[name][0]})")
                elif files[name][1] != date:
                    report.changed.append(f"{folder / name} (same size, newer or older date)")
            report.notes.append(f"{len(record['files'])} weight files compared with those of {record['since']}")
    if known.get(key) != record or key not in known:
        _save(store, {**known, key: record})
    return report


def forget(bundle_dir: Path, store: Optional[Path] = None) -> None:
    store = store or default_store()
    known = _load(store)
    if known.pop(str(bundle_dir.resolve()), None) is not None:
        _save(store, known)


def check_all(model: str = "", *, accept: bool = False, cache_dir: Optional[Path] = None, store: Optional[Path] = None, weights_store: Optional[Path] = None) -> List[Report]:
    """All bundles in the cache, and those elsewhere that were checked or started before."""
    bundles = {str(b.bundle_dir.resolve()): b for b in list_bundles(cache_dir=cache_dir)}
    reports = []
    for key in _load(store or default_store()):
        if key in bundles:
            continue
        if is_bundle_dir(Path(key)):
            bundles[key] = load_bundle_manifest(Path(key))
        elif not model or model in (key, Path(key).name):
            if accept:
                forget(Path(key), store)
            else:
                gone = f"{key} (the bundle itself)"
                reports.append(Report(Path(key).name, key, missing=[gone], blocking=[gone]))
    wanted = str(Path(model).expanduser().resolve()) if model else ""
    for key, b in bundles.items():
        if not model or model in (b.name, emx_model_name_for_bundle(b), b.bundle_dir.name) or wanted == key:
            reports.append(check(b, accept=accept, store=store, weights_store=weights_store))
    return reports
