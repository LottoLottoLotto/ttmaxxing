"""Part 2a & 2b: Header-only safetensors audit of NemoChonk-Nano-95B-A7B-Preview (4 shards + index + params.json).
Zero tensor loading except a tiny raw-byte sample of 1 MXFP4 tensor + 1 FP8 tensor for storage decoding verification.
"""
from __future__ import annotations

import json
import struct
from collections import defaultdict
from pathlib import Path

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
OUT_JSON = Path("/home/ttuser/work/nemochonk/raw/header_audit.json")


def read_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
    return hdr


def classify_tensor(name: str) -> str:
    if name.startswith("vision_encoder.") or name.startswith("vision_language_adapter.") or name.startswith("patch_merger.") or "vision" in name:
        return "vision"
    if name.startswith("mtp.") or ".mtp." in name:
        return "mtp"
    if "tok_embeddings" in name or "embed_tokens" in name:
        return "embeddings"
    if name == "output.weight" or name.startswith("output.") or "lm_head" in name:
        return "lm_head"
    if name == "norm.weight" or name.startswith("norm."):
        return "final_norm"
    # Layer tensors
    if ".feed_forward.experts." in name or ".experts." in name:
        return "routed_experts"
    if ".shared_experts." in name or ".shared_expert." in name:
        return "shared_experts"
    if ".gate." in name or ".router" in name or "e_score_correction_bias" in name:
        return "router"
    if ".indexer." in name or "indexer" in name:
        return "dsa_indexer"
    if ".attention." in name or ".self_attn." in name:
        return "dsa_attention"
    if ".gdp." in name or ".mamba." in name or ".mixer." in name or ".ssm." in name or "conv1d" in name or "A_log" in name or "dt_bias" in name or "householder" in name:
        return "gdp_recurrent"
    if "residual" in name or "wide_" in name or "retention" in name or "write_" in name:
        return "wide_residual"
    if "norm" in name:
        return "layer_norms"
    return "other"


DTYPE_BYTES = {
    "F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "U8": 1, "I8": 1, "I32": 4, "I64": 8, "BOOL": 1,
}


def main():
    params = json.loads((MODEL_DIR / "params.json").read_text())
    index = json.loads((MODEL_DIR / "consolidated.safetensors.index.json").read_text())
    weight_map = index["weight_map"]

    shards = sorted(MODEL_DIR.glob("consolidated-*.safetensors"))
    all_tensors = {}
    shard_meta = {}
    for sp in shards:
        hdr = read_safetensors_header(sp)
        meta = hdr.pop("__metadata__", {})
        shard_meta[sp.name] = {"file_bytes": sp.stat().st_size, "num_tensors": len(hdr), "metadata": meta}
        for k, v in hdr.items():
            all_tensors[k] = {**v, "shard": sp.name}

    # Check index vs shard headers consistency
    idx_keys = set(weight_map.keys())
    hdr_keys = set(all_tensors.keys())
    assert idx_keys == hdr_keys, f"Index/header mismatch: {len(idx_keys - hdr_keys)} / {len(hdr_keys - idx_keys)}"

    by_class = defaultdict(lambda: {
        "num_tensors": 0,
        "stored_bytes": 0,
        "logical_params": 0,
        "dtypes": defaultdict(int),
        "sample_keys": [],
    })
    other_keys = []
    scale_tensors = 0
    packed_u8_tensors = 0

    for name, info in sorted(all_tensors.items()):
        cls = classify_tensor(name)
        dt = info["dtype"]
        shape = info["shape"]
        offs = info["data_offsets"]
        nbytes = offs[1] - offs[0]
        numel = 1
        for d in shape:
            numel *= d

        # Determine logical parameter count (do NOT count scale tensors as params; packed U8 MXFP4 has 2 params/byte!)
        is_scale = name.endswith("_scale") or name.endswith("_scales") or name.endswith(".qscale_weight") or name.endswith(".qscale_act") or ".scale" in name or "_scale_" in name
        if is_scale:
            scale_tensors += 1
            lparams = 0
        elif dt == "U8" and cls in ("routed_experts", "mtp"):
            packed_u8_tensors += 1
            lparams = numel * 2  # 2 FP4 values packed per uint8 byte!
        else:
            lparams = numel

        c = by_class[cls]
        c["num_tensors"] += 1
        c["stored_bytes"] += nbytes
        c["logical_params"] += lparams
        c["dtypes"][dt] += 1
        if len(c["sample_keys"]) < 12:
            c["sample_keys"].append({"name": name, "dtype": dt, "shape": shape, "bytes": nbytes})
        if cls == "other":
            other_keys.append({"name": name, "dtype": dt, "shape": shape})

    # Inspect hybrid_layer_pattern
    pat = params["hybrid_layer_pattern"]
    pat_counts = defaultdict(int)
    for ch in pat:
        pat_counts[ch] += 1

    # Print summary
    print(f"Total shards: {len(shards)}, total tensors: {len(all_tensors)}, scale_tensors: {scale_tensors}, packed_u8_tensors: {packed_u8_tensors}")
    print(f"hybrid_layer_pattern (len={len(pat)}): {dict(pat_counts)}")
    tot_params = sum(v["logical_params"] for v in by_class.values())
    tot_bytes = sum(v["stored_bytes"] for v in by_class.values())
    print(f"TOTAL logical params: {tot_params:,} ({tot_params/1e9:.3f}B), stored bytes: {tot_bytes:,} ({tot_bytes/(1024**3):.3f} GiB)")
    print("\n=== BY CLASS ===")
    for cls, v in sorted(by_class.items(), key=lambda kv: -kv[1]["stored_bytes"]):
        print(f"  {cls:16s}: tensors={v['num_tensors']:6d} | params={v['logical_params']/1e9:7.4f}B | bytes={v['stored_bytes']/(1024**3):7.4f} GiB | dtypes={dict(v['dtypes'])}")

    if other_keys:
        print(f"\nOTHER KEYS ({len(other_keys)}), first 20:")
        for x in other_keys[:20]:
            print(" ", x)

    # Sample unique key patterns (replace layer/expert digits with N)
    import re
    patterns = defaultdict(list)
    for name, info in all_tensors.items():
        pat_k = re.sub(r"\.\d+\.", ".N.", name)
        if len(patterns[pat_k]) < 2:
            patterns[pat_k].append({"name": name, "dtype": info["dtype"], "shape": info["shape"]})

    out = {
        "shard_meta": shard_meta,
        "total_tensors": len(all_tensors),
        "total_logical_params": tot_params,
        "total_stored_bytes": tot_bytes,
        "scale_tensors": scale_tensors,
        "packed_u8_tensors": packed_u8_tensors,
        "hybrid_layer_pattern": pat,
        "hybrid_pattern_counts": dict(pat_counts),
        "by_class": {k: {**v, "dtypes": dict(v["dtypes"])} for k, v in by_class.items()},
        "unique_key_patterns": {k: v[0] for k, v in sorted(patterns.items())},
        "other_keys_sample": other_keys[:40],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
