#!/usr/bin/env python3
"""Fast local BFP8 -> BFP4 repacker for DiffusionGemma .dgq archives (zero 0x8 / -0 mantissas)."""
import argparse, struct, time
from pathlib import Path
import numpy as np

FMT_BFP8 = 2
FMT_BFP4 = 3


def bfp8_to_bfp4_bytes(data: bytes, k_tiles: int) -> bytes:
    """Repack 128-tile-chunked BFP8 strip-major bytes -> BFP4 strip-major bytes (exact RNE, zero 0x8)."""
    strip_b8 = k_tiles * 272
    assert len(data) % strip_b8 == 0, f"len={len(data)} not divisible by strip_b8={strip_b8}"
    n_strips = len(data) // strip_b8
    arr = np.frombuffer(data, dtype=np.uint8).reshape(n_strips, strip_b8)
    out_parts = []
    pos = 0
    for t0 in range(0, k_tiles, 128):
        ct = min(128, k_tiles - t0)
        e_sz = ct * 16
        d8_sz = ct * 256
        e_ch = arr[:, pos : pos + e_sz]
        d8 = arr[:, pos + e_sz : pos + e_sz + d8_sz]
        pos += e_sz + d8_sz

        sign = (d8 >> 7) & 1
        mag7 = d8 & 0x7F
        # Round-to-nearest-even from 7-bit mag (0..127) -> 3-bit mag (0..7)
        q4 = mag7 >> 4
        rem = mag7 & 0x0F
        q4 = q4 + ((rem > 8) | ((rem == 8) & ((q4 & 1) != 0))).astype(np.uint8)
        q4 = np.minimum(q4, 7)
        # Blackhole HW law: NEVER emit 0x8 (-0)!
        nib = np.where(q4 != 0, (sign << 3) | q4, 0).astype(np.uint8)
        d4 = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
        out_parts.append(e_ch)
        out_parts.append(d4)
    return np.concatenate(out_parts, axis=1).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/var/tmp/diffusiongemma/dg26b_bfp4.dgq")
    ap.add_argument("--dst", default="/var/tmp/diffusiongemma/dg26b_all4.dgq")
    ap.add_argument("--targets", default="qkv,o,mlp_gu,mlp_dn", help="Comma-separated suffixes to convert to BFP4")
    args = ap.parse_args()

    targets = set(t.strip() for t in args.targets.split(",") if t.strip())
    src_p, dst_p = Path(args.src), Path(args.dst)
    t0 = time.time()

    with open(src_p, "rb") as sf:
        hdr = sf.read(64)
        magic, ver, n_entries, idx_off = struct.unpack_from("<8sIIQ", hdr, 0)
        assert magic[:4] == b"DGQ1", f"Bad magic: {magic}"
        sf.seek(idx_off)
        ents = []
        for _ in range(n_entries):
            nb, off, sz, fmt, rows, cols, bm = struct.unpack("<96sQQIIII", sf.read(128))
            name = nb.split(b"\x00", 1)[0].decode("utf-8")
            ents.append((name, off, sz, fmt, rows, cols, bm))

        out_ents = []
        with open(dst_p, "wb") as df:
            df.write(b"\x00" * 64)
            n_conv = 0
            for name, off, sz, fmt, rows, cols, bm in ents:
                sf.seek(off)
                raw = sf.read(sz)
                # Check if entry matches any target (e.g. L0.qkv.bfp8 or lm_head.bfp8)
                want = False
                if fmt == FMT_BFP8 and name.endswith(".bfp8"):
                    base = name[:-5]  # strip .bfp8
                    short = base.split(".")[-1]
                    if short in targets or base in targets:
                        want = True
                if want:
                    new_name = name[:-5] + ".bfp4"
                    new_raw = bfp8_to_bfp4_bytes(raw, cols // 16)
                    new_fmt = FMT_BFP4
                    n_conv += 1
                else:
                    new_name, new_raw, new_fmt = name, raw, fmt

                pos = df.tell()
                pad = (64 - (pos & 63)) & 63
                if pad:
                    df.write(b"\x00" * pad)
                    pos += pad
                df.write(new_raw)
                out_ents.append((new_name, pos, len(new_raw), new_fmt, rows, cols, bm))

            pos = df.tell()
            pad = (64 - (pos & 63)) & 63
            if pad:
                df.write(b"\x00" * pad)
                pos += pad
            new_idx_off = pos
            for name, off, sz, fmt, rows, cols, bm in out_ents:
                nb = name.encode("utf-8")[:95]
                nb = nb + b"\x00" * (96 - len(nb))
                df.write(struct.pack("<96sQQIIII", nb, off, sz, fmt, rows, cols, bm))
            df.seek(0)
            new_hdr = bytearray(hdr)
            struct.pack_into("<8sIIQ", new_hdr, 0, magic, ver, len(out_ents), new_idx_off)
            df.write(new_hdr)

    dt = time.time() - t0
    print(f"Repacked {n_conv} entries -> {dst_p} ({dst_p.stat().st_size / (1024**3):.2f} GiB) in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
