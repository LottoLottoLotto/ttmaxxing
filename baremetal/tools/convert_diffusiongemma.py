#!/usr/bin/env python3
"""Streaming shard-by-shard converter for google/diffusiongemma-26B-A4B-it -> Blackhole P150a .dgq format.

Downloads 1 safetensors shard (~4.7 GiB) at a time, converts to bank-striped BFP8 / BFP4 (zero 0x80/-0!),
appends to dg26b_bfp4.dgq (~15.5 GiB), and deletes the shard immediately so peak disk stays < 22 GiB.
"""
import argparse, concurrent.futures, json, os, struct, sys, time, urllib.request
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

REPO_ID = "google/diffusiongemma-26B-A4B-it"
FMT_F32 = 0
FMT_BF16 = 1
FMT_BFP8 = 2
FMT_BFP4 = 3


def hf_token():
    for p in (os.path.expanduser("~/.cache/huggingface/token"), os.path.expanduser("~/.huggingface/token")):
        if os.path.isfile(p):
            return open(p).read().strip()
    return os.environ.get("HF_TOKEN", "")


def download_file(url: str, dst: Path, token: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    hdrs = {"Authorization": f"Bearer {token}"} if token else {}
    t0 = time.time()
    # Resolve final redirect URL & Content-Length once
    head_req = urllib.request.Request(url, headers=hdrs, method="HEAD")
    with urllib.request.urlopen(head_req, timeout=30) as r:
        final_url = r.geturl()
        total = int(r.headers.get("Content-Length", "0"))
    if total < 32 * 1024 * 1024:
        req = urllib.request.Request(final_url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            while True:
                buf = r.read(4 * 1024 * 1024)
                if not buf: break
                f.write(buf)
        got = tmp.stat().st_size
    else:
        # 16-way parallel HTTP Range download for full Gigabit speed!
        n_chunks = 16
        chunk_sz = (total + n_chunks - 1) // n_chunks
        with open(tmp, "wb") as f:
            f.truncate(total)
        def fetch_range(idx):
            s = idx * chunk_sz
            e = min(total - 1, s + chunk_sz - 1)
            if s > e: return 0
            for attempt in range(4):
                try:
                    rq = urllib.request.Request(final_url, headers={"Range": f"bytes={s}-{e}"})
                    with urllib.request.urlopen(rq, timeout=120) as r:
                        pos = s
                        with open(tmp, "r+b") as wf:
                            wf.seek(pos)
                            while True:
                                b = r.read(2 * 1024 * 1024)
                                if not b: break
                                wf.write(b)
                                pos += len(b)
                        if pos != e + 1:
                            raise IOError(f"short read {pos} != {e+1}")
                        return e - s + 1
                except Exception:
                    if attempt == 3: raise
                    time.sleep(1.5 * (attempt + 1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_chunks) as ex:
            got = sum(ex.map(fetch_range, range(n_chunks)))
    tmp.replace(dst)
    dt = time.time() - t0
    mb = got / (1024 * 1024)
    print(f"  downloaded {dst.name}: {mb:.1f} MiB in {dt:.1f}s ({mb/max(dt,1e-3):.1f} MiB/s)", flush=True)


def pack_bfp8_strips(w_bf16: torch.Tensor) -> bytes:
    """Pack [n_strips*16, k_tiles*16] BF16 weight -> BFP8 strip-major, 128-tile chunked, ZERO 0x80 (-0)!"""
    assert w_bf16.dtype == torch.bfloat16
    rows, cols = w_bf16.shape
    assert rows % 16 == 0 and cols % 16 == 0
    n_strips = rows // 16
    k_tiles = cols // 16
    u = w_bf16.view(torch.uint16).numpy().astype(np.uint32)
    # Reshape to [n_strips, 16_row, k_tiles, 16_col] -> transpose to [n_strips, k_tiles, 16_row, 16_col]
    u = u.reshape(n_strips, 16, k_tiles, 16).transpose(0, 2, 1, 3)
    sign = (u >> 15) & 1
    exp = (u >> 7) & 0xFF
    mant = u & 0x7F
    nz = (u & 0x7FFF) != 0
    exp_nz = np.where(nz, exp, 0)
    max_exp = exp_nz.max(axis=-1, keepdims=True)  # [n_strips, k_tiles, 16_row, 1]
    shift = (max_exp - exp_nz) + 1
    valid = nz & (exp_nz > 0) & (shift < 9)
    shift_safe = np.where(valid, shift, 1)
    mag8 = 0x80 | mant
    half = 1 << (shift_safe - 1)
    q = mag8 >> shift_safe
    rem = mag8 & ((1 << shift_safe) - 1)
    q = q + ((rem > half) | ((rem == half) & ((q & 1) != 0))).astype(np.uint32)
    q = np.minimum(q, 127)
    q = np.where(valid, q, 0)
    # CRITICAL Blackhole HW law: NEVER emit 0x80 (-0)!
    dat = np.where(q != 0, (sign << 7) | q, 0).astype(np.uint8)  # [n_strips, k_tiles, 16, 16]
    exps = max_exp[..., 0].astype(np.uint8)  # [n_strips, k_tiles, 16]

    # Chunk along k_tiles in chunks of 128 tiles per strip!
    out_parts = []
    for t0 in range(0, k_tiles, 128):
        t1 = min(k_tiles, t0 + 128)
        e_ch = exps[:, t0:t1, :].reshape(n_strips, -1)       # [n_strips, ct*16]
        d_ch = dat[:, t0:t1, :, :].reshape(n_strips, -1)     # [n_strips, ct*256]
        out_parts.append(np.concatenate([e_ch, d_ch], axis=1))
    return np.concatenate(out_parts, axis=1).tobytes()


def pack_bfp4_strips(w_bf16: torch.Tensor) -> bytes:
    """Pack [n_strips*16, k_tiles*16] BF16 weight -> BFP4 strip-major, 128-tile chunked, ZERO 0x8 (-0)!"""
    assert w_bf16.dtype == torch.bfloat16
    rows, cols = w_bf16.shape
    assert rows % 16 == 0 and cols % 16 == 0
    n_strips = rows // 16
    k_tiles = cols // 16
    u = w_bf16.view(torch.uint16).numpy().astype(np.uint32)
    u = u.reshape(n_strips, 16, k_tiles, 16).transpose(0, 2, 1, 3)
    sign = (u >> 15) & 1
    exp = (u >> 7) & 0xFF
    mant = u & 0x7F
    nz = (u & 0x7FFF) != 0
    exp_nz = np.where(nz, exp, 0)
    max_exp = exp_nz.max(axis=-1, keepdims=True)
    shift = (max_exp - exp_nz) + 5  # 8-bit sig -> 3-bit mag (0..7)
    valid = nz & (exp_nz > 0) & (shift < 9)
    shift_safe = np.where(valid, shift, 5)
    mag8 = 0x80 | mant
    half = 1 << (shift_safe - 1)
    q = mag8 >> shift_safe
    rem = mag8 & ((1 << shift_safe) - 1)
    q = q + ((rem > half) | ((rem == half) & ((q & 1) != 0))).astype(np.uint32)
    q = np.minimum(q, 7)
    q = np.where(valid, q, 0)
    # NEVER emit 0x8 (-0)!
    nib = np.where(q != 0, (sign << 3) | q, 0).astype(np.uint8)  # [n_strips, k_tiles, 16, 16]
    # Pack 2 nibbles per byte: lo = even col, hi = odd col
    dat = (nib[..., 0::2] | (nib[..., 1::2] << 4)).astype(np.uint8)  # [n_strips, k_tiles, 16, 8]
    exps = max_exp[..., 0].astype(np.uint8)  # [n_strips, k_tiles, 16]

    out_parts = []
    for t0 in range(0, k_tiles, 128):
        t1 = min(k_tiles, t0 + 128)
        e_ch = exps[:, t0:t1, :].reshape(n_strips, -1)       # [n_strips, ct*16]
        d_ch = dat[:, t0:t1, :, :].reshape(n_strips, -1)     # [n_strips, ct*128]
        out_parts.append(np.concatenate([e_ch, d_ch], axis=1))
    return np.concatenate(out_parts, axis=1).tobytes()


def pack_bank_striped(w_bf16: torch.Tensor, fmt: int) -> bytes:
    """Shard strips across 8 banks (bank b gets strips b, b+8, ...)."""
    rows, cols = w_bf16.shape
    n_strips = rows // 16
    fn = pack_bfp4_strips if fmt == FMT_BFP4 else pack_bfp8_strips
    w_strips = w_bf16.reshape(n_strips, 16, cols)
    out = bytearray()
    for b in range(8):
        sub = w_strips[b::8].reshape(-1, cols).contiguous()
        out.extend(fn(sub))
    return bytes(out)


def pack_bank_paired(w_gate: torch.Tensor, w_up: torch.Tensor, fmt: int) -> bytes:
    """Pair (gate[p], up[p]) on the SAME bank (bank b gets pairs b, b+8, ...)."""
    rows, cols = w_gate.shape
    n_pairs = rows // 16
    fn = pack_bfp4_strips if fmt == FMT_BFP4 else pack_bfp8_strips
    g_s = w_gate.reshape(n_pairs, 16, cols)
    u_s = w_up.reshape(n_pairs, 16, cols)
    # Interleave: [n_pairs, 2, 16, cols]
    gu = torch.stack([g_s, u_s], dim=1)
    out = bytearray()
    for b in range(8):
        sub = gu[b::8].reshape(-1, cols).contiguous()
        out.extend(fn(sub))
    return bytes(out)


def pack_experts_gu(w_gu: torch.Tensor) -> bytes:
    """w_gu: [128, 1408, 2816] BF16 -> 8 banks, each bank has [128 experts][pairs_for_bank_b] BFP4."""
    E, R2, D = w_gu.shape
    assert E == 128 and R2 == 1408 and D == 2816
    n_pairs = 44  # 704 / 16
    g = w_gu[:, :704, :].reshape(E, n_pairs, 16, D)
    u = w_gu[:, 704:, :].reshape(E, n_pairs, 16, D)
    gu = torch.stack([g, u], dim=2)  # [128, 44, 2, 16, 2816]
    out = bytearray()
    for b in range(8):
        sub = gu[:, b::8, :, :, :].reshape(-1, D).contiguous()
        out.extend(pack_bfp4_strips(sub))
    return bytes(out)


def pack_experts_dn(w_dn: torch.Tensor) -> bytes:
    """w_dn: [128, 2816, 704] BF16 -> 8 banks, each bank has [128 experts][22 strips] BFP4."""
    E, D, I = w_dn.shape
    assert E == 128 and D == 2816 and I == 704
    w_s = w_dn.reshape(E, 176, 16, I)
    out = bytearray()
    for b in range(8):
        sub = w_s[:, b::8, :, :].reshape(-1, I).contiguous()
        out.extend(pack_bfp4_strips(sub))
    return bytes(out)


class DgqWriter:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "wb")
        self.f.write(b"\x00" * 64)  # header placeholder
        self.entries = []

    def add(self, name: str, data: bytes, fmt: int, rows: int, cols: int, bank_mode: int):
        pos = self.f.tell()
        pad = (64 - (pos & 63)) & 63
        if pad:
            self.f.write(b"\x00" * pad)
            pos += pad
        self.f.write(data)
        self.entries.append((name, pos, len(data), fmt, rows, cols, bank_mode))

    def finalize(self):
        pos = self.f.tell()
        pad = (64 - (pos & 63)) & 63
        if pad:
            self.f.write(b"\x00" * pad)
            pos += pad
        index_offset = pos
        for name, off, sz, fmt, rows, cols, bm in self.entries:
            nb = name.encode("utf-8")[:95]
            nb = nb + b"\x00" * (96 - len(nb))
            self.f.write(struct.pack("<96sQQIIII", nb, off, sz, fmt, rows, cols, bm))
        self.f.seek(0)
        hdr = struct.pack(
            "<8sIIQIIIIIIII",
            b"DGQ1\x00\x00\x00\x00",
            1,
            len(self.entries),
            index_offset,
            2816,  # hidden_size
            30,    # num_layers
            128,   # num_experts
            8,     # top_k
            262144,  # vocab_size
            256,   # canvas_length
            2112,  # dense_inter
            704,   # moe_inter
        )
        assert len(hdr) <= 64
        self.f.write(hdr + b"\x00" * (64 - len(hdr)))
        self.f.close()
        total_gb = self.path.stat().st_size / (1024 ** 3)
        print(f"Wrote {self.path}: {len(self.entries)} entries, {total_gb:.2f} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/var/tmp/diffusiongemma")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    hf_dir = out_dir / "hf"
    tmp_dir = out_dir / "tmp_shards"
    hf_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    token = hf_token()
    assert token, "HF token required"

    # 1. Download small tokenizer & config files
    for fn in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
               "processor_config.json", "chat_template.jinja", "model.safetensors.index.json"):
        dst = hf_dir / fn
        if not dst.exists():
            try:
                download_file(f"https://huggingface.co/{REPO_ID}/resolve/main/{fn}", dst, token)
            except Exception as e:
                print(f"  skip optional {fn}: {e}", flush=True)

    idx = json.loads((hf_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    print(f"Converting {len(shards)} shards -> {out_dir / 'dg26b_bfp4.dgq'}", flush=True)

    writer = DgqWriter(out_dir / "dg26b_bfp4.dgq")
    t_start = time.time()

    for si, shard_name in enumerate(shards):
        print(f"\n[{si+1}/{len(shards)}] Processing {shard_name}...", flush=True)
        shard_path = tmp_dir / shard_name
        download_file(f"https://huggingface.co/{REPO_ID}/resolve/main/{shard_name}", shard_path, token)

        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())

            # Embed tokens + tied LM head (shard 1)
            if "model.decoder.embed_tokens.weight" in keys:
                emb = f.get_tensor("model.decoder.embed_tokens.weight").to(torch.bfloat16).contiguous()
                print(f"  embed_tokens: {tuple(emb.shape)}", flush=True)
                # Save BF16 embed_tokens for fast host lookup + self-conditioning
                emb_path = out_dir / "embed_tokens.bf16"
                emb.view(torch.uint16).numpy().tofile(str(emb_path))
                print(f"  saved {emb_path} ({emb_path.stat().st_size / (1024**3):.2f} GiB)", flush=True)
                # Pack bank-striped BFP8 lm_head [262144, 2816] (2048 spb)
                lm_bytes = pack_bank_striped(emb, FMT_BFP8)
                writer.add("lm_head.bfp8", lm_bytes, FMT_BFP8, 262144, 2816, 1)
                del emb, lm_bytes

            # Process complete layers in this shard
            layer_ids = sorted(set(
                int(k.split(".")[3]) for k in keys if k.startswith("model.decoder.layers.")
            ))
            for l in layer_ids:
                t_l = time.time()
                p = f"model.decoder.layers.{l}."
                is_fa = ((l + 1) % 6 == 0)  # layers 5, 11, 17, 23, 29

                # 1. QKV (SWA) or QK (FA, k_eq_v!)
                wq = f.get_tensor(p + "self_attn.q_proj.weight").to(torch.bfloat16)
                wk = f.get_tensor(p + "self_attn.k_proj.weight").to(torch.bfloat16)
                if is_fa:
                    wqkv = torch.cat([wq, wk], dim=0).contiguous()
                else:
                    wv = f.get_tensor(p + "self_attn.v_proj.weight").to(torch.bfloat16)
                    wqkv = torch.cat([wq, wk, wv], dim=0).contiguous()
                    del wv
                writer.add(f"L{l}.qkv.bfp8", pack_bank_striped(wqkv, FMT_BFP8), FMT_BFP8, wqkv.shape[0], wqkv.shape[1], 1)
                del wq, wk, wqkv

                wo = f.get_tensor(p + "self_attn.o_proj.weight").to(torch.bfloat16).contiguous()
                writer.add(f"L{l}.o.bfp8", pack_bank_striped(wo, FMT_BFP8), FMT_BFP8, wo.shape[0], wo.shape[1], 1)
                del wo

                # 2. Dense MLP (paired gate+up, down)
                mg = f.get_tensor(p + "mlp.gate_proj.weight").to(torch.bfloat16)
                mu = f.get_tensor(p + "mlp.up_proj.weight").to(torch.bfloat16)
                writer.add(f"L{l}.mlp_gu.bfp8", pack_bank_paired(mg, mu, FMT_BFP8), FMT_BFP8, 4224, 2816, 2)
                del mg, mu
                md = f.get_tensor(p + "mlp.down_proj.weight").to(torch.bfloat16).contiguous()
                writer.add(f"L{l}.mlp_dn.bfp8", pack_bank_striped(md, FMT_BFP8), FMT_BFP8, md.shape[0], md.shape[1], 1)
                del md

                # 3. Router [128, 2816] BFP8 (1 spb!)
                wr = f.get_tensor(p + "router.proj.weight").to(torch.bfloat16).contiguous()
                writer.add(f"L{l}.router.bfp8", pack_bank_striped(wr, FMT_BFP8), FMT_BFP8, 128, 2816, 1)
                del wr

                # 4. MoE Experts (BFP4!)
                egu = f.get_tensor(p + "experts.gate_up_proj").to(torch.bfloat16).contiguous()
                writer.add(f"L{l}.exp_gu.bfp4", pack_experts_gu(egu), FMT_BFP4, 128 * 1408, 2816, 2)
                del egu
                edn = f.get_tensor(p + "experts.down_proj").to(torch.bfloat16).contiguous()
                writer.add(f"L{l}.exp_dn.bfp4", pack_experts_dn(edn), FMT_BFP4, 128 * 2816, 704, 1)
                del edn

                # 5. All layer norms & scalars packed as one contiguous FP32 blob:
                # [input_ln(2816), post_attn_ln(2816), pre_ff_ln(2816), post_ff_ln1(2816),
                #  pre_ff_ln2(2816), post_ff_ln2(2816), post_ff_ln(2816), router_scale(2816),
                #  q_norm(hd), k_norm(hd), per_expert_scale(128), dec_layer_scalar(1)]
                norms = [
                    f.get_tensor(p + "input_layernorm.weight").float(),
                    f.get_tensor(p + "post_attention_layernorm.weight").float(),
                    f.get_tensor(p + "pre_feedforward_layernorm.weight").float(),
                    f.get_tensor(p + "post_feedforward_layernorm_1.weight").float(),
                    f.get_tensor(p + "pre_feedforward_layernorm_2.weight").float(),
                    f.get_tensor(p + "post_feedforward_layernorm_2.weight").float(),
                    f.get_tensor(p + "post_feedforward_layernorm.weight").float(),
                    f.get_tensor(p + "router.scale").float(),
                    f.get_tensor(p + "self_attn.q_norm.weight").float(),
                    f.get_tensor(p + "self_attn.k_norm.weight").float(),
                    f.get_tensor(p + "router.per_expert_scale").float(),
                    f.get_tensor(p + "layer_scalar").float().reshape(1),
                ]
                norm_cat = torch.cat(norms, dim=0).contiguous().numpy().astype(np.float32)
                writer.add(f"L{l}.norms.f32", norm_cat.tobytes(), FMT_F32, len(norm_cat), 1, 0)
                print(f"  L{l:2d} ({'FA ' if is_fa else 'SWA'}) converted in {time.time()-t_l:.1f}s", flush=True)

            # Final norm, self-conditioning, and encoder layer scalars (shard 11)
            if "model.decoder.norm.weight" in keys:
                fn_w = f.get_tensor("model.decoder.norm.weight").float().contiguous().numpy().astype(np.float32)
                writer.add("final_norm.f32", fn_w.tobytes(), FMT_F32, len(fn_w), 1, 0)
            if "model.decoder.self_conditioning.pre_norm.weight" in keys:
                sc_pn = f.get_tensor("model.decoder.self_conditioning.pre_norm.weight").float().contiguous().numpy().astype(np.float32)
                writer.add("self_cond.norm.f32", sc_pn.tobytes(), FMT_F32, len(sc_pn), 1, 0)
                sc_g = f.get_tensor("model.decoder.self_conditioning.gate_proj.weight").to(torch.bfloat16)
                sc_u = f.get_tensor("model.decoder.self_conditioning.up_proj.weight").to(torch.bfloat16)
                writer.add("self_cond.gu.bfp8", pack_bank_paired(sc_g, sc_u, FMT_BFP8), FMT_BFP8, 4224, 2816, 2)
                sc_d = f.get_tensor("model.decoder.self_conditioning.down_proj.weight").to(torch.bfloat16).contiguous()
                writer.add("self_cond.dn.bfp8", pack_bank_striped(sc_d, FMT_BFP8), FMT_BFP8, 2816, 2112, 1)
                print("  converted self_conditioning + final_norm", flush=True)
            if "model.encoder.language_model.layers.0.layer_scalar" in keys:
                enc_sc = np.array(
                    [f.get_tensor(f"model.encoder.language_model.layers.{l}.layer_scalar").float().item() for l in range(30)],
                    dtype=np.float32,
                )
                writer.add("enc_layer_scalars.f32", enc_sc.tobytes(), FMT_F32, 30, 1, 0)
                print("  converted 30 encoder layer_scalars", flush=True)

        # Delete shard immediately to keep peak disk < 22 GiB!
        shard_path.unlink()

    writer.finalize()
    print(f"\nALL DONE in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
