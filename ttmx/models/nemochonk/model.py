"""Full 72-sublayer NemoChonk-Nano-95B-A7B-Preview text stack on 2x P300c (4 Blackhole chips, 100% STOCK ttnn).

Layout A (text-only):
  - 28 Shortcut MoE layers x 512 MXFP4 routed experts -> BFP8_B (100.0% bit-exact) TP=4: 22.31 GiB/chip
  - 32 GDP + 8 DSA + 4 Dense FFN + 28 shared/router/latent + tok_embeddings + output.weight -> BF16 exact: 2.42 GiB/chip
  - Wide residual streams (3x FP32), GDP recurrent states (32x FP32), DSA KV caches (8x BF16 paged + indexer)
  - Total: ~25 GiB/chip (< 31.0 GiB/chip allocatable)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import ttnn

from nemochonk_ref import WeightStore, parse_sublayer_blocks
from ttmx.blocks.dsa import DSALayerTT, DSAStateTT
from ttmx.blocks.gdp import GDPLayerTT, GDPStateTT
from ttmx.blocks.moe import DenseFFNTT, ShortcutMoETT
from ttmx.blocks.sparse_prefill import SparsePrefillWorkspace
from ttmx.kernels.grouped_experts import PrefillRouteBuffers, warn_if_numpy_moe_meta
from ttmx.models.nemochonk.chunks import CHUNKS
from ttmx.blocks.ops import (
    all_gather_tp,
    col_mapper,
    deallocate_oneshot_ar_pool,
    env_flag,
    exact_rmsnorm,
    init_oneshot_ar_pool,
    make_1d_mcast_cfg,
    make_compute_configs,
    make_sharded_rmsnorm_cfg,
    precompute_read_factors,
    precompute_write_factors,
    rep_mapper,
    sharded_rmsnorm_decode,
    to_norm_weight_fp32,
    to_sharded_rmsnorm_weight,
    to_weight_tile,
    wide_read_tt,
    wide_write_tt,
)


class _WeightOverlayStore:
    """Thin WeightStore wrapper for flagged Q4 GPTQ+GSQ compensated weight overrides."""

    def __init__(self, base: WeightStore, overrides: Dict[str, torch.Tensor]):
        self.base = base
        self.overrides = overrides

    def keys(self):
        return self.base.keys()

    def has(self, name: str) -> bool:
        return (name in self.overrides) or self.base.has(name)

    def get(self, name: str) -> torch.Tensor:
        if name in self.overrides:
            return self.overrides[name]
        return self.base.get(name)


class NemoChonkModelTT:
    def __init__(
        self,
        mesh_device,
        model_dir: Path,
        cache_dir: Optional[str] = "/scratch/nemochonk_tt_cache",
        max_seq_len: int = 8192,
        session=None,
        use_k1: bool = False,
        k1_cache_dir: Optional[str] = None,
        bfp8_classes: Optional[set] = None,
        rep_shared_bfp8: bool = False,
        q4_weights_path: Optional[str] = None,
        moe_device_topk: Optional[bool] = None,
    ):
        self.md = mesh_device
        self._session = session
        self._sparse_prefill: Optional[SparsePrefillWorkspace] = None
        init_oneshot_ar_pool(mesh_device)
        self.model_dir = Path(model_dir)
        self.cache_dir = cache_dir
        self.use_k1 = use_k1
        self.k1_cache_dir = k1_cache_dir
        self.bfp8_classes = set(bfp8_classes) if bfp8_classes else set()
        self.rep_shared_bfp8 = bool(rep_shared_bfp8)
        if moe_device_topk is None:
            moe_device_topk = env_flag("TTMX_MOE_DEVICE_TOPK")
        self.moe_device_topk = bool(moe_device_topk) and use_k1
        self.q4_weights_path = q4_weights_path
        self.max_seq_len = max_seq_len
        self.params = json.loads((self.model_dir / "params.json").read_text())
        base_store = WeightStore(model_dir=self.model_dir)
        if q4_weights_path:
            qdata = torch.load(q4_weights_path, map_location="cpu", weights_only=False)
            overrides = qdata["weights"] if isinstance(qdata, dict) and "weights" in qdata else qdata
            self.store = _WeightOverlayStore(base_store, overrides)
            print(f"Applied {len(overrides)} Q4 GPTQ+GSQ weight overrides from {q4_weights_path}", flush=True)
        else:
            self.store = base_store
        self.cfgs = make_compute_configs(mesh_device)
        self.norm_eps = self.params["norm_eps"]
        self.max_forget = self.params["residual"]["wide_residual"]["retention"]["max_forget"]
        self.blocks = parse_sublayer_blocks(self.params["hybrid_layer_pattern"])

        t0 = time.perf_counter()
        print(f"Loading NemoChonk-Nano-95B text stack (72 sublayers, {len(self.blocks)} blocks, cache={cache_dir})...", flush=True)

        # 1. Embedding & LM Head & Final Readout/Norm
        emb_w = self.store.get("tok_embeddings.weight")
        self.emb_w = ttnn.from_torch(
            emb_w,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=col_mapper(mesh_device),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.readout_facs = precompute_read_factors(self.store.get("wide_residual_readout.read_logit"))
        self.final_norm_w = to_norm_weight_fp32(mesh_device, self.store.get("norm.weight"))
        dt_lm = ttnn.bfloat8_b if "lm_head" in self.bfp8_classes else ttnn.bfloat16
        lm_cache = f"{cache_dir}/lm_head_bfp8" if (cache_dir and dt_lm == ttnn.bfloat8_b) else (f"{cache_dir}/lm_head" if cache_dir else None)
        self.lm_head_w = to_weight_tile(
            mesh_device,
            None,
            shard="col",
            dtype=dt_lm,
            cache_file_name=lm_cache,
            loader_fn=lambda: self.store.get("output.weight"),
        )
        self.pc_lm_head = make_1d_mcast_cfg(3072, 65536, in0_block_w=4 if dt_lm == ttnn.bfloat8_b else 2)

        # 2. Sublayer modules + wide-residual factors + pre-norms
        self.mixers: Dict[int, object] = {}
        self.ffns: Dict[int, object] = {}
        self.attn_read_facs: Dict[int, List[float]] = {}
        self.attn_write_facs: Dict[int, Tuple[List[float], List[float]]] = {}
        self.attn_norm_w: Dict[int, object] = {}
        self.sc_read_facs: Dict[int, List[float]] = {}
        self.sc_norm_w: Dict[int, object] = {}
        self.ffn_read_facs: Dict[int, List[float]] = {}
        self.ffn_write_facs: Dict[int, Tuple[List[float], List[float]]] = {}
        self.ffn_norm_w: Dict[int, object] = {}

        warn_if_numpy_moe_meta()
        self.moe_route_buffers: Optional[PrefillRouteBuffers] = None
        if self.moe_device_topk:
            moe = self.params["moe"]
            self.moe_route_buffers = PrefillRouteBuffers(mesh_device, moe["num_experts"], moe["num_experts_per_tok"], chunk_sizes=CHUNKS.sizes)
        moe_loaded = 0
        for b_idx, blk in enumerate(self.blocks):
            if session is not None:
                session.check_health(f"load_block_{b_idx}")
            mi = blk.mixer_idx
            self.attn_read_facs[mi] = precompute_read_factors(
                self.store.get(f"layers.{mi}.attention_connection.reader.read_logit")
            )
            self.attn_write_facs[mi] = precompute_write_factors(
                self.store.get(f"layers.{mi}.attention_connection.writer.write_logit"),
                self.store.get(f"layers.{mi}.attention_connection.writer.discount.retention_logit"),
                max_forget=self.max_forget,
            )
            self.attn_norm_w[mi] = to_norm_weight_fp32(mesh_device, self.store.get(f"layers.{mi}.attention_norm.weight"))

            if blk.mixer_type == "M":
                self.mixers[mi] = GDPLayerTT(mesh_device, self.store, mi, self.params, self.cfgs, bfp8_classes=self.bfp8_classes)
            else:
                self.mixers[mi] = DSALayerTT(mesh_device, self.store, mi, self.params, self.cfgs, bfp8_classes=self.bfp8_classes)

            if blk.ffn_idx is not None:
                fi = blk.ffn_idx
                self.ffn_read_facs[fi] = precompute_read_factors(
                    self.store.get(f"layers.{fi}.ffn_connection.reader.read_logit")
                )
                self.ffn_write_facs[fi] = precompute_write_factors(
                    self.store.get(f"layers.{fi}.ffn_connection.writer.write_logit"),
                    self.store.get(f"layers.{fi}.ffn_connection.writer.discount.retention_logit"),
                    max_forget=self.max_forget,
                )
                self.ffn_norm_w[fi] = to_norm_weight_fp32(mesh_device, self.store.get(f"layers.{fi}.ffn_norm.weight"))

                if blk.ffn_type == "-":
                    self.ffns[fi] = DenseFFNTT(mesh_device, self.store, fi, self.params, self.cfgs, bfp8_classes=self.bfp8_classes)
                else:
                    self.sc_read_facs[fi] = precompute_read_factors(
                        self.store.get(f"layers.{fi}.shortcut_moe_reader.read_logit")
                    )
                    self.sc_norm_w[fi] = to_norm_weight_fp32(
                        mesh_device, self.store.get(f"layers.{fi}.shortcut_moe_pre_norm.weight")
                    )
                    t_m0 = time.perf_counter()
                    self.ffns[fi] = ShortcutMoETT(
                        mesh_device, self.store, fi, self.params, self.cfgs,
                        cache_dir=cache_dir, use_k1=use_k1, k1_cache_dir=k1_cache_dir,
                        bfp8_classes=self.bfp8_classes, rep_shared_bfp8=self.rep_shared_bfp8,
                        route_buffers=self.moe_route_buffers,
                    )
                    moe_loaded += 1
                    if moe_loaded % 4 == 0 or moe_loaded == 1 or moe_loaded == 28:
                        print(
                            f"  loaded MoE {moe_loaded}/28 (layer {fi}, {time.perf_counter()-t_m0:.1f}s, "
                            f"total {time.perf_counter()-t0:.1f}s)",
                            flush=True,
                        )

        self.load_s = round(time.perf_counter() - t0, 2)
        print(f"NemoChonkModelTT loaded in {self.load_s}s.", flush=True)

    def sparse_prefill_workspace(self) -> SparsePrefillWorkspace:
        """The buffers of sparse prefill, allocated on the first call. A server calls this before it captures traces."""
        if self._sparse_prefill is None:
            if self._session is not None:
                self._session.assert_no_active_trace("sparse_prefill_workspace")
            self._sparse_prefill = SparsePrefillWorkspace(self.md)
        return self._sparse_prefill

    def init_states(self, max_seq_len: Optional[int] = None) -> Dict[int, object]:
        ms = max_seq_len or self.max_seq_len
        states = {}
        for blk in self.blocks:
            mi = blk.mixer_idx
            if blk.mixer_type == "M":
                states[mi] = self.mixers[mi].init_state()
            else:
                states[mi] = self.mixers[mi].init_state(max_seq_len=ms, block_size=64)
        return states

    def free_states(self, states: Dict[int, object]):
        for st in states.values():
            st.deallocate()

    def forward_token(
        self,
        token_id: int,
        states: Dict[int, object],
        compute_logits: bool = True,
        record_routing: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Dict[int, List[int]]]:
        """Forward a single token through all 72 sublayers. Returns (FP32 logits [262144] or None, routing_dict)."""
        rep = rep_mapper(self.md)
        routing: Dict[int, List[int]] = {}

        ids_tt = ttnn.from_torch(
            torch.tensor([[token_id]], dtype=torch.int32),
            device=self.md,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=rep,
        )
        emb_sh = ttnn.embedding(ids_tt, self.emb_w, layout=ttnn.TILE_LAYOUT)
        ids_tt.deallocate(True)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, 1, 768))
        emb_sh.deallocate(True)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32)
        emb_bf16.deallocate(True)
        streams = [emb_fp32, ttnn.clone(emb_fp32), ttnn.clone(emb_fp32)]

        norm_cfg = self.cfgs["hifi4_fp32"]
        for blk in self.blocks:
            mi = blk.mixer_idx
            a_read = wide_read_tt(streams, self.attn_read_facs[mi])
            attn_in = exact_rmsnorm(a_read, self.attn_norm_w[mi], self.norm_eps, out_dtype=ttnn.bfloat16)
            a_read.deallocate(True)

            shortcut_in = None
            if blk.ffn_type == "E":
                fi = blk.ffn_idx
                sc_read = wide_read_tt(streams, self.sc_read_facs[fi])
                shortcut_in = exact_rmsnorm(sc_read, self.sc_norm_w[fi], self.norm_eps, out_dtype=ttnn.bfloat16)
                sc_read.deallocate(True)

            if blk.mixer_type == "M":
                mixer_out = self.mixers[mi].forward_step(attn_in, states[mi])
            else:
                mixer_out = self.mixers[mi].forward_decode_step(attn_in, states[mi])
            attn_in.deallocate(True)

            ws, rets = self.attn_write_facs[mi]
            streams = wide_write_tt(streams, mixer_out, ws, rets)
            mixer_out.deallocate(True)

            if blk.ffn_idx is not None:
                fi = blk.ffn_idx
                f_read = wide_read_tt(streams, self.ffn_read_facs[fi])
                ffn_in = exact_rmsnorm(f_read, self.ffn_norm_w[fi], self.norm_eps, out_dtype=ttnn.bfloat16)
                f_read.deallocate(True)
                if blk.ffn_type == "-":
                    ffn_out = self.ffns[fi].forward(ffn_in)
                else:
                    if record_routing:
                        ffn_out, dbg = self.ffns[fi].forward_step(ffn_in, shortcut_in, return_debug=True)
                        routing[fi] = dbg["topk_ids"]
                    else:
                        ffn_out = self.ffns[fi].forward_step(ffn_in, shortcut_in)
                    shortcut_in.deallocate(True)
                ffn_in.deallocate(True)
                ws_f, rets_f = self.ffn_write_facs[fi]
                streams = wide_write_tt(streams, ffn_out, ws_f, rets_f)
                ffn_out.deallocate(True)

        logits = None
        if compute_logits:
            h_read = wide_read_tt(streams, self.readout_facs)
            for s in streams:
                s.deallocate(True)
            streams = []
            h_norm = exact_rmsnorm(h_read, self.final_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16)
            h_read.deallocate(True)
            logits_sh = ttnn.linear(
                h_norm, self.lm_head_w, dtype=ttnn.float32, program_config=self.pc_lm_head, compute_kernel_config=norm_cfg
            )
            h_norm.deallocate(True)
            shards = [ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(logits_sh)]
            logits_sh.deallocate(True)
            logits = torch.cat(shards, dim=-1)

        for s in streams:
            s.deallocate(True)
        return logits, routing

    def deallocate(self):
        self.emb_w.deallocate(True)
        self.final_norm_w.deallocate(True)
        self.lm_head_w.deallocate(True)
        for m in self.mixers.values():
            m.deallocate()
        for f in self.ffns.values():
            f.deallocate()
        for d in (self.attn_norm_w, self.sc_norm_w, self.ffn_norm_w):
            for t in d.values():
                t.deallocate(True)
        if self.moe_route_buffers is not None:
            self.moe_route_buffers.deallocate()
        deallocate_oneshot_ar_pool(self.md)
