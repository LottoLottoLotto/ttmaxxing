#!/usr/bin/env python3
"""15-second bisect: find which sublayer (embed, DSA L3, MoE L5) differs on C=61 or C=107 after C=1..257!"""
import json, sys, torch, ttnn
from pathlib import Path
sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import WeightStore
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.dsa import DSALayerTT
from nemochonk_tt.moe import ShortcutMoETT
from nemochonk_tt.prefill import _dsa_chunk_prefill, _moe_chunk_prefill
from nemochonk_tt.ops import all_gather_tp, col_mapper, exact_rmsnorm, make_compute_configs, rep_mapper, to_norm_weight_fp32

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
params = json.loads((MODEL_DIR / "params.json").read_text())
store = WeightStore(MODEL_DIR)

def dump_t(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

torch.manual_seed(0)
x_h = torch.randn(1, 1, 260, 3072, dtype=torch.bfloat16) * 0.2
sc_h = torch.randn(1, 1, 260, 3072, dtype=torch.bfloat16) * 0.2
ids_260 = list(range(100, 360))

with DeviceSession(trace_region_size=32 * 1024 * 1024, deadline_s=120.0) as sess:
    md = sess.mesh_device
    cfgs = make_compute_configs(md)
    rep = rep_mapper(md)
    emb_w = ttnn.from_torch(
        store.get("tok_embeddings.weight").to(torch.bfloat16),
        device=md, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=col_mapper(md), memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    dsa_idx = min(int(k.split(".")[1]) for k in store.keys() if k.startswith("layers.") and k.endswith(".attention.indexer.wk.weight"))
    dsa = DSALayerTT(md, store, dsa_idx, params, cfgs)
    moe = ShortcutMoETT(md, store, 5, params, cfgs, use_k1=True, k1_cache_dir=K1_CACHE)
    r16, e16 = moe.get_k1_for_rows(16)
    sel_b, rw_b = r16.alloc_outputs()
    h_b, out_b = e16.alloc_buffers()
    k1_bufs = {"sel": sel_b, "rw": rw_b, "h": h_b, "out": out_b}
    nw = to_norm_weight_fp32(md, store.get("layers.5.ffn_norm.weight"))

    def run_all(C):
        ids_tt = ttnn.from_torch(torch.tensor([ids_260[:C]], dtype=torch.int32), device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        emb_sh = ttnn.embedding(ids_tt, emb_w, layout=ttnn.TILE_LAYOUT); ids_tt.deallocate(True)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, C, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        o_emb = dump_t(emb_bf16)[:, :, :C, :].clone()
        emb_bf16.deallocate(True)

        x = ttnn.from_torch(x_h[:, :, :C, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        sc = ttnn.from_torch(sc_h[:, :, :C, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        n_out = exact_rmsnorm(x, nw, params["norm_eps"], out_dtype=ttnn.bfloat16)
        o_norm = dump_t(n_out)[:, :, :C, :].clone(); n_out.deallocate(True)

        st_d = dsa.init_state(max_seq_len=512)
        d_out = _dsa_chunk_prefill(dsa, x, st_d, C, rep, write_paged_kv=False)
        o_dsa = dump_t(d_out)[:, :, :C, :].clone(); d_out.deallocate(True); st_d.deallocate()

        m_out = _moe_chunk_prefill(moe, x, sc, C, rep, k1_prefill_bufs=k1_bufs)
        o_moe = dump_t(m_out)[:, :, :C, :].clone(); m_out.deallocate(True)
        x.deallocate(True); sc.deallocate(True)
        return {"emb": o_emb, "norm": o_norm, "dsa": o_dsa, "moe": o_moe}

    a61 = run_all(61)
    a107 = run_all(107)
    for m_pol in [11, 12, 32, 33, 43, 44, 62, 64, 75, 76, 108, 128, 191, 192, 256]:
        _ = run_all(m_pol)
    b61 = run_all(61)
    b107 = run_all(107)
    for k in ("emb", "norm", "dsa", "moe"):
        print(f"C=61  {k:4s} diff={(a61[k]-b61[k]).abs().max().item():.6e} | C=107 {k:4s} diff={(a107[k]-b107[k]).abs().max().item():.6e}", flush=True)
