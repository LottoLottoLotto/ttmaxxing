#!/usr/bin/env python3
"""15-second bisect on Layers 0..4 only (emb + GDP L0 + Dense L1) for the exact L=192 Pass1->Pass2 mismatch!"""
import json, random, sys, time, torch, ttnn
from pathlib import Path
sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import WeightStore
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.gdp import GDPLayerTT
from nemochonk_tt.moe import DenseFFNTT
from nemochonk_tt.ops import all_gather_tp, col_mapper, exact_rmsnorm, make_compute_configs, rep_mapper, to_norm_weight_fp32, wide_read_tt, wide_write_tt

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
params = json.loads((MODEL_DIR / "params.json").read_text())
store = WeightStore(MODEL_DIR)
s6 = json.loads(Path("/home/ttuser/work/scratch/step6a_prompts.json").read_text())
seq_4097 = [int(x) for x in s6["seq_8k"][:4097]]
PREFIX_LENGTHS = list(range(1, 131)) + [191,192,193,255,256,257,511,512,513,1023,1024,1025,2047,2048,2049,4097]

def dump_t(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

with DeviceSession(trace_region_size=32 * 1024 * 1024, deadline_s=180.0) as sess:
    md = sess.mesh_device
    cfgs = make_compute_configs(md)
    rep = rep_mapper(md)
    emb_w = ttnn.from_torch(
        store.get("tok_embeddings.weight").to(torch.bfloat16),
        device=md, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=col_mapper(md), memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    gdp0 = GDPLayerTT(md, store, 0, params, cfgs)
    nw0 = to_norm_weight_fp32(md, store.get("layers.0.attention_norm.weight"))
    ffn1 = DenseFFNTT(md, store, 1, params, cfgs)
    nw1 = to_norm_weight_fp32(md, store.get("layers.1.ffn_norm.weight"))
    nw_768 = to_norm_weight_fp32(md, store.get("layers.5.routed_expert_norm.weight"))
    eps = params["norm_eps"]
    x768_h = torch.randn(1, 1, 2048, 768, dtype=torch.float32) * 0.2

    def run_L(L, capture=False):
        ids_tt = ttnn.from_torch(torch.tensor([seq_4097[:L]], dtype=torch.int32), device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        emb_sh = ttnn.embedding(ids_tt, emb_w, layout=ttnn.TILE_LAYOUT); ids_tt.deallocate(True)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, L, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)

        # Also run ttnn.rms_norm on [1,1,L,768] (like _moe_chunk_prefill) and [1,1,L,3072] (like prefill.py:763)
        if L >= 64 and (L % 32 == 0):
            an_f = ttnn.rms_norm(emb_fp32, epsilon=eps, weight=nw0, compute_kernel_config=cfgs["hifi4_fp32"])
            a_in = ttnn.typecast(an_f, ttnn.bfloat16); an_f.deallocate(True)
        else:
            a_in = exact_rmsnorm(emb_fp32, nw0, eps, out_dtype=ttnn.bfloat16)
        x768 = ttnn.from_torch(x768_h[:, :, :L, :].contiguous(), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        rn768 = ttnn.rms_norm(x768, epsilon=eps, weight=nw_768, compute_kernel_config=cfgs["hifi4_fp32"])
        x768.deallocate(True); rn768.deallocate(True)

        st = gdp0.init_state()
        bufs = {
            "q_c": ttnn.from_torch(torch.zeros((1, 6, L, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
            "k_c": ttnn.from_torch(torch.zeros((1, 6, L * 3, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
            "v_c": ttnn.from_torch(torch.zeros((1, 6, L * 3, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
            "k2_out": ttnn.from_torch(torch.zeros((1, 6, L, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        }
        g_out = gdp0.forward_k2_k3_inplace(a_in, st, L, bufs, save_snaps=False)
        a_in.deallocate(True)
        if L >= 64 and (L % 32 == 0):
            fn_f = ttnn.rms_norm(g_out, epsilon=eps, weight=nw1, compute_kernel_config=cfgs["hifi4_fp32"])
            f_in = ttnn.typecast(fn_f, ttnn.bfloat16); fn_f.deallocate(True)
        else:
            f_in = exact_rmsnorm(g_out, nw1, eps, out_dtype=ttnn.bfloat16)
        f_out = ffn1.forward(f_in)
        f_in.deallocate(True)

        res = None
        if capture:
            res = {
                "emb": dump_t(emb_fp32)[:, :, :L, :].clone(),
                "gdp0": dump_t(g_out)[:, :, :L, :].clone(),
                "ffn1": dump_t(f_out)[:, :, :L, :].clone(),
            }
        emb_fp32.deallocate(True); g_out.deallocate(True); f_out.deallocate(True)
        for t in bufs.values():
            t.deallocate(True)
        st.deallocate()
        return res

    t0 = time.perf_counter()
    p1_192 = None
    for L in PREFIX_LENGTHS:
        # cap at 2048 so chunking matches prefill_chunked(chunk_size=2048)
        L_run = min(L, 2048)
        r = run_L(L_run, capture=(L == 192))
        if L == 192:
            p1_192 = r
    print(f"Pass 1 done in {time.perf_counter()-t0:.1f}s | entries={md.num_program_cache_entries()}", flush=True)

    rng = random.Random(20261220)
    shuf = list(PREFIX_LENGTHS)
    rng.shuffle(shuf)
    for L in shuf[:32]:
        L_run = min(L, 2048)
        r = run_L(L_run, capture=(L == 192))
        if L == 192:
            for k in ("emb", "gdp0", "ffn1"):
                print(f"  L=192 {k:5s} P1 vs P2 max_abs={(r[k]-p1_192[k]).abs().max().item():.6e}", flush=True)
            break
