"""N2.2: One GDP Recurrent Layer (layers.0) + Mandatory 4,096-Token K10 Drift Gate (4 chips, STOCK ttnn).

Tests:
  1. Sub-op bisection on real layers.0 weights at T=16 vs nemochonk_ref.py (UNVALIDATED).
  2. K10 long-decode drift gate: 4,096 sequential tokens on real layers.0 weights, checking output y
     and FP32 recurrent state S at depths 16, 256, 1024, 2048, 4096 against nemochonk_ref.py.
Internal deadline: 240s.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_ref import LayerState, NemoChonkRef, WeightStore, rms_norm, wide_read
from nemochonk_tt.gdp import GDPLayerTT
from nemochonk_tt.ops import compare_tensors, make_compute_configs, rep_mapper


def main():
    model_dir = Path("/models/NemoChonk-Nano-95B-A7B-Preview")
    params = json.loads((model_dir / "params.json").read_text())
    store = WeightStore(model_dir=model_dir)
    ref = NemoChonkRef(params, store)

    T_LONG = 4096
    checkpoints = [16, 256, 1024, 2048, 4096]

    # Build 4,096 realistic layer-0 inputs from real token embeddings + real wide_read + attention_norm
    torch.manual_seed(1234)
    tok_ids = torch.randint(100, 100000, (T_LONG,), dtype=torch.long)
    emb = store.get("tok_embeddings.weight")[tok_ids].float()  # [4096, 3072]
    streams0 = emb.unsqueeze(1).repeat(1, 3, 1)
    x_in_all = rms_norm(
        wide_read(streams0, store.get("layers.0.attention_connection.reader.read_logit")),
        store.get("layers.0.attention_norm.weight"),
        params["norm_eps"],
    )  # [4096, 3072] FP32
    x_in_bf16 = x_in_all.to(torch.bfloat16)

    # Run CPU reference (UNVALIDATED) in chunks matching checkpoints so we capture exact state S at every depth
    t_cpu0 = time.perf_counter()
    st_ref = LayerState()
    ref_y_chunks = []
    ref_S_at = {}
    prev_cp = 0
    for cp in checkpoints:
        y_chunk = ref._gdp_forward(0, x_in_bf16[prev_cp:cp].float(), st_ref)
        ref_y_chunks.append(y_chunk)
        ref_S_at[cp] = st_ref.ssm_state.clone()  # [24, 128, 64]
        prev_cp = cp
    ref_y_all = torch.cat(ref_y_chunks, dim=0)  # [4096, 3072]
    cpu_s = round(time.perf_counter() - t_cpu0, 2)
    print(f"CPU ref layers.0 (T={T_LONG}) done in {cpu_s}s", flush=True)

    results = {
        "component": "N2.2_gdp_layer0_k10_4096",
        "reference_status": "UNVALIDATED",
        "T_long": T_LONG,
        "cpu_ref_s": cpu_s,
        "checkpoints": {},
    }

    t0 = time.perf_counter()
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=32 * 1024 * 1024,
        deadline_s=240,
    ) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        cfgs = make_compute_configs(md)

        gdp_tt = GDPLayerTT(md, store, 0, params, cfgs)
        st_tt = gdp_tt.init_state()

        t_loop0 = time.perf_counter()
        tt_ys = []
        for t in range(T_LONG):
            if t % 256 == 0:
                sess.check_health(f"gdp_step_{t}")
            x_t = ttnn.from_torch(
                x_in_bf16[t : t + 1].reshape(1, 1, 1, 3072),
                device=md,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=rep,
            )
            y_t = gdp_tt.forward_step(x_t, st_tt)
            x_t.deallocate(True)

            step_num = t + 1
            if step_num <= 16 or step_num in checkpoints or (step_num > T_LONG - 16):
                y_got = ttnn.to_torch(ttnn.get_device_tensors(y_t)[0])[0, 0, 0, :].float()
                tt_ys.append((t, y_got))
            y_t.deallocate(True)

            if step_num in checkpoints:
                # Read back full state S across all 4 chips ([4, 6, 128, 64] -> [24, 128, 64])
                S_shards = [ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st_tt.S)]
                S_got = torch.cat(S_shards, dim=0)
                s_cmp = compare_tensors(S_got, ref_S_at[step_num])
                y_cmp = compare_tensors(tt_ys[-1][1], ref_y_all[t])
                dt = time.perf_counter() - t_loop0
                results["checkpoints"][str(step_num)] = {
                    "y_step": y_cmp,
                    "state_S": s_cmp,
                    "elapsed_s": round(dt, 2),
                    "ms_per_step": round(dt * 1000.0 / step_num, 2),
                }
                print(
                    f"  [step {step_num:4d}] y_pcc={y_cmp['pcc']:.7f} y_max={y_cmp['max_abs']:.5f} "
                    f"| S_pcc={s_cmp['pcc']:.7f} S_max={s_cmp['max_abs']:.5f} S_rms_ratio={s_cmp['rms_ratio']:.6f} "
                    f"({dt:.1f}s, {dt*1000/step_num:.2f} ms/step)",
                    flush=True,
                )

        # Also compute aggregate metrics over first 16 tokens and last 16 tokens
        first16_got = torch.stack([y for idx, y in tt_ys if idx < 16], dim=0)
        last16_got = torch.stack([y for idx, y in tt_ys if idx >= T_LONG - 16], dim=0)
        results["first_16_y"] = compare_tensors(first16_got, ref_y_all[:16])
        results["last_16_y"] = compare_tensors(last16_got, ref_y_all[-16:])
        print("  first_16_y:", results["first_16_y"], flush=True)
        print("  last_16_y :", results["last_16_y"], flush=True)

        st_tt.deallocate()
        gdp_tt.deallocate()

    results["total_device_s"] = round(time.perf_counter() - t0, 2)
    out_path = Path("/workspace/nemochonk/raw/n2_2_gdp_k10.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"N2.2 DONE in {results['total_device_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
