"""Statistical accuracy gate (Fable Item 1) + 8,192-token D3-GDP drift gate.

Evaluates pre-D2 (K2 stock), D2 (fused wide+RMSNorm), and D3-GDP (fused conv+L2+rec+decay+gate+o_norm)
against the FP32 CPU reference on p256_inst & p256 (512 positions x 280 picks = 143,360 routing picks/config),
plus 8,192-token full-stack drift gate on traced D3-GDP.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_PT = Path("/home/ttuser/work/scratch/audit_cpu_ref_256.pt")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/stat_gate_d2_d3gdp.json")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def kl_div(ref_lg: torch.Tensor, tt_lg: torch.Tensor) -> float:
    p = torch.softmax(ref_lg.float(), dim=-1)
    return float((p * (torch.log_softmax(ref_lg.float(), dim=-1) - torch.log_softmax(tt_lg.float(), dim=-1))).sum().item())


def main():
    ref_all = torch.load(REF_PT, map_location="cpu", weights_only=False)
    results = {"stage": "Statistical gate (pre-D2 vs D2 vs D3-GDP) + D3-GDP 8,192-tok drift gate"}

    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=660) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR,
            cache_dir=STOCK_CACHE, use_k1=True, k1_cache_dir=K1_CACHE,
            session=sess,
        )
        r = NemoChonkK1MegaRunner(m, sess, max_seq_len=8192, capture_now=False)

        configs = [
            ("pre_D2_K2", False, False),
            ("D2_K2", True, False),
            ("D3_GDP", True, True),
        ]
        for cfg_name, use_d2, use_d3 in configs:
            r.use_k2 = True
            r.use_d2 = use_d2
            r.use_d3_gdp = use_d3
            cfg_res = {}
            tot_ov, tot_picks = 0, 0
            for pname in ("p256_inst", "p256"):
                rd = ref_all[pname]
                toks = [int(x) for x in rd["token_ids"]]
                ref_lg = rd["logits"].float().reshape(-1)
                ref_rt_all = rd["routing_all"]

                r.reset_states()
                t0 = time.perf_counter()
                ov_all, picks_all = 0, 0
                last_lg, last_rt = None, None
                for pos, tid in enumerate(toks):
                    is_last = (pos == len(toks) - 1)
                    _, lg, rmap = r.step(tid, pos, return_logits=is_last, record_routing=True)
                    for fi, ids in rmap.items():
                        r_layer = ref_rt_all[fi]
                        ref_set = set(r_layer[pos].tolist() if isinstance(r_layer, torch.Tensor) else r_layer[pos])
                        ov_all += len(set(ids) & ref_set)
                        picks_all += 10
                    if is_last:
                        last_lg = lg.float().reshape(-1)
                        last_rt = rmap
                dt = time.perf_counter() - t0

                last_ov = 0
                for fi, ids in last_rt.items():
                    r_layer = ref_rt_all[fi]
                    ref_set = set(r_layer[-1].tolist() if isinstance(r_layer, torch.Tensor) else r_layer[-1])
                    last_ov += len(set(ids) & ref_set)

                tot_ov += ov_all
                tot_picks += picks_all
                pr = {
                    "rt_all256_pct": round(100.0 * ov_all / picks_all, 3),
                    "rt_last": f"{last_ov}/280",
                    "last_pcc": round(pcc(last_lg, ref_lg), 7),
                    "last_kl": round(kl_div(ref_lg, last_lg), 6),
                    "last_top1_match": bool(int(last_lg.argmax().item()) == int(ref_lg.argmax().item())),
                    "elapsed_s": round(dt, 1),
                }
                cfg_res[pname] = pr
                print(
                    f"[{cfg_name:10s} {pname:9s}] rt_all256={pr['rt_all256_pct']:.3f}% "
                    f"rt_last={pr['rt_last']} PCC={pr['last_pcc']:.6f} KL={pr['last_kl']:.5f} top1={pr['last_top1_match']}",
                    flush=True,
                )
            cfg_res["agg_rt_pct"] = round(100.0 * tot_ov / tot_picks, 3)
            results[cfg_name] = cfg_res
            print(f"[{cfg_name:10s} AGGREGATE] rt_512pos={cfg_res['agg_rt_pct']:.3f}% ({tot_ov}/{tot_picks})", flush=True)

        # Now capture mega-trace for D3-GDP and run 8,192-token drift gate!
        r.use_k2 = True
        r.use_d2 = True
        r.use_d3_gdp = True
        r.capture_mega_trace()
        r.reset_states()
        toks_256 = [int(x) for x in ref_all["p256_inst"]["token_ids"]]
        t0 = time.perf_counter()
        checkpoints = []
        for pos in range(8192):
            tid = toks_256[pos % len(toks_256)]
            r.step(tid, pos, return_logits=False, record_routing=False)
            if (pos + 1) in (512, 2048, 4096, 8192):
                ttnn.synchronize_device(md)
                norms = []
                has_nan, has_inf = False, False
                for mi in [blk.mixer_idx for blk in m.blocks if blk.mixer_type == "M"]:
                    s_t = torch.cat([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(r.states[mi].S)], dim=1)
                    if torch.isnan(s_t).any(): has_nan = True
                    if torch.isinf(s_t).any(): has_inf = True
                    norms.append(float(s_t.norm().item()))
                norms.sort()
                cp = {
                    "pos": pos + 1,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "ms_tok": round((time.perf_counter() - t0) * 1000.0 / (pos + 1), 2),
                    "S_norm_med": round(norms[len(norms) // 2], 3),
                    "S_norm_max": round(norms[-1], 3),
                    "nan": has_nan,
                    "inf": has_inf,
                }
                checkpoints.append(cp)
                print(f"[D3-GDP 8K drift @{pos+1}] {cp['ms_tok']} ms/tok S_med={cp['S_norm_med']} S_max={cp['S_norm_max']} nan={has_nan} inf={has_inf}", flush=True)
                assert not has_nan and not has_inf and cp["S_norm_max"] < 1000.0
        results["d3_gdp_8k_drift"] = {"checkpoints": checkpoints, "passed": True}
        r.close()

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
