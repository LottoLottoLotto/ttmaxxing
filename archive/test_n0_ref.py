"""N0 CPU Unit Tests (tiny random config) + Real-Weight Behavioural Smoke Test for nemochonk_ref.py."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

from nemochonk_ref import (
    NemoChonkRef,
    WeightStore,
    audit_checkpoint_keys,
    clamped_relu2,
    parse_sublayer_blocks,
    sigmoid_bias_topk,
)

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")


def build_tiny_model():
    """Tiny 4-sublayer config: 'M-*E' (1 GDP + 1 dense FFN + 1 DSA + 1 Shortcut MoE)."""
    torch.manual_seed(42)
    D = 32
    params = {
        "dim": D,
        "n_layers": 4,
        "head_dim": 16,
        "hidden_dim": 64,
        "n_heads": 2,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 64,
        "hybrid_layer_pattern": "M-*E",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8, "v_head_dim": 8, "conv_kernel_size": 4, "num_householder": 3},
        "dsa": {"topk": 4, "n_heads": 2, "head_dim": 8, "norm_eps": 1e-6},
        "moe": {"num_experts": 6, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 16, "expert_latent_dim": 8, "num_shared_experts": 1},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    }
    t = {}
    def rn(*s): return torch.randn(*s, dtype=torch.float32) * 0.1
    t["tok_embeddings.weight"] = rn(64, D)
    t["wide_residual_readout.read_logit"] = rn(3)
    t["norm.weight"] = torch.ones(D)
    t["output.weight"] = rn(64, D)
    # Layer 0: GDP (M)
    t["layers.0.attention_connection.reader.read_logit"] = rn(3)
    t["layers.0.attention_connection.writer.write_logit"] = rn(3)
    t["layers.0.attention_connection.writer.discount.retention_logit"] = rn(3)
    t["layers.0.attention_norm.weight"] = torch.ones(D)
    t["layers.0.attention.wq.weight"] = rn(16, D)
    t["layers.0.attention.wk.weight"] = rn(48, D)
    t["layers.0.attention.wv.weight"] = rn(48, D)
    t["layers.0.attention.wo_gate.weight"] = rn(16, D)
    t["layers.0.attention.w_decay.weight"] = rn(2, D)
    t["layers.0.attention.w_beta.weight"] = rn(6, D)
    t["layers.0.attention.q_conv1d.weight"] = rn(16, 4)
    t["layers.0.attention.k_conv1d.weight"] = rn(48, 4)
    t["layers.0.attention.v_conv1d.weight"] = rn(48, 4)
    t["layers.0.attention.decay.A_log"] = rn(2)
    t["layers.0.attention.decay.dt_bias"] = rn(2)
    t["layers.0.attention.o_norm.weight"] = torch.ones(16)
    t["layers.0.attention.wo.weight"] = rn(D, 16)
    # Layer 1: Dense FFN (-)
    t["layers.1.ffn_connection.reader.read_logit"] = rn(3)
    t["layers.1.ffn_connection.writer.write_logit"] = rn(3)
    t["layers.1.ffn_connection.writer.discount.retention_logit"] = rn(3)
    t["layers.1.ffn_norm.weight"] = torch.ones(D)
    t["layers.1.ffn.ffn.w1.weight"] = rn(64, D)
    t["layers.1.ffn.ffn.w2.weight"] = rn(D, 64)
    # Layer 2: DSA (*)
    t["layers.2.attention_connection.reader.read_logit"] = rn(3)
    t["layers.2.attention_connection.writer.write_logit"] = rn(3)
    t["layers.2.attention_connection.writer.discount.retention_logit"] = rn(3)
    t["layers.2.attention_norm.weight"] = torch.ones(D)
    t["layers.2.attention.wq.weight"] = rn(32, D)
    t["layers.2.attention.wk.weight"] = rn(16, D)
    t["layers.2.attention.wv.weight"] = rn(16, D)
    t["layers.2.attention.wo.weight"] = rn(D, 32)
    t["layers.2.attention.indexer.wk.weight"] = rn(8, D)
    t["layers.2.attention.indexer.k_norm.weight"] = torch.ones(8)
    t["layers.2.attention.indexer.k_norm.bias"] = torch.zeros(8)
    t["layers.2.attention.indexer.q_input_norm.weight"] = torch.ones(D)
    t["layers.2.attention.indexer.q_input_norm.bias"] = torch.zeros(D)
    t["layers.2.attention.indexer.wq_b.weight"] = rn(16, D)
    t["layers.2.attention.indexer.weights_proj.weight"] = rn(2, D)
    # Layer 2: Shortcut MoE (E) shares index 2 with DSA (*)
    t["layers.2.shortcut_moe_reader.read_logit"] = rn(3)
    t["layers.2.shortcut_moe_pre_norm.weight"] = torch.ones(D)
    t["layers.2.ffn_connection.reader.read_logit"] = rn(3)
    t["layers.2.ffn_connection.writer.write_logit"] = rn(3)
    t["layers.2.ffn_connection.writer.discount.retention_logit"] = rn(3)
    t["layers.2.ffn_norm.weight"] = torch.ones(D)
    t["layers.2.shared_experts.w1.weight"] = rn(16, D)
    t["layers.2.shared_experts.w2.weight"] = rn(D, 16)
    t["layers.2.gate.weight"] = rn(6, D)
    t["layers.2.router_biases"] = rn(6)
    t["layers.2.routed_expert_down_proj.weight"] = rn(8, D)
    t["layers.2.routed_expert_norm.weight"] = torch.ones(8)
    t["layers.2.routed_expert_up_proj.weight"] = rn(D, 8)
    for e in range(6):
        t[f"layers.2.experts.{e}.w1.weight"] = rn(16, 8)
        t[f"layers.2.experts.{e}.w2.weight"] = rn(8, 16)
    return NemoChonkRef(params, WeightStore(tensors=t))


def run_unit_tests():
    print("=== Running N0 Tiny Unit Tests ===")
    m = build_tiny_model()
    ids = [1, 5, 12, 7, 3, 19, 2, 8]
    # 1. Prefill vs token-by-token sequential decode consistency (covers GDP + conv1d + DSA topk + wide_residual + shortcut_moe!)
    lg_pf, _ = m.forward(ids)
    st = m.init_states()
    for tok in ids:
        lg_dec, st = m.forward([tok], st)
    diff = float((lg_pf - lg_dec).abs().max().item())
    print(f"  [1] Prefill vs sequential decode (T=8 > topk=4): max_abs={diff:.2e}")
    assert diff < 1e-5, f"Prefill vs decode diverged: {diff}"

    # 2. Causality: mutating token 7 does not affect logits at position 5
    lg_a, _ = m.forward(ids[:6])
    ids_mut = ids[:6] + [40, 41]
    st_b = m.init_states()
    lg_b, _ = m.forward(ids_mut[:6], st_b)
    cdiff = float((lg_a - lg_b).abs().max().item())
    print(f"  [2] Causality check: max_abs={cdiff:.2e}")
    assert cdiff == 0.0

    # 3. Clamped ReLU^2 bounds
    x = torch.tensor([-1000.0, 0.0, 1000.0])
    y = clamped_relu2(x, 16.0)
    assert y[0] == 0.0 and y[1] == 0.0 and abs(float(y[2]) - 256.0) < 1e-4
    print(f"  [3] clamped_relu2 bounds: {y.tolist()} OK")

    # 4. Tekken v15 tokenizer round-trip on real tekken.json
    tok = Tekkenizer.from_file(str(MODEL_DIR / "tekken.json"))
    sample = "What is the capital of France?"
    enc = tok.encode(sample, bos=True, eos=False)
    dec = tok.decode(enc)
    print(f"  [4] Tekken v15 round-trip: {len(enc)} tokens -> {dec!r}")
    assert sample in dec
    print("=== ALL TINY UNIT TESTS PASSED ===\n")


def run_real_smoke(n_gen: int = 16):
    print("=== Running N0 Real-Weight CPU Smoke Test (UNVALIDATED standalone ref) ===", flush=True)
    params = json.loads((MODEL_DIR / "params.json").read_text())
    tok = Tekkenizer.from_file(str(MODEL_DIR / "tekken.json"))
    # Simple Mistral [INST] prompt
    prompt_text = "What is the capital of France? Answer in one short sentence."
    prompt_ids = [1, 3] + tok.encode(prompt_text, bos=False, eos=False) + [4]  # <s> [INST] ... [/INST]
    print(f"  Prompt ({len(prompt_ids)} toks): {prompt_ids}", flush=True)

    store = WeightStore(model_dir=MODEL_DIR)
    ref = NemoChonkRef(params, store)

    t0 = time.perf_counter()
    lg, states = ref.forward(prompt_ids)
    pf_s = time.perf_counter() - t0
    top10_v, top10_i = torch.topk(lg, 10)
    tok0 = int(top10_i[0].item())
    gen = [tok0]
    print(f"  Prefill ({len(prompt_ids)} toks) in {pf_s:.1f}s | tok0={tok0} ({tok.decode([tok0])!r}) top5={top10_i[:5].tolist()}", flush=True)

    t1 = time.perf_counter()
    cur = tok0
    for step in range(n_gen - 1):
        if cur == 2:  # </s>
            break
        lg_s, states = ref.forward([cur], states)
        cur = int(torch.argmax(lg_s).item())
        gen.append(cur)
        print(f"    step {step+1:2d}: tok={cur:6d} ({tok.decode([cur])!r})", flush=True)
    dec_s = time.perf_counter() - t1
    out_text = tok.decode(gen)
    print(f"  Generated ({len(gen)} toks in {dec_s:.1f}s): {out_text!r}", flush=True)

    # Strict key audit
    ka = audit_checkpoint_keys(set(store.keys()), store.accessed)
    print(f"  Key audit: passed={ka['passed']} allowed={ka['allowed_unloaded']} unexpected={ka['unexpected_unloaded'][:10]}", flush=True)

    out = {
        "validation_status": "UNVALIDATED — standalone pure-PyTorch CPU reference; behavioural smoke only until cross-checked against llama.cpp PR #35028 or GPU vLLM",
        "prompt_text": prompt_text,
        "prompt_ids": prompt_ids,
        "prefill_s": round(pf_s, 2),
        "decode_s": round(dec_s, 2),
        "prefill_top10_ids": top10_i.tolist(),
        "prefill_top10_vals": [round(float(x), 4) for x in top10_v.tolist()],
        "generated_ids": gen,
        "generated_text": out_text,
        "key_audit": ka,
    }
    out_path = Path("/home/ttuser/work/nemochonk/raw/n0_cpu_smoke.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-gen", type=int, default=16)
    args = ap.parse_args()
    run_unit_tests()
    if args.smoke:
        run_real_smoke(n_gen=args.n_gen)


if __name__ == "__main__":
    main()
