#!/usr/bin/env python3
"""
Universal 4-metric LLM quantization quality evaluator for P150a bare-metal & HF models.

Metrics (clean-room implementation of bounded decision-geometry evaluation):
  1. TV (Total Variation, 0-100%): 0.5 * sum(|p - q|), mean %, geometric TV_x, Answer Nats, StayProb %
  2. CVaR 1% & 10%: mean TV on the worst 1% / 10% of continuation positions ("tail rot" detector)
  3. LDD (Logit Distance Delta): ||h_hat - h||_2 / rho, exact over full vocab via triangle-inequality pruning
     (LDD < 1 mathematically guarantees zero greedy token flips under the reference LM head)
  4. Confident Flips (margin >= 1 nat) & Preserved Continuations (% of full answers with 0 confident flips)

Backends supported for BOTH reference (--ref-backend) and candidates (--eval-backend):
  - q4  : Qwen4-35B-A3B bare-metal (.q4q via libqwen4_regen.so)
  - ink : Inkling-2-Mini bare-metal (.inkq via libinkling2_regen.so)
  - hf  : Any HuggingFace PyTorch BF16 model (true BF16 reference or simulated quant)

Reference caching:
  --save-ref ref.pt  : generate reference once and save to disk
  --load-ref ref.pt  : reuse cached reference across unlimited quant sweeps (no ref model loaded!)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_PROMPTS = [
    "Explain how a hash table resolves collisions using open addressing vs chaining in 4 concise sentences.",
    "Write a Python function to merge overlapping intervals and return them sorted. Include edge cases.",
    "Solve step by step: A train travels 180 km at 60 km/h and returns at 90 km/h. What is its average speed?",
    "Extract the person, company, role, and year as valid JSON only: 'In 2024, Elena Rostova joined Orbital Labs as Principal Firmware Architect.'",
    "Write a SQL query to find the top 3 customers by total spend in 2025 from tables orders(id, customer_id, amount, created_at) and customers(id, name).",
    "Write a short C++20 function that computes the popcount of a uint64_t without using std::popcount.",
    "Write a Rust function that reverses words in a string while preserving single spaces.",
    "Write a bash one-liner to find the 5 largest files under /var/log sorted by human-readable size.",
    "Summarize the difference between TCP and UDP for a junior systems engineer in 3 bullet points.",
    "If all bloops are razzies and some razzies are lazzies, can we conclude some bloops are lazzies? Explain briefly.",
    "Write a JavaScript async function with exponential backoff retry (max 3 attempts).",
    "List 5 common causes of memory leaks in long-running Python services and how to detect them.",
    "Explica en tres puntos breves cómo funciona la fotosíntesis en las plantas.",
    "Escribe una función en Python que determine si un número entero es primo.",
    "Explique brièvement la différence entre la mémoire vive (RAM) et le stockage SSD.",
    "Résous étape par étape : si 3x + 7 = 28, quelle est la valeur de x ?",
    "Erkläre in drei kurzen Sätzen, warum der Himmel tagsüber blau erscheint.",
    "Schreibe eine kurze Zusammenfassung der Vorteile von erneuerbaren Energien.",
    "Spiega in modo semplice che cos'è un algoritmo di ordinamento come il quicksort.",
    "Explique em três tópicos como funciona a criptografia de chave pública.",
    "量子コンピュータと従来のコンピュータの主な違いを3つのポイントで簡潔に説明してください。",
    "フィボナッチ数列のn番目の項を計算するPython関数を書いてください。",
    "请用三个要点简要说明HTTP和HTTPS之间的主要区别。",
    "请分步计算：一个长方形的长是14厘米，宽是9厘米，它的周长和面积各是多少？",
    "데이터베이스에서 인덱스가 검색 속도를 높이는 원리를 간단히 설명해 주세요.",
    "Объясни в трёх коротких пунктах, зачем нужна кэш-память процессора.",
    "اشرح بإيجاز في ثلاث نقاط كيف تعمل الشبكات العصبية الاصطناعية.",
    "मशीन लर्निंग और डीप लर्निंग के बीच मुख्य अंतर संक्षेप में समझाइए।",
    "Leg kort uit wat het verschil is tussen een compiler en een interpreter.",
    "Wyjaśnij krótko w trzech punktach, czym jest system kontroli wersji Git.",
    "Bir işletim sisteminde süreç (process) ve iş parçacığı (thread) arasındaki farkı kısaca açıkla.",
    "Hãy giải thích ngắn gọn sự khác nhau giữa lập trình đồng bộ và bất đồng bộ.",
]


# =========================================================================
# BACKEND ADAPTERS (uniform interface: prefill_and_get / decode_one / close)
# =========================================================================

class Q4StepStats(ctypes.Structure):
    _fields_ = [
        ("wall_ms", ctypes.c_double), ("dev_ms", ctypes.c_double), ("hc_ms", ctypes.c_double),
        ("ple_ms", ctypes.c_double), ("gdn_ms", ctypes.c_double), ("fa_ms", ctypes.c_double),
        ("moe_gu_ms", ctypes.c_double), ("moe_dn_ms", ctypes.c_double), ("lmh_ms", ctypes.c_double),
        ("misc_ms", ctypes.c_double), ("sub_ms", ctypes.c_double * 16),
    ]


class Q4Engine:
    def __init__(self, so_path: str, q4q_path: str, ple_dir: str, max_kv_blocks: int = 256):
        self.lib = ctypes.CDLL(so_path)
        self.lib.q4_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
        self.lib.q4_open.restype = ctypes.c_void_p
        self.lib.q4_close.argtypes = [ctypes.c_void_p]
        self.lib.q4_vocab_size.argtypes = [ctypes.c_void_p]
        self.lib.q4_vocab_size.restype = ctypes.c_uint32
        self.lib.q4_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.lib.q4_set_page_table.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32]
        self.lib.q4_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.POINTER(Q4StepStats),
        ]
        self.lib.q4_prefill.restype = ctypes.c_int
        self.lib.q4_decode_step.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(Q4StepStats),
        ]
        self.lib.q4_decode_step.restype = ctypes.c_int
        self.lib.q4_read_last_hidden.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
        self.lib.q4_read_last_hidden.restype = ctypes.c_int

        self.h = self.lib.q4_open(q4q_path.encode(), ple_dir.encode(), max_kv_blocks, 1, 1)
        if not self.h:
            raise RuntimeError(f"q4_open failed for {q4q_path}")
        self.vocab_size = int(self.lib.q4_vocab_size(self.h))
        self.dim = 2048
        self.max_kv_blocks = max_kv_blocks
        self._pt = (ctypes.c_uint16 * max_kv_blocks)(*range(max_kv_blocks))
        self._logits_buf = np.empty(self.vocab_size, dtype=np.float32)
        self._h_buf = np.empty(self.dim, dtype=np.float32)

    def close(self):
        if self.h:
            self.lib.q4_close(self.h)
            self.h = None

    def prefill_and_get(self, prompt_ids: List[int]) -> Tuple[int, np.ndarray, np.ndarray]:
        self.lib.q4_reset_slot(self.h, 0)
        self.lib.q4_set_page_table(self.h, 0, self._pt, self.max_kv_blocks)
        n = len(prompt_ids)
        if n > 1:
            arr = (ctypes.c_uint32 * (n - 1))(*prompt_ids[:-1])
            am, av = ctypes.c_uint32(0), ctypes.c_float(0.0)
            rc = self.lib.q4_prefill(self.h, 0, arr, n - 1, 0, ctypes.byref(am), ctypes.byref(av), None, 1, None)
            if rc != 0:
                raise RuntimeError(f"q4_prefill failed rc={rc}")
        return self.decode_one(prompt_ids[-1], n - 1)

    def decode_one(self, tok_id: int, pos: int) -> Tuple[int, np.ndarray, np.ndarray]:
        s = (ctypes.c_uint32 * 1)(0)
        t = (ctypes.c_uint32 * 1)(tok_id)
        p = (ctypes.c_uint32 * 1)(pos)
        am, av = (ctypes.c_uint32 * 1)(0), (ctypes.c_float * 1)(0.0)
        rc = self.lib.q4_decode_step(
            self.h, 1, s, t, p, am, av,
            self._logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, None, None,
        )
        if rc != 0:
            raise RuntimeError(f"q4_decode_step failed rc={rc}")
        rc = self.lib.q4_read_last_hidden(self.h, 1, self._h_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc != 0:
            raise RuntimeError(f"q4_read_last_hidden failed rc={rc}")
        return int(am[0]), self._logits_buf.copy(), self._h_buf.copy()


class InkStepStats(ctypes.Structure):
    _fields_ = [
        ("wall_ms", ctypes.c_double), ("dev_ms", ctypes.c_double), ("attn_ms", ctypes.c_double),
        ("moe_gu_ms", ctypes.c_double), ("moe_dn_ms", ctypes.c_double), ("glue_ms", ctypes.c_double),
        ("lmh_ms", ctypes.c_double),
    ]


class InkEngine:
    def __init__(self, so_path: str, inkq_path: str, max_kv_blocks: int = 256):
        self.lib = ctypes.CDLL(so_path)
        self.lib.ink_open.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32]
        self.lib.ink_open.restype = ctypes.c_void_p
        self.lib.ink_close.argtypes = [ctypes.c_void_p]
        self.lib.ink_vocab_size.argtypes = [ctypes.c_void_p]
        self.lib.ink_vocab_size.restype = ctypes.c_uint32
        self.lib.ink_dim.argtypes = [ctypes.c_void_p]
        self.lib.ink_dim.restype = ctypes.c_uint32
        self.lib.ink_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.lib.ink_set_page_table.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32]
        self.lib.ink_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.POINTER(InkStepStats),
        ]
        self.lib.ink_prefill.restype = ctypes.c_int
        self.lib.ink_decode_step.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(InkStepStats),
        ]
        self.lib.ink_decode_step.restype = ctypes.c_int
        self.lib.ink_read_last_hidden.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        self.lib.ink_read_last_hidden.restype = ctypes.c_int

        self.h = self.lib.ink_open(inkq_path.encode(), max_kv_blocks, 1)
        if not self.h:
            raise RuntimeError(f"ink_open failed for {inkq_path}")
        self.vocab_size = int(self.lib.ink_vocab_size(self.h))
        self.dim = int(self.lib.ink_dim(self.h))
        self.max_kv_blocks = max_kv_blocks
        self._pt = (ctypes.c_uint16 * max_kv_blocks)(*range(max_kv_blocks))
        self._logits_buf = np.empty(self.vocab_size, dtype=np.float32)
        self._h_buf = np.empty(self.dim, dtype=np.float32)

    def close(self):
        if self.h:
            self.lib.ink_close(self.h)
            self.h = None

    def prefill_and_get(self, prompt_ids: List[int]) -> Tuple[int, np.ndarray, np.ndarray]:
        self.lib.ink_reset_slot(self.h, 0)
        self.lib.ink_set_page_table(self.h, 0, self._pt, self.max_kv_blocks)
        n = len(prompt_ids)
        if n > 1:
            arr = (ctypes.c_uint32 * (n - 1))(*prompt_ids[:-1])
            am, av = ctypes.c_uint32(0), ctypes.c_float(0.0)
            rc = self.lib.ink_prefill(self.h, 0, arr, n - 1, 0, ctypes.byref(am), ctypes.byref(av), None, 1, None)
            if rc != 0:
                raise RuntimeError(f"ink_prefill failed rc={rc}")
        return self.decode_one(prompt_ids[-1], n - 1)

    def decode_one(self, tok_id: int, pos: int) -> Tuple[int, np.ndarray, np.ndarray]:
        s = (ctypes.c_uint32 * 1)(0)
        t = (ctypes.c_uint32 * 1)(tok_id)
        p = (ctypes.c_uint32 * 1)(pos)
        am, av = (ctypes.c_uint32 * 1)(0), (ctypes.c_float * 1)(0.0)
        rc = self.lib.ink_decode_step(
            self.h, 1, s, t, p, am, av,
            self._logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, None,
        )
        if rc != 0:
            raise RuntimeError(f"ink_decode_step failed rc={rc}")
        rc = self.lib.ink_read_last_hidden(self.h, self._h_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc != 0:
            raise RuntimeError(f"ink_read_last_hidden failed rc={rc}")
        return int(am[0]), self._logits_buf.copy(), self._h_buf.copy()


class HfBf16Engine:
    """True PyTorch BF16 reference engine (CPU or CUDA), capturing exact logits + final pre-LM-head hidden state."""

    def __init__(self, hf_dir: str, device: str = "cpu"):
        print(f"[hf-bf16] Loading {hf_dir} on {device} (bfloat16) ...", flush=True)
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_dir, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map=device,
        )
        self.model.eval()
        self._past = None
        self._last_h = None
        # Hook the input to lm_head to capture the exact post-final-norm hidden state h!
        head = self.model.get_output_embeddings()
        self._hook = head.register_forward_pre_hook(self._save_h)

    def _save_h(self, _mod, inputs):
        self._last_h = inputs[0][0, -1].detach().to(torch.float32).cpu().numpy()

    def close(self):
        if self._hook:
            self._hook.remove()
            self._hook = None
        self.model = None
        self._past = None

    @torch.inference_mode()
    def prefill_and_get(self, prompt_ids: List[int]) -> Tuple[int, np.ndarray, np.ndarray]:
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=inp, use_cache=True)
        self._past = out.past_key_values
        lg = out.logits[0, -1].to(torch.float32).cpu().numpy()
        return int(np.argmax(lg)), lg, self._last_h.copy()

    @torch.inference_mode()
    def decode_one(self, tok_id: int, pos: int) -> Tuple[int, np.ndarray, np.ndarray]:
        inp = torch.tensor([[tok_id]], dtype=torch.long, device=self.device)
        out = self.model(input_ids=inp, past_key_values=self._past, use_cache=True)
        self._past = out.past_key_values
        lg = out.logits[0, -1].to(torch.float32).cpu().numpy()
        return int(np.argmax(lg)), lg, self._last_h.copy()


class GlimmerEngine:
    def __init__(self, so_path: str, glq_path: str, max_kv_blocks: int = 256):
        self.lib = ctypes.CDLL(so_path)
        self.lib.glimmer_open.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        self.lib.glimmer_open.restype = ctypes.c_void_p
        self.lib.glimmer_close.argtypes = [ctypes.c_void_p]
        self.lib.glimmer_vocab_size.argtypes = [ctypes.c_void_p]
        self.lib.glimmer_vocab_size.restype = ctypes.c_uint32
        self.lib.glimmer_dim.argtypes = [ctypes.c_void_p]
        self.lib.glimmer_dim.restype = ctypes.c_uint32
        self.lib.glimmer_prefill.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        self.lib.glimmer_prefill.restype = ctypes.c_int
        self.lib.glimmer_decode_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_char_p, ctypes.c_size_t,
        ]
        self.lib.glimmer_decode_batch.restype = ctypes.c_int
        self.lib.glimmer_read_last_hidden.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        self.lib.glimmer_read_last_hidden.restype = ctypes.c_int

        err = ctypes.create_string_buffer(256)
        self.h = self.lib.glimmer_open(glq_path.encode(), max_kv_blocks, err, 256)
        if not self.h:
            raise RuntimeError(f"glimmer_open failed for {glq_path}: {err.value.decode()}")
        self.vocab_size = int(self.lib.glimmer_vocab_size(self.h))
        self.dim = int(self.lib.glimmer_dim(self.h))
        self.max_kv_blocks = max_kv_blocks
        self._pt = (ctypes.c_uint16 * max_kv_blocks)(*range(max_kv_blocks))
        self._err = ctypes.create_string_buffer(256)
        self._logits_buf = np.empty(self.vocab_size, dtype=np.float32)
        self._h_buf = np.empty(self.dim, dtype=np.float32)

    def close(self):
        if self.h:
            self.lib.glimmer_close(self.h)
            self.h = None

    def prefill_and_get(self, prompt_ids: List[int]) -> Tuple[int, np.ndarray, np.ndarray]:
        n = len(prompt_ids)
        if n > 1:
            arr = (ctypes.c_uint32 * (n - 1))(*prompt_ids[:-1])
            am = ctypes.c_uint32(0)
            rc = self.lib.glimmer_prefill(
                self.h, arr, n - 1, 0, self._pt, self.max_kv_blocks, 0, 0,
                ctypes.byref(am), None, None, self._err, 256,
            )
            if rc != 0:
                raise RuntimeError(f"glimmer_prefill failed: {self._err.value.decode()}")
        return self.decode_one(prompt_ids[-1], n - 1)

    def decode_one(self, tok_id: int, pos: int) -> Tuple[int, np.ndarray, np.ndarray]:
        t = (ctypes.c_uint32 * 1)(tok_id)
        p = (ctypes.c_uint32 * 1)(pos)
        sl = (ctypes.c_uint32 * 1)(pos + 1)
        bc = (ctypes.c_uint32 * 1)(self.max_kv_blocks)
        am = (ctypes.c_uint32 * 1)(0)
        rc = self.lib.glimmer_decode_batch(
            self.h, 1, t, p, sl, self._pt, bc, self.max_kv_blocks, 1, am,
            self._logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            None, None, self._err, 256,
        )
        if rc != 0:
            raise RuntimeError(f"glimmer_decode_batch failed: {self._err.value.decode()}")
        rc = self.lib.glimmer_read_last_hidden(self.h, self._h_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc != 0:
            raise RuntimeError(f"glimmer_read_last_hidden failed rc={rc}")
        return int(am[0]), self._logits_buf.copy(), self._h_buf.copy()


def open_backend(backend: str, model_path: str, args) -> object:
    if backend == "q4":
        return Q4Engine(args.q4_so, model_path, args.ple_dir, max_kv_blocks=args.max_kv_blocks)
    if backend == "ink":
        return InkEngine(args.ink_so, model_path, max_kv_blocks=args.max_kv_blocks)
    if backend == "gl":
        return GlimmerEngine(args.gl_so, model_path, max_kv_blocks=args.max_kv_blocks)
    if backend == "hf":
        return HfBf16Engine(model_path, device=args.hf_device)
    raise ValueError(f"Unknown backend: {backend}")


# =========================================================================
# METRICS (Exact TV, CVaR 1/10%, Exact Full-Vocab LDD, Confident Flips)
# =========================================================================

def load_ref_lm_head(hf_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    idx_path = Path(hf_dir) / "model.safetensors.index.json"
    if idx_path.exists():
        with open(idx_path) as f:
            wmap = json.load(f)["weight_map"]
        key = None
        for cand in (
            "lm_head.weight",
            "model.llm.unembed.weight",
            "model.llm.lm_head.weight",
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
            "model.llm.embed.weight",
        ):
            if cand in wmap:
                key = cand
                break
        if key is None:
            raise RuntimeError(f"Could not find lm_head / embed_tokens in {idx_path}")
        sf_path = Path(hf_dir) / wmap[key]
    else:
        sf_path = Path(hf_dir) / "model.safetensors"
        key = "lm_head.weight"
    print(f"[ref-head] Loading {key} from {sf_path.name} ...", flush=True)
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        if key not in f.keys():
            key = "model.embed_tokens.weight"
        U = f.get_tensor(key).to(torch.float32).numpy()
    u_norm = np.linalg.norm(U, axis=1).astype(np.float32)
    print(f"[ref-head] Loaded U shape={U.shape}, norm=[{u_norm.min():.4f}, {u_norm.max():.4f}]", flush=True)
    return U, u_norm


def exact_boundary_rho(z_ref: np.ndarray, a: int, U: np.ndarray, u_norm: np.ndarray) -> float:
    """Exact rho = min_{j != a} (z_a - z_j) / ||u_a - u_j||_2 over full vocab."""
    v = min(len(z_ref), len(u_norm))
    z_a = float(z_ref[a])
    margins = z_a - z_ref[:v]
    margins[a] = np.inf

    top_idx = np.argpartition(margins, 64)[:64]
    u_a = U[a]
    u_a_norm = float(u_norm[a])
    dists = np.maximum(np.linalg.norm(U[top_idx] - u_a, axis=1), 1e-12)
    best_rho = float(np.min(margins[top_idx] / dists))

    lower_bound = margins / np.maximum(u_a_norm + u_norm[:v], 1e-12)
    cands = np.flatnonzero(lower_bound < best_rho)
    if cands.size > 0:
        c_dists = np.maximum(np.linalg.norm(U[cands] - u_a, axis=1), 1e-12)
        best_rho = min(best_rho, float(np.min(margins[cands] / c_dists)))
    return max(best_rho, 1e-12)


def softmax_f64(z: np.ndarray) -> np.ndarray:
    z64 = z.astype(np.float64)
    z64 -= np.max(z64)
    e = np.exp(z64)
    return e / np.sum(e)


def compute_summary(
    tvs: np.ndarray,
    ldds: np.ndarray,
    flips: np.ndarray,
    conf_mask: np.ndarray,
    prompt_lens: List[int],
) -> dict:
    n = len(tvs)
    overlap = np.maximum(1.0 - tvs, 1e-6)
    neg_ln_o = -np.log(overlap)

    mean_tv = float(np.mean(tvs)) * 100.0
    tv_geo = float(np.exp(np.mean(neg_ln_o)))

    k1 = max(1, int(math.ceil(0.01 * n)))
    k10 = max(1, int(math.ceil(0.10 * n)))
    tv_sorted = np.sort(tvs)
    nlo_sorted = np.sort(neg_ln_o)
    cvar1 = float(np.mean(tv_sorted[-k1:])) * 100.0
    cvar10 = float(np.mean(tv_sorted[-k10:])) * 100.0
    cvar1_geo = float(np.exp(np.mean(nlo_sorted[-k1:])))
    cvar10_geo = float(np.exp(np.mean(nlo_sorted[-k10:])))

    ans_nats, preserved, off = [], 0, 0
    for L in prompt_lens:
        ans_nats.append(float(np.sum(neg_ln_o[off : off + L])))
        if int(np.sum(flips[off : off + L] & conf_mask[off : off + L])) == 0:
            preserved += 1
        off += L
    mean_ans_nats = float(np.mean(ans_nats))

    return {
        "n_prompts": len(prompt_lens),
        "n_tokens": n,
        "tv_mean_pct": mean_tv,
        "tv_geo": tv_geo,
        "cvar10_pct": cvar10,
        "cvar10_geo": cvar10_geo,
        "cvar1_pct": cvar1,
        "cvar1_geo": cvar1_geo,
        "ans_nats": mean_ans_nats,
        "stay_prob_pct": float(math.exp(-mean_ans_nats)) * 100.0,
        "ldd_geo": float(np.exp(np.mean(np.log(np.maximum(ldds, 1e-12))))),
        "ldd_med": float(np.median(ldds)),
        "ldd_p90": float(np.percentile(ldds, 90)),
        "ldd_p99": float(np.percentile(ldds, 99)),
        "ldd_lt1_pct": float(np.mean(ldds < 1.0)) * 100.0,
        "flips": int(np.sum(flips)),
        "flips_pct": 100.0 * int(np.sum(flips)) / max(n, 1),
        "conf_tokens": int(np.sum(conf_mask)),
        "conf_flips": int(np.sum(flips & conf_mask)),
        "conf_flips_pct": 100.0 * int(np.sum(flips & conf_mask)) / max(int(np.sum(conf_mask)), 1),
        "preserved": preserved,
        "preserved_pct": 100.0 * preserved / max(len(prompt_lens), 1),
    }


def load_prompts(path: Optional[str], n_prompts: int) -> List[str]:
    if path:
        with open(path) as f:
            lines = [ln.strip().replace("\\n", "\n") for ln in f if ln.strip()]
        return lines[:n_prompts] if n_prompts > 0 else lines
    return DEFAULT_PROMPTS[:n_prompts] if n_prompts > 0 else DEFAULT_PROMPTS


def render_prompts(tok, prompts: List[str]) -> List[List[int]]:
    rendered = []
    for p in prompts:
        if hasattr(tok, "apply_chat_template"):
            try:
                ids = tok.apply_chat_template(
                    [{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True,
                )
                if not isinstance(ids, list):
                    ids = ids["input_ids"]
                rendered.append([int(x) for x in ids])
                continue
            except Exception:
                pass
        rendered.append([int(x) for x in tok.encode(p)])
    return rendered


def make_reference(backend: str, ref_path: str, hf_dir: str, prompts_ids: List[List[int]],
                   gen_len: int, eos_ids: set, args) -> dict:
    U, u_norm = load_ref_lm_head(hf_dir)
    eng = open_backend(backend, ref_path, args)
    t0 = time.perf_counter()
    records, total_toks = [], 0
    try:
        for pi, pids in enumerate(prompts_ids):
            gen_ids, rhos, margins, ref_argmax, ref_h, ref_logits_f16 = [], [], [], [], [], []
            nxt, lg, h = eng.prefill_and_get(pids)
            for step in range(gen_len):
                part2 = np.partition(lg, -2)[-2:]
                margin = float(part2[1] - part2[0])
                rho = exact_boundary_rho(lg, nxt, U, u_norm)
                gen_ids.append(nxt)
                rhos.append(rho)
                margins.append(margin)
                ref_argmax.append(nxt)
                ref_h.append(h.astype(np.float16))
                ref_logits_f16.append(lg.astype(np.float16))
                total_toks += 1
                if nxt in eos_ids or step + 1 == gen_len:
                    break
                nxt, lg, h = eng.decode_one(nxt, len(pids) + step)

            records.append({
                "prompt_ids": pids,
                "gen_ids": gen_ids,
                "rhos": np.array(rhos, dtype=np.float32),
                "margins": np.array(margins, dtype=np.float32),
                "ref_argmax": np.array(ref_argmax, dtype=np.int32),
                "ref_h": np.stack(ref_h, axis=0),
                "ref_logits_f16": np.stack(ref_logits_f16, axis=0),
            })
            if (pi + 1) % 4 == 0 or (pi + 1) == len(prompts_ids):
                dt = time.perf_counter() - t0
                print(f"[ref:{backend}] {pi+1}/{len(prompts_ids)} prompts, {total_toks} toks ({total_toks/dt:.1f} tok/s)", flush=True)
    finally:
        eng.close()
    return {"ref_name": f"{backend}:{os.path.basename(ref_path.rstrip('/'))}", "records": records}


def eval_against_ref(backend: str, model_path: str, ref: dict, tok, args) -> Tuple[dict, List[dict]]:
    eng = open_backend(backend, model_path, args)
    records = ref["records"]
    tvs, ldds, flips, conf_mask, prompt_lens = [], [], [], [], []
    worst_conf = []
    t0, total_toks = time.perf_counter(), 0
    try:
        for pi, rec in enumerate(records):
            pids, gids = rec["prompt_ids"], rec["gen_ids"]
            L = len(gids)
            prompt_lens.append(L)
            am, lg, h = eng.prefill_and_get(pids)
            for step in range(L):
                z_ref = rec["ref_logits_f16"][step].astype(np.float32)
                v = min(len(z_ref), len(lg))
                p_ref = softmax_f64(z_ref[:v])
                q_cand = softmax_f64(lg[:v])
                tv = 0.5 * float(np.sum(np.abs(p_ref - q_cand)))

                h_ref = rec["ref_h"][step].astype(np.float32)
                ldd = float(np.linalg.norm(h - h_ref)) / float(rec["rhos"][step])

                ref_a = int(rec["ref_argmax"][step])
                margin = float(rec["margins"][step])
                is_flip = (am != ref_a)
                is_conf = (margin >= 1.0)
                if is_flip and is_conf:
                    worst_conf.append({
                        "prompt": pi, "step": step, "margin": margin, "tv": tv, "ldd": ldd,
                        "ref_tok": tok.decode([ref_a]), "cand_tok": tok.decode([am]),
                    })

                tvs.append(tv)
                ldds.append(ldd)
                flips.append(is_flip)
                conf_mask.append(is_conf)
                total_toks += 1
                if step + 1 < L:
                    am, lg, h = eng.decode_one(gids[step], len(pids) + step)

            if (pi + 1) % 8 == 0 or (pi + 1) == len(records):
                dt = time.perf_counter() - t0
                print(f"[eval:{backend} {os.path.basename(model_path.rstrip('/'))}] {pi+1}/{len(records)} prompts, {total_toks} toks ({total_toks/dt:.1f} tok/s)", flush=True)
    finally:
        eng.close()

    res = compute_summary(
        np.array(tvs, dtype=np.float64),
        np.array(ldds, dtype=np.float64),
        np.array(flips, dtype=bool),
        np.array(conf_mask, dtype=bool),
        prompt_lens,
    )
    res["model"] = os.path.basename(model_path.rstrip("/"))
    res["ref"] = ref["ref_name"]
    worst_conf.sort(key=lambda x: (-x["margin"], -x["tv"]))
    return res, worst_conf


def print_table(results: List[dict], worst_lists: List[List[dict]], show_worst: int):
    print("\n" + "=" * 124)
    print(f"4-METRIC QUANTIZATION QUALITY EVALUATION (ref = {results[0]['ref']}, {results[0]['n_prompts']} prompts, {results[0]['n_tokens']} continuation tokens)")
    print("=" * 124)
    hdr = (
        f"{'Model':<36} | {'TV mean':>8} | {'CVaR 10%':>8} | {'CVaR 1%':>8} | "
        f"{'AnsNats':>7} | {'LDD geo':>7} | {'LDD<1':>6} | {'ConfFlips':>15} | {'Preserved':>13}"
    )
    print(hdr)
    print("-" * 124)
    for r in results:
        cf = f"{r['conf_flips']}/{r['conf_tokens']} ({r['conf_flips_pct']:.2f}%)"
        pr = f"{r['preserved']}/{r['n_prompts']} ({r['preserved_pct']:.1f}%)"
        print(
            f"{r['model']:<36} | {r['tv_mean_pct']:7.2f}% | {r['cvar10_pct']:7.2f}% | {r['cvar1_pct']:7.2f}% | "
            f"{r['ans_nats']:7.2f} | {r['ldd_geo']:7.3f} | {r['ldd_lt1_pct']:5.1f}% | {cf:>15} | {pr:>13}"
        )
    print("=" * 124)
    for r, wlist in zip(results, worst_lists):
        print(
            f"  [{r['model']}] TV_x={r['tv_geo']:.4f}  CVaR10_x={r['cvar10_geo']:.4f}  CVaR1_x={r['cvar1_geo']:.4f}  "
            f"StayProb={r['stay_prob_pct']:.3f}%  LDD(med={r['ldd_med']:.3f}, p90={r['ldd_p90']:.3f}, p99={r['ldd_p99']:.3f})  "
            f"AllFlips={r['flips']}/{r['n_tokens']} ({r['flips_pct']:.2f}%)"
        )
        if show_worst > 0 and wlist:
            print(f"    Top {min(show_worst, len(wlist))} confident flips (margin >= 1 nat):")
            for w in wlist[:show_worst]:
                print(
                    f"      prompt={w['prompt']:2d} step={w['step']:2d} margin={w['margin']:.2f} TV={w['tv']*100:.1f}% "
                    f"LDD={w['ldd']:.2f}  {w['ref_tok']!r} -> {w['cand_tok']!r}"
                )
    print()


def main():
    ap = argparse.ArgumentParser(description="Universal 4-metric (TV, CVaR 1/10%, LDD, ConfFlips) quant evaluator")
    ap.add_argument("--hf-dir", required=True, help="HF model dir (for tokenizer + BF16 lm_head.weight)")
    ap.add_argument("--ref-backend", choices=["q4", "ink", "gl", "hf"], default="hf")
    ap.add_argument("--ref-model", default=None, help="Path to ref model (.q4q, .inkq, .glq, or HF dir)")
    ap.add_argument("--save-ref", default=None, help="Save generated reference cache (.pt) for reuse")
    ap.add_argument("--load-ref", default=None, help="Load cached reference (.pt) instead of regenerating")
    ap.add_argument("--eval-backend", choices=["q4", "ink", "gl", "hf"], default="q4")
    ap.add_argument("--eval-models", nargs="*", default=[], help="Candidate model paths to evaluate")
    ap.add_argument("--q4-so", default="/home/lotto/work/p150-regen/_out/libqwen4_regen.so")
    ap.add_argument("--ink-so", default="/home/lotto/work/p150-regen/_out/libinkling2_regen.so")
    ap.add_argument("--gl-so", default="/home/lotto/work/p150-regen/_out/libglimmer_regen.so")
    ap.add_argument("--ple-dir", default="/var/tmp/qwen4-35b-a3b/ple_int8")
    ap.add_argument("--hf-device", default="cpu")
    ap.add_argument("--max-kv-blocks", type=int, default=256)
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--show-worst", type=int, default=5)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.hf_dir, trust_remote_code=True)
    eos_ids = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    for tok_str in ("<|im_end|>", "<|endoftext|>", "<eos>", "<end_of_turn>"):
        tid = tok.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    if args.load_ref:
        print(f"[ref] Loading cached reference from {args.load_ref} ...", flush=True)
        ref = torch.load(args.load_ref, weights_only=False)
    else:
        ref_path = args.ref_model or args.hf_dir
        prompts = load_prompts(args.prompts, args.n_prompts)
        prompts_ids = render_prompts(tok, prompts)
        print(f"[setup] {len(prompts)} prompts (len min={min(len(p) for p in prompts_ids)}, max={max(len(p) for p in prompts_ids)}), gen={args.gen}", flush=True)
        ref = make_reference(args.ref_backend, ref_path, args.hf_dir, prompts_ids, args.gen, eos_ids, args)
        if args.save_ref:
            torch.save(ref, args.save_ref)
            print(f"[ref] Saved reference cache -> {args.save_ref}", flush=True)

    if not args.eval_models:
        return

    results, worst_lists = [], []
    for cand in args.eval_models:
        res, wlist = eval_against_ref(args.eval_backend, cand, ref, tok, args)
        results.append(res)
        worst_lists.append(wlist)

    print_table(results, worst_lists, args.show_worst)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[saved] {args.out_json}")


if __name__ == "__main__":
    main()
