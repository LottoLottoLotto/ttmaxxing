# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency tokenizer wrapper for bare-metal C-ABI libraries (ling_tokenizer_*, hy41_tokenizer_*, or byte fallback)."""
from __future__ import annotations

import ctypes
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ttmx.core.stream_text import RedecodedText


class BaremetalTokenizer:
    """Tokenizer backed by `libling_regen.so`'s native C tokenizer (or byte fallback when absent)."""

    PREFIX = "ling"
    EOS_ID = 2
    THINK_START = None
    THINK_END = None
    reasoning_efforts = ("low", "medium", "high", "max", "none")
    default_reasoning_effort = "medium"
    reasoning_effort_aliases = {"minimal": "low", "xhigh": "max"}

    def __init__(self, lib_path: Optional[str | Path] = None, tokenizer_json: Optional[str | Path] = None) -> None:
        self._lib: Optional[ctypes.CDLL] = None
        self._c = SimpleNamespace()
        self._tok = ctypes.c_void_p(0)
        if lib_path and tokenizer_json and Path(tokenizer_json).is_file():
            try:
                lib = ctypes.CDLL(str(lib_path))
                c = self._c
                for name in ("create", "destroy", "encode", "decode"):
                    setattr(c, name, getattr(lib, f"{self.PREFIX}_tokenizer_{name}"))
                c.create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
                c.create.restype = ctypes.c_int
                c.destroy.argtypes = [ctypes.c_void_p]
                c.destroy.restype = None
                c.encode.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_size_t,
                ]
                c.encode.restype = ctypes.c_int
                c.decode.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                ]
                c.decode.restype = ctypes.c_int
                out = ctypes.c_void_p(0)
                if int(c.create(str(tokenizer_json).encode("utf-8"), ctypes.byref(out))) == 0 and out.value:
                    self._lib = lib
                    self._tok = out
            except OSError:
                self._lib = None
                self._tok = ctypes.c_void_p(0)

    def format_chat(self, messages: List[Dict[str, Any]], reasoning_effort: str) -> List[int]:
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        text = "\n".join(parts) + "\nassistant:"
        ids = self.encode_text(text)
        return ids if ids else [1]

    def encode_text(self, text: str) -> List[int]:
        raw = text.encode("utf-8")
        if self._lib is not None and self._tok.value:
            cap = max(64, len(raw) * 2 + 16)
            buf = (ctypes.c_int32 * cap)()
            n = int(self._c.encode(self._tok, raw, len(raw), buf, cap))
            if n > 0:
                return [int(buf[i]) for i in range(n)]
        return [100 + (b % 200) for b in raw[:4096]] or [1]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        if self._lib is not None and self._tok.value and ids:
            arr = (ctypes.c_int32 * len(ids))(*(int(x) for x in ids))
            n, cap = 0, max(256, len(ids) * 16)
            while True:
                out = ctypes.create_string_buffer(cap)
                n = int(self._c.decode(self._tok, arr, len(ids), 1 if skip_special_tokens else 0, out, cap))
                if n < cap:
                    break
                cap = n + 1
            if n >= 0:
                return out.raw[:n].decode("utf-8", errors="replace")
        return " ".join(f"t{int(i)}" for i in ids if not (skip_special_tokens and int(i) < 10))

    def stream_text(self) -> RedecodedText:
        return RedecodedText(self)

    def likely_first(self, prompt_ids: Sequence[int], reasoning_effort: str) -> Optional[int]:
        return None

    def split_thinking_and_final(self, gen_ids: Sequence[int]) -> Tuple[List[int], List[int]]:
        return [], list(gen_ids)

    def close(self) -> None:
        if self._lib is not None and self._tok.value:
            self._c.destroy(self._tok)
            self._tok = ctypes.c_void_p(0)


class Hy41Tokenizer(BaremetalTokenizer):
    """Tokenizer and official chat template of Hy4.1-Flash from `libhy41_regen.so`."""

    PREFIX = "hy41"
    BOS_ID = 120000
    EOS_ID = 120025
    THINK_START = 120029
    THINK_END = 120030
    reasoning_efforts = ("none", "high")  # the two that the template knows
    default_reasoning_effort = "none"
    reasoning_effort_aliases = {"no_think": "none", "minimal": "none", "low": "high", "medium": "high", "xhigh": "high", "max": "high"}

    def __init__(self, lib_path: str | Path, tokenizer_json: str | Path) -> None:
        super().__init__(lib_path, tokenizer_json)
        if self._lib is None:
            raise RuntimeError(f"cannot load the Hy4.1 tokenizer {tokenizer_json}")
        strings = ctypes.POINTER(ctypes.c_char_p)
        self._format = self._lib.hy41_format_chat
        self._format.argtypes = [strings, strings, ctypes.c_size_t, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        self._format.restype = ctypes.c_int

    def format_chat(self, messages: List[Dict[str, Any]], reasoning_effort: str) -> List[int]:
        n = len(messages)
        roles = (ctypes.c_char_p * n)(*(m["role"].encode("utf-8") for m in messages))
        # C strings end at the first NUL
        contents = (ctypes.c_char_p * n)(*((m.get("content") or "").replace("\0", "").encode("utf-8") for m in messages))
        think = int(reasoning_effort != "none")
        size = int(self._format(roles, contents, n, think, None, 0))
        if size < 0:
            raise ValueError("the chat template does not take these messages")
        out = ctypes.create_string_buffer(size + 1)
        self._format(roles, contents, n, think, out, size + 1)
        return self.encode_text(out.value.decode("utf-8"))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        if skip_special_tokens:  # tokenizer.json does not mark the think tags as special
            ids = [i for i in ids if i not in (self.THINK_START, self.THINK_END)]
            if not ids:
                return ""
        return super().decode(ids, skip_special_tokens)

    def split_thinking_and_final(self, gen_ids: Sequence[int]) -> Tuple[List[int], List[int]]:
        ids = list(gen_ids)
        if self.THINK_END in ids:
            end = ids.index(self.THINK_END)
            return ids[:end], ids[end + 1 :]
        return (ids, []) if ids[:1] == [self.THINK_START] else ([], ids)
