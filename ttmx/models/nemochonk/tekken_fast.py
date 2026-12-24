"""Lightweight tiktoken-backed Tekken v15 tokenizer + NemoChonk chat template.

Works identically inside the pinned tt-metal container (where mistral_common 1.11.4 predates v15
ModelSettingsBuilder) and on the host. Verified 100% token-for-token identical to mistral_common 1.13.1.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List, Optional

import tiktoken

from ttmx.core.stream_text import Utf8Text


class FastTekkenV15:
    """Exact Tekken v15 BPE encoder/decoder using tiktoken + tekken.json."""

    BOS_ID = 1
    EOS_ID = 2
    INST_START = 3
    INST_END = 4
    SYSTEM_START = 17
    SYSTEM_END = 18
    MODEL_SETTINGS_START = 32
    MODEL_SETTINGS_END = 33
    THINK_START = 34
    THINK_END = 35
    # What the model was trained with, and what clients have been sending before: these go into the prompt as they are.
    reasoning_efforts = ("low", "high", "max", "none", "medium")
    default_reasoning_effort = "high"  # the model card's
    reasoning_effort_aliases = {"minimal": "low", "xhigh": "max"}
    THINKING_EFFORTS = frozenset({"low", "medium", "high", "max"})

    def __init__(self, tekken_path: Path | str):
        data = json.loads(Path(tekken_path).read_text())
        cfg = data["config"]
        self.num_special = int(cfg["default_num_special_tokens"])  # 1000
        self.vocab_size = int(cfg["default_vocab_size"])           # 262144
        pattern = cfg["pattern"]

        self.id_to_special: Dict[int, str] = {}
        self.special_to_id: Dict[str, int] = {}
        for sp in data["special_tokens"]:
            rid = int(sp["rank"])
            s = sp["token_str"]
            self.id_to_special[rid] = s
            self.special_to_id[s] = rid

        # Build mergeable ranks for BPE vocab (shifted by num_special in Tekken token IDs)
        max_bpe = self.vocab_size - self.num_special
        ranks: Dict[bytes, int] = {}
        self.bpe_bytes: List[bytes] = []
        for entry in data["vocab"][:max_bpe]:
            raw = base64.b64decode(entry["token_bytes"])
            rid = int(entry["rank"])
            ranks[raw] = rid
            self.bpe_bytes.append(raw)

        self._enc = tiktoken.Encoding(
            name="tekken_v15",
            pat_str=pattern,
            mergeable_ranks=ranks,
            special_tokens={},
        )

    def encode_text(self, text: str) -> List[int]:
        if not text:
            return []
        return [t + self.num_special for t in self._enc.encode(text, disallowed_special=())]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        buf = bytearray()
        parts: List[str] = []
        for tid in ids:
            if tid < self.num_special:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if not skip_special_tokens:
                    parts.append(self.id_to_special.get(tid, f"<sp:{tid}>"))
            else:
                idx = tid - self.num_special
                if 0 <= idx < len(self.bpe_bytes):
                    buf.extend(self.bpe_bytes[idx])
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def _token_bytes(self, tid: int) -> Optional[bytes]:
        if tid < self.num_special:
            return None
        idx = tid - self.num_special
        return self.bpe_bytes[idx] if idx < len(self.bpe_bytes) else b""

    def stream_text(self) -> Utf8Text:
        return Utf8Text(self._token_bytes)

    def format_chat(
        self,
        messages: List[dict],
        reasoning_effort: str,
    ) -> List[int]:
        """Format OpenAI-style messages into exact NemoChonk Tekken v15 chat token IDs."""
        ids: List[int] = [self.BOS_ID]
        settings_json = json.dumps({"reasoning_effort": reasoning_effort})
        ids.append(self.MODEL_SETTINGS_START)
        ids.extend(self.encode_text(settings_json))
        ids.append(self.MODEL_SETTINGS_END)

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "") or ""
            if role == "system":
                ids.append(self.SYSTEM_START)
                ids.extend(self.encode_text(content))
                ids.append(self.SYSTEM_END)
            elif role == "user":
                ids.append(self.INST_START)
                ids.extend(self.encode_text(content))
                ids.append(self.INST_END)
            elif role == "assistant":
                ids.extend(self.encode_text(content))
                ids.append(self.EOS_ID)
        return ids

    def likely_first(self, prompt_ids: List[int], reasoning_effort: str) -> Optional[int]:
        """The token that the answer to a prompt from `format_chat` almost certainly begins with, or None."""
        return self.THINK_START if reasoning_effort in self.THINKING_EFFORTS and prompt_ids[-1] == self.INST_END else None

    def split_thinking_and_final(self, gen_ids: List[int]) -> tuple[List[int], List[int]]:
        """Split generated token IDs into (thinking_ids, final_answer_ids) around [/THINK] (id=35)."""
        if self.THINK_END in gen_ids:
            idx = gen_ids.index(self.THINK_END)
            return gen_ids[: idx + 1], gen_ids[idx + 1 :]
        if gen_ids and gen_ids[0] == self.THINK_START:
            return gen_ids, []
        return [], gen_ids
