# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Self-contained Qwen4-35B-A3B tokenizer conforming to ttmx TokenizerLike."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ttmx.core.stream_text import RedecodedText, StreamText


def load_eos_token_ids(model_dir: Path | str) -> Tuple[int, ...]:
    """Load EOS token IDs dynamically from generation_config.json + config.json."""
    d = Path(model_dir)
    ids: List[int] = []
    seen = set()

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple)):
            for x in val:
                _add(x)
        else:
            iv = int(val)
            if iv not in seen:
                seen.add(iv)
                ids.append(iv)

    gen_cfg_p = d / "generation_config.json"
    if gen_cfg_p.is_file():
        gcfg = json.loads(gen_cfg_p.read_text(encoding="utf-8"))
        _add(gcfg.get("eos_token_id"))

    cfg_p = d / "config.json"
    if cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        _add(cfg.get("eos_token_id"))
        tc = cfg.get("text_config")
        if isinstance(tc, dict):
            _add(tc.get("eos_token_id"))

    if not ids:
        raise ValueError(f"Could not find eos_token_id in {d}/generation_config.json or {d}/config.json")
    return tuple(ids)


class Qwen4BaremetalTokenizer:
    """TokenizerLike implementation for Qwen4-35B-A3B."""

    reasoning_efforts: Tuple[str, ...] = ("off", "low", "high", "xhigh")
    default_reasoning_effort: str = "low"
    reasoning_effort_aliases: Dict[str, str] = {
        "none": "off",
        "minimal": "low",
        "medium": "high",
        "max": "xhigh",
    }

    def __init__(self, model_dir: Path | str) -> None:
        from transformers import AutoTokenizer

        self.model_dir = Path(model_dir)
        self.eos_token_ids = load_eos_token_ids(self.model_dir)
        self._tok = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=True)
        tpl = self.model_dir / "tokenizer-compat" / "chat_template.jinja"
        if tpl.is_file():
            self._tok.chat_template = tpl.read_text(encoding="utf-8")

        self.THINK_START: Optional[int] = int(self._tok.convert_tokens_to_ids("<think>"))
        self.THINK_END: Optional[int] = int(self._tok.convert_tokens_to_ids("</think>"))
        self._strip_on_skip = frozenset({*self.eos_token_ids, self.THINK_START, self.THINK_END})

    def format_chat(
        self,
        messages: List[Dict[str, Any]],
        reasoning_effort: str = "low",
        *,
        enable_thinking: Optional[bool] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        kwargs: Dict[str, Any] = dict(chat_template_kwargs or {})
        eff = self.reasoning_effort_aliases.get(reasoning_effort, reasoning_effort)
        if enable_thinking is False or eff == "off":
            kwargs["enable_thinking"] = False
        else:
            if enable_thinking is not None and "enable_thinking" not in kwargs:
                kwargs["enable_thinking"] = bool(enable_thinking)
            if eff and "reasoning_effort" not in kwargs:
                kwargs["reasoning_effort"] = eff
        if tools is not None:
            kwargs["tools"] = tools
        rendered = self._tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )
        return list(self._tok.encode(rendered, add_special_tokens=False))

    def likely_first(self, prompt_ids: Sequence[int], reasoning_effort: str) -> Optional[int]:
        del prompt_ids, reasoning_effort
        return None

    def encode_text(self, text: str) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        if skip_special_tokens:
            filtered = [int(x) for x in ids if int(x) not in self._strip_on_skip]
            return self._tok.decode(filtered, skip_special_tokens=True)
        return self._tok.decode([int(x) for x in ids], skip_special_tokens=False)

    def stream_text(self) -> StreamText:
        return RedecodedText(self)

    def split_thinking_and_final(self, gen_ids: Sequence[int]) -> Tuple[List[int], List[int]]:
        """Split <think>...</think> reasoning tokens from final assistant tokens."""
        ids = [int(x) for x in gen_ids]
        if self.THINK_END is not None and self.THINK_END in ids:
            end_idx = ids.index(self.THINK_END)
            start_idx = (
                (ids.index(self.THINK_START) + 1)
                if (self.THINK_START is not None and self.THINK_START in ids[:end_idx])
                else 0
            )
            return ids[start_idx:end_idx], ids[end_idx + 1 :]
        if self.THINK_START is not None and self.THINK_START in ids:
            start_idx = ids.index(self.THINK_START) + 1
            return ids[start_idx:], []
        return [], ids
