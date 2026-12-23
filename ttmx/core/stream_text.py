# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""The text of an answer whose tokens come one by one, without decoding it again from its start for every token."""
from __future__ import annotations

import codecs
from typing import Any, Callable, List, Optional, Protocol


class StreamText(Protocol):
    """`text` always equals `decode(ids, skip_special_tokens=True)` of all ids added so far."""

    text: str

    def add(self, token_id: int) -> None: ...


class RedecodedText:
    """For any tokenizer: decodes everything again for each token. Right by definition, but slow for long answers."""

    def __init__(self, tok: Any) -> None:
        self._tok = tok
        self._ids: List[int] = []
        self.text = ""

    def add(self, token_id: int) -> None:
        self._ids.append(token_id)
        self.text = self._tok.decode(self._ids, skip_special_tokens=True)


class Utf8Text:
    """For tokenizers whose tokens are bytes. `token_bytes(id)` is None for a special token: it has no text here, but a
    character cannot go on after it."""

    def __init__(self, token_bytes: Callable[[int], Optional[bytes]]) -> None:
        self._token_bytes = token_bytes
        self._utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        self._whole = ""  # without the bytes of a character that is not complete yet
        self.text = ""

    def add(self, token_id: int) -> None:
        raw = self._token_bytes(token_id)
        self._whole += self._utf8.decode(raw or b"", final=raw is None)
        begun = self._utf8.getstate()[0]
        self.text = self._whole + begun.decode("utf-8", "replace") if begun else self._whole


class AnswerText:
    """The hidden reasoning and the final answer, split as `split_thinking_and_final` does. None: no token of it yet.

    An answer that ends its reasoning without having begun it was taken for a final one: from then on it is `think`."""

    def __init__(self, tok: Any, *, split: bool = True) -> None:
        self._tok = tok
        self._split = split
        self._ended = False
        self._think: Optional[StreamText] = None
        self._final: Optional[StreamText] = None

    def add(self, token_id: int) -> None:
        if self._split and not self._ended:
            if token_id == self._tok.THINK_END:
                self._ended = True
                self._think, self._final = self._think or self._final, None
                return
            if self._think is None and self._final is None and token_id == self._tok.THINK_START:
                self._think = self._tok.stream_text()
        part = self._final if self._ended or self._think is None else self._think
        if part is None:
            part = self._final = self._tok.stream_text()
        part.add(token_id)

    @property
    def think(self) -> Optional[str]:
        return None if self._think is None else self._think.text

    @property
    def final(self) -> Optional[str]:
        return None if self._final is None else self._final.text
