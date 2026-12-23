# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic stop-string matcher supporting cross-token boundaries, streaming holdback,
and speculative multi-token batches."""
from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple


def normalize_stop_strings(raw: Any) -> Tuple[str, ...]:
    """Validate and normalize `stop` / `stop_sequences` parameter into a tuple of non-empty strings.

    Raises ValueError on invalid types (so the HTTP layer can return 400).
    """
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,) if raw else ()
    if isinstance(raw, (list, tuple)):
        out = []
        for item in raw:
            if not isinstance(item, str):
                raise ValueError(f"stop sequence entries must be strings, got {type(item).__name__}")
            if item:
                out.append(item)
        return tuple(out)
    raise ValueError(f"stop / stop_sequences must be a string or list of strings, got {type(raw).__name__}")


class StopMatcher:
    """Streaming and non-streaming stop-string matcher with prefix holdback.

    Works across arbitrary token boundaries AND speculative multi-token batches:
      - Call `feed(full_text)` after decoding the cumulative generated tokens.
      - Returns `(safe_delta, stopped)`:
          * When `stopped` is True: `safe_delta` contains all text up to (and excluding)
            the earliest stop string match; `matched_stop` is set; any text after the stop
            (including extra speculative tokens) is trimmed and dropped.
          * When `stopped` is False: any trailing characters that form a proper prefix of
            a stop string are held back until either completed or disproved.
      - Call `flush(full_text)` at end-of-stream (when `stopped` is False) to emit any
        remaining held-back suffix.
    """

    def __init__(self, stops: Sequence[str]) -> None:
        self.stops: Tuple[str, ...] = tuple(s for s in stops if s)
        self.max_len: int = max((len(s) for s in self.stops), default=0)
        self.emitted_len: int = 0
        self.stopped: bool = False
        self.matched_stop: Optional[str] = None
        self.trimmed_text: str = ""

    def _find_earliest(self, text: str) -> Tuple[int, Optional[str]]:
        best_pos = -1
        best_stop: Optional[str] = None
        for s in self.stops:
            pos = text.find(s)
            if pos != -1:
                if best_pos == -1 or pos < best_pos or (pos == best_pos and len(s) > len(best_stop or "")):
                    best_pos = pos
                    best_stop = s
        return best_pos, best_stop

    def _holdback_len(self, text: str) -> int:
        if not text:
            return 0
        # A7: Always hold back trailing U+FFFD (incomplete multi-byte UTF-8 sequence split across tokens), and the begin
        # of a stop string before it, which the finished character may continue
        ufffd_hb = 0
        while ufffd_hb < len(text) and text[-(ufffd_hb + 1)] == "\ufffd":
            ufffd_hb += 1
        stop_hb = self._stop_begin_len(text)
        if ufffd_hb:
            stop_hb = max(stop_hb, 1 + self._stop_begin_len(text[:-1]))
        return max(ufffd_hb, stop_hb)

    def _stop_begin_len(self, text: str) -> int:
        """Length of the longest end of `text` with which a stop string begins."""
        for k in range(min(len(text), self.max_len - 1), 0, -1):
            tail = text[-k:]
            if any(len(s) > k and s.startswith(tail) for s in self.stops):
                return k
        return 0

    def feed(self, full_text: str) -> Tuple[str, bool]:
        if self.stopped:
            return "", True
        if not self.stops:
            hb = self._holdback_len(full_text)
            safe_end = max(self.emitted_len, len(full_text) - hb)
            delta = full_text[self.emitted_len : safe_end]
            self.emitted_len = safe_end
            self.trimmed_text = full_text
            return delta, False

        pos, m_stop = self._find_earliest(full_text)
        if pos != -1:
            self.stopped = True
            self.matched_stop = m_stop
            self.trimmed_text = full_text[:pos]
            if pos >= self.emitted_len:
                delta = full_text[self.emitted_len : pos]
                self.emitted_len = pos
            else:
                delta = ""
            return delta, True

        hb = self._holdback_len(full_text)
        safe_end = max(self.emitted_len, len(full_text) - hb)
        delta = full_text[self.emitted_len : safe_end]
        self.emitted_len = safe_end
        self.trimmed_text = full_text
        return delta, False

    def flush(self, full_text: str) -> str:
        if self.stopped:
            return ""
        delta = full_text[self.emitted_len :]
        self.emitted_len = len(full_text)
        self.trimmed_text = full_text
        return delta
