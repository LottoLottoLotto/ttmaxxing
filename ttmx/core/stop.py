# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic stop-string matcher supporting cross-token boundaries, streaming holdback,
and speculative multi-token batches."""
from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple


MAX_STOPS, MAX_STOP_LENGTH = 64, 1024  # what a request may ask for: every one is looked for at every character


def normalize_stop_strings(raw: Any) -> Tuple[str, ...]:
    """Validate and normalize `stop` / `stop_sequences` parameter into a tuple of non-empty strings.

    Raises ValueError on invalid types (so the HTTP layer can return 400).
    """
    if raw is None:
        return ()
    if isinstance(raw, str):
        raw = [raw]
    if isinstance(raw, (list, tuple)):
        out = []
        for item in raw:
            if not isinstance(item, str):
                raise ValueError(f"stop sequence entries must be strings, got {type(item).__name__}")
            if item:
                out.append(item)
        out = tuple(dict.fromkeys(out))
        if len(out) > MAX_STOPS or any(len(item) > MAX_STOP_LENGTH for item in out):
            raise ValueError(f"at most {MAX_STOPS} stop sequences of at most {MAX_STOP_LENGTH} characters are allowed")
        return out
    raise ValueError(f"stop / stop_sequences must be a string or list of strings, got {type(raw).__name__}")


def _retry_lengths(stop: str) -> List[int]:
    """For each n: how many first characters of `stop` its first n + 1 characters also end with, not counting all of them."""
    out, j = [0] * len(stop), 0
    for i in range(1, len(stop)):
        while j and stop[i] != stop[j]:
            j = out[j - 1]
        j += stop[i] == stop[j]
        out[i] = j
    return out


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
        self.emitted_len: int = 0
        self.stopped: bool = False
        self.matched_stop: Optional[str] = None
        self.trimmed_text: str = ""
        self._retry = [_retry_lengths(s) for s in self.stops]  # Knuth-Morris-Pratt, so that a character costs the same everywhere
        self._begun = [0] * len(self.stops)  # with how many of its first characters the text that has been read ends
        self._read = 0

    def _go_on(self, begun: List[int], text: str, at: int) -> List[Tuple[int, int]]:
        """Read `text`, which starts at `at`, on from the state `begun`. Returns (start, -length) of the stop strings found."""
        found = []
        for i, stop in enumerate(self.stops):
            j, retry = begun[i], self._retry[i]
            for k, c in enumerate(text):
                while j and stop[j] != c:
                    j = retry[j - 1]
                if stop[j] == c:
                    j += 1
                    if j == len(stop):
                        found.append((at + k + 1 - j, -j))
                        j = retry[j - 1]
                        break  # its first place
            begun[i] = j
        return found

    def _read_on(self, text: str) -> Tuple[Optional[Tuple[int, int]], int]:
        """The earliest stop string in `text`, of several at one place the longest, and else how many characters to hold back."""
        whole = len(text)
        while whole and text[whole - 1] == "\ufffd":  # these can still turn into another character
            whole -= 1
        found = self._go_on(self._begun, text[self._read : whole], self._read) if whole > self._read else []
        self._read = max(self._read, whole)
        begun, unfinished = self._begun, len(text) - whole
        hold = max(begun, default=0)
        if unfinished:
            begun = list(begun)
            found += self._go_on(begun, text[whole:-1], whole)
            before = max(begun, default=0)  # the finished character may continue what begins there
            found += self._go_on(begun, text[-1:], len(text) - 1)
            hold = max(unfinished, 1 + before, max(begun, default=0))
        return min(found, default=None), hold

    def feed(self, full_text: str) -> Tuple[str, bool]:
        if self.stopped:
            return "", True
        found, hb = self._read_on(full_text)
        if found is not None:
            pos, length = found[0], -found[1]
            self.stopped = True
            self.matched_stop = full_text[pos : pos + length]
            self.trimmed_text = full_text[:pos]
            if pos >= self.emitted_len:
                delta = full_text[self.emitted_len : pos]
                self.emitted_len = pos
            else:
                delta = ""
            return delta, True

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
