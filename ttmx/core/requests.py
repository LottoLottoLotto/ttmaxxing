# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""What a request must be before anything of it reaches a model. The HTTP server answers a violation with 400."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .interfaces import SamplingConfig
from .stop import normalize_stop_strings


class InvalidRequest(ValueError):
    """The request is wrong, not the server."""


class ClientGone(Exception):
    """The client has closed its connection, so nobody waits for the answer."""


def check_tokens(ids: Sequence[int], vocab_size: int, what: str = "the prompt") -> None:
    """Every id must have a row in the embedding table. A device reads whatever lies there for any other id."""
    if not ids or (min(ids) >= 0 and max(ids) < vocab_size):
        return
    at = next(i for i, t in enumerate(ids) if not 0 <= t < vocab_size)
    raise InvalidRequest(f"token id {shown(ids[at])} at position {at} of {what} is not in the vocabulary (0 to {vocab_size - 1})")


def check_size(prompt_tokens: int, max_new: int, max_ctx: int) -> None:
    if prompt_tokens < 2:
        raise InvalidRequest(f"the prompt has {prompt_tokens} tokens, it needs at least 2")
    if max_new < 1:
        raise InvalidRequest(f"max_tokens must be at least 1, got {shown(max_new)}")
    if prompt_tokens + max_new > max_ctx:
        raise InvalidRequest(f"prompt_tokens ({prompt_tokens}) + max_tokens ({shown(max_new)}) exceeds max_model_len ({max_ctx})")


def shown(value: Any) -> str:
    """A value of a request for an error message: never long, and never an error itself."""
    try:
        text = repr(value)
    except (RecursionError, ValueError):  # nested too deeply, or an integer with too many digits
        text = f"a {type(value).__name__}"
    return text if len(text) <= 80 else text[:80] + "..."


def parse_body(raw: bytes) -> Dict[str, Any]:
    """The JSON object of a body, without parameters that are null: these count as left out."""

    def no_constant(name: str) -> None:
        raise InvalidRequest(f"invalid JSON: {name} is not a JSON number")

    try:
        body = json.loads(raw.decode("utf-8"), parse_constant=no_constant)
    except InvalidRequest:
        raise
    except RecursionError:
        raise InvalidRequest("invalid JSON: nested too deeply") from None
    except ValueError as exc:
        raise InvalidRequest(f"invalid JSON: {exc}") from None
    if not isinstance(body, dict):
        raise InvalidRequest(f"the body must be a JSON object, got a {type(body).__name__}")
    return {key: value for key, value in body.items() if value is not None}


def integer(req: Dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    value = req.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidRequest(f"{key} must be an integer, got {shown(value)}")
    if not low <= value <= high:
        raise InvalidRequest(f"{key} must be from {low} to {high}, got {shown(value)}")
    return value


def number(req: Dict[str, Any], key: str, default: float, low: float, high: float) -> float:
    value = req.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidRequest(f"{key} must be a number, got {shown(value)}")
    if not low <= value <= high:  # also refuses infinity, which is how JSON's 1e999 is read
        raise InvalidRequest(f"{key} must be from {low:g} to {high:g}, got {shown(value)}")
    return float(value)


def flag(req: Dict[str, Any], key: str, default: bool) -> bool:
    value = req.get(key, default)
    if not isinstance(value, bool):
        raise InvalidRequest(f"{key} must be true or false, got {shown(value)}")
    return value


def text(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise InvalidRequest(f"{what} must be a string, got {shown(value)}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:  # JSON can hold half of a surrogate pair, for example of an emoji that was cut
        return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return value


def content(value: Any, what: str) -> str:
    """The text of a message: a string, or a list of parts of which those with a text count. None is empty."""
    if value is None:
        return ""
    if isinstance(value, list):
        for part in value:
            if not isinstance(part, dict):
                raise InvalidRequest(f"{what} must have objects as parts, got {shown(part)}")
        return "".join(text(part["text"], f"the text of {what}") for part in value if part.get("text") is not None)
    return text(value, what)


def messages(value: Any, what: str = "messages") -> List[Dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise InvalidRequest(f"{what} must be a list with at least one message")
    out = []
    for i, message in enumerate(value):
        if not isinstance(message, dict):
            raise InvalidRequest(f"{what}[{i}] must be an object, got {shown(message)}")
        out.append({"role": text(message.get("role", "user"), f"{what}[{i}].role"), "content": content(message.get("content"), f"{what}[{i}].content")})
    return out


def token_ids(value: Any, what: str = "prompt_token_ids") -> List[int]:
    if not isinstance(value, list):
        raise InvalidRequest(f"{what} must be a list of integers, got {shown(value)}")
    for i, t in enumerate(value):
        if type(t) is not int:  # a bool is an int for isinstance
            raise InvalidRequest(f"{what} must be a list of integers, got {shown(t)} at position {i}")
    return value


@dataclass
class Options:
    """The parameters that all APIs share."""

    max_tokens: int
    stream: bool
    stops: Tuple[str, ...]
    sampling: Dict[str, Any] = field(default_factory=dict)  # arguments of the engine's `generate`


# Below this the division of the logits overflows in FP32. The best token has all the probability long before.
COLDEST = 1e-4


def options(req: Dict[str, Any], length_keys: Sequence[str], stop_key: str, max_draft_k: int, defaults: SamplingConfig) -> Options:
    """`length_keys`: the names of max_tokens in this API; the first one that is there counts. `defaults`: the model's."""
    key = next((k for k in length_keys if k in req), length_keys[0])
    temperature = number(req, "temperature", defaults.temperature, 0.0, 2.0)
    try:
        stops = normalize_stop_strings(req.get(stop_key))
    except ValueError as exc:
        raise InvalidRequest(str(exc)) from None
    seed: Optional[int] = integer(req, "seed", 0, -(1 << 63), (1 << 63) - 1) if "seed" in req else None
    for name in ("model", "user"):
        if name in req:
            text(req[name], name)
    top_lp = -1
    if "logprobs" in req or "top_logprobs" in req:
        raw_lp = req.get("logprobs")
        if isinstance(raw_lp, bool):
            if raw_lp:
                top_lp = integer(req, "top_logprobs", 0, 0, 20)
            elif "top_logprobs" in req:
                raise InvalidRequest("top_logprobs cannot be set when logprobs is false")
        elif isinstance(raw_lp, int):
            # OpenAI /v1/completions style integer logprobs: 0..20
            if not 0 <= raw_lp <= 20:
                raise InvalidRequest(f"logprobs must be from 0 to 20, got {shown(raw_lp)}")
            top_lp = int(raw_lp)
        elif raw_lp is not None:
            raise InvalidRequest(f"logprobs must be true, false, or an integer 0..20, got {shown(raw_lp)}")
        elif "top_logprobs" in req:
            top_lp = integer(req, "top_logprobs", 0, 0, 20)
    return Options(
        max_tokens=integer(req, key, 512, 1, 1 << 31),
        stream=flag(req, "stream", False),
        stops=stops,
        sampling={
            "temperature": temperature if temperature >= COLDEST else 0.0,
            "top_k": max(0, integer(req, "top_k", defaults.top_k, -1, 1 << 31)),  # -1 turns it off as 0 does
            "top_p": number(req, "top_p", defaults.top_p, 0.0, 1.0),
            "min_p": number(req, "min_p", defaults.min_p, 0.0, 1.0),
            "seed": seed,
            "spec_k": integer(req, "spec_k", -1, -1, max_draft_k),
            "prefix_reuse": flag(req, "prefix_reuse", True),
            "top_logprobs": top_lp,
        },
    )


def finite(value: str, what: str) -> float:
    """A number of the line protocol."""
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise InvalidRequest(f"{what} must be a finite number of at least 0, got {shown(value)}")
    return out
