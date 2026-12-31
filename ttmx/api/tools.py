# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""OpenAI tool-calling (tools / tool_choice / tool_calls) and reasoning_content parser for ttmx."""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class ParsedAssistantOutput:
    content: Optional[str]
    reasoning_content: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)

    def finish_reason(self, default_reason: str = "stop") -> str:
        return "tool_calls" if self.tool_calls else default_reason


def validate_tools_param(tools: Any) -> Optional[str]:
    """Return error string if OpenAI `tools` payload is malformed, else None."""
    if tools is None:
        return None
    if not isinstance(tools, list):
        return "invalid parameter: tools must be a list"
    for i, item in enumerate(tools):
        if not isinstance(item, dict):
            return f"invalid parameter: tools[{i}] must be an object"
        if item.get("type") != "function":
            return f"invalid parameter: tools[{i}].type must be 'function'"
        fn = item.get("function")
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
            return f"invalid parameter: tools[{i}].function.name must be a non-empty string"
    return None


def validate_tool_choice_param(tool_choice: Any) -> Optional[str]:
    """Return error string if OpenAI `tool_choice` payload is malformed, else None."""
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        if tool_choice in ("auto", "none", "required"):
            return None
        return f"invalid parameter: tool_choice must be 'auto', 'none', 'required', or an object, got {tool_choice!r}"
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function":
            fn = tool_choice.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
                return None
        return "invalid parameter: tool_choice object must be {'type': 'function', 'function': {'name': '...'}}"
    return "invalid parameter: tool_choice must be string or object"


def format_tools_system_block(tools: Sequence[Dict[str, Any]], tool_choice: Any = None) -> str:
    """Build a model-agnostic system prompt block describing available tools."""
    if not tools or tool_choice == "none":
        return ""
    defs = []
    for t in tools:
        fn = t.get("function", {})
        defs.append({
            "type": "function",
            "function": {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            },
        })
    lines = [
        "# Tools",
        "You may call one or more functions to assist with the user query.",
        "Available functions (JSON schema):",
        "<tools>",
        "\n".join(json.dumps(d, ensure_ascii=False) for d in defs),
        "</tools>",
        "For each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:",
        '<tool_call>{"name": "<function-name>", "arguments": <args-json-object>}</tool_call>',
    ]
    if tool_choice == "required":
        lines.append("You MUST call at least one of the available functions.")
    elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        forced = tool_choice["function"]["name"]
        lines.append(f'You MUST call the function "{forced}".')
    return "\n".join(lines)


def prepare_messages_with_tools(
    messages: Sequence[Dict[str, Any]],
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    tool_choice: Any = None,
) -> List[Dict[str, Any]]:
    """Normalize OpenAI messages (including `role: tool` and `assistant.tool_calls`) and inject tool defs."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(str(part.get("text", "")))
                elif isinstance(part, str):
                    parts.append(part)
            content = "\n".join(parts)
        text = "" if content is None else str(content)

        if role == "assistant" and m.get("tool_calls"):
            tc_blocks = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                args_raw = fn.get("arguments", "{}")
                try:
                    args_obj = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                except Exception:
                    args_obj = args_raw
                tc_blocks.append(
                    "<tool_call>" + json.dumps({"name": fn.get("name", ""), "arguments": args_obj}, ensure_ascii=False) + "</tool_call>"
                )
            joined = (text + "\n" if text else "") + "\n".join(tc_blocks)
            out.append({"role": "assistant", "content": joined})
        elif role == "tool":
            name = m.get("name") or m.get("tool_call_id") or "tool"
            out.append({"role": "user", "content": f"<tool_response name=\"{name}\">\n{text}\n</tool_response>"})
        else:
            out.append({"role": role, "content": text})

    block = format_tools_system_block(tools or [], tool_choice=tool_choice)
    if block:
        if out and out[0]["role"] == "system":
            out[0] = {"role": "system", "content": out[0]["content"] + "\n\n" + block}
        else:
            out.insert(0, {"role": "system", "content": block})
    return out


_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)
_GEMMA_THOUGHT_TAG_RE = re.compile(r"<\|thought\|>(.*?)<\|/thought\|>\s*", re.DOTALL)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_QWEN_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_QWEN_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)
_GEMMA_CALL_RE = re.compile(r"(?:<\|)?call:([A-Za-z0-9_.\-]+)\s*(\{.*?\})(?:<\|>)?", re.DOTALL)


def extract_reasoning(text: str) -> Tuple[Optional[str], str]:
    """Split reasoning/thinking prefix from final visible content."""
    if not text:
        return None, ""
    m = _THINK_TAG_RE.search(text)
    if m:
        reasoning = m.group(1).strip()
        rest = (text[: m.start()] + text[m.end() :]).strip()
        return (reasoning or None), rest

    m2 = _GEMMA_THOUGHT_TAG_RE.search(text)
    if m2:
        reasoning = m2.group(1).strip()
        rest = (text[: m2.start()] + text[m2.end() :]).strip()
        return (reasoning or None), rest

    # DiffusionGemma / Gemma 4 decoded format: "thought\n<reasoning>\n\n<answer>" or "thought\n<answer>"
    if text.startswith("thought\n"):
        body = text[len("thought\n"):]
        if "\n\n" in body:
            first, _, rest = body.partition("\n\n")
            if rest.strip():
                return first.strip() or None, rest.strip()
        return None, body.strip()

    return None, text


def _parse_gemma_kv_args(raw_braces: str) -> Dict[str, Any]:
    """Parse JSON or Gemma-style {key:"val", num:42} object into a dict."""
    try:
        obj = json.loads(raw_braces)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Convert unquoted keys `{city:"NYC", unit:"C"}` -> `{"city":"NYC", "unit":"C"}`
    quoted = re.sub(r'([{\[,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)', r'\1"\2"\3', raw_braces)
    try:
        obj = json.loads(quoted)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return {"raw": raw_braces}


def _make_tool_call(name: str, arguments: Any) -> Dict[str, Any]:
    if isinstance(arguments, str):
        try:
            json.loads(arguments)
            arg_str = arguments
        except Exception:
            arg_str = json.dumps({"raw": arguments}, ensure_ascii=False)
    else:
        arg_str = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
    return {
        "id": f"call_{uuid.uuid4().hex[:16]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": arg_str,
        },
    }


def parse_assistant_output(
    raw_text: str,
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    parse_reasoning: bool = True,
) -> ParsedAssistantOutput:
    """Parse raw model output into OpenAI content, reasoning_content, and tool_calls."""
    allowed_names = {
        t["function"]["name"]
        for t in (tools or [])
        if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")
    }

    reasoning: Optional[str] = None
    body = raw_text
    if parse_reasoning:
        reasoning, body = extract_reasoning(raw_text)

    tool_calls: List[Dict[str, Any]] = []
    cleaned = body

    # 1. Standard <tool_call>{...}</tool_call> or Qwen3.5/Qwen4 <function=...><parameter=...> tags
    matches = list(_TOOL_CALL_TAG_RE.finditer(cleaned))
    if matches:
        for m in matches:
            blob = re.sub(r"^(?:<tool_call>\s*)+", "", m.group(1).strip())
            parsed_json = False
            try:
                obj = json.loads(blob)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    fname = obj["name"].strip()
                    if not allowed_names or fname in allowed_names:
                        tool_calls.append(_make_tool_call(fname, obj.get("arguments", {})))
                    parsed_json = True
            except Exception:
                pass
            if not parsed_json:
                for fm in _QWEN_FUNC_RE.finditer(blob):
                    fname = fm.group(1).strip()
                    if allowed_names and fname not in allowed_names:
                        continue
                    fbody = fm.group(2)
                    fargs: Dict[str, Any] = {}
                    for pm in _QWEN_PARAM_RE.finditer(fbody):
                        pk = pm.group(1).strip()
                        pv = pm.group(2)
                        if pv.startswith("\n"):
                            pv = pv[1:]
                        if pv.endswith("\n"):
                            pv = pv[:-1]
                        try:
                            fargs[pk] = json.loads(pv)
                        except Exception:
                            fargs[pk] = pv
                    tool_calls.append(_make_tool_call(fname, fargs))
        if tool_calls:
            cleaned = _TOOL_CALL_TAG_RE.sub("", cleaned)
            cleaned = cleaned.replace("<tool_call>", "").replace("</tool_call>", "").strip()

    # 2. Gemma 4 / DiffusionGemma native call:func{...} syntax
    if not tool_calls:
        gmatches = list(_GEMMA_CALL_RE.finditer(cleaned))
        if gmatches:
            for m in gmatches:
                fname = m.group(1).strip()
                if not allowed_names or fname in allowed_names:
                    args = _parse_gemma_kv_args(m.group(2))
                    tool_calls.append(_make_tool_call(fname, args))
            if tool_calls:
                cleaned = _GEMMA_CALL_RE.sub("", cleaned).strip()

    # 3. Bare JSON object {"name": "...", "arguments": {...}} when tools were explicitly requested
    if not tool_calls and allowed_names:
        stripped = cleaned.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.DOTALL).strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict) and obj.get("name") in allowed_names:
                    tool_calls.append(_make_tool_call(obj["name"], obj.get("arguments", {})))
                    cleaned = ""
            except Exception:
                pass

    final_content: Optional[str] = cleaned if cleaned else (None if tool_calls else "")
    return ParsedAssistantOutput(content=final_content, reasoning_content=reasoning, tool_calls=tool_calls)
