# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Cardless CPU tests for ttx.bundle/v1 bundle management and OpenAI tool calling."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ttmx.api.tools import (
    extract_reasoning,
    parse_assistant_output,
    prepare_messages_with_tools,
    validate_tool_choice_param,
    validate_tools_param,
)
from ttmx.core.bundles import (
    build_bundle_serve_cmd,
    list_bundles,
    list_catalog,
    load_bundle_manifest,
    load_synced_catalog,
    lookup_catalog,
    remove_bundle,
    repo_id_to_dirname,
    resolve_bundle,
    sync_hf_catalog,
)


def test_bundles() -> None:
    with tempfile.TemporaryDirectory() as td:
        cache = Path(td)
        bdir = cache / repo_id_to_dirname("Lottolabs/DiffusionGemma-26B-A4B-TT-Baremetal-P150")
        (bdir / "runtime").mkdir(parents=True)
        (bdir / "runtime" / "libdg_regen.so").write_bytes(b"ELF")
        (bdir / "tt-bundle.yaml").write_text(
            """spec: ttx.bundle/v1
name: diffusiongemma-26b-a4b-it
kind: baremetal
arch: blackhole
devices: 1
topology: P150
max_model_len: 262144
weights:
  repo_id: google/diffusiongemma-26B-A4B-it
runtime:
  binary: runtime/libdg_regen.so
serve:
  command:
    - "{bundle_dir}/run.sh"
    - --host
    - "{host}"
    - --port
    - "{port}"
  ctx_flag: --max-ctx
""",
            encoding="utf-8",
        )
        m = load_bundle_manifest(bdir)
        assert m.spec == "ttx.bundle/v1"
        assert m.name == "diffusiongemma-26b-a4b-it"
        assert m.max_model_len == 262144
        assert m.is_diffusion is True
        assert m.weights_repo_id == "google/diffusiongemma-26B-A4B-it"

        listed = list_bundles(cache)
        assert len(listed) == 1 and listed[0].name == m.name

        r1 = resolve_bundle("Lottolabs/DiffusionGemma-26B-A4B-TT-Baremetal-P150", cache_dir=cache)
        assert r1 is not None and r1.bundle_dir == bdir.resolve()
        r2 = resolve_bundle("diffusiongemma-26b-a4b-it", cache_dir=cache)
        assert r2 is not None and r2.bundle_dir == bdir.resolve()
        r3 = resolve_bundle(str(bdir), cache_dir=cache)
        assert r3 is not None and r3.bundle_dir == bdir.resolve()

        cmd = build_bundle_serve_cmd(m, host="0.0.0.0", port=18098, max_ctx=131072)
        assert cmd == [str(bdir.resolve() / "run.sh"), "--host", "0.0.0.0", "--port", "18098", "--max-ctx", "131072"]

        assert remove_bundle("diffusiongemma-26b-a4b-it", cache_dir=cache) is True
        assert list_bundles(cache) == []

        # Community tt-regen/v1 bundle (run.sh + PROVENANCE.json, no tt-bundle.yaml)
        rdir = cache / repo_id_to_dirname("moconnor/dory2.0-4b-p150-regen")
        rdir.mkdir(parents=True)
        (rdir / "run.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        (rdir / "PROVENANCE.json").write_text(json.dumps({"hardware": "1x Blackhole P150"}), encoding="utf-8")
        rm = resolve_bundle("dory2-4b-p150", cache_dir=cache)
        assert rm is not None and rm.spec == "tt-regen/v1" and rm.topology == "P150"
        assert build_bundle_serve_cmd(rm, host="127.0.0.1", port=20000) == [
            str(rdir.resolve() / "run.sh"), "--host", "127.0.0.1", "--port", "20000",
        ]
        assert lookup_catalog("qwen4-35b-p150") is not None
        assert lookup_catalog("qwen4-35b-p150").repo_id == "tt-hous/qwen4-35b-a3b-p150-regen"
        assert lookup_catalog("qwen4-35b-p150").weights_repo_id == "tt-hous/Qwen4-35B-A3B-p150-ttq"
        assert lookup_catalog("qwen3.8-flash-next-qb2").repo_id == "apbernalTT/qwen3.8-flash-next-qb2-regen"
        assert lookup_catalog("qwen3.8-flash-next-qb2").weights_repo_id == "apbernalTT/Qwen3.8-Flash-Next-QB2-ttq"
        assert lookup_catalog("gpt-oss-120b-blackhole-fast").group == "official-catalog"
        assert lookup_catalog("xylo-qwen4-35b-a3b").group == "community-xylolabs"

        assert len(list_catalog(cache, group="baremetal-regen")) >= 13
        assert len(list_catalog(cache, group="official-catalog")) >= 10
        assert len(list_catalog(cache, group="community-xylolabs")) >= 15

        # Mocked HF Hub sync test (no network required)
        def fake_fetch(url: str):
            if "filter=regen" in url:
                return [{"id": "moconnor/qwen4-35b-a3b-qb2-regen", "tags": ["regen"], "downloads": 100}]
            if "author=tt-hous" in url:
                return [{"id": "tt-hous/new-experimental-regen", "tags": ["regen"], "downloads": 5}]
            return []

        sync_out = cache / "hf-catalog.json"
        rep = sync_hf_catalog(cache_dir=cache, out_path=sync_out, authors=("tt-hous",), fetcher=fake_fetch)
        assert rep["total"] == 2
        assert rep["new_count"] == 1
        assert len(load_synced_catalog(path=sync_out)) == 2


def test_tools_and_reasoning() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }
    ]
    assert validate_tools_param(tools) is None
    assert validate_tools_param("bad") is not None
    assert validate_tool_choice_param("auto") is None
    assert validate_tool_choice_param({"type": "function", "function": {"name": "get_weather"}}) is None
    assert validate_tool_choice_param("invalid") is not None

    msgs = [
        {"role": "user", "content": "Weather in Austin?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Austin"}'}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "78F sunny"},
    ]
    norm = prepare_messages_with_tools(msgs, tools=tools, tool_choice="auto")
    assert norm[0]["role"] == "system" and "get_weather" in norm[0]["content"]
    assert "<tool_call>" in norm[2]["content"]
    assert "<tool_response" in norm[3]["content"]

    # Reasoning extraction
    r, c = extract_reasoning("<think>step 1</think>439")
    assert r == "step 1" and c == "439"
    r2, c2 = extract_reasoning("thought\nLet me compute 17*24+31.\n\n439")
    assert r2 == "Let me compute 17*24+31." and c2 == "439"

    # Qwen/Hermes <tool_call> parsing
    p1 = parse_assistant_output(
        '<think>need weather</think><tool_call>{"name": "get_weather", "arguments": {"city": "Austin"}}</tool_call>',
        tools=tools,
    )
    assert p1.reasoning_content == "need weather"
    assert len(p1.tool_calls) == 1
    assert p1.tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(p1.tool_calls[0]["function"]["arguments"]) == {"city": "Austin"}
    assert p1.finish_reason() == "tool_calls"

    # Gemma 4 / DiffusionGemma native call:func{...} parsing
    p2 = parse_assistant_output('thought\nCalling weather\n\n<|call:get_weather{city:"Austin"}<|>', tools=tools)
    assert p2.reasoning_content == "Calling weather"
    assert len(p2.tool_calls) == 1
    assert p2.tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(p2.tool_calls[0]["function"]["arguments"]) == {"city": "Austin"}

    # Bare JSON fallback when tools are provided
    p3 = parse_assistant_output('```json\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n```', tools=tools)
    assert len(p3.tool_calls) == 1 and json.loads(p3.tool_calls[0]["function"]["arguments"]) == {"city": "Tokyo"}


if __name__ == "__main__":
    test_bundles()
    test_tools_and_reasoning()
    print("BUNDLES AND TOOLS CPU TESTS PASSED")
