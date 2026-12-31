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

        # TT-NN v6 thin bundle (tt_kernel_manifest.json + bundle_config.json + run.sh + install.sh)
        v6dir = cache / repo_id_to_dirname("Xylolabs/Ornith-1.5-9B-tt-model")
        v6dir.mkdir(parents=True)
        (v6dir / "run.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        (v6dir / "install.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        (v6dir / "tt_kernel_manifest.json").write_text(
            json.dumps({
                "schema_version": "6",
                "name": "ornith-1.5-9b-tt-model",
                "arch": "blackhole",
                "device_count": 1,
                "weights": {"repo_id": "Xylolabs/Ornith-1.5-9B-Tenstorrent-Tensix"},
                "mesh": {"devices": 1, "topology": "P150"},
                "resources": {"max_model_len": 4224, "max_num_seqs": 1},
            }),
            encoding="utf-8",
        )
        (v6dir / "bundle_config.json").write_text(
            json.dumps({"engine": "tensix-runner", "max_seq": 4224, "chips": 1, "mesh_topology": "P150"}),
            encoding="utf-8",
        )
        v6m = resolve_bundle("xylo-ornith-1.5-9b", cache_dir=cache)
        assert v6m is not None and v6m.spec == "tt-model/v6" and v6m.kind == "ttnn"
        assert v6m.max_model_len == 4224 and v6m.needs_install is True
        assert build_bundle_serve_cmd(v6m, host="127.0.0.1", port=18099, max_ctx=4224) == [
            str(v6dir.resolve() / "run.sh"), "--host", "127.0.0.1", "--port", "18099", "--max-model-len", "4224",
        ]

        # Official v5.1 OCI container bundle (tt_kernel_manifest.json + image/, no run.sh)
        v5dir = cache / repo_id_to_dirname("tt-hous/kev-9b")
        (v5dir / "image").mkdir(parents=True)
        (v5dir / "tt_kernel_manifest.json").write_text(
            json.dumps({
                "schema_version": "5.1",
                "name": "kev-9b",
                "arch": "blackhole",
                "device_count": 1,
                "weights": {"repo_id": "Qwen/Qwen3.5-9B-Base"},
                "container": {"kind": "tt-dit-server", "image": {"tag": "tt-model/kev-9b:abc"}},
            }),
            encoding="utf-8",
        )
        v5m = resolve_bundle("kev-9b", cache_dir=cache)
        assert v5m is not None and v5m.spec == "tt-model/v5.1" and v5m.kind == "tt-model-container"
        assert v5m.weights_repo_id == "Qwen/Qwen3.5-9B-Base" and v5m.serve_command == []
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

    # Qwen3.5 / Qwen4 native XML <function=...><parameter=...>...</parameter></function> tool call
    p4 = parse_assistant_output(
        "<tool_call><tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n"
        "<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>",
        tools=tools,
    )
    assert len(p4.tool_calls) == 1
    assert p4.tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(p4.tool_calls[0]["function"]["arguments"]) == {"city": "Tokyo", "unit": "celsius"}
    assert p4.content is None


def test_vmx_logprob_gate_and_spec_controller() -> None:
    from ttmx.core.eval_stats import LogprobToken, compare_logprob_asks, compare_logprob_sequences
    from ttmx.core.spec_stats import AdaptiveSpecController

    # 1. Symmetric near-tie tolerance: 0.08-nat tie flip is NOT a divergence; 1.4-nat flip IS a divergence
    seq_a = [
        LogprobToken("The", -0.05, (("The", -0.05), ("A", -3.20))),
        LogprobToken("answer", -0.68, (("answer", -0.68), ("result", -0.74))),
    ]
    seq_b_tie = [
        LogprobToken("The", -0.06, (("The", -0.06), ("A", -3.18))),
        LogprobToken("result", -0.69, (("result", -0.69), ("answer", -0.73))),
    ]
    c_tie = compare_logprob_sequences(seq_a, seq_b_tie, near_tie_nats=0.25)
    assert c_tie["is_near_tie"] is True and c_tie["diverged"] is False

    seq_b_div = [
        LogprobToken("The", -0.06, (("The", -0.06), ("A", -3.18))),
        LogprobToken("banana", -0.10, (("banana", -0.10), ("answer", -2.50))),
    ]
    c_div = compare_logprob_sequences(seq_a, seq_b_div, near_tie_nats=0.25)
    assert c_div["diverged"] is True and c_div["is_near_tie"] is False

    # Two-ask cache alignment: fresh differs slightly, cached ask matches 0.0
    asks_cmp = compare_logprob_asks(
        [[seq_a, seq_a], [seq_a, seq_a], [seq_a, seq_a]],
        [[seq_b_div, seq_a], [seq_b_tie, seq_a], [seq_a, seq_a]],
    )
    assert asks_cmp["agree"] is True and asks_cmp["score"] == 0.0 and asks_cmp["diverged_fraction"] == 0.0

    # 2. AdaptiveSpecController: drops to K*=0 under 0-accept regime, then re-probes on </think> (248069)
    ctrl = AdaptiveSpecController(max_k=7, probe_interval=4, regime_reset_tokens=(248069,))
    assert ctrl.choose_k() == 7  # initial optimistic probe
    for _ in range(6):
        ctrl.observe_spec_step(7, 0, total_ms=15.0, draft_ms=3.0, verify_ms=11.0)
    assert ctrl.choose_k() == 0  # high-entropy regime -> plain decode wins!
    for _ in range(4):
        ctrl.observe_plain_step(step_ms=9.1, emitted_tokens=(100,))
    assert ctrl.choose_k() == 3  # periodic low-cost probe after probe_interval=4!
    ctrl.observe_spec_step(3, 0, total_ms=12.0, draft_ms=2.8, verify_ms=9.2)
    assert ctrl.choose_k() == 0
    # Emit </think> -> immediate regime reset back to full K=7 speculation!
    ctrl.observe_plain_step(step_ms=9.1, emitted_tokens=(248069,))
    assert ctrl.regime_resets == 1 and ctrl.choose_k() == 7


if __name__ == "__main__":
    from ttmx.core.registry import default_registry

    assert "qwen4_baremetal" in {m.name for m in default_registry().list_models()}
    test_bundles()
    test_tools_and_reasoning()
    test_vmx_logprob_gate_and_spec_controller()
    print("BUNDLES AND TOOLS CPU TESTS PASSED")
