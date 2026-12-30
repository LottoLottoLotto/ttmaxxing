// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Production OpenAI-Compatible Multimodal Serving Stack for NemoChonk-Nano-95B-A7B-Preview on QuietBox 2.
#pragma once

#include <cstdint>
#include <string>

namespace nc {

struct NcServeConfig {
    std::string host = "0.0.0.0";
    uint16_t port = 8000u;
    std::string model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    std::string mode = "performance"; // "performance" (P* Tier 1b default) or "accuracy" (Tier 3 All-BFP8)
    std::string model_dir;
    std::string hf_dir;
    std::string ttq_path;
    std::string mtp_ttq_path;
    std::string draft_lmh_ttq_path;
    std::string vision_ttq_path;
    std::string tekken_path;
    uint32_t max_batch = 8u;
    uint32_t kv_pages = 0u; // 0=full runtime KV pool (6144 pages = 1,572,864 KV tokens); >=4 clamps pool
    uint32_t media_threads = 4u;
    uint32_t idle_stage1_sec = 5u;
    uint32_t idle_stage2_sec = 30u;
    uint32_t spec_r = 0u;              // 0=adaptive (B=1 -> 4, B>=2 -> spec_r_batch); 1..4=fixed override
    uint32_t spec_r_batch = 2u;        // adaptive R when B >= 2 and spec_r == 0 (default: 2)
    uint32_t prefill_quantum = 4096u;  // max prefill tokens per turn while decoding slots are active (1 hardware chunk)
    uint32_t decode_steps_per_pf = 1u; // decode steps executed per prefill turn when both are active
    uint32_t decode_tail_max = 24u;    // max remaining tail tokens routed to fast DecodeB1 prefill (<8K; >=8K scales to 64)
    bool decode_tail_max_explicit = false;
    int fault_exit_delay_ms = 5000;    // grace window (ms) before exit 2 on fatal device fault (0=immediate, <0=stay up)
    bool enable_mtp = true;
    bool enable_vision = true;
    bool use_draft_bfp4 = true;
    bool enable_prefix_cache = true;
};

int run_nc_serve_cli(int argc, char **argv);

} // namespace nc
