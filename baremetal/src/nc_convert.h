// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>

#include "nc_ttq.h"

namespace nc {

enum class ConvertMode : uint32_t {
    TextBackbone = 0u,
    MtpSidecar = 1u,
    DraftLmHead = 2u,
    // --- S6_VISION ---
    VisionSidecar = 3u,
    // --- /S6_VISION ---
};

struct ConvertOptions {
    std::string hf_dir;
    std::string out_path;
    ConvertMode mode = ConvertMode::TextBackbone;
    TtqFormat expert_fmt = TtqFormat::BFP8_STRIP;
    TtqFormat dense_fmt = TtqFormat::BFP8_STRIP;
    TtqFormat lmhead_fmt = TtqFormat::BFP8_STRIP;
    // Granular per-projection overrides (0 = inherit expert_fmt / dense_fmt; 3 = BFP8, 4 = BFP4):
    uint32_t exp_w1_fmt = 0u;
    uint32_t exp_w2_fmt = 0u;
    uint32_t gdp_qkv_fmt = 0u;
    uint32_t gdp_wo_fmt = 0u;
    uint32_t dsa_fmt = 0u;
    uint32_t dense_ffn_fmt = 0u;
    uint32_t shared_ffn_fmt = 0u;
    uint32_t latent_fmt = 0u;
    uint32_t threads = 16u;
    bool verify_spotcheck = true;
};

void convert_hf_to_ttq(const ConvertOptions &opts);

} // namespace nc
