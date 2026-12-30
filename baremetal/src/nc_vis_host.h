// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage 6 Vision Encoder host-side weight uploader (SP=4 & TP=4, BF16 & BFP8 64x64),
// 2D RoPE precomputer, overlay_vision trampoline bundle setup, and encode_vision() runtime.
// Included inside src/nc_runtime.cpp under # --- S6_VISION ---.
#pragma once

#include <cmath>
#include "nc_vis_ops.h"

namespace nc {

static inline uint32_t vis_pad64(size_t n) {
    return uint32_t((n + 63u) & ~size_t(63u));
}
static inline uint64_t vis_pad64_u64(uint64_t n) {
    return (n + 63ull) & ~63ull;
}

static const uint8_t kBriscNcVisBin[] = {
#include "brisc_nc_vis.inc"
};
static const uint8_t kNcriscNcVisBin[] = {
#include "ncrisc_nc_vis.inc"
};
static const uint8_t kTriscNcVis0Bin[] = {
#include "trisc_nc_vis_0.inc"
};
static const uint8_t kTriscNcVis1Bin[] = {
#include "trisc_nc_vis_1.inc"
};
static const uint8_t kTriscNcVis2Bin[] = {
#include "trisc_nc_vis_2.inc"
};

static inline std::vector<float> build_vis_2d_rope_table() {
    constexpr uint32_t kMaxGrid = 110u;
    constexpr uint32_t kHeadDim = 128u;
    constexpr double kTheta = 10000.0;
    double freqs[64];
    for (uint32_t i = 0u; i < 64u; ++i) {
        freqs[i] = 1.0 / std::pow(kTheta, double(2u * i) / double(kHeadDim));
    }
    // Layout matching ncrisc_nc_vis.cpp: cs_h[110][64] FP32 + cs_w[110][64] FP32 = 14,080 floats (56,320 B)
    std::vector<float> tbl(2u * kMaxGrid * 64u, 0.0f);
    float *cs_h = tbl.data();
    float *cs_w = tbl.data() + kMaxGrid * 64u;
    for (uint32_t p = 0u; p < kMaxGrid; ++p) {
        for (uint32_t k = 0u; k < 32u; ++k) {
            const double ah = double(p) * freqs[2u * k];
            cs_h[p * 64u + 2u * k + 0u] = float(std::cos(ah));
            cs_h[p * 64u + 2u * k + 1u] = float(std::sin(ah));
            const double aw = double(p) * freqs[2u * k + 1u];
            cs_w[p * 64u + 2u * k + 0u] = float(std::cos(aw));
            cs_w[p * 64u + 2u * k + 1u] = float(std::sin(aw));
        }
    }
    return tbl;
}

// Pack BF16 [N, K_pad] (from raw BF16 [N, K_raw], optional PatchMerger [D_in, 4] -> [4, D_in] perm) into 64x64 BF16!
static void upload_vis_64x64_bf16(TtQb2Session &sess, size_t r, const uint16_t *src_bf16, uint32_t rows,
                                  uint32_t src_cols, uint32_t k_pad, uint32_t dram_base, int merger_mode,
                                  uint32_t chip_rank) {
    const uint32_t n_blocks = rows >> 6;
    const uint32_t k_blocks = k_pad >> 6;
    const uint32_t sf = vis_gemm64_step_faces(k_blocks);
    const uint32_t k_steps = (k_blocks * 4u) / sf;
    const uint32_t w_blk_b = sf * 2048u; // 4 faces x 16x16 x 2 B = 2048 B per face-step
    const uint32_t row_blk_b = k_steps * w_blk_b;

    std::array<std::vector<uint8_t>, 8> ch_buf;
    std::vector<uint8_t> blk_row(row_blk_b);
    for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
        const uint32_t ch = nb & 7u;
        for (uint32_t ks = 0u; ks < k_steps; ++ks) {
            auto *dst = (uint16_t *)(blk_row.data() + size_t(ks) * w_blk_b);
            for (uint32_t f = 0u; f < sf; ++f) {
                const uint32_t k0 = (ks * sf + f) * 16u;
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    for (uint32_t ki = 0u; ki < 16u; ++ki) {
                        const uint32_t k = k0 + ki;
                        for (uint32_t ni = 0u; ni < 16u; ++ni) {
                            const uint32_t row = nb * 64u + fc * 16u + ni;
                            uint16_t val = 0u;
                            if (merger_mode == 1) {
                                // SP=4: permute [D_in, 4] -> [sub_p=0..3, D_in=0..2047]
                                const uint32_t sp_i = k >> 11;
                                const uint32_t d_in = k & 2047u;
                                val = src_bf16[size_t(row) * src_cols + d_in * 4u + sp_i];
                            } else if (merger_mode == 2) {
                                // TP=4: chip_rank owns sub_p = chip_rank
                                val = src_bf16[size_t(row) * src_cols + k * 4u + chip_rank];
                            } else if (k < src_cols) {
                                val = src_bf16[size_t(row) * src_cols + k];
                            }
                            dst[((f * 4u + fc) * 16u + ki) * 16u + ni] = val;
                        }
                    }
                }
            }
        }
        const size_t pos = ch_buf[ch].size();
        ch_buf[ch].resize(pos + row_blk_b);
        std::memcpy(ch_buf[ch].data() + pos, blk_row.data(), row_blk_b);
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) {
            sess.write_dram(r, ch, dram_base, ch_buf[ch].data(), ch_buf[ch].size());
        }
    }
}

static void upload_vis_64x64_bfp8_row(TtQb2Session &sess, size_t r, const TtqReader &rd, const TtqEntry &e,
                                      uint32_t row_strip0, uint32_t n_strips, uint32_t dram_base,
                                      uint32_t dst_nb0 = 0u) {
    const uint32_t k_blocks = e.cols >> 6;
    const uint32_t sf = vis_gemm64_step_faces(k_blocks);
    const uint32_t w_blk_b = sf * 1088u;
    const uint32_t exp_blk_b = sf * 64u;
    const uint32_t k_tiles = e.cols >> 4;
    const uint32_t k_steps = k_tiles / sf;
    const uint32_t sb = strip_bytes_for_cols(e.cols, TtqFormat::BFP8_STRIP);
    const uint32_t n_blocks = n_strips >> 2;

    std::vector<uint8_t> raw(size_t(n_strips) * sb);
    rd.read_slice(e, uint64_t(row_strip0) * sb, raw.data(), raw.size(), false);

    std::array<std::vector<uint8_t>, 8> ch_buf;
    std::array<uint32_t, 8> ch_first{};
    ch_first.fill(0xFFFFFFFFu);
    const uint32_t row_blk_b = k_steps * w_blk_b;
    std::vector<uint8_t> blk_row(row_blk_b);

    for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
        const uint32_t dst_nb = dst_nb0 + nb;
        const uint32_t ch = dst_nb & 7u;
        const uint32_t ch_b = dst_nb >> 3;
        if (ch_first[ch] == 0xFFFFFFFFu) {
            ch_first[ch] = ch_b;
        }
        const uint8_t *sp[4] = {raw.data() + size_t(nb * 4u + 0u) * sb, raw.data() + size_t(nb * 4u + 1u) * sb,
                                raw.data() + size_t(nb * 4u + 2u) * sb, raw.data() + size_t(nb * 4u + 3u) * sb};
        for (uint32_t ks = 0u; ks < k_steps; ++ks) {
            uint8_t *blk = blk_row.data() + size_t(ks) * w_blk_b;
            uint8_t *exp_dst = blk;
            uint8_t *dat_dst = blk + exp_blk_b;
            for (uint32_t f = 0u; f < sf; ++f) {
                const uint32_t kt = ks * sf + f;
                const uint32_t chunk = kt >> 7;
                const uint32_t lt = kt & 127u;
                const uint32_t ct = std::min(128u, k_tiles - (chunk << 7));
                const size_t chunk_off = size_t(chunk << 7) * 272u;
                const size_t e_off = chunk_off + size_t(lt) * 16u;
                const size_t d_off = chunk_off + size_t(ct) * 16u + size_t(lt) * 256u;
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    const uint32_t z = f * 4u + fc;
                    std::memcpy(exp_dst + size_t(z) * 16u, sp[fc] + e_off, 16u);
                    std::memcpy(dat_dst + size_t(z) * 256u, sp[fc] + d_off, 256u);
                }
            }
        }
        const size_t pos = ch_buf[ch].size();
        ch_buf[ch].resize(pos + row_blk_b);
        std::memcpy(ch_buf[ch].data() + pos, blk_row.data(), row_blk_b);
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) {
            sess.write_dram(r, ch, uint64_t(dram_base) + uint64_t(ch_first[ch]) * row_blk_b, ch_buf[ch].data(),
                            ch_buf[ch].size());
        }
    }
}

static void upload_vis_64x64_bfp8_col(TtQb2Session &sess, size_t r, const TtqReader &rd, const TtqEntry &e,
                                      uint32_t col_tile0, uint32_t out_k_tiles, uint32_t dram_base) {
    const uint32_t k_blocks = out_k_tiles >> 2;
    const uint32_t sf = vis_gemm64_step_faces(k_blocks);
    const uint32_t w_blk_b = sf * 1088u;
    const uint32_t exp_blk_b = sf * 64u;
    const uint32_t full_k_tiles = e.cols >> 4;
    const uint32_t k_steps = out_k_tiles / sf;
    const uint32_t n_strips = e.padded_rows >> 4;
    const uint32_t n_blocks = n_strips >> 2;
    const uint32_t sb = strip_bytes_for_cols(e.cols, TtqFormat::BFP8_STRIP);

    std::vector<uint8_t> raw(size_t(n_strips) * sb);
    rd.read_slice(e, 0u, raw.data(), raw.size(), false);

    std::array<std::vector<uint8_t>, 8> ch_buf;
    const uint32_t row_blk_b = k_steps * w_blk_b;
    std::vector<uint8_t> blk_row(row_blk_b);
    for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
        const uint32_t ch = nb & 7u;
        const uint8_t *sp[4] = {raw.data() + size_t(nb * 4u + 0u) * sb, raw.data() + size_t(nb * 4u + 1u) * sb,
                                raw.data() + size_t(nb * 4u + 2u) * sb, raw.data() + size_t(nb * 4u + 3u) * sb};
        for (uint32_t ks = 0u; ks < k_steps; ++ks) {
            uint8_t *blk = blk_row.data() + size_t(ks) * w_blk_b;
            uint8_t *exp_dst = blk;
            uint8_t *dat_dst = blk + exp_blk_b;
            for (uint32_t f = 0u; f < sf; ++f) {
                const uint32_t kt = col_tile0 + ks * sf + f;
                const uint32_t chunk = kt >> 7;
                const uint32_t lt = kt & 127u;
                const uint32_t ct = std::min(128u, full_k_tiles - (chunk << 7));
                const size_t chunk_off = size_t(chunk << 7) * 272u;
                const size_t e_off = chunk_off + size_t(lt) * 16u;
                const size_t d_off = chunk_off + size_t(ct) * 16u + size_t(lt) * 256u;
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    const uint32_t z = f * 4u + fc;
                    std::memcpy(exp_dst + size_t(z) * 16u, sp[fc] + e_off, 16u);
                    std::memcpy(dat_dst + size_t(z) * 256u, sp[fc] + d_off, 256u);
                }
            }
        }
        const size_t pos = ch_buf[ch].size();
        ch_buf[ch].resize(pos + row_blk_b);
        std::memcpy(ch_buf[ch].data() + pos, blk_row.data(), row_blk_b);
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) {
            sess.write_dram(r, ch, dram_base, ch_buf[ch].data(), ch_buf[ch].size());
        }
    }
}

void NcRuntime::alloc_vision_arena(const TtqReader &vrd, bool sp_mode) {
    vis_cfg_ = NcVisCfg{};
    vis_cfg_.magic = 0x56495343u;
    vis_cfg_.sp_mode = sp_mode ? 1u : 0u;

    const uint64_t vis_start_ch = arena_.ch_off[0];
    // Firmware binaries + trampoline bundle for overlay_vision (all 8 channels!)
    tramp_vis_bundle_addr_ = arena_.alloc_all8(vis_pad64(sizeof(NcTrampBundle)));
    vis_brisc_dram_addr_ = arena_.alloc_all8(vis_pad64(sizeof(kBriscNcVisBin)));
    vis_ncrisc_dram_addr_ = arena_.alloc_all8(vis_pad64(sizeof(kNcriscNcVisBin)));
    vis_trisc_dram_addr_[0] = arena_.alloc_all8(vis_pad64(sizeof(kTriscNcVis0Bin)));
    vis_trisc_dram_addr_[1] = arena_.alloc_all8(vis_pad64(sizeof(kTriscNcVis1Bin)));
    vis_trisc_dram_addr_[2] = arena_.alloc_all8(vis_pad64(sizeof(kTriscNcVis2Bin)));

    auto alloc_vis_bfp8 = [&](uint32_t n_blocks, uint32_t k_blocks) -> uint32_t {
        const uint32_t sf = vis_gemm64_step_faces(k_blocks);
        const uint32_t k_steps = (k_blocks * 4u) / sf;
        return arena_.alloc_all8(uint64_t((n_blocks + 7u) >> 3) * k_steps * sf * 1088ull);
    };
    auto alloc_vis_bf16 = [&](uint32_t n_blocks, uint32_t k_blocks) -> uint32_t {
        const uint32_t sf = vis_gemm64_step_faces(k_blocks);
        const uint32_t k_steps = (k_blocks * 4u) / sf;
        return arena_.alloc_all8(uint64_t((n_blocks + 7u) >> 3) * k_steps * sf * 2048ull);
    };

    vis_cfg_.patch_conv_addr = alloc_vis_bf16(32u, 10u);
    vis_cfg_.merger_addr = alloc_vis_bf16(32u, sp_mode ? 128u : 32u);
    vis_cfg_.adapter_in_addr = alloc_vis_bfp8(sp_mode ? 48u : 12u, 32u);
    vis_cfg_.adapter_out_addr = alloc_vis_bfp8(48u, sp_mode ? 48u : 12u);

    const uint32_t nb_qkv = sp_mode ? 96u : 24u;
    const uint32_t kb_wo = sp_mode ? 32u : 8u;
    const uint32_t nb_w13 = sp_mode ? 192u : 48u;
    const uint32_t kb_w2 = sp_mode ? 96u : 24u;
    for (uint32_t li = 0u; li < NC_VIS_NUM_LAYERS; ++li) {
        auto &ld = vis_cfg_.layers[li];
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(li) + ".";
        const bool w2_bf16 = (TtqFormat(vrd.find(p + "feed_forward.w2.weight").format) == TtqFormat::BF16);
        ld.w2_is_bf16 = w2_bf16 ? 1u : 0u;
        ld.qkv_addr = alloc_vis_bfp8(nb_qkv, 32u);
        ld.wo_addr = alloc_vis_bfp8(32u, kb_wo);
        ld.w13_addr = alloc_vis_bfp8(nb_w13, 32u);
        ld.w2_addr = w2_bf16 ? alloc_vis_bf16(32u, kb_w2) : alloc_vis_bfp8(32u, kb_w2);
    }

    // Channel-0 norms + 55 KiB 2D RoPE table (allocated inside all8-aligned block so ch0..ch7 stay synced)
    const uint64_t meta_bytes = 62ull * 8192ull + NC_VIS_ROPE_BYTES;
    const uint32_t meta_base = arena_.alloc_all8(vis_pad64_u64(meta_bytes));
    uint32_t cur = meta_base;
    vis_cfg_.ln_pre_norm_addr = cur;
    cur += 8192u;
    vis_cfg_.pre_mm_norm_addr = cur;
    cur += 8192u;
    for (uint32_t li = 0u; li < NC_VIS_NUM_LAYERS; ++li) {
        vis_cfg_.layers[li].attn_norm_addr = cur;
        cur += 8192u;
        vis_cfg_.layers[li].ffn_norm_addr = cur;
        cur += 8192u;
    }
    vis_cfg_.rope_dram_addr = cur;
    ledger_.vision_reserve_bytes = (arena_.ch_off[0] - vis_start_ch) * 8ull;
    vis_loaded_ = true;
}

void NcRuntime::upload_vision_chip(size_t r, const TtqReader &vrd) {
    const uint32_t cr = uint32_t(r);
    const bool sp = (vis_cfg_.sp_mode != 0u);
    auto pad_fw = [](const uint8_t *src, size_t len) {
        std::vector<uint8_t> out(vis_pad64(len), 0u);
        std::memcpy(out.data(), src, len);
        return out;
    };
    const auto vb = pad_fw(kBriscNcVisBin, sizeof(kBriscNcVisBin));
    const auto vn = pad_fw(kNcriscNcVisBin, sizeof(kNcriscNcVisBin));
    const std::array<std::vector<uint8_t>, 3> vt = {pad_fw(kTriscNcVis0Bin, sizeof(kTriscNcVis0Bin)),
                                                    pad_fw(kTriscNcVis1Bin, sizeof(kTriscNcVis1Bin)),
                                                    pad_fw(kTriscNcVis2Bin, sizeof(kTriscNcVis2Bin))};
    NcTrampBundle vis_bundle{};
    vis_bundle.overlay_id = NC_TRAMP_OVL_VISION;
    vis_bundle.zero_dram_addr = tramp_zero_addr_;
    vis_bundle.entry_pc = 0x00000u;
    vis_bundle.ncrisc_pc = NC_TRAMP_PC_NONE;
    vis_bundle.trisc_pc[0] = NC_TRAMP_PC_NONE;
    vis_bundle.trisc_pc[1] = NC_TRAMP_PC_NONE;
    vis_bundle.trisc_pc[2] = NC_TRAMP_PC_NONE;
    vis_bundle.num_zeros = 4u;
    vis_bundle.zeros[0] = {NC_DEC_SYNC_GO_ADDR, 64u};
    vis_bundle.zeros[1] = {NC_DEC_SYNC_ARR_ADDR, 0x0F00u};
    vis_bundle.zeros[2] = {NC_DEC_CMD_ADDR, 0x0400u};
    vis_bundle.zeros[3] = {NC_VIS_CMD_ADDR, 0x0200u};
    vis_bundle.num_loads = 5u;
    vis_bundle.loads[0] = {0x00000u, vis_brisc_dram_addr_, uint32_t(vb.size()), 0u};
    vis_bundle.loads[1] = {NC_DEC_TRISC0_ADDR, vis_trisc_dram_addr_[0], uint32_t(vt[0].size()), 0u};
    vis_bundle.loads[2] = {NC_DEC_TRISC1_ADDR, vis_trisc_dram_addr_[1], uint32_t(vt[1].size()), 0u};
    vis_bundle.loads[3] = {NC_DEC_TRISC2_ADDR, vis_trisc_dram_addr_[2], uint32_t(vt[2].size()), 0u};
    vis_bundle.loads[4] = {NC_DEC_NCRISC_ADDR, vis_ncrisc_dram_addr_, uint32_t(vn.size()), 0u};

    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        sess_.write_dram(r, ch, tramp_vis_bundle_addr_, &vis_bundle, sizeof(vis_bundle));
        sess_.write_dram(r, ch, vis_brisc_dram_addr_, vb.data(), vb.size());
        sess_.write_dram(r, ch, vis_ncrisc_dram_addr_, vn.data(), vn.size());
        for (int ti = 0; ti < 3; ++ti) {
            sess_.write_dram(r, ch, vis_trisc_dram_addr_[ti], vt[ti].data(), vt[ti].size());
        }
    }

    auto read_bf16 = [&](const std::string &name) {
        const auto &e = vrd.find(name);
        std::vector<uint16_t> buf(size_t(e.rows) * e.cols);
        vrd.read_slice(e, 0u, buf.data(), buf.size() * sizeof(uint16_t), false);
        return buf;
    };
    auto upload_f32_ch0 = [&](const std::string &name, uint32_t dst_addr) {
        const auto &e = vrd.find(name);
        std::vector<float> buf(e.rows);
        vrd.read_slice(e, 0u, buf.data(), buf.size() * sizeof(float), false);
        sess_.write_dram(r, 0u, dst_addr, buf.data(), buf.size() * sizeof(float));
    };

    const auto pc_w = read_bf16("vision_encoder.patch_conv.weight");
    upload_vis_64x64_bf16(sess_, r, pc_w.data(), 2048u, 588u, 640u, vis_cfg_.patch_conv_addr, 0, cr);
    const auto mg_w = read_bf16("patch_merger.merging_layer.weight");
    upload_vis_64x64_bf16(sess_, r, mg_w.data(), 2048u, 8192u, sp ? 8192u : 2048u, vis_cfg_.merger_addr, sp ? 1 : 2,
                          cr);

    upload_f32_ch0("vision_encoder.ln_pre.weight", vis_cfg_.ln_pre_norm_addr);
    upload_f32_ch0("pre_mm_projector_norm.weight", vis_cfg_.pre_mm_norm_addr);
    const auto rope = build_vis_2d_rope_table();
    sess_.write_dram(r, 0u, vis_cfg_.rope_dram_addr, rope.data(), rope.size() * sizeof(float));

    const auto &e_ain = vrd.find("vision_language_adapter.w_in.weight");
    const auto &e_aout = vrd.find("vision_language_adapter.w_out.weight");
    if (sp) {
        upload_vis_64x64_bfp8_row(sess_, r, vrd, e_ain, 0u, 192u, vis_cfg_.adapter_in_addr, 0u);
        upload_vis_64x64_bfp8_col(sess_, r, vrd, e_aout, 0u, 192u, vis_cfg_.adapter_out_addr);
    } else {
        upload_vis_64x64_bfp8_row(sess_, r, vrd, e_ain, cr * 48u, 48u, vis_cfg_.adapter_in_addr, 0u);
        upload_vis_64x64_bfp8_col(sess_, r, vrd, e_aout, cr * 48u, 48u, vis_cfg_.adapter_out_addr);
    }

    for (uint32_t li = 0u; li < NC_VIS_NUM_LAYERS; ++li) {
        const auto &ld = vis_cfg_.layers[li];
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(li) + ".";
        upload_f32_ch0(p + "attention_norm.weight", ld.attn_norm_addr);
        upload_f32_ch0(p + "ffn_norm.weight", ld.ffn_norm_addr);
        const auto &ewq = vrd.find(p + "attention.wq.weight");
        const auto &ewk = vrd.find(p + "attention.wk.weight");
        const auto &ewv = vrd.find(p + "attention.wv.weight");
        const auto &ewo = vrd.find(p + "attention.wo.weight");
        const auto &ew1 = vrd.find(p + "feed_forward.w1.weight");
        const auto &ew3 = vrd.find(p + "feed_forward.w3.weight");
        const auto &ew2 = vrd.find(p + "feed_forward.w2.weight");
        if (sp) {
            upload_vis_64x64_bfp8_row(sess_, r, vrd, ewq, 0u, 128u, ld.qkv_addr, 0u);
            upload_vis_64x64_bfp8_row(sess_, r, vrd, ewk, 0u, 128u, ld.qkv_addr, 32u);
            upload_vis_64x64_bfp8_row(sess_, r, vrd, ewv, 0u, 128u, ld.qkv_addr, 64u);
            upload_vis_64x64_bfp8_col(sess_, r, vrd, ewo, 0u, 128u, ld.wo_addr);
            upload_vis_64x64_bfp8_row(sess_, r, vrd, ew1, 0u, 384u, ld.w13_addr, 0u);
            upload_vis_64x64_bfp8_row(sess_, r, vrd, ew3, 0u, 384u, ld.w13_addr, 96u);
            if (ld.w2_is_bf16) {
                const auto w2b = read_bf16(p + "feed_forward.w2.weight");
                upload_vis_64x64_bf16(sess_, r, w2b.data(), 2048u, 6144u, 6144u, ld.w2_addr, 0, cr);
            } else {
                upload_vis_64x64_bfp8_col(sess_, r, vrd, ew2, 0u, 384u, ld.w2_addr);
            }
        } else {
            upload_vis_64x64_bfp8_row(sess_, r, vrd, ewq, cr * 32u, 32u, ld.qkv_addr, 0u);
            upload_vis_64x64_bfp8_row(sess_, r, vrd, ewk, cr * 32u, 32u, ld.qkv_addr, 8u);
            upload_vis_64x64_bfp8_row(sess_, r, vrd, ewv, cr * 32u, 32u, ld.qkv_addr, 16u);
            upload_vis_64x64_bfp8_col(sess_, r, vrd, ewo, cr * 32u, 32u, ld.wo_addr);
            upload_vis_64x64_bfp8_row(sess_, r, vrd, ew1, cr * 96u, 96u, ld.w13_addr, 0u);
            upload_vis_64x64_bfp8_row(sess_, r, vrd, ew3, cr * 96u, 96u, ld.w13_addr, 24u);
            upload_vis_64x64_bfp8_col(sess_, r, vrd, ew2, cr * 96u, 96u, ld.w2_addr);
        }
    }
}

void NcRuntime::encode_vision(const std::vector<uint16_t> &patches_bf16_588, uint32_t h_p, uint32_t w_p,
                              std::vector<uint16_t> &out_bf16, NcVisionTiming *timing_out, uint32_t flags,
                              uint32_t dump_stage_id, std::vector<float> *stage_dump_out) {
    if (!vis_loaded_) {
        throw std::runtime_error("encode_vision: Vision TTQ sidecar was not loaded!");
    }
    if ((h_p & 1u) != 0u || (w_p & 1u) != 0u || h_p == 0u || w_p == 0u || h_p > 110u || w_p > 110u) {
        throw std::runtime_error("encode_vision: invalid (h_p, w_p) grid");
    }
    if (active_ovl_ != NcActiveOverlay::Vision) {
        switch_overlay(NcActiveOverlay::Vision);
    }

    const size_t chips = sess_.num_chips();
    const bool sp = (vis_cfg_.sp_mode != 0u);
    const uint32_t h_m = h_p >> 1;
    const uint32_t w_m = w_p >> 1;
    const uint32_t n_m = h_m * w_m;
    const uint32_t scr = base_cfg_.pf_scratch_dram_addr;
    const uint32_t d_patch_in = scr + NC_VIS_SCR_AUX + NC_VIS_AUX_PATCH_IN;
    const uint32_t d_final_out = scr + NC_VIS_SCR_AUX + NC_VIS_AUX_FINAL_OUT;
    const uint32_t d_dump = scr + NC_VIS_SCR_AUX + NC_VIS_AUX_STAGE_DUMP;

    // 1. Stage [n_local, 640] BF16 patches token-striped (ch=t&7) to all 4 chips
    std::array<uint32_t, 4> chip_hm0{}, chip_hm_cnt{}, chip_n_local{};
    if (sp) {
        uint32_t acc = 0u;
        for (size_t ci = 0; ci < chips; ++ci) {
            chip_hm0[ci] = acc;
            chip_hm_cnt[ci] = uint32_t(h_m / chips + (ci < (h_m % chips) ? 1u : 0u));
            chip_n_local[ci] = 2u * chip_hm_cnt[ci] * w_p;
            acc += chip_hm_cnt[ci];
        }
    } else {
        for (size_t ci = 0; ci < chips; ++ci) {
            chip_hm0[ci] = 0u;
            chip_hm_cnt[ci] = h_m;
            chip_n_local[ci] = h_p * w_p;
        }
    }

    for (size_t r = 0; r < chips; ++r) {
        const uint32_t nl = chip_n_local[r];
        const uint32_t tok0 = sp ? (2u * chip_hm0[r] * w_p) : 0u;
        std::array<std::vector<uint16_t>, 8> ch_p;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            if (ch >= nl) {
                continue;
            }
            const uint32_t cnt = (nl - 1u - ch) / 8u + 1u;
            ch_p[ch].assign(size_t(cnt) * 640u, 0u);
            for (uint32_t s = 0u; s < cnt; ++s) {
                const uint32_t gt = tok0 + ((s << 3) | ch);
                std::memcpy(ch_p[ch].data() + size_t(s) * 640u, patches_bf16_588.data() + size_t(gt) * 588u,
                            588u * sizeof(uint16_t));
            }
            sess_.write_dram(r, ch, d_patch_in, ch_p[ch].data(), ch_p[ch].size() * sizeof(uint16_t));
        }
    }

    // 2. Write NcVisCfg + NcVisCmd + ring NC_OP_VISION_ENCODE doorbell on all 4 lead cores
    const uint32_t seq = ++dec_cmd_seq_;
    NcVisCmd vcmd{};
    vcmd.go = seq;
    vcmd.h_p = h_p;
    vcmd.w_p = w_p;
    vcmd.flags = flags;
    vcmd.dump_stage_id = dump_stage_id;

    NcDecCmd dcmd{};
    dcmd.go = seq;
    dcmd.op = NC_OP_VISION_ENCODE;

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1(r, root, NC_VIS_CFG_ADDR, &vis_cfg_, sizeof(vis_cfg_));
        sess_.write_l1(r, root, NC_VIS_CMD_ADDR, &vcmd, sizeof(vcmd));
        sess_.write_l1(r, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&dcmd) + 4u,
                       sizeof(dcmd) - 4u);
        sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
    }
    poll_decode_done(seq, 30000u);
    const double host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

    // 3. Read timing from Chip 0 lead core
    if (timing_out != nullptr) {
        NcVisCmd done_v{};
        sess_.read_l1(0u, sess_.grid(0).coords[0], NC_VIS_CMD_ADDR, &done_v, sizeof(done_v));
        timing_out->host_us = host_us;
        timing_out->aiclk_mhz = sess_.is_silicon() ? sess_.live_aiclk_mhz(0u) : vision_fmax_mhz_;
        timing_out->cycles_total = done_v.cycles_total;
        timing_out->cycles_patch = done_v.cycles_patch;
        timing_out->cycles_qkv = done_v.cycles_qkv;
        timing_out->cycles_rope = done_v.cycles_rope;
        timing_out->cycles_fa = done_v.cycles_fa;
        timing_out->cycles_wo = done_v.cycles_wo;
        timing_out->cycles_ffn = done_v.cycles_ffn;
        timing_out->cycles_elem = done_v.cycles_elem;
        timing_out->cycles_proj = done_v.cycles_proj;
        timing_out->cycles_eth = done_v.cycles_eth;
        for (uint32_t i = 0u; i < 16u; ++i) {
            timing_out->prof[i] = done_v.prof[i];
        }
        timing_out->sp_mode = sp;
    }

    // 4. Read back [N_m, 3072] BF16 output
    out_bf16.assign(size_t(n_m) * kDim, 0u);
    const size_t read_chips = sp ? chips : 1u;
    for (size_t r = 0; r < read_chips; ++r) {
        const uint32_t nm_loc = chip_hm_cnt[r] * w_m;
        const uint32_t mt0 = sp ? (chip_hm0[r] * w_m) : 0u;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            if (ch >= nm_loc) {
                continue;
            }
            const uint32_t cnt = (nm_loc - 1u - ch) / 8u + 1u;
            std::vector<uint16_t> buf(size_t(cnt) * kDim);
            sess_.read_dram(r, ch, d_final_out, buf.data(), buf.size() * sizeof(uint16_t));
            for (uint32_t s = 0u; s < cnt; ++s) {
                const uint32_t gt = mt0 + ((s << 3) | ch);
                std::memcpy(out_bf16.data() + size_t(gt) * kDim, buf.data() + size_t(s) * kDim,
                            kDim * sizeof(uint16_t));
            }
        }
    }

    // 5. Optional stage dump readback (FP32)
    if (dump_stage_id != 0u && stage_dump_out != nullptr) {
        const bool is_merged = (dump_stage_id == 7u);
        const uint32_t dim = 2048u;
        const uint32_t n_tot = is_merged ? n_m : (h_p * w_p);
        stage_dump_out->assign(size_t(n_tot) * dim, 0.0f);
        for (size_t r = 0; r < read_chips; ++r) {
            const uint32_t nl = is_merged ? (chip_hm_cnt[r] * w_m) : chip_n_local[r];
            const uint32_t t0_r = sp ? (is_merged ? (chip_hm0[r] * w_m) : (2u * chip_hm0[r] * w_p)) : 0u;
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                if (ch >= nl) {
                    continue;
                }
                const uint32_t cnt = (nl - 1u - ch) / 8u + 1u;
                std::vector<float> buf(size_t(cnt) * dim);
                sess_.read_dram(r, ch, d_dump, buf.data(), buf.size() * sizeof(float));
                for (uint32_t s = 0u; s < cnt; ++s) {
                    const uint32_t gt = t0_r + ((s << 3) | ch);
                    std::memcpy(stage_dump_out->data() + size_t(gt) * dim, buf.data() + size_t(s) * dim,
                                dim * sizeof(float));
                }
            }
        }
    }
}

} // namespace nc
