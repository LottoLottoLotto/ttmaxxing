// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Host-side bare-metal runtime for Muse-Glimmer-1.5-30B on 1x Blackhole P150.
#include "gl_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace gl {
namespace {

constexpr uint8_t kBriscGlDecBin[] = {
#include "brisc_gl_dec.inc"
};
constexpr uint8_t kWorkerGlNcriscBin[] = {
#include "worker_gl_dec_ncrisc.inc"
};
constexpr uint8_t kWorkerGlTrisc0Bin[] = {
#include "worker_gl_dec_trisc0.inc"
};
constexpr uint8_t kWorkerGlTrisc1Bin[] = {
#include "worker_gl_dec_trisc1.inc"
};
constexpr uint8_t kWorkerGlTrisc2Bin[] = {
#include "worker_gl_dec_trisc2.inc"
};

static_assert(sizeof(kBriscGlDecBin) < GL_CFG_ADDR, "brisc_gl_dec overlaps GL_CFG_ADDR");
static_assert(sizeof(kWorkerGlNcriscBin) <= (GL_TRISC0_ADDR - GL_NCRISC_ADDR), "ncrisc overflow");
static_assert(sizeof(kWorkerGlTrisc0Bin) <= (GL_TRISC1_ADDR - GL_TRISC0_ADDR), "trisc0 overflow");
static_assert(sizeof(kWorkerGlTrisc1Bin) <= (GL_TRISC2_ADDR - GL_TRISC1_ADDR), "trisc1 overflow");
static_assert(sizeof(kWorkerGlTrisc2Bin) <= (0x17E000u - GL_TRISC2_ADDR), "trisc2 overflow");

uint32_t align_up32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

inline uint16_t f32_to_bf16_host(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t((u + rounding) >> 16);
}

inline float unpack_bfp4_nibble_host(uint8_t nib, uint8_t exp) {
    if (exp == 0u || (nib & 7u) == 0u) {
        return 0.0f;
    }
    const float sc = std::bit_cast<float>(uint32_t(exp > 2u ? exp - 2u : 0u) << 23);
    const float mag = float(nib & 7u) * sc;
    return (nib & 8u) ? -mag : mag;
}

inline void unpack_strip_row_host(const uint8_t *strip, uint32_t cols, GlqFormat fmt, uint32_t r, float *out) {
    if (fmt == GlqFormat::BFP8_STRIP) {
        nc::unpack_bfp8_strip_row(strip, cols, r, out);
        return;
    }
    const uint32_t k_tiles = cols >> 4;
    if (fmt == GlqFormat::BFP4_NT_STRIP) {
        for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
            const uint32_t ct = std::min(128u, k_tiles - first_t);
            const uint8_t *chunk = strip + size_t(first_t) * 144u;
            const uint8_t *dat = chunk + size_t(ct) * 16u;
            for (uint32_t lt = 0u; lt < ct; ++lt) {
                float *dst = out + size_t(first_t + lt) * 16u;
                for (uint32_t kr = 0u; kr < 16u; ++kr) {
                    const uint8_t exp = chunk[size_t(lt) * 16u + kr];
                    const uint8_t b = dat[(size_t(lt) * 16u + kr) * 8u + (r >> 1)];
                    const uint8_t nib = (r & 1u) ? (b >> 4) : (b & 0xFu);
                    dst[kr] = unpack_bfp4_nibble_host(nib, exp);
                }
            }
        }
        return;
    }
    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t ct = std::min(128u, k_tiles - first_t);
        const uint8_t *chunk = strip + size_t(first_t) * 144u;
        const uint8_t *dat = chunk + size_t(ct) * 16u;
        for (uint32_t lt = 0u; lt < ct; ++lt) {
            const uint8_t exp = chunk[size_t(lt) * 16u + r];
            const uint8_t *dp = dat + (size_t(lt) * 16u + r) * 8u;
            float *dst = out + size_t(first_t + lt) * 16u;
            for (uint32_t kc = 0u; kc < 16u; ++kc) {
                const uint8_t b = dp[kc >> 1];
                const uint8_t nib = (kc & 1u) ? (b >> 4) : (b & 0xFu);
                dst[kc] = unpack_bfp4_nibble_host(nib, exp);
            }
        }
    }
}

} // namespace

GlimmerRuntime::~GlimmerRuntime() {
    close();
}

void GlimmerRuntime::open(const std::string &glq_path, uint32_t max_kv_blocks, const std::string &dflash_glq_path) {
    close();
    const auto t0 = std::chrono::steady_clock::now();

    reader_ = std::make_unique<GlqReader>(glq_path);
    emb_bf16_ = reader_->mmap_embed_tokens();
    num_layers_ = reader_->header().num_layers;
    max_kv_blocks_ = max_kv_blocks;
    dflash_desc_ = {};
    if (!dflash_glq_path.empty()) {
        dflash_reader_ = std::make_unique<GlqReader>(dflash_glq_path);
        sel_hidden_proj_ = dflash_reader_->read_f32("sel.hidden_proj");
        const auto &ep = dflash_reader_->find("sel.pred_cb");
        sel_pred_cb_.resize(size_t(ep.size_bytes / 2u));
        dflash_reader_->read_tensor(ep, sel_pred_cb_.data(), false);
        const auto &es = dflash_reader_->find("sel.succ_cb");
        sel_succ_cb_.resize(size_t(es.size_bytes / 2u));
        dflash_reader_->read_tensor(es, sel_succ_cb_.data(), false);
    }

    inv_freq_.resize(64u);
    for (uint32_t i = 0u; i < 64u; ++i) {
        inv_freq_[i] = 1.0f / std::pow(kRopeTheta, float(2u * i) / float(kHeadDim));
    }
    pf_x_in_buf_.resize(size_t(GL_PF_SUPER_C) * kDim, 0.0f);
    pf_rcos_buf_.resize(size_t(GL_PF_MAX_H) * 8192u, 0.0f);
    pf_rsin_buf_.resize(size_t(GL_PF_MAX_H) * 8192u, 0.0f);

    sess_.open(TtFirmwareBackend::silicon, nullptr, 1u);
    sess_.hold_all_brisc();
    sess_.apply_dvfs(1350u, true);

    load_weights_to_dram();
    boot_decode_firmware();
    open_ = true;

    const double ping_ms = ping();
    startup_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[gl_runtime] Ready: %u layers%s, %zu cores, %u KV blocks (%.1f GiB KV), boot=%.1f ms, ping=%.3f ms\n",
                num_layers_, has_dflash() ? " + DFlash2(5L)" : "", sess_.grid(0u).coords.size(), max_kv_blocks_,
                double(max_kv_blocks_) * double(kv_block_stride_) / double(1ull << 30),
                startup_ms_, ping_ms);
    std::fflush(stdout);
}

void GlimmerRuntime::close() {
    if (open_) {
        try {
            GlDecCmd stop{};
            stop.cmd = GL_CMD_STOP;
            launch_cmd_and_wait(stop, 2.0);
        } catch (...) {
        }
        open_ = false;
    }
    sess_.close();
    reader_.reset();
    dflash_reader_.reset();
    dflash_desc_ = {};
    sel_hidden_proj_.clear();
    sel_pred_cb_.clear();
    sel_succ_cb_.clear();
    emb_bf16_ = nullptr;
}

void GlimmerRuntime::load_weights_to_dram() {
    // Bank-uniform DRAM bump allocator (identical offset across all 8 banks!) + channel 0 scratch/norms.
    // Start at 16 MiB (0x01000000) to avoid any low DRAM reserved regions.
    uint32_t ch0_off = 0x01000000u;
    scratch_dram_addr_ = ch0_off;
    ch0_off = align_up32(ch0_off + 96u * 1024u * 1024u, 4096u); // 96 MiB scratch on ch 0 (and 8-bank PF_ACT for H<=8!)

    // Upload norms to ch 0
    {
        auto nf = reader_->read_f32("norm_final");
        norm_final_dram_ = ch0_off;
        sess_.write_dram(0u, 0u, norm_final_dram_, nf.data(), nf.size() * sizeof(float));
        ch0_off = align_up32(ch0_off + uint32_t(nf.size() * sizeof(float)), 4096u);
    }

    uint32_t kv_layer_off = 0u;
    for (uint32_t l = 0u; l < num_layers_; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        auto upload_norm = [&](const std::string &name) -> uint32_t {
            auto v = reader_->read_f32(name);
            const uint32_t addr = ch0_off;
            sess_.write_dram(0u, 0u, addr, v.data(), v.size() * sizeof(float));
            ch0_off = align_up32(ch0_off + uint32_t(v.size() * sizeof(float)), 4096u);
            return addr;
        };
        layers_[l].norm_in_dram = upload_norm(p + "norm_in");
        layers_[l].norm_post_attn_dram = upload_norm(p + "norm_post_attn");
        layers_[l].norm_pre_ff_dram = upload_norm(p + "norm_pre_ff");
        layers_[l].norm_post_ff_dram = upload_norm(p + "norm_post_ff");
        layers_[l].kv_layer_stride = kv_layer_off;
        layers_[l].is_global = is_global_layer(l) ? 1u : 0u;
        kv_layer_off += GL_KV_LAYER_BYTES;
    }
    kv_block_stride_ = kv_layer_off;

    if (dflash_reader_) {
        auto upload_df_f32 = [&](const std::string &name) -> uint32_t {
            auto v = dflash_reader_->read_f32(name);
            const uint32_t addr = ch0_off;
            sess_.write_dram(0u, 0u, addr, v.data(), v.size() * sizeof(float));
            ch0_off = align_up32(ch0_off + uint32_t(v.size() * sizeof(float)), 4096u);
            return addr;
        };
        dflash_desc_.enabled = 1u;
        dflash_desc_.num_layers = GL_DFLASH_LAYERS;
        dflash_desc_.hidden_norm_dram = upload_df_f32("hidden_norm");
        dflash_desc_.norm_dram = upload_df_f32("norm");
        for (uint32_t dl = 0u; dl < GL_DFLASH_LAYERS; ++dl) {
            const std::string p = "D" + std::to_string(dl) + ".";
            dflash_desc_.layers[dl].norm_in_dram = upload_df_f32(p + "norm_in");
            dflash_desc_.layers[dl].norm_post_attn_dram = upload_df_f32(p + "norm_post_attn");
            dflash_desc_.layers[dl].q_norm_dram = upload_df_f32(p + "q_norm");
            dflash_desc_.layers[dl].k_norm_dram = upload_df_f32(p + "k_norm");
            dflash_desc_.layers[dl].attn_conv_base_dram = upload_df_f32(p + "attn_conv_base");
            dflash_desc_.layers[dl].mlp_conv_base_dram = upload_df_f32(p + "mlp_conv_base");
        }
    }

    // Bank-uniform striped weights start after ch0_off (aligned to 64 KiB)
    uint32_t bank_off = align_up32(ch0_off, 65536u);
    std::vector<uint8_t> bank_buf;

    auto upload_striped = [&](const std::string &name, uint32_t &out_fmt, uint32_t &out_sb) -> uint32_t {
        const GlqEntry &e = reader_->find(name);
        out_fmt = (e.format == uint32_t(GlqFormat::BFP4_STRIP))      ? GL_WFMT_BFP4
                  : (e.format == uint32_t(GlqFormat::BFP4_NT_STRIP)) ? GL_WFMT_BFP4_NT
                                                                     : GL_WFMT_BFP8;
        out_sb = e.strip_bytes;
        const size_t bank_bytes = size_t(e.size_bytes / kNumBanks);
        bank_buf.resize(bank_bytes);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            reader_->read_bank(e, b, bank_buf.data(), bank_bytes, true);
            sess_.write_dram(0u, b, addr, bank_buf.data(), bank_bytes);
        }
        bank_off = align_up32(bank_off + uint32_t(bank_bytes), 4096u);
        return addr;
    };

    {
        uint32_t fmt = 0u, sb = 0u;
        lmhead_dram_ = upload_striped("lm_head", fmt, sb);
        lmhead_bfp4_dram_ = 0u;
        if (fmt == GL_WFMT_BFP8 && !(std::getenv("GL_NO_2STAGE_LMH") && std::getenv("GL_NO_2STAGE_LMH")[0] == '1')) {
            // Upload compact BFP4 copy of lm_head (94.6 MiB/bank) for lossless 2-stage screening & 2x DFlash2!
            const GlqEntry &e = reader_->find("lm_head");
            const uint32_t spb = GL_VOCAB_SPB;
            constexpr uint32_t kKTiles = GL_DIM >> 4; // 416
            constexpr uint32_t kExpB = kKTiles * 16u; // 6656
            constexpr uint32_t kDat8 = kKTiles * 256u;
            constexpr uint32_t kDat4 = kKTiles * 128u;
            constexpr uint32_t kSb8 = kExpB + kDat8;
            constexpr uint32_t kSb4 = kExpB + kDat4;
            if (e.strip_bytes == kSb8) {
                const size_t bank_b8 = size_t(spb) * kSb8;
                const size_t bank_b4 = size_t(spb) * kSb4;
                bank_buf.resize(bank_b8);
                std::vector<uint8_t> b4_buf(bank_b4);
                const uint32_t addr = bank_off;
                auto cvt_nibble = [](uint8_t v) -> uint8_t {
                    uint32_t mag = v & 0x7Fu;
                    uint32_t m4 = (mag + 8u) >> 4;
                    if (m4 > 7u) m4 = 7u;
                    return m4 ? uint8_t(((v & 0x80u) >> 4) | m4) : 0u;
                };
                for (uint32_t b = 0u; b < kNumBanks; ++b) {
                    reader_->read_bank(e, b, bank_buf.data(), bank_b8, true);
                    for (uint32_t s = 0u; s < spb; ++s) {
                        const uint8_t *src = bank_buf.data() + size_t(s) * kSb8;
                        uint8_t *dst = b4_buf.data() + size_t(s) * kSb4;
                        // Glimmer strips are chunked in blocks of up to 128 K-tiles (128, 128, 128, 32 for K=6656)!
                        for (uint32_t t0 = 0u; t0 < kKTiles; t0 += 128u) {
                            const uint32_t ct = std::min(128u, kKTiles - t0);
                            const uint32_t c_exp = ct * 16u;
                            const uint32_t c_dat8 = ct * 256u;
                            const uint32_t c_dat4 = ct * 128u;
                            std::memcpy(dst, src, c_exp);
                            const uint8_t *sd = src + c_exp;
                            uint8_t *dd = dst + c_exp;
                            for (uint32_t j = 0u; j < c_dat4; ++j) {
                                dd[j] = uint8_t(cvt_nibble(sd[2u * j]) | (cvt_nibble(sd[2u * j + 1u]) << 4));
                            }
                            src += c_exp + c_dat8;
                            dst += c_exp + c_dat4;
                        }
                    }
                    sess_.write_dram(0u, b, addr, b4_buf.data(), bank_b4);
                }
                bank_off = align_up32(bank_off + uint32_t(bank_b4), 4096u);
                lmhead_bfp4_dram_ = addr;
            }
        }
    }

    for (uint32_t l = 0u; l < num_layers_; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        uint32_t fmt_a = 0u, sb_q = 0u, sb_o = 0u, fmt_m = 0u, sb_gu = 0u, sb_dn = 0u;
        layers_[l].qkvg_dram = upload_striped(p + "qkvg", fmt_a, sb_q);
        layers_[l].o_proj_dram = upload_striped(p + "o_proj", fmt_a, sb_o);
        layers_[l].mlp_gu_dram = upload_striped(p + "mlp_gu", fmt_m, sb_gu);
        layers_[l].mlp_down_dram = upload_striped(p + "mlp_down", fmt_m, sb_dn);
        layers_[l].attn_fmt = fmt_a;
        layers_[l].mlp_fmt = fmt_m;
        layers_[l].qkvg_sb = sb_q;
        layers_[l].o_sb = sb_o;
        layers_[l].gu_sb = sb_gu;
        layers_[l].down_sb = sb_dn;
    }

    // Optional DFlash2 drafter striped weights + 5 MiB/bank head-striped KV ring
    if (dflash_reader_) {
        auto upload_df_striped = [&](const std::string &name, uint32_t &out_fmt, uint32_t &out_sb) -> uint32_t {
            const GlqEntry &e = dflash_reader_->find(name);
            out_fmt = (e.format == uint32_t(GlqFormat::BFP4_STRIP))      ? GL_WFMT_BFP4
                      : (e.format == uint32_t(GlqFormat::BFP4_NT_STRIP)) ? GL_WFMT_BFP4_NT
                                                                         : GL_WFMT_BFP8;
            out_sb = e.strip_bytes;
            const size_t bank_bytes = size_t(e.size_bytes / kNumBanks);
            bank_buf.resize(bank_bytes);
            const uint32_t addr = bank_off;
            for (uint32_t b = 0u; b < kNumBanks; ++b) {
                dflash_reader_->read_bank(e, b, bank_buf.data(), bank_bytes, true);
                sess_.write_dram(0u, b, addr, bank_buf.data(), bank_bytes);
            }
            bank_off = align_up32(bank_off + uint32_t(bank_bytes), 4096u);
            return addr;
        };
        for (uint32_t t = 0u; t < 5u; ++t) {
            dflash_desc_.fc_dram[t] =
                upload_df_striped("fc." + std::to_string(t), dflash_desc_.fc_fmt, dflash_desc_.fc_sb);
        }
        for (uint32_t dl = 0u; dl < GL_DFLASH_LAYERS; ++dl) {
            const std::string p = "D" + std::to_string(dl) + ".";
            auto &DL = dflash_desc_.layers[dl];
            uint32_t fmt_a = 0u, fmt_m = 0u, sb_c = 0u;
            DL.qkv_dram = upload_df_striped(p + "qkv", fmt_a, DL.qkv_sb);
            DL.o_proj_dram = upload_df_striped(p + "o_proj", fmt_a, DL.o_sb);
            DL.attn_conv_proj_dram = upload_df_striped(p + "attn_conv_proj", fmt_a, sb_c);
            DL.mlp_conv_proj_dram = upload_df_striped(p + "mlp_conv_proj", fmt_a, sb_c);
            DL.mlp_gu_dram = upload_df_striped(p + "mlp_gu", fmt_m, DL.gu_sb);
            DL.mlp_down_dram = upload_df_striped(p + "mlp_down", fmt_m, DL.down_sb);
            DL.attn_fmt = fmt_a;
            DL.mlp_fmt = fmt_m;
            DL.conv_sb = sb_c;
        }
        dflash_desc_.kv_ring_base = align_up32(bank_off, 65536u);
        bank_off = align_up32(dflash_desc_.kv_ring_base + GL_DFLASH_LAYERS * GL_DFLASH_LAYER_KV_BYTES, 65536u);
        dflash_desc_.kv_ring_batch_base = align_up32(bank_off, 65536u);
        bank_off =
            align_up32(dflash_desc_.kv_ring_batch_base + GL_DFLASH_LAYERS * GL_DFLASH_BATCH_LAYER_KV_BYTES, 65536u);
    }

    // Paged KV cache pool right after weights, striped across all 8 banks (phys_blk -> bank = phys_blk & 7)
    kv_dram_base_ = align_up32(bank_off, 65536u);
    const uint32_t local_blks = (max_kv_blocks_ + 7u) >> 3;
    const uint64_t end_per_bank = uint64_t(kv_dram_base_) + uint64_t(local_blks) * uint64_t(kv_block_stride_);
    if (end_per_bank > (4ull << 30) - (64ull << 20)) {
        throw std::runtime_error("DRAM per-bank overflow: " + std::to_string(end_per_bank));
    }
    std::printf("[gl_runtime] DRAM layout/bank: weights_end=%.2f GiB, kv_end=%.2f GiB / 4.00 GiB (total %.2f / 32 GiB)\n",
                double(kv_dram_base_) / double(1ull << 30), double(end_per_bank) / double(1ull << 30),
                double(end_per_bank) * 8.0 / double(1ull << 30));
    std::fflush(stdout);
}

void GlimmerRuntime::boot_decode_firmware() {
    const auto &g = sess_.grid(0u);
    const uint32_t nc = uint32_t(g.coords.size());
    const uint32_t root = g.coords[0];
    const uint32_t y0 = g.rows.front();
    const uint32_t y1 = g.rows.back();

    // Count workers per bank (normally 15 on 120-core P150)
    uint32_t bw_per_bank[8]{};
    for (uint32_t ti = 0u; ti < nc; ++ti) {
        bw_per_bank[ti & 7u]++;
    }

    const GlqEntry &e_lmh = reader_->find("lm_head");
    const uint32_t lmh_fmt = (e_lmh.format == uint32_t(GlqFormat::BFP4_STRIP))      ? GL_WFMT_BFP4
                             : (e_lmh.format == uint32_t(GlqFormat::BFP4_NT_STRIP)) ? GL_WFMT_BFP4_NT
                                                                                    : GL_WFMT_BFP8;

    sess_.hold_all_brisc();

    // Zero sync + cmd region on all cores before releasing BRISC
    std::vector<uint8_t> zeros(0x5000u, 0u);
    sess_.multicast_l1(0u, GL_CMD_ADDR, zeros.data(), sizeof(GlDecCmd));
    sess_.multicast_l1(0u, GL_SYNC_ARR_ADDR, zeros.data(), 0x1000u);
    sess_.multicast_l1(0u, GL_LAYERS_ADDR, layers_, sizeof(layers_));
    sess_.multicast_l1(0u, GL_DFLASH_DESC_ADDR, &dflash_desc_, sizeof(dflash_desc_));

    // Load BRISC + 4 worker ELFs to all 120 cores
    sess_.load_brisc_program(0u, kBriscGlDecBin, sizeof(kBriscGlDecBin));
    sess_.multicast_l1(0u, GL_NCRISC_ADDR, kWorkerGlNcriscBin, sizeof(kWorkerGlNcriscBin));
    sess_.multicast_l1(0u, GL_TRISC0_ADDR, kWorkerGlTrisc0Bin, sizeof(kWorkerGlTrisc0Bin));
    sess_.multicast_l1(0u, GL_TRISC1_ADDR, kWorkerGlTrisc1Bin, sizeof(kWorkerGlTrisc1Bin));
    sess_.multicast_l1(0u, GL_TRISC2_ADDR, kWorkerGlTrisc2Bin, sizeof(kWorkerGlTrisc2Bin));

    // Write per-core GlDecCfg
    for (uint32_t ti = 0u; ti < nc; ++ti) {
        const uint32_t coord = g.coords[ti];
        const uint32_t bank = ti & 7u;
        const uint32_t tile_y = coord >> 6;

        GlDecCfg cfg{};
        cfg.core_rank = ti;
        cfg.num_cores = nc;
        cfg.dram_bank = bank;
        cfg.bank_sub = ti >> 3;
        cfg.bank_workers = bw_per_bank[bank];
        cfg.my_noc0 = coord;
        cfg.my_noc1 = coord;
        cfg.lead_noc0 = root;
        cfg.lead_noc1 = root;
        cfg.dram_noc0 = TtQb2Session::dram_noc0_coord(bank, tile_y);
        cfg.dram_noc1 = TtQb2Session::dram_noc1_coord(bank);
        cfg.dram0_noc0 = TtQb2Session::dram_noc0_coord(0u, tile_y);
        cfg.dram0_noc1 = TtQb2Session::dram_noc1_coord(0u);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            cfg.dram_ch_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, tile_y);
            cfg.dram_ch_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
        }
        cfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 4u));
        cfg.is_silicon = sess_.is_silicon() ? 1u : 0u;
        for (uint32_t ri = 0u; ri < cfg.num_rects; ++ri) {
            cfg.rects[ri][0] = g.col_runs[ri].first;
            cfg.rects[ri][1] = y0;
            cfg.rects[ri][2] = g.col_runs[ri].second;
            cfg.rects[ri][3] = y1;
        }
        cfg.num_layers = num_layers_;
        cfg.scratch_dram_addr = scratch_dram_addr_;
        cfg.kv_dram_base = kv_dram_base_;
        cfg.kv_block_stride = kv_block_stride_;
        cfg.norm_final_dram = norm_final_dram_;
        cfg.lmhead_dram = lmhead_dram_;
        cfg.lmhead_fmt = lmh_fmt;
        cfg.lmhead_sb = e_lmh.strip_bytes;
        cfg.lmhead_bfp4_dram = lmhead_bfp4_dram_;
        for (uint32_t cj = 0u; cj < nc && cj < GL_MAX_CORES; ++cj) {
            cfg.all_coords[cj] = g.coords[cj];
        }
        sess_.write_l1(0u, coord, GL_CFG_ADDR, &cfg, sizeof(cfg));
    }

    sess_.release_all_brisc();

    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (sess_.read_root_l1_u32(0u, GL_CMD_ADDR + uint32_t(offsetof(GlDecCmd, done))) != 0xCAFEBABEu) {
        if (std::chrono::steady_clock::now() >= dl) {
            throw std::runtime_error("brisc_gl_dec boot timed out waiting for 0xCAFEBABE");
        }
        usleep(100);
    }
    cmd_seq_ = 0u;
}

uint32_t GlimmerRuntime::launch_cmd_and_wait(GlDecCmd &cmd, double timeout_s) {
    const uint32_t seq = ++cmd_seq_;
    cmd.go = seq;
    cmd.done = 0u;
    // Write only the active command payload (avoiding 4 KiB unused RoPE MMIO on PING/STOP/PF64/B=1)!
    const uint32_t head_end = uint32_t(offsetof(GlDecCmd, rope_cos));
    if (cmd.cmd == GL_CMD_PING || cmd.cmd == GL_CMD_STOP || cmd.cmd == GL_CMD_PREFILL_64) {
        sess_.write_root_l1(0u, GL_CMD_ADDR + 8u, (const uint8_t *)&cmd + 8u, head_end - 8u);
    } else if (cmd.cmd == GL_CMD_MVMUL_TEST) {
        sess_.write_root_l1(0u, GL_CMD_ADDR + 8u, (const uint8_t *)&cmd + 8u, head_end - 8u);
        const uint32_t t_off = uint32_t(offsetof(GlDecCmd, test_dram_addr));
        sess_.write_root_l1(0u, GL_CMD_ADDR + t_off, (const uint8_t *)&cmd + t_off, 32u);
    } else {
        const uint32_t active_r = std::max<uint32_t>(1u, std::min<uint32_t>(cmd.m_rows, GL_MAX_M));
        const uint32_t cos_bytes = active_r * 64u * sizeof(float);
        sess_.write_root_l1(0u, GL_CMD_ADDR + 8u, (const uint8_t *)&cmd + 8u, head_end - 8u + cos_bytes);
        const uint32_t sin_off = uint32_t(offsetof(GlDecCmd, rope_sin));
        sess_.write_root_l1(0u, GL_CMD_ADDR + sin_off, (const uint8_t *)&cmd + sin_off, cos_bytes);
    }
    sess_.write_root_l1_u32(0u, GL_CMD_ADDR + 4u, 0u);
    sess_.write_root_l1_u32(0u, GL_CMD_ADDR, seq);

    const auto dl = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    uint32_t polls = 0u;
    while (sess_.read_root_l1_u32(0u, GL_CMD_ADDR + uint32_t(offsetof(GlDecCmd, done))) != seq) {
        if ((++polls & 255u) == 0u && std::chrono::steady_clock::now() >= dl) {
            GlDecCmd snap{};
            sess_.read_root_l1(0u, GL_CMD_ADDR, &snap, sizeof(snap));
            uint32_t go_ep = sess_.read_root_l1_u32(0u, GL_SYNC_GO_ADDR);
            uint32_t a1 = sess_.read_root_l1_u32(0u, GL_SYNC_ARR_ADDR + 16u);
            uint32_t missing = 0u, first_miss = 999u;
            for (uint32_t r = 1u; r < sess_.grid(0u).coords.size(); ++r) {
                uint32_t a = sess_.read_root_l1_u32(0u, GL_SYNC_ARR_ADDR + r * 16u);
                if (a <= go_ep) {
                    ++missing;
                    if (first_miss == 999u) first_miss = r;
                }
            }
            std::fprintf(stderr, "[TIMEOUT] cmd=%u wp=%u go_ep=%u a1=%u missing=%u first_miss=%u\n",
                         cmd.cmd, snap.stage_cycles[7], go_ep, a1, missing, first_miss);
            throw std::runtime_error("gl_dec command timed out (cmd=" + std::to_string(cmd.cmd) + ")");
        }
        if (polls > 512u) {
            usleep(10);
        }
    }
    // Read back ONLY cycles (4 B) + output telemetry (96 B) instead of 4.4 KiB!
    cmd.cycles = sess_.read_root_l1_u32(0u, GL_CMD_ADDR + uint32_t(offsetof(GlDecCmd, cycles)));
    const uint32_t out_off = uint32_t(offsetof(GlDecCmd, top1_token));
    sess_.read_root_l1(0u, GL_CMD_ADDR + out_off, (uint8_t *)&cmd + out_off, sizeof(GlDecCmd) - out_off);
    return cmd.cycles;
}

double GlimmerRuntime::ping() {
    GlDecCmd cmd{};
    cmd.cmd = GL_CMD_PING;
    const auto t0 = std::chrono::steady_clock::now();
    launch_cmd_and_wait(cmd, 5.0);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void GlimmerRuntime::set_page_table(uint32_t slot_idx, const uint16_t *block_ids, uint32_t num_blocks,
                                    uint32_t stride_u16) {
    if (slot_idx >= GL_MAX_M32 || num_blocks > 2048u || num_blocks > stride_u16 ||
        uint64_t(slot_idx + 1u) * uint64_t(stride_u16) * 2u > 262144u) {
        throw std::runtime_error("set_page_table out of range");
    }
    for (uint32_t i = 0u; i < num_blocks; ++i) {
        if (uint32_t(block_ids[i]) >= max_kv_blocks_) {
            throw std::runtime_error("set_page_table block_id " + std::to_string(block_ids[i]) +
                                     " >= max_kv_blocks " + std::to_string(max_kv_blocks_));
        }
    }
    if (num_blocks > 0u) {
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PAGE_TABLE + slot_idx * stride_u16 * 2u,
                         block_ids, num_blocks * sizeof(uint16_t));
    }
}

bool GlimmerRuntime::verify_mvmul_entry(const std::string &entry_name, uint32_t m_rows, double &out_rel_rms,
                                        double &out_ms) {
    const GlqEntry &e = reader_->find(entry_name);
    const uint32_t K = e.cols;
    const uint32_t N = e.num_strips * 16u;
    const uint32_t spb = e.num_strips >> 3;
    const uint32_t R = (m_rows == 1u) ? 1u : 8u;
    const GlqFormat fmt = GlqFormat(e.format);

    // Find DRAM address of this entry
    uint32_t dram_addr = 0u;
    if (entry_name == "lm_head") {
        dram_addr = lmhead_dram_;
    } else if (entry_name.size() > 3u && entry_name[0] == 'L') {
        const size_t dot = entry_name.find('.');
        const uint32_t l = uint32_t(std::stoul(entry_name.substr(1u, dot - 1u)));
        const std::string sub = entry_name.substr(dot + 1u);
        if (sub == "qkvg") dram_addr = layers_[l].qkvg_dram;
        else if (sub == "o_proj") dram_addr = layers_[l].o_proj_dram;
        else if (sub == "mlp_gu") dram_addr = layers_[l].mlp_gu_dram;
        else if (sub == "mlp_down") dram_addr = layers_[l].mlp_down_dram;
    }

    // Build deterministic random BF16 X_ACT
    uint32_t rng = 0x12345678u ^ K ^ (m_rows << 16);
    auto next_f = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return (float(int32_t(rng >> 8) - (1 << 23)) / float(1 << 23)) * 0.5f;
    };
    std::vector<float> x_f32(size_t(m_rows) * K);
    std::vector<uint16_t> x_tiled(size_t(K >> 4) * R * 16u, 0u);
    for (uint32_t r = 0u; r < m_rows; ++r) {
        for (uint32_t k = 0u; k < K; ++k) {
            const uint16_t bv = f32_to_bf16_host(next_f());
            x_f32[size_t(r) * K + k] = nc::bf16_to_fp32(bv);
            x_tiled[(size_t(k >> 4) * R + r) * 16u + (k & 15u)] = bv;
        }
    }
    sess_.multicast_l1(0u, GL_X_ACT_ADDR, x_tiled.data(), x_tiled.size() * sizeof(uint16_t));

    GlDecCmd cmd{};
    cmd.cmd = GL_CMD_MVMUL_TEST;
    cmd.m_rows = m_rows;
    cmd.test_dram_addr = dram_addr;
    cmd.test_spb = spb;
    cmd.test_k_tiles = K >> 4;
    cmd.test_strip_bytes = e.strip_bytes;
    cmd.test_wfmt = (fmt == GlqFormat::BFP4_STRIP)      ? GL_WFMT_BFP4
                    : (fmt == GlqFormat::BFP4_NT_STRIP) ? GL_WFMT_BFP4_NT
                                                        : GL_WFMT_BFP8;

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t cyc = launch_cmd_and_wait(cmd, 10.0);
    (void)t0;
    out_ms = double(cyc) / 1.35e6; // 1350 MHz

    std::vector<float> got(size_t(m_rows) * N);
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_LOGITS, got.data(), got.size() * sizeof(float));

    // Verify 32 strips across all 8 banks against exact CPU FP32 dot product of unpacked strips
    double sum_sq_err = 0.0, sum_sq_ref = 0.0;
    std::vector<uint8_t> strip_bytes_buf(e.strip_bytes);
    std::vector<float> w_row(K);
    const uint32_t check_ls = std::min(4u, spb);
    for (uint32_t b = 0u; b < kNumBanks; ++b) {
        const size_t bank_bytes = size_t(e.size_bytes / kNumBanks);
        std::vector<uint8_t> bank_data(bank_bytes);
        reader_->read_bank(e, b, bank_data.data(), bank_bytes, false);
        for (uint32_t ls = 0u; ls < check_ls; ++ls) {
            const uint32_t g = b + 8u * ls;
            const uint8_t *sp = bank_data.data() + size_t(ls) * e.strip_bytes;
            for (uint32_t n = 0u; n < 16u; ++n) {
                unpack_strip_row_host(sp, K, fmt, n, w_row.data());
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    double acc = 0.0;
                    const float *xr = x_f32.data() + size_t(r) * K;
                    for (uint32_t k = 0u; k < K; ++k) {
                        acc += double(xr[k]) * double(w_row[k]);
                    }
                    const double gv = double(got[size_t(r) * N + g * 16u + n]);
                    if (b == 0u && ls == 0u && r == 0u && n < 4u) {
                        std::printf("    [%s R=%u] g=%u n=%u got=%.5f ref=%.5f\n",
                                    entry_name.c_str(), m_rows, g, n, gv, acc);
                    }
                    const double err = gv - acc;
                    sum_sq_err += err * err;
                    sum_sq_ref += acc * acc;
                }
            }
        }
    }
    out_rel_rms = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
    return std::isfinite(out_rel_rms) && out_rel_rms < 0.005;
}

DecodeStepStats GlimmerRuntime::decode_step(uint32_t m_rows, const uint32_t *token_ids, const uint32_t *pos,
                                            const uint32_t *seq_len, uint32_t *out_tokens, float *out_top1_logits,
                                            float *out_full_logits, float *out_hidden, uint32_t layer_start,
                                            uint32_t layer_count, bool write_kv, bool run_lm_head,
                                            bool causal_prefill, bool capture_taps, GlTop16Entry *out_top64,
                                            uint32_t b32_pt_stride_u16) {
    if (m_rows == 0u || m_rows > GL_MAX_M32) {
        throw std::runtime_error("m_rows must be in [1..64]");
    }
    if (layer_count == 0u) {
        layer_count = num_layers_ - layer_start;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // High-concurrency B=2..32 (and DFlash-2 block_size=16 causal verify!) path via GL_CMD_DECODE_BATCH32
    const bool use_b32 =
        (m_rows > GL_MAX_M) ||
        (m_rows >= 2u && out_full_logits == nullptr && out_hidden == nullptr && !causal_prefill && !capture_taps);
    if (use_b32) {
        if (out_full_logits != nullptr || out_hidden != nullptr) {
            throw std::runtime_error("decode_batch32 supports top1/top64 decode only (no full logits/hidden)");
        }
        std::vector<float> x_in(size_t(m_rows) * kDim);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint32_t tid = token_ids[r];
            if (tid >= kVocabSize) {
                throw std::runtime_error("token_id out of vocab range: " + std::to_string(tid));
            }
            unit_rmsnorm_bf16_row(emb_bf16_ + size_t(tid) * kDim, kDim, x_in.data() + size_t(r) * kDim);
        }
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_X_IN, x_in.data(), x_in.size() * sizeof(float));

        std::vector<float> rcos(size_t(m_rows) * 64u), rsin(size_t(m_rows) * 64u);
        GlBatch32Meta meta{};
        meta.pt_stride_u16 = b32_pt_stride_u16;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            meta.pos[r] = pos[r];
            meta.seq_len[r] = seq_len[r];
            const double p = double(pos[r]);
            for (uint32_t d = 0u; d < 64u; ++d) {
                const double ang = p * double(inv_freq_[d]);
                rcos[size_t(r) * 64u + d] = float(std::cos(ang));
                rsin[size_t(r) * 64u + d] = float(std::sin(ang));
            }
        }
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_ROPE, rcos.data(), rcos.size() * sizeof(float));
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_ROPE + GL_DSCR_PF_ROPE_SIN_OFF, rsin.data(),
                         rsin.size() * sizeof(float));
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_B32_META, &meta, sizeof(meta));

        GlDecCmd cmd{};
        cmd.cmd = GL_CMD_DECODE_BATCH32;
        cmd.m_rows = m_rows;
        cmd.layer_start = layer_start;
        cmd.layer_count = layer_count;
        cmd.flags = (write_kv ? 1u : 0u) | (run_lm_head ? 2u : 0u) | (causal_prefill ? 16u : 0u) |
                    (capture_taps ? 32u : 0u) | (out_top64 ? 64u : 0u);
        const uint32_t cyc = launch_cmd_and_wait(cmd, 30.0);

        if (run_lm_head && (out_tokens != nullptr || out_top1_logits != nullptr)) {
            sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_B32_META, &meta, sizeof(meta));
            if (out_tokens != nullptr) {
                for (uint32_t r = 0u; r < m_rows; ++r) out_tokens[r] = meta.top1_token[r];
            }
            if (out_top1_logits != nullptr) {
                for (uint32_t r = 0u; r < m_rows; ++r) out_top1_logits[r] = meta.top1_logit[r];
            }
        }
        if (out_top64 != nullptr && run_lm_head) {
            sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_TOP_OUT, out_top64,
                            size_t(m_rows) * GL_TOP_SAMPLE_K * sizeof(GlTop16Entry));
        }

        DecodeStepStats st{};
        st.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.cycles = cyc;
        st.device_ms = double(cyc) / 1.35e6;
        for (uint32_t i = 0u; i < 7u; ++i) st.stage_ms[i] = double(cmd.stage_cycles[i]) / 1.35e6;
        return st;
    }

    // 1. Host-RAM embedding lookup + unit RMSNorm (eps=1e-5, no weight!) -> DRAM ch 0 GL_DSCR_X_IN
    std::vector<float> x_in(size_t(m_rows) * kDim);
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const uint32_t tid = token_ids[r];
        if (tid >= kVocabSize) {
            throw std::runtime_error("token_id out of vocab range: " + std::to_string(tid));
        }
        unit_rmsnorm_bf16_row(emb_bf16_ + size_t(tid) * kDim, kDim, x_in.data() + size_t(r) * kDim);
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_X_IN, x_in.data(), x_in.size() * sizeof(float));

    // 2. Prepare GlDecCmd with exact FP32 RoPE cos/sin for each slot's position
    GlDecCmd cmd{};
    cmd.cmd = GL_CMD_DECODE_STEP;
    cmd.m_rows = m_rows;
    cmd.layer_start = layer_start;
    cmd.layer_count = layer_count;
    cmd.flags = (write_kv ? 1u : 0u) | (run_lm_head ? 2u : 0u) | (out_full_logits ? 4u : 0u) |
                (out_hidden ? 8u : 0u) | (causal_prefill ? 16u : 0u) | (capture_taps ? 32u : 0u) |
                ((out_top64 && !out_full_logits) ? 64u : 0u);
    for (uint32_t r = 0u; r < m_rows; ++r) {
        cmd.pos[r] = pos[r];
        cmd.seq_len[r] = seq_len[r];
        const double p = double(pos[r]);
        for (uint32_t d = 0u; d < 64u; ++d) {
            const double ang = p * double(inv_freq_[d]);
            cmd.rope_cos[r][d] = float(std::cos(ang));
            cmd.rope_sin[r][d] = float(std::sin(ang));
        }
    }

    const uint32_t cyc = launch_cmd_and_wait(cmd, 5.0);

    if (out_tokens != nullptr && run_lm_head) {
        for (uint32_t r = 0u; r < m_rows; ++r) {
            out_tokens[r] = cmd.top1_token[r];
        }
    }
    if (out_top1_logits != nullptr && run_lm_head) {
        for (uint32_t r = 0u; r < m_rows; ++r) {
            out_top1_logits[r] = cmd.top1_logit[r];
        }
    }
    if (out_hidden != nullptr) {
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_X_IN, out_hidden, size_t(m_rows) * kDim * sizeof(float));
    }
    if (out_full_logits != nullptr && run_lm_head) {
        std::vector<float> pad_logits(size_t(m_rows) * kVocabPadded);
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_LOGITS, pad_logits.data(),
                        pad_logits.size() * sizeof(float));
        for (uint32_t r = 0u; r < m_rows; ++r) {
            std::memcpy(out_full_logits + size_t(r) * kVocabSize, pad_logits.data() + size_t(r) * kVocabPadded,
                        kVocabSize * sizeof(float));
        }
    } else if (out_top64 != nullptr && run_lm_head) {
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_TOP_OUT, out_top64,
                        size_t(m_rows) * GL_TOP_SAMPLE_K * sizeof(GlTop16Entry));
    }

    DecodeStepStats st{};
    st.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.cycles = cyc;
    st.device_ms = double(cyc) / 1.35e6;
    for (uint32_t i = 0u; i < 7u; ++i) {
        st.stage_ms[i] = double(cmd.stage_cycles[i]) / 1.35e6;
    }
    return st;
}

double GlimmerRuntime::prefill_chunk_64(const uint32_t *token_ids, uint32_t C, uint32_t start_pos,
                                        uint32_t &out_last_top1, float *out_last_logits, bool run_lm_head,
                                        bool capture_taps, DecodeStepStats *out_stats) {
    if (C == 0u || C > GL_PF_SUPER_C || (capture_taps && C > GL_PF_MAX_C)) {
        throw std::runtime_error("prefill_chunk_64 C out of [1..1024]");
    }
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Unit-RMSNorm embeddings -> GL_DSCR_PF512_X_IN (reuse pre-allocated host buffer + 4-thread parallel!)
    const size_t x_elems = size_t(C) * kDim;
    if (pf_x_in_buf_.size() < size_t(GL_PF_SUPER_C) * kDim) {
        pf_x_in_buf_.resize(size_t(GL_PF_SUPER_C) * kDim);
        pf_rcos_buf_.resize(size_t(GL_PF_MAX_H) * 8192u, 0.0f);
        pf_rsin_buf_.resize(size_t(GL_PF_MAX_H) * 8192u, 0.0f);
    }
    for (uint32_t r = 0u; r < C; ++r) {
        if (token_ids[r] >= kVocabSize) {
            throw std::runtime_error("token_id out of vocab range: " + std::to_string(token_ids[r]));
        }
    }
    const uint32_t H = (C + GL_PF_MAX_C - 1u) / GL_PF_MAX_C;
    const size_t rope_elems = size_t(H) * 8192u;
    auto do_emb_range = [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            unit_rmsnorm_bf16_row(emb_bf16_ + size_t(token_ids[r]) * kDim, kDim,
                                  pf_x_in_buf_.data() + size_t(r) * kDim);
        }
    };
    auto do_rope = [&]() {
        std::memset(pf_rcos_buf_.data(), 0, rope_elems * sizeof(float));
        std::memset(pf_rsin_buf_.data(), 0, rope_elems * sizeof(float));
        for (uint32_t h = 0u; h < H; ++h) {
            const uint32_t r_lim = std::min<uint32_t>(GL_PF_MAX_C, C - h * GL_PF_MAX_C);
            float *ch_p = pf_rcos_buf_.data() + size_t(h) * 8192u;
            float *sh_p = pf_rsin_buf_.data() + size_t(h) * 8192u;
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const double p = double(start_pos + h * GL_PF_MAX_C + r);
                for (uint32_t s = 0u; s < 4u; ++s) {
                    float *cd = ch_p + s * 2048u + r * 16u;
                    float *sd = sh_p + s * 2048u + r * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const double ang = p * double(inv_freq_[s * 16u + k]);
                        cd[k] = float(std::cos(ang));
                        sd[k] = float(std::sin(ang));
                    }
                }
            }
        }
    };
    if (C >= 128u) {
        constexpr uint32_t kNThr = 4u;
        std::thread thrs[kNThr];
        for (uint32_t ti = 0u; ti < kNThr; ++ti) {
            const uint32_t r0 = (C * ti) / kNThr;
            const uint32_t r1 = (C * (ti + 1u)) / kNThr;
            thrs[ti] = std::thread(do_emb_range, r0, r1);
        }
        do_rope();
        for (uint32_t ti = 0u; ti < kNThr; ++ti) thrs[ti].join();
    } else {
        do_emb_range(0u, C);
        do_rope();
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF512_X_IN, pf_x_in_buf_.data(), x_elems * sizeof(float));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF512_ROPE, pf_rcos_buf_.data(), rope_elems * sizeof(float));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF512_ROPE + GL_DSCR_PF512_ROPE_SIN_OFF, pf_rsin_buf_.data(),
                     rope_elems * sizeof(float));

    // 3. Launch GL_CMD_PREFILL_64
    GlDecCmd cmd{};
    cmd.cmd = GL_CMD_PREFILL_64;
    cmd.m_rows = C;
    cmd.layer_start = 0u;
    cmd.layer_count = num_layers_;
    cmd.pos[0] = start_pos;
    cmd.flags = 1u | (run_lm_head ? 2u : 0u) | ((run_lm_head && out_last_logits) ? 4u : 0u) | (capture_taps ? 32u : 0u);
    const uint32_t cyc = launch_cmd_and_wait(cmd, 30.0);

    if (run_lm_head) {
        out_last_top1 = cmd.top1_token[0];
        if (out_last_logits != nullptr) {
            sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_LOGITS, out_last_logits, kVocabSize * sizeof(float));
        }
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_stats != nullptr) {
        out_stats->wall_ms = wall_ms;
        out_stats->cycles = cyc;
        out_stats->device_ms = double(cyc) / 1.35e6;
        for (uint32_t i = 0u; i < 7u; ++i) {
            out_stats->stage_ms[i] = double(cmd.stage_cycles[i]) / 1.35e6;
        }
    }
    return wall_ms;
}

void GlimmerRuntime::read_last_hidden(float *out_h) {
    if (!open_ || !out_h) return;
    std::vector<uint16_t> bf(GL_DIM);
    sess_.read_l1(0u, sess_.grid(0u).coords[0], GL_X_ACT_ADDR, bf.data(), bf.size() * sizeof(uint16_t));
    for (uint32_t d = 0u; d < GL_DIM; ++d) {
        const uint32_t bits = uint32_t(bf[d]) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, 4u);
        out_h[d] = f;
    }
}

struct GlBlackholeTdpPacer {
    static constexpr double kLeastMhz = 800.0;
    static constexpr double kNearMhz = 60.0;
    static constexpr double kSteep = 3.0;
    static constexpr double kHorizonS = 0.8;
    static constexpr double kLongestS = 0.3;
    static constexpr double kEveryS = 0.15;
    static constexpr double kShortS = 1.25;
    static constexpr double kFreshS = 3.0;
    static constexpr double kPauseS = 1.0;

    bool enabled = true;
    double busy_s = 0.0;
    uint32_t rows = 0u;
    bool has_seen = false;
    double seen_t = 0.0;
    double seen_mhz = 1350.0;
    double began_t = 0.0;
    double until_t = -kPauseS;

    static double now_s() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    bool read_aiclk_mhz(double &out_mhz) {
        std::ifstream f("/sys/class/tenstorrent/tenstorrent!0/tt_aiclk");
        if (!f.is_open() || !(f >> out_mhz) || out_mhz <= 0.0) { enabled = false; return false; }
        return true;
    }
    void record(double chunk_s, uint32_t chunk_rows) {
        busy_s += chunk_s; rows += chunk_rows;
        const double now = now_s();
        if (now - chunk_s > until_t + kPauseS) began_t = now - chunk_s;
        until_t = now;
    }
    void maybe_rest(uint32_t remaining_rows) {
        if (!enabled || rows == 0u || busy_s < kEveryS || remaining_rows == 0u) return;
        const double busy = busy_s; const uint32_t r = rows; busy_s = 0.0; rows = 0u;
        if (double(remaining_rows) * busy < kShortS * double(r) && until_t < began_t + kFreshS) return;
        double mhz = 0.0;
        if (!read_aiclk_mhz(mhz)) return;
        const double now = now_s();
        const double then = has_seen ? seen_t : 0.0;
        const double was = has_seen ? seen_mhz : mhz;
        has_seen = true; seen_t = now; seen_mhz = mhz;
        const double soon = mhz - kHorizonS * std::max(0.0, was - mhz) / std::max(now - then, 1e-4);
        const double thresh = kLeastMhz + kNearMhz;
        if (soon >= thresh) return;
        const double rest_s = std::min(kLongestS, busy * kSteep * (thresh - soon) / thresh);
        if (rest_s > 0.001) std::this_thread::sleep_for(std::chrono::duration<double>(rest_s));
    }
};

double GlimmerRuntime::prefill_tokens(const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                                      const uint16_t *block_ids, uint32_t num_blocks, uint32_t &out_last_top1,
                                      float *out_last_logits, bool run_final_lm_head, bool capture_dflash_ctx,
                                      int dflash_batch_slot) {
    if (num_tokens == 0u) {
        return 0.0;
    }
    if (start_pos == 0u) copy_drafter_.reset();
    copy_drafter_.add(token_ids, num_tokens);
    GlBlackholeTdpPacer pacer{};
    if (const char *env = std::getenv("GL_NO_TDP_PACE"); env && env[0] == '1') pacer.enabled = false;
    const auto t0 = std::chrono::steady_clock::now();
    set_page_table(0u, block_ids, num_blocks);
    const uint32_t total_end = start_pos + num_tokens;
    const uint32_t ring_cap = (dflash_batch_slot >= 0) ? GL_DFLASH_BATCH_RING_SIZE : GL_DFLASH_RING_SIZE;
    const uint32_t df_win_start = (total_end > ring_cap) ? (total_end - ring_cap) : 0u;
    uint32_t done = 0u;
    std::vector<float> chunk_logits;
    while (done < num_tokens) {
        const uint32_t rem = num_tokens - done;
        if (rem >= 16u) {
            const bool need_ctx = capture_dflash_ctx && has_dflash();
            uint32_t max_c = GL_PF_SUPER_C;
            if (need_ctx) {
                if (start_pos + done >= df_win_start) {
                    max_c = GL_PF_MAX_C;
                } else {
                    const uint32_t until_win = df_win_start - (start_pos + done);
                    max_c = (until_win >= GL_PF_MAX_C) ? std::min<uint32_t>(GL_PF_SUPER_C, until_win) : GL_PF_MAX_C;
                }
            }
            const uint32_t chunk = std::min<uint32_t>(max_c, rem);
            const bool is_last = (done + chunk == num_tokens);
            const bool do_lmh = is_last && run_final_lm_head;
            const bool want_ctx = need_ctx && (start_pos + done + chunk > df_win_start);
            const auto tc0 = std::chrono::steady_clock::now();
            prefill_chunk_64(token_ids + done, chunk, start_pos + done, out_last_top1,
                             do_lmh ? out_last_logits : nullptr, do_lmh, want_ctx);
            pacer.record(std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count(), chunk);
            pacer.maybe_rest((done + chunk < num_tokens) ? (num_tokens - (done + chunk)) : 0u);
            if (want_ctx) {
                if (dflash_batch_slot >= 0) {
                    for (uint32_t off = 0u; off < chunk; off += GL_MAX_M32) {
                        const uint32_t sub = std::min<uint32_t>(GL_MAX_M32, chunk - off);
                        if (start_pos + done + off + sub <= df_win_start) continue;
                        uint8_t sids[GL_MAX_M32]{};
                        uint32_t pos[GL_MAX_M32]{}, src_r[GL_MAX_M32]{};
                        for (uint32_t r = 0u; r < sub; ++r) {
                            sids[r] = uint8_t(dflash_batch_slot);
                            pos[r] = start_pos + done + off + r;
                            src_r[r] = off + r;
                        }
                        dflash_append_ctx_batch(sub, sids, pos, src_r, true);
                    }
                } else {
                    for (uint32_t off = 0u; off < chunk; off += GL_MAX_M) {
                        const uint32_t sub = std::min<uint32_t>(GL_MAX_M, chunk - off);
                        if (start_pos + done + off + sub <= df_win_start) continue;
                        uint32_t pos[GL_MAX_M]{};
                        for (uint32_t r = 0u; r < sub; ++r) pos[r] = start_pos + done + off + r;
                        dflash_append_ctx(sub, pos, off, true);
                    }
                }
            }
            done += chunk;
            continue;
        }
        const uint32_t chunk = std::min<uint32_t>(GL_MAX_M, rem);
        const bool is_last = (done + chunk == num_tokens);
        const bool do_lmh = is_last && run_final_lm_head;
        const bool want_ctx = capture_dflash_ctx && has_dflash() && (start_pos + done + chunk > df_win_start);
        uint32_t pos[GL_MAX_M]{}, slen[GL_MAX_M]{}, out_toks[GL_MAX_M]{};
        for (uint32_t r = 0u; r < chunk; ++r) {
            pos[r] = start_pos + done + r;
            slen[r] = pos[r] + 1u;
        }
        float *lg_ptr = nullptr;
        if (do_lmh && out_last_logits != nullptr) {
            chunk_logits.resize(size_t(chunk) * kVocabSize);
            lg_ptr = chunk_logits.data();
        }
        decode_step(chunk, token_ids + done, pos, slen, do_lmh ? out_toks : nullptr, nullptr, lg_ptr, nullptr, 0u,
                    num_layers_, true, do_lmh, true, want_ctx);
        if (want_ctx) {
            if (dflash_batch_slot >= 0) {
                uint8_t sids[GL_MAX_M]{};
                uint32_t src_r[GL_MAX_M]{};
                for (uint32_t r = 0u; r < chunk; ++r) {
                    sids[r] = uint8_t(dflash_batch_slot);
                    src_r[r] = r;
                }
                dflash_append_ctx_batch(chunk, sids, pos, src_r, false);
            } else {
                dflash_append_ctx(chunk, pos, 0u, false);
            }
        }
        if (do_lmh) {
            out_last_top1 = out_toks[chunk - 1u];
            if (out_last_logits != nullptr) {
                std::memcpy(out_last_logits, chunk_logits.data() + size_t(chunk - 1u) * kVocabSize,
                            kVocabSize * sizeof(float));
            }
        }
        done += chunk;
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double GlimmerRuntime::dflash_append_ctx(uint32_t c_rows, const uint32_t *pos, uint32_t pf64_row_off, bool from_pf64) {
    if (!has_dflash() || c_rows == 0u || c_rows > GL_MAX_M) {
        throw std::runtime_error("dflash_append_ctx invalid state or c_rows");
    }
    const auto t0 = std::chrono::steady_clock::now();
    GlDecCmd cmd{};
    cmd.cmd = GL_CMD_DFLASH_APPEND_CTX;
    cmd.m_rows = c_rows;
    cmd.layer_start = pf64_row_off;
    cmd.layer_count = from_pf64 ? GL_PF_MAX_C : GL_MAX_M;
    for (uint32_t r = 0u; r < c_rows; ++r) {
        cmd.pos[r] = pos[r];
        const double p = double(pos[r]);
        for (uint32_t d = 0u; d < 64u; ++d) {
            const double ang = p * double(inv_freq_[d]);
            cmd.rope_cos[r][d] = float(std::cos(ang));
            cmd.rope_sin[r][d] = float(std::sin(ang));
        }
    }
    launch_cmd_and_wait(cmd, 5.0);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double GlimmerRuntime::dflash_propose_7(uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                                        uint32_t out_drafts[7], float *out_hidden_8) {
    if (!has_dflash()) {
        throw std::runtime_error("DFlash2 drafter not loaded");
    }
    constexpr uint32_t kMaskTokenId = 201818u;
    constexpr uint32_t kL = GL_MAX_M; // 8 = 1 anchor + 7 masks
    constexpr uint32_t kDrafts = kL - 1u;
    constexpr uint32_t kSelRank = 256u;

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Write unit-RMSNormed noise_embedding[0..7] -> GL_DSCR_X_IN
    std::vector<float> noise(size_t(kL) * kDim);
    unit_rmsnorm_bf16_row(emb_bf16_ + size_t(anchor_id) * kDim, kDim, noise.data());
    unit_rmsnorm_bf16_row(emb_bf16_ + size_t(kMaskTokenId) * kDim, kDim, noise.data() + kDim);
    for (uint32_t r = 2u; r < kL; ++r) {
        std::memcpy(noise.data() + size_t(r) * kDim, noise.data() + kDim, kDim * sizeof(float));
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_X_IN, noise.data(), noise.size() * sizeof(float));

    // 2. Launch 5-layer DFlash2 + shared target lm_head + per-core top-16
    GlDecCmd cmd{};
    cmd.cmd = GL_CMD_DFLASH_STEP;
    cmd.m_rows = kL;
    cmd.flags = 2u; // run shared lm_head + per-core top-16
    cmd.seq_len[0] = ctx_len;
    for (uint32_t r = 0u; r < kL; ++r) {
        cmd.pos[r] = anchor_pos + r;
        const double p = double(cmd.pos[r]);
        for (uint32_t d = 0u; d < 64u; ++d) {
            const double ang = p * double(inv_freq_[d]);
            cmd.rope_cos[r][d] = float(std::cos(ang));
            cmd.rope_sin[r][d] = float(std::sin(ang));
        }
    }
    launch_cmd_and_wait(cmd, 5.0);

    // 3. Read final normalized hidden[1..7] (skip unused row 0 when out_hidden_8==nullptr!) and per-core top-16
    std::vector<float> h_out(size_t(kL) * kDim);
    if (out_hidden_8 != nullptr) {
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_X_IN, h_out.data(), h_out.size() * sizeof(float));
        std::memcpy(out_hidden_8, h_out.data(), h_out.size() * sizeof(float));
    } else {
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_X_IN + kDim * sizeof(float), h_out.data() + kDim,
                        size_t(kDrafts) * kDim * sizeof(float));
    }

    const uint32_t nc = uint32_t(sess_.grid(0u).coords.size());
    std::vector<GlTop16Entry> all_top(size_t(nc) * kDrafts * GL_DFLASH_TOP_K);
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_TOP_OUT, all_top.data(),
                    all_top.size() * sizeof(GlTop16Entry));

    // 4. Reduce 120 x 16 -> exact global top-16 per draft position 0..6
    GlTop16Entry gtop[kDrafts][GL_DFLASH_TOP_K];
    std::vector<GlTop16Entry> row_cands(size_t(nc) * GL_DFLASH_TOP_K);
    for (uint32_t dr = 0u; dr < kDrafts; ++dr) {
        for (uint32_t cr = 0u; cr < nc; ++cr) {
            const GlTop16Entry *src = all_top.data() + (size_t(cr) * kDrafts + dr) * GL_DFLASH_TOP_K;
            std::memcpy(row_cands.data() + size_t(cr) * GL_DFLASH_TOP_K, src, GL_DFLASH_TOP_K * sizeof(GlTop16Entry));
        }
        std::partial_sort(row_cands.begin(), row_cands.begin() + GL_DFLASH_TOP_K, row_cands.end(),
                          [](const GlTop16Entry &a, const GlTop16Entry &b) { return a.val > b.val; });
        std::memcpy(gtop[dr], row_cands.data(), GL_DFLASH_TOP_K * sizeof(GlTop16Entry));
    }

    // 5. Exact Host CandidateSelector: 8-thread AVX2-vectorized proj_h = h_out[1..7] @ sel_hidden_proj.T!
    float proj_h[kDrafts][kSelRank];
    const float *hp[kDrafts];
    for (uint32_t dr = 0u; dr < kDrafts; ++dr) hp[dr] = h_out.data() + size_t(dr + 1u) * kDim;
    {
        constexpr uint32_t kNumThr = 8u;
        std::thread thrs[kNumThr - 1u];
        auto worker = [&](uint32_t j0, uint32_t j1) {
            for (uint32_t j = j0; j < j1; ++j) {
                const float *__restrict__ wp = sel_hidden_proj_.data() + size_t(j) * kDim;
                for (uint32_t dr = 0u; dr < kDrafts; ++dr) {
                    const float *__restrict__ h = hp[dr];
                    float a = 0.0f;
                    for (uint32_t k = 0u; k < kDim; ++k) a += h[k] * wp[k];
                    proj_h[dr][j] = a;
                }
            }
        };
        for (uint32_t ti = 1u; ti < kNumThr; ++ti) {
            thrs[ti - 1u] = std::thread(worker, (kSelRank * ti) / kNumThr, (kSelRank * (ti + 1u)) / kNumThr);
        }
        worker(0u, kSelRank / kNumThr);
        for (auto &th : thrs) th.join();
    }

    uint32_t pred = anchor_id;
    float pred_vec[kSelRank];
    for (uint32_t dr = 0u; dr < kDrafts; ++dr) {
        const uint16_t *pcb = sel_pred_cb_.data() + size_t(pred) * kSelRank;
        for (uint32_t j = 0u; j < kSelRank; ++j) {
            pred_vec[j] = nc::bf16_to_fp32(pcb[j]) * proj_h[dr][j];
        }
        uint32_t best_id = gtop[dr][0].id;
        float best_sc = -1e30f;
        for (uint32_t k = 0u; k < GL_DFLASH_TOP_K; ++k) {
            const uint32_t cid = gtop[dr][k].id;
            const uint16_t *scb = sel_succ_cb_.data() + size_t(cid) * kSelRank;
            float dot = 0.0f;
            for (uint32_t j = 0u; j < kSelRank; ++j) {
                dot += pred_vec[j] * nc::bf16_to_fp32(scb[j]);
            }
            const float sc = gtop[dr][k].val + dot;
            if (sc > best_sc) {
                best_sc = sc;
                best_id = cid;
            }
        }
        pred = best_id;
        out_drafts[dr] = best_id;
    }

    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double GlimmerRuntime::dflash_propose_15(uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                                          uint32_t out_drafts[15], float *out_hidden_16) {
    if (!has_dflash()) {
        throw std::runtime_error("DFlash2 drafter not loaded");
    }
    constexpr uint32_t kMaskTokenId = 201818u;
    constexpr uint32_t kL = 16u;
    constexpr uint32_t kDrafts = 15u;
    constexpr uint32_t kSelRank = 256u;

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Write unit-RMSNormed noise_embedding[0..15] -> GL_DSCR_PF_X_IN and RoPE[0..15] -> GL_DSCR_PF_ROPE
    std::vector<float> noise(size_t(kL) * kDim);
    unit_rmsnorm_bf16_row(emb_bf16_ + size_t(anchor_id) * kDim, kDim, noise.data());
    unit_rmsnorm_bf16_row(emb_bf16_ + size_t(kMaskTokenId) * kDim, kDim, noise.data() + kDim);
    for (uint32_t r = 2u; r < kL; ++r) {
        std::memcpy(noise.data() + size_t(r) * kDim, noise.data() + kDim, kDim * sizeof(float));
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_X_IN, noise.data(), noise.size() * sizeof(float));

    std::vector<float> rcos(size_t(kL) * 64u), rsin(size_t(kL) * 64u);
    for (uint32_t r = 0u; r < kL; ++r) {
        const double p = double(anchor_pos + r);
        for (uint32_t d = 0u; d < 64u; ++d) {
            const double ang = p * double(inv_freq_[d]);
            rcos[size_t(r) * 64u + d] = float(std::cos(ang));
            rsin[size_t(r) * 64u + d] = float(std::sin(ang));
        }
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_ROPE, rcos.data(), rcos.size() * sizeof(float));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_ROPE + GL_DSCR_PF_ROPE_SIN_OFF, rsin.data(),
                     rsin.size() * sizeof(float));

    // 2. Launch 5-layer DFlash2 (block_size=16) + shared target lm_head + on-device global Top-16 reduction!
    GlDecCmd cmd{};
    cmd.cmd = GL_CMD_DFLASH_STEP;
    cmd.m_rows = kL;
    cmd.flags = 2u;
    cmd.pos[0] = anchor_pos;
    cmd.seq_len[0] = ctx_len;
    launch_cmd_and_wait(cmd, 10.0);

    // 3. Read final normalized hidden[1..15] and already-reduced global top-16[15][16] (only 1,920 B!)
    std::vector<float> h_out(size_t(kL) * kDim);
    if (out_hidden_16 != nullptr) {
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_X_IN, h_out.data(), h_out.size() * sizeof(float));
        std::memcpy(out_hidden_16, h_out.data(), h_out.size() * sizeof(float));
    } else {
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_X_IN + kDim * sizeof(float), h_out.data() + kDim,
                        size_t(kDrafts) * kDim * sizeof(float));
    }

    GlTop16Entry gtop[kDrafts][GL_DFLASH_TOP_K];
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_TOP_OUT, gtop, sizeof(gtop));

    // 4. Exact Host CandidateSelector: 8-thread AVX2-vectorized proj_h = h_out[1..15] @ sel_hidden_proj.T!
    float proj_h[kDrafts][kSelRank];
    const float *hp[kDrafts];
    for (uint32_t dr = 0u; dr < kDrafts; ++dr) hp[dr] = h_out.data() + size_t(dr + 1u) * kDim;
    {
        constexpr uint32_t kNumThr = 8u;
        std::thread thrs[kNumThr - 1u];
        auto worker = [&](uint32_t j0, uint32_t j1) {
            for (uint32_t j = j0; j < j1; ++j) {
                const float *__restrict__ wp = sel_hidden_proj_.data() + size_t(j) * kDim;
                for (uint32_t dr = 0u; dr < kDrafts; ++dr) {
                    const float *__restrict__ h = hp[dr];
                    float a = 0.0f;
                    for (uint32_t k = 0u; k < kDim; ++k) a += h[k] * wp[k];
                    proj_h[dr][j] = a;
                }
            }
        };
        for (uint32_t ti = 1u; ti < kNumThr; ++ti) {
            thrs[ti - 1u] = std::thread(worker, (kSelRank * ti) / kNumThr, (kSelRank * (ti + 1u)) / kNumThr);
        }
        worker(0u, kSelRank / kNumThr);
        for (auto &th : thrs) th.join();
    }

    uint32_t pred = anchor_id;
    float pred_vec[kSelRank];
    for (uint32_t dr = 0u; dr < kDrafts; ++dr) {
        const uint16_t *pcb = sel_pred_cb_.data() + size_t(pred) * kSelRank;
        for (uint32_t j = 0u; j < kSelRank; ++j) {
            pred_vec[j] = nc::bf16_to_fp32(pcb[j]) * proj_h[dr][j];
        }
        uint32_t best_id = gtop[dr][0].id;
        float best_sc = -1e30f;
        for (uint32_t k = 0u; k < GL_DFLASH_TOP_K; ++k) {
            const uint32_t cid = gtop[dr][k].id;
            const uint16_t *scb = sel_succ_cb_.data() + size_t(cid) * kSelRank;
            float dot = 0.0f;
            for (uint32_t j = 0u; j < kSelRank; ++j) {
                dot += pred_vec[j] * nc::bf16_to_fp32(scb[j]);
            }
            const float sc = gtop[dr][k].val + dot;
            if (sc > best_sc) {
                best_sc = sc;
                best_id = cid;
            }
        }
        pred = best_id;
        out_drafts[dr] = best_id;
    }

    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void GlimmerRuntime::dflash_spec_step_ex(uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                                         const uint16_t *block_ids, uint32_t num_blocks, uint32_t block_size,
                                         uint32_t *out_emitted, uint32_t &out_n_emitted, double &out_draft_ms,
                                         double &out_verify_ms, double &out_ctx_ms) {
    if (block_size == 8u) {
        dflash_spec_step(anchor_id, anchor_pos, ctx_len, block_ids, num_blocks, out_emitted, out_n_emitted,
                         out_draft_ms, out_verify_ms, out_ctx_ms);
        return;
    }
    if (block_size != 16u) {
        throw std::runtime_error("dflash_spec_step_ex block_size must be 8 or 16");
    }
    uint32_t drafts[15]{};
    out_draft_ms = dflash_propose_15(anchor_id, anchor_pos, ctx_len, drafts);

    uint32_t block[16]{}, pos[16]{}, slen[16]{}, target_top1[16]{};
    block[0] = anchor_id;
    for (uint32_t i = 0u; i < 15u; ++i) block[i + 1u] = drafts[i];
    for (uint32_t r = 0u; r < 16u; ++r) {
        pos[r] = anchor_pos + r;
        slen[r] = pos[r] + 1u;
    }
    set_page_table(0u, block_ids, num_blocks, 2048u);
    const DecodeStepStats st = decode_step(16u, block, pos, slen, target_top1, nullptr, nullptr, nullptr, 0u,
                                           num_layers_, true, true, true, true, nullptr, 2048u);
    out_verify_ms = st.wall_ms;

    uint32_t acc = 0u;
    while (acc < 15u && drafts[acc] == target_top1[acc]) {
        out_emitted[acc] = drafts[acc];
        ++acc;
    }
    out_emitted[acc] = target_top1[acc];
    out_n_emitted = acc + 1u;

    // Target taps for 16-row verify landed in GL_DSCR_PF_TAPS -> commit in chunks of <= 8 via dflash_append_ctx!
    double c_ms = 0.0;
    for (uint32_t off = 0u; off < out_n_emitted; off += GL_MAX_M) {
        const uint32_t sub = std::min<uint32_t>(GL_MAX_M, out_n_emitted - off);
        c_ms += dflash_append_ctx(sub, pos + off, off, true);
    }
    out_ctx_ms = c_ms;
}

void GlimmerRuntime::dflash_spec_step(uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                                      const uint16_t *block_ids, uint32_t num_blocks, uint32_t out_emitted[8],
                                      uint32_t &out_n_emitted, double &out_draft_ms, double &out_verify_ms,
                                      double &out_ctx_ms) {
    uint32_t drafts[7]{};
    const bool allow_copy = !(std::getenv("GL_NO_COPY_DRAFT") && std::getenv("GL_NO_COPY_DRAFT")[0] == '1');
    if (allow_copy && copy_drafter_.propose(anchor_id, drafts, 7u)) {
        out_draft_ms = 0.0;
    } else {
        out_draft_ms = dflash_propose_7(anchor_id, anchor_pos, ctx_len, drafts);
    }

    uint32_t block[GL_MAX_M]{}, pos[GL_MAX_M]{}, slen[GL_MAX_M]{}, target_top1[GL_MAX_M]{};
    block[0] = anchor_id;
    for (uint32_t i = 0u; i < 7u; ++i) block[i + 1u] = drafts[i];
    for (uint32_t r = 0u; r < GL_MAX_M; ++r) {
        pos[r] = anchor_pos + r;
        slen[r] = pos[r] + 1u;
    }
    set_page_table(0u, block_ids, num_blocks);
    const DecodeStepStats st = decode_step(GL_MAX_M, block, pos, slen, target_top1, nullptr, nullptr, nullptr, 0u,
                                           num_layers_, true, true, true, true);
    out_verify_ms = st.wall_ms;

    uint32_t acc = 0u;
    while (acc < 7u && drafts[acc] == target_top1[acc]) {
        out_emitted[acc] = drafts[acc];
        ++acc;
    }
    out_emitted[acc] = target_top1[acc];
    out_n_emitted = acc + 1u;
    copy_drafter_.add(block, out_n_emitted);

    out_ctx_ms = dflash_append_ctx(out_n_emitted, pos);
}

double GlimmerRuntime::dflash_append_ctx_batch(uint32_t m_rows, const uint8_t *slot_ids, const uint32_t *pos,
                                               const uint32_t *src_tap_rows, bool from_pf64) {
    if (!has_dflash() || m_rows == 0u || m_rows > GL_MAX_M32) {
        throw std::runtime_error("dflash_append_ctx_batch invalid state or m_rows");
    }
    const auto t0 = std::chrono::steady_clock::now();
    GlBatch32Meta meta{};
    std::vector<float> rcos(size_t(m_rows) * 64u), rsin(size_t(m_rows) * 64u);
    for (uint32_t r = 0u; r < m_rows; ++r) {
        meta.slot_id[r] = slot_ids[r];
        meta.pos[r] = pos[r];
        meta.top1_token[r] = src_tap_rows[r];
        const double p = double(pos[r]);
        for (uint32_t d = 0u; d < 64u; ++d) {
            const double ang = p * double(inv_freq_[d]);
            rcos[size_t(r) * 64u + d] = float(std::cos(ang));
            rsin[size_t(r) * 64u + d] = float(std::sin(ang));
        }
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_B32_META, &meta, sizeof(meta));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_ROPE, rcos.data(), rcos.size() * sizeof(float));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_ROPE + GL_DSCR_PF_ROPE_SIN_OFF, rsin.data(),
                     rsin.size() * sizeof(float));

    GlDecCmd cmd{};
    cmd.cmd = GL_CMD_DFLASH_APPEND_CTX_BATCH;
    cmd.m_rows = m_rows;
    cmd.flags = from_pf64 ? 1u : 0u;
    launch_cmd_and_wait(cmd, 5.0);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double GlimmerRuntime::dflash_propose_batch(uint32_t B, uint32_t block_size, const uint32_t *anchor_ids,
                                            const uint32_t *anchor_pos, const uint32_t *ctx_lens,
                                            uint32_t *out_drafts, const uint8_t *ring_slots) {
    if (!has_dflash() || B == 0u || B > GL_DFLASH_BATCH_SLOTS || block_size < 2u || block_size > 16u ||
        B * block_size > GL_MAX_M32) {
        throw std::runtime_error("dflash_propose_batch invalid B/block_size");
    }
    constexpr uint32_t kMaskTokenId = 201818u;
    constexpr uint32_t kSelRank = 256u;
    const uint32_t m_rows = B * block_size;
    const uint32_t kDraftsPerSlot = block_size - 1u;
    const uint32_t n_drafts = B * kDraftsPerSlot;
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<float> noise(size_t(B + 1u) * kDim);
    unit_rmsnorm_bf16_row(emb_bf16_ + size_t(kMaskTokenId) * kDim, kDim, noise.data() + size_t(B) * kDim);
    GlBatch32Meta meta{};
    meta.num_slots = B;
    std::vector<float> rcos(size_t(m_rows) * 64u), rsin(size_t(m_rows) * 64u);
    for (uint32_t s = 0u; s < B; ++s) {
        const uint32_t r0 = s * block_size;
        meta.slot_r0[s] = uint8_t(r0);
        meta.slot_rc[s] = uint8_t(block_size);
        meta.slot_ring_id[s] = (ring_slots != nullptr) ? ring_slots[s] : uint8_t(s);
        meta.slot_ctx_len[s] = ctx_lens[s];
        unit_rmsnorm_bf16_row(emb_bf16_ + size_t(anchor_ids[s]) * kDim, kDim, noise.data() + size_t(s) * kDim);
        for (uint32_t sub = 0u; sub < block_size; ++sub) {
            const uint32_t r = r0 + sub;
            meta.slot_id[r] = uint8_t(s);
            meta.pos[r] = anchor_pos[s] + sub;
            meta.seq_len[r] = meta.pos[r] + 1u;
            const double p = double(meta.pos[r]);
            for (uint32_t d = 0u; d < 64u; ++d) {
                const double ang = p * double(inv_freq_[d]);
                rcos[size_t(r) * 64u + d] = float(std::cos(ang));
                rsin[size_t(r) * 64u + d] = float(std::sin(ang));
            }
        }
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_X_IN, noise.data(), noise.size() * sizeof(float));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_B32_META, &meta, sizeof(meta));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_ROPE, rcos.data(), rcos.size() * sizeof(float));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_ROPE + GL_DSCR_PF_ROPE_SIN_OFF, rsin.data(),
                     rsin.size() * sizeof(float));

    const auto td0 = std::chrono::steady_clock::now();
    GlDecCmd cmd{};
    cmd.cmd = GL_CMD_DFLASH_STEP_BATCH;
    cmd.m_rows = m_rows;
    cmd.flags = 2u; // run shared lm_head + on-device top-16
    const uint32_t df_cyc = launch_cmd_and_wait(cmd, 10.0);
    const auto td1 = std::chrono::steady_clock::now();

    static thread_local std::vector<float> h_out;
    h_out.resize(size_t(n_drafts) * kDim);
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_X_IN, h_out.data(), h_out.size() * sizeof(float));
    static thread_local std::vector<GlTop16Entry> gtop;
    gtop.resize(size_t(n_drafts) * GL_DFLASH_TOP_K);
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_TOP_OUT, gtop.data(), gtop.size() * sizeof(GlTop16Entry));
    const auto td2 = std::chrono::steady_clock::now();

    // Exact Host CandidateSelector: zero-spawn persistent 8-thread pool + 4-way unrolled dot product!
    float proj_h[GL_MAX_M32][kSelRank];
    const float *hp[GL_MAX_M32];
    for (uint32_t dr = 0u; dr < n_drafts; ++dr) hp[dr] = h_out.data() + size_t(dr) * kDim;
    struct PersistentSelPool {
        enum : uint32_t { kN = 8u };
        std::mutex mu;
        std::condition_variable cv_go, cv_done;
        uint64_t gen = 0;
        uint32_t active = 0;
        bool stop = false;
        const float *w_base = nullptr;
        const float *const *hp_arr = nullptr;
        float (*out_arr)[kSelRank] = nullptr;
        uint32_t n_dr = 0;
        std::thread thrs[kN - 1u];
        PersistentSelPool() {
            for (uint32_t ti = 1u; ti < kN; ++ti) {
                thrs[ti - 1u] = std::thread([this, ti]() {
                    const uint32_t j0 = (kSelRank * ti) / kN;
                    const uint32_t j1 = (kSelRank * (ti + 1u)) / kN;
                    uint64_t my_gen = 0;
                    for (;;) {
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_go.wait(lk, [&]() { return stop || gen != my_gen; });
                            if (stop) return;
                            my_gen = gen;
                        }
                        run_slice(j0, j1);
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            if (--active == 0u) cv_done.notify_one();
                        }
                    }
                });
            }
        }
        ~PersistentSelPool() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_go.notify_all();
            for (auto &t : thrs) {
                if (t.joinable()) t.join();
            }
        }
        void run_slice(uint32_t j0, uint32_t j1) const {
            const uint32_t nd = n_dr;
            for (uint32_t j = j0; j < j1; ++j) {
                const float *__restrict__ wp = w_base + size_t(j) * kDim;
                uint32_t dr = 0u;
                for (; dr + 4u <= nd; dr += 4u) {
                    const float *__restrict__ h0 = hp_arr[dr + 0u];
                    const float *__restrict__ h1 = hp_arr[dr + 1u];
                    const float *__restrict__ h2 = hp_arr[dr + 2u];
                    const float *__restrict__ h3 = hp_arr[dr + 3u];
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (uint32_t k = 0u; k < kDim; ++k) {
                        const float w = wp[k];
                        a0 += h0[k] * w; a1 += h1[k] * w; a2 += h2[k] * w; a3 += h3[k] * w;
                    }
                    out_arr[dr + 0u][j] = a0; out_arr[dr + 1u][j] = a1;
                    out_arr[dr + 2u][j] = a2; out_arr[dr + 3u][j] = a3;
                }
                for (; dr < nd; ++dr) {
                    const float *__restrict__ h = hp_arr[dr];
                    float a = 0.0f;
                    for (uint32_t k = 0u; k < kDim; ++k) a += h[k] * wp[k];
                    out_arr[dr][j] = a;
                }
            }
        }
        void execute(const float *w, const float *const *h_ptrs, float (*out)[kSelRank], uint32_t nd) {
            {
                std::lock_guard<std::mutex> lk(mu);
                w_base = w; hp_arr = h_ptrs; out_arr = out; n_dr = nd;
                active = kN - 1u;
                ++gen;
            }
            cv_go.notify_all();
            run_slice(0u, kSelRank / kN);
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return active == 0u; });
        }
    };
    static PersistentSelPool sel_pool;
    sel_pool.execute(sel_hidden_proj_.data(), hp, proj_h, n_drafts);

    float pred_vec[kSelRank];
    for (uint32_t s = 0u; s < B; ++s) {
        uint32_t pred = anchor_ids[s];
        for (uint32_t sub = 0u; sub < kDraftsPerSlot; ++sub) {
            const uint32_t dr = s * kDraftsPerSlot + sub;
            const uint16_t *pcb = sel_pred_cb_.data() + size_t(pred) * kSelRank;
            const float *ph = proj_h[dr];
            for (uint32_t j = 0u; j < kSelRank; ++j) {
                pred_vec[j] = nc::bf16_to_fp32(pcb[j]) * ph[j];
            }
            const GlTop16Entry *gt = gtop.data() + size_t(dr) * GL_DFLASH_TOP_K;
            uint32_t best_id = gt[0].id;
            float best_sc = -1e30f;
            for (uint32_t k = 0u; k < GL_DFLASH_TOP_K; ++k) {
                const uint32_t cid = gt[k].id;
                const uint16_t *scb = sel_succ_cb_.data() + size_t(cid) * kSelRank;
                float dot = 0.0f;
                for (uint32_t j = 0u; j < kSelRank; ++j) {
                    dot += pred_vec[j] * nc::bf16_to_fp32(scb[j]);
                }
                const float sc = gt[k].val + dot;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_id = cid;
                }
            }
            pred = best_id;
            out_drafts[dr] = best_id;
        }
    }
    const auto td3 = std::chrono::steady_clock::now();
    static const bool df_prof = (std::getenv("GL_DF_PROF") != nullptr);
    if (df_prof) {
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::printf("[gl_df B=%u K=%u] tot=%.2f (prep=%.2f dev=%.2f[cyc=%.2f] rd=%.2f sel=%.2f)\n",
                    B, block_size, ms(t0, td3), ms(t0, td0), ms(td0, td1), double(df_cyc) / 1.35e6,
                    ms(td1, td2), ms(td2, td3));
    }
    return std::chrono::duration<double, std::milli>(td3 - t0).count();
}

void GlimmerRuntime::dflash_spec_step_batch(uint32_t B, uint32_t block_size, const uint32_t *anchor_ids,
                                            const uint32_t *anchor_pos, const uint32_t *ctx_lens,
                                            const uint16_t *const *block_ids, const uint32_t *num_blocks,
                                            uint32_t *out_emitted, uint32_t *out_n_emitted, double &out_draft_ms,
                                            double &out_verify_ms, double &out_ctx_ms, const uint8_t *ring_slots) {
    const uint32_t m_rows = B * block_size;
    const uint32_t kDraftsPerSlot = block_size - 1u;
    std::vector<uint32_t> drafts(size_t(B) * kDraftsPerSlot, 0u);
    out_draft_ms = dflash_propose_batch(B, block_size, anchor_ids, anchor_pos, ctx_lens, drafts.data(), ring_slots);

    // Prepare multi-causal GL_CMD_DECODE_BATCH32 verify across all B users simultaneously!
    const auto tv0 = std::chrono::steady_clock::now();
    std::vector<float> x_in(size_t(m_rows) * kDim);
    GlBatch32Meta meta{};
    uint32_t pt_stride = 64u;
    for (uint32_t s = 0u; s < B; ++s) {
        const uint32_t need = ((anchor_pos[s] + block_size + 63u) >> 6);
        const uint32_t nb_s = std::min<uint32_t>(num_blocks[s], std::max<uint32_t>(need, 1u));
        if (nb_s > pt_stride) pt_stride = nb_s;
    }
    pt_stride = (pt_stride + 31u) & ~31u; // 64B aligned row stride in u16!
    std::vector<uint16_t> pt_all(size_t(B) * pt_stride, 0u);
    meta.pt_stride_u16 = pt_stride;
    meta.num_slots = B;
    std::vector<float> rcos(size_t(m_rows) * 64u), rsin(size_t(m_rows) * 64u);
    for (uint32_t s = 0u; s < B; ++s) {
        const uint32_t copy_n = std::min<uint32_t>(num_blocks[s], pt_stride);
        std::memcpy(pt_all.data() + size_t(s) * pt_stride, block_ids[s], size_t(copy_n) * sizeof(uint16_t));
        const uint32_t r0 = s * block_size;
        meta.slot_r0[s] = uint8_t(r0);
        meta.slot_rc[s] = uint8_t(block_size);
        for (uint32_t sub = 0u; sub < block_size; ++sub) {
            const uint32_t r = r0 + sub;
            const uint32_t tid = (sub == 0u) ? anchor_ids[s] : drafts[s * kDraftsPerSlot + (sub - 1u)];
            unit_rmsnorm_bf16_row(emb_bf16_ + size_t(tid) * kDim, kDim, x_in.data() + size_t(r) * kDim);
            meta.slot_id[r] = uint8_t(s);
            meta.pos[r] = anchor_pos[s] + sub;
            meta.seq_len[r] = meta.pos[r] + 1u;
            const double p = double(meta.pos[r]);
            for (uint32_t d = 0u; d < 64u; ++d) {
                const double ang = p * double(inv_freq_[d]);
                rcos[size_t(r) * 64u + d] = float(std::cos(ang));
                rsin[size_t(r) * 64u + d] = float(std::sin(ang));
            }
        }
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PAGE_TABLE, pt_all.data(), pt_all.size() * sizeof(uint16_t));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_X_IN, x_in.data(), x_in.size() * sizeof(float));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_B32_META, &meta, sizeof(meta));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_ROPE, rcos.data(), rcos.size() * sizeof(float));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_PF_ROPE + GL_DSCR_PF_ROPE_SIN_OFF, rsin.data(),
                     rsin.size() * sizeof(float));

    GlDecCmd cmd{};
    cmd.cmd = GL_CMD_DECODE_BATCH32;
    cmd.m_rows = m_rows;
    cmd.layer_start = 0u;
    cmd.layer_count = num_layers_;
    cmd.flags = 1u | 2u | 16u | 32u; // write_kv | run_lmh | causal_pf | capture_taps!
    launch_cmd_and_wait(cmd, 30.0);

    GlBatch32Meta meta_out{};
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + GL_DSCR_B32_META, &meta_out, sizeof(meta_out));
    out_verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

    // Exact greedy verification per user + gather accepted target taps into ONE batched ctx commit!
    uint8_t ctx_slots[GL_MAX_M32]{};
    uint32_t ctx_pos[GL_MAX_M32]{}, ctx_src_r[GL_MAX_M32]{};
    uint32_t n_ctx_rows = 0u;
    for (uint32_t s = 0u; s < B; ++s) {
        const uint32_t r0 = s * block_size;
        uint32_t acc = 0u;
        while (acc < kDraftsPerSlot && drafts[s * kDraftsPerSlot + acc] == meta_out.top1_token[r0 + acc]) {
            out_emitted[s * block_size + acc] = drafts[s * kDraftsPerSlot + acc];
            ++acc;
        }
        out_emitted[s * block_size + acc] = meta_out.top1_token[r0 + acc];
        const uint32_t n_em = acc + 1u;
        out_n_emitted[s] = n_em;
        const uint8_t ring_s = (ring_slots != nullptr) ? ring_slots[s] : uint8_t(s);
        for (uint32_t k = 0u; k < n_em; ++k) {
            ctx_slots[n_ctx_rows] = ring_s;
            ctx_pos[n_ctx_rows] = anchor_pos[s] + k;
            ctx_src_r[n_ctx_rows] = r0 + k;
            ++n_ctx_rows;
        }
    }
    out_ctx_ms = dflash_append_ctx_batch(n_ctx_rows, ctx_slots, ctx_pos, ctx_src_r, true);
}

void GlimmerRuntime::cpu_ref_forward(const std::vector<uint32_t> &tokens, uint32_t num_layers_eval,
                                     std::vector<float> &out_last_hidden, std::vector<float> &out_last_logits) {
    const uint32_t T = uint32_t(tokens.size());
    std::vector<std::vector<float>> h(T, std::vector<float>(kDim));
    for (uint32_t t = 0u; t < T; ++t) {
        unit_rmsnorm_bf16_row(emb_bf16_ + size_t(tokens[t]) * kDim, kDim, h[t].data());
    }

    auto rms_norm = [](const std::vector<float> &x, const std::vector<float> &w, float eps, std::vector<float> &out) {
        double ss = 0.0;
        for (float v : x) ss += double(v) * double(v);
        const float ir = 1.0f / std::sqrt(float(ss / double(x.size())) + eps);
        out.resize(x.size());
        for (size_t i = 0u; i < x.size(); ++i) out[i] = x[i] * ir * w[i];
    };

    // Bank-striped matvec on CPU using exact unpacked GLQ strips (multi-threaded!)
    auto striped_mv = [&](const std::string &name, const std::vector<std::vector<float>> &xs,
                          std::vector<std::vector<float>> &ys) {
        const GlqEntry &e = reader_->find(name);
        const uint32_t K = e.cols;
        const uint32_t N = e.num_strips * 16u;
        const GlqFormat fmt = GlqFormat(e.format);
        std::vector<uint8_t> raw(size_t(e.size_bytes));
        reader_->read_tensor(e, raw.data(), false);
        const size_t bank_bytes = size_t(e.size_bytes / kNumBanks);

        ys.assign(xs.size(), std::vector<float>(N, 0.0f));
        const uint32_t nt = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
        std::vector<std::thread> ths;
        for (uint32_t ti = 0u; ti < nt; ++ti) {
            ths.emplace_back([&, ti]() {
                std::vector<float> wr(K);
                for (uint32_t s = ti; s < e.num_strips; s += nt) {
                    const uint32_t b = s & 7u;
                    const uint32_t ls = s >> 3;
                    const uint8_t *sp = raw.data() + size_t(b) * bank_bytes + size_t(ls) * e.strip_bytes;
                    for (uint32_t n = 0u; n < 16u; ++n) {
                        unpack_strip_row_host(sp, K, fmt, n, wr.data());
                        for (size_t t = 0u; t < xs.size(); ++t) {
                            double acc = 0.0;
                            for (uint32_t k = 0u; k < K; ++k) acc += double(xs[t][k]) * double(wr[k]);
                            ys[t][s * 16u + n] = float(acc);
                        }
                    }
                }
            });
        }
        for (auto &th : ths) th.join();
    };

    for (uint32_t l = 0u; l < num_layers_eval; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        const auto nw_in = reader_->read_f32(p + "norm_in");
        const auto nw_pa = reader_->read_f32(p + "norm_post_attn");
        const auto nw_pf = reader_->read_f32(p + "norm_pre_ff");
        const auto nw_pff = reader_->read_f32(p + "norm_post_ff");

        std::vector<std::vector<float>> x_in(T);
        for (uint32_t t = 0u; t < T; ++t) rms_norm(h[t], nw_in, kRmsEps, x_in[t]);

        std::vector<std::vector<float>> qkvg;
        striped_mv(p + "qkvg", x_in, qkvg);

        auto qk_norm_rope = [&](float *v, uint32_t pos) {
            double ss = 0.0;
            for (uint32_t d = 0u; d < kHeadDim; ++d) ss += double(v[d]) * double(v[d]);
            const float ir = 1.0f / std::sqrt(float(ss / double(kHeadDim)) + kRmsEps);
            for (uint32_t d = 0u; d < kHeadDim; ++d) v[d] *= ir;
            if (!is_global_layer(l)) {
                for (uint32_t d = 0u; d < 64u; ++d) {
                    const float c = std::cos(float(pos) * inv_freq_[d]);
                    const float s = std::sin(float(pos) * inv_freq_[d]);
                    const float x0 = v[d], x1 = v[d + 64u];
                    v[d] = x0 * c - x1 * s;
                    v[d + 64u] = x1 * c + x0 * s;
                }
            }
        };

        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t qh = 0u; qh < kQHeads; ++qh) qk_norm_rope(&qkvg[t][qh * kHeadDim], t);
            for (uint32_t hk = 0u; hk < kKvHeads; ++hk) qk_norm_rope(&qkvg[t][kQDim + hk * kHeadDim], t);
        }

        std::vector<std::vector<float>> attn_gated(T, std::vector<float>(kQDim, 0.0f));
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t t0 = (is_global_layer(l) || t + 1u <= kSlidingWindow) ? 0u : (t + 1u - kSlidingWindow);
            for (uint32_t qh = 0u; qh < kQHeads; ++qh) {
                const uint32_t hk = qh / kGqaGroup;
                const float *qp = &qkvg[t][qh * kHeadDim];
                std::vector<float> scores(t + 1u - t0);
                float mx = -1e30f;
                for (uint32_t j = t0; j <= t; ++j) {
                    const float *kp = &qkvg[j][kQDim + hk * kHeadDim];
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < kHeadDim; ++d) dot += double(qp[d]) * double(kp[d]);
                    scores[j - t0] = float(dot) * kAttnScale;
                    mx = std::max(mx, scores[j - t0]);
                }
                double sum_e = 0.0;
                for (float &sc : scores) { sc = std::exp(sc - mx); sum_e += sc; }
                const float *gp = &qkvg[t][kQDim + 2u * kKvDim + qh * kHeadDim];
                for (uint32_t d = 0u; d < kHeadDim; ++d) {
                    double acc = 0.0;
                    for (uint32_t j = t0; j <= t; ++j) {
                        acc += double(scores[j - t0]) * double(qkvg[j][kQDim + kKvDim + hk * kHeadDim + d]);
                    }
                    const float sig = 1.0f / (1.0f + std::exp(-gp[d]));
                    attn_gated[t][qh * kHeadDim + d] = float(acc / sum_e) * sig;
                }
            }
        }

        std::vector<std::vector<float>> o_out;
        striped_mv(p + "o_proj", attn_gated, o_out);
        for (uint32_t t = 0u; t < T; ++t) {
            std::vector<float> pa;
            rms_norm(o_out[t], nw_pa, kPostNormEps, pa);
            for (uint32_t i = 0u; i < kDim; ++i) h[t][i] += pa[i];
        }

        std::vector<std::vector<float>> ff_in(T);
        for (uint32_t t = 0u; t < T; ++t) rms_norm(h[t], nw_pf, kRmsEps, ff_in[t]);

        // Interleaved mlp_gu: strip 2*p = gate strip p, strip 2*p+1 = up strip p
        std::vector<std::vector<float>> gu_out;
        striped_mv(p + "mlp_gu", ff_in, gu_out);
        std::vector<std::vector<float>> mlp_h(T, std::vector<float>(kInter));
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t sp = 0u; sp < (kInter >> 4); ++sp) {
                const uint32_t b = sp & 7u;
                const uint32_t lp = sp >> 3;
                // Wait: in pack_mlp_gu_bank_major, pair sp -> bank b = sp&7, local strips 2*lp and 2*lp+1.
                // In striped_mv, global strip s -> bank s&7, local strip s>>3 -> so local strip 2*lp has global strip b + 8*(2*lp) = b + 16*lp!
                const uint32_t g_gate = b + 16u * lp;
                const uint32_t g_up = b + 8u * (2u * lp + 1u);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float gv = gu_out[t][g_gate * 16u + k];
                    const float uv = gu_out[t][g_up * 16u + k];
                    mlp_h[t][sp * 16u + k] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
            }
        }

        std::vector<std::vector<float>> dn_out;
        striped_mv(p + "mlp_down", mlp_h, dn_out);
        for (uint32_t t = 0u; t < T; ++t) {
            std::vector<float> pff;
            rms_norm(dn_out[t], nw_pff, kPostNormEps, pff);
            for (uint32_t i = 0u; i < kDim; ++i) h[t][i] += pff[i];
        }
    }

    out_last_hidden = h[T - 1u];

    // Final norm + LM head + softcap on last token
    const auto nf = reader_->read_f32("norm_final");
    std::vector<std::vector<float>> fin(1u);
    rms_norm(h[T - 1u], nf, kRmsEps, fin[0]);
    std::vector<std::vector<float>> lg;
    striped_mv("lm_head", fin, lg);
    out_last_logits.resize(kVocabSize);
    for (uint32_t v = 0u; v < kVocabSize; ++v) {
        out_last_logits[v] = kLogitSoftcap * std::tanh(lg[0][v] * kLogitPreScale);
    }
}

} // namespace gl
