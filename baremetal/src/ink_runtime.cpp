// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Host-side bare-metal runtime for Inkling-2-Mini on 1x Blackhole P150.
#include "ink_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unistd.h>

namespace ink {
namespace {

constexpr uint8_t kBriscInkDecBin[] = {
#include "brisc_ink_dec.inc"
};
constexpr uint8_t kWorkerInkNcriscBin[] = {
#include "worker_ink_dec_ncrisc.inc"
};
constexpr uint8_t kWorkerInkTrisc0Bin[] = {
#include "worker_ink_dec_trisc0.inc"
};
constexpr uint8_t kWorkerInkTrisc1Bin[] = {
#include "worker_ink_dec_trisc1.inc"
};
constexpr uint8_t kWorkerInkTrisc2Bin[] = {
#include "worker_ink_dec_trisc2.inc"
};

static_assert(sizeof(kBriscInkDecBin) < INK_CFG_ADDR, "brisc_ink_dec overlaps INK_CFG_ADDR");
static_assert(sizeof(kWorkerInkNcriscBin) <= (INK_TRISC0_ADDR - INK_NCRISC_ADDR), "ncrisc overflow");
static_assert(sizeof(kWorkerInkTrisc0Bin) <= (INK_TRISC1_ADDR - INK_TRISC0_ADDR), "trisc0 overflow");
static_assert(sizeof(kWorkerInkTrisc1Bin) <= (INK_TRISC2_ADDR - INK_TRISC1_ADDR), "trisc1 overflow");
static_assert(sizeof(kWorkerInkTrisc2Bin) <= (0x17E000u - INK_TRISC2_ADDR), "trisc2 overflow");

uint32_t align_up32(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

} // namespace

Inkling2Runtime::~Inkling2Runtime() { close(); }

void Inkling2Runtime::open(const std::string &inkq_path, uint32_t max_kv_blocks, uint32_t max_slots,
                           const std::string &mtp_path) {
    close();
    const auto t0 = std::chrono::steady_clock::now();

    file_.open(inkq_path);
    const InkqEntry &emb_e = file_.require("embed.weight");
    emb_bf16_ = reinterpret_cast<const uint16_t *>(file_.ptr(emb_e));
    max_kv_blocks_ = max_kv_blocks;
    max_slots_ = max_slots;
    std::memset(&mtp_cfg_, 0, sizeof(mtp_cfg_));
    if (!mtp_path.empty()) {
        mtp_file_.open(mtp_path);
        mtp_cfg_.has_mtp = 1u;
    }

    sess_.open(TtFirmwareBackend::silicon, nullptr, 1u);
    sess_.hold_all_brisc();
    sess_.apply_dvfs(1350u, true);
    num_cores_ = uint32_t(sess_.grid(0u).coords.size());

    load_weights_to_dram();
    boot_decode_firmware();
    open_ = true;

    const double ping_ms = ping();
    startup_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[ink_runtime] Ready: 24L (48 apps)%s, %u cores, %u full KV blks, %u slots, boot=%.1f ms, ping=%.3f ms\n",
                mtp_cfg_.has_mtp ? " + 3L MTP" : "", num_cores_, max_kv_blocks_, max_slots_, startup_ms_, ping_ms);
    std::fflush(stdout);
}

void Inkling2Runtime::close() {
    if (open_) {
        try {
            InkDecCmd stop{};
            stop.cmd = INK_CMD_STOP;
            launch_cmd_and_wait(stop, 2.0);
        } catch (...) {
        }
        open_ = false;
    }
    sess_.close();
    mtp_file_.close();
    file_.close();
    emb_bf16_ = nullptr;
    std::memset(&mtp_cfg_, 0, sizeof(mtp_cfg_));
}

void Inkling2Runtime::load_weights_to_dram() {
    // Channel 0..7 scratch (128 MiB/bank: 0..64 MiB core + 64..128 MiB Phase A/B prefill state up to N=2048!)
    uint32_t ch0_off = 0x01000000u;
    scratch_dram_addr_ = ch0_off;
    ch0_off = align_up32(ch0_off + 128u * 1024u * 1024u, 4096u);

    auto upload_ch0 = [&](const std::string &name) -> uint32_t {
        const InkqEntry &e = file_.require(name);
        const uint32_t addr = ch0_off;
        sess_.write_dram(0u, 0u, addr, file_.ptr(e), size_t(e.size));
        ch0_off = align_up32(ch0_off + uint32_t(e.size), 4096u);
        return addr;
    };

    std::memset(layers_, 0, sizeof(layers_));
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        layers_[l].is_full = is_full_attn_layer(l) ? 1u : 0u;
        layers_[l].is_loop = is_loop_layer(l) ? 1u : 0u;
        layers_[l].is_boundary = is_block_boundary(l) ? 1u : 0u;
        layers_[l].router_bias_dram = upload_ch0(p + "moe.router_bias");
        layers_[l].moe_f13_dram = upload_ch0(p + "moe.f13");
        layers_[l].moe_f2_dram = upload_ch0(p + "moe.f2");
    }

    // Bank-uniform region across all 8 banks
    uint32_t bank_off = align_up32(ch0_off, 65536u);
    std::vector<uint8_t> bank_buf;

    // 1. Direct bank-major striped upload (already bank-major round-robin in .inkq)
    auto upload_bank_major = [&](const std::string &name) -> uint32_t {
        const InkqEntry &e = file_.require(name);
        const size_t bank_bytes = size_t(e.size / kNumBanks);
        const uint8_t *base = file_.ptr(e);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            sess_.write_dram(0u, b, addr, base + b * bank_bytes, bank_bytes);
        }
        bank_off = align_up32(bank_off + uint32_t(bank_bytes), 4096u);
        return addr;
    };

    // 2. Re-index round-robin bank-major strips -> block-bank-major (bank b gets global strips [b*spb .. (b+1)*spb))
    auto upload_block_bank_major = [&](const std::string &name) -> uint32_t {
        const InkqEntry &e = file_.require(name);
        const uint32_t spb = e.num_strips / kNumBanks;
        const size_t sb = size_t(e.strip_bytes);
        const size_t bank_bytes = size_t(spb) * sb;
        const uint8_t *base = file_.ptr(e);
        bank_buf.resize(bank_bytes);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            for (uint32_t ls = 0u; ls < spb; ++ls) {
                const uint32_t g = b * spb + ls; // global strip index
                const uint32_t src_b = g & 7u;
                const uint32_t src_ls = g >> 3;
                const uint8_t *src = base + (size_t(src_b) * spb + src_ls) * sb;
                std::memcpy(bank_buf.data() + ls * sb, src, sb);
            }
            sess_.write_dram(0u, b, addr, bank_buf.data(), bank_bytes);
        }
        bank_off = align_up32(bank_off + uint32_t(bank_bytes), 4096u);
        return addr;
    };

    // 3. wr_sink: 32 strips total in .inkq (0..23 = r, 24..25 = sink).
    //    Upload 5 strips per bank b: [b*3+0, b*3+1, b*3+2, 24, 25]!
    auto upload_wr_sink = [&](const std::string &name) -> uint32_t {
        const InkqEntry &e = file_.require(name);
        const uint32_t src_spb = e.num_strips / kNumBanks; // 4
        const size_t sb = size_t(e.strip_bytes);
        const size_t bank_bytes = 5u * sb;
        const uint8_t *base = file_.ptr(e);
        bank_buf.resize(bank_bytes);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            uint32_t g_idx[5] = {b * 3u + 0u, b * 3u + 1u, b * 3u + 2u, 24u, 25u};
            for (uint32_t ls = 0u; ls < 5u; ++ls) {
                const uint32_t g = g_idx[ls];
                const uint32_t src_b = g & 7u;
                const uint32_t src_ls = g >> 3;
                const uint8_t *src = base + (size_t(src_b) * src_spb + src_ls) * sb;
                std::memcpy(bank_buf.data() + ls * sb, src, sb);
            }
            sess_.write_dram(0u, b, addr, bank_buf.data(), bank_bytes);
        }
        bank_off = align_up32(bank_off + uint32_t(bank_bytes), 4096u);
        return addr;
    };

    // 4. Transpose rel_proj [16, 1024] BF16 -> [1024, 16] BF16 and replicate on all 8 banks
    auto upload_rel_proj = [&](const std::string &name) -> uint32_t {
        const InkqEntry &e = file_.require(name);
        const auto *src = reinterpret_cast<const uint16_t *>(file_.ptr(e));
        std::vector<uint16_t> tr(1024u * 16u);
        for (uint32_t r = 0u; r < 16u; ++r) {
            for (uint32_t d = 0u; d < 1024u; ++d) {
                tr[d * 16u + r] = src[r * 1024u + d];
            }
        }
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            sess_.write_dram(0u, b, addr, tr.data(), tr.size() * sizeof(uint16_t));
        }
        bank_off = align_up32(bank_off + uint32_t(tr.size() * sizeof(uint16_t)), 4096u);
        return addr;
    };

    // 5. Strip-stripe [rows, 2304] (elem_bytes = 2 for BF16, 4 for F32) -> per bank [rows, 18 strips, 16 elems]
    auto upload_striped_vec = [&](const std::string &name, uint32_t rows, uint32_t elem_bytes) -> uint32_t {
        const InkqEntry &e = file_.require(name);
        const uint8_t *src = file_.ptr(e);
        const size_t strip_b = 16u * elem_bytes;
        const size_t row_b = kDim * elem_bytes;
        const size_t bank_row_b = kDimSpb * strip_b;
        const size_t bank_bytes = size_t(rows) * bank_row_b;
        bank_buf.resize(bank_bytes);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t ls = 0u; ls < kDimSpb; ++ls) {
                    const uint32_t g = ls * kNumBanks + b;
                    std::memcpy(bank_buf.data() + r * bank_row_b + ls * strip_b,
                                src + r * row_b + g * strip_b, strip_b);
                }
            }
            sess_.write_dram(0u, b, addr, bank_buf.data(), bank_bytes);
        }
        bank_off = align_up32(bank_off + uint32_t(bank_bytes), 4096u);
        return addr;
    };

    // 6. Hidden conv taps [4, 2304] FP32 -> per bank [18 strips, 4 taps, 16 floats]
    auto upload_hid_sconv = [&](const std::string &name) -> uint32_t {
        const InkqEntry &e = file_.require(name);
        const uint8_t *src = file_.ptr(e);
        const size_t bank_bytes = kDimSpb * 4u * 64u; // 18 * 256 = 4608 B
        bank_buf.resize(bank_bytes);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            for (uint32_t ls = 0u; ls < kDimSpb; ++ls) {
                const uint32_t g = ls * kNumBanks + b;
                for (uint32_t t = 0u; t < 4u; ++t) {
                    std::memcpy(bank_buf.data() + (ls * 4u + t) * 64u,
                                src + t * (kDim * 4u) + g * 64u, 64u);
                }
            }
            sess_.write_dram(0u, b, addr, bank_buf.data(), bank_bytes);
        }
        bank_off = align_up32(bank_off + uint32_t(bank_bytes), 4096u);
        return addr;
    };

    // 7. KV conv taps [4, 1024] FP32 -> head b gets [4, 128] FP32 on bank b
    auto upload_kv_sconv = [&](const std::string &name) -> uint32_t {
        const InkqEntry &e = file_.require(name);
        const uint8_t *src = file_.ptr(e);
        const size_t bank_bytes = 4u * 128u * 4u; // 2048 B
        bank_buf.resize(bank_bytes);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            for (uint32_t t = 0u; t < 4u; ++t) {
                std::memcpy(bank_buf.data() + t * 512u, src + t * 4096u + b * 512u, 512u);
            }
            sess_.write_dram(0u, b, addr, bank_buf.data(), bank_bytes);
        }
        bank_off = align_up32(bank_off + uint32_t(bank_bytes), 4096u);
        return addr;
    };

    final_norm_dram_ = upload_striped_vec("final_norm", 1u, 2u);
    output_res_q_dram_ = upload_striped_vec("attn_res.output_query", 1u, 4u);
    msg_queries_dram_ = upload_striped_vec("msg_queries", 48u, 4u);
    lmhead_dram_ = upload_bank_major("unembed");

    static constexpr const char *kCtrlKinds[4] = {"q", "k", "v", "mlp"};
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        auto &ld = layers_[l];
        ld.wq_dram = upload_block_bank_major(p + "attn.wq");
        ld.wgate_dram = upload_block_bank_major(p + "attn.wgate");
        ld.wk_dram = upload_block_bank_major(p + "attn.wk");
        ld.wv_dram = upload_block_bank_major(p + "attn.wv");
        ld.wo_dram = upload_bank_major(p + "attn.wo");
        ld.wr_sink_dram = upload_wr_sink(p + "attn.wr_sink");
        ld.rel_proj_dram = upload_rel_proj(p + "attn.rel_proj");

        ld.k_sconv_dram = upload_kv_sconv(p + "attn.k_sconv");
        ld.v_sconv_dram = upload_kv_sconv(p + "attn.v_sconv");

        if (l > 0u) {
            ld.attn_res_q_dram = upload_striped_vec(p + "attn_res_q", ld.is_full ? 3u : 1u, 4u);
        }
        ld.mlp_res_q_dram = upload_striped_vec(p + "mlp_res_q", 1u, 4u);
        if (ld.is_full) {
            ld.norm0_dram = upload_striped_vec(p + "q_norm", 1u, 2u);
            ld.norm1_dram = upload_striped_vec(p + "k_norm", 1u, 2u);
            ld.norm2_dram = upload_striped_vec(p + "v_norm", 1u, 2u);
        } else {
            ld.norm0_dram = upload_striped_vec(p + "attn_norm", 1u, 2u);
        }
        ld.mlp_norm_dram = upload_striped_vec(p + "mlp_norm", 1u, 2u);
        ld.attn_sconv_dram = upload_hid_sconv(p + "attn_sconv");
        ld.mlp_sconv_dram = upload_hid_sconv(p + "mlp_sconv");

        if (ld.is_loop) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                const std::string cp = p + "ctrl." + kCtrlKinds[k] + ".";
                ld.ctrl_down_dram[k] = upload_bank_major(cp + "down");
                ld.ctrl_forget_dram[k] = upload_bank_major(cp + "forget");
                ld.ctrl_gain_dram[k] = upload_bank_major(cp + "gain");
            }
        }

        if (ld.is_full) {
            ld.k_sconv_proj_dram = upload_bank_major(p + "attn.k_sconv_proj");
            ld.v_sconv_proj_dram = upload_bank_major(p + "attn.v_sconv_proj");
        }
        ld.router_dram = upload_bank_major(p + "moe.router");
        ld.moe_gu_dram = upload_bank_major(p + "moe.gate_up");
        ld.moe_dn_dram = upload_bank_major(p + "moe.down");
        ld.moe_gu_exp_stride = INK_MOE_GU_SPB * (INK_DIM * 9u);
        ld.moe_dn_exp_stride = INK_MOE_DN_SPB * (INK_MOE_INTER * 9u);
    }

    // Allocate KV caches & conv states after weights
    bank_off = align_up32(bank_off, 65536u);
    full_kv_base_ = bank_off;
    bank_off = align_up32(bank_off + max_kv_blocks_ * INK_FULL_KV_BLOCK_BANK, 65536u);

    swa_kv_base_ = bank_off;
    bank_off = align_up32(bank_off + max_slots_ * INK_SWA_KV_USER_BANK, 65536u);

    conv_state_base_ = bank_off;
    bank_off = align_up32(bank_off + max_slots_ * INK_CONV_USER_BANK, 65536u);

    // Optional 3-layer MTP Block-8 drafter weights + KV caches!
    if (mtp_cfg_.has_mtp) {
        auto upload_mtp_ch0 = [&](const std::string &name) -> uint32_t {
            const InkqEntry &e = mtp_file_.require(name);
            const uint32_t addr = bank_off;
            sess_.write_dram(0u, 0u, addr, mtp_file_.ptr(e), size_t(e.size));
            bank_off = align_up32(bank_off + uint32_t(e.size), 4096u);
            return addr;
        };
        auto upload_mtp_bm = [&](const std::string &name) -> uint32_t {
            const InkqEntry &e = mtp_file_.require(name);
            const size_t bank_bytes = size_t(e.size / kNumBanks);
            const uint8_t *base = mtp_file_.ptr(e);
            const uint32_t addr = bank_off;
            for (uint32_t b = 0u; b < kNumBanks; ++b) {
                sess_.write_dram(0u, b, addr, base + b * bank_bytes, bank_bytes);
            }
            bank_off = align_up32(bank_off + uint32_t(bank_bytes), 4096u);
            return addr;
        };

        mtp_cfg_.fuse_alpha_dram = upload_mtp_ch0("mtp.fuse_alpha");
        mtp_cfg_.mask_embed_dram = upload_mtp_ch0("mtp.mask_embed");
        mtp_cfg_.markov_w1_dram = upload_mtp_ch0("mtp.markov_w1");
        mtp_cfg_.final_norm_dram = upload_mtp_bm("mtp.final_norm");
        mtp_cfg_.markov_dflare_dram = upload_mtp_bm("mtp.markov_dflare_norm");
        mtp_cfg_.rnn_w_h_dram = upload_mtp_bm("mtp.rnn_w_h");
        mtp_cfg_.rnn_w_f_dram = upload_mtp_bm("mtp.rnn_w_f");
        mtp_cfg_.rnn_w_sp_dram = upload_mtp_bm("mtp.rnn_w_sp");
        mtp_cfg_.rnn_bias_dram = upload_mtp_bm("mtp.rnn_bias");
        mtp_cfg_.fold_w_dram = upload_mtp_bm("mtp.fold_w");
        mtp_cfg_.fold_b_dram = upload_mtp_bm("mtp.fold_b");

        for (uint32_t i = 0u; i < INK_MTP_NUM_LAYERS; ++i) {
            const std::string p = "mtp.L" + std::to_string(i) + ".";
            InkMtpLayerDesc &ml = mtp_cfg_.layers[i];
            ml.in_norm_dram = upload_mtp_bm(p + "in_norm");
            ml.post_norm_dram = upload_mtp_bm(p + "post_norm");
            ml.dflare_norm_dram = upload_mtp_bm(p + "dflare_norm");
            ml.q_norm_dram = upload_mtp_ch0(p + "q_norm");
            ml.k_norm_dram = upload_mtp_ch0(p + "k_norm");
            ml.k_norm_ctx_dram = upload_mtp_ch0(p + "k_norm_ctx");
            ml.wq_dram = upload_mtp_bm(p + "wq");
            ml.wk_dram = upload_mtp_bm(p + "wk");
            ml.wv_dram = upload_mtp_bm(p + "wv");
            ml.wk_ctx_dram = upload_mtp_bm(p + "wk_ctx");
            ml.wv_ctx_dram = upload_mtp_bm(p + "wv_ctx");
            ml.wo_dram = upload_mtp_bm(p + "wo");
            ml.wgate_dram = upload_mtp_bm(p + "wgate");
            ml.wup_dram = upload_mtp_bm(p + "wup");
            ml.wdown_dram = upload_mtp_bm(p + "wdown");
            ml.is_local = (i == 0u || i == 2u) ? 1u : 0u;
        }
        bank_off = align_up32(bank_off, 65536u);
        mtp_cfg_.mtp_full_kv_base = bank_off;
        bank_off = align_up32(bank_off + max_kv_blocks_ * INK_MTP_FULL_BLOCK_BANK, 65536u);
        mtp_cfg_.mtp_swa_kv_base = bank_off;
        bank_off = align_up32(bank_off + max_slots_ * INK_MTP_SWA_USER_BANK, 65536u);
    }

    std::printf("[ink_runtime] DRAM/bank used: %.2f MiB (weights=%.2f MiB, full_kv=%.1f MiB, swa_kv=%.1f MiB, conv=%.1f MiB%s)\n",
                double(bank_off) / (1024.0 * 1024.0),
                double(full_kv_base_) / (1024.0 * 1024.0),
                double(max_kv_blocks_ * INK_FULL_KV_BLOCK_BANK) / (1024.0 * 1024.0),
                double(max_slots_ * INK_SWA_KV_USER_BANK) / (1024.0 * 1024.0),
                double(max_slots_ * INK_CONV_USER_BANK) / (1024.0 * 1024.0),
                mtp_cfg_.has_mtp ? ", +MTP" : "");
    std::fflush(stdout);
    if (bank_off > 0xF8000000u) {
        throw std::runtime_error("Inkling2Runtime: DRAM bank overflow");
    }
}

void Inkling2Runtime::boot_decode_firmware() {
    const auto &g = sess_.grid(0u);
    const uint32_t nc = uint32_t(g.coords.size());
    const uint32_t root = g.coords[0];
    const uint32_t y0 = g.rows.front();
    const uint32_t y1 = g.rows.back();

    uint32_t bw_per_bank[8]{};
    for (uint32_t ti = 0u; ti < nc; ++ti) bw_per_bank[ti & 7u]++;

    sess_.hold_all_brisc();

    std::vector<uint8_t> zeros(0x4000u, 0u);
    sess_.multicast_l1(0u, INK_CMD_ADDR, zeros.data(), sizeof(InkDecCmd));
    sess_.multicast_l1(0u, INK_SYNC_ARR_ADDR, zeros.data(), 0x1000u);
    sess_.multicast_l1(0u, INK_LAYERS_ADDR, layers_, sizeof(layers_));
    sess_.multicast_l1(0u, INK_MTP_CFG_ADDR, &mtp_cfg_, sizeof(mtp_cfg_));

    sess_.load_brisc_program(0u, kBriscInkDecBin, sizeof(kBriscInkDecBin));
    sess_.multicast_l1(0u, INK_NCRISC_ADDR, kWorkerInkNcriscBin, sizeof(kWorkerInkNcriscBin));
    sess_.multicast_l1(0u, INK_TRISC0_ADDR, kWorkerInkTrisc0Bin, sizeof(kWorkerInkTrisc0Bin));
    sess_.multicast_l1(0u, INK_TRISC1_ADDR, kWorkerInkTrisc1Bin, sizeof(kWorkerInkTrisc1Bin));
    sess_.multicast_l1(0u, INK_TRISC2_ADDR, kWorkerInkTrisc2Bin, sizeof(kWorkerInkTrisc2Bin));

    for (uint32_t ti = 0u; ti < nc; ++ti) {
        const uint32_t coord = g.coords[ti];
        const uint32_t bank = ti & 7u;
        const uint32_t tile_y = coord >> 6;

        InkDecCfg cfg{};
        cfg.core_rank = ti;
        cfg.num_cores = nc;
        cfg.is_silicon = sess_.is_silicon() ? 1u : 0u;
        cfg.my_noc0 = coord;
        cfg.my_noc1 = coord;
        cfg.core0_noc0 = root;
        cfg.dram_bank = bank;
        cfg.bank_sub = ti >> 3;
        cfg.bank_workers = bw_per_bank[bank];
        cfg.dram_noc0 = TtQb2Session::dram_noc0_coord(bank, tile_y);
        cfg.dram_noc1 = TtQb2Session::dram_noc1_coord(bank);
        cfg.num_layers = kNumLayers;
        cfg.max_kv_blocks = max_kv_blocks_;
        cfg.max_slots = max_slots_;
        cfg.full_kv_base = full_kv_base_;
        cfg.swa_kv_base = swa_kv_base_;
        cfg.conv_state_base = conv_state_base_;
        cfg.scratch_dram_addr = scratch_dram_addr_;
        cfg.final_norm_dram = final_norm_dram_;
        cfg.output_res_q_dram = output_res_q_dram_;
        cfg.msg_queries_dram = msg_queries_dram_;
        cfg.lmhead_dram = lmhead_dram_;
        cfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 8u));
        for (uint32_t ri = 0u; ri < cfg.num_rects; ++ri) {
            cfg.rects[ri][0] = g.col_runs[ri].first;
            cfg.rects[ri][1] = y0;
            cfg.rects[ri][2] = g.col_runs[ri].second;
            cfg.rects[ri][3] = y1;
        }
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            cfg.dram_ch_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, tile_y);
            cfg.dram_ch_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
        }
        for (uint32_t cj = 0u; cj < nc && cj < INK_MAX_CORES; ++cj) {
            cfg.all_coords[cj] = g.coords[cj];
        }
        sess_.write_l1(0u, coord, INK_CFG_ADDR, &cfg, sizeof(cfg));
    }

    sess_.release_all_brisc();

    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (sess_.read_root_l1_u32(0u, INK_CMD_ADDR + uint32_t(offsetof(InkDecCmd, status))) != 0x11110001u) {
        if (std::chrono::steady_clock::now() >= dl) {
            throw std::runtime_error("brisc_ink_dec boot timed out waiting for READY");
        }
        usleep(100);
    }
    cmd_seq_ = 0u;
}

uint32_t Inkling2Runtime::launch_cmd_and_wait(InkDecCmd &cmd, double timeout_s) {
    const uint32_t seq = ++cmd_seq_;
    cmd.seq = seq;
    cmd.done_seq = 0u;
    const uint32_t body_off = uint32_t(offsetof(InkDecCmd, cmd));
    const uint32_t body_len = uint32_t(offsetof(InkDecCmd, done_seq)) - body_off;
    sess_.write_root_l1(0u, INK_CMD_ADDR + body_off, reinterpret_cast<const uint8_t *>(&cmd) + body_off, body_len);
    sess_.write_root_l1_u32(0u, INK_CMD_ADDR + uint32_t(offsetof(InkDecCmd, done_seq)), 0u);
    sess_.write_root_l1_u32(0u, INK_CMD_ADDR + uint32_t(offsetof(InkDecCmd, seq)), seq);

    const auto dl = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    uint32_t polls = 0u;
    while (sess_.read_root_l1_u32(0u, INK_CMD_ADDR + uint32_t(offsetof(InkDecCmd, done_seq))) != seq) {
        if ((++polls & 255u) == 0u && std::chrono::steady_clock::now() >= dl) {
            const uint32_t mb_cmd = sess_.read_root_l1_u32(0u, INK_MB_ADDR + uint32_t(offsetof(InkMailbox, cmd)));
            const uint32_t mb_go = sess_.read_root_l1_u32(0u, INK_MB_ADDR + uint32_t(offsetof(InkMailbox, go)));
            const uint32_t d2 = sess_.read_root_l1_u32(0u, INK_MB_ADDR + uint32_t(offsetof(InkMailbox, done[2])));
            const uint32_t d3 = sess_.read_root_l1_u32(0u, INK_MB_ADDR + uint32_t(offsetof(InkMailbox, done[3])));
            const uint32_t d4 = sess_.read_root_l1_u32(0u, INK_MB_ADDR + uint32_t(offsetof(InkMailbox, done[4])));
            throw std::runtime_error("brisc_ink_dec command timed out (cmd=" + std::to_string(cmd.cmd) +
                                     ", mb_cmd=" + std::to_string(mb_cmd) + " go=" + std::to_string(mb_go) +
                                     " done=[" + std::to_string(d2) + "," + std::to_string(d3) + "," + std::to_string(d4) + "])");
        }
    }
    sess_.read_root_l1(0u, INK_CMD_ADDR + uint32_t(offsetof(InkDecCmd, done_seq)),
                       reinterpret_cast<uint8_t *>(&cmd) + offsetof(InkDecCmd, done_seq),
                       sizeof(InkDecCmd) - offsetof(InkDecCmd, done_seq));
    return cmd.cycles_total;
}

double Inkling2Runtime::ping() {
    const auto t0 = std::chrono::steady_clock::now();
    InkDecCmd cmd{};
    cmd.cmd = INK_CMD_PING;
    launch_cmd_and_wait(cmd, 5.0);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Inkling2Runtime::reset_slot(uint32_t slot_id) {
    InkDecCmd cmd{};
    cmd.cmd = INK_CMD_RESET_SLOT;
    cmd.slot_id[0] = slot_id;
    launch_cmd_and_wait(cmd, 5.0);
}

void Inkling2Runtime::set_page_table(uint32_t slot_id, const uint16_t *phys_blocks, uint32_t n_blocks) {
    if (slot_id >= max_slots_ || n_blocks > 1024u) {
        throw std::runtime_error("set_page_table: out of range");
    }
    std::vector<uint16_t> buf(1024u, 0u);
    std::memcpy(buf.data(), phys_blocks, n_blocks * sizeof(uint16_t));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_PAGE_TABLE + slot_id * INK_PT_SLOT_BYTES,
                     buf.data(), buf.size() * sizeof(uint16_t));
}

DecodeStepStats Inkling2Runtime::decode_step_b1(uint32_t slot_id, uint32_t token_id, uint32_t pos,
                                                uint32_t *out_argmax, float *out_argmax_val,
                                                float *out_logits, bool skip_lm_head,
                                                float *out_app_hidden) {
    const auto t0 = std::chrono::steady_clock::now();
    if (token_id >= kVocabSize) throw std::runtime_error("token_id out of range");

    // Convert pre-normed BF16 embed row -> FP32 and upload to scratch ch 0
    float x_in[kDim];
    const uint16_t *erow = emb_bf16_ + size_t(token_id) * kDim;
    for (uint32_t i = 0u; i < kDim; ++i) x_in[i] = bf16_to_f32_host(erow[i]);
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_X_IN, x_in, sizeof(x_in));

    InkDecCmd cmd{};
    cmd.cmd = INK_CMD_DECODE_STEP;
    cmd.M = 1u;
    cmd.slot_id[0] = slot_id;
    cmd.pos[0] = pos;
    cmd.flags = (out_logits ? 1u : 0u) | (skip_lm_head ? 2u : 0u) | (out_app_hidden ? 4u : 0u);
    launch_cmd_and_wait(cmd, 15.0);

    if (out_argmax) *out_argmax = cmd.argmax_id[0];
    if (out_argmax_val) *out_argmax_val = cmd.argmax_val[0];
    if (out_logits && !skip_lm_head) {
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_LOGITS, out_logits, INK_VOCAB_UNPADDED * sizeof(float));
    }
    if (out_app_hidden) {
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_APP_HIDDEN, out_app_hidden,
                        INK_NUM_APPS * INK_DIM * sizeof(float));
    }

    DecodeStepStats st{};
    st.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    constexpr double kInvFreqMs = 1.0 / 1350000.0; // 1.35 GHz -> ms
    st.dev_ms = cmd.cycles_total * kInvFreqMs;
    st.attn_ms = cmd.cycles_attn * kInvFreqMs;
    st.moe_gu_ms = cmd.cycles_moe_gu * kInvFreqMs;
    st.moe_dn_ms = cmd.cycles_moe_dn * kInvFreqMs;
    st.glue_ms = cmd.cycles_glue * kInvFreqMs;
    st.lmh_ms = cmd.cycles_lmh * kInvFreqMs;
    return st;
}

void Inkling2Runtime::read_last_hidden(float *out_h) {
    if (!open_ || !out_h) return;
    std::vector<uint16_t> bf(INK_DIM);
    sess_.read_l1(0u, sess_.grid(0u).coords[0], INK_X_ACT_ADDR, bf.data(), bf.size() * sizeof(uint16_t));
    for (uint32_t d = 0u; d < INK_DIM; ++d) {
        const uint32_t bits = uint32_t(bf[d]) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, 4u);
        out_h[d] = f;
    }
}

DecodeStepStats Inkling2Runtime::prefill_tokens(uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens,
                                                uint32_t start_pos, uint32_t *out_argmax, float *out_argmax_val,
                                                float *out_logits, bool skip_lm_head, bool capture_mtp_ctx) {
    const auto t0 = std::chrono::steady_clock::now();
    DecodeStepStats tot{};
    if (num_tokens == 0u) return tot;

    const bool do_mtp = capture_mtp_ctx && (mtp_cfg_.has_mtp != 0u);
    constexpr double kInvFreqMs = 1.0 / 1350000.0;
    const uint32_t max_pf_chunk = (num_tokens > INK_MAX_PF_N) ? 1920u : INK_MAX_PF_N;
    std::vector<float> x_in(INK_MAX_M32 * kDim);
    std::vector<uint16_t> x_bf16(max_pf_chunk * kDim);
    for (uint32_t off = 0u; off < num_tokens; ) {
        const uint32_t rem = num_tokens - off;
        const uint32_t M = std::min<uint32_t>(max_pf_chunk, rem);
        const bool use_pf = (M > INK_MAX_M32);
        const bool is_last = (off + M == num_tokens);
        if (use_pf) {
            for (uint32_t r = 0u; r < M; ++r) {
                const uint32_t tid = token_ids[off + r];
                if (tid >= kVocabSize) throw std::runtime_error("prefill token_id out of range");
                std::memcpy(x_bf16.data() + size_t(r) * kDim, emb_bf16_ + size_t(tid) * kDim, kDim * sizeof(uint16_t));
            }
            sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_PF_X_IN, x_bf16.data(), size_t(M) * kDim * sizeof(uint16_t));

            InkPfDesc pfd{};
            pfd.N = M;
            pfd.slot_id = slot_id;
            pfd.pos0 = start_pos + off;
            pfd.flags = ((is_last && !skip_lm_head) ? 0u : 2u) | ((is_last && out_logits) ? 1u : 0u) |
                        (do_mtp ? 16u : 0u);
            sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_PF_DESC, &pfd, sizeof(pfd));

            InkDecCmd cmd{};
            cmd.cmd = INK_CMD_PREFILL64;
            cmd.M = M;
            launch_cmd_and_wait(cmd, 120.0);

            tot.dev_ms += cmd.cycles_total * kInvFreqMs;
            tot.attn_ms += cmd.cycles_attn * kInvFreqMs;
            tot.moe_gu_ms += cmd.cycles_moe_gu * kInvFreqMs;
            tot.moe_dn_ms += cmd.cycles_moe_dn * kInvFreqMs;
            tot.glue_ms += cmd.cycles_glue * kInvFreqMs;
            tot.lmh_ms += cmd.cycles_lmh * kInvFreqMs;

            if (is_last && !skip_lm_head) {
                sess_.read_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_PF_DESC, &pfd, sizeof(pfd));
                if (out_argmax) *out_argmax = pfd.argmax_id;
                if (out_argmax_val) *out_argmax_val = pfd.argmax_val;
                if (out_logits) {
                    sess_.read_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_LOGITS, out_logits,
                                    INK_VOCAB_UNPADDED * sizeof(float));
                }
            }
        } else {
            for (uint32_t r = 0u; r < M; ++r) {
                const uint32_t tid = token_ids[off + r];
                if (tid >= kVocabSize) throw std::runtime_error("prefill token_id out of range");
                const uint16_t *erow = emb_bf16_ + size_t(tid) * kDim;
                float *dst = x_in.data() + size_t(r) * kDim;
                for (uint32_t i = 0u; i < kDim; ++i) dst[i] = bf16_to_f32_host(erow[i]);
            }
            sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_X_IN, x_in.data(), size_t(M) * kDim * sizeof(float));

            InkMtDesc desc{};
            desc.M = M;
            desc.flags = 8u | ((is_last && !skip_lm_head) ? 0u : 2u) | ((is_last && out_logits) ? 1u : 0u) |
                         (do_mtp ? 16u : 0u);
            desc.lmh_row_mask = (is_last && !skip_lm_head) ? (1u << (M - 1u)) : 0u;
            desc.group_len = M;
            for (uint32_t r = 0u; r < M; ++r) {
                desc.slot_id[r] = slot_id;
                desc.pos[r] = start_pos + off + r;
            }
            sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MT_DESC, &desc, sizeof(desc));

            InkDecCmd cmd{};
            cmd.cmd = INK_CMD_STEP_MT;
            cmd.M = M;
            launch_cmd_and_wait(cmd, 60.0);

            tot.dev_ms += cmd.cycles_total * kInvFreqMs;
            tot.attn_ms += cmd.cycles_attn * kInvFreqMs;
            tot.moe_gu_ms += cmd.cycles_moe_gu * kInvFreqMs;
            tot.moe_dn_ms += cmd.cycles_moe_dn * kInvFreqMs;
            tot.glue_ms += cmd.cycles_glue * kInvFreqMs;
            tot.lmh_ms += cmd.cycles_lmh * kInvFreqMs;

            if (is_last && !skip_lm_head) {
                sess_.read_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MT_DESC, &desc, sizeof(desc));
                if (out_argmax) *out_argmax = desc.argmax_id[M - 1u];
                if (out_argmax_val) *out_argmax_val = desc.argmax_val[M - 1u];
                if (out_logits) {
                    sess_.read_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_LOGITS, out_logits,
                                    INK_VOCAB_UNPADDED * sizeof(float));
                }
            }
        }

        if (do_mtp) {
            // Write MTP context K/V for all M rows in <=32-row sub-chunks!
            for (uint32_t sub_off = 0u; sub_off < M; sub_off += INK_MAX_M32) {
                const uint32_t cn = std::min<uint32_t>(INK_MAX_M32, M - sub_off);
                InkMtpDesc ctx_d{};
                ctx_d.count = cn;
                for (uint32_t r = 0u; r < cn; ++r) {
                    ctx_d.slot_id[r] = slot_id;
                    ctx_d.pos[r] = start_pos + off + sub_off + r;
                    ctx_d.src_row[r] = sub_off + r;
                }
                sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MTP_DESC, &ctx_d, sizeof(ctx_d));
                InkDecCmd c2{};
                c2.cmd = INK_CMD_MTP_CTX;
                c2.M = cn;
                launch_cmd_and_wait(c2, 30.0);
            }
            if (is_last) {
                InkMtpDesc sv{};
                sv.count = 1u;
                sv.flags = 1u;
                sv.slot_id[0] = slot_id;
                sv.src_row[0] = M - 1u;
                sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MTP_DESC, &sv, sizeof(sv));
                InkDecCmd c3{};
                c3.cmd = INK_CMD_COMMIT_CONV;
                c3.M = 1u;
                launch_cmd_and_wait(c3, 15.0);
            }
        }
        off += M;
    }
    tot.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return tot;
}

DecodeStepStats Inkling2Runtime::decode_step_batch(uint32_t B, const uint32_t *slot_ids, const uint32_t *token_ids,
                                                   const uint32_t *positions, uint32_t *out_argmax,
                                                   float *out_argmax_val, bool causal_single_seq, bool skip_lm_head) {
    const auto t0 = std::chrono::steady_clock::now();
    if (B == 0u || B > INK_MAX_M64) throw std::runtime_error("decode_step_batch: B must be 1..64");
    std::vector<float> x_in(size_t(B) * kDim);
    for (uint32_t r = 0u; r < B; ++r) {
        const uint32_t tid = token_ids[r];
        if (tid >= kVocabSize) throw std::runtime_error("batch token_id out of range");
        const uint16_t *erow = emb_bf16_ + size_t(tid) * kDim;
        float *dst = x_in.data() + size_t(r) * kDim;
        for (uint32_t i = 0u; i < kDim; ++i) dst[i] = bf16_to_f32_host(erow[i]);
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_X_IN, x_in.data(), size_t(B) * kDim * sizeof(float));

    InkMtDesc desc{};
    desc.M = B;
    desc.flags = (causal_single_seq ? 8u : 0u) | (skip_lm_head ? 2u : 0u);
    desc.lmh_row_mask = 0u; // all B rows
    for (uint32_t r = 0u; r < B; ++r) {
        desc.slot_id[r] = slot_ids[r];
        desc.pos[r] = positions[r];
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MT_DESC, &desc, sizeof(desc));

    InkDecCmd cmd{};
    cmd.cmd = INK_CMD_STEP_MT;
    cmd.M = B;
    launch_cmd_and_wait(cmd, 60.0);

    if (!skip_lm_head) {
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MT_DESC, &desc, sizeof(desc));
        for (uint32_t r = 0u; r < B; ++r) {
            if (out_argmax) out_argmax[r] = desc.argmax_id[r];
            if (out_argmax_val) out_argmax_val[r] = desc.argmax_val[r];
        }
    }

    DecodeStepStats st{};
    st.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    constexpr double kInvFreqMs = 1.0 / 1350000.0;
    st.dev_ms = cmd.cycles_total * kInvFreqMs;
    st.attn_ms = cmd.cycles_attn * kInvFreqMs;
    st.moe_gu_ms = cmd.cycles_moe_gu * kInvFreqMs;
    st.moe_dn_ms = cmd.cycles_moe_dn * kInvFreqMs;
    st.glue_ms = cmd.cycles_glue * kInvFreqMs;
    st.lmh_ms = cmd.cycles_lmh * kInvFreqMs;
    if (std::getenv("INK_PROF_FA2")) {
        std::fprintf(stderr, "  [FA2 B=%u] wait=%.2f rep=%.2f fpu=%.2f soft=%.2f (tot_attn=%.2f)\n",
                     B, cmd.cycles_misc * kInvFreqMs, cmd.pad1[0] * kInvFreqMs,
                     cmd.pad1[1] * kInvFreqMs, cmd.pad1[2] * kInvFreqMs, st.attn_ms);
    }
    return st;
}

SpecStepStats Inkling2Runtime::spec_step_batch(uint32_t U, const uint32_t *slot_ids, const uint32_t *anchor_ids,
                                               const uint32_t *positions, uint32_t k_draft,
                                               uint32_t *out_emitted_flat, uint32_t *out_n_emitted) {
    if (!has_mtp()) throw std::runtime_error("spec_step_batch: MTP drafter not loaded");
    if (U == 0u || U > 16u || k_draft == 0u || k_draft > 7u) {
        throw std::runtime_error("spec_step_batch: U must be 1..16 and k_draft 1..7");
    }
    const uint32_t G = k_draft + 1u;
    const uint32_t M = U * G;
    if (M > INK_MAX_M64) throw std::runtime_error("spec_step_batch: U*(k_draft+1) > 64");

    SpecStepStats st{};
    const auto t_all0 = std::chrono::steady_clock::now();
    constexpr double kInvFreqMs = 1.0 / 1350000.0;

    // 1. MTP Block-8 + K Markov steps in chunks of up to 8 users!
    const auto t_d0 = std::chrono::steady_clock::now();
    std::vector<float> x_in(size_t(M) * kDim);
    uint32_t drafts_all[16][7]{};
    for (uint32_t u0 = 0u; u0 < U; u0 += 8u) {
        const uint32_t uc = std::min(8u, U - u0);
        for (uint32_t ui = 0u; ui < uc; ++ui) {
            const uint32_t tid = anchor_ids[u0 + ui];
            const uint16_t *erow = emb_bf16_ + size_t(tid) * kDim;
            float *dst = x_in.data() + size_t(ui) * kDim;
            for (uint32_t i = 0u; i < kDim; ++i) dst[i] = bf16_to_f32_host(erow[i]);
        }
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_X_IN, x_in.data(), size_t(uc) * kDim * sizeof(float));

        InkMtpDesc d_desc{};
        d_desc.count = uc;
        d_desc.steps = k_draft;
        for (uint32_t ui = 0u; ui < uc; ++ui) {
            d_desc.slot_id[ui] = slot_ids[u0 + ui];
            d_desc.pos[ui] = positions[u0 + ui];
            d_desc.anchor_id[ui] = anchor_ids[u0 + ui];
        }
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MTP_DESC, &d_desc, sizeof(d_desc));

        InkDecCmd d_cmd{};
        d_cmd.cmd = INK_CMD_MTP_DRAFT;
        d_cmd.M = uc * INK_MTP_BLOCK;
        launch_cmd_and_wait(d_cmd, 30.0);
        if (std::getenv("INK_PROF_MTP")) {
            std::fprintf(stderr, "  [mtp_draft uc=%u] tot=%.2f (qkv_wo=%.2f attn=%.2f mlp=%.2f base=%.2f fold=%.2f)\n",
                         uc, d_cmd.cycles_total * kInvFreqMs, d_cmd.cycles_moe_gu * kInvFreqMs,
                         d_cmd.cycles_attn * kInvFreqMs, d_cmd.cycles_moe_dn * kInvFreqMs,
                         d_cmd.cycles_glue * kInvFreqMs, d_cmd.cycles_lmh * kInvFreqMs);
        }
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MTP_DESC, &d_desc, sizeof(d_desc));
        for (uint32_t ui = 0u; ui < uc; ++ui) {
            for (uint32_t j = 0u; j < k_draft; ++j) drafts_all[u0 + ui][j] = d_desc.drafts[ui][j];
        }
    }
    st.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();

    // 2. Target Verify M = U * (k_draft + 1) <= 64 rows in ONE single cmd_step_mt() with capture_taps + snap_conv!
    const auto t_v0 = std::chrono::steady_clock::now();
    for (uint32_t u = 0u; u < U; ++u) {
        for (uint32_t j = 0u; j < G; ++j) {
            const uint32_t tid = (j == 0u) ? anchor_ids[u] : drafts_all[u][j - 1u];
            const uint16_t *erow = emb_bf16_ + size_t(tid) * kDim;
            float *dst = x_in.data() + size_t(u * G + j) * kDim;
            for (uint32_t i = 0u; i < kDim; ++i) dst[i] = bf16_to_f32_host(erow[i]);
        }
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_X_IN, x_in.data(), size_t(M) * kDim * sizeof(float));

    InkMtDesc v_desc{};
    v_desc.M = M;
    v_desc.flags = 8u | 16u | 32u; // causal group + capture_taps + snap_conv
    v_desc.lmh_row_mask = 0u;      // all M rows!
    v_desc.group_len = G;
    for (uint32_t u = 0u; u < U; ++u) {
        for (uint32_t j = 0u; j < G; ++j) {
            v_desc.slot_id[u * G + j] = slot_ids[u];
            v_desc.pos[u * G + j] = positions[u] + j;
        }
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MT_DESC, &v_desc, sizeof(v_desc));

    InkDecCmd v_cmd{};
    v_cmd.cmd = INK_CMD_STEP_MT;
    v_cmd.M = M;
    launch_cmd_and_wait(v_cmd, 60.0);
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MT_DESC, &v_desc, sizeof(v_desc));
    st.verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();
    st.verify_detail.wall_ms = st.verify_ms;
    st.verify_detail.dev_ms = v_cmd.cycles_total * kInvFreqMs;
    st.verify_detail.attn_ms = v_cmd.cycles_attn * kInvFreqMs;
    st.verify_detail.moe_gu_ms = v_cmd.cycles_moe_gu * kInvFreqMs;
    st.verify_detail.moe_dn_ms = v_cmd.cycles_moe_dn * kInvFreqMs;
    st.verify_detail.glue_ms = v_cmd.cycles_glue * kInvFreqMs;
    st.verify_detail.lmh_ms = v_cmd.cycles_lmh * kInvFreqMs;

    // 3. Exact greedy prefix acceptance + conv rollback commit + MTP context update (chunked <= 32 rows)!
    InkMtpDesc cm_desc{};
    cm_desc.count = U;
    cm_desc.flags = 0u;
    uint32_t ctx_slot[64], ctx_pos[64], ctx_src[64];
    uint32_t n_ctx = 0u;

    for (uint32_t u = 0u; u < U; ++u) {
        uint32_t n_acc = 0u;
        while (n_acc < k_draft && v_desc.argmax_id[u * G + n_acc] == drafts_all[u][n_acc]) {
            ++n_acc;
        }
        const uint32_t n_em = n_acc + 1u;
        if (out_n_emitted) out_n_emitted[u] = n_em;
        if (out_emitted_flat) {
            for (uint32_t j = 0u; j < n_acc; ++j) out_emitted_flat[u * 8u + j] = drafts_all[u][j];
            out_emitted_flat[u * 8u + n_acc] = v_desc.argmax_id[u * G + n_acc];
        }
        st.total_emitted += n_em;
        st.total_drafted += k_draft;

        cm_desc.slot_id[u] = slot_ids[u];
        cm_desc.src_row[u] = u * G + n_acc;
        for (uint32_t j = 0u; j < n_em; ++j) {
            ctx_slot[n_ctx] = slot_ids[u];
            ctx_pos[n_ctx] = positions[u] + j;
            ctx_src[n_ctx] = u * G + j;
            ++n_ctx;
        }
    }

    const auto t_c0 = std::chrono::steady_clock::now();
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MTP_DESC, &cm_desc, sizeof(cm_desc));
    InkDecCmd cm_cmd{};
    cm_cmd.cmd = INK_CMD_COMMIT_CONV;
    cm_cmd.M = U;
    launch_cmd_and_wait(cm_cmd, 15.0);
    st.commit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();

    const auto t_x0 = std::chrono::steady_clock::now();
    for (uint32_t c0 = 0u; c0 < n_ctx; c0 += 32u) {
        const uint32_t cc = std::min(32u, n_ctx - c0);
        InkMtpDesc ctx_desc{};
        ctx_desc.count = cc;
        for (uint32_t i = 0u; i < cc; ++i) {
            ctx_desc.slot_id[i] = ctx_slot[c0 + i];
            ctx_desc.pos[i] = ctx_pos[c0 + i];
            ctx_desc.src_row[i] = ctx_src[c0 + i];
        }
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + INK_DSCR_MTP_DESC, &ctx_desc, sizeof(ctx_desc));
        InkDecCmd ctx_cmd{};
        ctx_cmd.cmd = INK_CMD_MTP_CTX;
        ctx_cmd.M = cc;
        launch_cmd_and_wait(ctx_cmd, 30.0);
    }
    st.ctx_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_x0).count();

    st.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
    return st;
}

} // namespace ink
