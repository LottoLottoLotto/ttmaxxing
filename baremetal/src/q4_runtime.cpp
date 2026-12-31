// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Host-side bare-metal runtime for Qwen4-35B-A3B on 1x Blackhole P150.
#include "q4_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace q4 {
namespace {

constexpr uint8_t kBriscQ4DecBin[] = {
#include "brisc_q4_dec.inc"
};
constexpr uint8_t kWorkerQ4NcriscBin[] = {
#include "worker_q4_dec_ncrisc.inc"
};
constexpr uint8_t kWorkerQ4Trisc0Bin[] = {
#include "worker_q4_dec_trisc0.inc"
};
constexpr uint8_t kWorkerQ4Trisc1Bin[] = {
#include "worker_q4_dec_trisc1.inc"
};
constexpr uint8_t kWorkerQ4Trisc2Bin[] = {
#include "worker_q4_dec_trisc2.inc"
};

static_assert(sizeof(kBriscQ4DecBin) < Q4_CFG_ADDR, "brisc_q4_dec overlaps Q4_CFG_ADDR");
static_assert(sizeof(kWorkerQ4NcriscBin) <= (Q4_TRISC0_ADDR - Q4_NCRISC_ADDR), "ncrisc overflow");
static_assert(sizeof(kWorkerQ4Trisc0Bin) <= (Q4_TRISC1_ADDR - Q4_TRISC0_ADDR), "trisc0 overflow");
static_assert(sizeof(kWorkerQ4Trisc1Bin) <= (Q4_TRISC2_ADDR - Q4_TRISC1_ADDR), "trisc1 overflow");
static_assert(sizeof(kWorkerQ4Trisc2Bin) <= (0x17E000u - Q4_TRISC2_ADDR), "trisc2 overflow");

uint32_t align_up32(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }

uint32_t to_wfmt(uint32_t q4q_fmt) {
    if (q4q_fmt == uint32_t(Q4qFormat::BFP4_STRIP)) return Q4_WFMT_BFP4;
    if (q4q_fmt == uint32_t(Q4qFormat::BFP4_NT_STRIP)) return Q4_WFMT_BFP4_NT;
    if (q4q_fmt == uint32_t(Q4qFormat::BF16_STRIP)) return Q4_WFMT_BF16_T;
    return Q4_WFMT_BFP8;
}

} // namespace

Qwen4Runtime::~Qwen4Runtime() { close(); }

void Qwen4Runtime::open(const std::string &q4q_path, const std::string &ple_int8_dir, uint32_t max_kv_blocks,
                        uint32_t max_slots, bool ple_use_mmap, const std::string &dflash_q4q_path) {
    close();
    const auto t0 = std::chrono::steady_clock::now();

    reader_ = std::make_unique<Q4qReader>(q4q_path);
    emb_bf16_ = reader_->mmap_embed_tokens();
    num_layers_ = reader_->header().num_layers;
    max_kv_blocks_ = max_kv_blocks;
    max_slots_ = max_slots;
    ple_hist_.assign(max_slots_, {kEosTokenId, kEosTokenId});
    df_ctx_start_.assign(max_slots_, 0u);
    copy_drafters_.assign(max_slots_, PromptCopyDrafter{});

    std::memset(&dflash_desc_, 0, sizeof(dflash_desc_));
    if (!dflash_q4q_path.empty()) {
        dflash_reader_ = std::make_unique<Q4qReader>(dflash_q4q_path);
        const auto &eh = dflash_reader_->find("sel.hidden_proj");
        sel_hidden_proj_.resize(size_t(eh.size_bytes / 4u));
        dflash_reader_->read_tensor(eh, sel_hidden_proj_.data(), false);
        const auto &ep = dflash_reader_->find("sel.pred_cb");
        sel_pred_cb_.resize(size_t(ep.size_bytes / 2u));
        dflash_reader_->read_tensor(ep, sel_pred_cb_.data(), false);
        const auto &es = dflash_reader_->find("sel.succ_cb");
        sel_succ_cb_.resize(size_t(es.size_bytes / 2u));
        dflash_reader_->read_tensor(es, sel_succ_cb_.data(), false);
    }

    // Load Host PLE INT8 table if layer 1 is present
    if (num_layers_ > 1u && reader_->has("ple_hash_meta_i64") && !ple_int8_dir.empty()) {
        const Q4qEntry &e = reader_->find("ple_hash_meta_i64");
        int64_t meta[35]{};
        if (e.size_bytes != sizeof(meta)) {
            throw std::runtime_error("Unexpected ple_hash_meta_i64 size");
        }
        reader_->read_tensor(e, meta, false);
        const auto tp0 = std::chrono::steady_clock::now();
        ple_.init(ple_int8_dir, meta, meta + 3, meta + 19, ple_use_mmap);
        const double ple_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        std::printf("[q4_runtime] PLE INT8 table ready (%s) in %.2f s\n", ple_use_mmap ? "mmap" : "RAM", ple_s);
        std::fflush(stdout);
    }

    inv_freq_.resize(32u);
    for (uint32_t i = 0u; i < 32u; ++i) {
        inv_freq_[i] = 1.0f / std::pow(kRopeTheta, float(2u * i) / float(kFaRopeDim));
    }
    df_inv_freq_.resize(64u);
    for (uint32_t i = 0u; i < 64u; ++i) {
        df_inv_freq_[i] = 1.0f / std::pow(kRopeTheta, float(2u * i) / float(Q4_DF_HDIM));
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
    std::printf("[q4_runtime] Ready: %u layers (%u GDN + %u FA), %u cores, %u KV blocks, %u slots, boot=%.1f ms, ping=%.3f ms\n",
                num_layers_, num_gdn_layers_, num_fa_layers_, num_cores_, max_kv_blocks_, max_slots_,
                startup_ms_, ping_ms);
    std::fflush(stdout);
}

void Qwen4Runtime::close() {
    if (open_) {
        try {
            Q4DecCmd stop{};
            stop.cmd = Q4_CMD_STOP;
            launch_cmd_and_wait(stop, 2.0);
        } catch (...) {
        }
        open_ = false;
    }
    sess_.close();
    ple_.close();
    dflash_reader_.reset();
    sel_hidden_proj_.clear();
    sel_pred_cb_.clear();
    sel_succ_cb_.clear();
    std::memset(&dflash_desc_, 0, sizeof(dflash_desc_));
    reader_.reset();
    emb_bf16_ = nullptr;
}

void Qwen4Runtime::load_weights_to_dram() {
    // Channel 0 scratch (72 MiB) + small F32/BF16 aux tensors
    uint32_t ch0_off = 0x01000000u;
    scratch_dram_addr_ = ch0_off;
    ch0_off = align_up32(ch0_off + 72u * 1024u * 1024u, 4096u);

    std::vector<uint8_t> tmp_buf;
    auto upload_ch0 = [&](const std::string &name) -> uint32_t {
        const Q4qEntry &e = reader_->find(name);
        tmp_buf.resize(size_t(e.size_bytes));
        reader_->read_tensor(e, tmp_buf.data(), false);
        const uint32_t addr = ch0_off;
        sess_.write_dram(0u, 0u, addr, tmp_buf.data(), tmp_buf.size());
        ch0_off = align_up32(ch0_off + uint32_t(tmp_buf.size()), 4096u);
        return addr;
    };

    num_gdn_layers_ = 0u;
    num_fa_layers_ = 0u;
    std::memset(layers_, 0, sizeof(layers_));
    for (uint32_t l = 0u; l < num_layers_; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        const bool is_fa = is_full_attn_layer(l);
        layers_[l].is_full_attn = is_fa ? 1u : 0u;
        if (is_fa) {
            layers_[l].sub_idx = num_fa_layers_;
            layers_[l].kv_layer_stride = num_fa_layers_ * Q4_KV_LAYER_BYTES;
            ++num_fa_layers_;
            layers_[l].mix_aux0_dram = upload_ch0(p + "fa.q_norm");
            layers_[l].mix_aux1_dram = upload_ch0(p + "fa.k_norm");
            layers_[l].mix_aux2_dram = upload_ch0(p + "fa.idx_q_norm");
            layers_[l].mix_aux3_dram = upload_ch0(p + "fa.idx_k_norm");
        } else {
            layers_[l].sub_idx = num_gdn_layers_++;
        }
    }

    // Bank-uniform striped weights across all 8 banks
    uint32_t bank_off = align_up32(ch0_off, 65536u);
    std::vector<uint8_t> bank_buf;

    // Bank-shard a [total_strips][elem_bytes] tensor so bank b holds [total_strips/8][elem_bytes] (ls = g/8)
    auto upload_sharded_strips = [&](const std::string &name, uint32_t total_strips, uint32_t elem_bytes) -> uint32_t {
        const Q4qEntry &e = reader_->find(name);
        tmp_buf.resize(size_t(e.size_bytes));
        reader_->read_tensor(e, tmp_buf.data(), false);
        const uint32_t spb = total_strips / kNumBanks;
        const size_t b_bytes = size_t(spb) * elem_bytes;
        bank_buf.resize(b_bytes);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            for (uint32_t ls = 0u; ls < spb; ++ls) {
                const uint32_t g = ls * kNumBanks + b;
                std::memcpy(bank_buf.data() + size_t(ls) * elem_bytes, tmp_buf.data() + size_t(g) * elem_bytes,
                            elem_bytes);
            }
            sess_.write_dram(0u, b, addr, bank_buf.data(), b_bytes);
        }
        bank_off = align_up32(bank_off + uint32_t(b_bytes), 4096u);
        return addr;
    };


    // Bank-shard a [512 strips][elem_bytes] HC/PLE tensor into [16 local_ds][4 streams] per bank!
    // Maps (local_ds, st) -> ls = local_ds * 4 + st, global g_hc = st * 128 + local_ds * 8 + b.
    auto upload_sharded_hc = [&](const std::string &name, uint32_t elem_bytes) -> uint32_t {
        const Q4qEntry &e = reader_->find(name);
        tmp_buf.resize(size_t(e.size_bytes));
        reader_->read_tensor(e, tmp_buf.data(), false);
        const size_t b_bytes = 64u * elem_bytes;
        bank_buf.resize(b_bytes);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            for (uint32_t lds = 0u; lds < 16u; ++lds) {
                for (uint32_t st = 0u; st < 4u; ++st) {
                    const uint32_t g_hc = st * 128u + lds * kNumBanks + b;
                    const uint32_t dst_ls = lds * 4u + st;
                    std::memcpy(bank_buf.data() + size_t(dst_ls) * elem_bytes,
                                tmp_buf.data() + size_t(g_hc) * elem_bytes, elem_bytes);
                }
            }
            sess_.write_dram(0u, b, addr, bank_buf.data(), b_bytes);
        }
        bank_off = align_up32(bank_off + uint32_t(b_bytes), 4096u);
        return addr;
    };


    // Bank-shard w_inj [4 out_streams][512 strips][16 f32] -> Q4_WFMT_BF16_T on banks 0..3 (128 K-tiles/bank = 64 KiB, 16-core split-K!)
    auto upload_sharded_winj = [&](const std::string &name) -> uint32_t {
        const Q4qEntry &e = reader_->find(name);
        tmp_buf.resize(size_t(e.size_bytes));
        reader_->read_tensor(e, tmp_buf.data(), false);
        const auto *src_f32 = reinterpret_cast<const float *>(tmp_buf.data());
        const size_t b_bytes = 128u * 512u; // 65,536 B (4 chunks x 32 K-tiles x 512 B)
        bank_buf.resize(b_bytes);
        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0u;
            std::memcpy(&u, &f, 4u);
            if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
            u += 0x7FFFu + ((u >> 16) & 1u);
            return uint16_t(u >> 16);
        };
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < 4u; ++b) {
            std::memset(bank_buf.data(), 0, b_bytes);
            auto *dst = reinterpret_cast<uint16_t *>(bank_buf.data());
            for (uint32_t t_loc = 0u; t_loc < 128u; ++t_loc) {
                const uint32_t g_hc = b * 128u + t_loc;
                uint16_t *tile = dst + size_t(t_loc) * 256u;
                for (uint32_t st_out = 0u; st_out < 4u; ++st_out) {
                    const float *sp = src_f32 + (size_t(st_out) * 512u + g_hc) * 16u;
                    uint16_t *dp = tile + size_t(st_out) * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dp[k] = f32_to_bf16(sp[k]);
                }
            }
            sess_.write_dram(0u, b, addr, bank_buf.data(), b_bytes);
        }
        bank_off = align_up32(bank_off + uint32_t(b_bytes), 4096u);
        return addr;
    };

    // 8-bank local split-K w_inj: bank b holds [64 local K-tiles (st*16+lds -> g_hc=st*128+lds*8+b)] BF16_T (32 KiB/bank!)
    auto upload_ksharded_winj = [&](const std::string &name) -> uint32_t {
        const Q4qEntry &e = reader_->find(name);
        tmp_buf.resize(size_t(e.size_bytes));
        reader_->read_tensor(e, tmp_buf.data(), false);
        const auto *src_f32 = reinterpret_cast<const float *>(tmp_buf.data());
        const size_t b_bytes = 64u * 512u; // 32,768 B per bank
        bank_buf.resize(b_bytes);
        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0u;
            std::memcpy(&u, &f, 4u);
            if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
            u += 0x7FFFu + ((u >> 16) & 1u);
            return uint16_t(u >> 16);
        };
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            std::memset(bank_buf.data(), 0, b_bytes);
            auto *dst = reinterpret_cast<uint16_t *>(bank_buf.data());
            for (uint32_t st = 0u; st < 4u; ++st) {
                for (uint32_t lds = 0u; lds < 16u; ++lds) {
                    const uint32_t t_loc = st * 16u + lds;
                    const uint32_t g_hc = st * 128u + lds * 8u + b;
                    uint16_t *tile = dst + size_t(t_loc) * 256u;
                    for (uint32_t st_out = 0u; st_out < 4u; ++st_out) {
                        const float *sp = src_f32 + (size_t(st_out) * 512u + g_hc) * 16u;
                        uint16_t *dp = tile + size_t(st_out) * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) dp[k] = f32_to_bf16(sp[k]);
                    }
                }
            }
            sess_.write_dram(0u, b, addr, bank_buf.data(), b_bytes);
        }
        bank_off = align_up32(bank_off + uint32_t(b_bytes), 4096u);
        return addr;
    };

    auto cvt_bfp8_strip_to_bfp4 = [](const uint8_t *src, uint8_t *dst, uint32_t k_tiles) {
        auto cvt_nib = [](uint8_t v) -> uint8_t {
            uint32_t mag = v & 0x7Fu;
            uint32_t m4 = (mag + 8u) >> 4;
            if (m4 > 7u) m4 = 7u;
            return m4 ? uint8_t(((v & 0x80u) >> 4) | m4) : 0u;
        };
        uint32_t rem = k_tiles;
        while (rem > 0u) {
            const uint32_t ct = (rem > 128u) ? 128u : rem;
            const uint32_t eb = ct * 16u;
            const uint32_t d4 = ct * 128u;
            std::memcpy(dst, src, eb);
            const uint8_t *sd = src + eb;
            uint8_t *dd = dst + eb;
            for (uint32_t j = 0u; j < d4; ++j) {
                dd[j] = uint8_t(cvt_nib(sd[2u * j]) | (cvt_nib(sd[2u * j + 1u]) << 4));
            }
            src += ct * 272u;
            dst += ct * 144u;
            rem -= ct;
        }
    };

    // 8-bank local split-K w_down: bank b holds [16 out_strips][64 local K-tiles] BFP8 or BFP4!
    auto upload_ksharded_wdown = [&](const std::string &name, bool force_bfp4 = false) -> uint32_t {
        const Q4qEntry &e = reader_->find(name);
        const bool src_is_bfp4 = (to_wfmt(e.format) == Q4_WFMT_BFP4);
        const bool out_bfp4 = src_is_bfp4 || force_bfp4;
        const size_t orig_bank_b = size_t(e.size_bytes / kNumBanks);
        const size_t orig_sb = size_t(e.strip_bytes);
        std::vector<uint8_t> all_strips(16u * orig_sb);
        bank_buf.resize(orig_bank_b);
        for (uint32_t bo = 0u; bo < kNumBanks; ++bo) {
            reader_->read_bank(e, bo, bank_buf.data(), orig_bank_b, true);
            for (uint32_t s = 0u; s < 2u; ++s) {
                const uint32_t g = s * 8u + bo;
                std::memcpy(all_strips.data() + g * orig_sb, bank_buf.data() + s * orig_sb, orig_sb);
            }
        }
        const size_t tb_in = src_is_bfp4 ? 144u : 272u;
        const size_t dt_in = src_is_bfp4 ? 128u : 256u;
        const size_t new_sb8 = 64u * tb_in;
        const size_t new_sb = 64u * (out_bfp4 ? 144u : 272u);
        const size_t new_bank_b = 16u * new_sb;
        std::vector<uint8_t> tmp_strip(new_sb8);
        bank_buf.resize(new_bank_b);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            for (uint32_t g = 0u; g < 16u; ++g) {
                const uint8_t *sp = all_strips.data() + g * orig_sb;
                uint8_t *dp = (out_bfp4 && !src_is_bfp4) ? tmp_strip.data() : (bank_buf.data() + g * new_sb);
                for (uint32_t st = 0u; st < 4u; ++st) {
                    const uint8_t *ch_e = sp + st * (128u * tb_in);
                    const uint8_t *ch_d = ch_e + 128u * 16u;
                    for (uint32_t lds = 0u; lds < 16u; ++lds) {
                        const uint32_t t_loc = st * 16u + lds;
                        const uint32_t ct_idx = lds * 8u + b;
                        std::memcpy(dp + t_loc * 16u, ch_e + ct_idx * 16u, 16u);
                        std::memcpy(dp + 64u * 16u + t_loc * dt_in, ch_d + ct_idx * dt_in, dt_in);
                    }
                }
                if (out_bfp4 && !src_is_bfp4) {
                    cvt_bfp8_strip_to_bfp4(tmp_strip.data(), bank_buf.data() + g * new_sb, 64u);
                }
            }
            sess_.write_dram(0u, b, addr, bank_buf.data(), new_bank_b);
        }
        bank_off = align_up32(bank_off + uint32_t(new_bank_b), 4096u);
        return addr;
    };

    // Bank-shard 4-strip BF16 gdn.ab: strip b on bank b (b=0..3) at identical bank_off!
    auto upload_sharded_ab = [&](const std::string &name) -> uint32_t {
        const Q4qEntry &e = reader_->find(name);
        tmp_buf.resize(size_t(e.size_bytes));
        reader_->read_tensor(e, tmp_buf.data(), false);
        const size_t sb = Q4_DIM * 32u; // 65,536 B per strip
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < 4u; ++b) {
            sess_.write_dram(0u, b, addr, tmp_buf.data() + b * sb, sb);
        }
        bank_off = align_up32(bank_off + uint32_t(sb), 4096u);
        return addr;
    };

    // Pack GDN small scalars [neg_exp_a 128B][dt_bias 128B][gdn_norm 512B] = 768B replicated to all 8 banks!
    auto upload_gdn_scalars = [&](const std::string &p) -> uint32_t {
        uint8_t pack[768]{};
        auto rd = [&](const std::string &n, size_t off, size_t sz) {
            const Q4qEntry &e = reader_->find(n);
            reader_->read_tensor(e, pack + off, false);
            (void)sz;
        };
        rd(p + "gdn.neg_exp_a", 0u, 128u);
        rd(p + "gdn.dt_bias", 128u, 128u);
        rd(p + "gdn.norm", 256u, 512u);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            sess_.write_dram(0u, b, addr, pack, sizeof(pack));
        }
        bank_off = align_up32(bank_off + uint32_t(sizeof(pack)), 4096u);
        return addr;
    };

    fhc_norm_dram_ = upload_sharded_hc("final_hc.hc_norm", 64u);
    for (uint32_t l = 0u; l < num_layers_; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        layers_[l].ahc_norm_dram = upload_sharded_hc(p + "attn_hc.hc_norm", 64u);
        layers_[l].ahc_w_inj_dram = upload_sharded_winj(p + "attn_hc.w_inj");
        layers_[l].mhc_norm_dram = upload_sharded_hc(p + "mlp_hc.hc_norm", 64u);
        layers_[l].mhc_w_inj_dram = upload_sharded_winj(p + "mlp_hc.w_inj");
        layers_[l].moe_shared_gate_dram = upload_sharded_strips(p + "moe.shared_gate", Q4_DIM_STRIPS, 64u);
        if (l == 1u) {
            layers_[l].ple_norm_key_dram = upload_sharded_hc(p + "ple.norm_key", 64u);
            layers_[l].ple_norm_qry_dram = upload_sharded_hc(p + "ple.norm_query", 64u);
            layers_[l].ple_norm_conv_dram = upload_sharded_hc(p + "ple.norm_conv", 64u);
            layers_[l].ple_conv1d_dram = upload_sharded_hc(p + "ple.conv1d", 256u);
        }
        if (!layers_[l].is_full_attn) {
            layers_[l].mix_aux0_dram = upload_sharded_ab(p + "gdn.ab");
            layers_[l].mix_aux1_dram = upload_sharded_strips(p + "gdn.conv1d", Q4_HC_STRIPS, 256u);
            layers_[l].mix_aux2_dram = upload_gdn_scalars(p);
        }
    }

    auto upload_striped = [&](const std::string &name, uint32_t *out_fmt = nullptr, uint32_t *out_sb = nullptr,
                              bool force_bfp4 = false) -> uint32_t {
        const Q4qEntry &e = reader_->find(name);
        const uint32_t src_fmt = to_wfmt(e.format);
        const bool do_cvt = force_bfp4 && (src_fmt == Q4_WFMT_BFP8);
        const uint32_t k_tiles = e.cols >> 4;
        const size_t sb_out = do_cvt ? size_t(k_tiles) * 144u : size_t(e.strip_bytes);
        if (out_fmt) *out_fmt = do_cvt ? Q4_WFMT_BFP4 : src_fmt;
        if (out_sb) *out_sb = uint32_t(sb_out);
        const size_t bank_bytes_in = size_t(e.size_bytes / kNumBanks);
        const size_t spb = bank_bytes_in / size_t(e.strip_bytes);
        const size_t bank_bytes_out = spb * sb_out;
        bank_buf.resize(bank_bytes_in);
        std::vector<uint8_t> cvt_buf(do_cvt ? bank_bytes_out : 0u);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            reader_->read_bank(e, b, bank_buf.data(), bank_bytes_in, true);
            if (do_cvt) {
                for (size_t s = 0u; s < spb; ++s) {
                    cvt_bfp8_strip_to_bfp4(bank_buf.data() + s * e.strip_bytes, cvt_buf.data() + s * sb_out, k_tiles);
                }
                sess_.write_dram(0u, b, addr, cvt_buf.data(), bank_bytes_out);
            } else {
                sess_.write_dram(0u, b, addr, bank_buf.data(), bank_bytes_in);
            }
        }
        bank_off = align_up32(bank_off + uint32_t(bank_bytes_out), 4096u);
        return addr;
    };

    // Permute 64-spb HC/PLE weight strips on each bank from [4 streams][16 local_ds] -> [16 local_ds][4 streams]!
    auto upload_striped_hc = [&](const std::string &name, bool force_bfp4 = false) -> uint32_t {
        const Q4qEntry &e = reader_->find(name);
        const uint32_t src_fmt = to_wfmt(e.format);
        const bool do_cvt = force_bfp4 && (src_fmt == Q4_WFMT_BFP8);
        const uint32_t k_tiles = e.cols >> 4;
        const size_t bank_bytes = size_t(e.size_bytes / kNumBanks);
        const size_t sb = size_t(e.strip_bytes);
        const size_t sb_out = do_cvt ? size_t(k_tiles) * 144u : sb;
        const size_t bank_bytes_out = 64u * sb_out;
        bank_buf.resize(bank_bytes);
        std::vector<uint8_t> perm_buf(bank_bytes_out);
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            reader_->read_bank(e, b, bank_buf.data(), bank_bytes, true);
            for (uint32_t lds = 0u; lds < 16u; ++lds) {
                for (uint32_t st = 0u; st < 4u; ++st) {
                    const uint8_t *sp = bank_buf.data() + (st * 16u + lds) * sb;
                    uint8_t *dp = perm_buf.data() + (lds * 4u + st) * sb_out;
                    if (do_cvt) cvt_bfp8_strip_to_bfp4(sp, dp, k_tiles);
                    else std::memcpy(dp, sp, sb);
                }
            }
            sess_.write_dram(0u, b, addr, perm_buf.data(), bank_bytes_out);
        }
        bank_off = align_up32(bank_off + uint32_t(bank_bytes_out), 4096u);
        return addr;
    };

    const char *bfp4_env = std::getenv("Q4_BFP4_MODE");
    const std::string bfp4_mode = bfp4_env ? std::string(bfp4_env) : "";
    const bool b4_gdn    = (bfp4_mode == "gdn" || bfp4_mode == "smart" || bfp4_mode == "all");
    const bool b4_shared = (bfp4_mode == "gdn" || bfp4_mode == "smart" || bfp4_mode == "all");
    const bool b4_hc     = (bfp4_mode == "smart" || bfp4_mode == "all");
    const bool b4_fa     = (bfp4_mode == "all");
    const bool b4_lmh    = (bfp4_mode == "all");
    if (!bfp4_mode.empty()) {
        std::printf("[q4_runtime] Q4_BFP4_MODE=%s (gdn=%d sh=%d hc=%d fa=%d lmh=%d)\n",
                    bfp4_mode.c_str(), int(b4_gdn), int(b4_shared), int(b4_hc), int(b4_fa), int(b4_lmh));
    }

    fhc_w_down_dram_ = upload_striped("final_hc.w_down");
    fhc_w_up_dram_ = upload_striped_hc("final_hc.w_up");
    lmhead_dram_ = upload_striped("lm_head", &lmhead_fmt_, &lmhead_sb_, b4_lmh);
    lmhead_bfp4_dram_ = 0u;
    if (lmhead_fmt_ == Q4_WFMT_BFP8 && !(std::getenv("Q4_NO_2STAGE_LMH") && std::getenv("Q4_NO_2STAGE_LMH")[0] == '1')) {
        // Upload a compact BFP4 copy of lm_head (35.6 MiB/bank) for RapidTT-style 100%-lossless
        // 2-stage screening (Stage-1 BFP4 full vocab -> Stage-2 exact BFP8 on top candidates within 5.5 of max)
        // AND shared 2x-faster DFlash-2 drafting!
        const Q4qEntry &e = reader_->find("lm_head");
        const uint32_t spb = Q4_VOCAB_SPB;
        constexpr uint32_t kKTiles = Q4_DIM >> 4; // 128
        constexpr uint32_t kExpB = kKTiles * 16u; // 2048
        constexpr uint32_t kDat8 = kKTiles * 256u; // 32768
        constexpr uint32_t kDat4 = kKTiles * 128u; // 16384
        constexpr uint32_t kSb8 = kExpB + kDat8;   // 34816
        constexpr uint32_t kSb4 = kExpB + kDat4;   // 18432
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
                    std::memcpy(dst, src, kExpB);
                    const uint8_t *sd = src + kExpB;
                    uint8_t *dd = dst + kExpB;
                    for (uint32_t j = 0u; j < kDat4; ++j) {
                        dd[j] = uint8_t(cvt_nibble(sd[2u * j]) | (cvt_nibble(sd[2u * j + 1u]) << 4));
                    }
                }
                sess_.write_dram(0u, b, addr, b4_buf.data(), bank_b4);
            }
            bank_off = align_up32(bank_off + uint32_t(bank_b4), 4096u);
            lmhead_bfp4_dram_ = addr;
        }
    }

    for (uint32_t l = 0u; l < num_layers_; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        uint32_t hc_f = Q4_WFMT_BFP8;
        layers_[l].ahc_w_down_dram = upload_striped(p + "attn_hc.w_down", &hc_f, nullptr, b4_hc);
        layers_[l].ahc_w_down_k_dram = upload_ksharded_wdown(p + "attn_hc.w_down", b4_hc);
        layers_[l].ahc_w_inj_k_dram = upload_ksharded_winj(p + "attn_hc.w_inj");
        layers_[l].ahc_w_up_dram = upload_striped_hc(p + "attn_hc.w_up", b4_hc);
        layers_[l].mhc_w_down_dram = upload_striped(p + "mlp_hc.w_down", nullptr, nullptr, b4_hc);
        layers_[l].mhc_w_down_k_dram = upload_ksharded_wdown(p + "mlp_hc.w_down", b4_hc);
        layers_[l].mhc_w_inj_k_dram = upload_ksharded_winj(p + "mlp_hc.w_inj");
        layers_[l].mhc_w_up_dram = upload_striped_hc(p + "mlp_hc.w_up", b4_hc);
        layers_[l].hc_fmt = hc_f;
        if (l == 1u) {
            layers_[l].ple_key_dram = upload_striped_hc(p + "ple.key_proj");
            layers_[l].ple_val_dram = upload_striped(p + "ple.value_proj");
        }
        if (!layers_[l].is_full_attn) {
            layers_[l].mix_proj_dram = upload_striped(p + "gdn.qkvz", &layers_[l].mix_proj_fmt, nullptr, b4_gdn);
            layers_[l].mix_out_dram = upload_striped(p + "gdn.out", &layers_[l].mix_out_fmt, nullptr, b4_gdn);
        } else {
            layers_[l].mix_proj_dram = upload_striped(p + "fa.qkvg_idx", &layers_[l].mix_proj_fmt, nullptr, b4_fa);
            layers_[l].mix_out_dram = upload_striped(p + "fa.o", &layers_[l].mix_out_fmt, nullptr, b4_fa);
        }
        layers_[l].moe_router_dram = upload_striped(p + "moe.router");
        layers_[l].moe_shared_gu_dram = upload_striped(p + "moe.shared_gu", &layers_[l].shared_fmt, nullptr, b4_shared);
        layers_[l].moe_shared_dn_dram = upload_striped(p + "moe.shared_dn", nullptr, nullptr, b4_shared);
        layers_[l].moe_exp_gu_dram = upload_striped(p + "moe.exp_gu");
        layers_[l].moe_exp_dn_dram = upload_striped(p + "moe.exp_dn");
        layers_[l].moe_exp_gu_stride = Q4_MOE_GU_SPB * (Q4_DIM * 9u);
        layers_[l].moe_exp_dn_stride = Q4_MOE_DN_SPB * (Q4_MOE_INTER * 9u);
    }

    if (dflash_reader_) {
        dflash_desc_.enabled = 1u;
        dflash_desc_.num_layers = Q4_DF_LAYERS;
        // Local-bank sharded F32 norms [16 strips/bank][64 B] (ZERO ch0 contention!)
        auto upload_df_norm_sharded = [&](const std::string &name) -> uint32_t {
            const Q4qEntry &e = dflash_reader_->find(name);
            tmp_buf.resize(size_t(e.size_bytes));
            dflash_reader_->read_tensor(e, tmp_buf.data(), false);
            bank_buf.resize(16u * 64u);
            const uint32_t addr = bank_off;
            for (uint32_t b = 0u; b < kNumBanks; ++b) {
                for (uint32_t lds = 0u; lds < 16u; ++lds) {
                    const uint32_t g = lds * kNumBanks + b;
                    std::memcpy(bank_buf.data() + lds * 64u, tmp_buf.data() + g * 64u, 64u);
                }
                sess_.write_dram(0u, b, addr, bank_buf.data(), bank_buf.size());
            }
            bank_off = align_up32(bank_off + uint32_t(bank_buf.size()), 4096u);
            return addr;
        };
        // Local-bank sharded conv_base [16 local_ds][4 phases][64 B] = 4,096 B/bank
        auto upload_df_conv_base_sharded = [&](const std::string &name) -> uint32_t {
            const Q4qEntry &e = dflash_reader_->find(name);
            tmp_buf.resize(size_t(e.size_bytes));
            dflash_reader_->read_tensor(e, tmp_buf.data(), false);
            bank_buf.resize(16u * 256u);
            const uint32_t addr = bank_off;
            for (uint32_t b = 0u; b < kNumBanks; ++b) {
                for (uint32_t lds = 0u; lds < 16u; ++lds) {
                    const uint32_t g = lds * kNumBanks + b;
                    for (uint32_t ph = 0u; ph < 4u; ++ph) {
                        std::memcpy(bank_buf.data() + lds * 256u + ph * 64u,
                                    tmp_buf.data() + (ph * Q4_DIM + g * 16u) * 4u, 64u);
                    }
                }
                sess_.write_dram(0u, b, addr, bank_buf.data(), bank_buf.size());
            }
            bank_off = align_up32(bank_off + uint32_t(bank_buf.size()), 4096u);
            return addr;
        };
        // Replicated F32 q_norm/k_norm (512 B) to all 8 banks
        auto upload_df_repl = [&](const std::string &name) -> uint32_t {
            const Q4qEntry &e = dflash_reader_->find(name);
            tmp_buf.resize(size_t(e.size_bytes));
            dflash_reader_->read_tensor(e, tmp_buf.data(), false);
            const uint32_t addr = bank_off;
            for (uint32_t b = 0u; b < kNumBanks; ++b) {
                sess_.write_dram(0u, b, addr, tmp_buf.data(), tmp_buf.size());
            }
            bank_off = align_up32(bank_off + uint32_t(tmp_buf.size()), 4096u);
            return addr;
        };
        auto upload_df_striped = [&](const std::string &name) -> uint32_t {
            const Q4qEntry &e = dflash_reader_->find(name);
            tmp_buf.resize(size_t(e.size_bytes));
            dflash_reader_->read_tensor(e, tmp_buf.data(), false);
            const size_t bank_bytes = size_t(e.size_bytes / kNumBanks);
            const uint32_t addr = bank_off;
            for (uint32_t b = 0u; b < kNumBanks; ++b) {
                sess_.write_dram(0u, b, addr, tmp_buf.data() + size_t(b) * bank_bytes, bank_bytes);
            }
            bank_off = align_up32(bank_off + uint32_t(bank_bytes), 4096u);
            return addr;
        };
        dflash_desc_.hidden_norm_dram = upload_df_norm_sharded("hidden_norm");
        dflash_desc_.norm_dram = upload_df_norm_sharded("norm");
        for (uint32_t t = 0u; t < 5u; ++t) {
            dflash_desc_.fc_dram[t] = upload_df_striped("fc." + std::to_string(t));
        }
        for (uint32_t dl = 0u; dl < Q4_DF_LAYERS; ++dl) {
            const std::string p = "L" + std::to_string(dl) + ".";
            dflash_desc_.layers[dl].norm_in_dram = upload_df_norm_sharded(p + "norm_in");
            dflash_desc_.layers[dl].norm_post_attn_dram = upload_df_norm_sharded(p + "norm_post_attn");
            dflash_desc_.layers[dl].q_norm_dram = upload_df_repl(p + "q_norm");
            dflash_desc_.layers[dl].k_norm_dram = upload_df_repl(p + "k_norm");
            dflash_desc_.layers[dl].attn_conv_base_dram = upload_df_conv_base_sharded(p + "attn_conv_base");
            dflash_desc_.layers[dl].mlp_conv_base_dram = upload_df_conv_base_sharded(p + "mlp_conv_base");
            dflash_desc_.layers[dl].qkv_dram = upload_df_striped(p + "qkv");
            dflash_desc_.layers[dl].o_proj_dram = upload_df_striped(p + "o_proj");
            dflash_desc_.layers[dl].mlp_gu_dram = upload_df_striped(p + "mlp_gu");
            dflash_desc_.layers[dl].mlp_down_dram = upload_df_striped(p + "mlp_down");
            dflash_desc_.layers[dl].attn_conv_proj_dram = upload_df_striped(p + "attn_conv_proj");
            dflash_desc_.layers[dl].mlp_conv_proj_dram = upload_df_striped(p + "mlp_conv_proj");
        }
        dflash_desc_.kv_ring_slot_stride = Q4_DF_LAYERS * Q4_DF_LAYER_KV_BYTES;
        dflash_desc_.max_df_slots = max_slots_;
        dflash_desc_.lmhead_bfp4_dram = lmhead_bfp4_dram_;
        dflash_desc_.kv_ring_base = align_up32(bank_off, 65536u);
        bank_off = align_up32(dflash_desc_.kv_ring_base + max_slots_ * dflash_desc_.kv_ring_slot_stride, 65536u);
    }

    const uint32_t weights_end = bank_off;

    // Per-slot GDN FP32 state + conv + PLE conv + causal verify rollback snapshots + Paged BF16 KV cache
    const uint32_t rb_slots = (dflash_reader_ && max_slots_ > 1u) ? Q4_MAX_M32 : Q4_MAX_M;
    gdn_state_base_ = align_up32(bank_off, 65536u);
    gdn_slot_stride_ = std::max(1u, num_gdn_layers_) * Q4_GDN_LAYER_STATE_BANK;
    bank_off = align_up32(gdn_state_base_ + max_slots_ * gdn_slot_stride_, 65536u);

    gdn_rb_state_base_ = bank_off;
    bank_off = align_up32(gdn_rb_state_base_ + rb_slots * gdn_slot_stride_, 65536u);

    gdn_conv_base_ = bank_off;
    gdn_conv_slot_stride_ = std::max(1u, num_gdn_layers_) * Q4_GDN_LAYER_CONV_BANK;
    bank_off = align_up32(gdn_conv_base_ + max_slots_ * gdn_conv_slot_stride_, 65536u);

    gdn_rb_conv_base_ = bank_off;
    bank_off = align_up32(gdn_rb_conv_base_ + rb_slots * gdn_conv_slot_stride_, 65536u);

    ple_conv_base_ = bank_off;
    bank_off = align_up32(ple_conv_base_ + max_slots_ * Q4_PLE_CONV_BANK, 65536u);

    ple_rb_conv_base_ = bank_off;
    bank_off = align_up32(ple_rb_conv_base_ + rb_slots * Q4_PLE_CONV_BANK, 65536u);

    kv_dram_base_ = align_up32(bank_off, 65536u);
    kv_block_stride_ = std::max(1u, num_fa_layers_) * Q4_KV_LAYER_BYTES;
    const uint32_t local_blks = (max_kv_blocks_ + 7u) >> 3;
    const uint64_t end_per_bank = uint64_t(kv_dram_base_) + uint64_t(local_blks) * uint64_t(kv_block_stride_);
    if (end_per_bank > (4ull << 30) - (64ull << 20)) {
        throw std::runtime_error("DRAM per-bank overflow: " + std::to_string(end_per_bank));
    }
    std::printf("[q4_runtime] DRAM/bank: weights=%.2f GiB, gdn+conv=%.2f GiB, kv_end=%.2f GiB / 4.00 GiB (total %.2f / 32 GiB)\n",
                double(weights_end) / double(1ull << 30),
                double(kv_dram_base_ - weights_end) / double(1ull << 30),
                double(end_per_bank) / double(1ull << 30),
                double(end_per_bank) * 8.0 / double(1ull << 30));
    std::fflush(stdout);
}

void Qwen4Runtime::boot_decode_firmware() {
    const auto &g = sess_.grid(0u);
    const uint32_t nc = uint32_t(g.coords.size());
    const uint32_t root = g.coords[0];
    const uint32_t y0 = g.rows.front();
    const uint32_t y1 = g.rows.back();

    uint32_t bw_per_bank[8]{};
    for (uint32_t ti = 0u; ti < nc; ++ti) bw_per_bank[ti & 7u]++;

    sess_.hold_all_brisc();

    std::vector<uint8_t> zeros(0x5000u, 0u);
    sess_.multicast_l1(0u, Q4_CMD_ADDR, zeros.data(), sizeof(Q4DecCmd));
    sess_.multicast_l1(0u, Q4_SYNC_ARR_ADDR, zeros.data(), 0x1000u);
    sess_.multicast_l1(0u, Q4_LAYERS_ADDR, layers_, sizeof(layers_));
    sess_.multicast_l1(0u, Q4_DFLASH_DESC_ADDR, &dflash_desc_, sizeof(dflash_desc_));

    sess_.load_brisc_program(0u, kBriscQ4DecBin, sizeof(kBriscQ4DecBin));
    sess_.multicast_l1(0u, Q4_NCRISC_ADDR, kWorkerQ4NcriscBin, sizeof(kWorkerQ4NcriscBin));
    sess_.multicast_l1(0u, Q4_TRISC0_ADDR, kWorkerQ4Trisc0Bin, sizeof(kWorkerQ4Trisc0Bin));
    sess_.multicast_l1(0u, Q4_TRISC1_ADDR, kWorkerQ4Trisc1Bin, sizeof(kWorkerQ4Trisc1Bin));
    sess_.multicast_l1(0u, Q4_TRISC2_ADDR, kWorkerQ4Trisc2Bin, sizeof(kWorkerQ4Trisc2Bin));

    for (uint32_t ti = 0u; ti < nc; ++ti) {
        const uint32_t coord = g.coords[ti];
        const uint32_t bank = ti & 7u;
        const uint32_t tile_y = coord >> 6;

        Q4DecCfg cfg{};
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
        cfg.num_layers = num_layers_;
        cfg.num_gdn_layers = num_gdn_layers_;
        cfg.num_fa_layers = num_fa_layers_;
        cfg.lmhead_fmt = lmhead_fmt_;
        cfg.lmhead_sb = lmhead_sb_;
        cfg.lmhead_dram = lmhead_dram_;
        cfg.lmhead_bfp4_dram = lmhead_bfp4_dram_;
        cfg.fhc_norm_dram = fhc_norm_dram_;
        cfg.fhc_w_down_dram = fhc_w_down_dram_;
        cfg.fhc_w_up_dram = fhc_w_up_dram_;
        cfg.kv_dram_base = kv_dram_base_;
        cfg.kv_block_stride = kv_block_stride_;
        cfg.max_kv_blocks = max_kv_blocks_;
        cfg.gdn_state_base = gdn_state_base_;
        cfg.gdn_slot_stride = gdn_slot_stride_;
        cfg.gdn_conv_base = gdn_conv_base_;
        cfg.gdn_conv_slot_stride = gdn_conv_slot_stride_;
        cfg.ple_conv_base = ple_conv_base_;
        cfg.gdn_rb_state_base = gdn_rb_state_base_;
        cfg.gdn_rb_conv_base = gdn_rb_conv_base_;
        cfg.ple_rb_conv_base = ple_rb_conv_base_;
        cfg.max_slots = max_slots_;
        cfg.scratch_dram_addr = scratch_dram_addr_;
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
        for (uint32_t cj = 0u; cj < nc && cj < Q4_MAX_CORES; ++cj) {
            cfg.all_coords[cj] = g.coords[cj];
        }
        sess_.write_l1(0u, coord, Q4_CFG_ADDR, &cfg, sizeof(cfg));
    }

    sess_.release_all_brisc();

    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (sess_.read_root_l1_u32(0u, Q4_CMD_ADDR + uint32_t(offsetof(Q4DecCmd, done))) != 0xCAFEBABEu) {
        if (std::chrono::steady_clock::now() >= dl) {
            throw std::runtime_error("brisc_q4_dec boot timed out waiting for 0xCAFEBABE");
        }
        usleep(100);
    }
    cmd_seq_ = 0u;
}

uint32_t Qwen4Runtime::launch_cmd_and_wait(Q4DecCmd &cmd, double timeout_s) {
    const uint32_t seq = ++cmd_seq_;
    cmd.go = seq;
    cmd.done = 0u;
    const uint32_t head_end = uint32_t(offsetof(Q4DecCmd, rope_cos));
    if (cmd.cmd == Q4_CMD_PING || cmd.cmd == Q4_CMD_STOP || cmd.cmd == Q4_CMD_RESET_SLOT ||
        cmd.cmd == Q4_CMD_COMMIT_VERIFY || cmd.cmd == Q4_CMD_DECODE_STEP_B32) {
        sess_.write_root_l1(0u, Q4_CMD_ADDR + 12u, (const uint8_t *)&cmd + 12u, head_end - 12u);
    } else {
        const uint32_t ar = std::max<uint32_t>(1u, std::min<uint32_t>(cmd.num_rows, Q4_MAX_M));
        const uint32_t r_bytes = ar * 64u * sizeof(float);
        sess_.write_root_l1(0u, Q4_CMD_ADDR + 12u, (const uint8_t *)&cmd + 12u, head_end - 12u + r_bytes);
        sess_.write_root_l1(0u, Q4_CMD_ADDR + uint32_t(offsetof(Q4DecCmd, rope_sin)),
                            (const uint8_t *)&cmd + uint32_t(offsetof(Q4DecCmd, rope_sin)), r_bytes);
    }
    sess_.write_root_l1_u32(0u, Q4_CMD_ADDR + 0u, cmd.cmd);
    sess_.write_root_l1_u32(0u, Q4_CMD_ADDR + 8u, 0u);
    sess_.write_root_l1_u32(0u, Q4_CMD_ADDR + 4u, seq);

    const auto dl = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    uint32_t polls = 0u;
    while (sess_.read_root_l1_u32(0u, Q4_CMD_ADDR + uint32_t(offsetof(Q4DecCmd, done))) != seq) {
        if ((++polls & 255u) == 0u && std::chrono::steady_clock::now() >= dl) {
            const uint32_t bc = sess_.read_root_l1_u32(0u, Q4_CMD_ADDR + uint32_t(offsetof(Q4DecCmd, stage_cycles[7])));
            const uint32_t mb_cmd = sess_.read_root_l1_u32(0u, Q4_MB_ADDR + uint32_t(offsetof(Q4Mailbox, cmd)));
            const uint32_t mb_mode = sess_.read_root_l1_u32(0u, Q4_MB_ADDR + uint32_t(offsetof(Q4Mailbox, vec_mode)));
            const uint32_t mb_go = sess_.read_root_l1_u32(0u, Q4_MB_ADDR + uint32_t(offsetof(Q4Mailbox, go)));
            const uint32_t d1 = sess_.read_root_l1_u32(0u, Q4_MB_ADDR + uint32_t(offsetof(Q4Mailbox, done[1])));
            const uint32_t d2 = sess_.read_root_l1_u32(0u, Q4_MB_ADDR + uint32_t(offsetof(Q4Mailbox, done[2])));
            const uint32_t d3 = sess_.read_root_l1_u32(0u, Q4_MB_ADDR + uint32_t(offsetof(Q4Mailbox, done[3])));
            const uint32_t d4 = sess_.read_root_l1_u32(0u, Q4_MB_ADDR + uint32_t(offsetof(Q4Mailbox, done[4])));
            throw std::runtime_error("brisc_q4_dec command timed out (cmd=" + std::to_string(cmd.cmd) +
                                     ", bc=" + std::to_string(bc) +
                                     ", mb_cmd=" + std::to_string(mb_cmd) + " mode=" + std::to_string(mb_mode) +
                                     " go=" + std::to_string(mb_go) + " done=[" + std::to_string(d1) + "," +
                                     std::to_string(d2) + "," + std::to_string(d3) + "," + std::to_string(d4) + "])");
        }
    }
    return sess_.read_root_l1_u32(0u, Q4_CMD_ADDR + uint32_t(offsetof(Q4DecCmd, dev_cycles)));
}

double Qwen4Runtime::ping() {
    const auto t0 = std::chrono::steady_clock::now();
    Q4DecCmd cmd{};
    cmd.cmd = Q4_CMD_PING;
    launch_cmd_and_wait(cmd, 5.0);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4Runtime::reset_slot(uint32_t slot_id) {
    if (slot_id >= max_slots_) throw std::runtime_error("slot_id out of range");
    ple_hist_[slot_id] = {kEosTokenId, kEosTokenId};
    df_ctx_start_[slot_id] = 0u;
    copy_drafters_[slot_id].reset();
    Q4DecCmd cmd{};
    cmd.cmd = Q4_CMD_RESET_SLOT;
    cmd.reset_slot_id = slot_id;
    launch_cmd_and_wait(cmd, 5.0);
}

void Qwen4Runtime::set_page_table(uint32_t slot_id, const uint16_t *phys_blocks, uint32_t n_blocks) {
    if (slot_id >= max_slots_ || n_blocks > 2048u) throw std::runtime_error("page_table out of range");
    const uint32_t addr = scratch_dram_addr_ + Q4_DSCR_PAGE_TABLE + slot_id * 2048u * 2u;
    sess_.write_dram(0u, 0u, addr, phys_blocks, n_blocks * sizeof(uint16_t));
}

DecodeStepStats Qwen4Runtime::decode_step(uint32_t M, const uint32_t *slot_ids, const uint32_t *token_ids,
                                          const uint32_t *positions, uint32_t *out_argmax, float *out_argmax_val,
                                          float *out_logits, bool skip_lm_head, float *out_layer_norms,
                                          bool capture_taps) {
    if (M == 0u || M > Q4_MAX_M32) throw std::runtime_error("M out of [1..32]");
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Prepare embeddings [M][2048] FP32 and Host PLE embeddings [M][2048] FP32
    std::vector<float> emb_f32(size_t(M) * kDim);
    std::vector<float> ple_f32(size_t(M) * kDim, 0.0f);
    for (uint32_t r = 0u; r < M; ++r) {
        const uint32_t tid = token_ids[r];
        if (tid >= kVocabSize) throw std::runtime_error("token_id out of vocab range");
        const uint16_t *src = emb_bf16_ + size_t(tid) * kDim;
        float *dst = emb_f32.data() + size_t(r) * kDim;
        for (uint32_t d = 0u; d < kDim; ++d) dst[d] = nc::bf16_to_fp32(src[d]);

        if (ple_.ready()) {
            const uint32_t slot = slot_ids[r];
            auto &h = ple_hist_[slot];
            ple_.lookup_token(h[0], h[1], tid, ple_f32.data() + size_t(r) * kDim);
            h[0] = h[1];
            h[1] = tid;
        }
        if (slot_ids[r] < copy_drafters_.size()) {
            copy_drafters_[slot_ids[r]].add(&tid, 1u);
        }
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_X_IN, emb_f32.data(), emb_f32.size() * sizeof(float));
    if (ple_.ready()) {
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_PLE_IN, ple_f32.data(), ple_f32.size() * sizeof(float));
    }

    Q4DecCmd cmd{};
    const bool use_b32 = (M > Q4_MAX_M);
    if (use_b32) {
        if (out_logits || capture_taps) {
            throw std::runtime_error("M > 8 does not support full logits / taps");
        }
        Q4B32Desc desc{};
        for (uint32_t r = 0u; r < M; ++r) {
            desc.slot_id[r] = slot_ids[r];
            desc.pos[r] = positions[r];
            desc.seq_len[r] = positions[r] + 1u;
            const double p = double(positions[r]);
            for (uint32_t d = 0u; d < 32u; ++d) {
                const double ang = p * double(inv_freq_[d]);
                desc.rope_cos[r][d] = float(std::cos(ang));
                desc.rope_sin[r][d] = float(std::sin(ang));
            }
        }
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_B32_DESC, &desc, offsetof(Q4B32Desc, argmax_id));
        cmd.cmd = Q4_CMD_DECODE_STEP_B32;
        cmd.num_rows = M;
        cmd.pt_stride_u16 = 2048u;
        cmd.flags = (skip_lm_head ? 2u : 0u) | (out_layer_norms ? 4u : 0u);
    } else {
        cmd.cmd = Q4_CMD_DECODE_STEP;
        cmd.num_rows = M;
        cmd.pt_stride_u16 = 2048u;
        cmd.flags = (out_logits ? 1u : 0u) | (skip_lm_head ? 2u : 0u) | (out_layer_norms ? 4u : 0u) |
                    (capture_taps ? 8u : 0u);
        for (uint32_t r = 0u; r < M; ++r) {
            cmd.slot_id[r] = slot_ids[r];
            cmd.pos[r] = positions[r];
            cmd.seq_len[r] = positions[r] + 1u;
            const double p = double(positions[r]);
            for (uint32_t d = 0u; d < 32u; ++d) {
                const double ang = p * double(inv_freq_[d]);
                cmd.rope_cos[r][d] = float(std::cos(ang));
                cmd.rope_sin[r][d] = float(std::sin(ang));
            }
        }
    }

    launch_cmd_and_wait(cmd, 30.0);

    // Read outputs from Core 0 L1 (or Q4B32Desc DRAM for M > 8)
    Q4DecCmd res{};
    sess_.read_root_l1(0u, Q4_CMD_ADDR + uint32_t(offsetof(Q4DecCmd, argmax_id)),
                       (uint8_t *)&res + offsetof(Q4DecCmd, argmax_id),
                       sizeof(Q4DecCmd) - offsetof(Q4DecCmd, argmax_id));
    if (use_b32) {
        if (!skip_lm_head && (out_argmax || out_argmax_val)) {
            uint32_t am_buf[2u * Q4_MAX_M32]{};
            sess_.read_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_B32_DESC + offsetof(Q4B32Desc, argmax_id),
                            am_buf, sizeof(am_buf));
            if (out_argmax) {
                for (uint32_t r = 0u; r < M; ++r) out_argmax[r] = am_buf[r];
            }
            if (out_argmax_val) {
                const auto *vf = reinterpret_cast<const float *>(am_buf + Q4_MAX_M32);
                for (uint32_t r = 0u; r < M; ++r) out_argmax_val[r] = vf[r];
            }
        }
        if (out_layer_norms) {
            sess_.read_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_LAYER_NORM, out_layer_norms,
                            size_t(num_layers_) * sizeof(float));
        }
    } else {
        if (out_argmax) {
            for (uint32_t r = 0u; r < M; ++r) out_argmax[r] = res.argmax_id[r];
        }
        if (out_argmax_val) {
            for (uint32_t r = 0u; r < M; ++r) out_argmax_val[r] = res.argmax_val[r];
        }
        if (out_logits && !skip_lm_head) {
            sess_.read_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_LOGITS, out_logits,
                            size_t(M) * kVocabSize * sizeof(float));
        }
        if (out_layer_norms) {
            sess_.read_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_LAYER_NORM, out_layer_norms,
                            size_t(num_layers_) * sizeof(float));
        }
    }

    constexpr double kCycToMs = 1.0 / 1350000.0; // 1.35 GHz
    DecodeStepStats st{};
    st.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.dev_ms = double(res.dev_cycles) * kCycToMs;
    st.hc_ms = double(res.stage_cycles[0]) * kCycToMs;
    st.ple_ms = double(res.stage_cycles[1]) * kCycToMs;
    st.gdn_ms = double(res.stage_cycles[2]) * kCycToMs;
    st.fa_ms = double(res.stage_cycles[3]) * kCycToMs;
    st.moe_gu_ms = double(res.stage_cycles[4]) * kCycToMs;
    st.moe_dn_ms = double(res.stage_cycles[5]) * kCycToMs;
    st.lmh_ms = double(res.stage_cycles[6]) * kCycToMs;
    st.misc_ms = double(res.stage_cycles[7]) * kCycToMs;
    for (int i = 0; i < 16; ++i) st.sub_ms[i] = double(res.sub_cycles[i]) * kCycToMs;
    return st;
}

void Qwen4Runtime::read_last_hidden(uint32_t M, float *out_h) {
    if (!open_ || !out_h || M == 0u || M > 8u) return;
    const uint32_t num_rows = (M == 1u) ? 1u : 8u;
    constexpr uint32_t kKt = Q4_DIM >> 4; // 128
    std::vector<uint16_t> bf(size_t(kKt) * num_rows * 16u);
    sess_.read_l1(0u, sess_.grid(0u).coords[0], Q4_X_ACT_ADDR, bf.data(), bf.size() * sizeof(uint16_t));
    for (uint32_t r = 0u; r < M; ++r) {
        float *dst = out_h + size_t(r) * Q4_DIM;
        for (uint32_t kt = 0u; kt < kKt; ++kt) {
            const uint16_t *src = bf.data() + (size_t(kt) * num_rows + r) * 16u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                const uint32_t bits = uint32_t(src[c]) << 16;
                float f = 0.0f;
                std::memcpy(&f, &bits, 4u);
                dst[kt * 16u + c] = f;
            }
        }
    }
}

// RapidTT-inspired 300W TDP AICLK pacer for sustained long-context prefill on Blackhole P150a.
// Polls /sys/class/tenstorrent/tenstorrent!0/tt_aiclk (~14 us) between prefill chunks and inserts
// brief rests (<= 0.3 s) before Blackhole's 300W 1-second TDP window latches its sticky 1/3 throttle.
struct BlackholeTdpPacer {
    static constexpr double kLeastMhz = 800.0;
    static constexpr double kNearMhz  = 60.0;
    static constexpr double kSteep    = 3.0;
    static constexpr double kHorizonS = 0.8;
    static constexpr double kLongestS = 0.3;
    static constexpr double kEveryS   = 0.15;
    static constexpr double kShortS   = 1.25;
    static constexpr double kFreshS   = 3.0;
    static constexpr double kPauseS   = 1.0;

    bool enabled = true;
    double busy_s = 0.0;
    uint32_t rows = 0u;
    bool has_seen = false;
    double seen_t = 0.0;
    double seen_mhz = 1350.0;
    double began_t = 0.0;
    double until_t = -kPauseS;

    static double now_s() {
        using clk = std::chrono::steady_clock;
        return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
    }

    bool read_aiclk_mhz(double &out_mhz) {
        std::ifstream f("/sys/class/tenstorrent/tenstorrent!0/tt_aiclk");
        if (!f.is_open()) {
            enabled = false;
            return false;
        }
        double val = 0.0;
        if (!(f >> val) || val <= 0.0) {
            enabled = false;
            return false;
        }
        out_mhz = val;
        return true;
    }

    void record(double chunk_s, uint32_t chunk_rows) {
        busy_s += chunk_s;
        rows += chunk_rows;
        const double now = now_s();
        if (now - chunk_s > until_t + kPauseS) {
            began_t = now - chunk_s;
        }
        until_t = now;
    }

    double maybe_rest(uint32_t remaining_rows) {
        if (!enabled || rows == 0u || busy_s < kEveryS || remaining_rows == 0u) return 0.0;
        const double busy = busy_s;
        const uint32_t r = rows;
        busy_s = 0.0;
        rows = 0u;
        if (double(remaining_rows) * busy < kShortS * double(r) && until_t < began_t + kFreshS) {
            return 0.0;
        }
        double mhz = 0.0;
        if (!read_aiclk_mhz(mhz)) return 0.0;
        const double now = now_s();
        const double then = has_seen ? seen_t : 0.0;
        const double was = has_seen ? seen_mhz : mhz;
        has_seen = true;
        seen_t = now;
        seen_mhz = mhz;
        const double dt = std::max(now - then, 1e-4);
        const double drop = std::max(0.0, was - mhz);
        const double soon = mhz - kHorizonS * drop / dt;
        const double thresh = kLeastMhz + kNearMhz;
        if (soon >= thresh) return 0.0;
        const double rest_s = std::min(kLongestS, busy * kSteep * (thresh - soon) / thresh);
        if (rest_s > 0.001) {
            std::this_thread::sleep_for(std::chrono::duration<double>(rest_s));
            return rest_s;
        }
        return 0.0;
    }
};

DecodeStepStats Qwen4Runtime::prefill_tokens(uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens,
                                             uint32_t start_pos, uint32_t *out_argmax, float *out_argmax_val,
                                             float *out_logits, bool skip_lm_head) {
    if (num_tokens == 0u) return DecodeStepStats{};
    copy_drafters_[slot_id].add(token_ids, num_tokens);
    const auto t0 = std::chrono::steady_clock::now();
    DecodeStepStats tot{};
    constexpr double kCycToMs = 1.0 / 1350000.0;
    BlackholeTdpPacer pacer{};
    if (const char *env = std::getenv("Q4_NO_TDP_PACE"); env && env[0] == '1') {
        pacer.enabled = false;
    }

    std::vector<float> emb_f32(size_t(Q4_PF_MAX_N) * kDim);
    std::vector<float> ple_f32(size_t(Q4_PF_MAX_N) * kDim);
    std::vector<float> rope_cs(size_t(Q4_PF_MAX_N) * 64u);

    for (uint32_t off = 0u; off < num_tokens; off += Q4_PF_MAX_N) {
        const auto tc0 = std::chrono::steady_clock::now();
        const uint32_t N = (num_tokens - off < Q4_PF_MAX_N) ? (num_tokens - off) : Q4_PF_MAX_N;
        const bool is_last = (off + N == num_tokens);
        const uint32_t pos0 = start_pos + off;

        for (uint32_t i = 0u; i < N; ++i) {
            const uint32_t tid = token_ids[off + i];
            if (tid >= kVocabSize) throw std::runtime_error("prefill token_id out of vocab range");
            const uint16_t *src = emb_bf16_ + size_t(tid) * kDim;
            float *dst = emb_f32.data() + size_t(i) * kDim;
            for (uint32_t d = 0u; d < kDim; ++d) dst[d] = nc::bf16_to_fp32(src[d]);

            float *pdst = ple_f32.data() + size_t(i) * kDim;
            if (ple_.ready()) {
                auto &h = ple_hist_[slot_id];
                ple_.lookup_token(h[0], h[1], tid, pdst);
                h[0] = h[1];
                h[1] = tid;
            } else {
                std::memset(pdst, 0, kDim * sizeof(float));
            }

            const double p = double(pos0 + i);
            float *rc = rope_cs.data() + size_t(i) * 64u;
            float *rs = rc + 32u;
            for (uint32_t d = 0u; d < 32u; ++d) {
                const double ang = p * double(inv_freq_[d]);
                rc[d] = float(std::cos(ang));
                rs[d] = float(std::sin(ang));
            }
        }

        sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_PF_XIN_BASE, emb_f32.data(), size_t(N) * kDim * 4u);
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_PF_PLE_BASE, ple_f32.data(), size_t(N) * kDim * 4u);
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_PF_ROPE_BASE, rope_cs.data(), size_t(N) * 64u * 4u);

        Q4DecCmd cmd{};
        cmd.cmd = Q4_CMD_PREFILL;
        cmd.num_rows = N;
        cmd.slot_id[0] = slot_id;
        cmd.pos[0] = pos0;
        cmd.pt_stride_u16 = 2048u;
        const bool run_lmh = is_last && !skip_lm_head;
        cmd.flags = (!run_lmh ? 2u : 0u) | ((run_lmh && out_logits) ? 1u : 0u);
        launch_cmd_and_wait(cmd, 30.0);

        Q4DecCmd res{};
        sess_.read_l1(0u, sess_.grid(0u).coords[0], Q4_CMD_ADDR, &res, sizeof(res));
        tot.dev_ms += double(res.dev_cycles) * kCycToMs;
        tot.hc_ms += double(res.stage_cycles[0]) * kCycToMs;
        tot.ple_ms += double(res.stage_cycles[1]) * kCycToMs;
        tot.gdn_ms += double(res.stage_cycles[2]) * kCycToMs;
        tot.fa_ms += double(res.stage_cycles[3]) * kCycToMs;
        tot.moe_gu_ms += double(res.stage_cycles[4]) * kCycToMs;
        tot.moe_dn_ms += double(res.stage_cycles[5]) * kCycToMs;
        tot.lmh_ms += double(res.stage_cycles[6]) * kCycToMs;
        for (int si = 0; si < 16; ++si) tot.sub_ms[si] += double(res.sub_cycles[si]) * kCycToMs;

        if (run_lmh) {
            if (out_argmax) *out_argmax = res.argmax_id[0];
            if (out_argmax_val) *out_argmax_val = res.argmax_val[0];
            if (out_logits) {
                sess_.read_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_LOGITS, out_logits, size_t(kVocabSize) * 4u);
            }
        }
        const double chunk_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        pacer.record(chunk_s, N);
        pacer.maybe_rest((off + N < num_tokens) ? (num_tokens - (off + N)) : 0u);
    }
    tot.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return tot;
}

DecodeStepStats Qwen4Runtime::prefill_tokens_with_taps(uint32_t slot_id, const uint32_t *token_ids,
                                                       uint32_t num_tokens, uint32_t start_pos, uint32_t *out_argmax,
                                                       float *out_argmax_val, float *out_logits, bool skip_lm_head) {
    if (!has_dflash()) throw std::runtime_error("DFlash-2 not loaded");
    if (num_tokens == 0u) return DecodeStepStats{};
    copy_drafters_[slot_id].add(token_ids, num_tokens);
    const auto t0 = std::chrono::steady_clock::now();
    DecodeStepStats tot{};
    constexpr double kCycToMs = 1.0 / 1350000.0;
    BlackholeTdpPacer pacer{};
    if (const char *env = std::getenv("Q4_NO_TDP_PACE"); env && env[0] == '1') {
        pacer.enabled = false;
    }

    // Fast single-pass path for ANY prompt length: run full Q4_PF_MAX_N (2048) chunks, capturing the final <=128
    // tokens' DFlash-2 taps in-place on the last chunk (zero extra Q4_CMD_PREFILL call, full 1,620 tok/s prefill!).
    std::vector<float> emb_f32(size_t(Q4_PF_MAX_N) * kDim);
    std::vector<float> ple_f32(size_t(Q4_PF_MAX_N) * kDim);
    std::vector<float> rope_cs(size_t(Q4_PF_MAX_N) * 64u);

    for (uint32_t off = 0u; off < num_tokens; off += Q4_PF_MAX_N) {
        const auto tc0 = std::chrono::steady_clock::now();
        const uint32_t N = (num_tokens - off < Q4_PF_MAX_N) ? (num_tokens - off) : Q4_PF_MAX_N;
        const bool is_last = (off + N == num_tokens);
        const uint32_t pos0 = start_pos + off;

        for (uint32_t i = 0u; i < N; ++i) {
            const uint32_t tid = token_ids[off + i];
            if (tid >= kVocabSize) throw std::runtime_error("prefill_with_taps token_id out of vocab range");
            const uint16_t *src = emb_bf16_ + size_t(tid) * kDim;
            float *dst = emb_f32.data() + size_t(i) * kDim;
            for (uint32_t d = 0u; d < kDim; ++d) dst[d] = nc::bf16_to_fp32(src[d]);
            float *pdst = ple_f32.data() + size_t(i) * kDim;
            if (ple_.ready()) {
                auto &h = ple_hist_[slot_id];
                ple_.lookup_token(h[0], h[1], tid, pdst);
                h[0] = h[1];
                h[1] = tid;
            } else {
                std::memset(pdst, 0, kDim * sizeof(float));
            }
            const double p = double(pos0 + i);
            float *rc = rope_cs.data() + size_t(i) * 64u;
            float *rs = rc + 32u;
            for (uint32_t d = 0u; d < 32u; ++d) {
                const double ang = p * double(inv_freq_[d]);
                rc[d] = float(std::cos(ang));
                rs[d] = float(std::sin(ang));
            }
        }
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_PF_XIN_BASE, emb_f32.data(), size_t(N) * kDim * 4u);
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_PF_PLE_BASE, ple_f32.data(), size_t(N) * kDim * 4u);
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_PF_ROPE_BASE, rope_cs.data(), size_t(N) * 64u * 4u);

        Q4DecCmd cmd{};
        cmd.cmd = Q4_CMD_PREFILL;
        cmd.num_rows = N;
        cmd.slot_id[0] = slot_id;
        cmd.pos[0] = pos0;
        cmd.pt_stride_u16 = 2048u;
        const bool run_lmh = is_last && !skip_lm_head;
        cmd.flags = (!run_lmh ? 2u : 0u) | ((run_lmh && out_logits) ? 1u : 0u) | (is_last ? 8u : 0u);
        launch_cmd_and_wait(cmd, 30.0);

        Q4DecCmd res{};
        sess_.read_l1(0u, sess_.grid(0u).coords[0], Q4_CMD_ADDR, &res, sizeof(res));
        tot.dev_ms += double(res.dev_cycles) * kCycToMs;
        tot.hc_ms += double(res.stage_cycles[0]) * kCycToMs;
        tot.ple_ms += double(res.stage_cycles[1]) * kCycToMs;
        tot.gdn_ms += double(res.stage_cycles[2]) * kCycToMs;
        tot.fa_ms += double(res.stage_cycles[3]) * kCycToMs;
        tot.moe_gu_ms += double(res.stage_cycles[4]) * kCycToMs;
        tot.moe_dn_ms += double(res.stage_cycles[5]) * kCycToMs;
        tot.lmh_ms += double(res.stage_cycles[6]) * kCycToMs;
        for (int si = 0; si < 16; ++si) tot.sub_ms[si] += double(res.sub_cycles[si]) * kCycToMs;

        if (is_last) {
            const uint32_t n_sc = (N + Q4_PF_SUB_N - 1u) / Q4_PF_SUB_N;
            const uint32_t sc0 = (n_sc > 2u) ? (n_sc - 2u) : 0u;
            const uint32_t cap_tok0 = sc0 * Q4_PF_SUB_N;
            const uint32_t cap_n = N - cap_tok0;
            if (start_pos == 0u || pos0 + cap_tok0 > df_ctx_start_[slot_id]) {
                df_ctx_start_[slot_id] = pos0 + cap_tok0;
            }
            uint32_t pos[128]{};
            for (uint32_t i = 0u; i < cap_n; ++i) pos[i] = pos0 + cap_tok0 + i;
            for (uint32_t ro = 0u; ro < cap_n; ro += Q4_MAX_M) {
                const uint32_t cr = (cap_n - ro < Q4_MAX_M) ? (cap_n - ro) : Q4_MAX_M;
                dflash_append_ctx(cr, pos + ro, slot_id, ro, true);
            }
        }
        if (run_lmh) {
            if (out_argmax) *out_argmax = res.argmax_id[0];
            if (out_argmax_val) *out_argmax_val = res.argmax_val[0];
            if (out_logits) {
                sess_.read_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_LOGITS, out_logits, size_t(kVocabSize) * 4u);
            }
        }
        const double chunk_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        pacer.record(chunk_s, N);
        pacer.maybe_rest((off + N < num_tokens) ? (num_tokens - (off + N)) : 0u);
    }
    tot.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return tot;
}

double Qwen4Runtime::dflash_append_ctx(uint32_t c_rows, const uint32_t *positions, uint32_t slot_id,
                                       uint32_t b32_row_off, bool from_pf) {
    if (!has_dflash()) throw std::runtime_error("DFlash-2 not loaded");
    if (c_rows == 0u || c_rows > Q4_MAX_M) throw std::runtime_error("c_rows out of [1..8]");
    if (slot_id >= dflash_desc_.max_df_slots) throw std::runtime_error("dflash_append_ctx slot_id out of range");
    const auto t0 = std::chrono::steady_clock::now();
    Q4DecCmd cmd{};
    cmd.cmd = Q4_CMD_DFLASH_APPEND_CTX;
    cmd.num_rows = c_rows;
    cmd.slot_id[0] = slot_id;
    if (b32_row_off != 0xFFFFFFFFu) {
        cmd.flags = from_pf ? 2u : 1u;
        cmd.seq_len[0] = b32_row_off;
    }
    for (uint32_t r = 0u; r < c_rows; ++r) {
        cmd.pos[r] = positions[r];
        const double p = double(positions[r]);
        for (uint32_t d = 0u; d < 64u; ++d) {
            const double ang = p * double(df_inv_freq_[d]);
            cmd.rope_cos[r][d] = float(std::cos(ang));
            cmd.rope_sin[r][d] = float(std::sin(ang));
        }
    }
    launch_cmd_and_wait(cmd, 10.0);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double Qwen4Runtime::dflash_propose_7(uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                                      uint32_t out_drafts[7], uint32_t slot_id, float *out_probs) {
    if (!has_dflash()) throw std::runtime_error("DFlash-2 not loaded");
    if (slot_id >= dflash_desc_.max_df_slots) throw std::runtime_error("dflash_propose_7 slot_id out of range");
    constexpr uint32_t kMaskTokenId = 248077u;
    constexpr uint32_t kL = Q4_MAX_M; // 8 = 1 anchor + 7 masks
    constexpr uint32_t kDrafts = kL - 1u;
    constexpr uint32_t kSelRank = 256u;
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Write raw BF16->FP32 noise_embedding[0..7] -> Q4_DSCR_X_IN (Qwen4 has NO unit-RMSNorm on embed_tokens!)
    std::vector<float> noise(size_t(kL) * kDim);
    {
        const uint16_t *sa = emb_bf16_ + size_t(anchor_id) * kDim;
        const uint16_t *sm = emb_bf16_ + size_t(kMaskTokenId) * kDim;
        for (uint32_t d = 0u; d < kDim; ++d) {
            noise[d] = nc::bf16_to_fp32(sa[d]);
            noise[kDim + d] = nc::bf16_to_fp32(sm[d]);
        }
        for (uint32_t r = 2u; r < kL; ++r) {
            std::memcpy(noise.data() + size_t(r) * kDim, noise.data() + kDim, kDim * sizeof(float));
        }
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_X_IN, noise.data(), noise.size() * sizeof(float));

    // 2. Launch 5-layer DFlash-2 + shared target lm_head + per-core top-16
    Q4DecCmd cmd{};
    cmd.cmd = Q4_CMD_DFLASH_STEP;
    cmd.num_rows = kL;
    cmd.flags = 2u; // run shared lm_head + per-core top-16
    cmd.slot_id[0] = slot_id;
    cmd.seq_len[0] = ctx_len;
    cmd.seq_len[2] = df_ctx_start_[slot_id];
    for (uint32_t r = 0u; r < kL; ++r) {
        cmd.pos[r] = anchor_pos + r;
        const double p = double(cmd.pos[r]);
        for (uint32_t d = 0u; d < 64u; ++d) {
            const double ang = p * double(df_inv_freq_[d]);
            cmd.rope_cos[r][d] = float(std::cos(ang));
            cmd.rope_sin[r][d] = float(std::sin(ang));
        }
    }
    launch_cmd_and_wait(cmd, 10.0);

    // 3. Read final normalized hidden[1..7] and per-core top-16 (zero heap alloc per step!)
    static thread_local std::vector<float> h_out(size_t(kDrafts) * kDim);
    static thread_local std::vector<Q4Top16Entry> all_top;
    if (all_top.size() != size_t(num_cores_) * kDrafts * Q4_DF_TOP_K) {
        all_top.resize(size_t(num_cores_) * kDrafts * Q4_DF_TOP_K);
    }
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_X_IN + kDim * sizeof(float), h_out.data(),
                    h_out.size() * sizeof(float));
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_TOP_OUT, all_top.data(),
                    all_top.size() * sizeof(Q4Top16Entry));

    // 4. Reduce 120 x 16 -> exact global top-16 per draft position 0..6
    Q4Top16Entry gtop[kDrafts][Q4_DF_TOP_K];
    static thread_local std::vector<Q4Top16Entry> row_cands;
    if (row_cands.size() != size_t(num_cores_) * Q4_DF_TOP_K) {
        row_cands.resize(size_t(num_cores_) * Q4_DF_TOP_K);
    }
    for (uint32_t dr = 0u; dr < kDrafts; ++dr) {
        for (uint32_t cr = 0u; cr < num_cores_; ++cr) {
            const Q4Top16Entry *src = all_top.data() + (size_t(cr) * kDrafts + dr) * Q4_DF_TOP_K;
            std::memcpy(row_cands.data() + size_t(cr) * Q4_DF_TOP_K, src, Q4_DF_TOP_K * sizeof(Q4Top16Entry));
        }
        std::partial_sort(row_cands.begin(), row_cands.begin() + Q4_DF_TOP_K, row_cands.end(),
                          [](const Q4Top16Entry &a, const Q4Top16Entry &b) { return a.val > b.val; });
        std::memcpy(gtop[dr], row_cands.data(), Q4_DF_TOP_K * sizeof(Q4Top16Entry));
    }

    // 5. Exact Host CandidateSelector (7-way unrolled so sel_hidden_proj_ [2 MiB] is read ONCE instead of 7x!)
    float proj_h[kDrafts][kSelRank];
    const float *__restrict__ h0 = h_out.data() + 0u * kDim;
    const float *__restrict__ h1 = h_out.data() + 1u * kDim;
    const float *__restrict__ h2 = h_out.data() + 2u * kDim;
    const float *__restrict__ h3 = h_out.data() + 3u * kDim;
    const float *__restrict__ h4 = h_out.data() + 4u * kDim;
    const float *__restrict__ h5 = h_out.data() + 5u * kDim;
    const float *__restrict__ h6 = h_out.data() + 6u * kDim;
    for (uint32_t j = 0u; j < kSelRank; ++j) {
        const float *__restrict__ wp = sel_hidden_proj_.data() + size_t(j) * kDim;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
        for (uint32_t k = 0u; k < kDim; ++k) {
            const float w = wp[k];
            a0 += h0[k] * w; a1 += h1[k] * w; a2 += h2[k] * w; a3 += h3[k] * w;
            a4 += h4[k] * w; a5 += h5[k] * w; a6 += h6[k] * w;
        }
        proj_h[0][j] = a0; proj_h[1][j] = a1; proj_h[2][j] = a2; proj_h[3][j] = a3;
        proj_h[4][j] = a4; proj_h[5][j] = a5; proj_h[6][j] = a6;
    }

    uint32_t pred = anchor_id;
    float pred_vec[kSelRank];
    for (uint32_t dr = 0u; dr < kDrafts; ++dr) {
        const uint16_t *pcb = sel_pred_cb_.data() + size_t(pred) * kSelRank;
        for (uint32_t j = 0u; j < kSelRank; ++j) pred_vec[j] = nc::bf16_to_fp32(pcb[j]) * proj_h[dr][j];
        uint32_t best_id = gtop[dr][0].id;
        float best_sc = -1e30f;
        float scs[Q4_DF_TOP_K];
        for (uint32_t k = 0u; k < Q4_DF_TOP_K; ++k) {
            const uint32_t cid = gtop[dr][k].id;
            const uint16_t *scb = sel_succ_cb_.data() + size_t(cid) * kSelRank;
            float dot = 0.0f;
            for (uint32_t j = 0u; j < kSelRank; ++j) dot += pred_vec[j] * nc::bf16_to_fp32(scb[j]);
            const float sc = gtop[dr][k].val + dot;
            scs[k] = sc;
            if (sc > best_sc) {
                best_sc = sc;
                best_id = cid;
            }
        }
        if (out_probs) {
            float denom = 0.0f;
            for (uint32_t k = 0u; k < Q4_DF_TOP_K; ++k) {
                const float d = scs[k] - best_sc;
                denom += (d > -20.0f) ? std::exp(d) : 0.0f;
            }
            out_probs[dr] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        }
        pred = best_id;
        out_drafts[dr] = best_id;
    }

    const double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    static const bool df_prof = (std::getenv("Q4_DF_PROF") != nullptr);
    if (df_prof) {
        Q4DecCmd cmd_out{};
        sess_.read_l1(0u, sess_.grid(0u).coords[0], Q4_CMD_ADDR, &cmd_out, sizeof(cmd_out));
        constexpr double kMs = 1.0 / 1350000.0;
        std::printf("[df_prof ctx=%u] tot=%.2f dev=%.2f (norm=%.2f conv=%.2f attn=%.2f mlp=%.2f lmh=%.2f) host=%.2f\n",
                    ctx_len, tot_ms, cmd_out.dev_cycles * kMs,
                    cmd_out.sub_cycles[0] * kMs, cmd_out.sub_cycles[1] * kMs, cmd_out.sub_cycles[2] * kMs,
                    cmd_out.sub_cycles[3] * kMs, cmd_out.sub_cycles[4] * kMs, tot_ms - cmd_out.dev_cycles * kMs);
    }
    return tot_ms;
}

double Qwen4Runtime::dflash_propose_pair_3(uint32_t slot0, uint32_t anchor0, uint32_t pos0, uint32_t ctx0,
                                           uint32_t out0[3], uint32_t slot1, uint32_t anchor1, uint32_t pos1,
                                           uint32_t ctx1, uint32_t out1[3]) {
    if (!has_dflash()) throw std::runtime_error("DFlash-2 not loaded");
    constexpr uint32_t kMaskTokenId = 248077u;
    constexpr uint32_t kL = Q4_MAX_M; // 8 = [anchor0, m, m, m, anchor1, m, m, m]
    constexpr uint32_t kDrafts = kL - 1u;
    constexpr uint32_t kSelRank = 256u;
    const auto t0 = std::chrono::steady_clock::now();

    static thread_local std::vector<float> noise(size_t(kL) * kDim);
    {
        const uint16_t *sa0 = emb_bf16_ + size_t(anchor0) * kDim;
        const uint16_t *sa1 = emb_bf16_ + size_t(anchor1) * kDim;
        const uint16_t *sm = emb_bf16_ + size_t(kMaskTokenId) * kDim;
        for (uint32_t d = 0u; d < kDim; ++d) {
            noise[0u * kDim + d] = nc::bf16_to_fp32(sa0[d]);
            noise[1u * kDim + d] = nc::bf16_to_fp32(sm[d]);
            noise[4u * kDim + d] = nc::bf16_to_fp32(sa1[d]);
        }
        std::memcpy(noise.data() + 2u * kDim, noise.data() + kDim, kDim * sizeof(float));
        std::memcpy(noise.data() + 3u * kDim, noise.data() + kDim, kDim * sizeof(float));
        std::memcpy(noise.data() + 5u * kDim, noise.data() + kDim, kDim * sizeof(float));
        std::memcpy(noise.data() + 6u * kDim, noise.data() + kDim, kDim * sizeof(float));
        std::memcpy(noise.data() + 7u * kDim, noise.data() + kDim, kDim * sizeof(float));
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_X_IN, noise.data(), noise.size() * sizeof(float));

    Q4DecCmd cmd{};
    cmd.cmd = Q4_CMD_DFLASH_STEP;
    cmd.num_rows = kL;
    cmd.flags = 2u | 4u; // shared lm_head top-16 + 2-slot mode!
    cmd.slot_id[0] = slot0;
    cmd.slot_id[1] = slot1;
    cmd.seq_len[0] = ctx0;
    cmd.seq_len[1] = ctx1;
    cmd.seq_len[2] = df_ctx_start_[slot0];
    cmd.seq_len[3] = df_ctx_start_[slot1];
    for (uint32_t r = 0u; r < kL; ++r) {
        cmd.pos[r] = (r < 4u) ? (pos0 + r) : (pos1 + (r - 4u));
        const double p = double(cmd.pos[r]);
        for (uint32_t d = 0u; d < 64u; ++d) {
            const double ang = p * double(df_inv_freq_[d]);
            cmd.rope_cos[r][d] = float(std::cos(ang));
            cmd.rope_sin[r][d] = float(std::sin(ang));
        }
    }
    launch_cmd_and_wait(cmd, 10.0);

    static thread_local std::vector<float> h_out(size_t(kDrafts) * kDim);
    static thread_local std::vector<Q4Top16Entry> all_top;
    if (all_top.size() != size_t(num_cores_) * kDrafts * Q4_DF_TOP_K) {
        all_top.resize(size_t(num_cores_) * kDrafts * Q4_DF_TOP_K);
    }
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_X_IN + kDim * sizeof(float), h_out.data(),
                    h_out.size() * sizeof(float));
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_TOP_OUT, all_top.data(),
                    all_top.size() * sizeof(Q4Top16Entry));

    // Only need dr in {0, 1, 2} (slot0) and {4, 5, 6} (slot1) — skip dr=3 (slot1 anchor)!
    constexpr uint32_t kUseDr[6] = {0u, 1u, 2u, 4u, 5u, 6u};
    Q4Top16Entry gtop[6][Q4_DF_TOP_K];
    static thread_local std::vector<Q4Top16Entry> row_cands;
    if (row_cands.size() != size_t(num_cores_) * Q4_DF_TOP_K) {
        row_cands.resize(size_t(num_cores_) * Q4_DF_TOP_K);
    }
    for (uint32_t ui = 0u; ui < 6u; ++ui) {
        const uint32_t dr = kUseDr[ui];
        for (uint32_t cr = 0u; cr < num_cores_; ++cr) {
            const Q4Top16Entry *src = all_top.data() + (size_t(cr) * kDrafts + dr) * Q4_DF_TOP_K;
            std::memcpy(row_cands.data() + size_t(cr) * Q4_DF_TOP_K, src, Q4_DF_TOP_K * sizeof(Q4Top16Entry));
        }
        std::partial_sort(row_cands.begin(), row_cands.begin() + Q4_DF_TOP_K, row_cands.end(),
                          [](const Q4Top16Entry &a, const Q4Top16Entry &b) { return a.val > b.val; });
        std::memcpy(gtop[ui], row_cands.data(), Q4_DF_TOP_K * sizeof(Q4Top16Entry));
    }

    float proj_h[6][kSelRank];
    const float *__restrict__ h0 = h_out.data() + 0u * kDim;
    const float *__restrict__ h1 = h_out.data() + 1u * kDim;
    const float *__restrict__ h2 = h_out.data() + 2u * kDim;
    const float *__restrict__ h3 = h_out.data() + 4u * kDim;
    const float *__restrict__ h4 = h_out.data() + 5u * kDim;
    const float *__restrict__ h5 = h_out.data() + 6u * kDim;
    for (uint32_t j = 0u; j < kSelRank; ++j) {
        const float *__restrict__ wp = sel_hidden_proj_.data() + size_t(j) * kDim;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
        for (uint32_t k = 0u; k < kDim; ++k) {
            const float w = wp[k];
            a0 += h0[k] * w; a1 += h1[k] * w; a2 += h2[k] * w;
            a3 += h3[k] * w; a4 += h4[k] * w; a5 += h5[k] * w;
        }
        proj_h[0][j] = a0; proj_h[1][j] = a1; proj_h[2][j] = a2;
        proj_h[3][j] = a3; proj_h[4][j] = a4; proj_h[5][j] = a5;
    }

    auto run_sel3 = [&](uint32_t pred, uint32_t base_ui, uint32_t out_d[3]) {
        float pred_vec[kSelRank];
        for (uint32_t i = 0u; i < 3u; ++i) {
            const uint32_t ui = base_ui + i;
            const uint16_t *pcb = sel_pred_cb_.data() + size_t(pred) * kSelRank;
            for (uint32_t j = 0u; j < kSelRank; ++j) pred_vec[j] = nc::bf16_to_fp32(pcb[j]) * proj_h[ui][j];
            uint32_t best_id = gtop[ui][0].id;
            float best_sc = -1e30f;
            for (uint32_t k = 0u; k < Q4_DF_TOP_K; ++k) {
                const uint32_t cid = gtop[ui][k].id;
                const uint16_t *scb = sel_succ_cb_.data() + size_t(cid) * kSelRank;
                float dot = 0.0f;
                for (uint32_t j = 0u; j < kSelRank; ++j) dot += pred_vec[j] * nc::bf16_to_fp32(scb[j]);
                const float sc = gtop[ui][k].val + dot;
                if (sc > best_sc) { best_sc = sc; best_id = cid; }
            }
            pred = best_id;
            out_d[i] = best_id;
        }
    };
    run_sel3(anchor0, 0u, out0);
    run_sel3(anchor1, 3u, out1);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4Runtime::dflash_spec_step(uint32_t slot_id, uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                                    uint32_t out_accepted[8], uint32_t *out_n_accepted, DFlashStepStats *out_stats,
                                    uint32_t max_k) {
    if (!has_dflash()) throw std::runtime_error("DFlash-2 not loaded");
    max_k = std::max<uint32_t>(1u, std::min<uint32_t>(7u, max_k));
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Draft up to 7 candidate tokens: try 0-ms Prompt-Copy N-Gram drafter first, fall back to DFlash-2!
    uint32_t drafts[7]{};
    float draft_probs[7]{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    double draft_ms = 0.0;
    const bool allow_copy = !(std::getenv("Q4_NO_COPY_DRAFT") && std::getenv("Q4_NO_COPY_DRAFT")[0] == '1');
    const bool copy_hit = allow_copy && copy_drafters_[slot_id].propose(anchor_id, drafts, 7u);
    if (!copy_hit) {
        draft_ms = dflash_propose_7(anchor_id, anchor_pos, ctx_len, drafts, slot_id, draft_probs);
    }

    // Cost-aware margin/probability draft pruning (RapidTT draft_tree.py style):
    // Prune low-survival tail drafts so M = 1 + k_use avoids paying ~2 ms/row of extra MoE expert reads!
    uint32_t k_use = copy_hit ? 7u : max_k;
    if (!copy_hit) {
        float prune_th = 0.25f;
        if (const char *pe = std::getenv("Q4_PRUNE_THRESH")) {
            prune_th = std::strtof(pe, nullptr);
        }
        if (prune_th > 0.0f) {
            float surv = 1.0f;
            k_use = 0u;
            for (uint32_t k = 0u; k < max_k; ++k) {
                surv *= draft_probs[k];
                if (surv >= prune_th) {
                    k_use = k + 1u;
                } else {
                    break;
                }
            }
        }
    }
    const uint32_t M_ver = 1u + k_use; // 1..8

    // 2. Prepare M_ver causal verify inputs [anchor_id, drafts[0..k_use-1]] & save per-step host PLE history!
    const auto tv0 = std::chrono::steady_clock::now();
    uint32_t toks[8] = {anchor_id, drafts[0], drafts[1], drafts[2], drafts[3], drafts[4], drafts[5], drafts[6]};
    uint32_t pos[8];
    for (uint32_t r = 0u; r < M_ver; ++r) pos[r] = anchor_pos + r;

    std::vector<float> emb_f32(size_t(M_ver) * kDim);
    std::vector<float> ple_f32(size_t(M_ver) * kDim, 0.0f);
    std::array<uint32_t, 2> ple_after[8];
    auto h = ple_hist_[slot_id];
    for (uint32_t r = 0u; r < M_ver; ++r) {
        const uint32_t tid = toks[r];
        const uint16_t *src = emb_bf16_ + size_t(tid) * kDim;
        float *dst = emb_f32.data() + size_t(r) * kDim;
        for (uint32_t d = 0u; d < kDim; ++d) dst[d] = nc::bf16_to_fp32(src[d]);
        if (ple_.ready()) {
            ple_.lookup_token(h[0], h[1], tid, ple_f32.data() + size_t(r) * kDim);
            h[0] = h[1];
            h[1] = tid;
            ple_after[r] = h;
        }
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_X_IN, emb_f32.data(), emb_f32.size() * sizeof(float));
    if (ple_.ready()) {
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_PLE_IN, ple_f32.data(), ple_f32.size() * sizeof(float));
    }

    Q4DecCmd cmd{};
    cmd.cmd = Q4_CMD_DECODE_STEP;
    cmd.num_rows = M_ver;
    cmd.pt_stride_u16 = 2048u;
    cmd.flags = 8u | ((M_ver > 1u) ? 16u : 0u); // capture 5 target taps + causal verify rollback when M_ver > 1!
    for (uint32_t r = 0u; r < M_ver; ++r) {
        cmd.slot_id[r] = slot_id;
        cmd.pos[r] = pos[r];
        cmd.seq_len[r] = pos[r] + 1u;
        const double p = double(pos[r]);
        for (uint32_t d = 0u; d < 32u; ++d) {
            const double ang = p * double(inv_freq_[d]);
            cmd.rope_cos[r][d] = float(std::cos(ang));
            cmd.rope_sin[r][d] = float(std::sin(ang));
        }
    }
    launch_cmd_and_wait(cmd, 30.0);

    Q4DecCmd res{};
    sess_.read_root_l1(0u, Q4_CMD_ADDR + uint32_t(offsetof(Q4DecCmd, argmax_id)),
                       (uint8_t *)&res + offsetof(Q4DecCmd, argmax_id),
                       sizeof(Q4DecCmd) - offsetof(Q4DecCmd, argmax_id));
    const double verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

    // 3. Exact lossless greedy verification (bit-identical to plain M=1!)
    uint32_t n_acc = 1u;
    out_accepted[0] = res.argmax_id[0];
    for (uint32_t k = 0u; k < k_use; ++k) {
        if (res.argmax_id[k] == drafts[k]) {
            out_accepted[n_acc++] = res.argmax_id[k + 1u];
        } else {
            break;
        }
    }
    if (ple_.ready()) ple_hist_[slot_id] = ple_after[n_acc - 1u];
    // Feed committed tokens [anchor_id, drafts[0..n_acc-2]] into PromptCopyDrafter (exact accepted prefix!)
    copy_drafters_[slot_id].add(toks, n_acc);

    // 4. Commit rollback snapshot (n_acc - 1) -> active slot_id (only needed when M_ver > 1!)
    double commit_ms = 0.0;
    if (M_ver > 1u) {
        const auto tc0 = std::chrono::steady_clock::now();
        Q4DecCmd ccmd{};
        ccmd.cmd = Q4_CMD_COMMIT_VERIFY;
        ccmd.slot_id[0] = slot_id;
        ccmd.reset_slot_id = n_acc - 1u;
        launch_cmd_and_wait(ccmd, 5.0);
        commit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    }

    // 5. Append n_acc accepted context taps into DFlash-2 sliding KV ring!
    const double append_ms = dflash_append_ctx(n_acc, pos, slot_id);

    if (out_n_accepted) *out_n_accepted = n_acc;
    if (out_stats) {
        constexpr double kCycToMs = 1.0 / 1350000.0;
        out_stats->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out_stats->draft_ms = draft_ms;
        out_stats->verify_ms = verify_ms;
        out_stats->commit_ms = commit_ms;
        out_stats->append_ms = append_ms;
        out_stats->n_accepted = n_acc;
        out_stats->verify_detail.wall_ms = verify_ms;
        out_stats->verify_detail.dev_ms = double(res.dev_cycles) * kCycToMs;
        out_stats->verify_detail.hc_ms = double(res.stage_cycles[0]) * kCycToMs;
        out_stats->verify_detail.ple_ms = double(res.stage_cycles[1]) * kCycToMs;
        out_stats->verify_detail.gdn_ms = double(res.stage_cycles[2]) * kCycToMs;
        out_stats->verify_detail.fa_ms = double(res.stage_cycles[3]) * kCycToMs;
        out_stats->verify_detail.moe_gu_ms = double(res.stage_cycles[4]) * kCycToMs;
        out_stats->verify_detail.moe_dn_ms = double(res.stage_cycles[5]) * kCycToMs;
        out_stats->verify_detail.lmh_ms = double(res.stage_cycles[6]) * kCycToMs;
        out_stats->verify_detail.misc_ms = double(res.stage_cycles[7]) * kCycToMs;
        for (int si = 0; si < 16; ++si) out_stats->verify_detail.sub_ms[si] = double(res.sub_cycles[si]) * kCycToMs;
    }
}

void Qwen4Runtime::dflash_spec_step_batch(uint32_t B, const uint32_t *slot_ids, const uint32_t *anchor_ids,
                                          const uint32_t *anchor_pos, const uint32_t *ctx_lens, uint32_t k_draft,
                                          uint32_t *out_emitted_flat, uint32_t *out_n_emitted,
                                          DFlashStepStats *out_stats) {
    if (!has_dflash()) throw std::runtime_error("DFlash-2 not loaded");
    if (B == 0u || B > Q4_MAX_M) throw std::runtime_error("dflash_spec_step_batch B out of [1..8]");
    if (k_draft == 0u || k_draft > 7u) throw std::runtime_error("dflash_spec_step_batch k_draft out of [1..7]");
    const uint32_t L = k_draft + 1u;
    const uint32_t M = B * L;
    if (M > Q4_MAX_M32) throw std::runtime_error("dflash_spec_step_batch B*(k_draft+1) > 32");
    if (B == 1u) {
        dflash_spec_step(slot_ids[0], anchor_ids[0], anchor_pos[0], ctx_lens[0],
                         out_emitted_flat, out_n_emitted, out_stats, k_draft);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Draft candidate tokens for each slot in batch (pair 2 slots x 4 rows into ONE DFlash call when k_draft <= 3!)
    uint32_t drafts[Q4_MAX_M][7]{};
    double draft_ms = 0.0;
    if (k_draft <= 3u && B >= 2u) {
        uint32_t b = 0u;
        for (; b + 1u < B; b += 2u) {
            draft_ms += dflash_propose_pair_3(slot_ids[b], anchor_ids[b], anchor_pos[b], ctx_lens[b], drafts[b],
                                              slot_ids[b + 1u], anchor_ids[b + 1u], anchor_pos[b + 1u], ctx_lens[b + 1u],
                                              drafts[b + 1u]);
        }
        if (b < B) {
            draft_ms += dflash_propose_7(anchor_ids[b], anchor_pos[b], ctx_lens[b], drafts[b], slot_ids[b]);
        }
    } else {
        for (uint32_t b = 0u; b < B; ++b) {
            draft_ms += dflash_propose_7(anchor_ids[b], anchor_pos[b], ctx_lens[b], drafts[b], slot_ids[b]);
        }
    }

    // 2. Pack M = B * L verify rows into Q4_DSCR_X_IN, Q4_DSCR_PLE_IN, and Q4_DSCR_B32_DESC
    const auto tv0 = std::chrono::steady_clock::now();
    std::vector<float> emb_f32(size_t(M) * kDim);
    std::vector<float> ple_f32(size_t(M) * kDim, 0.0f);
    std::array<uint32_t, 2> ple_after[Q4_MAX_M][8];
    Q4B32Desc desc{};
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t sl = slot_ids[b];
        auto h = ple_hist_[sl];
        for (uint32_t j = 0u; j < L; ++j) {
            const uint32_t r = b * L + j;
            const uint32_t tid = (j == 0u) ? anchor_ids[b] : drafts[b][j - 1u];
            const uint32_t p = anchor_pos[b] + j;
            desc.slot_id[r] = sl;
            desc.pos[r] = p;
            desc.seq_len[r] = p + 1u;
            const double pd = double(p);
            for (uint32_t d = 0u; d < 32u; ++d) {
                const double ang = pd * double(inv_freq_[d]);
                desc.rope_cos[r][d] = float(std::cos(ang));
                desc.rope_sin[r][d] = float(std::sin(ang));
            }
            const uint16_t *src = emb_bf16_ + size_t(tid) * kDim;
            float *dst = emb_f32.data() + size_t(r) * kDim;
            for (uint32_t d = 0u; d < kDim; ++d) dst[d] = nc::bf16_to_fp32(src[d]);
            if (ple_.ready()) {
                ple_.lookup_token(h[0], h[1], tid, ple_f32.data() + size_t(r) * kDim);
                h[0] = h[1];
                h[1] = tid;
                ple_after[b][j] = h;
            }
        }
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_X_IN, emb_f32.data(), emb_f32.size() * sizeof(float));
    if (ple_.ready()) {
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_PLE_IN, ple_f32.data(), ple_f32.size() * sizeof(float));
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_B32_DESC, &desc, sizeof(desc));

    // 3. ONE shared M-row target verify forward pass (captures 5 target taps + per-row rollback snapshots!)
    Q4DecCmd cmd{};
    cmd.cmd = Q4_CMD_DECODE_STEP_B32;
    cmd.num_rows = M;
    cmd.pt_stride_u16 = 2048u;
    cmd.flags = 8u | 16u;
    launch_cmd_and_wait(cmd, 30.0);

    uint32_t argmax_ids[Q4_MAX_M32]{};
    sess_.read_dram(0u, 0u, scratch_dram_addr_ + Q4_DSCR_B32_DESC + uint32_t(offsetof(Q4B32Desc, argmax_id)),
                    argmax_ids, sizeof(argmax_ids));
    Q4DecCmd res{};
    sess_.read_root_l1(0u, Q4_CMD_ADDR + uint32_t(offsetof(Q4DecCmd, argmax_id)),
                       (uint8_t *)&res + offsetof(Q4DecCmd, argmax_id),
                       sizeof(Q4DecCmd) - offsetof(Q4DecCmd, argmax_id));
    const double verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

    // 4. Exact lossless greedy verification per slot
    uint32_t acc_rows[Q4_MAX_M]{};
    uint32_t total_acc = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t *out_b = out_emitted_flat + size_t(b) * 8u;
        uint32_t n_acc = 1u;
        out_b[0] = argmax_ids[b * L + 0u];
        for (uint32_t k = 0u; k < k_draft; ++k) {
            if (argmax_ids[b * L + k] == drafts[b][k]) {
                out_b[n_acc++] = argmax_ids[b * L + k + 1u];
            } else {
                break;
            }
        }
        out_n_emitted[b] = n_acc;
        acc_rows[b] = b * L + (n_acc - 1u);
        total_acc += n_acc;
        if (ple_.ready()) ple_hist_[slot_ids[b]] = ple_after[b][n_acc - 1u];
    }

    // 5. Commit all B rollback snapshots in ONE device command!
    const auto tc0 = std::chrono::steady_clock::now();
    {
        Q4DecCmd ccmd{};
        ccmd.cmd = Q4_CMD_COMMIT_VERIFY;
        ccmd.num_rows = B;
        ccmd.reset_slot_id = acc_rows[0];
        for (uint32_t b = 0u; b < B; ++b) {
            ccmd.slot_id[b] = slot_ids[b];
            ccmd.pos[b] = acc_rows[b];
        }
        launch_cmd_and_wait(ccmd, 5.0);
    }
    const double commit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

    // 6. Append accepted context taps per slot directly from Q4_DSCR_B32_TAPS (zero host copy!)
    double append_ms = 0.0;
    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t pos_b[8]{};
        for (uint32_t j = 0u; j < out_n_emitted[b]; ++j) pos_b[j] = anchor_pos[b] + j;
        append_ms += dflash_append_ctx(out_n_emitted[b], pos_b, slot_ids[b], b * L);
    }

    if (out_stats) {
        constexpr double kCycToMs = 1.0 / 1350000.0;
        out_stats->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out_stats->draft_ms = draft_ms;
        out_stats->verify_ms = verify_ms;
        out_stats->commit_ms = commit_ms;
        out_stats->append_ms = append_ms;
        out_stats->n_accepted = total_acc;
        out_stats->verify_detail.wall_ms = verify_ms;
        out_stats->verify_detail.dev_ms = double(res.dev_cycles) * kCycToMs;
        out_stats->verify_detail.hc_ms = double(res.stage_cycles[0]) * kCycToMs;
        out_stats->verify_detail.ple_ms = double(res.stage_cycles[1]) * kCycToMs;
        out_stats->verify_detail.gdn_ms = double(res.stage_cycles[2]) * kCycToMs;
        out_stats->verify_detail.fa_ms = double(res.stage_cycles[3]) * kCycToMs;
        out_stats->verify_detail.moe_gu_ms = double(res.stage_cycles[4]) * kCycToMs;
        out_stats->verify_detail.moe_dn_ms = double(res.stage_cycles[5]) * kCycToMs;
        out_stats->verify_detail.lmh_ms = double(res.stage_cycles[6]) * kCycToMs;
        out_stats->verify_detail.misc_ms = double(res.stage_cycles[7]) * kCycToMs;
        for (int si = 0; si < 16; ++si) out_stats->verify_detail.sub_ms[si] = double(res.sub_cycles[si]) * kCycToMs;
    }
}

} // namespace q4
