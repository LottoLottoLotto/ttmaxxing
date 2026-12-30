// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage 3 Speculative Decoding Engine (MistralLarge5MTP, B=1..8, R=1..4),
// Real-Weight PyTorch Golden & Hard Law #6 Verification (`nc-verify-mtp`),
// and SPEED-Bench / Physics-Floor Benchmark CLI (`nc-spec-bench`).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "nc_fw_common.h"
#include "nc_runtime.h"
#include "nc_sampler.h"
#include "../third_party/yyjson/yyjson.h"

namespace nc {
namespace {

// ----------------------------------------------------------------------------
// Lightweight uncompressed NPZ loader (matches tools/nc_reference.py np.savez)
// ----------------------------------------------------------------------------
struct SpecNpyArray {
    std::string dtype;
    std::vector<size_t> shape;
    std::vector<uint8_t> data;

    size_t numel() const {
        size_t n = 1u;
        for (size_t d : shape) {
            n *= d;
        }
        return n;
    }
    const float *as_f32() const {
        return reinterpret_cast<const float *>(data.data());
    }
    const int32_t *as_i32() const {
        return reinterpret_cast<const int32_t *>(data.data());
    }
};

static SpecNpyArray parse_npy(const uint8_t *buf, size_t len) {
    if (len < 10u || std::memcmp(buf, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("Invalid NPY magic");
    }
    const uint8_t maj = buf[6];
    size_t hdr_len = 0u;
    size_t hdr_off = 0u;
    if (maj == 1u) {
        hdr_len = uint16_t(buf[8]) | (uint16_t(buf[9]) << 8);
        hdr_off = 10u;
    } else {
        hdr_len = uint32_t(buf[8]) | (uint32_t(buf[9]) << 8) | (uint32_t(buf[10]) << 16) | (uint32_t(buf[11]) << 24);
        hdr_off = 12u;
    }
    const std::string hdr(reinterpret_cast<const char *>(buf + hdr_off), hdr_len);
    SpecNpyArray out;
    {
        const size_t p = hdr.find("'descr'");
        const size_t q1 = hdr.find('\'', p + 7u);
        const size_t q2 = hdr.find('\'', q1 + 1u);
        out.dtype = hdr.substr(q1 + 1u, q2 - q1 - 1u);
    }
    {
        const size_t p = hdr.find("'shape'");
        const size_t lp = hdr.find('(', p);
        const size_t rp = hdr.find(')', lp);
        const std::string sh = hdr.substr(lp + 1u, rp - lp - 1u);
        size_t pos = 0u;
        while (pos < sh.size()) {
            while (pos < sh.size() && (sh[pos] == ' ' || sh[pos] == ',')) {
                ++pos;
            }
            size_t end = pos;
            while (end < sh.size() && sh[end] >= '0' && sh[end] <= '9') {
                ++end;
            }
            if (end > pos) {
                out.shape.push_back(std::stoull(sh.substr(pos, end - pos)));
            }
            pos = end;
        }
    }
    const size_t dat_off = hdr_off + hdr_len;
    out.data.assign(buf + dat_off, buf + len);
    return out;
}

static std::unordered_map<std::string, SpecNpyArray> load_spec_npz(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("Failed to open NPZ: " + path);
    }
    const size_t fsz = size_t(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> bytes(fsz);
    f.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(fsz));

    auto rd16 = [&](size_t o) -> uint16_t { return uint16_t(bytes[o]) | (uint16_t(bytes[o + 1]) << 8); };
    auto rd32 = [&](size_t o) -> uint32_t {
        return uint32_t(bytes[o]) | (uint32_t(bytes[o + 1]) << 8) | (uint32_t(bytes[o + 2]) << 16) |
               (uint32_t(bytes[o + 3]) << 24);
    };

    size_t eocd = fsz - 22u;
    while (eocd > 0u && rd32(eocd) != 0x06054B50u) {
        --eocd;
    }
    if (rd32(eocd) != 0x06054B50u) {
        throw std::runtime_error("Invalid NPZ EOCD: " + path);
    }
    const uint16_t num_entries = rd16(eocd + 10u);
    const uint32_t cd_off = rd32(eocd + 16u);
    std::unordered_map<std::string, SpecNpyArray> out;
    size_t off = cd_off;
    for (uint16_t i = 0u; i < num_entries; ++i) {
        const uint32_t comp_sz = rd32(off + 20u);
        const uint16_t name_len = rd16(off + 28u);
        const uint16_t extra_len = rd16(off + 30u);
        const uint16_t comm_len = rd16(off + 32u);
        const uint32_t loc_off = rd32(off + 42u);
        std::string name(reinterpret_cast<const char *>(bytes.data() + off + 46u), name_len);
        off += 46u + name_len + extra_len + comm_len;
        const uint16_t loc_name_len = rd16(loc_off + 26u);
        const uint16_t loc_extra_len = rd16(loc_off + 28u);
        const size_t dat_off = size_t(loc_off) + 30u + loc_name_len + loc_extra_len;
        if (name.size() > 4u && name.substr(name.size() - 4u) == ".npy") {
            name.resize(name.size() - 4u);
        }
        out[name] = parse_npy(bytes.data() + dat_off, comp_sz);
    }
    return out;
}

static double vec_cosine(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return (den > 0.0) ? (dot / den) : 0.0;
}

static double vec_rel_rms(const float *a, const float *b, size_t n) {
    double se = 0.0, sr = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double d = double(a[i]) - double(b[i]);
        se += d * d;
        sr += double(b[i]) * double(b[i]);
    }
    return (sr > 0.0) ? std::sqrt(se / sr) : std::sqrt(se);
}

static uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

static uint32_t argmax_f32(const float *x, size_t n) {
    uint32_t best_i = 0u;
    float best_v = x[0];
    for (size_t i = 1u; i < n; ++i) {
        if (x[i] > best_v) {
            best_v = x[i];
            best_i = uint32_t(i);
        }
    }
    return best_i;
}

// Compare sampled logits (4,096 indices from golden) against full 262K device logits
static double sampled_cosine(const int32_t *idx, const float *ref_val, const float *dev_full, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double a = double(dev_full[uint32_t(idx[i])]);
        const double b = double(ref_val[i]);
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return (den > 0.0) ? (dot / den) : 0.0;
}

// ----------------------------------------------------------------------------
// Production Multi-User Speculative Decoding Engine (B=1..8, R=1..4)
// ----------------------------------------------------------------------------
struct NcSpecUserState {
    uint32_t slot = 0u;
    uint32_t pos = 0u;          // next target verify pos (pos of cur_tok)
    uint32_t cur_tok = 0u;      // last accepted token (fed at target pos)
    uint32_t mtp_pos = 0u;      // next uncommitted MTP KV pos
    uint32_t gdp_ring_idx = 0u; // 0..4 => physical slot = gdp_ring_idx * 8 + slot
    std::vector<uint32_t> prev_emitted;
    std::vector<uint8_t> prev_h_rows;
    std::vector<uint32_t> generated;
    NcRng rng{42u};
    bool done = false;
    uint32_t rounds = 0u;
    uint32_t emitted = 0u;
    std::string stop_reason;

    uint32_t gdp_phys_slot() const {
        return gdp_ring_idx * NC_MAX_BATCH + slot;
    }
};

struct NcSpecRoundMetrics {
    uint64_t rounds = 0u;
    uint64_t total_emitted = 0u;
    uint64_t pos_accepted[3]{};
    uint64_t pos_attempts[3]{};
    double draft_host_us = 0.0;
    double draft_step_host_us[3]{};
    double draft_dev_us = 0.0;
    double draft_stage_us[4]{}; // [mixer, ffn, lm_head, norm]
    double draft_step_prof_us[3][NC_PROF_SLOTS]{};
    double verify_host_us = 0.0;
    double verify_dev_us = 0.0;
    double verify_stage_us[4]{}; // [mixer, ffn, lm_head, norm]
    double verify_eth_us = 0.0;
    double verify_prof_us[NC_PROF_SLOTS]{};
    double commit_host_us = 0.0;
    double commit_dev_us = 0.0;
    double total_wall_us = 0.0;
    NcSamplerStats draft_sampler_stats{};
    NcSamplerStats target_sampler_stats{};
};

class NcSpecEngine {
  public:
    NcSpecEngine(NcRuntime &rt, uint32_t B, uint32_t R, const NcSamplingParams &sp, bool use_draft_bfp4 = false,
                 bool top64_only_when_exact = false)
        : rt_(rt), B_(B), R_(R), sp_(sp), use_draft_bfp4_(use_draft_bfp4), top64_only_opt_(top64_only_when_exact) {
        if (B_ == 0u || B_ > NC_MAX_BATCH || R_ == 0u || R_ > 4u) {
            throw std::runtime_error("NcSpecEngine: invalid B or R");
        }
        rt_.configure_page_table_for_batch(B_);
        users_.resize(B_);
        for (uint32_t u = 0u; u < B_; ++u) {
            users_[u].slot = u;
            users_[u].rng = NcRng(sp_.seed + uint64_t(u) * 1000003ull);
        }
    }

    // Prefill user `u` from scratch (populates target GDP/DSA KV + MTP KV layer 8 + h_{P-1}) and sample first token!
    void init_user_prefill(uint32_t u, const std::vector<uint32_t> &prompt_ids) {
        if (u >= B_ || prompt_ids.empty()) {
            throw std::runtime_error("init_user_prefill: invalid user or empty prompt");
        }
        rt_.reset_slot(u);
        std::vector<float> logits;
        rt_.prefill_prompt_with_mtp(prompt_ids, 0u, u, NC_PF_MAX_CHUNK, true, &logits);
        const NcSparseDist p0 = build_dist_from_full_logits(logits.data(), uint32_t(logits.size()), sp_);
        const uint32_t first_tok = sp_.is_greedy() ? p0.argmax_id() : p0.sample(users_[u].rng);

        auto &st = users_[u];
        st.pos = uint32_t(prompt_ids.size());
        st.cur_tok = first_tok;
        st.mtp_pos = uint32_t(prompt_ids.size() - 1u);
        st.gdp_ring_idx = 0u;
        st.prev_emitted = {first_tok};
        st.prev_h_rows = {uint8_t(u)};
        st.generated = {first_tok};
        st.done = false;
        st.rounds = 0u;
        st.emitted = 1u;
        st.stop_reason.clear();
    }

    // Build a realistic 128K B=1 context (>= 131,072 real tokens across 512+ distinct non-zero BFP8 KV+Indexer pages)
    // by prefilling distinct <=32K real prompts into slots 1..K and prompt[0] into slot 0, then prepending their pages.
    void init_user0_stitched_128k(const std::vector<std::vector<uint32_t>> &prompts, uint32_t target_ctx = 131072u) {
        if (B_ != 1u || prompts.empty()) {
            throw std::runtime_error("init_user0_stitched_128k: requires B=1 and non-empty prompts");
        }
        const uint32_t tail_len = uint32_t(prompts[0].size());
        uint32_t rem_pages = (target_ctx > tail_len) ? ((target_ctx - tail_len + NC_DSA_PAGE_TOKS - 1u) / NC_DSA_PAGE_TOKS)
                                                     : 0u;
        std::vector<std::vector<uint32_t>> extra_toks;
        std::vector<uint32_t> extra_pages;
        for (size_t idx = 1u; rem_pages > 0u && extra_pages.size() < (NC_MAX_BATCH - 1u); ++idx) {
            const auto &src = prompts[idx % prompts.size()];
            // prefill_prompt_with_mtp prefills (n - 1) tokens into MTP KV layer 8, so slice
            // take_pages * NC_DSA_PAGE_TOKS + 1 tokens to flush all take_pages full MTP pages cleanly!
            const uint32_t avail_pages = (src.size() > 1u) ? uint32_t((src.size() - 1u) / NC_DSA_PAGE_TOKS) : 0u;
            if (avail_pages == 0u) {
                throw std::runtime_error("init_user0_stitched_128k: prompt too short for 1 page + 1 MTP token");
            }
            const uint32_t take_pages = std::min(avail_pages, rem_pages);
            extra_pages.push_back(take_pages);
            extra_toks.emplace_back(src.begin(), src.begin() + size_t(take_pages) * NC_DSA_PAGE_TOKS + 1u);
            rem_pages -= take_pages;
        }
        const uint32_t n_slots = uint32_t(1u + extra_pages.size());
        rt_.configure_page_table_for_batch(n_slots);
        const uint32_t pps = rt_.active_pages_per_slot();
        for (size_t i = 0u; i < extra_pages.size(); ++i) {
            if (extra_pages[i] >= pps && pps > 1u) {
                extra_pages[i] = pps - 1u;
                extra_toks[i].resize(size_t(extra_pages[i]) * NC_DSA_PAGE_TOKS + 1u);
            }
        }
        for (size_t i = 0u; i < extra_toks.size(); ++i) {
            const uint32_t slot = uint32_t(i + 1u);
            rt_.reset_slot(slot);
            rt_.prefill_prompt_with_mtp(extra_toks[i], 0u, slot, NC_PF_MAX_CHUNK, false, nullptr);
        }
        init_user_prefill(0u, prompts[0]);
        const uint32_t prepended_toks = rt_.stitch_slot0_prepend_pages(extra_pages);
        users_[0].pos += prepended_toks;
        users_[0].mtp_pos += prepended_toks;
        std::printf("[nc-spec-bench] Stitched 128K B=1 real KV: %u prepended real tokens (%zu distinct slots) + %u tail "
                    "= %u total tokens!\n",
                    prepended_toks, extra_pages.size(), tail_len, users_[0].pos);
    }

    // Collision-free continuous-batching slot refill: preserves any active peer user's mtp_hidden[u] row!
    void refill_user_prefill(uint32_t u, const std::vector<uint32_t> &prompt_ids, uint64_t rng_seed, uint32_t eos_tok,
                             uint32_t max_tokens) {
        if (u >= B_ || prompt_ids.empty()) {
            throw std::runtime_error("refill_user_prefill: invalid user or empty prompt");
        }
        bool need_reloc = false;
        bool used_rows[NC_MAX_M]{};
        for (uint32_t v = 0u; v < B_; ++v) {
            if (v == u || users_[v].done) {
                continue;
            }
            for (uint8_t r : users_[v].prev_h_rows) {
                if (r < NC_MAX_M) {
                    used_rows[r] = true;
                }
                if (r == uint8_t(u)) {
                    need_reloc = true;
                }
            }
        }
        std::vector<uint16_t> saved_bf16;
        if (need_reloc) {
            std::vector<float> saved_f32;
            rt_.read_mtp_hidden(u, saved_f32);
            saved_bf16.resize(saved_f32.size());
            for (size_t i = 0u; i < saved_f32.size(); ++i) {
                uint32_t bits = 0u;
                std::memcpy(&bits, &saved_f32[i], sizeof(uint32_t));
                saved_bf16[i] = uint16_t(bits >> 16);
            }
        }

        users_[u].rng = NcRng(rng_seed);
        init_user_prefill(u, prompt_ids);
        used_rows[u] = true;

        if (need_reloc) {
            uint32_t free_r = NC_MAX_M;
            for (uint32_t r = 0u; r < NC_MAX_M; ++r) {
                if (!used_rows[r]) {
                    free_r = r;
                    break;
                }
            }
            if (free_r >= NC_MAX_M) {
                throw std::runtime_error("refill_user_prefill: no free mtp_hidden relocation row");
            }
            rt_.write_mtp_hidden(free_r, saved_bf16);
            for (uint32_t v = 0u; v < B_; ++v) {
                if (v == u || users_[v].done) {
                    continue;
                }
                for (uint8_t &r : users_[v].prev_h_rows) {
                    if (r == uint8_t(u)) {
                        r = uint8_t(free_r);
                    }
                }
            }
        }

        auto &st = users_[u];
        if (st.cur_tok == eos_tok) {
            st.done = true;
            st.stop_reason = "eos";
        } else if (max_tokens > 0u && st.generated.size() >= max_tokens) {
            st.done = true;
            st.stop_reason = "length";
        } else if (st.pos + R_ > rt_.active_pages_per_slot() * NC_DSA_PAGE_TOKS) {
            st.done = true;
            st.stop_reason = "ctx_limit";
        }
    }

    // Initialize user `u` from a warm prefix-cache snapshot (restores all 32 GDP + all 9 DSA incl. MTP + h_{P-1})!
    void init_user_from_snap(uint32_t u, const NcPrefixCacheSnap &snap, uint32_t first_tok) {
        rt_.reset_slot(u);
        rt_.restore_prefix_state(u, u, snap);
        auto &st = users_[u];
        st.pos = snap.prompt_len;
        st.cur_tok = first_tok;
        st.mtp_pos = snap.prompt_len - 1u;
        st.gdp_ring_idx = 0u;
        st.prev_emitted = {first_tok};
        st.prev_h_rows = {uint8_t(u)};
        st.generated = {first_tok};
        st.done = false;
        st.rounds = 0u;
        st.emitted = 1u;
        st.stop_reason.clear();
    }

    // Execute one full decode round (R=1 non-spec OR R=2..4 sequential MTP + verify + rollback + commit).
    // Automatically skips users with `done == true` when `skip_done == true` (continuous-batching tail drain).
    void step_round(NcSpecRoundMetrics &met, uint32_t eos_tok = 0xFFFFFFFFu, uint32_t max_tokens = 0u,
                    bool skip_done = false) {
        const auto tw0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> active_u;
        active_u.reserve(B_);
        for (uint32_t u = 0u; u < B_; ++u) {
            if (!skip_done || !users_[u].done) {
                active_u.push_back(u);
            }
        }
        const uint32_t A = uint32_t(active_u.size());
        if (A == 0u) {
            return;
        }
        const uint32_t max_slot_ctx = rt_.active_pages_per_slot() * NC_DSA_PAGE_TOKS;
        const uint32_t K = R_ - 1u;
        // Always skip full-vocab DRAM logit writes when top64_only_opt_ is enabled: >99% of T=1.0 min_p=0.005 rows
        // resolve purely in Top-64, and the rare <1% high-entropy tail_fallback row triggers exact on-demand 1-row
        // NC_OP_LMH_ONLY (100% mathematically lossless!).
        const bool can_skip_dram_logits = top64_only_opt_;
        const uint32_t base_lmh_flag =
            can_skip_dram_logits ? (NC_LMH_FLAG_TOP64 | NC_LMH_FLAG_SKIP_DRAM_LOGITS) : NC_LMH_FLAG_TOP64;

        // --------------------------------------------------------------------
        // R = 1 (Non-speculative baseline)
        // --------------------------------------------------------------------
        if (K == 0u) {
            NcDecodeArgs da{};
            da.token_ids.resize(A);
            da.pos_ids.resize(A);
            da.slot_ids.resize(A);
            for (uint32_t ai = 0u; ai < A; ++ai) {
                const uint32_t u = active_u[ai];
                da.token_ids[ai] = users_[u].cur_tok;
                da.pos_ids[ai] = users_[u].pos;
                da.slot_ids[ai] = u;
                da.gdp_src_slot[u] = uint8_t(users_[u].gdp_phys_slot() + 1u);
            }
            da.commit = true;
            da.run_lm_head = true;
            da.lmh_flags = base_lmh_flag;
            da.top64_hints = {{sp_.temperature, sp_.top_k, sp_.top_p, sp_.min_p, true}};

            std::vector<NcTop64Row> t64;
            NcStepTiming tm{};
            rt_.decode_step(da, nullptr, nullptr, &tm, &t64);
            met.verify_host_us += tm.host_us;
            met.verify_dev_us += double(tm.device_cycles) / double(tm.aiclk_mhz);
            for (uint32_t si = 0u; si < 4u; ++si) {
                met.verify_stage_us[si] += double(tm.stage_cycles[si]) / double(tm.aiclk_mhz);
            }
            met.verify_eth_us += double(tm.eth_cycles) / double(tm.aiclk_mhz);
            for (uint32_t pi = 0u; pi < NC_PROF_SLOTS; ++pi) {
                met.verify_prof_us[pi] +=
                    (pi == 15u) ? double(tm.prof_cycles[pi]) : (double(tm.prof_cycles[pi]) / double(tm.aiclk_mhz));
            }
            for (uint32_t ai = 0u; ai < A; ++ai) {
                const uint32_t u = active_u[ai];
                const NcSparseDist p = build_dist_auto(
                    t64[ai], sp_,
                    [&](std::vector<float> &full) {
                        if (can_skip_dram_logits) {
                            rt_.compute_single_logit_row(false, ai, false, full);
                        } else {
                            rt_.read_single_logit_row(false, A, ai, full);
                        }
                    },
                    &met.target_sampler_stats);
                const uint32_t nt = sp_.is_greedy() ? p.argmax_id() : p.sample(users_[u].rng);
                auto &st = users_[u];
                st.pos += 1u;
                st.cur_tok = nt;
                st.generated.push_back(nt);
                st.rounds += 1u;
                st.emitted += 1u;
                if (nt == eos_tok) {
                    st.done = true;
                    st.stop_reason = "eos";
                } else if (max_tokens > 0u && st.generated.size() >= max_tokens) {
                    st.done = true;
                    st.stop_reason = "length";
                } else if (skip_done && st.pos + 1u > max_slot_ctx) {
                    st.done = true;
                    st.stop_reason = "ctx_limit";
                }
                met.rounds += 1u;
                met.total_emitted += 1u;
            }
            met.total_wall_us +=
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw0).count();
            return;
        }

        // --------------------------------------------------------------------
        // R = 2..4: Phase A — MTP Step 0 + Catchup (commits accepted target tokens into MTP KV!)
        // --------------------------------------------------------------------
        std::vector<std::vector<uint32_t>> draft_toks(A, std::vector<uint32_t>(K, 0u));
        std::vector<std::vector<NcSparseDist>> q_draft(A, std::vector<NcSparseDist>(K));
        std::vector<uint8_t> step0_last_row(A, 0u);
        const uint32_t draft_lmh_flag = base_lmh_flag | (use_draft_bfp4_ ? NC_LMH_FLAG_USE_DRAFT : 0u);

        {
            NcMtpStepArgs ma{};
            for (uint32_t ai = 0u; ai < A; ++ai) {
                const uint32_t u = active_u[ai];
                const auto &st = users_[u];
                for (size_t j = 0u; j < st.prev_emitted.size(); ++j) {
                    ma.token_ids.push_back(st.prev_emitted[j]);
                    ma.pos_ids.push_back(st.mtp_pos + uint32_t(j));
                    ma.slot_ids.push_back(u);
                    ma.h_src_row.push_back(st.prev_h_rows[j]);
                }
                step0_last_row[ai] = uint8_t(ma.token_ids.size() - 1u);
                ma.lmh_row_idx.push_back(step0_last_row[ai]);
            }
            ma.use_prev_hidden = false;
            ma.commit = true;
            ma.run_lm_head = true;
            ma.lmh_flags = draft_lmh_flag | ((K == 1u) ? NC_LMH_FLAG_SKIP_SAVE_H : 0u);
            ma.top64_hints = {{sp_.temperature, sp_.top_k, sp_.top_p, sp_.min_p, true}};

            std::vector<NcTop64Row> t64;
            NcStepTiming tm{};
            rt_.mtp_step(ma, &t64, nullptr, &tm);
            const double dev_us = double(tm.device_cycles) / double(tm.aiclk_mhz);
            met.draft_host_us += tm.host_us;
            met.draft_step_host_us[0] += tm.host_us;
            met.draft_dev_us += dev_us;
            for (int s = 0; s < 4; ++s) {
                met.draft_stage_us[s] += double(tm.stage_cycles[s]) / double(tm.aiclk_mhz);
            }
            for (uint32_t s = 0u; s < NC_PROF_SLOTS; ++s) {
                met.draft_step_prof_us[0][s] += double(tm.prof_cycles[s]) / double(tm.aiclk_mhz);
            }
            for (uint32_t ai = 0u; ai < A; ++ai) {
                const uint32_t u = active_u[ai];
                users_[u].mtp_pos += uint32_t(users_[u].prev_emitted.size());
                // Under Leviathan rejection sampling, ANY valid proposal q_draft preserves the exact
                // target distribution p_target identically! Using Top-64 directly avoids costly MTP
                // LMH_ONLY round-trips on high-entropy draft rows with zero target-distribution loss.
                ++met.draft_sampler_stats.total_rows;
                if (std::isfinite(t64[ai].val[0]) && t64[ai].val[0] > -1e29f) {
                    q_draft[ai][0] = build_dist_from_top64(t64[ai], sp_);
                } else {
                    q_draft[ai][0] = build_dist_auto(
                        t64[ai], sp_,
                        [&](std::vector<float> &full) {
                            if (can_skip_dram_logits) {
                                rt_.compute_single_logit_row(true, step0_last_row[ai], use_draft_bfp4_, full);
                            } else {
                                rt_.read_single_logit_row(true, A, ai, full);
                            }
                        },
                        &met.draft_sampler_stats);
                }
                draft_toks[ai][0] = sp_.is_greedy() ? q_draft[ai][0].argmax_id() : q_draft[ai][0].sample(users_[u].rng);
            }
        }

        // --------------------------------------------------------------------
        // Phase B — Sequential Speculative MTP Steps k = 1 .. K-1 (uncommitted!)
        // --------------------------------------------------------------------
        for (uint32_t k = 1u; k < K; ++k) {
            NcMtpStepArgs ma{};
            ma.token_ids.resize(A);
            ma.pos_ids.resize(A);
            ma.slot_ids.resize(A);
            ma.h_src_row.resize(A);
            for (uint32_t ai = 0u; ai < A; ++ai) {
                const uint32_t u = active_u[ai];
                ma.token_ids[ai] = draft_toks[ai][k - 1u];
                ma.pos_ids[ai] = users_[u].mtp_pos + (k - 1u);
                ma.slot_ids[ai] = u;
                ma.h_src_row[ai] = (k == 1u) ? step0_last_row[ai] : uint8_t(ai);
                ma.tok_base_pos[u] = users_[u].mtp_pos;
                ma.spec_init_stage[u] = (k == 1u) ? 1u : 0u;
            }
            ma.use_prev_hidden = true;
            ma.commit = false;
            ma.spec_verify_mode = true;
            ma.run_lm_head = true;
            ma.lmh_flags = draft_lmh_flag | ((k + 1u == K) ? NC_LMH_FLAG_SKIP_SAVE_H : 0u);
            ma.top64_hints = {{sp_.temperature, sp_.top_k, sp_.top_p, sp_.min_p, true}};

            std::vector<NcTop64Row> t64;
            NcStepTiming tm{};
            rt_.mtp_step(ma, &t64, nullptr, &tm);
            const double dev_us = double(tm.device_cycles) / double(tm.aiclk_mhz);
            met.draft_host_us += tm.host_us;
            met.draft_step_host_us[k] += tm.host_us;
            met.draft_dev_us += dev_us;
            for (int s = 0; s < 4; ++s) {
                met.draft_stage_us[s] += double(tm.stage_cycles[s]) / double(tm.aiclk_mhz);
            }
            for (uint32_t s = 0u; s < NC_PROF_SLOTS; ++s) {
                met.draft_step_prof_us[k][s] += double(tm.prof_cycles[s]) / double(tm.aiclk_mhz);
            }
            for (uint32_t ai = 0u; ai < A; ++ai) {
                const uint32_t u = active_u[ai];
                ++met.draft_sampler_stats.total_rows;
                if (std::isfinite(t64[ai].val[0]) && t64[ai].val[0] > -1e29f) {
                    q_draft[ai][k] = build_dist_from_top64(t64[ai], sp_);
                } else {
                    q_draft[ai][k] = build_dist_auto(
                        t64[ai], sp_,
                        [&](std::vector<float> &full) {
                            if (can_skip_dram_logits) {
                                rt_.compute_single_logit_row(true, ai, use_draft_bfp4_, full);
                            } else {
                                rt_.read_single_logit_row(true, A, ai, full);
                            }
                        },
                        &met.draft_sampler_stats);
                }
                draft_toks[ai][k] = sp_.is_greedy() ? q_draft[ai][k].argmax_id() : q_draft[ai][k].sample(users_[u].rng);
            }
        }

        // --------------------------------------------------------------------
        // Phase C — Parallel Target Verify (M = A * R, zero-copy GDP checkpoints + DSA 2-block staging!)
        // --------------------------------------------------------------------
        NcDecodeArgs va{};
        va.token_ids.reserve(A * R_);
        va.pos_ids.reserve(A * R_);
        va.slot_ids.reserve(A * R_);
        std::vector<std::array<uint8_t, 4>> verify_row(A);
        for (uint32_t ai = 0u; ai < A; ++ai) {
            const uint32_t u = active_u[ai];
            const auto &st = users_[u];
            va.tok_base_pos[u] = st.pos;
            va.spec_init_stage[u] = 1u;
            va.gdp_src_slot[u] = uint8_t(st.gdp_phys_slot() + 1u);
            for (uint32_t k = 0u; k < R_; ++k) {
                const uint32_t row = uint32_t(va.token_ids.size());
                verify_row[ai][k] = uint8_t(row);
                va.token_ids.push_back((k == 0u) ? st.cur_tok : draft_toks[ai][k - 1u]);
                va.pos_ids.push_back(st.pos + k);
                va.slot_ids.push_back(u);
                const uint32_t dst_ring = (st.gdp_ring_idx + 1u + k) % 5u;
                va.gdp_dst_slot[u][k] = uint8_t(dst_ring * NC_MAX_BATCH + u + 1u);
            }
        }
        va.commit = false;
        va.spec_verify_mode = true;
        va.gdp_defer_chk = true;
        va.run_lm_head = true;
        va.lmh_flags = base_lmh_flag;
        va.top64_hints = {{sp_.temperature, sp_.top_k, sp_.top_p, sp_.min_p, true}};

        std::vector<NcTop64Row> v_t64;
        NcStepTiming vtm{};
        rt_.decode_step(va, nullptr, nullptr, &vtm, &v_t64);
        met.verify_host_us += vtm.host_us;
        met.verify_dev_us += double(vtm.device_cycles) / double(vtm.aiclk_mhz);
        for (uint32_t si = 0u; si < 4u; ++si) {
            met.verify_stage_us[si] += double(vtm.stage_cycles[si]) / double(vtm.aiclk_mhz);
        }
        met.verify_eth_us += double(vtm.eth_cycles) / double(vtm.aiclk_mhz);
        for (uint32_t pi = 0u; pi < NC_PROF_SLOTS; ++pi) {
            met.verify_prof_us[pi] +=
                (pi == 15u) ? double(vtm.prof_cycles[pi]) : (double(vtm.prof_cycles[pi]) / double(vtm.aiclk_mhz));
        }

        // --------------------------------------------------------------------
        // Phase D — Lossless Leviathan Rejection Sampling + Zero-Copy GDP Rollback + DSA Commit!
        // --------------------------------------------------------------------
        NcCommitSpecArgs ca{};
        const uint32_t total_v_rows = A * R_;
        for (uint32_t ai = 0u; ai < A; ++ai) {
            const uint32_t u = active_u[ai];
            std::vector<NcSparseDist> p_target(R_);
            for (uint32_t k = 0u; k < R_; ++k) {
                const uint32_t row = verify_row[ai][k];
                p_target[k] = build_dist_auto(
                    v_t64[row], sp_,
                    [&](std::vector<float> &full) {
                        if (can_skip_dram_logits) {
                            rt_.compute_single_logit_row(false, row, false, full);
                        } else {
                            rt_.read_single_logit_row(false, total_v_rows, row, full);
                        }
                    },
                    &met.target_sampler_stats);
            }
            const NcLeviathanResult lr = leviathan_verify(draft_toks[ai], q_draft[ai], p_target, sp_, users_[u].rng);
            const uint32_t acc = lr.accepted;

            auto &st = users_[u];
            // Single-window deferred GDP rollback: full-accept is zero-copy; partial-accept replays (acc+1) tokens!
            const uint32_t src_gdp_phys = st.gdp_phys_slot();
            st.gdp_ring_idx = (st.gdp_ring_idx + 1u + acc) % 5u;

            // Schedule parallel 8-layer target DSA commit (+ exact GDP rollback replay iff acc+1 < R_)
            ca.user_mask |= (1u << u);
            ca.first_pos[u] = st.pos;
            ca.last_pos[u] = st.pos + acc;
            ca.gdp_k[u] = uint8_t(acc + 1u);
            ca.gdp_r[u] = uint8_t(R_);
            ca.gdp_src_slot[u] = uint8_t(src_gdp_phys + 1u);
            ca.gdp_dst_slot[u] = uint8_t(st.gdp_phys_slot() + 1u);

            // Advance user token & MTP catchup metadata
            st.pos += (acc + 1u);
            st.cur_tok = lr.final_tok;
            st.prev_emitted = lr.emitted;
            st.prev_h_rows.clear();
            for (uint32_t j = 0u; j <= acc; ++j) {
                st.prev_h_rows.push_back(verify_row[ai][j]);
            }
            st.rounds += 1u;
            uint32_t kept = 0u;
            for (uint32_t tk : lr.emitted) {
                st.generated.push_back(tk);
                ++kept;
                if (tk == eos_tok) {
                    st.done = true;
                    st.stop_reason = "eos";
                    break;
                }
                if (max_tokens > 0u && st.generated.size() >= max_tokens) {
                    st.done = true;
                    st.stop_reason = "length";
                    break;
                }
            }
            st.emitted += kept;
            if (skip_done && !st.done && st.pos + R_ > max_slot_ctx) {
                st.done = true;
                st.stop_reason = "ctx_limit";
            }
            met.rounds += 1u;
            met.total_emitted += (acc + 1u);
            for (uint32_t k = 0u; k < K; ++k) {
                met.pos_attempts[k] += 1u;
                if (acc > k) {
                    met.pos_accepted[k] += 1u;
                }
            }
        }

        NcStepTiming ctm{};
        rt_.commit_spec(ca, &ctm);
        met.commit_host_us += ctm.host_us;
        met.commit_dev_us += double(ctm.device_cycles) / double(ctm.aiclk_mhz);
        met.total_wall_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw0).count();
    }

    const NcSpecUserState &user(uint32_t u) const {
        return users_[u];
    }

  private:
    NcRuntime &rt_;
    uint32_t B_;
    uint32_t R_;
    NcSamplingParams sp_;
    bool use_draft_bfp4_;
    bool top64_only_opt_;
    std::vector<NcSpecUserState> users_;
};

// ----------------------------------------------------------------------------
// JSONL Prompt Loader (for SPEED-Bench pre-tokenized prompt JSONL files)
// ----------------------------------------------------------------------------
static std::vector<std::vector<uint32_t>> load_prompt_jsonl(const std::string &path, uint32_t max_prompts) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("Failed to open prompt JSONL: " + path);
    }
    std::vector<std::vector<uint32_t>> prompts;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        yyjson_doc *doc = yyjson_read(line.data(), line.size(), 0);
        if (!doc) {
            continue;
        }
        yyjson_val *root = yyjson_doc_get_root(doc);
        yyjson_val *arr = yyjson_obj_get(root, "prompt_ids");
        if (!arr) {
            arr = yyjson_obj_get(root, "input_ids");
        }
        if (arr && yyjson_is_arr(arr)) {
            std::vector<uint32_t> ids;
            ids.reserve(yyjson_arr_size(arr));
            size_t idx = 0, max = 0;
            yyjson_val *val = nullptr;
            yyjson_arr_foreach(arr, idx, max, val) {
                ids.push_back(uint32_t(yyjson_get_uint(val)));
            }
            if (!ids.empty()) {
                prompts.push_back(std::move(ids));
            }
        }
        yyjson_doc_free(doc);
        if (max_prompts > 0u && prompts.size() >= max_prompts) {
            break;
        }
    }
    return prompts;
}

struct PromptRecord {
    std::string id;
    size_t orig_idx = 0u;
    std::vector<uint32_t> prompt_ids;
};

static std::string extract_json_id_str(yyjson_val *root, size_t fallback_idx) {
    yyjson_val *idv = yyjson_obj_get(root, "id");
    if (idv && yyjson_is_str(idv)) {
        return yyjson_get_str(idv);
    }
    if (idv && yyjson_is_uint(idv)) {
        return std::to_string(yyjson_get_uint(idv));
    }
    if (idv && yyjson_is_sint(idv)) {
        return std::to_string(yyjson_get_sint(idv));
    }
    return std::to_string(fallback_idx);
}

static std::unordered_set<std::string> load_completed_ids_jsonl(const std::string &path) {
    std::unordered_set<std::string> done;
    std::ifstream f(path);
    if (!f) {
        return done;
    }
    std::string line;
    size_t line_idx = 0u;
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        yyjson_doc *doc = yyjson_read(line.data(), line.size(), 0);
        if (doc) {
            yyjson_val *root = yyjson_doc_get_root(doc);
            if (root && yyjson_is_obj(root) && yyjson_obj_get(root, "id") != nullptr) {
                done.insert(extract_json_id_str(root, line_idx));
            }
            yyjson_doc_free(doc);
        }
        ++line_idx;
    }
    return done;
}

static std::vector<PromptRecord> load_prompt_records_jsonl(const std::string &path, uint32_t max_prompts,
                                                           uint32_t offset = 0u) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("Failed to open prompt JSONL: " + path);
    }
    std::vector<PromptRecord> records;
    std::string line;
    size_t line_idx = 0u;
    size_t valid_idx = 0u;
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        yyjson_doc *doc = yyjson_read(line.data(), line.size(), 0);
        if (!doc) {
            ++line_idx;
            continue;
        }
        yyjson_val *root = yyjson_doc_get_root(doc);
        yyjson_val *arr = yyjson_obj_get(root, "prompt_ids");
        if (!arr) {
            arr = yyjson_obj_get(root, "input_ids");
        }
        if (arr && yyjson_is_arr(arr)) {
            PromptRecord rec{};
            rec.id = extract_json_id_str(root, line_idx);
            rec.orig_idx = valid_idx;
            rec.prompt_ids.reserve(yyjson_arr_size(arr));
            size_t idx = 0, max = 0;
            yyjson_val *val = nullptr;
            yyjson_arr_foreach(arr, idx, max, val) {
                rec.prompt_ids.push_back(uint32_t(yyjson_get_uint(val)));
            }
            if (!rec.prompt_ids.empty()) {
                if (valid_idx >= size_t(offset)) {
                    records.push_back(std::move(rec));
                }
                ++valid_idx;
            }
        }
        yyjson_doc_free(doc);
        ++line_idx;
        if (max_prompts > 0u && records.size() >= max_prompts) {
            break;
        }
    }
    return records;
}

static std::vector<std::string> split_csv(const std::string &s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(item);
        }
    }
    return out;
}

} // namespace

// ============================================================================
// CLI 1: `tt-lab nc-verify-mtp` — Comprehensive Stage 3 Correctness Gate
// ============================================================================
int run_nc_verify_mtp_cli(int argc, char **argv) {
    std::string ttq_path;
    std::string mtp_path;
    std::string draft_lmh_path;
    std::string goldens_csv;
    bool run_boundary_tests = true;
    bool run_parity_test = true;
    bool run_top64_test = true;
    bool run_warm_cache_test = true;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        const bool hv = (i + 1 < argc);
        if ((a == "-m" || a == "--model") && hv) {
            ttq_path = argv[++i];
        } else if (a == "--mtp-model" && hv) {
            mtp_path = argv[++i];
        } else if (a == "--draft-lmhead" && hv) {
            draft_lmh_path = argv[++i];
        } else if (a == "--golden" && hv) {
            goldens_csv = argv[++i];
        } else if (a == "--no-boundary") {
            run_boundary_tests = false;
        } else if (a == "--no-parity") {
            run_parity_test = false;
        } else if (a == "--no-top64") {
            run_top64_test = false;
        } else if (a == "--no-warm-cache") {
            run_warm_cache_test = false;
        } else {
            std::fprintf(stderr, "Unknown nc-verify-mtp option: %s\n", a.c_str());
            return 2;
        }
    }

    if (ttq_path.empty() || mtp_path.empty()) {
        std::fprintf(stderr, "nc-verify-mtp requires --model <model.ttq> --mtp-model <mtp.ttq>\n");
        return 2;
    }

    NcRuntime rt;
    rt.load_and_boot(ttq_path, TtFirmwareBackend::silicon, nullptr, /*load_prefill_weights=*/true, kNumBlocks, mtp_path,
                     draft_lmh_path);

    // Gate 0: Audited GDDR6 <= 31.00 GiB/chip
    const double total_gib = double(rt.ledger().total_per_chip_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("[GATE 0] Audited GDDR6/chip = %.3f GiB / 31.00 GiB -> %s\n", total_gib,
                (total_gib <= 31.00) ? "PASS" : "FAIL");
    if (total_gib > 31.00) {
        return 1;
    }

    bool all_ok = true;

    // ------------------------------------------------------------------------
    // GATE 1: Real-Weight PyTorch CPU MTP Golden Parity (short, multi_turn, dsa_sparse_2112)
    // ------------------------------------------------------------------------
    const auto golden_files = split_csv(goldens_csv);
    for (const auto &gpath : golden_files) {
        std::printf("\n=== [GATE 1] PyTorch CPU MTP Golden Parity: %s ===\n", gpath.c_str());
        const auto npz = load_spec_npz(gpath);
        const auto &p_arr = npz.at("prompt_ids");
        const uint32_t P = uint32_t(p_arr.numel());
        std::vector<uint32_t> prompt_ids(P);
        for (uint32_t i = 0u; i < P; ++i) {
            prompt_ids[i] = uint32_t(p_arr.as_i32()[i]);
        }
        const uint32_t ref_tP = uint32_t(npz.at("target_first_tok").as_i32()[0]);
        const float *ref_last_h = npz.at("target_last_h").as_f32();
        const int32_t *ref_r1_toks = npz.at("r1_draft_toks").as_i32();
        const float *ref_r1_h = npz.at("r1_mtp_h").as_f32();
        const int32_t *ref_r1_sidx = npz.at("r1_samp_idx").as_i32();
        const float *ref_r1_sval = npz.at("r1_samp_val").as_f32();
        const int32_t *ref_r2_tgt = npz.at("r2_target_toks").as_i32();
        const int32_t ref_r2_acc = npz.at("r2_accepted").as_i32()[0];
        const int32_t *ref_r2_draft = npz.at("r2_draft_toks").as_i32();
        const float *ref_r2_h = npz.at("r2_mtp_h").as_f32();
        const int32_t *ref_r2_sidx = npz.at("r2_samp_idx").as_i32();
        const float *ref_r2_sval = npz.at("r2_samp_val").as_f32();

        rt.reset_slot(0u);
        std::vector<float> pf_logits;
        NcStepTiming tgt_pf_tm{}, mtp_pf_tm{};
        rt.prefill_prompt_with_mtp(prompt_ids, 0u, 0u, NC_PF_MAX_CHUNK, true, &pf_logits, &tgt_pf_tm, &mtp_pf_tm);
        const uint32_t dev_tP = argmax_f32(pf_logits.data(), kVocabSize);
        std::vector<float> dev_last_h;
        rt.read_mtp_hidden(0u, dev_last_h);
        const double h_cos = vec_cosine(dev_last_h.data(), ref_last_h, kDim);
        const double h_cos_min = rt.is_expert_bfp4() ? 0.980 : 0.995;
        std::printf("  Prefill P=%u: target_tP=%u (ref=%u) h_{P-1}_cos=%.6f (min=%.3f) | tgt_pf=%.2f ms, mtp_pf_kv=%.2f ms\n",
                    P, dev_tP, ref_tP, h_cos, h_cos_min, tgt_pf_tm.host_us / 1000.0, mtp_pf_tm.host_us / 1000.0);
        if (dev_tP != ref_tP || h_cos < h_cos_min) {
            std::printf("  [FAIL] Target prefill mismatch!\n");
            all_ok = false;
        }

        // Round 1 MTP steps 0, 1, 2 (feed exact ref_tP / ref_r1_toks on divergence check, also check greedy match)
        uint32_t dev_r1_toks[3]{};
        for (uint32_t k = 0u; k < 3u; ++k) {
            NcMtpStepArgs ma{};
            ma.token_ids = {(k == 0u) ? ref_tP : dev_r1_toks[k - 1u]};
            ma.pos_ids = {P - 1u + k};
            ma.slot_ids = {0u};
            ma.h_src_row = {0u};
            ma.use_prev_hidden = (k > 0u);
            ma.commit = (k == 0u);
            ma.spec_verify_mode = (k > 0u);
            ma.tok_base_pos[0] = P;
            ma.spec_init_stage[0] = (k == 1u) ? 1u : 0u;
            ma.run_lm_head = true;
            ma.lmh_flags = NC_LMH_FLAG_TOP64;

            std::vector<NcTop64Row> t64;
            std::vector<float> logits;
            NcStepTiming tm{};
            rt.mtp_step(ma, &t64, &logits, &tm);
            std::vector<float> mh;
            rt.read_mtp_step_h(0u, mh);
            const uint32_t top1 = argmax_f32(logits.data(), kVocabSize);
            dev_r1_toks[k] = top1;
            const double cos_h = vec_cosine(mh.data(), ref_r1_h + size_t(k) * kDim, kDim);
            const double cos_l =
                sampled_cosine(ref_r1_sidx + size_t(k) * 4096u, ref_r1_sval + size_t(k) * 4096u, logits.data(), 4096u);
            std::printf("  R1 MTP step %u: top1=%u (ref=%d, t64=%u) cos_h=%.6f cos_logits=%.6f (%.3f ms dev)\n", k,
                        top1, ref_r1_toks[k], t64[0].idx[0], cos_h, cos_l,
                        double(tm.device_cycles) / (double(tm.aiclk_mhz) * 1000.0));
            if (cos_h < 0.95 || cos_l < 0.97 || top1 != uint32_t(ref_r1_toks[k]) || t64[0].idx[0] != top1) {
                std::printf("  [FAIL] Round 1 MTP step %u parity failure!\n", k);
                all_ok = false;
            }
        }

        // Round 2: Target verifies [ref_tP, d0, d1, d2] -> check greedy accept + rollback + MTP catchup + steps 0..2!
        NcDecodeArgs va{};
        va.token_ids = {ref_tP, dev_r1_toks[0], dev_r1_toks[1], dev_r1_toks[2]};
        va.pos_ids = {P, P + 1u, P + 2u, P + 3u};
        va.slot_ids = {0u, 0u, 0u, 0u};
        va.commit = false;
        va.spec_verify_mode = true;
        va.gdp_defer_chk = true;
        va.tok_base_pos[0] = P;
        va.spec_init_stage[0] = 1u;
        va.gdp_src_slot[0] = 1u;
        va.gdp_dst_slot[0] = {2u, 3u, 4u, 5u};
        va.run_lm_head = true;
        va.lmh_flags = NC_LMH_FLAG_TOP64;

        std::vector<NcTop64Row> v_t64;
        rt.decode_step(va, nullptr, nullptr, nullptr, &v_t64);
        uint32_t dev_acc = 0u;
        for (uint32_t k = 0u; k < 3u; ++k) {
            if (v_t64[k].idx[0] == dev_r1_toks[k]) {
                ++dev_acc;
            } else {
                break;
            }
        }
        const uint32_t dev_bonus = v_t64[dev_acc].idx[0];
        std::printf("  R2 Verify: target=[%u,%u,%u,%u] (ref=[%d,%d,%d,%d]) acc=%u (ref=%d) bonus=%u\n", v_t64[0].idx[0],
                    v_t64[1].idx[0], v_t64[2].idx[0], v_t64[3].idx[0], ref_r2_tgt[0], ref_r2_tgt[1], ref_r2_tgt[2],
                    ref_r2_tgt[3], dev_acc, ref_r2_acc, dev_bonus);
        if (dev_acc != uint32_t(ref_r2_acc) || dev_bonus != uint32_t(ref_r2_tgt[ref_r2_acc])) {
            std::printf("  [FAIL] Round 2 target verify mismatch!\n");
            all_ok = false;
        }
        NcCommitSpecArgs ca{};
        ca.user_mask = 1u;
        ca.first_pos[0] = P;
        ca.last_pos[0] = P + dev_acc;
        ca.gdp_k[0] = uint8_t(dev_acc + 1u);
        ca.gdp_r[0] = 4u;
        ca.gdp_src_slot[0] = 1u;
        ca.gdp_dst_slot[0] = uint8_t(2u + dev_acc);
        rt.commit_spec(ca);

        // Round 2 MTP catchup + step 0 (M = dev_acc + 1, commit = true, LM head only on last row!)
        uint32_t dev_r2_toks[3]{};
        {
            NcMtpStepArgs ma{};
            for (uint32_t j = 0u; j < dev_acc; ++j) {
                ma.token_ids.push_back(dev_r1_toks[j]);
                ma.pos_ids.push_back(P + j);
                ma.slot_ids.push_back(0u);
                ma.h_src_row.push_back(uint8_t(j));
            }
            ma.token_ids.push_back(dev_bonus);
            ma.pos_ids.push_back(P + dev_acc);
            ma.slot_ids.push_back(0u);
            ma.h_src_row.push_back(uint8_t(dev_acc));
            ma.use_prev_hidden = false;
            ma.commit = true;
            ma.run_lm_head = true;
            ma.lmh_row_idx = {uint8_t(dev_acc)};
            ma.lmh_flags = NC_LMH_FLAG_TOP64;

            std::vector<NcTop64Row> t64;
            std::vector<float> logits;
            rt.mtp_step(ma, &t64, &logits);
            std::vector<float> mh;
            rt.read_mtp_step_h(dev_acc, mh);
            dev_r2_toks[0] = argmax_f32(logits.data(), kVocabSize);
            const double cos_h = vec_cosine(mh.data(), ref_r2_h, kDim);
            const double cos_l = sampled_cosine(ref_r2_sidx, ref_r2_sval, logits.data(), 4096u);
            std::printf("  R2 MTP step 0 (catchup M=%u): top1=%u (ref=%d) cos_h=%.6f cos_logits=%.6f\n", dev_acc + 1u,
                        dev_r2_toks[0], ref_r2_draft[0], cos_h, cos_l);
            if (cos_h < 0.95 || cos_l < 0.97 || dev_r2_toks[0] != uint32_t(ref_r2_draft[0])) {
                std::printf("  [FAIL] Round 2 MTP step 0 mismatch!\n");
                all_ok = false;
            }
        }
        // Round 2 MTP steps 1, 2
        for (uint32_t k = 1u; k < 3u; ++k) {
            NcMtpStepArgs ma{};
            ma.token_ids = {dev_r2_toks[k - 1u]};
            ma.pos_ids = {P + dev_acc + k};
            ma.slot_ids = {0u};
            ma.h_src_row = {(k == 1u) ? uint8_t(dev_acc) : uint8_t(0u)};
            ma.use_prev_hidden = true;
            ma.commit = false;
            ma.spec_verify_mode = true;
            ma.tok_base_pos[0] = P + dev_acc + 1u;
            ma.spec_init_stage[0] = (k == 1u) ? 1u : 0u;
            ma.run_lm_head = true;
            ma.lmh_flags = NC_LMH_FLAG_TOP64;

            std::vector<NcTop64Row> t64;
            std::vector<float> logits;
            rt.mtp_step(ma, &t64, &logits);
            std::vector<float> mh;
            rt.read_mtp_step_h(0u, mh);
            dev_r2_toks[k] = argmax_f32(logits.data(), kVocabSize);
            const double cos_h = vec_cosine(mh.data(), ref_r2_h + size_t(k) * kDim, kDim);
            const double cos_l =
                sampled_cosine(ref_r2_sidx + size_t(k) * 4096u, ref_r2_sval + size_t(k) * 4096u, logits.data(), 4096u);
            std::printf("  R2 MTP step %u: top1=%u (ref=%d) cos_h=%.6f cos_logits=%.6f\n", k, dev_r2_toks[k],
                        ref_r2_draft[k], cos_h, cos_l);
            if (cos_h < 0.95 || cos_l < 0.97 || dev_r2_toks[k] != uint32_t(ref_r2_draft[k])) {
                std::printf("  [FAIL] Round 2 MTP step %u mismatch!\n", k);
                all_ok = false;
            }
        }
    }

    // ------------------------------------------------------------------------
    // GATE 2: Hard Law #6 Real-Weight Cross-Overlay Parity (overlay_prefill == overlay_decode on MTP!)
    // ------------------------------------------------------------------------
    if (run_parity_test) {
        std::printf("\n=== [GATE 2] Hard Law #6 MTP Cross-Overlay Parity (overlay_prefill == overlay_decode) ===\n");
        const uint32_t C = 35u; // Crosses 2 full 16-token blocks (0..31) + 3 tail tokens (32..34)!
        std::vector<uint32_t> next_toks(C);
        std::vector<uint16_t> synth_h(size_t(C) * kDim);
        for (uint32_t t = 0u; t < C; ++t) {
            next_toks[t] = 1000u + t * 37u;
            for (uint32_t d = 0u; d < kDim; ++d) {
                const float v = std::sin(float(t * 13u + d) * 0.017f) * 0.5f;
                synth_h[size_t(t) * kDim + d] = f32_to_bf16_rne(v);
            }
        }

        // Run A: overlay_prefill full 1L MTP parity mode on slot 0
        rt.reset_slot(0u);
        rt.zero_dsa_pages(0u, 1u);
        rt.write_pf_hidden_rows(synth_h, C);
        rt.mtp_prefill_chunk(next_toks, 0u, 0u, /*full_parity_mode=*/true);
        std::vector<float> pf_mtp_h;
        rt.read_mtp_step_h(0u, pf_mtp_h);
        std::vector<uint8_t> pf_page, pf_tail;
        rt.read_dsa_page_layer(NC_MTP_LAYER_IDX, 0u, pf_page);
        rt.read_dsa_tail_layer(NC_MTP_LAYER_IDX, 0u, pf_tail);

        // Run B: step-by-step overlay_decode NC_OP_MTP_STEP on slot 1
        rt.reset_slot(1u);
        rt.zero_dsa_pages(1u, 1u);
        for (uint32_t t = 0u; t < C; ++t) {
            std::vector<uint16_t> row_h(synth_h.begin() + ptrdiff_t(size_t(t) * kDim),
                                        synth_h.begin() + ptrdiff_t(size_t(t + 1u) * kDim));
            rt.write_mtp_hidden(0u, row_h);
            NcMtpStepArgs ma{};
            ma.token_ids = {next_toks[t]};
            ma.pos_ids = {t};
            ma.slot_ids = {1u};
            ma.h_src_row = {0u};
            ma.use_prev_hidden = false;
            ma.commit = true;
            ma.run_lm_head = false;
            rt.mtp_step(ma);
        }
        std::vector<float> dec_mtp_h;
        rt.read_mtp_step_h(0u, dec_mtp_h);
        std::vector<uint8_t> dec_page, dec_tail;
        const uint32_t p1 = rt.ledger().max_kv_pages / NC_MAX_BATCH;
        rt.read_dsa_page_layer(NC_MTP_LAYER_IDX, p1, dec_page);
        rt.read_dsa_tail_layer(NC_MTP_LAYER_IDX, 1u, dec_tail);

        const double h_rel = vec_rel_rms(pf_mtp_h.data(), dec_mtp_h.data(), kDim);
        const double h_cos = vec_cosine(pf_mtp_h.data(), dec_mtp_h.data(), kDim);
        // Compare committed tail bytes (first 3 tokens of K, V, K_idx)
        uint32_t tail_diff_bytes = 0u;
        for (uint32_t t = 0u; t < 3u; ++t) {
            for (uint32_t b = 0u; b < 512u; ++b) {
                if (pf_tail[t * 512u + b] != dec_tail[t * 512u + b]) {
                    ++tail_diff_bytes;
                }
                if (pf_tail[8192u + t * 512u + b] != dec_tail[8192u + t * 512u + b]) {
                    ++tail_diff_bytes;
                }
            }
            for (uint32_t b = 0u; b < 256u; ++b) {
                if (pf_tail[16384u + t * 256u + b] != dec_tail[16384u + t * 256u + b]) {
                    ++tail_diff_bytes;
                }
            }
        }
        // Check paged blocks 0..1 relative difference on raw BFP8 mantissa/exp
        uint32_t blk_exact = 0u;
        const size_t blk_bytes = 2u * NC_DSA_BLK_BYTES;
        for (size_t i = 0u; i < blk_bytes; ++i) {
            if (pf_page[i] == dec_page[i]) {
                ++blk_exact;
            }
        }
        std::printf("  MTP C=%u: mtp_out cos=%.6f rel=%.6f (gate <0.08) | tail_diff_bytes=%u/3840 | page_blk01_exact=%.1f%%\n",
                    C, h_cos, h_rel, tail_diff_bytes, 100.0 * double(blk_exact) / double(blk_bytes));
        if (h_rel >= 0.08 || h_cos < 0.995) {
            std::printf("  [FAIL] Hard Law #6 MTP prefill==decode parity FAILED!\n");
            all_ok = false;
        }
    }

    // ------------------------------------------------------------------------
    // GATE 3: On-Device Global Top-64 Exactness vs Full 262,144-Vocab Logits
    // ------------------------------------------------------------------------
    if (run_top64_test) {
        std::printf("\n=== [GATE 3] On-Device Global Top-64 Exactness vs Full 262K Logits ===\n");
        auto check_top64_exact = [&](const char *tag, const std::vector<NcTop64Row> &t64,
                                     const std::vector<float> &full_logits) {
            const uint32_t rows = uint32_t(t64.size());
            uint32_t mismatches = 0u;
            double max_abs = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float *row_l = full_logits.data() + size_t(r) * kVocabSize;
                std::vector<uint32_t> ord(kVocabSize);
                std::iota(ord.begin(), ord.end(), 0u);
                std::partial_sort(ord.begin(), ord.begin() + 64u, ord.end(), [&](uint32_t a, uint32_t b) {
                    return (row_l[a] > row_l[b]) || (row_l[a] == row_l[b] && a < b);
                });
                for (uint32_t k = 0u; k < 64u; ++k) {
                    const float ref_v = row_l[ord[k]];
                    const double diff = std::fabs(double(t64[r].val[k]) - double(ref_v));
                    max_abs = std::max(max_abs, diff);
                    // Equal-value ties may swap index order only if values are bit-identical
                    if (t64[r].val[k] != ref_v || (t64[r].idx[k] != ord[k] && row_l[t64[r].idx[k]] != ref_v)) {
                        ++mismatches;
                    }
                }
            }
            std::printf("  %s (rows=%u): mismatches=%u/64*rows, max_abs=%.6g -> %s\n", tag, rows, mismatches, max_abs,
                        (mismatches == 0u) ? "PASS" : "FAIL");
            if (mismatches != 0u) {
                all_ok = false;
            }
        };

        // Test B=1, M=1 and B=8, R=4 (M=32) on Target + B=8 on MTP (reset all 8 slots cleanly first!)
        for (uint32_t u = 0u; u < 8u; ++u) {
            rt.reset_slot(u);
            std::vector<uint16_t> rh(kDim);
            for (uint32_t d = 0u; d < kDim; ++d) {
                rh[d] = f32_to_bf16_rne(std::cos(float(u * 19u + d) * 0.013f) * 0.4f);
            }
            rt.write_mtp_hidden(u, rh);
        }
        for (uint32_t m_test : {1u, 32u}) {
            NcDecodeArgs da{};
            for (uint32_t m = 0u; m < m_test; ++m) {
                da.token_ids.push_back(100u + m * 17u);
                da.pos_ids.push_back(m & 3u);
                da.slot_ids.push_back(m >> 2);
            }
            da.commit = false;
            da.run_lm_head = true;
            da.lmh_flags = NC_LMH_FLAG_TOP64;
            std::vector<NcTop64Row> t64;
            std::vector<float> full;
            rt.decode_step(da, &full, nullptr, nullptr, &t64);
            check_top64_exact((m_test == 1u) ? "Target M=1" : "Target M=32", t64, full);
        }
        {
            NcMtpStepArgs ma{};
            for (uint32_t u = 0u; u < 8u; ++u) {
                ma.token_ids.push_back(200u + u * 23u);
                ma.pos_ids.push_back(0u);
                ma.slot_ids.push_back(u);
                ma.h_src_row.push_back(uint8_t(u));
            }
            ma.commit = false;
            ma.run_lm_head = true;
            ma.lmh_flags = NC_LMH_FLAG_TOP64;
            std::vector<NcTop64Row> t64;
            std::vector<float> full;
            rt.mtp_step(ma, &t64, &full);
            check_top64_exact("MTP M=8", t64, full);

            // Gate 3b (Bonus #1): Verify NC_LMH_FLAG_SKIP_SAVE_H | NC_LMH_FLAG_SKIP_DRAM_LOGITS | NC_LMH_FLAG_TOP64
            // followed by NC_OP_LMH_ONLY tail_fallback across multiple B=8 rows is 100% bit-exact vs full DRAM logits!
            NcMtpStepArgs ma_fb = ma;
            ma_fb.lmh_flags = NC_LMH_FLAG_TOP64 | NC_LMH_FLAG_SKIP_DRAM_LOGITS | NC_LMH_FLAG_SKIP_SAVE_H;
            std::vector<NcTop64Row> t64_fb;
            rt.mtp_step(ma_fb, &t64_fb, nullptr);
            check_top64_exact("MTP M=8 (SKIP_SAVE_H+SKIP_DRAM)", t64_fb, full);

            float max_abs_fb = 0.0f;
            size_t bit_mismatches = 0u;
            for (uint32_t row : {0u, 3u, 7u}) {
                std::vector<float> fb_logits;
                rt.compute_single_logit_row(/*is_mtp=*/true, row, /*use_draft_bfp4=*/false, fb_logits);
                const float *ref = full.data() + size_t(row) * kVocabSize;
                if (fb_logits.size() != kVocabSize) {
                    bit_mismatches += kVocabSize;
                    continue;
                }
                if (std::memcmp(fb_logits.data(), ref, size_t(kVocabSize) * sizeof(float)) != 0) {
                    for (uint32_t v = 0u; v < kVocabSize; ++v) {
                        uint32_t a_u = 0u, b_u = 0u;
                        std::memcpy(&a_u, &fb_logits[v], 4u);
                        std::memcpy(&b_u, &ref[v], 4u);
                        if (a_u != b_u) {
                            ++bit_mismatches;
                            const float d = std::fabs(fb_logits[v] - ref[v]);
                            if (d > max_abs_fb) {
                                max_abs_fb = d;
                            }
                        }
                    }
                }
            }
            const std::vector<uint32_t> fb_rows = {0u, 3u, 7u};
            std::vector<std::vector<float>> fb_batch;
            rt.compute_logit_rows_parallel(/*is_mtp=*/true, fb_rows, /*use_draft_bfp4=*/false, fb_batch);
            for (size_t ri = 0u; ri < fb_rows.size(); ++ri) {
                const uint32_t row = fb_rows[ri];
                const float *ref = full.data() + size_t(row) * kVocabSize;
                if (ri >= fb_batch.size() || fb_batch[ri].size() != kVocabSize) {
                    bit_mismatches += kVocabSize;
                    continue;
                }
                if (std::memcmp(fb_batch[ri].data(), ref, size_t(kVocabSize) * sizeof(float)) != 0) {
                    for (uint32_t v = 0u; v < kVocabSize; ++v) {
                        uint32_t a_u = 0u, b_u = 0u;
                        std::memcpy(&a_u, &fb_batch[ri][v], 4u);
                        std::memcpy(&b_u, &ref[v], 4u);
                        if (a_u != b_u) {
                            ++bit_mismatches;
                            const float d = std::fabs(fb_batch[ri][v] - ref[v]);
                            if (d > max_abs_fb) {
                                max_abs_fb = d;
                            }
                        }
                    }
                }
            }
            const bool fb_ok = (bit_mismatches == 0u && max_abs_fb == 0.0f);
            std::printf("  [Gate 3b] NC_LMH_FLAG_SKIP_SAVE_H + NC_OP_LMH_ONLY tail_fallback B=8 (rows 0,3,7): "
                        "max_abs=%.6g bit_mismatches=%zu -> %s\n",
                        double(max_abs_fb), bit_mismatches, fb_ok ? "PASS" : "FAIL");
            if (!fb_ok) {
                all_ok = false;
            }
        }
    }

    // ------------------------------------------------------------------------
    // GATE 4: Lossless Multi-User (B=1 & B=8, R=1 vs R=2/3/4) Greedy Bit-Exactness
    //         + 16-tok, 256-tok, and 2048-tok Boundary Rollback State Exactness!
    // ------------------------------------------------------------------------
    if (run_boundary_tests) {
        std::printf("\n=== [GATE 4] Lossless B=1..8, R=1..4 Greedy Bit-Exactness & Boundary Rollback ===\n");
        NcSamplingParams greedy{};
        greedy.temperature = 0.0f;

        // 4a. Boundary tests at B=1 across intra-block dense (P=18) & intra-block sparse Top-K=2048 (P=2050,
        //     0.000000 bit-exact GDP rollback), plus 16-tok (P=14), 256-tok (P=254), and 2048-tok (P=2046) boundaries!
        for (uint32_t P : {18u, 2050u, 14u, 254u, 2046u}) {
            std::vector<uint32_t> prompt(P);
            for (uint32_t i = 0u; i < P; ++i) {
                prompt[i] = 1000u + ((i * 131u + 7u) % 4096u);
            }
            const uint32_t gen_target = (P == 18u || P == 2050u) ? 6u : 10u;

            // Speculative R=4 run across the exact same boundary first (so ref matches exact token count!)
            NcSpecEngine spec_eng(rt, 1u, 4u, greedy);
            spec_eng.init_user_prefill(0u, prompt);
            NcSpecRoundMetrics spec_m{};
            while (spec_eng.user(0u).generated.size() < gen_target) {
                spec_eng.step_round(spec_m);
            }
            const auto spec_toks = spec_eng.user(0u).generated;
            std::vector<float> s_ssm0, s_ssm31;
            std::vector<uint16_t> s_conv0, s_conv31;
            rt.read_gdp_state_phys(0u, spec_eng.user(0u).gdp_phys_slot(), s_ssm0, s_conv0);
            rt.read_gdp_state_phys(31u, spec_eng.user(0u).gdp_phys_slot(), s_ssm31, s_conv31);

            // Reference R=1 non-speculative greedy run to EXACT matching length `spec_toks.size()`!
            NcSpecEngine ref_eng(rt, 1u, 1u, greedy);
            ref_eng.init_user_prefill(0u, prompt);
            NcSpecRoundMetrics ref_m{};
            while (ref_eng.user(0u).generated.size() < spec_toks.size()) {
                ref_eng.step_round(ref_m);
            }
            const auto &ref_toks = ref_eng.user(0u).generated;
            std::vector<float> ref_ssm0, ref_ssm31;
            std::vector<uint16_t> ref_conv0, ref_conv31;
            rt.read_gdp_state_phys(0u, ref_eng.user(0u).gdp_phys_slot(), ref_ssm0, ref_conv0);
            rt.read_gdp_state_phys(31u, ref_eng.user(0u).gdp_phys_slot(), ref_ssm31, ref_conv31);

            bool match = true;
            for (size_t i = 0u; i < spec_toks.size(); ++i) {
                if (spec_toks[i] != ref_toks[i]) {
                    match = false;
                    std::printf("    MISMATCH at P=%u tok[%zu]: spec=%u vs ref=%u\n", P, i, spec_toks[i], ref_toks[i]);
                    break;
                }
            }
            double ssm_max_diff = 0.0;
            for (size_t i = 0u; i < ref_ssm0.size(); ++i) {
                ssm_max_diff = std::max(ssm_max_diff, std::fabs(double(s_ssm0[i]) - double(ref_ssm0[i])));
                ssm_max_diff = std::max(ssm_max_diff, std::fabs(double(s_ssm31[i]) - double(ref_ssm31[i])));
            }
            const double ssm0_rel = vec_rel_rms(s_ssm0.data(), ref_ssm0.data(), ref_ssm0.size());
            const double ssm31_rel = vec_rel_rms(s_ssm31.data(), ref_ssm31.data(), ref_ssm31.size());
            const double ssm_cos = std::min(vec_cosine(s_ssm0.data(), ref_ssm0.data(), ref_ssm0.size()),
                                            vec_cosine(s_ssm31.data(), ref_ssm31.data(), ref_ssm31.size()));
            const bool intra_blk = ((P >> 4) == ((P + uint32_t(spec_toks.size()) - 1u) >> 4));
            std::printf("  B=1 boundary P=%4u (pos %u..%u): R=4 vs R=1 tokens=%s (rounds=%lu, tau=%.2f, ssm0_rel=%.3g, ssm31_rel=%.3g, min_cos=%.6f)\n",
                        P, P, P + uint32_t(spec_toks.size()) - 1u, match ? "BIT-EXACT PASS" : "FAIL",
                        (unsigned long)spec_m.rounds,
                        double(spec_m.total_emitted) / double(std::max<uint64_t>(1u, spec_m.rounds)), ssm0_rel,
                        ssm31_rel, ssm_cos);
            const bool ssm_ok = intra_blk ? (ssm_max_diff <= 1e-6) : (ssm0_rel <= 1e-6 && ssm_cos >= 0.985);
            if (!match || !ssm_ok) {
                all_ok = false;
            }
        }

        // 4b. Multi-user B=8 heterogeneous prompts (different lengths crossing 16-tok boundary!) R=4 vs R=1!
        std::vector<std::vector<uint32_t>> b8_prompts(8u);
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint32_t len = 13u + u; // 13, 14, 15, 16, 17, 18, 19, 20 -> straddles 16-tok block boundary!
            b8_prompts[u].resize(len);
            for (uint32_t i = 0u; i < len; ++i) {
                b8_prompts[u][i] = 500u + u * 313u + i * 29u;
            }
        }
        const uint32_t b8_min_gen = 8u;
        NcSpecEngine b8_ref(rt, 8u, 1u, greedy);
        for (uint32_t u = 0u; u < 8u; ++u) {
            b8_ref.init_user_prefill(u, b8_prompts[u]);
        }
        NcSpecRoundMetrics b8_ref_m{};
        for (uint32_t step = 0u; step < b8_min_gen + 4u; ++step) {
            b8_ref.step_round(b8_ref_m);
        }
        for (uint32_t R : {2u, 3u, 4u}) {
            NcSpecEngine b8_spec(rt, 8u, R, greedy);
            for (uint32_t u = 0u; u < 8u; ++u) {
                b8_spec.init_user_prefill(u, b8_prompts[u]);
            }
            NcSpecRoundMetrics b8_sm{};
            for (uint32_t r = 0u; r < b8_min_gen; ++r) {
                b8_spec.step_round(b8_sm);
            }
            bool b8_ok = true;
            for (uint32_t u = 0u; u < 8u; ++u) {
                const size_t cmp = std::min(b8_ref.user(u).generated.size(), b8_spec.user(u).generated.size());
                for (size_t i = 0u; i < cmp; ++i) {
                    if (b8_spec.user(u).generated[i] != b8_ref.user(u).generated[i]) {
                        b8_ok = false;
                        std::printf("    B=8 R=%u MISMATCH user %u tok[%zu]: spec=%u vs ref=%u\n", R, u, i,
                                    b8_spec.user(u).generated[i], b8_ref.user(u).generated[i]);
                        break;
                    }
                }
            }
            std::printf("  B=8 R=%u vs R=1 (8 heterogeneous users, pos 13..28): %s (tau=%.2f)\n", R,
                        b8_ok ? "BIT-EXACT PASS" : "FAIL",
                        double(b8_sm.total_emitted) / double(std::max<uint64_t>(1u, b8_sm.rounds)));
            if (!b8_ok) {
                all_ok = false;
            }
        }
    }

    // ------------------------------------------------------------------------
    // GATE 5: Warm Prefix-Cache Snapshot/Restore Exactness (warm == cold, incl. MTP KV layer 8!)
    // ------------------------------------------------------------------------
    if (run_warm_cache_test && !golden_files.empty()) {
        std::printf("\n=== [GATE 5] Warm Prefix-Cache Snapshot/Restore Exactness (incl. MTP KV layer 8) ===\n");
        const auto npz = load_spec_npz(golden_files[0]);
        const auto &p_arr = npz.at("prompt_ids");
        std::vector<uint32_t> prompt(p_arr.numel());
        for (size_t i = 0u; i < prompt.size(); ++i) {
            prompt[i] = uint32_t(p_arr.as_i32()[i]);
        }
        NcSamplingParams sp_g{};
        sp_g.temperature = 0.0f;
        NcSpecEngine cold_g(rt, 1u, 4u, sp_g);
        cold_g.init_user_prefill(0u, prompt);
        const uint32_t g_first = cold_g.user(0u).cur_tok;
        NcPrefixCacheSnap g_snap{};
        rt.snapshot_prefix_state(0u, 0u, uint32_t(prompt.size()), g_snap);
        NcSpecRoundMetrics cm_g{}, wm_g{};
        for (uint32_t r = 0u; r < 6u; ++r) {
            cold_g.step_round(cm_g);
        }
        NcSpecEngine warm_g(rt, 1u, 4u, sp_g);
        warm_g.init_user_from_snap(0u, g_snap, g_first);
        for (uint32_t r = 0u; r < 6u; ++r) {
            warm_g.step_round(wm_g);
        }
        const bool warm_ok = (cold_g.user(0u).generated == warm_g.user(0u).generated) &&
                             (cm_g.total_emitted == wm_g.total_emitted);
        std::printf("  Warm vs Cold R=4 (6 rounds, %zu tokens, tau_cold=%.2f vs tau_warm=%.2f): %s\n",
                    cold_g.user(0u).generated.size(), double(cm_g.total_emitted) / double(cm_g.rounds),
                    double(wm_g.total_emitted) / double(wm_g.rounds), warm_ok ? "BIT-EXACT PASS" : "FAIL");
        if (!warm_ok) {
            all_ok = false;
        }
    }

    std::printf("\n============================================================\n");
    std::printf("  nc-verify-mtp OVERALL: %s\n", all_ok ? "ALL GATES PASSED" : "FAILED");
    std::printf("============================================================\n");
    return all_ok ? 0 : 1;
}

// ============================================================================
// CLI 2: `tt-lab nc-spec-bench` — Real SPEED-Bench `tau` + `t_draft` Benchmark
// ============================================================================
int run_nc_spec_bench_cli(int argc, char **argv) {
    std::string ttq_path;
    std::string mtp_path;
    std::string draft_lmh_path;
    std::string prompts_jsonl = "";
    std::string spec_r_csv = "1,2,3,4";
    uint32_t batch_size = 1u;
    uint32_t ctx_len = 8192u;
    uint32_t gen_tokens = 128u;
    uint32_t max_prompts = 8u;
    float temp = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.005f;
    uint32_t top_k = 0u;
    uint64_t seed = 42u;
    bool use_draft_bfp4 = false;
    bool warm_cache_check = false;
    bool top64_only_opt = true;
    bool show_profile = false;
    bool clone_prompt = false;
    bool stitch_128k = false;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        const bool hv = (i + 1 < argc);
        if ((a == "-m" || a == "--model") && hv) {
            ttq_path = argv[++i];
        } else if (a == "--mtp-model" && hv) {
            mtp_path = argv[++i];
        } else if (a == "--draft-lmhead" && hv) {
            draft_lmh_path = argv[++i];
        } else if (a == "--prompts" && hv) {
            prompts_jsonl = argv[++i];
        } else if (a == "--spec-r" && hv) {
            spec_r_csv = argv[++i];
        } else if ((a == "-b" || a == "--batch") && hv) {
            batch_size = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--ctx" && hv) {
            ctx_len = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--gen-tokens" && hv) {
            gen_tokens = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--max-prompts" && hv) {
            max_prompts = uint32_t(std::stoul(argv[++i]));
        } else if ((a == "--temp" || a == "--temperature") && hv) {
            temp = std::stof(argv[++i]);
        } else if (a == "--top-p" && hv) {
            top_p = std::stof(argv[++i]);
        } else if (a == "--min-p" && hv) {
            min_p = std::stof(argv[++i]);
        } else if (a == "--top-k" && hv) {
            top_k = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--seed" && hv) {
            seed = std::stoull(argv[++i]);
        } else if (a == "--use-draft-bfp4") {
            use_draft_bfp4 = true;
        } else if (a == "--warm-cache") {
            warm_cache_check = true;
        } else if (a == "--top64-only") {
            top64_only_opt = true;
        } else if (a == "--no-top64-only") {
            top64_only_opt = false;
        } else if (a == "--profile") {
            show_profile = true;
        } else if (a == "--clone-prompt") {
            clone_prompt = true;
        } else if (a == "--stitch-128k") {
            stitch_128k = true;
        } else {
            std::fprintf(stderr, "Unknown nc-spec-bench option: %s\n", a.c_str());
            return 2;
        }
    }

    if (ttq_path.empty() || mtp_path.empty()) {
        std::fprintf(stderr, "nc-spec-bench requires --model <model.ttq> --mtp-model <mtp.ttq>\n");
        return 2;
    }
    if (use_draft_bfp4 && draft_lmh_path.empty()) {
        const auto cand = std::filesystem::path(ttq_path).parent_path() / "nemochonk-nano-lmh-bfp4.ttq";
        if (std::filesystem::exists(cand)) {
            draft_lmh_path = cand.string();
        } else {
            std::fprintf(stderr, "nc-spec-bench: --use-draft-bfp4 requires --draft-lmhead <path>\n");
            return 2;
        }
    }

    std::vector<std::vector<uint32_t>> prompts;
    if (!prompts_jsonl.empty()) {
        prompts = load_prompt_jsonl(prompts_jsonl, max_prompts);
        if (prompts.empty()) {
            throw std::runtime_error("No prompts loaded from " + prompts_jsonl);
        }
        std::printf("[nc-spec-bench] Loaded %zu real prompts from %s\n", prompts.size(), prompts_jsonl.c_str());
    } else {
        prompts.resize(std::max<uint32_t>(batch_size, 1u));
        for (size_t i = 0u; i < prompts.size(); ++i) {
            prompts[i].resize(ctx_len);
            for (uint32_t t = 0u; t < ctx_len; ++t) {
                prompts[i][t] = 1000u + uint32_t((i * 997u + t * 131u) % 8192u);
            }
        }
        std::printf("[nc-spec-bench] Generated %zu synthetic prompts of len=%u\n", prompts.size(), ctx_len);
    }

    NcRuntime rt;
    rt.load_and_boot(ttq_path, TtFirmwareBackend::silicon, nullptr, /*load_prefill_weights=*/true, kNumBlocks, mtp_path,
                     draft_lmh_path);
    rt.set_profile_enabled(show_profile || std::getenv("NC_PROFILE") != nullptr);

    NcSamplingParams sp{};
    sp.temperature = temp;
    sp.top_p = top_p;
    sp.min_p = min_p;
    sp.top_k = top_k;
    sp.seed = seed;

    const auto r_strs = split_csv(spec_r_csv);
    std::printf("\n[nc-spec-bench] B=%u, gen_tokens=%u, T=%.2f, top_p=%.3f, min_p=%.4f, top_k=%u, draft_lmh=%s\n",
                batch_size, gen_tokens, sp.temperature, sp.top_p, sp.min_p, sp.top_k,
                use_draft_bfp4 ? "BFP4" : "BFP8");
    std::printf("%-4s %-4s %-7s %-19s %-10s %-10s %-10s %-10s %-10s %-12s\n", "B", "R", "tau", "pos0/pos1/pos2 (%)",
                "t_draft_h", "t_draft_d", "t_ver_h", "t_comm_h", "tok/s/u", "tail_fb");

    for (const auto &rs : r_strs) {
        const uint32_t R = uint32_t(std::stoul(rs));
        NcSpecRoundMetrics tot{};

        const uint32_t num_batches = stitch_128k ? 1u : ((uint32_t(prompts.size()) + batch_size - 1u) / batch_size);
        for (uint32_t bi = 0u; bi < num_batches; ++bi) {
            NcSamplingParams bsp = sp;
            bsp.seed = seed + uint64_t(bi) * 7919ull;
            NcSpecEngine eng(rt, batch_size, R, bsp, use_draft_bfp4, top64_only_opt);

            if (stitch_128k) {
                eng.init_user0_stitched_128k(prompts, std::max<uint32_t>(ctx_len, 131072u));
            } else if (clone_prompt && batch_size > 1u) {
                const auto &pr0 = prompts[(bi * batch_size) % prompts.size()];
                eng.init_user_prefill(0u, pr0);
                NcPrefixCacheSnap snap0{};
                const uint32_t ftok0 = eng.user(0u).cur_tok;
                rt.snapshot_prefix_state(0u, 0u, uint32_t(pr0.size()), snap0);
                for (uint32_t u = 1u; u < batch_size; ++u) {
                    eng.init_user_from_snap(u, snap0, ftok0);
                }
            } else {
                for (uint32_t u = 0u; u < batch_size; ++u) {
                    const auto &pr = prompts[(bi * batch_size + u) % prompts.size()];
                    eng.init_user_prefill(u, pr);
                }
            }

            // Optional warm prefix-cache test on batch 0: snapshot, wipe, restore before generating!
            if (warm_cache_check && bi == 0u) {
                std::vector<NcPrefixCacheSnap> snaps(batch_size);
                std::vector<uint32_t> ftoks(batch_size);
                for (uint32_t u = 0u; u < batch_size; ++u) {
                    const auto &pr = prompts[u % prompts.size()];
                    ftoks[u] = eng.user(u).cur_tok;
                    rt.snapshot_prefix_state(u, u, uint32_t(pr.size()), snaps[u]);
                }
                for (uint32_t u = 0u; u < batch_size; ++u) {
                    eng.init_user_from_snap(u, snaps[u], ftoks[u]);
                }
            }

            uint32_t min_gen = 0u;
            while (min_gen < gen_tokens) {
                eng.step_round(tot, /*eos_tok=*/2u);
                min_gen = uint32_t(eng.user(0u).generated.size());
                for (uint32_t u = 1u; u < batch_size; ++u) {
                    min_gen = std::min<uint32_t>(min_gen, uint32_t(eng.user(u).generated.size()));
                }
                bool all_done = true;
                for (uint32_t u = 0u; u < batch_size; ++u) {
                    if (!eng.user(u).done) {
                        all_done = false;
                        break;
                    }
                }
                if (all_done) {
                    break;
                }
            }
        }

        const double n_batches_rounds = double(tot.rounds) / double(batch_size);
        const double tau = double(tot.total_emitted) / double(std::max<uint64_t>(1u, tot.rounds));
        const double p0 =
            (tot.pos_attempts[0] > 0u) ? (100.0 * double(tot.pos_accepted[0]) / double(tot.pos_attempts[0])) : 0.0;
        const double p1 =
            (tot.pos_attempts[1] > 0u) ? (100.0 * double(tot.pos_accepted[1]) / double(tot.pos_attempts[1])) : 0.0;
        const double p2 =
            (tot.pos_attempts[2] > 0u) ? (100.0 * double(tot.pos_accepted[2]) / double(tot.pos_attempts[2])) : 0.0;
        const double t_draft_h_ms = (n_batches_rounds > 0.0) ? (tot.draft_host_us / (1000.0 * n_batches_rounds)) : 0.0;
        const double t_draft_d_ms = (n_batches_rounds > 0.0) ? (tot.draft_dev_us / (1000.0 * n_batches_rounds)) : 0.0;
        const double t_ver_h_ms = (n_batches_rounds > 0.0) ? (tot.verify_host_us / (1000.0 * n_batches_rounds)) : 0.0;
        const double t_comm_h_ms = (n_batches_rounds > 0.0) ? (tot.commit_host_us / (1000.0 * n_batches_rounds)) : 0.0;
        const double tps_user =
            (tot.total_wall_us > 0.0) ? (double(tot.total_emitted) / double(batch_size) / (tot.total_wall_us * 1e-6))
                                      : 0.0;
        const uint64_t fb_rows = tot.draft_sampler_stats.tail_fallback_rows + tot.target_sampler_stats.tail_fallback_rows;
        const uint64_t tot_rows = tot.draft_sampler_stats.total_rows + tot.target_sampler_stats.total_rows;

        char pos_buf[64];
        std::snprintf(pos_buf, sizeof(pos_buf), "%5.1f/%5.1f/%5.1f", p0, p1, p2);
        std::printf("%-4u %-4u %-7.3f %-19s %8.3fms %8.3fms %8.3fms %8.3fms %9.1f  %lu/%lu\n", batch_size, R, tau,
                    pos_buf, t_draft_h_ms, t_draft_d_ms, t_ver_h_ms, t_comm_h_ms, tps_user, (unsigned long)fb_rows,
                    (unsigned long)tot_rows);
        if (show_profile && n_batches_rounds > 0.0) {
            const double d = n_batches_rounds;
            const auto &p = tot.verify_prof_us;
            std::printf("     Target verify dev=%.3fms (mixer=%.3f ffn=%.3f lmh=%.3f norm=%.3f eth=%.3f) | u(M)=%.1f\n",
                        tot.verify_dev_us / (1000.0 * d), tot.verify_stage_us[0] / (1000.0 * d),
                        tot.verify_stage_us[1] / (1000.0 * d), tot.verify_stage_us[2] / (1000.0 * d),
                        tot.verify_stage_us[3] / (1000.0 * d), tot.verify_eth_us / (1000.0 * d), p[15] / (28.0 * d));
            std::printf(
                "       verify (ms): gdp(mv=%.3f tx=%.3f ar=%.3f) | "
                "dsa(pre=%.3f idx=%.3f rad=%.3f[p01=%.3f,rest=%.3f,ex=%.1f] msk=%.3f mqa=%.3f wo=%.3f) | "
                "moe(pre=%.3f sh=%.3f p1=%.3f p2=%.3f p3=%.3f) dense=%.3f | wr=%.3f ww=%.3f fn=%.3f "
                "lmh(g=%.3f t64=%.3f)\n",
                p[0] / (1000.0 * d), p[1] / (1000.0 * d), p[2] / (1000.0 * d), p[3] / (1000.0 * d),
                p[20] / (1000.0 * d), p[21] / (1000.0 * d), p[27] / (1000.0 * d), p[28] / (1000.0 * d),
                p[29] / (8.0 * d), p[22] / (1000.0 * d), p[5] / (1000.0 * d), p[14] / (1000.0 * d),
                p[6] / (1000.0 * d), p[7] / (1000.0 * d), p[8] / (1000.0 * d), p[9] / (1000.0 * d),
                p[10] / (1000.0 * d), p[11] / (1000.0 * d), p[12] / (1000.0 * d), p[13] / (1000.0 * d),
                p[19] / (1000.0 * d), p[17] / (1000.0 * d), p[18] / (1000.0 * d));
        }
        if (R > 1u && n_batches_rounds > 0.0) {
            std::printf("     MTP draft breakdown (ms/round): step0=%.3f step1=%.3f step2=%.3f | dev stages: "
                        "mixer=%.3f ffn=%.3f lmh=%.3f norm=%.3f\n",
                        tot.draft_step_host_us[0] / (1000.0 * n_batches_rounds),
                        tot.draft_step_host_us[1] / (1000.0 * n_batches_rounds),
                        tot.draft_step_host_us[2] / (1000.0 * n_batches_rounds),
                        tot.draft_stage_us[0] / (1000.0 * n_batches_rounds),
                        tot.draft_stage_us[1] / (1000.0 * n_batches_rounds),
                        tot.draft_stage_us[2] / (1000.0 * n_batches_rounds),
                        tot.draft_stage_us[3] / (1000.0 * n_batches_rounds));
            if (show_profile) {
                for (uint32_t k = 0u; k < (R - 1u); ++k) {
                    const auto &p = tot.draft_step_prof_us[k];
                    const double d = n_batches_rounds;
                    std::printf(
                        "       step%u (µs): eh=%.1f w_rn=%.1f w_wr=%.1f fn=%.1f | "
                        "dsa(qkv=%.1f idx=%.1f rad=%.1f[p01=%.1f,rest=%.1f,ex=%.2f] msk=%.1f "
                        "mqa=%.1f[6d=%.1f(sc=%.1f,q=%.1f,lp=%.1f,sy=%.1f),6e=%.1f] wo=%.1f) | "
                        "moe(pre=%.1f sh=%.1f p1=%.1f p2=%.1f p3=%.1f u=%.1f) | "
                        "lmh(gemv=%.1f top64=%.1f[s1=%.1f,s2=%.1f,ag=%.1f,srt=%.1f])\n",
                        k, p[16] / d, p[12] / d, p[13] / d, p[19] / d, p[3] / d, p[20] / d, p[21] / d, p[27] / d,
                        p[28] / d, p[29] / d, p[22] / d, p[5] / d, p[30] / d, p[0] / d, p[1] / d, p[2] / d, p[11] / d,
                        p[31] / d, p[14] / d, p[6] / d, p[7] / d, p[8] / d, p[9] / d, p[10] / d, p[15] / d, p[17] / d,
                        p[18] / d, p[23] / d, p[24] / d, p[25] / d, p[26] / d);
                }
            }
        }
    }
    return 0;
}

// ============================================================================
// CLI 3: `tt-lab nc-spec-gen` — Stage 4 Batched Continuous Speculative Gen CLI
//        Accepts JSONL prompts (`prompt_ids`/`input_ids`), runs B=1..8 R=1..4
//        lossless Leviathan speculative decoding (dynamic slot refill, up to
//        64K max tokens, stop on `</s>`), and streams JSONL outputs with tau.
// ============================================================================
int run_nc_spec_gen_cli(int argc, char **argv) {
    std::string ttq_path;
    std::string mtp_path;
    std::string draft_lmh_path;
    std::string prompts_jsonl = "";
    std::string out_jsonl = "";
    uint32_t batch_size = 8u;
    uint32_t spec_r = 2u;
    uint32_t max_tokens = 65536u;
    uint32_t max_prompts = 0u;
    uint32_t prompt_offset = 0u;
    uint32_t eos_tok = 2u;
    float temp = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.005f;
    uint32_t top_k = 0u;
    uint64_t seed = 42u;
    bool use_draft_bfp4 = true;
    bool top64_only_opt = true;
    bool resume = false;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        const bool hv = (i + 1 < argc);
        if ((a == "-m" || a == "--model") && hv) {
            ttq_path = argv[++i];
        } else if (a == "--mtp-model" && hv) {
            mtp_path = argv[++i];
        } else if (a == "--draft-lmhead" && hv) {
            draft_lmh_path = argv[++i];
        } else if (a == "--prompts" && hv) {
            prompts_jsonl = argv[++i];
        } else if ((a == "-o" || a == "--out") && hv) {
            out_jsonl = argv[++i];
        } else if ((a == "-b" || a == "--batch") && hv) {
            batch_size = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--spec-r" && hv) {
            spec_r = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--max-tokens" && hv) {
            max_tokens = uint32_t(std::stoul(argv[++i]));
        } else if ((a == "--max-prompts" || a == "--limit") && hv) {
            max_prompts = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--offset" && hv) {
            prompt_offset = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--resume") {
            resume = true;
        } else if (a == "--eos-id" && hv) {
            eos_tok = uint32_t(std::stoul(argv[++i]));
        } else if ((a == "--temp" || a == "--temperature") && hv) {
            temp = std::stof(argv[++i]);
        } else if (a == "--top-p" && hv) {
            top_p = std::stof(argv[++i]);
        } else if (a == "--min-p" && hv) {
            min_p = std::stof(argv[++i]);
        } else if (a == "--top-k" && hv) {
            top_k = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--seed" && hv) {
            seed = std::stoull(argv[++i]);
        } else if (a == "--use-draft-bfp4") {
            use_draft_bfp4 = true;
        } else if (a == "--no-draft-bfp4") {
            use_draft_bfp4 = false;
            draft_lmh_path.clear();
        } else if (a == "--top64-only") {
            top64_only_opt = true;
        } else if (a == "--no-top64-only") {
            top64_only_opt = false;
        } else {
            std::fprintf(stderr, "Unknown nc-spec-gen option: %s\n", a.c_str());
            return 2;
        }
    }

    if (ttq_path.empty() || prompts_jsonl.empty() || out_jsonl.empty()) {
        std::fprintf(stderr, "nc-spec-gen requires --model <model.ttq> --prompts <in.jsonl> --out <out.jsonl>\n");
        return 2;
    }
    if (batch_size == 0u || batch_size > NC_MAX_BATCH || spec_r == 0u || spec_r > 4u) {
        std::fprintf(stderr, "nc-spec-gen: invalid --batch %u (1..8) or --spec-r %u (1..4)\n", batch_size, spec_r);
        return 2;
    }
    if (spec_r == 1u) {
        mtp_path.clear();
        draft_lmh_path.clear();
        use_draft_bfp4 = false;
    } else {
        if (mtp_path.empty()) {
            const auto cand = std::filesystem::path(ttq_path).parent_path() / "nemochonk-nano-mtp-expbfp4.ttq";
            if (std::filesystem::exists(cand)) {
                mtp_path = cand.string();
            } else {
                std::fprintf(stderr, "nc-spec-gen: --spec-r > 1 requires --mtp-model <mtp.ttq>\n");
                return 2;
            }
        }
        if (!use_draft_bfp4) {
            draft_lmh_path.clear();
        } else if (draft_lmh_path.empty()) {
            const auto cand = std::filesystem::path(ttq_path).parent_path() / "nemochonk-nano-lmh-bfp4.ttq";
            if (std::filesystem::exists(cand)) {
                draft_lmh_path = cand.string();
            } else {
                std::fprintf(stderr, "nc-spec-gen: --use-draft-bfp4 requires --draft-lmhead <path>\n");
                return 2;
            }
        }
    }

    auto all_records = load_prompt_records_jsonl(prompts_jsonl, max_prompts, prompt_offset);
    if (all_records.empty()) {
        throw std::runtime_error("nc-spec-gen: no prompts loaded from " + prompts_jsonl);
    }

    std::vector<PromptRecord> records;
    size_t skipped_resumed = 0u;
    if (resume) {
        const auto done_ids = load_completed_ids_jsonl(out_jsonl);
        records.reserve(all_records.size());
        for (auto &rec : all_records) {
            if (done_ids.count(rec.id) != 0u) {
                ++skipped_resumed;
            } else {
                records.push_back(std::move(rec));
            }
        }
        if (records.empty()) {
            std::printf("[nc-spec-gen] Resume: all %zu prompts (offset=%u) already present in %s (nothing to do).\n",
                        skipped_resumed, prompt_offset, out_jsonl.c_str());
            return 0;
        }
    } else {
        records = std::move(all_records);
    }
    const uint32_t eff_b = std::min<uint32_t>(batch_size, uint32_t(records.size()));

    std::FILE *fout = std::fopen(out_jsonl.c_str(), resume ? "ab" : "wb");
    if (!fout) {
        throw std::runtime_error("nc-spec-gen: failed to open output JSONL: " + out_jsonl);
    }

    NcRuntime rt;
    rt.load_and_boot(ttq_path, TtFirmwareBackend::silicon, nullptr, /*load_prefill_weights=*/true, kNumBlocks, mtp_path,
                     draft_lmh_path);

    NcSamplingParams sp{};
    sp.temperature = temp;
    sp.top_p = top_p;
    sp.min_p = min_p;
    sp.top_k = top_k;
    sp.seed = seed;

    NcSpecEngine eng(rt, eff_b, spec_r, sp, use_draft_bfp4, top64_only_opt);
    const uint32_t kv_pps = rt.active_pages_per_slot();
    const uint32_t kv_toks_slot = kv_pps * NC_DSA_PAGE_TOKS;
    std::printf("[nc-spec-gen] Ready: prompts=%zu (offset=%u skipped=%zu) B=%u R=%u kv_pages_per_slot=%u (%u tok/slot) "
                "temp=%.3f top_p=%.3f min_p=%.4f top_k=%u draft_bfp4=%d top64_only=%d resume=%d -> %s\n",
                records.size(), prompt_offset, skipped_resumed, eff_b, spec_r, kv_pps, kv_toks_slot, temp, top_p,
                min_p, top_k, int(use_draft_bfp4), int(top64_only_opt), int(resume), out_jsonl.c_str());
    std::fflush(stdout);
    const auto t_all0 = std::chrono::steady_clock::now();

    struct SlotTrack {
        size_t rec_idx = 0u;
        bool occupied = false;
        std::chrono::steady_clock::time_point t_start{};
    };
    std::vector<SlotTrack> slots(eff_b);
    size_t next_rec = 0u;
    size_t completed = 0u;
    uint64_t total_out_toks = 0u;

    auto write_record = [&](uint32_t u) {
        const auto &st = eng.user(u);
        const auto &rec = records[slots[u].rec_idx];
        const double lat_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - slots[u].t_start).count();
        const uint32_t n_gen = uint32_t(st.generated.size());
        const double tau_u = (st.rounds > 0u) ? (double(n_gen > 0u ? (n_gen - 1u) : 0u) / double(st.rounds)) : 1.0;
        const double tps_u = (lat_ms > 0.0) ? (double(n_gen) / (lat_ms * 1e-3)) : 0.0;

        yyjson_mut_doc *mdoc = yyjson_mut_doc_new(nullptr);
        yyjson_mut_val *mroot = yyjson_mut_obj(mdoc);
        yyjson_mut_doc_set_root(mdoc, mroot);
        yyjson_mut_obj_add_str(mdoc, mroot, "id", rec.id.c_str());
        yyjson_mut_obj_add_uint(mdoc, mroot, "prompt_len", rec.prompt_ids.size());
        yyjson_mut_val *garr = yyjson_mut_arr(mdoc);
        for (uint32_t tk : st.generated) {
            yyjson_mut_arr_add_uint(mdoc, garr, tk);
        }
        yyjson_mut_obj_add_val(mdoc, mroot, "generated_ids", garr);
        yyjson_mut_obj_add_uint(mdoc, mroot, "num_tokens", n_gen);
        yyjson_mut_obj_add_str(mdoc, mroot, "stop_reason", st.stop_reason.empty() ? "length" : st.stop_reason.c_str());
        yyjson_mut_obj_add_uint(mdoc, mroot, "rounds", st.rounds);
        yyjson_mut_obj_add_real(mdoc, mroot, "tau", tau_u);
        yyjson_mut_obj_add_real(mdoc, mroot, "latency_ms", lat_ms);
        yyjson_mut_obj_add_real(mdoc, mroot, "tok_per_s", tps_u);
        size_t jlen = 0u;
        char *jstr = yyjson_mut_write(mdoc, 0, &jlen);
        if (jstr) {
            std::fwrite(jstr, 1u, jlen, fout);
            std::fputc('\n', fout);
            std::fflush(fout);
            std::free(jstr);
        }
        yyjson_mut_doc_free(mdoc);
        total_out_toks += n_gen;
        ++completed;
    };

    // Fill initial batch
    for (uint32_t u = 0u; u < eff_b && next_rec < records.size(); ++u) {
        const size_t ri = next_rec++;
        slots[u].rec_idx = ri;
        slots[u].occupied = true;
        slots[u].t_start = std::chrono::steady_clock::now();
        eng.refill_user_prefill(u, records[ri].prompt_ids, seed + uint64_t(records[ri].orig_idx) * 1000003ull, eos_tok,
                                max_tokens);
    }

    NcSpecRoundMetrics tot{};
    while (completed < records.size()) {
        // Flush any finished slots and immediately refill from queue
        bool any_active = false;
        for (uint32_t u = 0u; u < eff_b; ++u) {
            while (slots[u].occupied && eng.user(u).done) {
                write_record(u);
                if (next_rec < records.size()) {
                    const size_t ri = next_rec++;
                    slots[u].rec_idx = ri;
                    slots[u].occupied = true;
                    slots[u].t_start = std::chrono::steady_clock::now();
                    eng.refill_user_prefill(u, records[ri].prompt_ids,
                                            seed + uint64_t(records[ri].orig_idx) * 1000003ull, eos_tok, max_tokens);
                } else {
                    slots[u].occupied = false;
                    break;
                }
            }
            if (slots[u].occupied && !eng.user(u).done) {
                any_active = true;
            }
        }
        if (!any_active) {
            break;
        }
        eng.step_round(tot, eos_tok, max_tokens, /*skip_done=*/true);
    }

    std::fclose(fout);
    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();
    const double avg_tau = double(tot.total_emitted) / double(std::max<uint64_t>(1u, tot.rounds));
    const double agg_tps = (wall_s > 0.0) ? (double(total_out_toks) / wall_s) : 0.0;
    const uint64_t fb_rows = tot.draft_sampler_stats.tail_fallback_rows + tot.target_sampler_stats.tail_fallback_rows;
    const uint64_t tot_rows = tot.draft_sampler_stats.total_rows + tot.target_sampler_stats.total_rows;
    std::printf("[nc-spec-gen] Done: prompts=%zu B=%u R=%u total_tokens=%lu avg_tau=%.3f wall=%.2fs agg=%.1f tok/s "
                "tail_fb=%lu/%lu -> %s\n",
                completed, eff_b, spec_r, (unsigned long)total_out_toks, avg_tau, wall_s, agg_tps,
                (unsigned long)fb_rows, (unsigned long)tot_rows, out_jsonl.c_str());
    return 0;
}

} // namespace nc
