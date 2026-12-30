// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Host-side bare-metal runtime for Muse-Glimmer-1.5-30B on 1x Blackhole P150.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gl_dec_common.h"
#include "gl_spec.h"
#include "tt_qb2_session.h"

namespace gl {

struct DecodeStepStats {
    double wall_ms = 0.0;
    double device_ms = 0.0;
    uint32_t cycles = 0u;
    double stage_ms[7]{}; // norm, qkvg, attn, o_proj, mlp_gu, mlp_down, lm_head
};

class GlimmerRuntime {
  public:
    GlimmerRuntime() = default;
    ~GlimmerRuntime();

    GlimmerRuntime(const GlimmerRuntime &) = delete;
    GlimmerRuntime &operator=(const GlimmerRuntime &) = delete;

    // Open 1x P150, load GLQ weights (+ optional DFlash2 drafter GLQ) to GDDR6, boot 120-core firmware.
    void open(const std::string &glq_path, uint32_t max_kv_blocks = 2048u, const std::string &dflash_glq_path = "");
    void close();

    bool is_open() const {
        return open_;
    }

    bool has_dflash() const {
        return dflash_desc_.enabled != 0u;
    }

    const GlqHeader &header() const {
        return reader_->header();
    }

    uint32_t num_layers() const {
        return num_layers_;
    }

    uint32_t max_kv_blocks() const {
        return max_kv_blocks_;
    }

    double startup_ms() const {
        return startup_ms_;
    }

    // Ping all 120 cores and verify live round-trip.
    double ping();

    // Update page table for slot `slot_idx` (0..31). `block_ids` holds logical->physical block IDs.
    void set_page_table(uint32_t slot_idx, const uint16_t *block_ids, uint32_t num_blocks,
                        uint32_t stride_u16 = 2048u);

    // Run standalone MVMUL verification on P150 for a weight entry (e.g. "L0.qkvg", "L0.o_proj", "L0.mlp_down").
    // Compares P150 output against exact CPU FP32 dot product over unpacked BFP8/BFP4 strips.
    bool verify_mvmul_entry(const std::string &entry_name, uint32_t m_rows, double &out_rel_rms, double &out_ms);

    // Run 1 decode step for `m_rows` (1..32) slots simultaneously.
    // `token_ids[r]`, `pos[r]`, `seq_len[r]` for r in [0..m_rows-1].
    // Returns top-1 token IDs in `out_tokens[0..m_rows-1]` and optional full logits / top-64 / hidden state.
    DecodeStepStats decode_step(uint32_t m_rows, const uint32_t *token_ids, const uint32_t *pos,
                                const uint32_t *seq_len, uint32_t *out_tokens, float *out_top1_logits = nullptr,
                                float *out_full_logits = nullptr, float *out_hidden = nullptr,
                                uint32_t layer_start = 0u, uint32_t layer_count = 0u, bool write_kv = true,
                                bool run_lm_head = true, bool causal_prefill = false, bool capture_taps = false,
                                GlTop16Entry *out_top64 = nullptr, uint32_t b32_pt_stride_u16 = 2048u);

    // Read final pre-LM-head normed hidden state [GL_DIM] FP32 from Core 0 L1 (after m_rows=1 decode_step).
    void read_last_hidden(float *out_h);

    // Causal prefill of `num_tokens` starting at `start_pos` using `block_ids` on slot 0 (chunks of 8 tokens/step).
    // Returns last token's top-1 token id (and optional full logits of the last token) + total prefill ms.
    double prefill_tokens(const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                          const uint16_t *block_ids, uint32_t num_blocks, uint32_t &out_last_top1,
                          float *out_last_logits = nullptr, bool run_final_lm_head = true,
                          bool capture_dflash_ctx = false, int dflash_batch_slot = -1);

    // DFlash2 speculative decoding primitives
    double dflash_append_ctx(uint32_t c_rows, const uint32_t *pos, uint32_t pf64_row_off = 0u, bool from_pf64 = false);
    double dflash_append_ctx_batch(uint32_t m_rows, const uint8_t *slot_ids, const uint32_t *pos,
                                   const uint32_t *src_tap_rows, bool from_pf64 = true);
    double prefill_chunk_64(const uint32_t *token_ids, uint32_t C, uint32_t start_pos, uint32_t &out_last_top1,
                            float *out_last_logits, bool run_lm_head, bool capture_taps,
                            DecodeStepStats *out_stats = nullptr);
    double dflash_propose_7(uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len, uint32_t out_drafts[7],
                            float *out_hidden_8 = nullptr);
    double dflash_propose_15(uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len, uint32_t out_drafts[15],
                             float *out_hidden_16 = nullptr);
    double dflash_propose_batch(uint32_t B, uint32_t block_size, const uint32_t *anchor_ids, const uint32_t *anchor_pos,
                                const uint32_t *ctx_lens, uint32_t *out_drafts,
                                const uint8_t *ring_slots = nullptr);
    void dflash_spec_step(uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len, const uint16_t *block_ids,
                          uint32_t num_blocks, uint32_t out_emitted[8], uint32_t &out_n_emitted, double &out_draft_ms,
                          double &out_verify_ms, double &out_ctx_ms);
    void dflash_spec_step_ex(uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len, const uint16_t *block_ids,
                             uint32_t num_blocks, uint32_t block_size, uint32_t *out_emitted, uint32_t &out_n_emitted,
                             double &out_draft_ms, double &out_verify_ms, double &out_ctx_ms);
    void dflash_spec_step_batch(uint32_t B, uint32_t block_size, const uint32_t *anchor_ids, const uint32_t *anchor_pos,
                                const uint32_t *ctx_lens, const uint16_t *const *block_ids, const uint32_t *num_blocks,
                                uint32_t *out_emitted, uint32_t *out_n_emitted, double &out_draft_ms,
                                double &out_verify_ms, double &out_ctx_ms, const uint8_t *ring_slots = nullptr);

    // Exact FP32 CPU reference forward on the loaded GLQ weights for layer-by-layer parity checks.
    void cpu_ref_forward(const std::vector<uint32_t> &tokens, uint32_t num_layers_eval,
                         std::vector<float> &out_last_hidden, std::vector<float> &out_last_logits);

  private:
    void load_weights_to_dram();
    void boot_decode_firmware();
    uint32_t launch_cmd_and_wait(GlDecCmd &cmd, double timeout_s = 30.0);

    bool open_ = false;
    std::unique_ptr<GlqReader> reader_;
    const uint16_t *emb_bf16_ = nullptr;
    TtQb2Session sess_;

    uint32_t num_layers_ = 0u;
    uint32_t max_kv_blocks_ = 0u;
    double startup_ms_ = 0.0;
    uint32_t cmd_seq_ = 0u;

    // DRAM allocations (per-bank offsets identical across banks 0..7 for striped weights & KV!)
    uint32_t scratch_dram_addr_ = 0u;
    uint32_t norm_final_dram_ = 0u;
    uint32_t lmhead_dram_ = 0u;
    uint32_t lmhead_bfp4_dram_ = 0u;
    uint32_t kv_dram_base_ = 0u;
    uint32_t kv_block_stride_ = 0u;

    struct PromptCopyDrafter {
        static constexpr uint32_t kLeast = 8u;
        static constexpr uint32_t kMost = 32u;
        static constexpr uint32_t kPlaces = 32u;
        static constexpr uint64_t kMul = 0x9E3779B97F4A7C15ULL;

        std::vector<uint32_t> text;
        std::vector<uint32_t> prev_pos;
        std::unordered_map<uint64_t, uint32_t> newest;
        uint64_t hash = 0ULL;
        uint64_t out_pow = 0ULL;

        PromptCopyDrafter() {
            uint64_t p = 1ULL;
            for (uint32_t i = 0u; i < kLeast; ++i) p *= kMul;
            out_pow = p;
        }

        void reset() {
            text.clear();
            prev_pos.clear();
            newest.clear();
            hash = 0ULL;
        }

        void add(const uint32_t *toks, uint32_t n) {
            for (uint32_t i = 0u; i < n; ++i) {
                const uint32_t t = toks[i];
                const uint64_t sub = (text.size() >= kLeast) ? (uint64_t(text[text.size() - kLeast]) * out_pow) : 0ULL;
                hash = hash * kMul + uint64_t(t) - sub;
                text.push_back(t);
                uint32_t prev = 0u;
                if (text.size() >= kLeast) {
                    auto it = newest.find(hash);
                    if (it != newest.end()) prev = it->second;
                    newest[hash] = uint32_t(text.size());
                }
                prev_pos.push_back(prev);
            }
        }

        bool propose(uint32_t anchor_id, uint32_t *out, uint32_t limit) const {
            if (text.size() + 1u < kLeast || limit == 0u) return false;
            const uint64_t sub = (text.size() >= kLeast) ? (uint64_t(text[text.size() - kLeast]) * out_pow) : 0ULL;
            const uint64_t h = hash * kMul + uint64_t(anchor_id) - sub;
            auto it = newest.find(h);
            if (it == newest.end()) return false;
            const uint32_t n_hist = uint32_t(text.size());
            uint32_t best_len = 0u, best_end = 0u;
            uint32_t cur = it->second;
            for (uint32_t tries = 0u; cur > 0u && tries < kPlaces; ++tries) {
                if (cur < n_hist && text[cur - 1u] == anchor_id) {
                    uint32_t m = 1u;
                    const uint32_t max_m = std::min({cur, n_hist + 1u, kMost});
                    while (m < max_m && text[cur - 1u - m] == text[n_hist - m]) ++m;
                    if (m >= kLeast && m > best_len) {
                        best_len = m;
                        best_end = cur;
                        if (best_len >= kMost) break;
                    }
                }
                cur = prev_pos[cur - 1u];
            }
            if (best_len < kLeast || best_end + 4u > n_hist) return false;
            for (uint32_t i = 0u; i < limit; ++i) {
                out[i] = (best_end + i < n_hist) ? text[best_end + i] : text[n_hist - 1u];
            }
            return true;
        }
    };

    PromptCopyDrafter copy_drafter_;

    GlLayerDesc layers_[GL_NUM_LAYERS]{};
    GlDflashDesc dflash_desc_{};
    std::unique_ptr<GlqReader> dflash_reader_;
    std::vector<float> sel_hidden_proj_; // [256, 6656] FP32
    std::vector<uint16_t> sel_pred_cb_;  // [202048, 256] BF16
    std::vector<uint16_t> sel_succ_cb_;  // [202048, 256] BF16
    std::vector<float> inv_freq_;
    std::vector<float> pf_x_in_buf_;
    std::vector<float> pf_rcos_buf_;
    std::vector<float> pf_rsin_buf_;
};

} // namespace gl
