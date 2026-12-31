// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// 1-chip Blackhole P150 bare-metal runtime for Qwen4-35B-A3B.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "q4_dec_common.h"
#include "q4_spec.h"
#include "tt_qb2_session.h"

namespace q4 {

struct DecodeStepStats {
    double wall_ms = 0.0;
    double dev_ms = 0.0;
    double hc_ms = 0.0;
    double ple_ms = 0.0;
    double gdn_ms = 0.0;
    double fa_ms = 0.0;
    double moe_gu_ms = 0.0;
    double moe_dn_ms = 0.0;
    double lmh_ms = 0.0;
    double misc_ms = 0.0;
    double sub_ms[16]{};
};

struct DFlashStepStats {
    double total_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double commit_ms = 0.0;
    double append_ms = 0.0;
    uint32_t n_accepted = 0u;
    DecodeStepStats verify_detail{};
};

class Qwen4Runtime {
  public:
    Qwen4Runtime() = default;
    ~Qwen4Runtime();

    Qwen4Runtime(const Qwen4Runtime &) = delete;
    Qwen4Runtime &operator=(const Qwen4Runtime &) = delete;

    void open(const std::string &q4q_path,
              const std::string &ple_int8_dir = "/var/tmp/qwen4-35b-a3b/ple_int8",
              uint32_t max_kv_blocks = 2048u, uint32_t max_slots = 8u, bool ple_use_mmap = false,
              const std::string &dflash_q4q_path = "");
    void close();

    bool is_open() const { return open_; }
    bool has_dflash() const { return dflash_desc_.enabled != 0u; }
    uint32_t num_layers() const { return num_layers_; }
    uint32_t num_cores() const { return num_cores_; }
    uint32_t max_kv_blocks() const { return max_kv_blocks_; }
    uint32_t max_slots() const { return max_slots_; }
    double boot_ms() const { return startup_ms_; }

    double ping();
    void reset_slot(uint32_t slot_id);
    void set_page_table(uint32_t slot_id, const uint16_t *phys_blocks, uint32_t n_blocks);

    DecodeStepStats decode_step(uint32_t M, const uint32_t *slot_ids, const uint32_t *token_ids,
                                const uint32_t *positions, uint32_t *out_argmax, float *out_argmax_val,
                                float *out_logits = nullptr, bool skip_lm_head = false,
                                float *out_layer_norms = nullptr, bool capture_taps = false);

    // Read final pre-LM-head normed hidden state [M, 2048] FP32 from Core 0 L1 (after decode_step with M<=8).
    void read_last_hidden(uint32_t M, float *out_h);

    DecodeStepStats prefill_tokens(uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens,
                                   uint32_t start_pos, uint32_t *out_argmax, float *out_argmax_val,
                                   float *out_logits = nullptr, bool skip_lm_head = false);

    DecodeStepStats prefill_tokens_with_taps(uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens,
                                             uint32_t start_pos, uint32_t *out_argmax, float *out_argmax_val,
                                             float *out_logits = nullptr, bool skip_lm_head = false);

    // RadixArk DFlash-2 speculative decoding primitives
    double dflash_append_ctx(uint32_t c_rows, const uint32_t *positions, uint32_t slot_id = 0u,
                             uint32_t b32_row_off = 0xFFFFFFFFu, bool from_pf = false);
    double dflash_propose_7(uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len, uint32_t out_drafts[7],
                            uint32_t slot_id = 0u, float *out_probs = nullptr);
    double dflash_propose_pair_3(uint32_t slot0, uint32_t anchor0, uint32_t pos0, uint32_t ctx0, uint32_t out0[3],
                                 uint32_t slot1, uint32_t anchor1, uint32_t pos1, uint32_t ctx1, uint32_t out1[3]);
    void dflash_spec_step(uint32_t slot_id, uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                          uint32_t out_accepted[8], uint32_t *out_n_accepted, DFlashStepStats *out_stats = nullptr,
                          uint32_t max_k = 7u);
    void dflash_spec_step_batch(uint32_t B, const uint32_t *slot_ids, const uint32_t *anchor_ids,
                                const uint32_t *anchor_pos, const uint32_t *ctx_lens, uint32_t k_draft,
                                uint32_t *out_emitted_flat, uint32_t *out_n_emitted,
                                DFlashStepStats *out_stats = nullptr);

  private:
    void load_weights_to_dram();
    void boot_decode_firmware();
    uint32_t launch_cmd_and_wait(Q4DecCmd &cmd, double timeout_s = 10.0);

    TtQb2Session sess_;
    std::unique_ptr<Q4qReader> reader_;
    std::unique_ptr<Q4qReader> dflash_reader_;
    HostPleTable ple_;
    const uint16_t *emb_bf16_ = nullptr;
    bool open_ = false;

    uint32_t num_layers_ = 0u;
    uint32_t num_gdn_layers_ = 0u;
    uint32_t num_fa_layers_ = 0u;
    uint32_t num_cores_ = 0u;
    uint32_t max_kv_blocks_ = 2048u;
    uint32_t max_slots_ = 8u;
    double startup_ms_ = 0.0;
    uint32_t cmd_seq_ = 0u;

    uint32_t scratch_dram_addr_ = 0u;
    uint32_t lmhead_dram_ = 0u;
    uint32_t lmhead_bfp4_dram_ = 0u;
    uint32_t lmhead_fmt_ = Q4_WFMT_BFP8;
    uint32_t lmhead_sb_ = 0u;
    uint32_t fhc_norm_dram_ = 0u;
    uint32_t fhc_w_down_dram_ = 0u;
    uint32_t fhc_w_up_dram_ = 0u;

    uint32_t kv_dram_base_ = 0u;
    uint32_t kv_block_stride_ = 0u;
    uint32_t gdn_state_base_ = 0u;
    uint32_t gdn_slot_stride_ = 0u;
    uint32_t gdn_conv_base_ = 0u;
    uint32_t gdn_conv_slot_stride_ = 0u;
    uint32_t ple_conv_base_ = 0u;
    uint32_t gdn_rb_state_base_ = 0u;
    uint32_t gdn_rb_conv_base_ = 0u;
    uint32_t ple_rb_conv_base_ = 0u;

    // RapidTT-inspired O(1) rolling-hash prompt-copy n-gram drafter (0 ms drafter cost on code/RAG/edits!)
    struct PromptCopyDrafter {
        static constexpr uint32_t kLeast = 8u;
        static constexpr uint32_t kMost  = 32u;
        static constexpr uint32_t kPlaces = 32u;
        static constexpr uint64_t kMul   = 0x9E3779B97F4A7C15ULL;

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
                    newest[hash] = uint32_t(text.size()); // 1-based end index
                }
                prev_pos.push_back(prev);
            }
        }

        // Propose `limit` draft tokens following `anchor_id` (which is NOT yet appended to `text`).
        // Returns true if a >= kLeast suffix match with >= 4 continuation tokens was found.
        bool propose(uint32_t anchor_id, uint32_t *out, uint32_t limit) const {
            if (text.size() + 1u < kLeast || limit == 0u) return false;
            const uint64_t sub = (text.size() >= kLeast) ? (uint64_t(text[text.size() - kLeast]) * out_pow) : 0ULL;
            const uint64_t h = hash * kMul + uint64_t(anchor_id) - sub;
            auto it = newest.find(h);
            if (it == newest.end()) return false;

            const uint32_t n_hist = uint32_t(text.size());
            uint32_t best_len = 0u;
            uint32_t best_end = 0u;
            uint32_t cur = it->second;
            for (uint32_t tries = 0u; cur > 0u && tries < kPlaces; ++tries) {
                if (cur < n_hist) { // need at least 1 continuation token after `cur`
                    if (text[cur - 1u] == anchor_id) {
                        uint32_t m = 1u;
                        const uint32_t max_m = std::min({cur, n_hist + 1u, kMost});
                        while (m < max_m && text[cur - 1u - m] == text[n_hist - m]) ++m;
                        if (m >= kLeast && m > best_len) {
                            best_len = m;
                            best_end = cur;
                            if (best_len >= kMost) break;
                        }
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

    Q4LayerDesc layers_[Q4_NUM_LAYERS]{};
    Q4DflashDesc dflash_desc_{};
    std::vector<std::array<uint32_t, 2>> ple_hist_;
    std::vector<uint32_t> df_ctx_start_;
    std::vector<PromptCopyDrafter> copy_drafters_;
    std::vector<float> inv_freq_;
    std::vector<float> df_inv_freq_;
    std::vector<float> sel_hidden_proj_;
    std::vector<uint16_t> sel_pred_cb_;
    std::vector<uint16_t> sel_succ_cb_;
};

} // namespace q4
