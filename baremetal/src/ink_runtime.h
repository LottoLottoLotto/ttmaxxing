// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// 1-chip Blackhole P150 bare-metal runtime for Inkling-2-Mini.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ink_dec_common.h"
#include "ink_spec.h"
#include "tt_qb2_session.h"

namespace ink {

struct DecodeStepStats {
    double wall_ms = 0.0;
    double dev_ms = 0.0;
    double attn_ms = 0.0;
    double moe_gu_ms = 0.0;
    double moe_dn_ms = 0.0;
    double glue_ms = 0.0;
    double lmh_ms = 0.0;
};

struct SpecStepStats {
    double total_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double commit_ms = 0.0;
    double ctx_ms = 0.0;
    uint32_t total_emitted = 0u;
    uint32_t total_drafted = 0u;
    DecodeStepStats verify_detail{};
};

class Inkling2Runtime {
  public:
    Inkling2Runtime() = default;
    ~Inkling2Runtime();

    Inkling2Runtime(const Inkling2Runtime &) = delete;
    Inkling2Runtime &operator=(const Inkling2Runtime &) = delete;

    void open(const std::string &inkq_path, uint32_t max_kv_blocks = 2048u, uint32_t max_slots = 4u,
              const std::string &mtp_path = "");
    void close();

    bool is_open() const { return open_; }
    bool has_mtp() const { return mtp_cfg_.has_mtp != 0u; }
    uint32_t num_cores() const { return num_cores_; }
    uint32_t max_kv_blocks() const { return max_kv_blocks_; }
    uint32_t max_slots() const { return max_slots_; }
    double boot_ms() const { return startup_ms_; }

    double ping();
    void reset_slot(uint32_t slot_id);
    void set_page_table(uint32_t slot_id, const uint16_t *phys_blocks, uint32_t n_blocks);

    DecodeStepStats decode_step_b1(uint32_t slot_id, uint32_t token_id, uint32_t pos,
                                   uint32_t *out_argmax, float *out_argmax_val,
                                   float *out_logits = nullptr, bool skip_lm_head = false,
                                   float *out_app_hidden = nullptr);

    // Read final pre-LM-head normed hidden state [INK_DIM] FP32 from Core 0 L1 (after decode_step_b1).
    void read_last_hidden(float *out_h);

    DecodeStepStats prefill_tokens(uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens,
                                   uint32_t start_pos, uint32_t *out_argmax, float *out_argmax_val,
                                   float *out_logits = nullptr, bool skip_lm_head = false,
                                   bool capture_mtp_ctx = false);

    DecodeStepStats decode_step_batch(uint32_t B, const uint32_t *slot_ids, const uint32_t *token_ids,
                                      const uint32_t *positions, uint32_t *out_argmax, float *out_argmax_val,
                                      bool causal_single_seq = false, bool skip_lm_head = false);

    SpecStepStats spec_step_batch(uint32_t U, const uint32_t *slot_ids, const uint32_t *anchor_ids,
                                  const uint32_t *positions, uint32_t k_draft,
                                  uint32_t *out_emitted_flat, uint32_t *out_n_emitted);

  private:
    void load_weights_to_dram();
    void boot_decode_firmware();
    uint32_t launch_cmd_and_wait(InkDecCmd &cmd, double timeout_s = 15.0);

    TtQb2Session sess_;
    InkqFile file_;
    InkqFile mtp_file_;
    const uint16_t *emb_bf16_ = nullptr;
    bool open_ = false;

    uint32_t num_cores_ = 0u;
    uint32_t max_kv_blocks_ = 2048u;
    uint32_t max_slots_ = 4u;
    double startup_ms_ = 0.0;
    uint32_t cmd_seq_ = 0u;

    uint32_t scratch_dram_addr_ = 0u;
    uint32_t full_kv_base_ = 0u;
    uint32_t swa_kv_base_ = 0u;
    uint32_t conv_state_base_ = 0u;
    uint32_t final_norm_dram_ = 0u;
    uint32_t output_res_q_dram_ = 0u;
    uint32_t msg_queries_dram_ = 0u;
    uint32_t lmhead_dram_ = 0u;

    InkLayerDesc layers_[INK_NUM_LAYERS]{};
    InkMtpCfg mtp_cfg_{};
};

} // namespace ink
