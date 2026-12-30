// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct InkHandle InkHandle;

typedef struct InkStepStats {
    double wall_ms;
    double dev_ms;
    double attn_ms;
    double moe_gu_ms;
    double moe_dn_ms;
    double glue_ms;
    double lmh_ms;
} InkStepStats;

typedef struct InkSpecStats {
    double total_ms;
    double draft_ms;
    double verify_ms;
    double commit_ms;
    double ctx_ms;
    uint32_t total_emitted;
    uint32_t total_drafted;
    InkStepStats verify_detail;
} InkSpecStats;

InkHandle *ink_open(const char *inkq_path, uint32_t max_kv_blocks, uint32_t max_slots);
InkHandle *ink_open_ex(const char *inkq_path, uint32_t max_kv_blocks, uint32_t max_slots, const char *mtp_path);
void ink_close(InkHandle *h);

uint32_t ink_num_layers(const InkHandle *h);
uint32_t ink_vocab_size(const InkHandle *h);
uint32_t ink_max_kv_blocks(const InkHandle *h);
uint32_t ink_max_slots(const InkHandle *h);
int ink_has_mtp(const InkHandle *h);
double ink_startup_ms(const InkHandle *h);

void ink_reset_slot(InkHandle *h, uint32_t slot);
void ink_set_page_table(InkHandle *h, uint32_t slot, const uint16_t *phys_blocks, uint32_t num_blocks);

int ink_prefill(InkHandle *h, uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                uint32_t *out_argmax_id, float *out_argmax_val, float *out_logits, int skip_lmhead,
                InkStepStats *out_stats);

int ink_prefill_with_mtp(InkHandle *h, uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens,
                         uint32_t start_pos, uint32_t *out_argmax_id, float *out_argmax_val, float *out_logits,
                         int skip_lmhead, InkStepStats *out_stats);

int ink_decode_step(InkHandle *h, uint32_t B, const uint32_t *slot_ids, const uint32_t *token_ids,
                    const uint32_t *positions, uint32_t *out_argmax_ids, float *out_argmax_vals,
                    float *out_logits, int skip_lmhead, InkStepStats *out_stats);
uint32_t ink_dim(const InkHandle *h);
int ink_read_last_hidden(InkHandle *h, float *out_h);

int ink_spec_step_batch(InkHandle *h, uint32_t U, const uint32_t *slot_ids, const uint32_t *anchor_ids,
                        const uint32_t *positions, uint32_t k_draft, uint32_t *out_emitted_flat,
                        uint32_t *out_n_emitted, InkSpecStats *out_stats);

#ifdef __cplusplus
}
#endif
