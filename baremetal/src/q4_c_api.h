// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Q4Handle Q4Handle;

typedef struct Q4StepStats {
    double wall_ms;
    double dev_ms;
    double hc_ms;
    double ple_ms;
    double gdn_ms;
    double fa_ms;
    double moe_gu_ms;
    double moe_dn_ms;
    double lmh_ms;
    double misc_ms;
    double sub_ms[16];
} Q4StepStats;

typedef struct Q4DFlashStats {
    double total_ms;
    double draft_ms;
    double verify_ms;
    double commit_ms;
    double append_ms;
    uint32_t n_accepted;
    Q4StepStats verify_detail;
} Q4DFlashStats;

Q4Handle *q4_open(const char *q4q_path, const char *ple_dir, uint32_t max_kv_blocks, uint32_t max_slots,
                  int ple_mmap);
Q4Handle *q4_open_ex(const char *q4q_path, const char *ple_dir, uint32_t max_kv_blocks, uint32_t max_slots,
                     int ple_mmap, const char *dflash_q4q_path);
void q4_close(Q4Handle *h);
uint32_t q4_num_layers(const Q4Handle *h);
uint32_t q4_vocab_size(const Q4Handle *h);
uint32_t q4_max_kv_blocks(const Q4Handle *h);
int q4_has_dflash(const Q4Handle *h);
double q4_startup_ms(const Q4Handle *h);
void q4_reset_slot(Q4Handle *h, uint32_t slot);
void q4_set_page_table(Q4Handle *h, uint32_t slot, const uint16_t *phys_blocks, uint32_t num_blocks);
int q4_decode_step(Q4Handle *h, uint32_t M, const uint32_t *slot_ids, const uint32_t *token_ids,
                   const uint32_t *positions, uint32_t *out_argmax_ids, float *out_argmax_vals,
                   float *out_logits, int skip_lmhead, float *out_layer_norms, Q4StepStats *out_stats);
int q4_read_last_hidden(Q4Handle *h, uint32_t M, float *out_h);
int q4_decode_step_taps(Q4Handle *h, uint32_t M, const uint32_t *slot_ids, const uint32_t *token_ids,
                        const uint32_t *positions, uint32_t *out_argmax_ids, float *out_argmax_vals,
                        int skip_lmhead, int capture_taps, Q4StepStats *out_stats);
int q4_prefill(Q4Handle *h, uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
               uint32_t *out_argmax_id, float *out_argmax_val, float *out_logits, int skip_lmhead,
               Q4StepStats *out_stats);
int q4_prefill_with_taps(Q4Handle *h, uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens,
                         uint32_t start_pos, uint32_t *out_argmax_id, float *out_argmax_val, float *out_logits,
                         int skip_lmhead, Q4StepStats *out_stats);
int q4_dflash_append_ctx(Q4Handle *h, uint32_t c_rows, const uint32_t *positions, double *out_ms);
int q4_dflash_append_ctx_slot(Q4Handle *h, uint32_t slot_id, uint32_t c_rows, const uint32_t *positions,
                              double *out_ms);
int q4_dflash_spec_step(Q4Handle *h, uint32_t slot_id, uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                        uint32_t *out_accepted, uint32_t *out_n_accepted, Q4DFlashStats *out_stats);
int q4_dflash_spec_step_batch(Q4Handle *h, uint32_t B, const uint32_t *slot_ids, const uint32_t *anchor_ids,
                              const uint32_t *anchor_pos, const uint32_t *ctx_lens, uint32_t k_draft,
                              uint32_t *out_emitted_flat, uint32_t *out_n_emitted, Q4DFlashStats *out_stats);

#ifdef __cplusplus
}
#endif
