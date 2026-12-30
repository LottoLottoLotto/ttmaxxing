// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Stable C11 ABI for the bare-metal Muse-Glimmer-1.5-30B P150 inference runtime (consumed by ttmx via ctypes).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *glimmer_handle_t;

glimmer_handle_t glimmer_open(const char *glq_path, uint32_t max_kv_blocks, char *err_buf, size_t err_cap);
glimmer_handle_t glimmer_open_ex(const char *glq_path, const char *dflash_glq_path, uint32_t max_kv_blocks,
                                 char *err_buf, size_t err_cap);
void glimmer_close(glimmer_handle_t h);

uint32_t glimmer_num_layers(glimmer_handle_t h);
uint32_t glimmer_vocab_size(glimmer_handle_t h);
uint32_t glimmer_max_kv_blocks(glimmer_handle_t h);
int glimmer_has_dflash(glimmer_handle_t h);
double glimmer_startup_ms(glimmer_handle_t h);

// Causal prefill of `num_tokens` tokens starting at `start_pos` using physical KV block IDs `block_ids[0..num_blocks-1]`.
// If `run_lm_head` != 0, writes last token's greedy argmax to `*out_top1` and (if `return_logits` != 0)
// writes `glimmer_vocab_size(h)` float32 logits to `out_logits`.
// Returns 0 on success, -1 on error (with message in err_buf).
int glimmer_prefill(glimmer_handle_t h, const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                    const uint16_t *block_ids, uint32_t num_blocks, int run_lm_head, int return_logits,
                    uint32_t *out_top1, float *out_logits, double *out_ms, char *err_buf, size_t err_cap);

// Same as glimmer_prefill with explicit `capture_dflash_ctx` toggle (populates DFlash2 ring KV on last 2048 tokens).
int glimmer_prefill_ex(glimmer_handle_t h, const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                       const uint16_t *block_ids, uint32_t num_blocks, int run_lm_head, int return_logits,
                       int capture_dflash_ctx, uint32_t *out_top1, float *out_logits, double *out_ms, char *err_buf,
                       size_t err_cap);

// Same as glimmer_prefill_ex with explicit `dflash_batch_slot` (-1 = solo 2K ring, 0..7 = batched 512-tok ring slot).
int glimmer_prefill_slot(glimmer_handle_t h, const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                         const uint16_t *block_ids, uint32_t num_blocks, int run_lm_head, int return_logits,
                         int capture_dflash_ctx, int dflash_batch_slot, uint32_t *out_top1, float *out_logits,
                         double *out_ms, char *err_buf, size_t err_cap);

// Single-user DFlash2 speculative step: drafts 7 tokens, verifies 8 rows causally, commits accepted tokens to ring KV.
// Emits 1..8 greedy-exact tokens into `out_emitted[0..*out_n_emitted-1]`.
int glimmer_dflash_spec_step(glimmer_handle_t h, uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                             const uint16_t *block_ids, uint32_t num_blocks, uint32_t out_emitted[8],
                             uint32_t *out_n_emitted, double *out_draft_ms, double *out_verify_ms, double *out_ctx_ms,
                             char *err_buf, size_t err_cap);

// Variable block_size (8 or 16) DFlash2 speculative step: emits 1..block_size greedy-exact tokens.
int glimmer_dflash_spec_step_ex(glimmer_handle_t h, uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                                const uint16_t *block_ids, uint32_t num_blocks, uint32_t block_size,
                                uint32_t *out_emitted, uint32_t *out_n_emitted, double *out_draft_ms,
                                double *out_verify_ms, double *out_ctx_ms, char *err_buf, size_t err_cap);

// Batched multi-user (B=1..8, B*block_size<=32) DFlash2 speculative step across distinct users!
// `ring_slots[0..B-1]` names each user's persistent batch ring slot (0..7).
// `out_emitted` is row-major `[B, block_size]`, `out_n_emitted[0..B-1]` gives emitted count per user.
int glimmer_dflash_spec_step_batch(glimmer_handle_t h, uint32_t B, uint32_t block_size, const uint8_t *ring_slots,
                                   const uint32_t *anchor_ids, const uint32_t *anchor_pos, const uint32_t *ctx_lens,
                                   const uint16_t *block_tables_flat, const uint32_t *block_counts, uint32_t pt_stride,
                                   uint32_t *out_emitted, uint32_t *out_n_emitted, double *out_draft_ms,
                                   double *out_verify_ms, double *out_ctx_ms, char *err_buf, size_t err_cap);

// Simultaneous decode step for `m_rows` (1..32) independent sequences.
// `block_tables_flat` is row-major `[m_rows, pt_stride]` where row `r` uses `block_counts[r]` entries.
// Writes greedy argmax for each row to `out_top1[0..m_rows-1]` and (if `return_logits` != 0 && m_rows <= 8)
// writes `[m_rows, vocab_size]` float32 logits to `out_logits`.
// Returns 0 on success, -1 on error.
int glimmer_decode_batch(glimmer_handle_t h, uint32_t m_rows, const uint32_t *token_ids, const uint32_t *pos,
                         const uint32_t *seq_len, const uint16_t *block_tables_flat, const uint32_t *block_counts,
                         uint32_t pt_stride, int return_logits, uint32_t *out_top1, float *out_logits,
                         double *out_dev_ms, double *out_wall_ms, char *err_buf, size_t err_cap);

// Simultaneous decode step for `m_rows` (1..32) returning exact on-device Top-64 logits (512 B/slot, zero PCIe bottleneck!).
// Writes `[m_rows, 64]` uint32_t token IDs to `out_top64_ids` and `[m_rows, 64]` float32 logits to `out_top64_vals`.
int glimmer_decode_batch_top64(glimmer_handle_t h, uint32_t m_rows, const uint32_t *token_ids, const uint32_t *pos,
                               const uint32_t *seq_len, const uint16_t *block_tables_flat, const uint32_t *block_counts,
                               uint32_t pt_stride, uint32_t *out_top1, uint32_t *out_top64_ids, float *out_top64_vals,
                               double *out_dev_ms, double *out_wall_ms, char *err_buf, size_t err_cap);
uint32_t glimmer_dim(glimmer_handle_t h);
int glimmer_read_last_hidden(glimmer_handle_t h, float *out_h);

#ifdef __cplusplus
}
#endif
