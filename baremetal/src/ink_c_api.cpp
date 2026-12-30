// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

#include "ink_c_api.h"

#include <cstdio>
#include <exception>
#include <memory>

#include "ink_runtime.h"

struct InkHandle {
    std::unique_ptr<ink::Inkling2Runtime> rt;
};

static inline void copy_stats(InkStepStats *dst, const ink::DecodeStepStats &src) {
    if (!dst) return;
    dst->wall_ms = src.wall_ms;
    dst->dev_ms = src.dev_ms;
    dst->attn_ms = src.attn_ms;
    dst->moe_gu_ms = src.moe_gu_ms;
    dst->moe_dn_ms = src.moe_dn_ms;
    dst->glue_ms = src.glue_ms;
    dst->lmh_ms = src.lmh_ms;
}

extern "C" {

InkHandle *ink_open_ex(const char *inkq_path, uint32_t max_kv_blocks, uint32_t max_slots, const char *mtp_path) {
    try {
        if (!inkq_path) return nullptr;
        auto h = std::make_unique<InkHandle>();
        h->rt = std::make_unique<ink::Inkling2Runtime>();
        h->rt->open(inkq_path, max_kv_blocks, max_slots, mtp_path ? std::string(mtp_path) : std::string());
        return h.release();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[ink_c_api] ink_open_ex failed: %s\n", e.what());
        return nullptr;
    }
}

InkHandle *ink_open(const char *inkq_path, uint32_t max_kv_blocks, uint32_t max_slots) {
    return ink_open_ex(inkq_path, max_kv_blocks, max_slots, nullptr);
}

void ink_close(InkHandle *h) {
    if (!h) return;
    try {
        if (h->rt) h->rt->close();
    } catch (...) {
    }
    delete h;
}

uint32_t ink_num_layers(const InkHandle *h) { return h ? INK_NUM_LAYERS : 0u; }
uint32_t ink_vocab_size(const InkHandle *h) { return h ? INK_VOCAB_UNPADDED : 0u; }
uint32_t ink_max_kv_blocks(const InkHandle *h) { return (h && h->rt) ? h->rt->max_kv_blocks() : 0u; }
uint32_t ink_max_slots(const InkHandle *h) { return (h && h->rt) ? h->rt->max_slots() : 0u; }
int ink_has_mtp(const InkHandle *h) { return (h && h->rt && h->rt->has_mtp()) ? 1 : 0; }
double ink_startup_ms(const InkHandle *h) { return (h && h->rt) ? h->rt->boot_ms() : 0.0; }

void ink_reset_slot(InkHandle *h, uint32_t slot) {
    if (!h || !h->rt) return;
    try {
        h->rt->reset_slot(slot);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[ink_c_api] ink_reset_slot failed: %s\n", e.what());
    }
}

void ink_set_page_table(InkHandle *h, uint32_t slot, const uint16_t *phys_blocks, uint32_t num_blocks) {
    if (!h || !h->rt || !phys_blocks || num_blocks == 0u) return;
    try {
        h->rt->set_page_table(slot, phys_blocks, num_blocks);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[ink_c_api] ink_set_page_table failed: %s\n", e.what());
    }
}

int ink_prefill(InkHandle *h, uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                uint32_t *out_argmax_id, float *out_argmax_val, float *out_logits, int skip_lmhead,
                InkStepStats *out_stats) {
    if (!h || !h->rt || !token_ids || num_tokens == 0u) return -1;
    try {
        auto st = h->rt->prefill_tokens(slot_id, token_ids, num_tokens, start_pos, out_argmax_id, out_argmax_val,
                                        out_logits, skip_lmhead != 0, false);
        copy_stats(out_stats, st);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[ink_c_api] ink_prefill failed: %s\n", e.what());
        return -2;
    }
}

int ink_prefill_with_mtp(InkHandle *h, uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens,
                         uint32_t start_pos, uint32_t *out_argmax_id, float *out_argmax_val, float *out_logits,
                         int skip_lmhead, InkStepStats *out_stats) {
    if (!h || !h->rt || !token_ids || num_tokens == 0u) return -1;
    try {
        auto st = h->rt->prefill_tokens(slot_id, token_ids, num_tokens, start_pos, out_argmax_id, out_argmax_val,
                                        out_logits, skip_lmhead != 0, true);
        copy_stats(out_stats, st);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[ink_c_api] ink_prefill_with_mtp failed: %s\n", e.what());
        return -2;
    }
}

int ink_decode_step(InkHandle *h, uint32_t B, const uint32_t *slot_ids, const uint32_t *token_ids,
                    const uint32_t *positions, uint32_t *out_argmax_ids, float *out_argmax_vals,
                    float *out_logits, int skip_lmhead, InkStepStats *out_stats) {
    if (!h || !h->rt || B == 0u || B > INK_MAX_M64 || !slot_ids || !token_ids || !positions) return -1;
    try {
        if (B == 1u) {
            auto st = h->rt->decode_step_b1(slot_ids[0], token_ids[0], positions[0], out_argmax_ids, out_argmax_vals,
                                            out_logits, skip_lmhead != 0);
            copy_stats(out_stats, st);
            return 0;
        }
        if (out_logits != nullptr) {
            // Full logits per row: run B=1 path sequentially so exact FP32 logits are returned for sampling.
            ink::DecodeStepStats acc{};
            for (uint32_t r = 0u; r < B; ++r) {
                uint32_t tid = 0u;
                float tval = 0.0f;
                auto st = h->rt->decode_step_b1(slot_ids[r], token_ids[r], positions[r], &tid, &tval,
                                                out_logits + r * INK_VOCAB_UNPADDED, skip_lmhead != 0);
                if (out_argmax_ids) out_argmax_ids[r] = tid;
                if (out_argmax_vals) out_argmax_vals[r] = tval;
                acc.wall_ms += st.wall_ms;
                acc.dev_ms += st.dev_ms;
                acc.attn_ms += st.attn_ms;
                acc.moe_gu_ms += st.moe_gu_ms;
                acc.moe_dn_ms += st.moe_dn_ms;
                acc.glue_ms += st.glue_ms;
                acc.lmh_ms += st.lmh_ms;
            }
            copy_stats(out_stats, acc);
            return 0;
        }
        auto st = h->rt->decode_step_batch(B, slot_ids, token_ids, positions, out_argmax_ids, out_argmax_vals,
                                           /*causal_single_seq=*/false, skip_lmhead != 0);
        copy_stats(out_stats, st);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[ink_c_api] ink_decode_step failed: %s\n", e.what());
        return -2;
    }
}

uint32_t ink_dim(const InkHandle *h) {
    return h ? INK_DIM : 0u;
}

int ink_read_last_hidden(InkHandle *h, float *out_h) {
    if (!h || !h->rt || !out_h) return -1;
    try {
        h->rt->read_last_hidden(out_h);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[ink_c_api] ink_read_last_hidden failed: %s\n", e.what());
        return -2;
    }
}

int ink_spec_step_batch(InkHandle *h, uint32_t U, const uint32_t *slot_ids, const uint32_t *anchor_ids,
                        const uint32_t *positions, uint32_t k_draft, uint32_t *out_emitted_flat,
                        uint32_t *out_n_emitted, InkSpecStats *out_stats) {
    if (!h || !h->rt || !slot_ids || !anchor_ids || !positions) return -1;
    try {
        auto st = h->rt->spec_step_batch(U, slot_ids, anchor_ids, positions, k_draft, out_emitted_flat, out_n_emitted);
        if (out_stats) {
            out_stats->total_ms = st.total_ms;
            out_stats->draft_ms = st.draft_ms;
            out_stats->verify_ms = st.verify_ms;
            out_stats->commit_ms = st.commit_ms;
            out_stats->ctx_ms = st.ctx_ms;
            out_stats->total_emitted = st.total_emitted;
            out_stats->total_drafted = st.total_drafted;
            copy_stats(&out_stats->verify_detail, st.verify_detail);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[ink_c_api] ink_spec_step_batch failed: %s\n", e.what());
        return -2;
    }
}

} // extern "C"
