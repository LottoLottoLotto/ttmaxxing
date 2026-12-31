// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

#include "q4_c_api.h"
#include "q4_runtime.h"

#include <cstdio>
#include <exception>
#include <memory>

struct Q4Handle {
    q4::Qwen4Runtime rt;
};

extern "C" {

Q4Handle *q4_open_ex(const char *q4q_path, const char *ple_dir, uint32_t max_kv_blocks, uint32_t max_slots,
                     int ple_mmap, const char *dflash_q4q_path) {
    try {
        auto h = std::make_unique<Q4Handle>();
        h->rt.open(q4q_path ? q4q_path : "", ple_dir ? ple_dir : "", max_kv_blocks, max_slots, ple_mmap != 0,
                   dflash_q4q_path ? dflash_q4q_path : "");
        return h.release();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[q4_c_api] q4_open_ex failed: %s\n", e.what());
        return nullptr;
    }
}

Q4Handle *q4_open(const char *q4q_path, const char *ple_dir, uint32_t max_kv_blocks, uint32_t max_slots,
                  int ple_mmap) {
    return q4_open_ex(q4q_path, ple_dir, max_kv_blocks, max_slots, ple_mmap, nullptr);
}

void q4_close(Q4Handle *h) {
    if (!h) return;
    try {
        h->rt.close();
    } catch (...) {
    }
    delete h;
}

uint32_t q4_num_layers(const Q4Handle *h) { return h ? h->rt.num_layers() : 0u; }
uint32_t q4_vocab_size(const Q4Handle *h) { return h ? q4::kVocabSize : 0u; }
uint32_t q4_max_kv_blocks(const Q4Handle *h) { return h ? h->rt.max_kv_blocks() : 0u; }
int q4_has_dflash(const Q4Handle *h) { return (h && h->rt.has_dflash()) ? 1 : 0; }
double q4_startup_ms(const Q4Handle *h) { return h ? h->rt.boot_ms() : 0.0; }

void q4_reset_slot(Q4Handle *h, uint32_t slot) {
    if (h) h->rt.reset_slot(slot);
}

void q4_set_page_table(Q4Handle *h, uint32_t slot, const uint16_t *phys_blocks, uint32_t num_blocks) {
    if (h && phys_blocks && num_blocks > 0u) h->rt.set_page_table(slot, phys_blocks, num_blocks);
}

int q4_decode_step(Q4Handle *h, uint32_t M, const uint32_t *slot_ids, const uint32_t *token_ids,
                   const uint32_t *positions, uint32_t *out_argmax_ids, float *out_argmax_vals,
                   float *out_logits, int skip_lmhead, float *out_layer_norms, Q4StepStats *out_stats) {
    if (!h) return -1;
    try {
        auto st = h->rt.decode_step(M, slot_ids, token_ids, positions, out_argmax_ids, out_argmax_vals,
                                    out_logits, skip_lmhead != 0, out_layer_norms);
        if (out_stats) {
            out_stats->wall_ms = st.wall_ms;
            out_stats->dev_ms = st.dev_ms;
            out_stats->hc_ms = st.hc_ms;
            out_stats->ple_ms = st.ple_ms;
            out_stats->gdn_ms = st.gdn_ms;
            out_stats->fa_ms = st.fa_ms;
            out_stats->moe_gu_ms = st.moe_gu_ms;
            out_stats->moe_dn_ms = st.moe_dn_ms;
            out_stats->lmh_ms = st.lmh_ms;
            out_stats->misc_ms = st.misc_ms;
            for (int i = 0; i < 16; ++i) out_stats->sub_ms[i] = st.sub_ms[i];
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[q4_c_api] q4_decode_step failed: %s\n", e.what());
        return -2;
    }
}

int q4_read_last_hidden(Q4Handle *h, uint32_t M, float *out_h) {
    if (!h || !out_h) return -1;
    try {
        h->rt.read_last_hidden(M, out_h);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[q4_c_api] q4_read_last_hidden failed: %s\n", e.what());
        return -2;
    }
}

int q4_decode_step_taps(Q4Handle *h, uint32_t M, const uint32_t *slot_ids, const uint32_t *token_ids,
                        const uint32_t *positions, uint32_t *out_argmax_ids, float *out_argmax_vals,
                        int skip_lmhead, int capture_taps, Q4StepStats *out_stats) {
    if (!h) return -1;
    try {
        auto st = h->rt.decode_step(M, slot_ids, token_ids, positions, out_argmax_ids, out_argmax_vals,
                                    nullptr, skip_lmhead != 0, nullptr, capture_taps != 0);
        if (out_stats) {
            out_stats->wall_ms = st.wall_ms;
            out_stats->dev_ms = st.dev_ms;
            out_stats->hc_ms = st.hc_ms;
            out_stats->ple_ms = st.ple_ms;
            out_stats->gdn_ms = st.gdn_ms;
            out_stats->fa_ms = st.fa_ms;
            out_stats->moe_gu_ms = st.moe_gu_ms;
            out_stats->moe_dn_ms = st.moe_dn_ms;
            out_stats->lmh_ms = st.lmh_ms;
            out_stats->misc_ms = st.misc_ms;
            for (int i = 0; i < 16; ++i) out_stats->sub_ms[i] = st.sub_ms[i];
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[q4_c_api] q4_decode_step_taps failed: %s\n", e.what());
        return -2;
    }
}

int q4_prefill(Q4Handle *h, uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
               uint32_t *out_argmax_id, float *out_argmax_val, float *out_logits, int skip_lmhead,
               Q4StepStats *out_stats) {
    if (!h) return -1;
    try {
        auto st = h->rt.prefill_tokens(slot_id, token_ids, num_tokens, start_pos, out_argmax_id, out_argmax_val,
                                       out_logits, skip_lmhead != 0);
        if (out_stats) {
            out_stats->wall_ms = st.wall_ms;
            out_stats->dev_ms = st.dev_ms;
            out_stats->hc_ms = st.hc_ms;
            out_stats->ple_ms = st.ple_ms;
            out_stats->gdn_ms = st.gdn_ms;
            out_stats->fa_ms = st.fa_ms;
            out_stats->moe_gu_ms = st.moe_gu_ms;
            out_stats->moe_dn_ms = st.moe_dn_ms;
            out_stats->lmh_ms = st.lmh_ms;
            out_stats->misc_ms = st.misc_ms;
            for (int i = 0; i < 16; ++i) out_stats->sub_ms[i] = st.sub_ms[i];
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[q4_c_api] q4_prefill failed: %s\n", e.what());
        return -2;
    }
}

int q4_prefill_with_taps(Q4Handle *h, uint32_t slot_id, const uint32_t *token_ids, uint32_t num_tokens,
                         uint32_t start_pos, uint32_t *out_argmax_id, float *out_argmax_val, float *out_logits,
                         int skip_lmhead, Q4StepStats *out_stats) {
    if (!h) return -1;
    try {
        auto st = h->rt.prefill_tokens_with_taps(slot_id, token_ids, num_tokens, start_pos, out_argmax_id,
                                                 out_argmax_val, out_logits, skip_lmhead != 0);
        if (out_stats) {
            out_stats->wall_ms = st.wall_ms;
            out_stats->dev_ms = st.dev_ms;
            out_stats->hc_ms = st.hc_ms;
            out_stats->ple_ms = st.ple_ms;
            out_stats->gdn_ms = st.gdn_ms;
            out_stats->fa_ms = st.fa_ms;
            out_stats->moe_gu_ms = st.moe_gu_ms;
            out_stats->moe_dn_ms = st.moe_dn_ms;
            out_stats->lmh_ms = st.lmh_ms;
            out_stats->misc_ms = st.misc_ms;
            for (int i = 0; i < 16; ++i) out_stats->sub_ms[i] = st.sub_ms[i];
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[q4_c_api] q4_prefill_with_taps failed: %s\n", e.what());
        return -2;
    }
}

int q4_dflash_append_ctx(Q4Handle *h, uint32_t c_rows, const uint32_t *positions, double *out_ms) {
    if (!h) return -1;
    try {
        double ms = h->rt.dflash_append_ctx(c_rows, positions);
        if (out_ms) *out_ms = ms;
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[q4_c_api] q4_dflash_append_ctx failed: %s\n", e.what());
        return -2;
    }
}

int q4_dflash_append_ctx_slot(Q4Handle *h, uint32_t slot_id, uint32_t c_rows, const uint32_t *positions,
                              double *out_ms) {
    if (!h) return -1;
    try {
        double ms = h->rt.dflash_append_ctx(c_rows, positions, slot_id);
        if (out_ms) *out_ms = ms;
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[q4_c_api] q4_dflash_append_ctx_slot failed: %s\n", e.what());
        return -2;
    }
}

int q4_dflash_spec_step(Q4Handle *h, uint32_t slot_id, uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                        uint32_t *out_accepted, uint32_t *out_n_accepted, Q4DFlashStats *out_stats) {
    if (!h) return -1;
    try {
        q4::DFlashStepStats st{};
        h->rt.dflash_spec_step(slot_id, anchor_id, anchor_pos, ctx_len, out_accepted, out_n_accepted, &st);
        if (out_stats) {
            out_stats->total_ms = st.total_ms;
            out_stats->draft_ms = st.draft_ms;
            out_stats->verify_ms = st.verify_ms;
            out_stats->commit_ms = st.commit_ms;
            out_stats->append_ms = st.append_ms;
            out_stats->n_accepted = st.n_accepted;
            out_stats->verify_detail.wall_ms = st.verify_detail.wall_ms;
            out_stats->verify_detail.dev_ms = st.verify_detail.dev_ms;
            out_stats->verify_detail.hc_ms = st.verify_detail.hc_ms;
            out_stats->verify_detail.ple_ms = st.verify_detail.ple_ms;
            out_stats->verify_detail.gdn_ms = st.verify_detail.gdn_ms;
            out_stats->verify_detail.fa_ms = st.verify_detail.fa_ms;
            out_stats->verify_detail.moe_gu_ms = st.verify_detail.moe_gu_ms;
            out_stats->verify_detail.moe_dn_ms = st.verify_detail.moe_dn_ms;
            out_stats->verify_detail.lmh_ms = st.verify_detail.lmh_ms;
            out_stats->verify_detail.misc_ms = st.verify_detail.misc_ms;
            for (int i = 0; i < 16; ++i) out_stats->verify_detail.sub_ms[i] = st.verify_detail.sub_ms[i];
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[q4_c_api] q4_dflash_spec_step failed: %s\n", e.what());
        return -2;
    }
}

int q4_dflash_spec_step_batch(Q4Handle *h, uint32_t B, const uint32_t *slot_ids, const uint32_t *anchor_ids,
                              const uint32_t *anchor_pos, const uint32_t *ctx_lens, uint32_t k_draft,
                              uint32_t *out_emitted_flat, uint32_t *out_n_emitted, Q4DFlashStats *out_stats) {
    if (!h) return -1;
    try {
        q4::DFlashStepStats st{};
        h->rt.dflash_spec_step_batch(B, slot_ids, anchor_ids, anchor_pos, ctx_lens, k_draft,
                                     out_emitted_flat, out_n_emitted, &st);
        if (out_stats) {
            out_stats->total_ms = st.total_ms;
            out_stats->draft_ms = st.draft_ms;
            out_stats->verify_ms = st.verify_ms;
            out_stats->commit_ms = st.commit_ms;
            out_stats->append_ms = st.append_ms;
            out_stats->n_accepted = st.n_accepted;
            out_stats->verify_detail.wall_ms = st.verify_detail.wall_ms;
            out_stats->verify_detail.dev_ms = st.verify_detail.dev_ms;
            out_stats->verify_detail.hc_ms = st.verify_detail.hc_ms;
            out_stats->verify_detail.ple_ms = st.verify_detail.ple_ms;
            out_stats->verify_detail.gdn_ms = st.verify_detail.gdn_ms;
            out_stats->verify_detail.fa_ms = st.verify_detail.fa_ms;
            out_stats->verify_detail.moe_gu_ms = st.verify_detail.moe_gu_ms;
            out_stats->verify_detail.moe_dn_ms = st.verify_detail.moe_dn_ms;
            out_stats->verify_detail.lmh_ms = st.verify_detail.lmh_ms;
            out_stats->verify_detail.misc_ms = st.verify_detail.misc_ms;
            for (int i = 0; i < 16; ++i) out_stats->verify_detail.sub_ms[i] = st.verify_detail.sub_ms[i];
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[q4_c_api] q4_dflash_spec_step_batch failed: %s\n", e.what());
        return -2;
    }
}

} // extern "C"
