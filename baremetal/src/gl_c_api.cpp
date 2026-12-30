// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// C11 shared-library wrapper around gl::GlimmerRuntime for ttmx.
#include "gl_c_api.h"

#include "gl_runtime.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>

namespace {

struct GlimmerHandle {
    std::mutex mu;
    std::unique_ptr<gl::GlimmerRuntime> rt;
};

void set_err(char *err_buf, size_t err_cap, const char *msg) {
    if (err_buf == nullptr || err_cap == 0u) {
        return;
    }
    if (msg == nullptr) {
        err_buf[0] = '\0';
        return;
    }
    std::snprintf(err_buf, err_cap, "%s", msg);
}

} // namespace

extern "C" {

glimmer_handle_t glimmer_open_ex(const char *glq_path, const char *dflash_glq_path, uint32_t max_kv_blocks,
                                 char *err_buf, size_t err_cap) {
    set_err(err_buf, err_cap, "");
    if (glq_path == nullptr || glq_path[0] == '\0') {
        set_err(err_buf, err_cap, "glq_path is empty");
        return nullptr;
    }
    try {
        auto *h = new GlimmerHandle();
        h->rt = std::make_unique<gl::GlimmerRuntime>();
        h->rt->open(std::string(glq_path), max_kv_blocks,
                    (dflash_glq_path != nullptr) ? std::string(dflash_glq_path) : std::string());
        return static_cast<glimmer_handle_t>(h);
    } catch (const std::exception &e) {
        set_err(err_buf, err_cap, e.what());
        return nullptr;
    } catch (...) {
        set_err(err_buf, err_cap, "unknown C++ exception in glimmer_open_ex");
        return nullptr;
    }
}

glimmer_handle_t glimmer_open(const char *glq_path, uint32_t max_kv_blocks, char *err_buf, size_t err_cap) {
    return glimmer_open_ex(glq_path, nullptr, max_kv_blocks, err_buf, err_cap);
}

void glimmer_close(glimmer_handle_t handle) {
    if (handle == nullptr) {
        return;
    }
    auto *h = static_cast<GlimmerHandle *>(handle);
    {
        std::lock_guard<std::mutex> lk(h->mu);
        if (h->rt) {
            try {
                h->rt->close();
            } catch (...) {
            }
            h->rt.reset();
        }
    }
    delete h;
}

uint32_t glimmer_num_layers(glimmer_handle_t handle) {
    if (handle == nullptr) {
        return 0u;
    }
    auto *h = static_cast<GlimmerHandle *>(handle);
    return h->rt ? h->rt->num_layers() : 0u;
}

uint32_t glimmer_vocab_size(glimmer_handle_t handle) {
    (void)handle;
    return gl::kVocabSize;
}

uint32_t glimmer_max_kv_blocks(glimmer_handle_t handle) {
    if (handle == nullptr) {
        return 0u;
    }
    auto *h = static_cast<GlimmerHandle *>(handle);
    return h->rt ? h->rt->max_kv_blocks() : 0u;
}

int glimmer_has_dflash(glimmer_handle_t handle) {
    if (handle == nullptr) {
        return 0;
    }
    auto *h = static_cast<GlimmerHandle *>(handle);
    return (h->rt && h->rt->has_dflash()) ? 1 : 0;
}

double glimmer_startup_ms(glimmer_handle_t handle) {
    if (handle == nullptr) {
        return 0.0;
    }
    auto *h = static_cast<GlimmerHandle *>(handle);
    return h->rt ? h->rt->startup_ms() : 0.0;
}

int glimmer_prefill_slot(glimmer_handle_t handle, const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                         const uint16_t *block_ids, uint32_t num_blocks, int run_lm_head, int return_logits,
                         int capture_dflash_ctx, int dflash_batch_slot, uint32_t *out_top1, float *out_logits,
                         double *out_ms, char *err_buf, size_t err_cap) {
    set_err(err_buf, err_cap, "");
    if (handle == nullptr) {
        set_err(err_buf, err_cap, "null handle");
        return -1;
    }
    auto *h = static_cast<GlimmerHandle *>(handle);
    std::lock_guard<std::mutex> lk(h->mu);
    if (!h->rt || !h->rt->is_open()) {
        set_err(err_buf, err_cap, "runtime is closed");
        return -1;
    }
    try {
        uint32_t top1 = 0u;
        float *lg = (run_lm_head && return_logits) ? out_logits : nullptr;
        const double ms = h->rt->prefill_tokens(token_ids, num_tokens, start_pos, block_ids, num_blocks, top1, lg,
                                                run_lm_head != 0, capture_dflash_ctx != 0, dflash_batch_slot);
        if (out_top1 != nullptr) {
            *out_top1 = top1;
        }
        if (out_ms != nullptr) {
            *out_ms = ms;
        }
        return 0;
    } catch (const std::exception &e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    } catch (...) {
        set_err(err_buf, err_cap, "unknown C++ exception in glimmer_prefill_slot");
        return -1;
    }
}

int glimmer_prefill_ex(glimmer_handle_t handle, const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                       const uint16_t *block_ids, uint32_t num_blocks, int run_lm_head, int return_logits,
                       int capture_dflash_ctx, uint32_t *out_top1, float *out_logits, double *out_ms, char *err_buf,
                       size_t err_cap) {
    return glimmer_prefill_slot(handle, token_ids, num_tokens, start_pos, block_ids, num_blocks, run_lm_head,
                                return_logits, capture_dflash_ctx, -1, out_top1, out_logits, out_ms, err_buf, err_cap);
}

int glimmer_prefill(glimmer_handle_t handle, const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                    const uint16_t *block_ids, uint32_t num_blocks, int run_lm_head, int return_logits,
                    uint32_t *out_top1, float *out_logits, double *out_ms, char *err_buf, size_t err_cap) {
    return glimmer_prefill_ex(handle, token_ids, num_tokens, start_pos, block_ids, num_blocks, run_lm_head,
                              return_logits, 0, out_top1, out_logits, out_ms, err_buf, err_cap);
}

int glimmer_dflash_spec_step_ex(glimmer_handle_t handle, uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                                const uint16_t *block_ids, uint32_t num_blocks, uint32_t block_size,
                                uint32_t *out_emitted, uint32_t *out_n_emitted, double *out_draft_ms,
                                double *out_verify_ms, double *out_ctx_ms, char *err_buf, size_t err_cap) {
    set_err(err_buf, err_cap, "");
    if (handle == nullptr) {
        set_err(err_buf, err_cap, "null handle");
        return -1;
    }
    auto *h = static_cast<GlimmerHandle *>(handle);
    std::lock_guard<std::mutex> lk(h->mu);
    if (!h->rt || !h->rt->is_open()) {
        set_err(err_buf, err_cap, "runtime is closed");
        return -1;
    }
    try {
        uint32_t n_em = 0u;
        double d_ms = 0.0, v_ms = 0.0, c_ms = 0.0;
        h->rt->dflash_spec_step_ex(anchor_id, anchor_pos, ctx_len, block_ids, num_blocks, block_size, out_emitted,
                                   n_em, d_ms, v_ms, c_ms);
        if (out_n_emitted != nullptr) *out_n_emitted = n_em;
        if (out_draft_ms != nullptr) *out_draft_ms = d_ms;
        if (out_verify_ms != nullptr) *out_verify_ms = v_ms;
        if (out_ctx_ms != nullptr) *out_ctx_ms = c_ms;
        return 0;
    } catch (const std::exception &e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    } catch (...) {
        set_err(err_buf, err_cap, "unknown C++ exception in glimmer_dflash_spec_step_ex");
        return -1;
    }
}

int glimmer_dflash_spec_step(glimmer_handle_t handle, uint32_t anchor_id, uint32_t anchor_pos, uint32_t ctx_len,
                             const uint16_t *block_ids, uint32_t num_blocks, uint32_t out_emitted[8],
                             uint32_t *out_n_emitted, double *out_draft_ms, double *out_verify_ms, double *out_ctx_ms,
                             char *err_buf, size_t err_cap) {
    set_err(err_buf, err_cap, "");
    if (handle == nullptr) {
        set_err(err_buf, err_cap, "null handle");
        return -1;
    }
    auto *h = static_cast<GlimmerHandle *>(handle);
    std::lock_guard<std::mutex> lk(h->mu);
    if (!h->rt || !h->rt->is_open()) {
        set_err(err_buf, err_cap, "runtime is closed");
        return -1;
    }
    try {
        uint32_t n_em = 0u;
        double d_ms = 0.0, v_ms = 0.0, c_ms = 0.0;
        h->rt->dflash_spec_step(anchor_id, anchor_pos, ctx_len, block_ids, num_blocks, out_emitted, n_em, d_ms, v_ms,
                                c_ms);
        if (out_n_emitted != nullptr) *out_n_emitted = n_em;
        if (out_draft_ms != nullptr) *out_draft_ms = d_ms;
        if (out_verify_ms != nullptr) *out_verify_ms = v_ms;
        if (out_ctx_ms != nullptr) *out_ctx_ms = c_ms;
        return 0;
    } catch (const std::exception &e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    } catch (...) {
        set_err(err_buf, err_cap, "unknown C++ exception in glimmer_dflash_spec_step");
        return -1;
    }
}

int glimmer_dflash_spec_step_batch(glimmer_handle_t handle, uint32_t B, uint32_t block_size, const uint8_t *ring_slots,
                                   const uint32_t *anchor_ids, const uint32_t *anchor_pos, const uint32_t *ctx_lens,
                                   const uint16_t *block_tables_flat, const uint32_t *block_counts, uint32_t pt_stride,
                                   uint32_t *out_emitted, uint32_t *out_n_emitted, double *out_draft_ms,
                                   double *out_verify_ms, double *out_ctx_ms, char *err_buf, size_t err_cap) {
    set_err(err_buf, err_cap, "");
    if (handle == nullptr) {
        set_err(err_buf, err_cap, "null handle");
        return -1;
    }
    if (B == 0u || B > GL_DFLASH_BATCH_SLOTS) {
        set_err(err_buf, err_cap, "B out of [1..16]");
        return -1;
    }
    auto *h = static_cast<GlimmerHandle *>(handle);
    std::lock_guard<std::mutex> lk(h->mu);
    if (!h->rt || !h->rt->is_open()) {
        set_err(err_buf, err_cap, "runtime is closed");
        return -1;
    }
    try {
        const uint16_t *ptrs[GL_DFLASH_BATCH_SLOTS]{};
        for (uint32_t s = 0u; s < B; ++s) {
            ptrs[s] = block_tables_flat + size_t(s) * pt_stride;
        }
        double d_ms = 0.0, v_ms = 0.0, c_ms = 0.0;
        h->rt->dflash_spec_step_batch(B, block_size, anchor_ids, anchor_pos, ctx_lens, ptrs, block_counts, out_emitted,
                                      out_n_emitted, d_ms, v_ms, c_ms, ring_slots);
        if (out_draft_ms != nullptr) *out_draft_ms = d_ms;
        if (out_verify_ms != nullptr) *out_verify_ms = v_ms;
        if (out_ctx_ms != nullptr) *out_ctx_ms = c_ms;
        return 0;
    } catch (const std::exception &e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    } catch (...) {
        set_err(err_buf, err_cap, "unknown C++ exception in glimmer_dflash_spec_step_batch");
        return -1;
    }
}

int glimmer_decode_batch(glimmer_handle_t handle, uint32_t m_rows, const uint32_t *token_ids, const uint32_t *pos,
                         const uint32_t *seq_len, const uint16_t *block_tables_flat, const uint32_t *block_counts,
                         uint32_t pt_stride, int return_logits, uint32_t *out_top1, float *out_logits,
                         double *out_dev_ms, double *out_wall_ms, char *err_buf, size_t err_cap) {
    set_err(err_buf, err_cap, "");
    if (handle == nullptr) {
        set_err(err_buf, err_cap, "null handle");
        return -1;
    }
    auto *h = static_cast<GlimmerHandle *>(handle);
    std::lock_guard<std::mutex> lk(h->mu);
    if (!h->rt || !h->rt->is_open()) {
        set_err(err_buf, err_cap, "runtime is closed");
        return -1;
    }
    if (m_rows == 0u || m_rows > GL_MAX_M32) {
        set_err(err_buf, err_cap, "m_rows out of [1..64]");
        return -1;
    }
    try {
        const bool use_b32 = (m_rows > GL_MAX_M) || (m_rows >= 2u && !return_logits);
        const uint32_t dram_pt_stride = use_b32 ? std::max<uint32_t>(32u, (pt_stride + 31u) & ~31u) : 2048u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            h->rt->set_page_table(r, block_tables_flat + size_t(r) * pt_stride, block_counts[r], dram_pt_stride);
        }
        float *lg = return_logits ? out_logits : nullptr;
        const gl::DecodeStepStats st = h->rt->decode_step(m_rows, token_ids, pos, seq_len, out_top1, nullptr, lg,
                                                          nullptr, 0u, h->rt->num_layers(), true, true, false, false,
                                                          nullptr, dram_pt_stride);
        if (out_dev_ms != nullptr) {
            *out_dev_ms = st.device_ms;
        }
        if (out_wall_ms != nullptr) {
            *out_wall_ms = st.wall_ms;
        }
        return 0;
    } catch (const std::exception &e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    } catch (...) {
        set_err(err_buf, err_cap, "unknown C++ exception in glimmer_decode_batch");
        return -1;
    }
}

int glimmer_decode_batch_top64(glimmer_handle_t handle, uint32_t m_rows, const uint32_t *token_ids, const uint32_t *pos,
                               const uint32_t *seq_len, const uint16_t *block_tables_flat, const uint32_t *block_counts,
                               uint32_t pt_stride, uint32_t *out_top1, uint32_t *out_top64_ids, float *out_top64_vals,
                               double *out_dev_ms, double *out_wall_ms, char *err_buf, size_t err_cap) {
    set_err(err_buf, err_cap, "");
    if (handle == nullptr) {
        set_err(err_buf, err_cap, "null handle");
        return -1;
    }
    auto *h = static_cast<GlimmerHandle *>(handle);
    std::lock_guard<std::mutex> lk(h->mu);
    if (!h->rt || !h->rt->is_open()) {
        set_err(err_buf, err_cap, "runtime is closed");
        return -1;
    }
    if (m_rows == 0u || m_rows > GL_MAX_M32) {
        set_err(err_buf, err_cap, "m_rows out of [1..64]");
        return -1;
    }
    try {
        const bool use_b32 = (m_rows >= 2u);
        const uint32_t dram_pt_stride = use_b32 ? std::max<uint32_t>(32u, (pt_stride + 31u) & ~31u) : 2048u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            h->rt->set_page_table(r, block_tables_flat + size_t(r) * pt_stride, block_counts[r], dram_pt_stride);
        }
        std::vector<GlTop16Entry> top64(size_t(m_rows) * GL_TOP_SAMPLE_K);
        const gl::DecodeStepStats st = h->rt->decode_step(m_rows, token_ids, pos, seq_len, out_top1, nullptr, nullptr,
                                                          nullptr, 0u, h->rt->num_layers(), true, true, false, false,
                                                          top64.data(), dram_pt_stride);
        if (out_top64_ids != nullptr && out_top64_vals != nullptr) {
            for (size_t i = 0u; i < top64.size(); ++i) {
                out_top64_ids[i] = top64[i].id;
                out_top64_vals[i] = top64[i].val;
            }
        }
        if (out_dev_ms != nullptr) {
            *out_dev_ms = st.device_ms;
        }
        if (out_wall_ms != nullptr) {
            *out_wall_ms = st.wall_ms;
        }
        return 0;
    } catch (const std::exception &e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    } catch (...) {
        set_err(err_buf, err_cap, "unknown C++ exception in glimmer_decode_batch_top64");
        return -1;
    }
}

uint32_t glimmer_dim(glimmer_handle_t handle) {
    return handle ? GL_DIM : 0u;
}

int glimmer_read_last_hidden(glimmer_handle_t handle, float *out_h) {
    if (!handle || !out_h) return -1;
    auto *h = static_cast<GlimmerHandle *>(handle);
    std::lock_guard<std::mutex> lk(h->mu);
    if (!h->rt || !h->rt->is_open()) return -1;
    try {
        h->rt->read_last_hidden(out_h);
        return 0;
    } catch (...) {
        return -1;
    }
}

} // extern "C"
