// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Exact Top-64 fast-path + automatic full-262K-vocab tail-fallback sampler and
// lossless Leviathan/Chen speculative rejection sampling for NemoChonk-Nano.
//
// Fast-path mathematical exactness guarantee:
//   When min_p > 0 and top_p == 1.0 and top_k == 0 (official SPEED-Bench: T=1.0, min_p=0.005):
//     A token survives min_p iff logit_i >= logit_max + T * ln(min_p).
//     If top64.val[63] < top64.val[0] + T * ln(min_p), ZERO tokens outside Top-64 can survive,
//     and the normalized probability distribution over the surviving subset is 100% bit-exact!
//   Whenever top64.val[63] >= cutoff (high-entropy row) or top_p < 1.0 without strict Top-64
//   cutoff, the sampler automatically falls back to reading the exact full 262,144-vocab FP32 row.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

#include "nc_fw_common.h"

namespace nc {

struct NcSamplingParams {
    float temperature = 1.0f; // <= 0 => exact greedy argmax
    float top_p = 1.0f;
    float min_p = 0.005f;
    uint32_t top_k = 0u; // 0 => disabled
    uint64_t seed = 42u;

    static constexpr float kMinTemp = 1e-6f;
    bool is_greedy() const {
        return temperature < kMinTemp;
    }
};

struct NcRng {
    uint64_t state = 0x9E3779B97F4A7C15ULL;

    explicit NcRng(uint64_t seed = 42u) {
        state = splitmix64(seed ^ 0xA0761D6478BD642FULL);
    }

    static uint64_t splitmix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    // Uniform double in [0, 1) with 53-bit precision
    double next_u01() {
        const uint64_t r = splitmix64(state);
        state += 0x9E3779B97F4A7C15ULL;
        return double(r >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct NcSparseDist {
    std::vector<uint32_t> tokens;
    std::vector<float> probs;
    bool used_tail_fallback = false;

    uint32_t argmax_id() const {
        return tokens.empty() ? 0u : tokens[0];
    }

    float prob_of(uint32_t tok) const {
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] == tok) {
                return probs[i];
            }
        }
        return 0.0f;
    }

    uint32_t sample(NcRng &rng) const {
        if (tokens.size() <= 1u) {
            return tokens.empty() ? 0u : tokens[0];
        }
        double u = rng.next_u01();
        for (size_t i = 0; i + 1u < tokens.size(); ++i) {
            u -= double(probs[i]);
            if (u < 0.0) {
                return tokens[i];
            }
        }
        return tokens.back();
    }
};

struct NcSamplerStats {
    uint64_t total_rows = 0u;
    uint64_t tail_fallback_rows = 0u;
};

static constexpr uint32_t kTop64K = 64u;

// Check whether a sorted descending Top-64 row is mathematically guaranteed to contain 100% of
// surviving tokens under `params`.
inline bool top64_is_exact(const NcTop64Row &row, const NcSamplingParams &params) {
    if (params.is_greedy()) {
        return true;
    }
    if (params.top_k > 0u && params.top_k <= kTop64K) {
        return true;
    }
    if (params.min_p > 0.0f && params.min_p <= 1.0f && params.top_p >= 1.0f && params.top_k == 0u) {
        const float cutoff = row.val[0] + params.temperature * std::log(params.min_p);
        // Strictly below cutoff => 64th token (and every token outside Top-64) is eliminated by min_p!
        return row.val[kTop64K - 1u] < cutoff;
    }
    return false;
}

// Build exact filtered probability distribution from a sorted descending Top-64 row
// (caller must verify `top64_is_exact(row, params)`).
inline NcSparseDist build_dist_from_top64(const NcTop64Row &row, const NcSamplingParams &params) {
    NcSparseDist out{};
    out.used_tail_fallback = false;
    if (params.is_greedy()) {
        out.tokens.push_back(row.idx[0]);
        out.probs.push_back(1.0f);
        return out;
    }
    const uint32_t k_lim = (params.top_k > 0u && params.top_k < kTop64K) ? params.top_k : kTop64K;
    const double inv_t = 1.0 / double(params.temperature);
    const double max_l = double(row.val[0]);
    double w[kTop64K]{};
    double sum_w = 0.0;
    for (uint32_t i = 0u; i < k_lim; ++i) {
        if (!std::isfinite(row.val[i]) || row.val[i] <= -1e29f) {
            w[i] = 0.0;
            continue;
        }
        w[i] = std::exp((double(row.val[i]) - max_l) * inv_t);
        sum_w += w[i];
    }
    if (sum_w <= 0.0) {
        out.tokens.push_back(row.idx[0]);
        out.probs.push_back(1.0f);
        return out;
    }
    uint32_t keep = k_lim;
    // Apply min_p first (independent of Z since p_i / p_0 = w_i / w_0 = w_i)
    if (params.min_p > 0.0f && params.min_p <= 1.0f) {
        const double thresh = double(params.min_p) * w[0];
        uint32_t mk = 1u;
        for (uint32_t i = 1u; i < keep; ++i) {
            if (w[i] >= thresh) {
                mk = i + 1u;
            } else {
                break;
            }
        }
        keep = mk;
    }
    // Apply top_p if < 1.0 (only reached here when top_k <= 64)
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double sub_sum = 0.0;
        for (uint32_t i = 0u; i < keep; ++i) {
            sub_sum += w[i];
        }
        double cum = 0.0;
        for (uint32_t i = 0u; i < keep; ++i) {
            cum += w[i] / sub_sum;
            if (cum >= double(params.top_p)) {
                keep = i + 1u;
                break;
            }
        }
    }
    double keep_sum = 0.0;
    for (uint32_t i = 0u; i < keep; ++i) {
        keep_sum += w[i];
    }
    const double inv_keep = (keep_sum > 0.0) ? (1.0 / keep_sum) : 1.0;
    out.tokens.reserve(keep);
    out.probs.reserve(keep);
    for (uint32_t i = 0u; i < keep; ++i) {
        if (w[i] <= 0.0) {
            continue;
        }
        out.tokens.push_back(row.idx[i]);
        out.probs.push_back(float(w[i] * inv_keep));
    }
    return out;
}

// Build exact filtered probability distribution from a full 262,144-vocab FP32 logit vector.
inline NcSparseDist build_dist_from_full_logits(const float *logits, uint32_t vocab_size,
                                                const NcSamplingParams &params) {
    NcSparseDist out{};
    out.used_tail_fallback = true;
    if (vocab_size == 0u) {
        return out;
    }
    float max_l = logits[0];
    uint32_t max_i = 0u;
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        const float v = logits[i];
        if (v > max_l) {
            max_l = v;
            max_i = i;
        }
    }
    if (params.is_greedy()) {
        out.tokens.push_back(max_i);
        out.probs.push_back(1.0f);
        return out;
    }

    const double inv_t = 1.0 / double(params.temperature);
    struct Cand {
        uint32_t id;
        float logit;
        double w;
    };

    // Fast path when top_p >= 1.0 and top_k == 0 and min_p > 0: only scan tokens above cutoff!
    if (params.top_p >= 1.0f && params.top_k == 0u && params.min_p > 0.0f && params.min_p <= 1.0f) {
        const float cutoff = max_l + params.temperature * std::log(params.min_p);
        std::vector<Cand> cands;
        cands.reserve(256u);
        double sum_w = 0.0;
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            const float v = logits[i];
            if (v >= cutoff) {
                const double w = std::exp((double(v) - double(max_l)) * inv_t);
                cands.push_back({i, v, w});
                sum_w += w;
            }
        }
        if (cands.empty()) {
            out.tokens.push_back(max_i);
            out.probs.push_back(1.0f);
            return out;
        }
        std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
            return (a.logit > b.logit) || (a.logit == b.logit && a.id < b.id);
        });
        const double inv_sum = 1.0 / sum_w;
        out.tokens.reserve(cands.size());
        out.probs.reserve(cands.size());
        for (const auto &c : cands) {
            out.tokens.push_back(c.id);
            out.probs.push_back(float(c.w * inv_sum));
        }
        return out;
    }

    // General path (supports arbitrary top_k, top_p, min_p)
    std::vector<Cand> cands;
    cands.reserve(vocab_size);
    double sum_all = 0.0;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const double w = std::exp((double(logits[i]) - double(max_l)) * inv_t);
        cands.push_back({i, logits[i], w});
        sum_all += w;
    }
    if (params.top_k > 0u && params.top_k < vocab_size) {
        std::nth_element(cands.begin(), cands.begin() + params.top_k, cands.end(), [](const Cand &a, const Cand &b) {
            return (a.logit > b.logit) || (a.logit == b.logit && a.id < b.id);
        });
        cands.resize(params.top_k);
    }
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        return (a.logit > b.logit) || (a.logit == b.logit && a.id < b.id);
    });
    size_t keep = cands.size();
    // Apply min_p FIRST (matching build_dist_from_top64; independent of Z since p_i / p_0 = w_i / w_0)
    if (params.min_p > 0.0f && params.min_p <= 1.0f) {
        const double thresh = double(params.min_p) * cands[0].w;
        size_t mk = 1u;
        for (size_t i = 1u; i < keep; ++i) {
            if (cands[i].w >= thresh) {
                mk = i + 1u;
            } else {
                break;
            }
        }
        keep = mk;
    }
    // Apply top_p SECOND against sub_sum over min_p-surviving tokens (matching build_dist_from_top64)
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double sub_sum = 0.0;
        for (size_t i = 0u; i < keep; ++i) {
            sub_sum += cands[i].w;
        }
        double cum = 0.0;
        for (size_t i = 0u; i < keep; ++i) {
            cum += cands[i].w / sub_sum;
            if (cum >= double(params.top_p)) {
                keep = i + 1u;
                break;
            }
        }
    }
    (void)sum_all;
    double keep_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        keep_sum += cands[i].w;
    }
    const double inv_keep = (keep_sum > 0.0) ? (1.0 / keep_sum) : 1.0;
    out.tokens.reserve(keep);
    out.probs.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
        out.tokens.push_back(cands[i].id);
        out.probs.push_back(float(cands[i].w * inv_keep));
    }
    return out;
}

// Unified Top-64 fast-path + exact full-row fallback builder.
inline NcSparseDist build_dist_auto(const NcTop64Row &row, const NcSamplingParams &params,
                                    const std::function<void(std::vector<float> &)> &fetch_full_row,
                                    NcSamplerStats *stats = nullptr) {
    if (stats) {
        stats->total_rows += 1u;
    }
    if (top64_is_exact(row, params)) {
        return build_dist_from_top64(row, params);
    }
    if (stats) {
        stats->tail_fallback_rows += 1u;
    }
    std::vector<float> full_logits;
    fetch_full_row(full_logits);
    return build_dist_from_full_logits(full_logits.data(), uint32_t(full_logits.size()), params);
}

struct NcLeviathanResult {
    uint32_t accepted = 0u;           // in [0 .. K]
    uint32_t final_tok = 0u;          // corrected token (if accepted < K) or bonus token (if accepted == K)
    std::vector<uint32_t> emitted;    // length = accepted + 1: [d_0, ..., d_{acc-1}, final_tok]
};

// Exact lossless Leviathan/Chen rejection sampling over K speculative draft tokens.
// `p_target` has length K + 1 (positions 0..K); `q_draft` and `draft_toks` have length K.
inline NcLeviathanResult leviathan_verify(const std::vector<uint32_t> &draft_toks,
                                          const std::vector<NcSparseDist> &q_draft,
                                          const std::vector<NcSparseDist> &p_target,
                                          const NcSamplingParams &params, NcRng &rng) {
    const uint32_t K = uint32_t(draft_toks.size());
    NcLeviathanResult res{};
    res.emitted.reserve(K + 1u);

    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t dk = draft_toks[k];
        if (params.is_greedy()) {
            const uint32_t pk = p_target[k].argmax_id();
            if (dk == pk) {
                res.emitted.push_back(dk);
                res.accepted += 1u;
            } else {
                res.final_tok = pk;
                res.emitted.push_back(pk);
                return res;
            }
            continue;
        }
        const double pt = double(p_target[k].prob_of(dk));
        const double qd = double(q_draft[k].prob_of(dk));
        const double u = rng.next_u01();
        if (qd > 0.0 && u * qd < pt) {
            res.emitted.push_back(dk);
            res.accepted += 1u;
        } else {
            // Exact normalized residual distribution: norm(max(0, p - q)) in O(|p| + |q|)
            NcSparseDist resid{};
            double sum_r = 0.0;
            const auto &pt_vec = p_target[k].tokens;
            const auto &pp_vec = p_target[k].probs;
            const auto &qt_vec = q_draft[k].tokens;
            const auto &qp_vec = q_draft[k].probs;
            resid.tokens.reserve(pt_vec.size());
            resid.probs.reserve(pt_vec.size());
            if (pt_vec.size() * qt_vec.size() > 4096u) {
                thread_local std::vector<float> q_lut;
                uint32_t max_id = 0u;
                for (uint32_t tid : qt_vec) {
                    if (tid > max_id) {
                        max_id = tid;
                    }
                }
                if (q_lut.size() <= size_t(max_id)) {
                    q_lut.assign(size_t(max_id) + 1u, 0.0f);
                }
                for (size_t j = 0u; j < qt_vec.size(); ++j) {
                    q_lut[qt_vec[j]] = qp_vec[j];
                }
                for (size_t i = 0u; i < pt_vec.size(); ++i) {
                    const uint32_t tid = pt_vec[i];
                    const float qv = (tid < q_lut.size()) ? q_lut[tid] : 0.0f;
                    const double diff = double(pp_vec[i]) - double(qv);
                    if (diff > 0.0) {
                        resid.tokens.push_back(tid);
                        resid.probs.push_back(float(diff));
                        sum_r += diff;
                    }
                }
                for (uint32_t tid : qt_vec) {
                    q_lut[tid] = 0.0f;
                }
            } else {
                for (size_t i = 0u; i < pt_vec.size(); ++i) {
                    const uint32_t tid = pt_vec[i];
                    const double diff = double(pp_vec[i]) - double(q_draft[k].prob_of(tid));
                    if (diff > 0.0) {
                        resid.tokens.push_back(tid);
                        resid.probs.push_back(float(diff));
                        sum_r += diff;
                    }
                }
            }
            uint32_t corr = 0u;
            if (sum_r <= 1e-12 || resid.tokens.empty()) {
                corr = p_target[k].sample(rng);
            } else {
                const double inv_r = 1.0 / sum_r;
                for (float &pr : resid.probs) {
                    pr = float(double(pr) * inv_r);
                }
                corr = resid.sample(rng);
            }
            res.final_tok = corr;
            res.emitted.push_back(corr);
            return res;
        }
    }

    // All K draft tokens accepted -> sample bonus token from p_target[K]
    const uint32_t bonus = params.is_greedy() ? p_target[K].argmax_id() : p_target[K].sample(rng);
    res.final_tok = bonus;
    res.emitted.push_back(bonus);
    return res;
}

} // namespace nc
