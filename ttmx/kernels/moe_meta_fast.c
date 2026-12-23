/* Host side of MoE prefill routing, single-threaded: expert selection, weights, grouped-expert metadata.
 * Build with `make host-kernels` (ttmx/kernels/host_build.py). Never use -ffast-math: results must match torch bit
 * for bit. Bump MOE_META_ABI (and MOE_META_ABI in grouped_experts.py) when a signature or a result changes. */
#define MOE_META_ABI 2
#include <stdint.h>
#include <string.h>

int32_t moe_meta_abi(void) { return MOE_META_ABI; }

/* Fast O(C*K) 512-bucket counting sort (bit-exact match to build_group_metadata_cpu). */
void build_group_metadata_c(
    const int32_t* topk_ids,    /* [C * K] */
    const uint16_t* topk_w_bf16,/* [C * K] raw bf16 bits */
    int32_t C,
    int32_t K,
    int32_t num_experts,
    int32_t* out_experts_meta,  /* [expert_width], zeroed by caller or here */
    int32_t* out_group_map,     /* [G_buf * 64] */
    int32_t* out_inverse_idx,   /* [C * 32] */
    int32_t* out_G
) {
    int32_t counts[1024];
    int32_t e_start_g[1024];
    int32_t cur_rel[1024];
    const int32_t N = C * K;

    memset(counts, 0, (size_t)num_experts * sizeof(int32_t));
    for (int32_t i = 0; i < N; ++i) {
        counts[topk_ids[i]]++;
    }

    int32_t G = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
        e_start_g[e] = G;
        cur_rel[e] = 0;
        int32_t ng = (counts[e] + 31) >> 5;
        for (int32_t j = 0; j < ng; ++j) {
            out_experts_meta[1 + G + j] = e;
        }
        G += ng;
    }
    out_experts_meta[0] = G;
    *out_G = G;

    int32_t G_buf = ((G + 127) / 128) * 128;
    if (G_buf < 128) G_buf = 128;

    for (int32_t g = 0; g < G_buf; ++g) {
        int32_t* row = out_group_map + (size_t)g * 64;
        for (int32_t r = 0; r < 32; ++r) {
            row[r] = -1;
            row[32 + r] = 0;
        }
    }
    for (int32_t t = 0; t < C; ++t) {
        int32_t* irow = out_inverse_idx + (size_t)t * 32;
        for (int32_t k = K; k < 32; ++k) {
            irow[k] = -1;
        }
    }

    for (int32_t t = 0; t < C; ++t) {
        int32_t* irow = out_inverse_idx + (size_t)t * 32;
        const int32_t base = t * K;
        for (int32_t k = 0; k < K; ++k) {
            const int32_t idx = base + k;
            const int32_t e = topk_ids[idx];
            const int32_t rel = cur_rel[e]++;
            const int32_t g = e_start_g[e] + (rel >> 5);
            const int32_t r = rel & 31;
            int32_t* grow = out_group_map + (size_t)g * 64;
            grow[r] = t;
            grow[32 + r] = (int32_t)topk_w_bf16[idx];
            irow[k] = (g << 5) | r;
        }
    }
}

#define MAX_K 32

/* Top-K of each row's candidates by score + bias, in descending key order. Returns how many rows the candidates
 * cannot decide, and lists them in `unproven`; their ids and scores are left for the caller to fill in. A row is
 * undecided if two of its top K+1 keys are equal, a key is NaN, or the rank-K key is within `cutoff_margin` of the
 * weakest candidate. Returns -1 if a candidate id is not below num_experts. */
int32_t moe_select_c(
    const uint16_t* cand_ids,   /* [rows * ncand] */
    const float* cand_scores,   /* [rows * ncand] sigmoid of the raw logits */
    const float* biases,        /* [num_experts] */
    int32_t rows,
    int32_t ncand,              /* > K */
    int32_t K,                  /* < MAX_K */
    int32_t num_experts,
    float cutoff_margin,
    int32_t* out_ids,           /* [rows * K] */
    float* out_scores,          /* [rows * K] */
    int32_t* unproven           /* [rows] */
) {
    int32_t n_unproven = 0;
    for (int32_t t = 0; t < rows; ++t) {
        const uint16_t* ids = cand_ids + (size_t)t * ncand;
        const float* scores = cand_scores + (size_t)t * ncand;
        float top[MAX_K + 1];
        int32_t pos[MAX_K + 1];
        int32_t n = 0;
        int decided = 1;
        float weakest = 0.0f;
        for (int32_t c = 0; c < ncand; ++c) {
            if (ids[c] >= num_experts) return -1;
            const float key = scores[c] + biases[ids[c]];
            if (key != key) decided = 0;
            if (c == 0 || key < weakest) weakest = key;
            /* Candidates arrive nearly sorted, so this insertion rarely moves anything. */
            if (n == K + 1 && !(key > top[K])) continue;
            int32_t i = n <= K ? n++ : K;
            for (; i > 0 && key > top[i - 1]; --i) {
                top[i] = top[i - 1];
                pos[i] = pos[i - 1];
            }
            top[i] = key;
            pos[i] = c;
        }
        for (int32_t k = 0; k < K; ++k) {
            if (!(top[k] > top[k + 1])) decided = 0;
        }
        if (!(top[K - 1] > weakest + cutoff_margin)) decided = 0;
        if (!decided) {
            unproven[n_unproven++] = t;
            continue;
        }
        for (int32_t k = 0; k < K; ++k) {
            out_ids[(size_t)t * K + k] = ids[pos[k]];
            out_scores[(size_t)t * K + k] = scores[pos[k]];
        }
    }
    return n_unproven;
}

/* Weights and group metadata from selected ids and scores; rows `rows .. C-1` are padding and get inverse index -1. */
void moe_finish_c(
    const int32_t* ids,         /* [rows * K] */
    const float* scores,        /* [rows * K] */
    int32_t rows,
    int32_t C,
    int32_t K,
    int32_t num_experts,        /* <= 1024 */
    float routed_scale,
    float* out_weights,         /* [rows * K] */
    uint16_t* out_weights_bf16, /* [rows * K] */
    int32_t* out_experts_meta,  /* [meta_width] */
    int32_t meta_width,
    int32_t* out_group_map,
    int32_t* out_inverse_idx,   /* [C * 32] */
    int32_t* out_G
) {
    const int32_t lanes = K & ~7;
    for (int32_t t = 0; t < rows; ++t) {
        const float* s = scores + (size_t)t * K;
        /* torch.sum's order for a short row: the tail beyond the last full 8-lane vector first, then the lanes. */
        float sum = 0.0f;
        for (int32_t k = lanes; k < K; ++k) sum += s[k];
        for (int32_t k = 0; k < lanes; ++k) sum += s[k];
        for (int32_t k = 0; k < K; ++k) {
            const float w = s[k] / sum * routed_scale;
            uint32_t bits;
            memcpy(&bits, &w, sizeof bits);
            out_weights[(size_t)t * K + k] = w;
            /* Round to nearest even, as Tensor.to(torch.bfloat16). */
            out_weights_bf16[(size_t)t * K + k] = (uint16_t)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
        }
    }
    memset(out_experts_meta, 0, (size_t)meta_width * sizeof(int32_t));
    build_group_metadata_c(
        ids, out_weights_bf16, rows, K, num_experts, out_experts_meta, out_group_map, out_inverse_idx, out_G);
    memset(out_inverse_idx + (size_t)rows * 32, 0xFF, (size_t)(C - rows) * 32 * sizeof(int32_t));
}

/* moe_select_c, then moe_finish_c if every row was decided. Returns the number of undecided rows; when it is not 0,
 * the caller fills their ids and scores and calls moe_finish_c. Returns -1 on a bad candidate id. */
int32_t moe_route_c(
    const uint16_t* cand_ids,
    const float* cand_scores,
    const float* biases,
    int32_t rows,
    int32_t C,
    int32_t ncand,
    int32_t K,
    int32_t num_experts,
    float cutoff_margin,
    float routed_scale,
    int32_t* out_ids,
    float* out_scores,
    int32_t* unproven,
    float* out_weights,
    uint16_t* out_weights_bf16,
    int32_t* out_experts_meta,
    int32_t meta_width,
    int32_t* out_group_map,
    int32_t* out_inverse_idx,
    int32_t* out_G
) {
    const int32_t n = moe_select_c(
        cand_ids, cand_scores, biases, rows, ncand, K, num_experts, cutoff_margin, out_ids, out_scores, unproven);
    if (n == 0) {
        moe_finish_c(
            out_ids, out_scores, rows, C, K, num_experts, routed_scale, out_weights, out_weights_bf16,
            out_experts_meta, meta_width, out_group_map, out_inverse_idx, out_G);
    }
    return n;
}
