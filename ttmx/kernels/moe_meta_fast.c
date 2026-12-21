/* Fast O(C*K) 512-bucket counting sort for MoE grouped-expert metadata (bit-exact match to build_group_metadata_cpu). */
#include <stdint.h>
#include <string.h>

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
