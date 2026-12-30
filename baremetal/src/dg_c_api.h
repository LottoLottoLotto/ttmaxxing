#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DgHandle DgHandle;

typedef struct DgCGenStats {
    uint32_t num_canvases;
    uint32_t total_steps;
    uint32_t num_tokens;
    double   encode_ms;
    double   decode_ms;
    double   tok_per_s;
    double   last_wall_ms;
    double   last_dev_ms;
    double   sc_ms;
    double   qkv_ms;
    double   fa_ms;
    double   o_ms;
    double   mlp_ms;
    double   moe_rtr_ms;
    double   moe_exp_ms;
    double   lmh_ms;
} DgCGenStats;

typedef int (*DgCanvasCb)(const uint32_t *tokens, uint32_t num_tokens, void *user_data);

DgHandle *dg_open(const char *dgq_path, const char *emb_bf16_path, uint32_t max_fa_kv_blocks);
void dg_close(DgHandle *h);
double dg_boot_ms(const DgHandle *h);
int dg_generate(DgHandle *h, const uint32_t *prompt_ids, uint32_t num_prompt,
                uint32_t max_new_tokens, uint32_t max_steps, float t_max, float t_min,
                float entropy_bound, float conf_thresh, uint32_t seed,
                uint32_t *out_tokens, uint32_t max_out_tokens, DgCGenStats *out_stats);
int dg_generate_stream(DgHandle *h, const uint32_t *prompt_ids, uint32_t num_prompt,
                       uint32_t max_new_tokens, uint32_t max_steps, float t_max, float t_min,
                       float entropy_bound, float conf_thresh, uint32_t seed, int ignore_eos,
                       DgCanvasCb on_canvas, void *user_data, DgCGenStats *out_stats);

#ifdef __cplusplus
}
#endif
