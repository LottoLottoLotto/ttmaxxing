#include "dg_c_api.h"
#include "dg_runtime.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

struct DgHandle {
    std::unique_ptr<dg::DiffusionGemmaRuntime> rt;
};

extern "C" {

DgHandle *dg_open(const char *dgq_path, const char *emb_bf16_path, uint32_t max_fa_kv_blocks) {
    try {
        auto *h = new DgHandle();
        h->rt = std::make_unique<dg::DiffusionGemmaRuntime>();
        h->rt->open(dgq_path, emb_bf16_path, max_fa_kv_blocks);
        return h;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[dg_c_api] dg_open failed: %s\n", e.what());
        return nullptr;
    }
}

void dg_close(DgHandle *h) {
    if (!h) return;
    h->rt.reset();
    delete h;
}

double dg_boot_ms(const DgHandle *h) {
    return (h && h->rt) ? h->rt->boot_ms() : 0.0;
}

int dg_generate(DgHandle *h, const uint32_t *prompt_ids, uint32_t num_prompt,
                uint32_t max_new_tokens, uint32_t max_steps, float t_max, float t_min,
                float entropy_bound, float conf_thresh, uint32_t seed,
                uint32_t *out_tokens, uint32_t max_out_tokens, DgCGenStats *out_stats) {
    if (!h || !h->rt) return -1;
    try {
        std::vector<uint32_t> pids(prompt_ids, prompt_ids + num_prompt);
        dg::DgGenConfig cfg{};
        cfg.max_new_tokens = max_new_tokens;
        cfg.max_denoising_steps = max_steps;
        cfg.t_max = t_max;
        cfg.t_min = t_min;
        cfg.entropy_bound = entropy_bound;
        cfg.confidence_threshold = conf_thresh;
        cfg.seed = seed;
        auto res = h->rt->generate(pids, cfg);
        const uint32_t n_copy = uint32_t(std::min<size_t>(res.tokens.size(), max_out_tokens));
        if (out_tokens && n_copy > 0u) std::memcpy(out_tokens, res.tokens.data(), n_copy * sizeof(uint32_t));
        if (out_stats) {
            out_stats->num_canvases = res.num_canvases;
            out_stats->total_steps = res.total_steps;
            out_stats->num_tokens = uint32_t(res.tokens.size());
            out_stats->encode_ms = res.encode_ms;
            out_stats->decode_ms = res.decode_ms;
            out_stats->tok_per_s = res.tok_per_s;
            out_stats->last_wall_ms = res.last_step.wall_ms;
            out_stats->last_dev_ms = res.last_step.dev_ms;
            out_stats->sc_ms = res.last_step.sc_ms;
            out_stats->qkv_ms = res.last_step.qkv_ms;
            out_stats->fa_ms = res.last_step.fa_ms;
            out_stats->o_ms = res.last_step.o_ms;
            out_stats->mlp_ms = res.last_step.mlp_ms;
            out_stats->moe_rtr_ms = res.last_step.moe_rtr_ms;
            out_stats->moe_exp_ms = res.last_step.moe_exp_ms;
            out_stats->lmh_ms = res.last_step.lmh_ms;
        }
        return int(n_copy);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[dg_c_api] dg_generate failed: %s\n", e.what());
        return -2;
    }
}

int dg_generate_stream(DgHandle *h, const uint32_t *prompt_ids, uint32_t num_prompt,
                       uint32_t max_new_tokens, uint32_t max_steps, float t_max, float t_min,
                       float entropy_bound, float conf_thresh, uint32_t seed, int ignore_eos,
                       DgCanvasCb on_canvas, void *user_data, DgCGenStats *out_stats) {
    if (!h || !h->rt) return -1;
    try {
        std::vector<uint32_t> pids(prompt_ids, prompt_ids + num_prompt);
        dg::DgGenConfig cfg{};
        cfg.max_new_tokens = max_new_tokens;
        cfg.max_denoising_steps = max_steps;
        cfg.t_max = t_max;
        cfg.t_min = t_min;
        cfg.entropy_bound = entropy_bound;
        cfg.confidence_threshold = conf_thresh;
        cfg.seed = seed;
        cfg.eos_early_stop = (ignore_eos == 0);
        if (on_canvas) {
            cfg.on_canvas = [on_canvas, user_data](const uint32_t *toks, uint32_t n) -> bool {
                return on_canvas(toks, n, user_data) != 0;
            };
        }
        auto res = h->rt->generate(pids, cfg);
        if (out_stats) {
            out_stats->num_canvases = res.num_canvases;
            out_stats->total_steps = res.total_steps;
            out_stats->num_tokens = uint32_t(res.tokens.size());
            out_stats->encode_ms = res.encode_ms;
            out_stats->decode_ms = res.decode_ms;
            out_stats->tok_per_s = res.tok_per_s;
            out_stats->last_wall_ms = res.last_step.wall_ms;
            out_stats->last_dev_ms = res.last_step.dev_ms;
            out_stats->sc_ms = res.last_step.sc_ms;
            out_stats->qkv_ms = res.last_step.qkv_ms;
            out_stats->fa_ms = res.last_step.fa_ms;
            out_stats->o_ms = res.last_step.o_ms;
            out_stats->mlp_ms = res.last_step.mlp_ms;
            out_stats->moe_rtr_ms = res.last_step.moe_rtr_ms;
            out_stats->moe_exp_ms = res.last_step.moe_exp_ms;
            out_stats->lmh_ms = res.last_step.lmh_ms;
        }
        return int(res.tokens.size());
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[dg_c_api] dg_generate_stream failed: %s\n", e.what());
        return -2;
    }
}

} // extern "C"
