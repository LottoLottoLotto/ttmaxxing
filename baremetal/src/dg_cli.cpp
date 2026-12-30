// CLI runner & profiler for bare-metal DiffusionGemma-26B-A4B-it on 1x Blackhole P150a.
#include "dg_runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

static std::vector<uint32_t> parse_ids(const char *s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(uint32_t(std::strtoul(tok.c_str(), nullptr, 10)));
    }
    return out;
}

int main(int argc, char **argv) {
    std::string dgq = "/var/tmp/diffusiongemma/dg26b_bfp4.dgq";
    std::string emb = "/var/tmp/diffusiongemma/embed_tokens.bf16";
    std::vector<uint32_t> ids = {2, 105, 2364, 107, 4103, 563, 506, 8205, 3868, 236881, 106, 107, 105, 4368, 107};
    dg::DgGenConfig cfg{};

    bool synth = false;
    uint32_t prompt_len = 0u;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dgq") && i + 1 < argc) dgq = argv[++i];
        else if (!std::strcmp(argv[i], "--emb") && i + 1 < argc) emb = argv[++i];
        else if (!std::strcmp(argv[i], "--ids") && i + 1 < argc) ids = parse_ids(argv[++i]);
        else if (!std::strcmp(argv[i], "--prompt-len") && i + 1 < argc) prompt_len = uint32_t(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--steps") && i + 1 < argc) cfg.max_denoising_steps = uint32_t(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--max-tokens") && i + 1 < argc) cfg.max_new_tokens = uint32_t(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--norms")) cfg.debug_norms = true;
        else if (!std::strcmp(argv[i], "--synth")) synth = true;
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) cfg.seed = uint32_t(std::atoi(argv[++i]));
    }
    if (prompt_len > 0u) {
        ids.resize(prompt_len);
        for (uint32_t i = 0u; i < prompt_len; ++i) ids[i] = 100u + (i % 1000u);
    }

    dg::DiffusionGemmaRuntime rt;
    if (synth) rt.open_synthetic(emb, 256u);
    else rt.open(dgq, emb, 2048u);

    auto res = rt.generate(ids, cfg);
    std::printf("[dg-run] canvases=%u steps=%u tokens=%zu | encode=%.1f ms | decode=%.1f ms (%.1f tok/s, %.1f ms/step)\n",
                res.num_canvases, res.total_steps, res.tokens.size(),
                res.encode_ms, res.decode_ms, res.tok_per_s,
                res.total_steps ? (res.decode_ms / double(res.total_steps)) : 0.0);
    const auto &s = res.last_step;
    std::printf("  last_step (ms): wall=%.2f dev=%.2f (sc=%.2f qkv=%.2f fa=%.2f o=%.2f mlp=%.2f rtr=%.2f moe=%.2f lmh=%.2f host=%.2f)\n",
                s.wall_ms, s.dev_ms, s.sc_ms, s.qkv_ms, s.fa_ms, s.o_ms, s.mlp_ms, s.moe_rtr_ms, s.moe_exp_ms, s.lmh_ms, s.host_ms);
    if (!res.layer_norms.empty()) {
        std::printf("  layer_norms:");
        for (size_t l = 0; l < res.layer_norms.size(); ++l) std::printf(" L%zu=%.2f", l, res.layer_norms[l]);
        std::printf("\n");
    }
    std::printf("  tokens:");
    for (size_t i = 0; i < std::min<size_t>(res.tokens.size(), 64u); ++i) std::printf(" %u", res.tokens[i]);
    std::printf("\n");
    return 0;
}
