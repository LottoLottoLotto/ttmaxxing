// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Standalone CLI driver for Qwen4-35B-A3B 1-chip bare-metal bring-up, parity check, and benchmarking.
#include "q4_runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<uint32_t> parse_ids(const std::string &s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(uint32_t(std::stoul(tok)));
    }
    return out;
}

int main(int argc, char **argv) {
    std::string q4q_path;
    std::string ple_dir = "/var/tmp/qwen4-35b-a3b/ple_int8";
    std::string ids_str = "9707,11,1265,374,279,6722,315,9625,30";
    std::string dump_logits_path;
    uint32_t max_kv_blocks = 512u;
    uint32_t gen_steps = 0u;
    bool ple_mmap = false;
    bool print_norms = false;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--q4q") && i + 1 < argc) q4q_path = argv[++i];
        else if (!std::strcmp(argv[i], "--ple-dir") && i + 1 < argc) ple_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--ids") && i + 1 < argc) ids_str = argv[++i];
        else if (!std::strcmp(argv[i], "--kv-blocks") && i + 1 < argc) max_kv_blocks = uint32_t(std::stoul(argv[++i]));
        else if (!std::strcmp(argv[i], "--gen") && i + 1 < argc) gen_steps = uint32_t(std::stoul(argv[++i]));
        else if (!std::strcmp(argv[i], "--dump-logits") && i + 1 < argc) dump_logits_path = argv[++i];
        else if (!std::strcmp(argv[i], "--ple-mmap")) ple_mmap = true;
        else if (!std::strcmp(argv[i], "--norms")) print_norms = true;
    }
    if (q4q_path.empty()) {
        std::fprintf(stderr, "Usage: qwen4-run --q4q <path.q4q> [--ids 1,2,3] [--gen N] [--norms] [--dump-logits out.bin]\n");
        return 1;
    }

    q4::Qwen4Runtime rt;
    rt.open(q4q_path, ple_dir, max_kv_blocks, 4u, ple_mmap);
    rt.reset_slot(0u);

    std::vector<uint16_t> pt(max_kv_blocks);
    for (uint32_t i = 0u; i < max_kv_blocks; ++i) pt[i] = uint16_t(i);
    rt.set_page_table(0u, pt.data(), max_kv_blocks);

    auto ids = parse_ids(ids_str);
    std::vector<float> logits(q4::kVocabSize);
    std::vector<float> norms(rt.num_layers());

    uint32_t last_argmax = 0u;
    float last_val = 0.0f;
    q4::DecodeStepStats last_st{};
    for (size_t i = 0; i < ids.size(); ++i) {
        const bool is_last = (i + 1 == ids.size());
        const uint32_t slot = 0u;
        const uint32_t pos = uint32_t(i);
        const uint32_t tid = ids[i];
        last_st = rt.decode_step(1u, &slot, &tid, &pos, &last_argmax, &last_val,
                                 (is_last && !dump_logits_path.empty()) ? logits.data() : nullptr,
                                 !is_last && gen_steps == 0u,
                                 (is_last && print_norms) ? norms.data() : nullptr);
        if (is_last) {
            std::printf("[prompt_last pos=%u] top1=%u (val=%.4f) wall=%.2f ms dev=%.2f ms "
                        "(hc=%.2f ple=%.2f gdn=%.2f fa=%.2f moe_gu=%.2f moe_dn=%.2f lmh=%.2f misc=%.2f)\n",
                        pos, last_argmax, last_val, last_st.wall_ms, last_st.dev_ms,
                        last_st.hc_ms, last_st.ple_ms, last_st.gdn_ms, last_st.fa_ms,
                        last_st.moe_gu_ms, last_st.moe_dn_ms, last_st.lmh_ms, last_st.misc_ms);
            if (print_norms) {
                std::printf("  sub_ms: hc[ss=%.2f hn=%.2f wd=%.2f wup=%.2f red4=%.2f] "
                            "gdn[qkvz=%.2f S=%.2f nz=%.2f out=%.2f] "
                            "fa[qkv=%.2f kvw=%.2f att=%.2f out=%.2f] "
                            "moe[rtr=%.2f gu=%.2f dn=%.2f]\n",
                            last_st.sub_ms[0], last_st.sub_ms[1], last_st.sub_ms[2], last_st.sub_ms[3], last_st.sub_ms[4],
                            last_st.sub_ms[5], last_st.sub_ms[6], last_st.sub_ms[7], last_st.sub_ms[8],
                            last_st.sub_ms[9], last_st.sub_ms[10], last_st.sub_ms[11], last_st.sub_ms[12],
                            last_st.sub_ms[13], last_st.sub_ms[14], last_st.sub_ms[15]);
                std::printf("layer_norms:");
                for (uint32_t l = 0u; l < rt.num_layers(); ++l) std::printf(" L%u=%.3f", l, norms[l]);
                std::printf("\n");
            }
            if (!dump_logits_path.empty()) {
                std::ofstream ofs(dump_logits_path, std::ios::binary);
                ofs.write((const char *)logits.data(), std::streamsize(logits.size() * sizeof(float)));
                std::printf("Wrote logits to %s\n", dump_logits_path.c_str());
            }
        }
    }

    if (gen_steps > 0u) {
        std::vector<uint32_t> gen_ids;
        double sum_wall = 0.0, sum_dev = 0.0;
        double s_hc = 0, s_ple = 0, s_gdn = 0, s_fa = 0, s_gu = 0, s_dn = 0, s_lmh = 0, s_misc = 0;
        uint32_t cur_tok = last_argmax;
        gen_ids.push_back(cur_tok);
        for (uint32_t step = 0u; step < gen_steps; ++step) {
            const uint32_t slot = 0u;
            const uint32_t pos = uint32_t(ids.size() + step);
            uint32_t nxt = 0u;
            float val = 0.0f;
            auto st = rt.decode_step(1u, &slot, &cur_tok, &pos, &nxt, &val);
            sum_wall += st.wall_ms;
            sum_dev += st.dev_ms;
            s_hc += st.hc_ms; s_ple += st.ple_ms; s_gdn += st.gdn_ms; s_fa += st.fa_ms;
            s_gu += st.moe_gu_ms; s_dn += st.moe_dn_ms; s_lmh += st.lmh_ms; s_misc += st.misc_ms;
            cur_tok = nxt;
            gen_ids.push_back(cur_tok);
        }
        const double avg_w = sum_wall / double(gen_steps);
        const double avg_d = sum_dev / double(gen_steps);
        std::printf("[gen %u steps] avg wall=%.2f ms (%.2f tok/s) | dev=%.2f ms (%.2f tok/s)\n",
                    gen_steps, avg_w, 1000.0 / avg_w, avg_d, 1000.0 / avg_d);
        std::printf("  breakdown (ms): hc=%.2f ple=%.2f gdn=%.2f fa=%.2f moe_gu=%.2f moe_dn=%.2f lmh=%.2f misc=%.2f\n",
                    s_hc / gen_steps, s_ple / gen_steps, s_gdn / gen_steps, s_fa / gen_steps,
                    s_gu / gen_steps, s_dn / gen_steps, s_lmh / gen_steps, s_misc / gen_steps);
        std::printf("  tokens:");
        for (auto t : gen_ids) std::printf(" %u", t);
        std::printf("\n");
    }

    rt.close();
    return 0;
}
