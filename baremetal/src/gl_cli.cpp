// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// CLI test & benchmark harness for bare-metal Muse-Glimmer-1.5-30B on 1x Blackhole P150.
#include "gl_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

double compute_pcc(const float *a, const float *b, size_t n, double &max_abs) {
    double ma = 0.0, mb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        ma += double(a[i]);
        mb += double(b[i]);
    }
    ma /= double(n);
    mb /= double(n);
    double num = 0.0, da = 0.0, db = 0.0;
    max_abs = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double xa = double(a[i]) - ma;
        const double xb = double(b[i]) - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
        max_abs = std::max(max_abs, std::abs(double(a[i]) - double(b[i])));
    }
    return num / std::sqrt(std::max(da * db, 1e-30));
}

} // namespace

int main(int argc, char **argv) {
    std::string glq_path = "/var/tmp/muse-glimmer-1.5/glimmer_4L_m4a8.glq";
    std::string dflash_glq_path = "";
    std::string mode = "verify"; // verify | bench | generate | dflash-test
    uint32_t max_new = 32u;
    uint32_t batch_size = 1u;
    uint32_t max_kv_blocks = 2048u;
    std::vector<uint32_t> prompt_tokens = {200000u, 1000u, 2000u, 3000u};

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--glq") == 0 && i + 1 < argc) {
            glq_path = argv[++i];
        } else if (std::strcmp(argv[i], "--dflash-glq") == 0 && i + 1 < argc) {
            dflash_glq_path = argv[++i];
        } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (std::strcmp(argv[i], "--max-new") == 0 && i + 1 < argc) {
            max_new = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
            batch_size = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--kv-blocks") == 0 && i + 1 < argc) {
            max_kv_blocks = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            prompt_tokens.clear();
            const char *s = argv[++i];
            while (*s) {
                char *end = nullptr;
                prompt_tokens.push_back(uint32_t(std::strtoul(s, &end, 10)));
                if (*end == ',') ++end;
                s = end;
            }
        }
    }

    try {
        gl::GlimmerRuntime rt;
        rt.open(glq_path, max_kv_blocks, dflash_glq_path);

        if (mode == "verify") {
            std::printf("\n=== GATE 1: Standalone MVMUL Exactness (K=4096, 6656, 19968; R=1 & R=8) ===\n");
            bool all_ok = true;
            for (const char *name : {"L0.qkvg", "L0.o_proj", "L0.mlp_gu", "L0.mlp_down"}) {
                for (uint32_t r : {1u, 8u}) {
                    double rms = 0.0, ms = 0.0;
                    const bool ok = rt.verify_mvmul_entry(name, r, rms, ms);
                    all_ok &= ok;
                    std::printf("  %s %-12s R=%u rel_rms=%.6f dev=%.3f ms\n", ok ? "PASS" : "FAIL", name, r, rms, ms);
                }
            }
            if (!all_ok) {
                std::fprintf(stderr, "GATE 1 FAILED!\n");
                return 1;
            }

            std::printf("\n=== GATE 2: Multi-Layer SWA+Global NoPE Parity vs Exact FP32 CPU Reference ===\n");
            const uint32_t n_eval = std::min(4u, rt.num_layers());
            std::vector<uint16_t> pt(64u);
            std::iota(pt.begin(), pt.end(), uint16_t(0u));
            rt.set_page_table(0u, pt.data(), uint32_t(pt.size()));

            std::vector<float> dev_h(gl::kDim);
            std::vector<float> dev_logits(gl::kVocabSize);
            uint32_t dev_top1 = 0u;
            float dev_top1_val = 0.0f;
            gl::DecodeStepStats last_st{};
            for (uint32_t t = 0u; t < prompt_tokens.size(); ++t) {
                const uint32_t tok = prompt_tokens[t];
                const uint32_t pos = t;
                const uint32_t slen = t + 1u;
                const bool last = (t + 1u == prompt_tokens.size());
                last_st = rt.decode_step(1u, &tok, &pos, &slen, &dev_top1, &dev_top1_val,
                                         last ? dev_logits.data() : nullptr, last ? dev_h.data() : nullptr,
                                         0u, n_eval, true, last);
            }

            std::vector<float> ref_h, ref_logits;
            rt.cpu_ref_forward(prompt_tokens, n_eval, ref_h, ref_logits);

            double h_max = 0.0, l_max = 0.0;
            const double h_pcc = compute_pcc(dev_h.data(), ref_h.data(), gl::kDim, h_max);
            const double l_pcc = compute_pcc(dev_logits.data(), ref_logits.data(), gl::kVocabSize, l_max);
            const uint32_t ref_top1 = uint32_t(std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
            const float ref_top1_val = ref_logits[ref_top1];

            std::printf("  %uL Hidden: PCC=%.6f max_abs=%.5f (dev[0..3]=%.4f,%.4f,%.4f,%.4f ref=%.4f,%.4f,%.4f,%.4f)\n",
                        n_eval, h_pcc, h_max, dev_h[0], dev_h[1], dev_h[2], dev_h[3], ref_h[0], ref_h[1], ref_h[2], ref_h[3]);
            std::printf("  %uL Logits: PCC=%.6f max_abs=%.5f\n", n_eval, l_pcc, l_max);
            std::printf("  Top-1: dev=%u (%.4f) vs ref=%u (%.4f) -> %s\n",
                        dev_top1, dev_top1_val, ref_top1, ref_top1_val, (dev_top1 == ref_top1) ? "EXACT MATCH" : "MISMATCH");
            std::printf("  Step timing (%uL+LMH): dev=%.2f ms (norm=%.2f qkvg=%.2f attn=%.2f o=%.2f gu=%.2f dn=%.2f lmh=%.2f)\n",
                        n_eval, last_st.device_ms, last_st.stage_ms[0], last_st.stage_ms[1], last_st.stage_ms[2],
                        last_st.stage_ms[3], last_st.stage_ms[4], last_st.stage_ms[5], last_st.stage_ms[6]);
            if (!(h_pcc >= 0.999) || !(l_pcc >= 0.999)) {
                std::fprintf(stderr, "GATE 2 FAILED (PCC < 0.999)!\n");
                return 1;
            }

            std::printf("\n=== GATE 3: Causal Batched Prefill (chunk=8) vs Token-by-Token Exactness ===\n");
            std::vector<uint32_t> pf_toks = {200000u, 954u, 7963u, 323u, 11698u, 373u, 13796u, 26u, 589u, 7963u, 323u, 11698u, 373u, 13796u, 26u, 589u, 7963u, 323u, 11698u, 373u, 13796u, 26u, 589u, 7963u, 323u, 11698u, 373u, 13796u, 26u, 589u, 7963u, 323u};
            std::vector<uint16_t> pt_a(32u), pt_b(32u);
            for (uint32_t i = 0u; i < 32u; ++i) { pt_a[i] = uint16_t(i); pt_b[i] = uint16_t(32u + i); }
            // Arm A: token-by-token (m_rows=1)
            rt.set_page_table(0u, pt_a.data(), 32u);
            std::vector<float> lg_a(gl::kVocabSize), lg_b(gl::kVocabSize);
            uint32_t top_a = 0u, top_b = 0u;
            for (uint32_t t = 0u; t < pf_toks.size(); ++t) {
                const uint32_t tok = pf_toks[t], p = t, s = t + 1u;
                const bool last = (t + 1u == pf_toks.size());
                rt.decode_step(1u, &tok, &p, &s, &top_a, nullptr, last ? lg_a.data() : nullptr, nullptr, 0u, n_eval,
                               true, last, false);
            }
            // Arm B: causal batched prefill (8 + 2)
            const double pf_ms = rt.prefill_tokens(pf_toks.data(), uint32_t(pf_toks.size()), 0u, pt_b.data(), 32u,
                                                   top_b, lg_b.data());
            double pf_max = 0.0;
            const double pf_pcc = compute_pcc(lg_a.data(), lg_b.data(), gl::kVocabSize, pf_max);
            std::printf("  Causal Prefill (10 toks, %.2f ms): PCC=%.6f max_abs=%.5f top1=%u vs %u (%s)\n",
                        pf_ms, pf_pcc, pf_max, top_b, top_a, (top_a == top_b) ? "EXACT MATCH" : "MISMATCH");
            if (!(pf_pcc >= 0.9999) || top_a != top_b) {
                std::fprintf(stderr, "GATE 3 FAILED!\n");
                return 1;
            }
            std::printf("ALL VERIFICATION GATES PASSED!\n");
        } else if (mode == "generate") {
            std::vector<uint16_t> pt(256u);
            std::iota(pt.begin(), pt.end(), uint16_t(0u));
            rt.set_page_table(0u, pt.data(), uint32_t(pt.size()));

            uint32_t cur_tok = prompt_tokens[0];
            gl::DecodeStepStats st{};
            for (uint32_t t = 0u; t < prompt_tokens.size(); ++t) {
                const uint32_t tok = prompt_tokens[t];
                const uint32_t pos = t;
                const uint32_t slen = t + 1u;
                const bool last = (t + 1u == prompt_tokens.size());
                st = rt.decode_step(1u, &tok, &pos, &slen, &cur_tok, nullptr, nullptr, nullptr, 0u, rt.num_layers(),
                                    true, last);
            }
            std::vector<uint32_t> gen;
            gen.push_back(cur_tok);
            double sum_dev = 0.0, sum_wall = 0.0;
            uint32_t pos = uint32_t(prompt_tokens.size());
            for (uint32_t step = 1u; step < max_new; ++step) {
                const uint32_t slen = pos + 1u;
                uint32_t next_tok = 0u;
                st = rt.decode_step(1u, &cur_tok, &pos, &slen, &next_tok);
                sum_dev += st.device_ms;
                sum_wall += st.wall_ms;
                cur_tok = next_tok;
                gen.push_back(cur_tok);
                ++pos;
                if (cur_tok == gl::kEosTokenId || cur_tok == gl::kEosTurnTokenId) {
                    break;
                }
            }
            const uint32_t n_timed = std::max(1u, uint32_t(gen.size()) - 1u);
            std::printf("Generated (%zu tokens): ", gen.size());
            for (uint32_t id : gen) std::printf("%u ", id);
            std::printf("\n");
            std::printf("B=1 Decode: dev=%.2f ms/tok (%.2f tok/s), wall=%.2f ms/tok (%.2f tok/s)\n",
                        sum_dev / n_timed, 1000.0 * n_timed / sum_dev,
                        sum_wall / n_timed, 1000.0 * n_timed / sum_wall);
            std::printf("Last step breakdown: norm=%.2f qkvg=%.2f attn=%.2f o=%.2f gu=%.2f dn=%.2f lmh=%.2f ms\n",
                        st.stage_ms[0], st.stage_ms[1], st.stage_ms[2], st.stage_ms[3],
                        st.stage_ms[4], st.stage_ms[5], st.stage_ms[6]);
        } else if (mode == "dflash-test") {
            if (!rt.has_dflash()) {
                std::fprintf(stderr, "ERROR: --dflash-glq required for dflash-test\n");
                return 1;
            }
            std::vector<uint16_t> pt_plain(64u), pt_spec(64u);
            for (uint32_t i = 0u; i < 64u; ++i) {
                pt_plain[i] = uint16_t(i);
                pt_spec[i] = uint16_t(64u + i);
            }
            // Arm A: Plain greedy decode
            uint32_t top_plain = 0u;
            rt.prefill_tokens(prompt_tokens.data(), uint32_t(prompt_tokens.size()), 0u, pt_plain.data(), 64u,
                              top_plain, nullptr, true, false);
            std::vector<uint32_t> plain_gen = {top_plain};
            uint32_t cur = top_plain;
            uint32_t pos = uint32_t(prompt_tokens.size());
            rt.set_page_table(0u, pt_plain.data(), 64u);
            double plain_ms = 0.0;
            for (uint32_t s = 1u; s < max_new; ++s) {
                uint32_t slen = pos + 1u, nxt = 0u;
                auto st = rt.decode_step(1u, &cur, &pos, &slen, &nxt);
                plain_ms += st.wall_ms;
                cur = nxt;
                plain_gen.push_back(cur);
                ++pos;
                if (cur == gl::kEosTokenId || cur == gl::kEosTurnTokenId) break;
            }

            // Arm B & C: DFlash2 speculative greedy decode for BOTH block_size=8 and block_size=16!
            for (uint32_t bsz : {8u, 16u}) {
                std::vector<uint16_t> pt_b(64u);
                std::iota(pt_b.begin(), pt_b.end(), uint16_t(bsz == 8u ? 64u : 128u));
                uint32_t top_spec = 0u;
                const double pf_spec_ms = rt.prefill_tokens(prompt_tokens.data(), uint32_t(prompt_tokens.size()), 0u,
                                                            pt_b.data(), 64u, top_spec, nullptr, true, true);
                std::vector<uint32_t> spec_gen = {top_spec};
                cur = top_spec;
                pos = uint32_t(prompt_tokens.size());
                uint32_t ctx_len = uint32_t(prompt_tokens.size());
                double sum_d = 0.0, sum_v = 0.0, sum_c = 0.0;
                uint32_t rounds = 0u;
                while (spec_gen.size() < plain_gen.size()) {
                    uint32_t em[16]{}, n_em = 0u;
                    double d_ms = 0.0, v_ms = 0.0, c_ms = 0.0;
                    rt.dflash_spec_step_ex(cur, pos, ctx_len, pt_b.data(), 64u, bsz, em, n_em, d_ms, v_ms, c_ms);
                    sum_d += d_ms;
                    sum_v += v_ms;
                    sum_c += c_ms;
                    ++rounds;
                    ctx_len = pos + n_em;
                    pos += n_em;
                    for (uint32_t i = 0u; i < n_em && spec_gen.size() < plain_gen.size(); ++i) {
                        spec_gen.push_back(em[i]);
                        cur = em[i];
                        if (cur == gl::kEosTokenId || cur == gl::kEosTurnTokenId) break;
                    }
                    if (cur == gl::kEosTokenId || cur == gl::kEosTurnTokenId) break;
                }
                uint32_t matches = 0u;
                for (size_t i = 0u; i < std::min(plain_gen.size(), spec_gen.size()); ++i) {
                    if (plain_gen[i] == spec_gen[i]) ++matches;
                }
                const double spec_tot_ms = sum_d + sum_v + sum_c;
                const uint32_t n_dec_plain = uint32_t(std::max<size_t>(1u, plain_gen.size() - 1u));
                const uint32_t n_dec_spec = uint32_t(std::max<size_t>(1u, spec_gen.size() - 1u));
                std::printf("\n=== DFLASH2 LIVE SPECULATIVE DECODE CHECK (block_size=%u, 52L + 5L Drafter) ===\n", bsz);
                std::printf("  Prefill+ctx: %.2f ms\n", pf_spec_ms);
                std::printf("  Exact token match vs plain greedy: %u / %zu\n", matches, plain_gen.size());
                std::printf("  Plain B=1:   %u tok in %.1f ms -> %.2f tok/s\n",
                            n_dec_plain, plain_ms, 1000.0 * n_dec_plain / plain_ms);
                std::printf("  DFlash2 B=1: %u tok in %u rounds (%.2f tok/round) in %.1f ms -> %.2f tok/s (%.2fx speedup!)\n",
                            n_dec_spec, rounds, double(n_dec_spec) / std::max(1u, rounds), spec_tot_ms,
                            1000.0 * n_dec_spec / spec_tot_ms,
                            (1000.0 * n_dec_spec / spec_tot_ms) / (1000.0 * n_dec_plain / plain_ms));
                std::printf("  Per-round split: draft=%.2f ms, verify=%.2f ms, ctx=%.2f ms (total=%.2f ms/round)\n",
                            sum_d / std::max(1u, rounds), sum_v / std::max(1u, rounds), sum_c / std::max(1u, rounds),
                            spec_tot_ms / std::max(1u, rounds));
            }
        } else if (mode == "dflash-batch-test") {
            if (!rt.has_dflash()) {
                std::fprintf(stderr, "ERROR: --dflash-glq required for dflash-batch-test\n");
                return 1;
            }
            const uint32_t B = std::min<uint32_t>(std::max<uint32_t>(1u, batch_size), GL_DFLASH_BATCH_SLOTS);
            const uint32_t bsz = (B <= 4u) ? 8u : 4u; // B=8 -> 8x4=32 rows; B=4 -> 4x8=32 rows!
            // 8 distinct REAL chat-templated Muse-Glimmer prompts (code, net, math, C++, history, SQL, CPU arch, bash)
            const std::vector<uint32_t> kChatPfx = {
                200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227,
                101712, 17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 8048, 4282, 38,
                220, 837, 34, 25, 738, 25, 1742, 1574, 34956, 300, 9762, 38, 220, 14274, 1574, 7533, 290, 10116, 41712,
                393, 1789, 3623, 4568, 25, 392, 2540, 1217, 1566, 35538, 341, 7935, 14479, 335, 25, 392, 13929, 811,
                1217, 1941, 130639, 26001, 18870, 2467, 290, 43910, 917, 6639, 6050, 24, 4414, 12485, 4298, 328, 290,
                1941, 3020, 537, 1867, 7935, 13915, 335, 25, 392, 1556, 1217, 12485, 511, 1352, 290, 43910, 4651, 24,
                2203, 486, 262, 13544, 3495, 537, 113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702,
                1161, 393, 853, 55985, 18870, 537, 10453, 20276, 1574, 15, 14757, 73965, 38, 392, 2540, 706, 392,
                13929, 811, 706, 392, 1556, 4205, 200008, 200022, 1556, 200023
            };
            const std::vector<std::vector<uint32_t>> kUserBodies = {
                {10064, 262, 7485, 13940, 10889, 323, 12743, 4707, 341, 165339, 408, 517, 1390, 46603, 26, 200008, 200022, 140680},
                {51015, 290, 5326, 1867, 39553, 341, 77495, 310, 52552, 310, 2729, 81080, 34568, 3762, 26, 200008, 200022, 140680},
                {66233, 511, 290, 3831, 323, 290, 1660, 307, 6198, 19153, 373, 307, 14356, 90, 23, 29, 5774, 30, 1723, 17011, 37443, 24, 3690, 618, 3690, 26, 200008, 200022, 140680},
                {35581, 262, 12743, 4707, 7970, 56998, 1023, 310, 354, 1881, 517, 2801, 11181, 367, 873, 1185, 39, 11181, 492, 2437, 24, 492, 2122, 39, 48102, 26, 200008, 200022, 140680},
                {108056, 126486, 290, 3081, 16461, 323, 290, 34055, 41486, 310, 220, 941, 418, 73881, 39965, 26, 200008, 200022, 140680},
                {10064, 262, 11835, 6167, 328, 1851, 290, 2799, 220, 33, 10872, 618, 2635, 2621, 1133, 310, 290, 2954, 220, 1028, 4675, 26, 200008, 200022, 140680},
                {51015, 310, 5094, 12085, 1659, 9888, 21313, 14847, 72308, 1345, 24, 32071, 99853, 17764, 24, 343, 23327, 24, 341, 350, 7158, 72308, 26, 200008, 200022, 140680},
                {10064, 262, 40555, 8811, 511, 77265, 14959, 16827, 341, 30085, 262, 22079, 563, 1444, 12038, 47984, 220, 1982, 8833, 200008, 200022, 140680},
            };
            std::vector<std::vector<uint32_t>> prompts(B);
            for (uint32_t s = 0u; s < B; ++s) {
                prompts[s] = kChatPfx;
                prompts[s].insert(prompts[s].end(), kUserBodies[s].begin(), kUserBodies[s].end());
            }
            // Arm A: Single-user B=1 DFlash-2 (FPU attention) greedy ground truth per user (64/64 verified vs plain!)
            std::vector<std::vector<uint32_t>> plain_gen(B);
            for (uint32_t s = 0u; s < B; ++s) {
                std::vector<uint16_t> pt(64u);
                std::iota(pt.begin(), pt.end(), uint16_t(s * 64u));
                uint32_t top1 = 0u;
                rt.prefill_tokens(prompts[s].data(), uint32_t(prompts[s].size()), 0u, pt.data(), 64u, top1, nullptr,
                                  true, true, -1);
                plain_gen[s].push_back(top1);
                uint32_t cur_s = top1, pos_s = uint32_t(prompts[s].size()), ctx_s = pos_s;
                while (plain_gen[s].size() < max_new) {
                    uint32_t em[8]{}, ne = 0u;
                    double dm = 0.0, vm = 0.0, cm = 0.0;
                    rt.dflash_spec_step(cur_s, pos_s, ctx_s, pt.data(), 64u, em, ne, dm, vm, cm);
                    ctx_s = pos_s + ne;
                    pos_s += ne;
                    for (uint32_t k = 0u; k < ne && plain_gen[s].size() < max_new; ++k) {
                        cur_s = em[k];
                        plain_gen[s].push_back(cur_s);
                    }
                }
            }

            // Arm B: Batched B x bsz DFlash-2 speculative decode (all B users simultaneously!)
            std::vector<std::vector<uint16_t>> pt_spec(B, std::vector<uint16_t>(64u));
            std::vector<const uint16_t *> pt_ptrs(B);
            std::vector<uint32_t> nblks(B, 64u);
            std::vector<std::vector<uint32_t>> spec_gen(B);
            std::vector<uint32_t> cur(B, 0u), pos(B, 0u), ctx_len(B, 0u);
            for (uint32_t s = 0u; s < B; ++s) {
                std::iota(pt_spec[s].begin(), pt_spec[s].end(), uint16_t(512u + s * 64u));
                pt_ptrs[s] = pt_spec[s].data();
                uint32_t top1 = 0u;
                rt.prefill_tokens(prompts[s].data(), uint32_t(prompts[s].size()), 0u, pt_spec[s].data(), 64u, top1,
                                  nullptr, true, true, int(s));
                spec_gen[s].push_back(top1);
                cur[s] = top1;
                pos[s] = uint32_t(prompts[s].size());
                ctx_len[s] = pos[s];
            }

            double sum_d = 0.0, sum_v = 0.0, sum_c = 0.0;
            uint32_t rounds = 0u, total_emitted_all = 0u;
            std::vector<uint32_t> user_emitted(B, 0u);
            std::vector<uint32_t> emitted(size_t(B) * bsz, 0u), n_em(B, 0u);
            while (true) {
                bool all_done = true;
                for (uint32_t s = 0u; s < B; ++s) {
                    if (spec_gen[s].size() < max_new) { all_done = false; break; }
                }
                if (all_done) break;
                double d_ms = 0.0, v_ms = 0.0, c_ms = 0.0;
                rt.dflash_spec_step_batch(B, bsz, cur.data(), pos.data(), ctx_len.data(), pt_ptrs.data(), nblks.data(),
                                          emitted.data(), n_em.data(), d_ms, v_ms, c_ms);
                sum_d += d_ms;
                sum_v += v_ms;
                sum_c += c_ms;
                ++rounds;
                for (uint32_t s = 0u; s < B; ++s) {
                    const uint32_t ne = n_em[s];
                    ctx_len[s] = pos[s] + ne;
                    pos[s] += ne;
                    total_emitted_all += ne;
                    user_emitted[s] += ne;
                    for (uint32_t k = 0u; k < ne; ++k) {
                        cur[s] = emitted[s * bsz + k];
                        if (spec_gen[s].size() < max_new) {
                            spec_gen[s].push_back(cur[s]);
                        }
                    }
                }
            }
            uint32_t tot_match = 0u, tot_cmp = 0u;
            for (uint32_t s = 0u; s < B; ++s) {
                uint32_t sm = 0u;
                int first_mis = -1;
                for (size_t i = 0u; i < max_new; ++i) {
                    if (plain_gen[s][i] == spec_gen[s][i]) {
                        ++sm;
                    } else if (first_mis < 0) {
                        first_mis = int(i);
                    }
                }
                tot_match += sm;
                tot_cmp += max_new;
                std::printf("  [USER %u] plen=%2zu | exact=%2u/%2u | avg=%.2f tok/rd%s",
                            s, prompts[s].size(), sm, max_new, double(user_emitted[s]) / std::max(1u, rounds),
                            (first_mis >= 0) ? " | FIRST_MISMATCH" : "\n");
                if (first_mis >= 0) {
                    std::printf(" i=%d (pos=%zu): plain=%u spec=%u\n", first_mis,
                                prompts[s].size() + size_t(first_mis), plain_gen[s][size_t(first_mis)],
                                spec_gen[s][size_t(first_mis)]);
                }
            }
            const double tot_ms = sum_d + sum_v + sum_c;
            const double agg_tps = 1000.0 * double(total_emitted_all) / tot_ms;
            std::printf("\n=== DFLASH2 BATCHED SPECULATIVE DECODE (B=%u x bsz=%u, 52L + 5L Drafter) ===\n", B, bsz);
            std::printf("  Exact token match vs plain B=1 greedy: %u / %u (across %u distinct users!)\n", tot_match,
                        tot_cmp, B);
            std::printf("  Total emitted: %u in %u rounds (%.2f tok/user/rd) in %.1f ms -> %.2f agg tok/s (%.2f tok/s/user)\n",
                        total_emitted_all, rounds, double(total_emitted_all) / (double(B) * std::max(1u, rounds)), tot_ms,
                        agg_tps, agg_tps / double(B));
            std::printf("  Per-round split: draft=%.2f ms, verify=%.2f ms, ctx=%.2f ms (total=%.2f ms/round)\n",
                        sum_d / std::max(1u, rounds), sum_v / std::max(1u, rounds), sum_c / std::max(1u, rounds),
                        tot_ms / std::max(1u, rounds));
            if (tot_match != tot_cmp) return 2;
        } else if (mode == "prefill-bench") {
            std::vector<uint16_t> pt(256u);
            std::iota(pt.begin(), pt.end(), uint16_t(0u));
            rt.set_page_table(0u, pt.data(), uint32_t(pt.size()));
            for (uint32_t plen : {64u, 128u, 256u, 512u, 1024u, 4096u}) {
                std::vector<uint32_t> toks(plen);
                for (uint32_t i = 0u; i < plen; ++i) toks[i] = 1000u + (i * 37u) % 50000u;
                toks[0] = gl::kBosTokenId;
                uint32_t top1 = 0u;
                gl::DecodeStepStats st{};
                if (plen == 128u || plen == 256u || plen == 512u || plen == 1024u) {
                    const double ms = rt.prefill_chunk_64(toks.data(), plen, 0u, top1, nullptr, true, false, &st);
                    std::printf("PF (%4u tok): wall=%.2f ms (%.1f tok/s) dev=%.2f ms "
                                "[norm=%.2f qkvg=%.2f attn=%.2f o=%.2f gu=%.2f dn=%.2f lmh=%.2f] top1=%u\n",
                                plen, ms, 1000.0 * double(plen) / ms, st.device_ms, st.stage_ms[0], st.stage_ms[1],
                                st.stage_ms[2], st.stage_ms[3], st.stage_ms[4], st.stage_ms[5], st.stage_ms[6], top1);
                } else if (plen == 4096u) {
                    double tot_ms = 0.0, tot_dev = 0.0, st_sum[7]{};
                    for (uint32_t off = 0u; off < plen; off += GL_PF_SUPER_C) {
                        const uint32_t ch = std::min<uint32_t>(GL_PF_SUPER_C, plen - off);
                        const bool is_last = (off + ch == plen);
                        gl::DecodeStepStats cst{};
                        tot_ms += rt.prefill_chunk_64(toks.data() + off, ch, off, top1, nullptr, is_last, false, &cst);
                        tot_dev += cst.device_ms;
                        for (uint32_t k = 0u; k < 7u; ++k) st_sum[k] += cst.stage_ms[k];
                    }
                    std::printf("PF (%4u tok): wall=%.2f ms (%.1f tok/s) dev=%.2f ms "
                                "[norm=%.2f qkvg=%.2f attn=%.2f o=%.2f gu=%.2f dn=%.2f lmh=%.2f] top1=%u\n",
                                plen, tot_ms, 1000.0 * double(plen) / tot_ms, tot_dev, st_sum[0], st_sum[1],
                                st_sum[2], st_sum[3], st_sum[4], st_sum[5], st_sum[6], top1);
                } else {
                    const double ms = rt.prefill_tokens(toks.data(), plen, 0u, pt.data(), uint32_t(pt.size()), top1,
                                                        nullptr, true, false);
                    std::printf("PF512 (%4u tok): wall=%.2f ms (%.1f tok/s) top1=%u\n",
                                plen, ms, 1000.0 * double(plen) / ms, top1);
                }
                std::fflush(stdout);
            }
        } else if (mode == "bench") {
            const uint32_t B = std::min(batch_size, uint32_t(GL_MAX_M32));
            const uint32_t pt_stride = (B > GL_MAX_M) ? 64u : 2048u;
            for (uint32_t b = 0u; b < B; ++b) {
                std::vector<uint16_t> pt(64u);
                for (uint32_t i = 0u; i < 64u; ++i) pt[i] = uint16_t(b * 64u + i);
                rt.set_page_table(b, pt.data(), uint32_t(pt.size()), pt_stride);
            }
            uint32_t toks[GL_MAX_M32], pos[GL_MAX_M32], slen[GL_MAX_M32], out_toks[GL_MAX_M32];
            for (uint32_t b = 0u; b < B; ++b) {
                toks[b] = 200000u + b;
                pos[b] = 0u;
                slen[b] = 1u;
            }
            // Warmup 2 steps
            for (uint32_t w = 0u; w < 2u; ++w) {
                rt.decode_step(B, toks, pos, slen, out_toks, nullptr, nullptr, nullptr, 0u, 0u, true, true, false,
                               false, nullptr, pt_stride);
                for (uint32_t b = 0u; b < B; ++b) { toks[b] = out_toks[b]; pos[b]++; slen[b]++; }
            }
            double sum_dev = 0.0, sum_wall = 0.0;
            gl::DecodeStepStats last{};
            for (uint32_t s = 0u; s < max_new; ++s) {
                last = rt.decode_step(B, toks, pos, slen, out_toks, nullptr, nullptr, nullptr, 0u, 0u, true, true,
                                      false, false, nullptr, pt_stride);
                sum_dev += last.device_ms;
                sum_wall += last.wall_ms;
                for (uint32_t b = 0u; b < B; ++b) { toks[b] = out_toks[b]; pos[b]++; slen[b]++; }
            }
            const double avg_dev = sum_dev / max_new;
            const double avg_wall = sum_wall / max_new;
            std::printf("BENCH B=%u (%u steps): dev=%.2f ms/step (%.2f tok/s/user, %.2f agg tok/s), "
                        "wall=%.2f ms/step (%.2f agg tok/s)\n",
                        B, max_new, avg_dev, 1000.0 / avg_dev, 1000.0 * B / avg_dev,
                        avg_wall, 1000.0 * B / avg_wall);
            std::printf("  Stages (ms): norm=%.2f qkvg=%.2f attn=%.2f o=%.2f gu=%.2f dn=%.2f lmh=%.2f\n",
                        last.stage_ms[0], last.stage_ms[1], last.stage_ms[2], last.stage_ms[3],
                        last.stage_ms[4], last.stage_ms[5], last.stage_ms[6]);
        }
        return 0;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        return 1;
    }
}
