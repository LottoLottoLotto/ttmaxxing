// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// CLI benchmark & parity driver for Inkling-2-Mini bare-metal P150 runtime.
#include "ink_runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    std::string inkq = "/var/tmp/inkling2-baremetal/inkling2_24L_gptq4x.inkq";
    std::string mtp_path;
    uint32_t steps = 64u;
    std::string prompt_csv;
    std::string dump_logits_path;
    std::string dump_apps_path;
    bool use_prefill = false;
    uint32_t prefill_bench = 0u;
    uint32_t batch_bench = 0u;
    uint32_t spec_bench = 0u;
    uint32_t k_draft = 7u;
    uint32_t max_slots = 4u;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--inkq" && i + 1 < argc) inkq = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
        else if (a == "--steps" && i + 1 < argc) steps = uint32_t(std::atoi(argv[++i]));
        else if (a == "--prompt" && i + 1 < argc) prompt_csv = argv[++i];
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--dump-apps" && i + 1 < argc) dump_apps_path = argv[++i];
        else if (a == "--use-prefill") use_prefill = true;
        else if (a == "--prefill-bench" && i + 1 < argc) prefill_bench = uint32_t(std::atoi(argv[++i]));
        else if (a == "--k-draft" && i + 1 < argc) k_draft = uint32_t(std::atoi(argv[++i]));
        else if (a == "--spec-bench" && i + 1 < argc) {
            spec_bench = uint32_t(std::atoi(argv[++i]));
            if (spec_bench > max_slots) max_slots = spec_bench;
        }
        else if (a == "--batch-bench" && i + 1 < argc) {
            batch_bench = uint32_t(std::atoi(argv[++i]));
            if (batch_bench > max_slots) max_slots = batch_bench;
        }
    }

    ink::Inkling2Runtime rt;
    rt.open(inkq, 512u, max_slots, mtp_path);

    std::vector<uint16_t> pt(512u);
    for (uint32_t i = 0u; i < 512u; ++i) pt[i] = uint16_t(i);
    for (uint32_t s = 0u; s < max_slots; ++s) {
        rt.set_page_table(s, pt.data(), uint32_t(pt.size()));
        rt.reset_slot(s);
    }

    // Mode 1: Prefill benchmark
    if (prefill_bench > 0u) {
        std::vector<uint32_t> toks(prefill_bench);
        for (uint32_t i = 0u; i < prefill_bench; ++i) toks[i] = 100u + (i % 1000u);
        uint32_t next_tok = 0u;
        float next_val = 0.0f;
        auto st = rt.prefill_tokens(0u, toks.data(), prefill_bench, 0u, &next_tok, &next_val);
        std::printf("PREFILL N=%u: wall=%.2f ms (%.1f tok/s), dev=%.2f ms | attn=%.2f gu=%.2f dn=%.2f glue=%.2f lmh=%.2f | next=%u (%.3f)\n",
                    prefill_bench, st.wall_ms, 1000.0 * prefill_bench / st.wall_ms, st.dev_ms,
                    st.attn_ms, st.moe_gu_ms, st.moe_dn_ms, st.glue_ms, st.lmh_ms, next_tok, next_val);
        rt.close();
        return 0;
    }

    // Mode 2b: Shared MTP Block-8 speculative decode benchmark (U = 1..4 users, K = 1..7!)
    if (spec_bench > 0u) {
        std::vector<uint32_t> prompt;
        if (!prompt_csv.empty()) {
            const char *p = prompt_csv.c_str();
            while (*p) {
                char *end = nullptr;
                unsigned long v = std::strtoul(p, &end, 10);
                if (end == p) break;
                prompt.push_back(uint32_t(v));
                p = (*end == ',') ? (end + 1) : end;
            }
        } else {
            prompt = {1u, 2u, 3u, 4u};
        }
        std::vector<uint32_t> slots(spec_bench), anchors(spec_bench), pos(spec_bench);
        for (uint32_t u = 0u; u < spec_bench; ++u) {
            slots[u] = u;
            uint32_t nt = 0u; float nv = 0.0f;
            rt.prefill_tokens(u, prompt.data(), uint32_t(prompt.size()), 0u, &nt, &nv, nullptr, false, true);
            anchors[u] = nt;
            pos[u] = uint32_t(prompt.size());
        }
        std::vector<uint32_t> em_flat(spec_bench * 8u), n_em(spec_bench);
        std::vector<uint32_t> u0_gen;
        double tot_ms = 0.0, d_ms = 0.0, v_ms = 0.0, c_ms = 0.0, x_ms = 0.0;
        double va = 0.0, vgu = 0.0, vdn = 0.0, vgl = 0.0, vlm = 0.0;
        uint32_t tot_em = 0u, tot_dr = 0u, rounds = 0u;
        while (u0_gen.size() < steps) {
            auto st = rt.spec_step_batch(spec_bench, slots.data(), anchors.data(), pos.data(), k_draft,
                                         em_flat.data(), n_em.data());
            tot_ms += st.total_ms; d_ms += st.draft_ms; v_ms += st.verify_ms; c_ms += st.commit_ms; x_ms += st.ctx_ms;
            va += st.verify_detail.attn_ms; vgu += st.verify_detail.moe_gu_ms; vdn += st.verify_detail.moe_dn_ms;
            vgl += st.verify_detail.glue_ms; vlm += st.verify_detail.lmh_ms;
            tot_em += st.total_emitted; tot_dr += st.total_drafted; ++rounds;
            for (uint32_t j = 0u; j < n_em[0]; ++j) u0_gen.push_back(em_flat[j]);
            for (uint32_t u = 0u; u < spec_bench; ++u) {
                anchors[u] = em_flat[u * 8u + n_em[u] - 1u];
                pos[u] += n_em[u];
            }
        }
        const double mean_acc = double(tot_em - rounds * spec_bench) / double(rounds * spec_bench);
        const double mean_em = double(tot_em) / double(rounds * spec_bench);
        std::printf("SPEC U=%u K=%u (%u rounds, %u toks): AGG=%.1f tok/s (%.1f tok/s/user) | mean_em=%.2f (acc=%.2f/%u) | round=%.2f ms (draft=%.2f ver=%.2f[a=%.1f gu=%.1f dn=%.1f gl=%.1f lm=%.1f] com=%.2f ctx=%.2f)\n",
                    spec_bench, k_draft, rounds, tot_em, 1000.0 * tot_em / tot_ms,
                    1000.0 * tot_em / (tot_ms * spec_bench), mean_em, mean_acc, k_draft,
                    tot_ms / rounds, d_ms / rounds, v_ms / rounds,
                    va / rounds, vgu / rounds, vdn / rounds, vgl / rounds, vlm / rounds,
                    c_ms / rounds, x_ms / rounds);
        std::printf("U0 Tokens:");
        for (uint32_t t : u0_gen) std::printf(" %u", t);
        std::printf("\n");
        rt.close();
        return 0;
    }

    // Mode 2: High-concurrency batched decode benchmark (B = 1..32!)
    if (batch_bench > 0u) {
        std::vector<uint32_t> slots(batch_bench), toks(batch_bench), pos(batch_bench), out_id(batch_bench);
        std::vector<float> out_val(batch_bench);
        for (uint32_t b = 0u; b < batch_bench; ++b) {
            slots[b] = b;
            toks[b] = 100u + b * 7u;
            pos[b] = 0u;
        }
        // Warmup 2 steps
        for (uint32_t w = 0u; w < 2u; ++w) {
            rt.decode_step_batch(batch_bench, slots.data(), toks.data(), pos.data(), out_id.data(), out_val.data());
            for (uint32_t b = 0u; b < batch_bench; ++b) { toks[b] = out_id[b]; pos[b]++; }
        }
        double tot_ms = 0.0, tot_dev = 0.0, tot_attn = 0.0, tot_gu = 0.0, tot_dn = 0.0, tot_glue = 0.0, tot_lmh = 0.0;
        for (uint32_t s = 0u; s < steps; ++s) {
            auto st = rt.decode_step_batch(batch_bench, slots.data(), toks.data(), pos.data(), out_id.data(), out_val.data());
            tot_ms += st.wall_ms; tot_dev += st.dev_ms;
            tot_attn += st.attn_ms; tot_gu += st.moe_gu_ms; tot_dn += st.moe_dn_ms;
            tot_glue += st.glue_ms; tot_lmh += st.lmh_ms;
            for (uint32_t b = 0u; b < batch_bench; ++b) { toks[b] = out_id[b]; pos[b]++; }
        }
        const double step_ms = tot_ms / steps;
        const double agg_tps = 1000.0 * batch_bench / step_ms;
        const double usr_tps = 1000.0 / step_ms;
        std::printf("BATCH B=%u (%u steps): step=%.2f ms | AGG=%.1f tok/s (%.1f tok/s/user) | dev=%.2f (attn=%.2f gu=%.2f dn=%.2f glue=%.2f lmh=%.2f)\n",
                    batch_bench, steps, step_ms, agg_tps, usr_tps, tot_dev / steps,
                    tot_attn / steps, tot_gu / steps, tot_dn / steps, tot_glue / steps, tot_lmh / steps);
        rt.close();
        return 0;
    }

    // Mode 2b: Shared MTP Block-8 speculative decode benchmark (U = 1..4 users, K = 1..7!)
    if (spec_bench > 0u) {
        std::vector<uint32_t> prompt;
        if (!prompt_csv.empty()) {
            const char *p = prompt_csv.c_str();
            while (*p) {
                char *end = nullptr;
                unsigned long v = std::strtoul(p, &end, 10);
                if (end == p) break;
                prompt.push_back(uint32_t(v));
                p = (*end == ',') ? (end + 1) : end;
            }
        } else {
            prompt = {1u, 2u, 3u, 4u};
        }
        std::vector<uint32_t> slots(spec_bench), anchors(spec_bench), pos(spec_bench);
        for (uint32_t u = 0u; u < spec_bench; ++u) {
            slots[u] = u;
            uint32_t nt = 0u; float nv = 0.0f;
            rt.prefill_tokens(u, prompt.data(), uint32_t(prompt.size()), 0u, &nt, &nv, nullptr, false, true);
            anchors[u] = nt;
            pos[u] = uint32_t(prompt.size());
        }
        std::vector<uint32_t> em_flat(spec_bench * 8u), n_em(spec_bench);
        std::vector<uint32_t> u0_gen;
        double tot_ms = 0.0, d_ms = 0.0, v_ms = 0.0, c_ms = 0.0, x_ms = 0.0;
        double va = 0.0, vgu = 0.0, vdn = 0.0, vgl = 0.0, vlm = 0.0;
        uint32_t tot_em = 0u, tot_dr = 0u, rounds = 0u;
        while (u0_gen.size() < steps) {
            auto st = rt.spec_step_batch(spec_bench, slots.data(), anchors.data(), pos.data(), k_draft,
                                         em_flat.data(), n_em.data());
            tot_ms += st.total_ms; d_ms += st.draft_ms; v_ms += st.verify_ms; c_ms += st.commit_ms; x_ms += st.ctx_ms;
            va += st.verify_detail.attn_ms; vgu += st.verify_detail.moe_gu_ms; vdn += st.verify_detail.moe_dn_ms;
            vgl += st.verify_detail.glue_ms; vlm += st.verify_detail.lmh_ms;
            tot_em += st.total_emitted; tot_dr += st.total_drafted; ++rounds;
            for (uint32_t j = 0u; j < n_em[0]; ++j) u0_gen.push_back(em_flat[j]);
            for (uint32_t u = 0u; u < spec_bench; ++u) {
                anchors[u] = em_flat[u * 8u + n_em[u] - 1u];
                pos[u] += n_em[u];
            }
        }
        const double mean_acc = double(tot_em - rounds * spec_bench) / double(rounds * spec_bench);
        const double mean_em = double(tot_em) / double(rounds * spec_bench);
        std::printf("SPEC U=%u K=%u (%u rounds, %u toks): AGG=%.1f tok/s (%.1f tok/s/user) | mean_em=%.2f (acc=%.2f/%u) | round=%.2f ms (draft=%.2f ver=%.2f[a=%.1f gu=%.1f dn=%.1f gl=%.1f lm=%.1f] com=%.2f ctx=%.2f)\n",
                    spec_bench, k_draft, rounds, tot_em, 1000.0 * tot_em / tot_ms,
                    1000.0 * tot_em / (tot_ms * spec_bench), mean_em, mean_acc, k_draft,
                    tot_ms / rounds, d_ms / rounds, v_ms / rounds,
                    va / rounds, vgu / rounds, vdn / rounds, vgl / rounds, vlm / rounds,
                    c_ms / rounds, x_ms / rounds);
        std::printf("U0 Tokens:");
        for (uint32_t t : u0_gen) std::printf(" %u", t);
        std::printf("\n");
        rt.close();
        return 0;
    }

    // Mode 3: Prompt + greedy decode parity
    std::vector<uint32_t> prompt;
    if (!prompt_csv.empty()) {
        const char *p = prompt_csv.c_str();
        while (*p) {
            char *end = nullptr;
            unsigned long v = std::strtoul(p, &end, 10);
            if (end == p) break;
            prompt.push_back(uint32_t(v));
            p = (*end == ',') ? (end + 1) : end;
        }
    } else {
        prompt = {1u, 2u, 3u, 4u};
    }

    uint32_t next_tok = 0u;
    float next_val = 0.0f;
    std::vector<float> logits;
    std::vector<float> app_hid;
    if (!dump_logits_path.empty()) logits.resize(ink::kUnpaddedVocab);
    if (!dump_apps_path.empty()) app_hid.resize(ink::kNumApps * ink::kDim);

    if (use_prefill) {
        auto st = rt.prefill_tokens(0u, prompt.data(), uint32_t(prompt.size()), 0u, &next_tok, &next_val,
                                    logits.empty() ? nullptr : logits.data());
        std::printf("[prefill N=%zu] next_tok=%u val=%.4f wall=%.2f ms (%.1f tok/s) dev=%.2f (attn=%.2f gu=%.2f dn=%.2f glue=%.2f lmh=%.2f)\n",
                    prompt.size(), next_tok, next_val, st.wall_ms, 1000.0 * double(prompt.size()) / st.wall_ms,
                    st.dev_ms, st.attn_ms, st.moe_gu_ms, st.moe_dn_ms, st.glue_ms, st.lmh_ms);
    } else {
        for (uint32_t i = 0u; i < prompt.size(); ++i) {
            const bool is_last = (i + 1u == prompt.size());
            auto st = rt.decode_step_b1(0u, prompt[i], i, &next_tok, &next_val,
                                        (is_last && !logits.empty()) ? logits.data() : nullptr,
                                        !is_last,
                                        (is_last && !app_hid.empty()) ? app_hid.data() : nullptr);
            if (is_last) {
                std::printf("[prompt last pos=%u] next_tok=%u val=%.4f wall=%.2f ms (dev=%.2f attn=%.2f gu=%.2f dn=%.2f glue=%.2f lmh=%.2f)\n",
                            i, next_tok, next_val, st.wall_ms, st.dev_ms, st.attn_ms, st.moe_gu_ms, st.moe_dn_ms, st.glue_ms, st.lmh_ms);
            }
        }
    }

    if (!dump_logits_path.empty()) {
        FILE *f = std::fopen(dump_logits_path.c_str(), "wb");
        if (f) { std::fwrite(logits.data(), sizeof(float), logits.size(), f); std::fclose(f); }
    }
    if (!dump_apps_path.empty()) {
        FILE *f = std::fopen(dump_apps_path.c_str(), "wb");
        if (f) { std::fwrite(app_hid.data(), sizeof(float), app_hid.size(), f); std::fclose(f); }
    }

    double tot_ms = 0.0, tot_dev = 0.0, tot_attn = 0.0, tot_gu = 0.0, tot_dn = 0.0, tot_glue = 0.0, tot_lmh = 0.0;
    std::vector<uint32_t> gen;
    uint32_t tok = next_tok;
    for (uint32_t s = 0u; s < steps; ++s) {
        gen.push_back(tok);
        auto st = rt.decode_step_b1(0u, tok, uint32_t(prompt.size()) + s, &tok, &next_val);
        tot_ms += st.wall_ms; tot_dev += st.dev_ms;
        tot_attn += st.attn_ms; tot_gu += st.moe_gu_ms; tot_dn += st.moe_dn_ms;
        tot_glue += st.glue_ms; tot_lmh += st.lmh_ms;
    }
    if (steps > 0u) {
        std::printf("Generated %u toks: mean wall=%.2f ms (%.1f tok/s), dev=%.2f ms | attn=%.2f gu=%.2f dn=%.2f glue=%.2f lmh=%.2f\n",
                    steps, tot_ms / steps, 1000.0 * steps / tot_ms, tot_dev / steps,
                    tot_attn / steps, tot_gu / steps, tot_dn / steps, tot_glue / steps, tot_lmh / steps);
        std::printf("Tokens:");
        for (uint32_t t : gen) std::printf(" %u", t);
        std::printf("\n");
    }
    rt.close();
    return 0;
}
