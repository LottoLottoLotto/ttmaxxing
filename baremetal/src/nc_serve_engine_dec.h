// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Chunked prefill + adaptive speculative decode (`R=4` B=1 / `R=2` B>=2) + exact grammar/logprob loop.
#pragma once

#include "nc_serve_engine_prefill.h"

namespace nc {

inline bool NcServeEngine::step_prefill() {
    for (uint32_t u = 0u; u < max_batch_; ++u) {
        auto &st = slots_[u];
        if (!st.in_use || st.phase != SlotPhase::Prefilling) {
            continue;
        }
        auto &pr = *st.prep;
        if (pr.req.disconnected()) {
            release_slot_clean(u);
            return true;
        }
        if (has_decoding_h_at_pf_row()) {
            save_all_decoding_mtp_h();
        }
        if (st.pf_cursor == UINT32_MAX) {
            init_slot_prefill(st);
        }
        const uint32_t plen = uint32_t(pr.prompt_tokens.size());
        const uint32_t quantum =
            has_decoding_slots() ? std::max<uint32_t>(256u, cfg_.prefill_quantum) : (NC_PF_MAX_CHUNK * 8u);
        uint32_t done_toks = 0u;

        while (st.pf_cursor < plen && (done_toks < quantum || (plen - st.pf_cursor) < 256u)) {
            if (pr.req.disconnected()) {
                release_slot_clean(u);
                return true;
            }
            const uint32_t rem = plen - st.pf_cursor;
            const uint32_t budget = (done_toks < quantum) ? (quantum - done_toks) : rem;
            const uint32_t chunk_cap = std::min<uint32_t>(NC_PF_MAX_CHUNK, std::max<uint32_t>(256u, budget & ~255u));
            uint32_t cnt = std::min<uint32_t>(chunk_cap, rem);
            bool saving_ckpt = false;
            if (cfg_.enable_prefix_cache) {
                while (st.next_ckpt_idx < pr.checkpoints.size() && pr.checkpoints[st.next_ckpt_idx] <= st.pf_cursor) {
                    ++st.next_ckpt_idx;
                }
                if (st.next_ckpt_idx < pr.checkpoints.size()) {
                    const uint32_t ck = pr.checkpoints[st.next_ckpt_idx];
                    if (ck < plen && ck <= st.pf_cursor + cnt) {
                        cnt = ck - st.pf_cursor;
                        saving_ckpt = true;
                    }
                }
            }
            const bool is_last = (st.pf_cursor + cnt == plen);

            std::vector<uint16_t> ov;
            const bool has_img = build_embed_override(pr, st.pf_cursor, cnt, ov);
            const uint32_t eff_tail_max =
                (!cfg_.decode_tail_max_explicit && st.pf_cursor >= 8192u)
                    ? std::max<uint32_t>(cfg_.decode_tail_max, 64u)
                    : cfg_.decode_tail_max;
            if (is_last && cnt <= eff_tail_max && !has_img) {
                // Fix 1B: fast DecodeB1 tail (m <= 4 per user; u_toks[B][4] hard-caps r_u <= 4)
                // Save live decoding mtp_hidden rows since decode_step overwrites mtp_hidden[0..m-1].
                save_all_decoding_mtp_h();
                uint32_t p = st.pf_cursor;
                while (p < plen) {
                    const uint32_t m = std::min<uint32_t>(4u, std::min<uint32_t>(plen - p, 16u - (p & 15u)));
                    NcDecodeArgs da{};
                    da.token_ids.assign(pr.prompt_tokens.begin() + ptrdiff_t(p),
                                        pr.prompt_tokens.begin() + ptrdiff_t(p + m));
                    da.pos_ids.resize(m);
                    da.slot_ids.assign(m, u);
                    for (uint32_t j = 0u; j < m; ++j) {
                        da.pos_ids[j] = p + j;
                    }
                    da.gdp_src_slot[u] = uint8_t(st.gdp_phys_slot() + 1u);
                    da.commit = true;
                    da.spec_verify_mode = false;
                    da.run_lm_head = false;
                    rt_.decode_step(da);

                    if (cfg_.enable_mtp && rt_.has_mtp() && p + 1u < plen) {
                        const uint32_t k = std::min<uint32_t>(m, (plen - 1u) - p);
                        if (k > 0u) {
                            NcMtpStepArgs ma{};
                            ma.token_ids.assign(pr.prompt_tokens.begin() + ptrdiff_t(p + 1u),
                                                pr.prompt_tokens.begin() + ptrdiff_t(p + 1u + k));
                            ma.pos_ids.resize(k);
                            ma.slot_ids.assign(k, u);
                            ma.h_src_row.resize(k);
                            for (uint32_t j = 0u; j < k; ++j) {
                                ma.pos_ids[j] = p + j;
                                ma.h_src_row[j] = uint8_t(j);
                            }
                            ma.use_prev_hidden = false;
                            ma.commit = true;
                            ma.run_lm_head = false;
                            ma.lmh_flags = NC_LMH_FLAG_SKIP_SAVE_H;
                            rt_.mtp_step(ma);
                        }
                    }
                    if (p + m == plen) {
                        std::vector<float> hf;
                        rt_.read_mtp_hidden(m - 1u, hf);
                        std::vector<uint16_t> hbf(kDim);
                        for (size_t d = 0u; d < kDim; ++d) {
                            hbf[d] = f32_to_bf16_exact(hf[d]);
                        }
                        rt_.write_mtp_hidden(NC_PF_MTP_H_ROW, hbf);
                    }
                    p += m;
                }
            } else {
                NcPrefillArgs a{};
                a.token_ids.assign(pr.prompt_tokens.begin() + ptrdiff_t(st.pf_cursor),
                                   pr.prompt_tokens.begin() + ptrdiff_t(st.pf_cursor + cnt));
                a.start_pos = st.pf_cursor;
                a.slot = u;
                a.commit = true;
                a.run_lm_head = false;
                a.save_pf_hidden = true;
                a.mtp_h_row = NC_PF_MTP_H_ROW;
                if (has_img) {
                    a.embed_override_bf16 = &ov;
                }
                rt_.prefill_chunk(a);

                if (cfg_.enable_mtp && rt_.has_mtp()) {
                    const uint32_t mtp_cnt = (saving_ckpt || is_last) ? ((cnt > 1u) ? (cnt - 1u) : 0u) : cnt;
                    if (mtp_cnt > 0u) {
                        std::vector<uint32_t> ntoks(pr.prompt_tokens.begin() + ptrdiff_t(st.pf_cursor + 1u),
                                                    pr.prompt_tokens.begin() + ptrdiff_t(st.pf_cursor + 1u + mtp_cnt));
                        std::vector<uint16_t> mov;
                        const bool has_mov = build_embed_override(pr, st.pf_cursor + 1u, mtp_cnt, mov);
                        rt_.mtp_prefill_chunk(ntoks, st.pf_cursor, u, false, nullptr, has_mov ? &mov : nullptr);
                    }
                }
            }

            st.pf_cursor += cnt;
            done_toks += cnt;

            if (saving_ckpt) {
                const bool is_sys = (pr.sys_end > 0u && st.pf_cursor == pr.sys_end);
                const int sid = pcache_.save_slot_snapshot(u, u, pr.prompt_tokens.data(), st.pf_cursor, pr.image_spans,
                                                           is_sys, st.matched_snap_idx);
                if (sid >= 0) {
                    st.matched_snap_idx = sid;
                    pcache_.cow_clone_boundary_if_shared(u, st.pf_cursor, sid);
                }
                run_mtp_stitch(st, st.pf_cursor);
                ++st.next_ckpt_idx;
                update_health();
            }
        }
        if (st.pf_cursor >= plen) {
            finish_slot_prefill(st);
        }
        return true;
    }
    return false;
}

inline void NcServeEngine::finish_slot_prefill(ActiveSlot &st) {
    const auto &pr = *st.prep;
    const uint32_t u = st.slot_id;
    const uint32_t plen = uint32_t(pr.prompt_tokens.size());
    if (cfg_.enable_prefix_cache) {
        const int sid = pcache_.save_slot_snapshot(u, u, pr.prompt_tokens.data(), plen, pr.image_spans, false,
                                                   st.matched_snap_idx);
        if (sid >= 0) {
            st.matched_snap_idx = sid;
            pcache_.cow_clone_boundary_if_shared(u, plen, sid);
        }
    }
    update_health();

    // Sample first generated token from h_{P-1} sitting in mtp_hidden[NC_PF_MTP_H_ROW]
    const bool use_gram = (st.grammar && st.grammar->active());
    std::vector<uint16_t> gmask;
    if (use_gram) {
        gmask.resize(gcache_.vocab().mask_u16_count(), 0u);
        st.grammar->fill_mask(gmask.data());
    }
    uint32_t first_tok = 0u;
    TokenLogprob lp{};
    bool has_lp = false;
    if (st.can_use_top64_fast()) {
        if (use_gram) {
            rt_.upload_grammar_mask(0u, gmask.data());
        }
        NcTop64Row t64{};
        rt_.run_lmh_only_top64(NC_PF_MTP_H_ROW, false, false, use_gram, t64);
        NcSparseDist p{};
        if (top64_is_exact_serving(t64, pr.req.sampling)) {
            p = build_dist_from_top64(t64, pr.req.sampling);
        } else {
            std::vector<float> full;
            rt_.compute_single_logit_row(false, NC_PF_MTP_H_ROW, false, full);
            apply_penalties_and_mask(full, st, use_gram ? gmask.data() : nullptr, gcache_.vocab());
            p = build_dist_full_fast(full.data(), uint32_t(full.size()), pr.req.sampling);
        }
        first_tok = pr.req.sampling.is_greedy() ? p.argmax_id() : p.sample(st.rng);
    } else if (!st.needs_exact_full_row()) {
        if (use_gram) {
            rt_.upload_grammar_mask(0u, gmask.data());
        }
        NcTop64Row t64{};
        rt_.run_lmh_only_top64(NC_PF_MTP_H_ROW, false, false, use_gram, t64);
        NcSparseDist p{};
        if (top64_is_exact_serving(t64, pr.req.sampling)) {
            p = build_dist_from_top64(t64, pr.req.sampling);
        } else {
            std::vector<float> full;
            rt_.compute_single_logit_row(false, NC_PF_MTP_H_ROW, false, full);
            apply_penalties_and_mask(full, st, use_gram ? gmask.data() : nullptr, gcache_.vocab());
            p = build_dist_full_fast(full.data(), uint32_t(full.size()), pr.req.sampling);
        }
        first_tok = pr.req.sampling.is_greedy() ? p.argmax_id() : p.sample(st.rng);
    } else {
        std::vector<float> full;
        rt_.compute_single_logit_row(false, NC_PF_MTP_H_ROW, false, full);
        apply_penalties_and_mask(full, st, use_gram ? gmask.data() : nullptr, gcache_.vocab());
        const NcSparseDist p = build_dist_full_fast(full.data(), uint32_t(full.size()), pr.req.sampling);
        first_tok = pr.req.sampling.is_greedy() ? p.argmax_id() : p.sample(st.rng);
        if (pr.req.want_logprobs) {
            lp = compute_exact_logprob(full, first_tok, pr.req.top_logprobs, tok_);
            has_lp = true;
        }
    }

    // Save h_{P-1} on host so concurrent prefill/decode never aliases mtp_hidden[NC_PF_MTP_H_ROW]
    std::vector<float> hf;
    rt_.read_mtp_hidden(NC_PF_MTP_H_ROW, hf);
    st.saved_mtp_h.resize(1u);
    st.saved_mtp_h[0].resize(kDim);
    for (size_t d = 0u; d < kDim; ++d) {
        st.saved_mtp_h[0][d] = f32_to_bf16_exact(hf[d]);
    }
    st.h_on_device = false;
    st.pos = plen;
    st.mtp_pos = (plen > 0u) ? (plen - 1u) : 0u;
    st.cur_tok = first_tok;
    st.gdp_ring_idx = 0u;
    st.prev_emitted = {first_tok};
    st.prev_h_rows = {uint8_t(NC_PF_MTP_H_ROW)};

    emit_slot_token(st, first_tok, has_lp ? &lp : nullptr, outq_, tok_);
    health_.total_gen_tokens.fetch_add(1u, std::memory_order_relaxed);
    if (st.done) {
        finalize_slot_output(st, outq_);
        release_slot_clean(u);
    } else {
        st.phase = SlotPhase::Decoding;
    }
}

inline void NcServeEngine::step_decode_exact(const std::vector<uint32_t> &exact_u) {
    save_all_decoding_mtp_h();
    std::vector<uint32_t> live;
    for (uint32_t u : exact_u) {
        if (u >= NC_MAX_BATCH) {
            continue;
        }
        auto &st = slots_[u];
        if (!pcache_.can_ensure_slot_capacity(u, st.pos + 1u)) {
            st.hit_length = true;
            st.done = true;
            finalize_slot_output(st, outq_);
            release_slot_clean(u);
            continue;
        }
        pcache_.ensure_slot_capacity(u, st.pos + 1u);
        live.push_back(u);
    }
    if (live.empty()) {
        return;
    }
    const uint32_t A = uint32_t(live.size());
    NcDecodeArgs da{};
    da.token_ids.resize(A);
    da.pos_ids.resize(A);
    da.slot_ids.resize(A);
    std::vector<std::vector<uint16_t>> masks(A);
    for (uint32_t ai = 0u; ai < A; ++ai) {
        const uint32_t u = live[ai];
        auto &st = slots_[u];
        da.token_ids[ai] = st.cur_tok;
        da.pos_ids[ai] = st.pos;
        da.slot_ids[ai] = u;
        da.gdp_src_slot[u] = uint8_t(st.gdp_phys_slot() + 1u);
        if (st.grammar && st.grammar->active()) {
            masks[ai].resize(gcache_.vocab().mask_u16_count(), 0u);
            st.grammar->fill_mask(masks[ai].data());
            rt_.upload_grammar_mask(ai, masks[ai].data());
            da.grammar_row_mask |= (1u << ai);
        }
    }
    da.commit = true;
    da.run_lm_head = true;
    da.lmh_flags = NC_LMH_FLAG_TOP64 | (da.grammar_row_mask ? NC_LMH_FLAG_GRAMMAR_MASK : 0u);
    da.top64_hints.resize(A);
    for (uint32_t ai = 0u; ai < A; ++ai) {
        const auto &st = slots_[live[ai]];
        const auto &sp = st.prep->req.sampling;
        da.top64_hints[ai] = {sp.temperature, sp.top_k, sp.top_p, sp.min_p, st.can_use_top64_fast()};
    }
    std::vector<NcTop64Row> t64;
    rt_.decode_step(da, nullptr, nullptr, nullptr, &t64);

    std::vector<uint32_t> need_full;
    for (uint32_t ai = 0u; ai < A; ++ai) {
        const auto &st = slots_[live[ai]];
        if (!st.can_use_top64_fast() || !top64_is_exact_serving(t64[ai], st.prep->req.sampling)) {
            need_full.push_back(ai);
        }
    }
    std::vector<std::vector<float>> full_rows;
    if (!need_full.empty()) {
        rt_.read_logit_rows_parallel(false, A, need_full, full_rows);
    }
    size_t fi = 0u;

    for (uint32_t ai = 0u; ai < A; ++ai) {
        const uint32_t u = live[ai];
        auto &st = slots_[u];
        const auto &req = st.prep->req;
        uint32_t nt = 0u;
        TokenLogprob lp{};
        bool has_lp = false;
        if (st.can_use_top64_fast() && top64_is_exact_serving(t64[ai], req.sampling)) {
            const NcSparseDist p = build_dist_from_top64(t64[ai], req.sampling);
            nt = req.sampling.is_greedy() ? p.argmax_id() : p.sample(st.rng);
        } else {
            std::vector<float> full = std::move(full_rows[fi++]);
            apply_penalties_and_mask(full, st, masks[ai].empty() ? nullptr : masks[ai].data(), gcache_.vocab());
            const NcSparseDist p = build_dist_full_fast(full.data(), uint32_t(full.size()), req.sampling);
            nt = req.sampling.is_greedy() ? p.argmax_id() : p.sample(st.rng);
            if (req.want_logprobs) {
                lp = compute_exact_logprob(full, nt, req.top_logprobs, tok_);
                has_lp = true;
            }
        }
        st.pos += 1u;
        st.cur_tok = nt;
        st.spec.verify_steps += 1u;
        emit_slot_token(st, nt, has_lp ? &lp : nullptr, outq_, tok_);
        health_.total_gen_tokens.fetch_add(1u, std::memory_order_relaxed);
        if (st.done) {
            finalize_slot_output(st, outq_);
            release_slot_clean(u);
        }
    }
    update_health();
}

inline void NcServeEngine::step_decode_spec(std::vector<uint32_t> &spec_u) {
    struct SpecProfAcc {
        bool enabled = false;
        uint32_t target_batch = 8u;
        std::string json_path;
        uint64_t steps = 0u;
        uint64_t mtp_fb_rows = 0u;
        uint64_t ver_fb_rows = 0u;
        uint64_t rb_users = 0u;
        uint64_t tot_users = 0u;
        uint64_t tot_emitted = 0u;
        std::chrono::steady_clock::time_point last_end{};
        bool has_last_end = false;
        uint32_t last_batch = 0u;
        uint32_t last_r = 0u;
        std::vector<double> inter_us, prep_us, mtp_io_us, mtp_wait_us, mtp_dev_us, mtp_post_us, ver_prep_us, ver_io_us,
            ver_wait_us, ver_dev_us, ver_dist_us, emit_us, cmt_wait_us, cmt_dev_us, post_us, step_us, s2s_us;
        SpecProfAcc() {
            const char *ev = std::getenv("NC_SERVE_SPEC_PROF");
            enabled = (ev != nullptr && ev[0] == '1');
            const char *tb = std::getenv("NC_SERVE_SPEC_PROF_BATCH");
            if (tb != nullptr && tb[0] != '\0') {
                target_batch = uint32_t(std::strtoul(tb, nullptr, 10));
            }
            const char *jp = std::getenv("NC_SERVE_SPEC_PROF_JSON");
            if (jp != nullptr && jp[0] != '\0') {
                json_path = jp;
            }
        }
        ~SpecProfAcc() {
            if (enabled && steps > 0u) {
                dump(last_batch, last_r);
            }
        }
        static double mean_v(const std::vector<double> &v) {
            if (v.empty()) {
                return 0.0;
            }
            double s = 0.0;
            for (double x : v) {
                s += x;
            }
            return s / double(v.size());
        }
        static double p50_v(std::vector<double> v) {
            if (v.empty()) {
                return 0.0;
            }
            std::sort(v.begin(), v.end());
            return v[v.size() / 2u];
        }
        void dump(uint32_t batch_a, uint32_t spec_r) {
            if (steps == 0u) {
                return;
            }
            const double m_inter = mean_v(inter_us);
            const double m_prep = mean_v(prep_us);
            const double m_mio = mean_v(mtp_io_us);
            const double m_mwt = mean_v(mtp_wait_us);
            const double m_mdv = mean_v(mtp_dev_us);
            const double m_mpst = mean_v(mtp_post_us);
            const double m_vpr = mean_v(ver_prep_us);
            const double m_vio = mean_v(ver_io_us);
            const double m_vwt = mean_v(ver_wait_us);
            const double m_vdv = mean_v(ver_dev_us);
            const double m_vdst = mean_v(ver_dist_us);
            const double m_emit = mean_v(emit_us);
            const double m_cwt = mean_v(cmt_wait_us);
            const double m_cdv = mean_v(cmt_dev_us);
            const double m_post = mean_v(post_us);
            const double m_step = mean_v(step_us);
            const double m_s2s = mean_v(s2s_us);
            std::fprintf(
                stderr,
                "[SPEC_PROF B=%u R=%u n=%llu] s2s=%.1fus (p50=%.1f) step=%.1fus | inter=%.1f prep=%.1f "
                "mtp(io=%.1f wt=%.1f dev=%.1f post=%.1f fb=%llu) ver(prep=%.1f io=%.1f wt=%.1f dev=%.1f dist=%.1f "
                "fb=%llu) emit=%.1f cmt(wt=%.1f dev=%.1f rb=%llu/%llu) post=%.1f | tau=%.3f\n",
                batch_a, spec_r, (unsigned long long)steps, m_s2s, p50_v(s2s_us), m_step, m_inter, m_prep, m_mio,
                m_mwt, m_mdv, m_mpst, (unsigned long long)mtp_fb_rows, m_vpr, m_vio, m_vwt, m_vdv, m_vdst,
                (unsigned long long)ver_fb_rows, m_emit, m_cwt, m_cdv, (unsigned long long)rb_users,
                (unsigned long long)tot_users, m_post,
                double(tot_emitted) / std::max(double(tot_users), 1.0));
            if (!json_path.empty()) {
                FILE *fp = std::fopen(json_path.c_str(), "w");
                if (fp != nullptr) {
                    std::fprintf(
                        fp,
                        "{\"batch\":%u,\"spec_r\":%u,\"steps\":%llu,\"mtp_fb_rows\":%llu,\"ver_fb_rows\":%llu,"
                        "\"rb_users\":%llu,\"tot_users\":%llu,\"tau\":%.6f,"
                        "\"mean_us\":{\"step_to_step\":%.2f,\"total_step\":%.2f,\"inter_step\":%.2f,\"prep\":%.2f,"
                        "\"mtp_io\":%.2f,\"mtp_wait\":%.2f,\"mtp_dev\":%.2f,\"mtp_post\":%.2f,\"ver_prep\":%.2f,"
                        "\"ver_io\":%.2f,\"ver_wait\":%.2f,\"ver_dev\":%.2f,\"ver_dist\":%.2f,\"emit_sse\":%.2f,"
                        "\"commit_wait\":%.2f,\"commit_dev\":%.2f,\"post\":%.2f},"
                        "\"p50_us\":{\"step_to_step\":%.2f,\"total_step\":%.2f,\"inter_step\":%.2f,\"prep\":%.2f,"
                        "\"mtp_io\":%.2f,\"mtp_wait\":%.2f,\"mtp_dev\":%.2f,\"mtp_post\":%.2f,\"ver_prep\":%.2f,"
                        "\"ver_io\":%.2f,\"ver_wait\":%.2f,\"ver_dev\":%.2f,\"ver_dist\":%.2f,\"emit_sse\":%.2f,"
                        "\"commit_wait\":%.2f,\"commit_dev\":%.2f,\"post\":%.2f}}\n",
                        batch_a, spec_r, (unsigned long long)steps, (unsigned long long)mtp_fb_rows,
                        (unsigned long long)ver_fb_rows, (unsigned long long)rb_users, (unsigned long long)tot_users,
                        double(tot_emitted) / std::max(double(tot_users), 1.0), m_s2s, m_step, m_inter, m_prep, m_mio,
                        m_mwt, m_mdv, m_mpst, m_vpr, m_vio, m_vwt, m_vdv, m_vdst, m_emit, m_cwt, m_cdv, m_post,
                        p50_v(s2s_us), p50_v(step_us), p50_v(inter_us), p50_v(prep_us), p50_v(mtp_io_us),
                        p50_v(mtp_wait_us), p50_v(mtp_dev_us), p50_v(mtp_post_us), p50_v(ver_prep_us),
                        p50_v(ver_io_us), p50_v(ver_wait_us), p50_v(ver_dev_us), p50_v(ver_dist_us), p50_v(emit_us),
                        p50_v(cmt_wait_us), p50_v(cmt_dev_us), p50_v(post_us));
                    std::fclose(fp);
                }
            }
        }
    };
    static SpecProfAcc s_prof;
    const auto t_step0 = std::chrono::steady_clock::now();
    auto us_dt = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    };
    const bool prof_on = s_prof.enabled;
    const double cur_inter_us = (prof_on && s_prof.has_last_end) ? us_dt(s_prof.last_end, t_step0) : 0.0;
    double cur_prep_us = 0.0;
    double cur_mtp_io_us = 0.0;
    double cur_mtp_wt_us = 0.0;
    double cur_mtp_dv_us = 0.0;
    double cur_mtp_post_us = 0.0;
    double cur_ver_prep_us = 0.0;
    double cur_ver_io_us = 0.0;
    double cur_ver_wt_us = 0.0;
    double cur_ver_dv_us = 0.0;
    double cur_ver_dist_us = 0.0;
    double cur_emit_us = 0.0;
    double cur_cmt_wt_us = 0.0;
    double cur_cmt_dv_us = 0.0;
    uint64_t cur_mtp_fb = 0u;
    uint64_t cur_ver_fb = 0u;
    uint64_t cur_rb_u = 0u;
    uint64_t cur_emitted = 0u;

    uint32_t R = (cfg_.spec_r > 0u) ? cfg_.spec_r : ((spec_u.size() <= 1u) ? 4u : cfg_.spec_r_batch);
    R = std::min<uint32_t>(std::max<uint32_t>(R, 2u), 4u);
    std::vector<uint32_t> live;
    for (uint32_t u : spec_u) {
        if (u >= NC_MAX_BATCH) {
            continue;
        }
        auto &st = slots_[u];
        if (!pcache_.can_ensure_slot_capacity(u, st.pos + R)) {
            st.hit_length = true;
            st.done = true;
            finalize_slot_output(st, outq_);
            release_slot_clean(u);
            continue;
        }
        pcache_.ensure_slot_capacity(u, st.pos + R);
        live.push_back(u);
    }
    if (live.empty()) {
        return;
    }
    const uint32_t A = uint32_t(live.size());
    bool any_gram = false;
    for (uint32_t u : live) {
        if (slots_[u].grammar && slots_[u].grammar->active()) {
            any_gram = true;
        }
    }
    if (any_gram && A * R > 24u) {
        R = std::max<uint32_t>(2u, 24u / A);
    }
    const uint32_t K = R - 1u;
    bool any_off_dev = false;
    bool all_top64_fast = true;
    for (uint32_t u : live) {
        if (!slots_[u].h_on_device) {
            any_off_dev = true;
        }
        if (!slots_[u].can_use_top64_fast()) {
            all_top64_fast = false;
        }
    }
    if (any_off_dev) {
        save_all_decoding_mtp_h();
        uint8_t next_row = 0u;
        for (uint32_t u : live) {
            auto &st = slots_[u];
            st.prev_h_rows.clear();
            for (const auto &hr : st.saved_mtp_h) {
                rt_.write_mtp_hidden(next_row, hr);
                st.prev_h_rows.push_back(next_row++);
            }
            st.h_on_device = true;
        }
    }

    const bool use_draft_bfp4 = cfg_.use_draft_bfp4 && rt_.has_draft_bfp4_lmhead();
    const uint32_t base_lmh = all_top64_fast ? (NC_LMH_FLAG_TOP64 | NC_LMH_FLAG_SKIP_DRAM_LOGITS) : NC_LMH_FLAG_TOP64;
    const uint32_t draft_lmh = base_lmh | (use_draft_bfp4 ? NC_LMH_FLAG_USE_DRAFT : 0u);
    const size_t mask_sz = gcache_.vocab().mask_u16_count();

    // Value-copy per-slot grammars for speculative drafting
    std::vector<std::unique_ptr<NcRequestGrammar>> g_draft(A);
    for (uint32_t ai = 0u; ai < A; ++ai) {
        auto &st = slots_[live[ai]];
        if (st.grammar) {
            g_draft[ai] = std::make_unique<NcRequestGrammar>(*st.grammar);
        }
    }

    std::vector<std::vector<uint32_t>> draft_toks(A, std::vector<uint32_t>(K, 0u));
    std::vector<std::vector<NcSparseDist>> q_draft(A, std::vector<NcSparseDist>(K));
    std::vector<std::vector<std::vector<uint16_t>>> draft_masks(K, std::vector<std::vector<uint16_t>>(A));
    std::vector<uint8_t> step0_last_row(A, 0u);

    const bool stay_decode_b8 = (A * R > 4u);

    // Phase A: MTP Step 0 + Catchup
    if (prof_on) {
        cur_prep_us = us_dt(t_step0, std::chrono::steady_clock::now());
    }
    {
        NcMtpStepArgs ma{};
        auto &dmasks = draft_masks[0];
        for (uint32_t ai = 0u; ai < A; ++ai) {
            const uint32_t u = live[ai];
            const auto &st = slots_[u];
            for (size_t j = 0u; j < st.prev_emitted.size(); ++j) {
                ma.token_ids.push_back(st.prev_emitted[j]);
                ma.pos_ids.push_back(st.mtp_pos + uint32_t(j));
                ma.slot_ids.push_back(u);
                ma.h_src_row.push_back(st.prev_h_rows[j]);
            }
            step0_last_row[ai] = uint8_t(ma.token_ids.size() - 1u);
            ma.lmh_row_idx.push_back(step0_last_row[ai]);
            if (g_draft[ai] && g_draft[ai]->active()) {
                dmasks[ai].resize(mask_sz, 0u);
                g_draft[ai]->fill_mask(dmasks[ai].data());
                rt_.upload_grammar_mask(ai, dmasks[ai].data());
                ma.grammar_row_mask |= (1u << ai);
            }
        }
        ma.use_prev_hidden = false;
        ma.commit = true;
        ma.run_lm_head = true;
        ma.prefer_decode_b8 = stay_decode_b8;
        ma.lmh_flags = draft_lmh | ((K == 1u) ? NC_LMH_FLAG_SKIP_SAVE_H : 0u) |
                       (ma.grammar_row_mask ? NC_LMH_FLAG_GRAMMAR_MASK : 0u);
        ma.top64_hints.resize(A);
        for (uint32_t ai = 0u; ai < A; ++ai) {
            const auto &st = slots_[live[ai]];
            const auto &sp = st.prep->req.sampling;
            ma.top64_hints[ai] = {sp.temperature, sp.top_k, sp.top_p, sp.min_p, st.can_use_top64_fast()};
        }
        std::vector<NcTop64Row> t64;
        NcStepTiming mtp_tm{};
        const auto t_m0 = prof_on ? std::chrono::steady_clock::now() : t_step0;
        rt_.mtp_step(ma, &t64, nullptr, prof_on ? &mtp_tm : nullptr);
        const auto t_m1 = prof_on ? std::chrono::steady_clock::now() : t_step0;
        if (prof_on) {
            const double call_us = us_dt(t_m0, t_m1);
            const double dev_us = double(mtp_tm.device_cycles) / std::max(double(mtp_tm.aiclk_mhz), 1.0);
            cur_mtp_io_us += std::max(0.0, call_us - mtp_tm.host_us);
            cur_mtp_wt_us += std::max(0.0, mtp_tm.host_us - dev_us);
            cur_mtp_dv_us += dev_us;
        }
        std::vector<uint32_t> need_fb;
        std::vector<uint32_t> need_fb_hrows;
        for (uint32_t ai = 0u; ai < A; ++ai) {
            const auto &st_i = slots_[live[ai]];
            const bool can_draft_t64 =
                st_i.can_use_top64_fast() && std::isfinite(t64[ai].val[0]) && t64[ai].val[0] > -1e29f;
            if (!can_draft_t64 && !top64_is_exact_serving(t64[ai], st_i.prep->req.sampling)) {
                need_fb.push_back(ai);
                need_fb_hrows.push_back(step0_last_row[ai]);
            }
        }
        cur_mtp_fb += need_fb.size();
        std::vector<std::vector<float>> fb_rows;
        if (!need_fb.empty()) {
            if (all_top64_fast) {
                rt_.compute_logit_rows_parallel(true, need_fb_hrows, use_draft_bfp4, fb_rows);
            } else {
                rt_.read_logit_rows_parallel(true, A, need_fb, fb_rows);
            }
        }
        size_t fbi = 0u;
        for (uint32_t ai = 0u; ai < A; ++ai) {
            auto &st = slots_[live[ai]];
            const auto &sp = st.prep->req.sampling;
            st.mtp_pos += uint32_t(st.prev_emitted.size());
            // Under Leviathan rejection sampling, ANY valid proposal q_draft preserves the exact
            // target distribution p_target identically! Top-64 proposal eliminates costly MTP
            // LMH_ONLY PCIe fallbacks on high-entropy draft rows with zero target-distribution loss.
            const bool can_draft_t64 =
                st.can_use_top64_fast() && std::isfinite(t64[ai].val[0]) && t64[ai].val[0] > -1e29f;
            if (can_draft_t64 || top64_is_exact_serving(t64[ai], sp)) {
                q_draft[ai][0] = build_dist_from_top64(t64[ai], sp);
            } else {
                std::vector<float> full = std::move(fb_rows[fbi++]);
                apply_penalties_and_mask(full, st, dmasks[ai].empty() ? nullptr : dmasks[ai].data(), gcache_.vocab());
                q_draft[ai][0] = build_dist_full_fast(full.data(), uint32_t(full.size()), sp);
            }
            draft_toks[ai][0] = sp.is_greedy() ? q_draft[ai][0].argmax_id() : q_draft[ai][0].sample(st.rng);
            if (g_draft[ai]) {
                g_draft[ai]->advance(int32_t(draft_toks[ai][0]));
            }
        }
        if (prof_on) {
            cur_mtp_post_us += us_dt(t_m1, std::chrono::steady_clock::now());
        }
    }

    // Phase B: Sequential Speculative MTP Steps k = 1 .. K-1
    for (uint32_t k = 1u; k < K; ++k) {
        NcMtpStepArgs ma{};
        ma.token_ids.resize(A);
        ma.pos_ids.resize(A);
        ma.slot_ids.resize(A);
        ma.h_src_row.resize(A);
        auto &dmasks = draft_masks[k];
        for (uint32_t ai = 0u; ai < A; ++ai) {
            const uint32_t u = live[ai];
            ma.token_ids[ai] = draft_toks[ai][k - 1u];
            ma.pos_ids[ai] = slots_[u].mtp_pos + (k - 1u);
            ma.slot_ids[ai] = u;
            ma.h_src_row[ai] = (k == 1u) ? step0_last_row[ai] : uint8_t(ai);
            ma.tok_base_pos[u] = slots_[u].mtp_pos;
            ma.spec_init_stage[u] = (k == 1u) ? 1u : 0u;
            if (g_draft[ai] && g_draft[ai]->active()) {
                dmasks[ai].resize(mask_sz, 0u);
                g_draft[ai]->fill_mask(dmasks[ai].data());
                rt_.upload_grammar_mask(ai, dmasks[ai].data());
                ma.grammar_row_mask |= (1u << ai);
            }
        }
        ma.use_prev_hidden = true;
        ma.commit = false;
        ma.spec_verify_mode = true;
        ma.run_lm_head = true;
        ma.prefer_decode_b8 = stay_decode_b8;
        ma.lmh_flags = draft_lmh | ((k + 1u == K) ? NC_LMH_FLAG_SKIP_SAVE_H : 0u) |
                       (ma.grammar_row_mask ? NC_LMH_FLAG_GRAMMAR_MASK : 0u);
        ma.top64_hints.resize(A);
        for (uint32_t ai = 0u; ai < A; ++ai) {
            const auto &st = slots_[live[ai]];
            const auto &sp = st.prep->req.sampling;
            ma.top64_hints[ai] = {sp.temperature, sp.top_k, sp.top_p, sp.min_p, st.can_use_top64_fast()};
        }
        std::vector<NcTop64Row> t64;
        NcStepTiming mtp_tm{};
        const auto t_m0 = prof_on ? std::chrono::steady_clock::now() : t_step0;
        rt_.mtp_step(ma, &t64, nullptr, prof_on ? &mtp_tm : nullptr);
        const auto t_m1 = prof_on ? std::chrono::steady_clock::now() : t_step0;
        if (prof_on) {
            const double call_us = us_dt(t_m0, t_m1);
            const double dev_us = double(mtp_tm.device_cycles) / std::max(double(mtp_tm.aiclk_mhz), 1.0);
            cur_mtp_io_us += std::max(0.0, call_us - mtp_tm.host_us);
            cur_mtp_wt_us += std::max(0.0, mtp_tm.host_us - dev_us);
            cur_mtp_dv_us += dev_us;
        }
        std::vector<uint32_t> need_fb;
        for (uint32_t ai = 0u; ai < A; ++ai) {
            const auto &st_i = slots_[live[ai]];
            const bool can_draft_t64 =
                st_i.can_use_top64_fast() && std::isfinite(t64[ai].val[0]) && t64[ai].val[0] > -1e29f;
            if (!can_draft_t64 && !top64_is_exact_serving(t64[ai], st_i.prep->req.sampling)) {
                need_fb.push_back(ai);
            }
        }
        cur_mtp_fb += need_fb.size();
        std::vector<std::vector<float>> fb_rows;
        if (!need_fb.empty()) {
            if (all_top64_fast) {
                rt_.compute_logit_rows_parallel(true, need_fb, use_draft_bfp4, fb_rows);
            } else {
                rt_.read_logit_rows_parallel(true, A, need_fb, fb_rows);
            }
        }
        size_t fbi = 0u;
        for (uint32_t ai = 0u; ai < A; ++ai) {
            auto &st = slots_[live[ai]];
            const auto &sp = st.prep->req.sampling;
            const bool can_draft_t64 =
                st.can_use_top64_fast() && std::isfinite(t64[ai].val[0]) && t64[ai].val[0] > -1e29f;
            if (can_draft_t64 || top64_is_exact_serving(t64[ai], sp)) {
                q_draft[ai][k] = build_dist_from_top64(t64[ai], sp);
            } else {
                std::vector<float> full = std::move(fb_rows[fbi++]);
                apply_penalties_and_mask(full, st, dmasks[ai].empty() ? nullptr : dmasks[ai].data(), gcache_.vocab());
                q_draft[ai][k] = build_dist_full_fast(full.data(), uint32_t(full.size()), sp);
            }
            draft_toks[ai][k] = sp.is_greedy() ? q_draft[ai][k].argmax_id() : q_draft[ai][k].sample(st.rng);
            if (g_draft[ai]) {
                g_draft[ai]->advance(int32_t(draft_toks[ai][k]));
            }
        }
        if (prof_on) {
            cur_mtp_post_us += us_dt(t_m1, std::chrono::steady_clock::now());
        }
    }

    // Phase C: Parallel Target Verify (M = A * R <= 16 < 24!)
    const auto t_vp0 = prof_on ? std::chrono::steady_clock::now() : t_step0;
    const uint32_t total_v_rows = A * R;
    NcDecodeArgs va{};
    va.token_ids.reserve(total_v_rows);
    va.pos_ids.reserve(total_v_rows);
    va.slot_ids.reserve(total_v_rows);
    std::vector<std::array<uint8_t, 4>> verify_row(A);
    std::vector<std::vector<uint16_t>> vmasks(total_v_rows);
    for (uint32_t ai = 0u; ai < A; ++ai) {
        const uint32_t u = live[ai];
        const auto &st = slots_[u];
        va.tok_base_pos[u] = st.pos;
        va.spec_init_stage[u] = 1u;
        va.gdp_src_slot[u] = uint8_t(st.gdp_phys_slot() + 1u);
        for (uint32_t k = 0u; k < R; ++k) {
            const uint32_t row = uint32_t(va.token_ids.size());
            verify_row[ai][k] = uint8_t(row);
            va.token_ids.push_back((k == 0u) ? st.cur_tok : draft_toks[ai][k - 1u]);
            va.pos_ids.push_back(st.pos + k);
            va.slot_ids.push_back(u);
            const uint32_t dst_ring = (st.gdp_ring_idx + 1u + k) % 5u;
            va.gdp_dst_slot[u][k] = uint8_t(dst_ring * NC_MAX_BATCH + u + 1u);
            if (k < K && !draft_masks[k][ai].empty() && row < 24u) {
                vmasks[row] = std::move(draft_masks[k][ai]);
                rt_.upload_grammar_mask(row, vmasks[row].data());
                va.grammar_row_mask |= (1u << row);
            } else if (k == K && g_draft[ai] && g_draft[ai]->active() && row < 24u) {
                vmasks[row].resize(mask_sz, 0u);
                g_draft[ai]->fill_mask(vmasks[row].data());
                rt_.upload_grammar_mask(row, vmasks[row].data());
                va.grammar_row_mask |= (1u << row);
            }
        }
    }
    va.commit = false;
    va.spec_verify_mode = true;
    va.gdp_defer_chk = true;
    va.run_lm_head = true;
    va.lmh_flags = base_lmh | (va.grammar_row_mask ? NC_LMH_FLAG_GRAMMAR_MASK : 0u);
    va.top64_hints.resize(total_v_rows);
    for (uint32_t ai = 0u; ai < A; ++ai) {
        const auto &st = slots_[live[ai]];
        const auto &sp = st.prep->req.sampling;
        const NcTop64ReadHint ht{sp.temperature, sp.top_k, sp.top_p, sp.min_p, st.can_use_top64_fast()};
        for (uint32_t k = 0u; k < R; ++k) {
            va.top64_hints[verify_row[ai][k]] = ht;
        }
    }
    std::vector<NcTop64Row> v_t64;
    NcStepTiming ver_tm{};
    const auto t_v0 = prof_on ? std::chrono::steady_clock::now() : t_step0;
    if (prof_on) {
        cur_ver_prep_us = us_dt(t_vp0, t_v0);
    }
    rt_.decode_step(va, nullptr, nullptr, prof_on ? &ver_tm : nullptr, &v_t64);
    const auto t_v1 = prof_on ? std::chrono::steady_clock::now() : t_step0;
    if (prof_on) {
        const double call_us = us_dt(t_v0, t_v1);
        const double dev_us = double(ver_tm.device_cycles) / std::max(double(ver_tm.aiclk_mhz), 1.0);
        cur_ver_io_us = std::max(0.0, call_us - ver_tm.host_us);
        cur_ver_wt_us = std::max(0.0, ver_tm.host_us - dev_us);
        cur_ver_dv_us = dev_us;
    }

    // Phase D: Lossless Leviathan Rejection Sampling + Commit (single 4-chip parallel read on tail fallback!)
    std::vector<uint32_t> need_vfb;
    for (uint32_t ai = 0u; ai < A; ++ai) {
        const auto &sp = slots_[live[ai]].prep->req.sampling;
        for (uint32_t k = 0u; k < R; ++k) {
            const uint32_t row = verify_row[ai][k];
            if (!top64_is_exact_serving(v_t64[row], sp)) {
                need_vfb.push_back(row);
            }
        }
    }
    cur_ver_fb = need_vfb.size();
    std::vector<std::vector<float>> vfb_rows;
    if (!need_vfb.empty()) {
        if (all_top64_fast) {
            rt_.compute_logit_rows_parallel(false, need_vfb, false, vfb_rows);
        } else {
            rt_.read_logit_rows_parallel(false, total_v_rows, need_vfb, vfb_rows);
        }
    }
    if (prof_on) {
        cur_ver_dist_us += us_dt(t_v1, std::chrono::steady_clock::now());
    }
    size_t vfbi = 0u;
    NcCommitSpecArgs ca{};
    outq_.begin_batch();
    for (uint32_t ai = 0u; ai < A; ++ai) {
        const auto t_vd0 = prof_on ? std::chrono::steady_clock::now() : t_step0;
        const uint32_t u = live[ai];
        auto &st = slots_[u];
        const auto &sp = st.prep->req.sampling;
        std::vector<NcSparseDist> p_target(R);
        for (uint32_t k = 0u; k < R; ++k) {
            const uint32_t row = verify_row[ai][k];
            if (top64_is_exact_serving(v_t64[row], sp)) {
                p_target[k] = build_dist_from_top64(v_t64[row], sp);
            } else {
                std::vector<float> full = std::move(vfb_rows[vfbi++]);
                apply_penalties_and_mask(full, st, vmasks[row].empty() ? nullptr : vmasks[row].data(), gcache_.vocab());
                p_target[k] = build_dist_full_fast(full.data(), uint32_t(full.size()), sp);
            }
        }
        const NcLeviathanResult lr = leviathan_verify(draft_toks[ai], q_draft[ai], p_target, sp, st.rng);
        const uint32_t acc = lr.accepted;
        if (acc < K) {
            ++cur_rb_u;
        }
        cur_emitted += lr.emitted.size();
        st.spec.verify_steps += 1u;
        for (uint32_t k = 0u; k < K && k < 3u; ++k) {
            st.spec.draft_attempts[k] += 1u;
            if (k < acc) {
                st.spec.draft_accepted[k] += 1u;
            }
        }
        const uint32_t src_gdp_phys = st.gdp_phys_slot();
        st.gdp_ring_idx = (st.gdp_ring_idx + 1u + acc) % 5u;

        ca.user_mask |= (1u << u);
        ca.first_pos[u] = st.pos;
        ca.last_pos[u] = st.pos + acc;
        ca.gdp_k[u] = uint8_t(acc + 1u);
        ca.gdp_r[u] = uint8_t(R);
        ca.gdp_src_slot[u] = uint8_t(src_gdp_phys + 1u);
        ca.gdp_dst_slot[u] = uint8_t(st.gdp_phys_slot() + 1u);

        st.pos += (acc + 1u);
        st.cur_tok = lr.final_tok;
        st.prev_emitted = lr.emitted;
        st.prev_h_rows.clear();
        for (uint32_t j = 0u; j <= acc; ++j) {
            st.prev_h_rows.push_back(verify_row[ai][j]);
        }
        st.h_on_device = true;

        const auto t_em0 = prof_on ? std::chrono::steady_clock::now() : t_step0;
        if (prof_on) {
            cur_ver_dist_us += us_dt(t_vd0, t_em0);
        }
        for (uint32_t tk : lr.emitted) {
            emit_slot_token(st, tk, nullptr, outq_, tok_);
            health_.total_gen_tokens.fetch_add(1u, std::memory_order_relaxed);
            if (st.done) {
                break;
            }
        }
        if (prof_on) {
            cur_emit_us += us_dt(t_em0, std::chrono::steady_clock::now());
        }
    }
    outq_.end_batch();
    NcStepTiming cmt_tm{};
    const auto t_c0 = prof_on ? std::chrono::steady_clock::now() : t_step0;
    rt_.commit_spec(ca, prof_on ? &cmt_tm : nullptr);
    const auto t_c1 = prof_on ? std::chrono::steady_clock::now() : t_step0;
    if (prof_on) {
        const double dev_us = double(cmt_tm.device_cycles) / std::max(double(cmt_tm.aiclk_mhz), 1.0);
        cur_cmt_wt_us = std::max(0.0, us_dt(t_c0, t_c1) - dev_us);
        cur_cmt_dv_us = dev_us;
    }

    for (uint32_t u : live) {
        if (slots_[u].in_use && slots_[u].done) {
            finalize_slot_output(slots_[u], outq_);
            release_slot_clean(u);
        }
    }
    update_health();
    if (prof_on) {
        const auto t_end = std::chrono::steady_clock::now();
        const double cur_post_us = us_dt(t_c1, t_end);
        const double cur_step_us = us_dt(t_step0, t_end);
        if (A == s_prof.target_batch && s_prof.has_last_end && s_prof.last_batch == A && cur_inter_us < 50000.0) {
            s_prof.steps += 1u;
            s_prof.mtp_fb_rows += cur_mtp_fb;
            s_prof.ver_fb_rows += cur_ver_fb;
            s_prof.rb_users += cur_rb_u;
            s_prof.tot_users += A;
            s_prof.tot_emitted += cur_emitted;
            s_prof.last_r = R;
            s_prof.inter_us.push_back(cur_inter_us);
            s_prof.prep_us.push_back(cur_prep_us);
            s_prof.mtp_io_us.push_back(cur_mtp_io_us);
            s_prof.mtp_wait_us.push_back(cur_mtp_wt_us);
            s_prof.mtp_dev_us.push_back(cur_mtp_dv_us);
            s_prof.mtp_post_us.push_back(cur_mtp_post_us);
            s_prof.ver_prep_us.push_back(cur_ver_prep_us);
            s_prof.ver_io_us.push_back(cur_ver_io_us);
            s_prof.ver_wait_us.push_back(cur_ver_wt_us);
            s_prof.ver_dev_us.push_back(cur_ver_dv_us);
            s_prof.ver_dist_us.push_back(cur_ver_dist_us);
            s_prof.emit_us.push_back(cur_emit_us);
            s_prof.cmt_wait_us.push_back(cur_cmt_wt_us);
            s_prof.cmt_dev_us.push_back(cur_cmt_dv_us);
            s_prof.post_us.push_back(cur_post_us);
            s_prof.step_us.push_back(cur_step_us);
            s_prof.s2s_us.push_back(cur_inter_us + cur_step_us);
            if ((s_prof.steps % 50u) == 0u) {
                s_prof.dump(A, R);
            }
        }
        s_prof.last_end = t_end;
        s_prof.last_batch = A;
        s_prof.has_last_end = true;
    }
}

inline void NcServeEngine::run_loop() {
    last_active_ts_ = std::chrono::steady_clock::now();
    while (!stop_flag_.load(std::memory_order_acquire)) {
        try {
            sweep_disconnected();
            admit_pending();

            bool did_work = false;
            bool did_pf_or_vis = false;
            if (step_vision()) {
                did_work = true;
                did_pf_or_vis = true;
            }
            if (step_prefill()) {
                did_work = true;
                did_pf_or_vis = true;
            }
            const uint32_t dec_turns = did_pf_or_vis ? std::max<uint32_t>(1u, cfg_.decode_steps_per_pf) : 1u;
            for (uint32_t dt = 0u; dt < dec_turns; ++dt) {
                if (dt > 0u) {
                    sweep_disconnected();
                }
                std::vector<uint32_t> exact_u, spec_u;
                for (uint32_t u = 0u; u < max_batch_; ++u) {
                    if (slots_[u].in_use && slots_[u].phase == SlotPhase::Decoding) {
                        if (!cfg_.enable_mtp || !rt_.has_mtp() || cfg_.spec_r == 1u ||
                            slots_[u].needs_exact_full_row()) {
                            exact_u.push_back(u);
                        } else {
                            spec_u.push_back(u);
                        }
                    }
                }
                if (spec_u.empty() && exact_u.empty()) {
                    break;
                }
                if (!spec_u.empty()) {
                    // Split into sub-batches of <= 180,000 total logical blocks (~2.88M CoW-shared tokens)
                    // so multi-user decode never exceeds core count even on harvested 10-col grids.
                    constexpr uint32_t kMaxDecBatchBlks = 180000u;
                    size_t idx = 0u;
                    while (idx < spec_u.size()) {
                        std::vector<uint32_t> chunk;
                        uint32_t c_blks = 0u;
                        while (idx < spec_u.size()) {
                            const uint32_t u = spec_u[idx];
                            const uint32_t ub = (slots_[u].pos >> 4u) + 1u;
                            if (!chunk.empty() && c_blks + ub > kMaxDecBatchBlks) {
                                break;
                            }
                            chunk.push_back(u);
                            c_blks += ub;
                            ++idx;
                        }
                        step_decode_spec(chunk);
                    }
                    did_work = true;
                }
                if (!exact_u.empty()) {
                    constexpr uint32_t kMaxDecBatchBlks = 180000u;
                    size_t idx = 0u;
                    while (idx < exact_u.size()) {
                        std::vector<uint32_t> chunk;
                        uint32_t c_blks = 0u;
                        while (idx < exact_u.size()) {
                            const uint32_t u = exact_u[idx];
                            const uint32_t ub = (slots_[u].pos >> 4u) + 1u;
                            if (!chunk.empty() && c_blks + ub > kMaxDecBatchBlks) {
                                break;
                            }
                            chunk.push_back(u);
                            c_blks += ub;
                            ++idx;
                        }
                        step_decode_exact(chunk);
                    }
                    did_work = true;
                }
            }

            if (did_work) {
                last_active_ts_ = std::chrono::steady_clock::now();
                continue;
            }

            // No active slots & no queued requests: idle power check + short CV wait
            maybe_enter_idle();
            std::unique_lock<std::mutex> lk(q_mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(100), [&]() {
                return stop_flag_.load(std::memory_order_acquire) || !pending_.empty();
            });
        } catch (const std::exception &ex) {
            const std::string reason = ex.what();
            std::fprintf(stderr, "[nc-serve] FATAL device loop error: %s\n", reason.c_str());
            std::fflush(stderr);
            health_.latch_fault(reason);
            rt_.mark_faulted();
            for (uint32_t u = 0u; u < max_batch_; ++u) {
                if (slots_[u].in_use) {
                    if (slots_[u].prep) {
                        send_error(slots_[u].prep->req, 500, "Internal device error: " + reason, "server_error");
                    }
                    // Do NOT touch potentially wedged device (skip pcache_/zero_slot device ops); reset host state only.
                    slots_[u].reset(u);
                }
            }
            std::deque<std::unique_ptr<PreparedRequest>> drained;
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                drained.swap(pending_);
                health_.queued_requests.store(0u, std::memory_order_relaxed);
            }
            for (auto &pr : drained) {
                if (pr) {
                    send_error(pr->req, 503,
                               "Server is faulted after an unrecoverable device error: " + reason,
                               "service_unavailable");
                }
            }
            health_.active_slots.store(0u, std::memory_order_relaxed);
            break;
        }
    }
    if (!rt_.is_faulted() && rt_.session().idle_stage() != 0) {
        rt_.session().set_idle_stage(0);
    }
}

} // namespace nc
