// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Sub-0.1ms incremental `compute_mask` & `advance_token` engine for `GrammarState` over the 248K
// `VocabGrammarIndex`, emitting the exact sharded `uint16_t` DRAM strip bitmask for Overlay B.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "nc_grammar_ir.h"

namespace q4gram {

inline bool step_byte_thread(const GrammarProgram &pr, Thread t, uint8_t b, std::vector<Thread> &out) {
    if (t.stack.empty()) {
        return false;
    }
    const Frame &top = t.stack.back();
    const Elem &e = pr.rules[top.rule].alts[top.alt].elems[top.elem];
    switch (e.kind) {
        case ElemKind::Lit: {
            const uint8_t exp = uint8_t(pr.lit_pool[e.arg0 + t.sub0]);
            if (b != exp) {
                return false;
            }
            ++t.sub0;
            if (t.sub0 == e.arg1) {
                GrammarState::advance_elem(pr, std::move(t), out);
            } else {
                out.push_back(std::move(t));
            }
            return true;
        }
        case ElemKind::CharClass: {
            if (!pr.char_sets[e.arg0].test(b)) {
                return false;
            }
            ++t.sub0;
            if (t.sub0 >= e.max_rep) {
                GrammarState::advance_elem(pr, std::move(t), out);
            } else {
                out.push_back(std::move(t));
            }
            return true;
        }
        case ElemKind::JsonString: {
            // sub0 = codepoint count (saturated once unbounded string meets min_rep so mask cache hits across tokens!)
            auto inc_cp = [&](uint32_t delta) {
                if (e.max_rep == 0xFFFFFFFFu && t.sub0 >= e.min_rep) {
                    return;
                }
                const uint64_t nv = uint64_t(t.sub0) + uint64_t(delta);
                t.sub0 = (e.max_rep == 0xFFFFFFFFu && nv >= uint64_t(e.min_rep)) ? e.min_rep : uint32_t(nv);
            };
            // sub2 = mode (0=normal, 1=after '\', 2..5=uXXXX hex left, 10..16=UTF-8 cont)
            uint8_t mode = t.sub2;
            if (mode == 1u) {
                if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') {
                    if (t.sub0 >= e.max_rep) {
                        return false;
                    }
                    inc_cp(1u);
                    t.sub2 = 0u;
                    out.push_back(std::move(t));
                    return true;
                }
                if (b == 'u') {
                    if (t.sub0 >= e.max_rep) {
                        return false;
                    }
                    t.sub2 = 2u;
                    out.push_back(std::move(t));
                    return true;
                }
                return false;
            }
            if (mode >= 2u && mode <= 5u) {
                if (!is_hex_digit(b)) {
                    return false;
                }
                if (mode == 5u) {
                    inc_cp(1u);
                    t.sub2 = 0u;
                } else {
                    t.sub2 = uint8_t(mode + 1u);
                }
                out.push_back(std::move(t));
                return true;
            }
            if (mode == 0u) {
                if (b == '"') {
                    if (t.sub0 < e.min_rep) {
                        return false;
                    }
                    GrammarState::advance_elem(pr, std::move(t), out);
                    return true;
                }
                if (b == '\\') {
                    if (t.sub0 >= e.max_rep) {
                        return false;
                    }
                    t.sub2 = 1u;
                    out.push_back(std::move(t));
                    return true;
                }
                if (b < 0x20u) {
                    return false;
                }
                if (t.sub0 >= e.max_rep) {
                    return false;
                }
                bool done = false;
                const uint8_t nm = step_utf8_mode(0u, b, done);
                if (nm == 255u) {
                    return false;
                }
                if (done) {
                    inc_cp(1u);
                }
                t.sub2 = nm;
                out.push_back(std::move(t));
                return true;
            }
            bool done = false;
            const uint8_t nm = step_utf8_mode(mode, b, done);
            if (nm == 255u) {
                return false;
            }
            if (done) {
                inc_cp(1u);
            }
            t.sub2 = nm;
            out.push_back(std::move(t));
            return true;
        }
        case ElemKind::JsonRegex: {
            // sub0 = DFA state, sub1 = codepoint count, sub2 = 1 (normal) | 2 (after '\')
            const ByteDfa &dfa = pr.dfas[e.arg0];
            if (t.sub2 == 2u) {
                uint8_t dec = 0u;
                if (b == '"' || b == '\\' || b == '/') {
                    dec = b;
                } else if (b == 'n') {
                    dec = '\n';
                } else if (b == 't') {
                    dec = '\t';
                } else if (b == 'r') {
                    dec = '\r';
                } else if (b == 'b') {
                    dec = '\b';
                } else if (b == 'f') {
                    dec = '\f';
                } else {
                    return false;
                }
                const uint16_t ns = dfa.step(uint16_t(t.sub0), dec);
                if (ns == ByteDfa::kDead || t.sub1 >= e.max_rep) {
                    return false;
                }
                t.sub0 = ns;
                ++t.sub1;
                t.sub2 = 1u;
                out.push_back(std::move(t));
                return true;
            }
            if (b == '"') {
                if (!dfa.is_accept(uint16_t(t.sub0)) || t.sub1 < e.min_rep) {
                    return false;
                }
                GrammarState::advance_elem(pr, std::move(t), out);
                return true;
            }
            if (b == '\\') {
                if (t.sub1 >= e.max_rep) {
                    return false;
                }
                const ByteSet &al = dfa.allowed_bytes[uint16_t(t.sub0)];
                if (!al.test('"') && !al.test('\\') && !al.test('/') && !al.test('\n') && !al.test('\t') &&
                    !al.test('\r') && !al.test('\b') && !al.test('\f')) {
                    return false;
                }
                t.sub2 = 2u;
                out.push_back(std::move(t));
                return true;
            }
            if (b < 0x20u || t.sub1 >= e.max_rep) {
                return false;
            }
            const uint16_t ns = dfa.step(uint16_t(t.sub0), b);
            if (ns == ByteDfa::kDead) {
                return false;
            }
            t.sub0 = ns;
            ++t.sub1;
            out.push_back(std::move(t));
            return true;
        }
        case ElemKind::RawRegex: {
            if (t.sub1 >= e.max_rep) {
                return false;
            }
            const ByteDfa &dfa = pr.dfas[e.arg0];
            const uint16_t ns = dfa.step(uint16_t(t.sub0), b);
            if (ns == ByteDfa::kDead) {
                return false;
            }
            t.sub0 = ns;
            if (e.max_rep != 0xFFFFFFFFu || t.sub1 < e.min_rep) {
                ++t.sub1;
            }
            out.push_back(std::move(t));
            return true;
        }
        case ElemKind::XmlString: {
            // Line-anchored Qwen4 parameter terminator: `\n</parameter>` (13 bytes, no internal '\n').
            // sub0 = committed codepoints (saturated once unbounded string meets min_rep so mask cache hits!),
            // sub1 = KMP prefix match of "\n</parameter>" (0..12), sub2 = UTF-8 mode.
            auto inc_xml_cp = [&](uint32_t delta) {
                if (e.max_rep == 0xFFFFFFFFu && t.sub0 >= e.min_rep) {
                    return;
                }
                const uint64_t nv = uint64_t(t.sub0) + uint64_t(delta);
                t.sub0 = (e.max_rep == 0xFFFFFFFFu && nv >= uint64_t(e.min_rep)) ? e.min_rep : uint32_t(nv);
            };
            static constexpr char kClose[] = "\n</parameter>";
            static constexpr uint32_t kCloseLen = 13u;
            static constexpr char kNextParam[] = "\n<parameter=";
            static constexpr uint32_t kNextParamLen = 12u;
            uint32_t kmp = t.sub1;
            uint8_t um = t.sub2;
            if (um != 0u) {
                bool done = false;
                const uint8_t nm = step_utf8_mode(um, b, done);
                if (nm == 255u) {
                    return false;
                }
                if (done) {
                    inc_xml_cp(1u);
                }
                t.sub2 = nm;
                out.push_back(std::move(t));
                return true;
            }
            // Post-`\n</parameter>` guard (`sub1 = 13..24`): reject literal continuation if immediately followed
            // by `\n<parameter=` so the literal-XML NFA fork can NEVER bypass schema constraints on subsequent
            // parameters (e.g. boolean `true`/`false`, numbers, enums, nested objects), while still permitting
            // literal `\n</parameter>\n</function>\nbeta` and `\n</parameter></function>` inside string bodies!
            if (kmp >= kCloseLen) {
                const uint32_t g = kmp - kCloseLen;
                if (b == uint8_t(kNextParam[g])) {
                    if (g + 1u == kNextParamLen) {
                        return false;
                    }
                    t.sub1 = kCloseLen + g + 1u;
                    out.push_back(std::move(t));
                    return true;
                }
                if (g == 2u && b == '/') {
                    // Saw `\n</` after `\n</parameter>` -> seamlessly track as `kClose` prefix length 3!
                    t.sub1 = 3u;
                    out.push_back(std::move(t));
                    return true;
                }
                if (uint64_t(t.sub0) + uint64_t(g) > uint64_t(e.max_rep)) {
                    return false;
                }
                inc_xml_cp(g);
                if (b == '\n') {
                    t.sub1 = 1u;
                    out.push_back(std::move(t));
                    return true;
                }
                t.sub1 = 0u;
            } else if (kmp > 0u) {
                if (b == uint8_t(kClose[kmp])) {
                    ++kmp;
                    if (kmp == kCloseLen) {
                        // NFA fork on `\n</parameter>`:
                        //   1. Exit parameter if min_rep is satisfied (leading to `\n</function>\n</tool_call>` or
                        //      `\n<parameter=...>`).
                        //   2. Also allow continuing inside XmlString as literal text (entering post-close guard
                        //      `sub1 = kCloseLen` to reject `\n<parameter=`) so arguments containing literal
                        //      `\n</parameter>\n</function>\nbeta` or `\n</parameter></function> literal` work!
                        bool any_ok = false;
                        if (t.sub0 >= e.min_rep) {
                            Thread close_t = t;
                            GrammarState::advance_elem(pr, std::move(close_t), out);
                            any_ok = true;
                        }
                        if (uint64_t(t.sub0) + uint64_t(kCloseLen) <= uint64_t(e.max_rep)) {
                            inc_xml_cp(kCloseLen);
                            t.sub1 = kCloseLen;
                            out.push_back(std::move(t));
                            any_ok = true;
                        }
                        return any_ok;
                    }
                    t.sub1 = kmp;
                    out.push_back(std::move(t));
                    return true;
                }
                // Mismatch: commit all `kmp` ASCII bytes into codepoint count.
                if (uint64_t(t.sub0) + uint64_t(kmp) > uint64_t(e.max_rep)) {
                    return false;
                }
                inc_xml_cp(kmp);
                if (b == '\n') {
                    t.sub1 = 1u;
                    out.push_back(std::move(t));
                    return true;
                }
                t.sub1 = 0u;
            } else if (b == '\n') {
                t.sub1 = 1u;
                out.push_back(std::move(t));
                return true;
            }
            if (t.sub0 >= e.max_rep) {
                return false;
            }
            bool done = false;
            const uint8_t nm = step_utf8_mode(0u, b, done);
            if (nm == 255u) {
                return false;
            }
            if (done) {
                inc_xml_cp(1u);
            }
            t.sub2 = nm;
            out.push_back(std::move(t));
            return true;
        }
        case ElemKind::FreeText: {
            // Never allow raw text "<tool_call>" or "</tool_call>" to spoof tool markup!
            static constexpr char kTc[] = "<tool_call>";
            uint32_t kmp = t.sub1;
            uint8_t um = t.sub2;
            if (um != 0u) {
                bool done = false;
                const uint8_t nm = step_utf8_mode(um, b, done);
                if (nm == 255u) {
                    return false;
                }
                t.sub2 = nm;
                out.push_back(std::move(t));
                return true;
            }
            if (b == uint8_t(kTc[kmp])) {
                ++kmp;
                if (kmp == 11u) {
                    return false;
                }
                t.sub1 = kmp;
                out.push_back(std::move(t));
                return true;
            }
            t.sub1 = (b == '<') ? 1u : 0u;
            if (t.sub1 == 0u) {
                bool done = false;
                const uint8_t nm = step_utf8_mode(0u, b, done);
                if (nm == 255u) {
                    return false;
                }
                t.sub2 = nm;
            }
            out.push_back(std::move(t));
            return true;
        }
        case ElemKind::SpecialTok:
        case ElemKind::RuleRef:
        case ElemKind::RuleRepeat:
            return false;
    }
    return false;
}

inline bool can_accept_bytes(const GrammarProgram &pr, const std::vector<Thread> &init, std::string_view piece,
                             std::vector<Thread> &buf_a, std::vector<Thread> &buf_b) {
    if (piece.empty()) {
        return false;
    }
    buf_a = init;
    for (size_t i = 0u; i < piece.size(); ++i) {
        const uint8_t b = uint8_t(piece[i]);
        buf_b.clear();
        for (const auto &t : buf_a) {
            step_byte_thread(pr, t, b, buf_b);
        }
        if (buf_b.empty()) {
            return false;
        }
        GrammarState::expand_epsilon(pr, buf_b, buf_a);
        if (buf_a.empty()) {
            return false;
        }
    }
    return !buf_a.empty();
}

struct MaskSummary {
    ByteSet first_bytes{};
    bool allow_eos = false;
    bool fast_json_str = false;
    bool fast_json_str_esc = false;
    bool fast_json_str_close = false;
    bool fast_xml_str = false;
    uint8_t fast_xml_exclude = 0u; // If non-zero with fast_xml_str, re-test tokens starting with this byte
    bool fast_free_text = false;
    bool fast_ws = false;
    bool need_utf8_cont = false;
    std::vector<int32_t> special_toks;
};

inline MaskSummary summarize_threads(const GrammarProgram &pr, const std::vector<Thread> &threads,
                                     uint32_t max_tok_len = 0u) {
    MaskSummary sum;
    for (const auto &t : threads) {
        if (t.stack.empty()) {
            sum.allow_eos = true;
            continue;
        }
        const Frame &top = t.stack.back();
        const Elem &e = pr.rules[top.rule].alts[top.alt].elems[top.elem];
        switch (e.kind) {
            case ElemKind::Lit:
                sum.first_bytes.set(uint8_t(pr.lit_pool[e.arg0 + t.sub0]));
                break;
            case ElemKind::CharClass: {
                const ByteSet &cs = pr.char_sets[e.arg0];
                sum.first_bytes.or_with(cs);
                if (cs.test(' ') && cs.test('\t') && cs.test('\n') && cs.test('\r') && e.max_rep == 0xFFFFFFFFu) {
                    sum.fast_ws = true;
                }
                break;
            }
            case ElemKind::JsonString: {
                if (t.sub2 == 0u) {
                    if (t.sub0 >= e.min_rep) {
                        sum.first_bytes.set('"');
                    }
                    const bool fast_ok =
                        (e.max_rep == 0xFFFFFFFFu) || (max_tok_len > 0u && t.sub0 <= e.max_rep &&
                                                       uint64_t(e.max_rep - t.sub0) >= uint64_t(max_tok_len) + 1u);
                    if (fast_ok) {
                        sum.fast_json_str = true;
                        sum.fast_json_str_esc = true;
                        if (t.sub0 >= e.min_rep) {
                            sum.fast_json_str_close = true;
                        }
                    } else {
                        if (t.sub0 < e.max_rep) {
                            sum.first_bytes.set_range(0x20u, 0x7Eu);
                            sum.first_bytes.set_range(0xC2u, 0xF4u);
                        }
                    }
                } else if (t.sub2 == 1u) {
                    for (char c : std::string_view("\"\\/bfnrtu")) {
                        sum.first_bytes.set(uint8_t(c));
                    }
                } else if (t.sub2 >= 2u && t.sub2 <= 5u) {
                    sum.first_bytes.set_range('0', '9');
                    sum.first_bytes.set_range('a', 'f');
                    sum.first_bytes.set_range('A', 'F');
                } else {
                    sum.need_utf8_cont = true;
                }
                break;
            }
            case ElemKind::JsonRegex: {
                const ByteDfa &dfa = pr.dfas[e.arg0];
                if (t.sub2 == 2u) {
                    for (char c : std::string_view("\"\\/bfnrt")) {
                        sum.first_bytes.set(uint8_t(c));
                    }
                } else {
                    if (dfa.is_accept(uint16_t(t.sub0)) && t.sub1 >= e.min_rep) {
                        sum.first_bytes.set('"');
                    }
                    if (t.sub1 < e.max_rep) {
                        const ByteSet &al = dfa.allowed_bytes[uint16_t(t.sub0)];
                        sum.first_bytes.or_with(al);
                        if (al.test('"') || al.test('\\') || al.test('/') || al.test('\n') || al.test('\t') ||
                            al.test('\r') || al.test('\b') || al.test('\f')) {
                            sum.first_bytes.set('\\');
                        }
                    }
                }
                break;
            }
            case ElemKind::RawRegex: {
                if (t.sub1 < e.max_rep) {
                    sum.first_bytes.or_with(pr.dfas[e.arg0].allowed_bytes[uint16_t(t.sub0)]);
                }
                break;
            }
            case ElemKind::XmlString: {
                const uint32_t pend = (t.sub1 >= 13u) ? (t.sub1 - 13u) : t.sub1;
                const uint64_t used = uint64_t(t.sub0) + uint64_t(pend);
                const bool fast_ok =
                    (e.max_rep == 0xFFFFFFFFu) || (max_tok_len > 0u && used <= uint64_t(e.max_rep) &&
                                                   (uint64_t(e.max_rep) - used) >= uint64_t(max_tok_len) + 16u);
                if (t.sub2 != 0u) {
                    sum.need_utf8_cont = true;
                } else if (t.sub1 >= 13u && t.sub1 < 25u && fast_ok) {
                    static constexpr char kNextParam[] = "\n<parameter=";
                    const uint32_t g = t.sub1 - 13u;
                    sum.fast_xml_str = true;
                    if (g >= 2u) {
                        sum.fast_xml_exclude = uint8_t(kNextParam[g]);
                        sum.first_bytes.set(uint8_t(kNextParam[g]));
                    }
                } else if (t.sub1 <= 1u && fast_ok) {
                    sum.fast_xml_str = true;
                } else if (t.sub1 >= 2u && t.sub1 < 13u && fast_ok) {
                    static constexpr char kClose[] = "\n</parameter>";
                    sum.fast_xml_str = true;
                    sum.fast_xml_exclude = uint8_t(kClose[t.sub1]);
                    sum.first_bytes.set(uint8_t(kClose[t.sub1]));
                } else {
                    if (t.sub1 > 0u) {
                        static constexpr char kClose[] = "\n</parameter>";
                        sum.first_bytes.set(uint8_t(kClose[t.sub1]));
                    }
                    if (used < uint64_t(e.max_rep)) {
                        sum.first_bytes.set_range(0x01u, 0x7Fu);
                        sum.first_bytes.set_range(0xC2u, 0xF4u);
                    } else if (t.sub1 == 0u) {
                        sum.first_bytes.set('\n');
                    }
                }
                break;
            }
            case ElemKind::FreeText: {
                if (t.sub2 != 0u) {
                    sum.need_utf8_cont = true;
                } else if (t.sub1 == 0u) {
                    sum.fast_free_text = true;
                } else {
                    sum.first_bytes.set_range(0x01u, 0x7Fu);
                    sum.first_bytes.set_range(0xC2u, 0xF4u);
                }
                break;
            }
            case ElemKind::SpecialTok:
                sum.special_toks.push_back(int32_t(e.arg0));
                break;
            case ElemKind::RuleRef:
            case ElemKind::RuleRepeat:
                break;
        }
    }
    return sum;
}

class GrammarMaskCache {
  public:
    static constexpr size_t kMaxEntries = 2048u;
    void clear() {
        entries_.clear();
        order_.clear();
    }
    const std::vector<uint16_t> *find(uint64_t prog_id, uint64_t state_hash) const {
        auto it = entries_.find(prog_id ^ (state_hash * 0x9E3779B97F4A7C15ull));
        return (it != entries_.end()) ? &it->second : nullptr;
    }
    void put(uint64_t prog_id, uint64_t state_hash, const std::vector<uint16_t> &mask) {
        const uint64_t key = prog_id ^ (state_hash * 0x9E3779B97F4A7C15ull);
        if (entries_.count(key)) {
            return;
        }
        if (order_.size() >= kMaxEntries) {
            entries_.erase(order_.front());
            order_.erase(order_.begin());
        }
        entries_[key] = mask;
        order_.push_back(key);
    }

  private:
    std::unordered_map<uint64_t, std::vector<uint16_t>> entries_;
    std::vector<uint64_t> order_;
};

inline void or_mask(uint16_t *dst, const std::vector<uint16_t> &src) {
    for (size_t i = 0u; i < src.size(); ++i) {
        dst[i] |= src[i];
    }
}

inline void compute_mask(const VocabGrammarIndex &idx, const GrammarState &st, std::vector<uint16_t> &out_mask,
                         GrammarMaskCache *cache = nullptr, bool *out_dead = nullptr) {
    if (out_dead) {
        *out_dead = false;
    }
    const size_t n = idx.mask_u16_count();
    out_mask.assign(n, 0u);
    if (!st.prog) {
        std::memset(out_mask.data(), 0xFF, n * sizeof(uint16_t));
        return;
    }
    const GrammarTokenIds &ids = idx.ids();
    if (st.failed) {
        if (out_dead) {
            *out_dead = true;
        }
        idx.set_mask_bit(out_mask, ids.im_end);
        idx.set_mask_bit(out_mask, ids.eot);
        return;
    }
    const uint64_t sh = st.state_hash();
    if (cache && !out_dead) {
        if (const auto *hit = cache->find(st.prog->prog_id, sh)) {
            out_mask = *hit;
            return;
        }
    }
    if (st.phase == ThinkPhase::Done) {
        idx.set_mask_bit(out_mask, ids.im_end);
        idx.set_mask_bit(out_mask, ids.eot);
        return;
    }
    if (st.phase == ThinkPhase::InThink) {
        if (st.prog->think_budget > 0u && st.think_toks >= st.prog->think_budget) {
            idx.set_mask_bit(out_mask, ids.think_end);
        } else {
            out_mask = idx.mask_think_body();
        }
        return;
    }
    if (st.phase == ThinkPhase::ThinkOptional) {
        idx.set_mask_bit(out_mask, ids.think_start);
    }
    if (st.phase == ThinkPhase::PostThinkWs) {
        or_mask(out_mask.data(), idx.mask_ws_only());
    }

    const GrammarProgram &pr = *st.prog;
    const MaskSummary sum = summarize_threads(pr, st.threads, idx.max_tok_len());
    if (sum.allow_eos) {
        idx.set_mask_bit(out_mask, ids.im_end);
        idx.set_mask_bit(out_mask, ids.eot);
    }
    for (int32_t sid : sum.special_toks) {
        idx.set_mask_bit(out_mask, sid);
    }

    std::vector<Thread> buf_a, buf_b;
    auto test_cand = [&](int32_t tid) {
        if (idx.get_mask_bit_raw(out_mask.data(), tid)) {
            return;
        }
        if (can_accept_bytes(pr, st.threads, idx.piece(tid), buf_a, buf_b)) {
            idx.set_mask_bit_raw(out_mask.data(), tid);
        }
    };

    if (sum.fast_free_text) {
        or_mask(out_mask.data(), idx.mask_xml_str_safe());
        for (int32_t tid : idx.xml_lt_toks()) {
            test_cand(tid);
        }
    }
    if (sum.fast_xml_str) {
        if (sum.fast_xml_exclude == 0u) {
            or_mask(out_mask.data(), idx.mask_xml_str_safe());
        } else {
            // Unconditionally accept all safe XML tokens except those starting with `kClose[t.sub1]`
            // (which are verified accurately via `first_byte_bucket(fast_xml_exclude)` below!).
            const auto &safe = idx.mask_xml_str_safe();
            std::vector<uint16_t> tmp_safe = safe;
            for (int32_t tid : idx.first_byte_bucket(sum.fast_xml_exclude)) {
                idx.clear_mask_bit_raw(tmp_safe.data(), tid);
            }
            or_mask(out_mask.data(), tmp_safe);
        }
        for (int32_t tid : idx.xml_lt_toks()) {
            test_cand(tid);
        }
    }
    if (sum.fast_json_str) {
        or_mask(out_mask.data(), idx.mask_json_str_safe());
        if (sum.fast_json_str_esc) {
            or_mask(out_mask.data(), idx.mask_json_str_esc_safe());
        }
        if (sum.fast_json_str_close) {
            or_mask(out_mask.data(), idx.mask_json_str_close_q());
        } else {
            for (int32_t tid : idx.json_quote_end_toks()) {
                test_cand(tid);
            }
        }
        for (int32_t tid : idx.json_bs_partial_toks()) {
            test_cand(tid);
        }
        std::vector<Thread> post_q, tmp_w;
        for (const auto &t : st.threads) {
            if (!t.stack.empty()) {
                const Frame &top = t.stack.back();
                const Elem &e = pr.rules[top.rule].alts[top.alt].elems[top.elem];
                if (e.kind == ElemKind::JsonString && t.sub2 == 0u) {
                    Thread tmin = t;
                    if (tmin.sub0 < e.min_rep) {
                        tmin.sub0 = e.min_rep;
                    }
                    step_byte_thread(pr, tmin, '"', tmp_w);
                }
            }
        }
        if (!tmp_w.empty()) {
            GrammarState::expand_epsilon(pr, tmp_w, post_q);
            const MaskSummary ps = summarize_threads(pr, post_q, idx.max_tok_len());
            for (uint32_t b = 0u; b < 256u; ++b) {
                if (ps.first_bytes.test(uint8_t(b))) {
                    for (int32_t tid : idx.json_quote_after_bucket(uint8_t(b))) {
                        test_cand(tid);
                    }
                }
            }
        }
    }
    if (sum.fast_ws) {
        or_mask(out_mask.data(), idx.mask_ws_only());
    }
    if (sum.need_utf8_cont) {
        for (int32_t tid : idx.utf8_cont_toks()) {
            test_cand(tid);
        }
    }

    std::vector<Thread> after_b_raw, after_b;
    for (uint32_t b = 0u; b < 256u; ++b) {
        if (!sum.first_bytes.test(uint8_t(b))) {
            continue;
        }
        after_b_raw.clear();
        for (const auto &t : st.threads) {
            step_byte_thread(pr, t, uint8_t(b), after_b_raw);
        }
        if (after_b_raw.empty()) {
            continue;
        }
        GrammarState::expand_epsilon(pr, after_b_raw, after_b);
        if (after_b.empty()) {
            continue;
        }
        // Fast path when `after_b` is a single thread parked on a non-empty `Lit` (common for all
        // radix-trie tool names, XML tags, JSON keys, and enums): reject on byte 1 / memcmp with
        // zero Thread/vector copies!
        const char *lit_ptr = nullptr;
        size_t lit_rem = 0u;
        if (after_b.size() == 1u && !after_b[0].stack.empty()) {
            const Frame &ft = after_b[0].stack.back();
            const Elem &fe = pr.rules[ft.rule].alts[ft.alt].elems[ft.elem];
            if (fe.kind == ElemKind::Lit && after_b[0].sub0 < fe.arg1) {
                lit_ptr = pr.lit_pool.data() + fe.arg0 + after_b[0].sub0;
                lit_rem = size_t(fe.arg1 - after_b[0].sub0);
            }
        }
        auto accept_after_b = [&](std::string_view rest) -> bool {
            if (rest.empty()) {
                return true;
            }
            if (lit_ptr != nullptr) {
                if (rest[0] != lit_ptr[0]) {
                    return false;
                }
                const size_t cmp_n = std::min(rest.size(), lit_rem);
                if (cmp_n > 1u && std::memcmp(rest.data() + 1u, lit_ptr + 1u, cmp_n - 1u) != 0) {
                    return false;
                }
                if (rest.size() <= lit_rem) {
                    return true;
                }
            }
            return can_accept_bytes(pr, after_b, rest, buf_a, buf_b);
        };
        for (int32_t tid : idx.first_byte_bucket(uint8_t(b))) {
            if (idx.get_mask_bit_raw(out_mask.data(), tid)) {
                continue;
            }
            const std::string_view p = idx.piece(tid);
            if (accept_after_b(p.substr(1u))) {
                idx.set_mask_bit_raw(out_mask.data(), tid);
            }
        }
        if (st.phase == ThinkPhase::PostThinkWs) {
            for (int32_t tid : idx.ws_then_byte_bucket(uint8_t(b))) {
                if (idx.get_mask_bit_raw(out_mask.data(), tid)) {
                    continue;
                }
                const std::string_view p = idx.piece(tid);
                size_t k = 0u;
                while (k < p.size() && is_json_ws(uint8_t(p[k]))) {
                    ++k;
                }
                if (k < p.size() && accept_after_b(p.substr(k + 1u))) {
                    idx.set_mask_bit_raw(out_mask.data(), tid);
                }
            }
        }
    }

    bool any = false;
    for (uint16_t w : out_mask) {
        if (w != 0u) {
            any = true;
            break;
        }
    }
    if (!any) {
        if (out_dead) {
            *out_dead = true;
        }
        idx.set_mask_bit(out_mask, ids.im_end);
        idx.set_mask_bit(out_mask, ids.eot);
    }
    if (cache && !out_dead) {
        cache->put(st.prog->prog_id, sh, out_mask);
    }
}

inline bool advance_token(const VocabGrammarIndex &idx, GrammarState &st, int32_t tok_id) {
    if (!st.prog) {
        return true;
    }
    if (st.failed) {
        return false;
    }
    const GrammarTokenIds &ids = idx.ids();
    if (st.phase == ThinkPhase::Done) {
        return (tok_id == ids.im_end || tok_id == ids.eot);
    }
    if (st.phase == ThinkPhase::ThinkOptional && tok_id == ids.think_start) {
        st.phase = ThinkPhase::InThink;
        st.think_toks = 0u;
        return true;
    }
    if (st.phase == ThinkPhase::InThink) {
        if (tok_id == ids.think_end) {
            st.phase = ThinkPhase::PostThinkWs;
            return true;
        }
        ++st.think_toks;
        if (idx.is_special(tok_id)) {
            st.failed = true;
            return false;
        }
        return true;
    }
    if (tok_id == ids.im_end || tok_id == ids.eot) {
        bool eos_ok = false;
        for (const auto &t : st.threads) {
            if (t.stack.empty()) {
                eos_ok = true;
                break;
            }
        }
        st.phase = ThinkPhase::Done;
        if (!eos_ok) {
            st.failed = true;
        }
        return eos_ok;
    }
    if (idx.is_special(tok_id)) {
        std::vector<Thread> work, nxt;
        const GrammarProgram &pr = *st.prog;
        for (const auto &t : st.threads) {
            if (!t.stack.empty()) {
                const Frame &top = t.stack.back();
                const Elem &e = pr.rules[top.rule].alts[top.alt].elems[top.elem];
                if (e.kind == ElemKind::SpecialTok && int32_t(e.arg0) == tok_id) {
                    GrammarState::advance_elem(pr, t, work);
                }
            }
        }
        if (work.empty()) {
            st.failed = true;
            return false;
        }
        GrammarState::expand_epsilon(pr, work, nxt);
        st.threads.swap(nxt);
        st.phase = ThinkPhase::Body;
        if (st.threads.empty()) {
            st.failed = true;
            return false;
        }
        return true;
    }

    std::string_view piece = idx.piece(tok_id);
    if (st.phase == ThinkPhase::PostThinkWs) {
        size_t k = 0u;
        while (k < piece.size() && is_json_ws(uint8_t(piece[k]))) {
            ++k;
        }
        if (k == piece.size()) {
            return true;
        }
        piece.remove_prefix(k);
        st.phase = ThinkPhase::Body;
    } else if (st.phase == ThinkPhase::ThinkOptional) {
        st.phase = ThinkPhase::Body;
    }

    const GrammarProgram &pr = *st.prog;
    std::vector<Thread> cur = st.threads;
    std::vector<Thread> work;
    for (size_t i = 0u; i < piece.size(); ++i) {
        const uint8_t b = uint8_t(piece[i]);
        work.clear();
        for (const auto &t : cur) {
            step_byte_thread(pr, t, b, work);
        }
        if (work.empty()) {
            st.failed = true;
            return false;
        }
        GrammarState::expand_epsilon(pr, work, cur);
        if (cur.empty()) {
            st.failed = true;
            return false;
        }
    }
    st.threads.swap(cur);
    if (st.threads.empty()) {
        st.failed = true;
        return false;
    }
    return true;
}

inline void compute_allow_mask(const VocabGrammarIndex &idx, const GrammarState &st, uint16_t *out_mask,
                               bool *out_dead = nullptr) {
    std::vector<uint16_t> tmp;
    compute_mask(idx, st, tmp, nullptr, out_dead);
    std::memcpy(out_mask, tmp.data(), idx.mask_u16_count() * sizeof(uint16_t));
}

inline bool step_grammar_token(const VocabGrammarIndex &idx, GrammarState &st, int32_t tok_id) {
    return advance_token(idx, st, tok_id);
}

} // namespace q4gram
