// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Compact Byte-Level CFG IR + Bounded Pushdown Automaton Execution Engine (`GrammarProgram`, `GrammarState`)
// supporting recursive `$ref`, `anyOf`/`oneOf`, JSON/XML fast-strings, regex DFAs, `<think>`, and MTP cloning!
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "nc_grammar_regex.h"
#include "nc_grammar_vocab.h"

namespace q4gram {

enum class ElemKind : uint8_t {
    Lit = 0,        // Exact byte slice [arg0 .. arg0+arg1) in lit_pool
    CharClass = 1,  // ByteSet char_sets[arg0], repeat [min_rep, max_rep]
    RuleRef = 2,    // Push continuation, enter rules[arg0]
    JsonString = 3, // JSON string interior up to & incl closing '"'; min_rep..max_rep = cp bounds
    JsonRegex = 4,  // JSON string interior matching dfas[arg0] up to & incl closing '"'
    XmlString = 5,  // Raw Qwen4 XML param string up to & incl "\n</parameter>"; min_rep..max_rep = cp bounds
    RawRegex = 6,   // Raw unescaped bytes matching dfas[arg0]
    SpecialTok = 7, // Exact special token ID (arg0 = int32_t token_id)
    FreeText = 8,   // Free non-special text; arg0=1 allows exiting on tool_start, arg0=0 forbids "<tool_call>"
    RuleRepeat = 9, // Repeat rules[arg0] between [min_rep, max_rep] times (Frame::rep tracks completed count)
};

struct Elem {
    ElemKind kind = ElemKind::Lit;
    uint32_t arg0 = 0u;
    uint32_t arg1 = 0u;
    uint32_t min_rep = 0u;
    uint32_t max_rep = 0xFFFFFFFFu;
};

struct Alt {
    std::vector<Elem> elems;
};

struct Rule {
    std::vector<Alt> alts;
};

struct GrammarProgram {
    uint64_t prog_id = next_prog_id();
    std::vector<Rule> rules;
    std::string lit_pool;
    std::vector<ByteSet> char_sets;
    std::vector<ByteDfa> dfas;
    uint32_t root_rule = 0u;
    bool allow_think = false;
    uint32_t think_budget = 0u; // 0 = unlimited; >0 forces </think> after N reasoning tokens!

    static uint64_t next_prog_id() {
        static std::atomic<uint64_t> g_id{1u};
        return g_id.fetch_add(1u, std::memory_order_relaxed);
    }

    static constexpr size_t kMaxRules = 262144u;
    static constexpr size_t kMaxAlts = 4096u;
    static constexpr size_t kMaxElems = 4096u;

    uint32_t new_rule() {
        if (rules.size() >= kMaxRules) {
            throw RequestError("grammar exceeds maximum rule limit (262144)");
        }
        rules.emplace_back();
        return uint32_t(rules.size() - 1u);
    }
    void add_alt(uint32_t r, Alt a) {
        if (a.elems.size() >= kMaxElems) {
            throw RequestError("grammar alternative exceeds element limit (4096)");
        }
        if (rules[r].alts.size() >= kMaxAlts) {
            throw RequestError("grammar rule exceeds alternative limit (4096)");
        }
        rules[r].alts.push_back(std::move(a));
    }
    Elem make_lit(std::string_view s) {
        const uint32_t off = uint32_t(lit_pool.size());
        lit_pool.append(s.data(), s.size());
        return Elem{ElemKind::Lit, off, uint32_t(s.size()), 0u, 0u};
    }
    Elem make_cs(const ByteSet &bs, uint32_t lo = 1u, uint32_t hi = 1u) {
        const uint32_t idx = uint32_t(char_sets.size());
        char_sets.push_back(bs);
        return Elem{ElemKind::CharClass, idx, 0u, lo, hi};
    }
    Elem make_ref(uint32_t r) const {
        return Elem{ElemKind::RuleRef, r, 0u, 0u, 0u};
    }
    Elem make_repeat(uint32_t r, uint32_t lo, uint32_t hi) const {
        return Elem{ElemKind::RuleRepeat, r, 0u, lo, hi};
    }
    Elem make_dfa(ByteDfa d, bool json_str, uint32_t min_cp = 0u, uint32_t max_cp = 0xFFFFFFFFu) {
        const uint32_t idx = uint32_t(dfas.size());
        dfas.push_back(std::move(d));
        return Elem{json_str ? ElemKind::JsonRegex : ElemKind::RawRegex, idx, 0u, min_cp, max_cp};
    }

    void validate_productive() const {
        if (root_rule >= rules.size() || rules.size() >= kMaxRules) {
            throw RequestError("invalid grammar program");
        }
        for (const auto &r : rules) {
            if (r.alts.size() >= kMaxAlts) {
                throw RequestError("grammar rule exceeds alternative limit");
            }
            for (const auto &a : r.alts) {
                if (a.elems.size() >= kMaxElems) {
                    throw RequestError("grammar alternative exceeds element limit");
                }
            }
        }
        std::vector<uint8_t> prod(rules.size(), 0u);
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t r = 0u; r < rules.size(); ++r) {
                if (prod[r]) {
                    continue;
                }
                for (const auto &alt : rules[r].alts) {
                    bool ok = true;
                    for (const auto &e : alt.elems) {
                        if (e.kind == ElemKind::RuleRef && (e.arg0 >= rules.size() || !prod[e.arg0])) {
                            ok = false;
                            break;
                        }
                        if (e.kind == ElemKind::RuleRepeat &&
                            (e.arg0 >= rules.size() || (e.min_rep > 0u && !prod[e.arg0]))) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        prod[r] = 1u;
                        changed = true;
                        break;
                    }
                }
            }
        }
        if (!prod[root_rule]) {
            throw RequestError("JSON schema is unsatisfiable (cyclic $ref with no base case)");
        }
    }
};

struct Frame {
    uint32_t rule = 0u;
    uint16_t alt = 0u;
    uint16_t elem = 0u;
    uint32_t rep = 0u;
    bool operator==(const Frame &o) const {
        return rule == o.rule && alt == o.alt && elem == o.elem && rep == o.rep;
    }
    bool operator<(const Frame &o) const {
        if (rule != o.rule) {
            return rule < o.rule;
        }
        if (alt != o.alt) {
            return alt < o.alt;
        }
        if (elem != o.elem) {
            return elem < o.elem;
        }
        return rep < o.rep;
    }
};

struct Thread {
    static constexpr size_t kMaxDepth = 64u;
    std::vector<Frame> stack;
    uint32_t sub0 = 0u;
    uint32_t sub1 = 0u;
    uint8_t sub2 = 0u;

    bool accepted() const {
        return stack.empty();
    }
    bool operator==(const Thread &o) const {
        return sub0 == o.sub0 && sub1 == o.sub1 && sub2 == o.sub2 && stack == o.stack;
    }
    bool operator<(const Thread &o) const {
        if (sub0 != o.sub0) {
            return sub0 < o.sub0;
        }
        if (sub1 != o.sub1) {
            return sub1 < o.sub1;
        }
        if (sub2 != o.sub2) {
            return sub2 < o.sub2;
        }
        return stack < o.stack;
    }
};

inline uint8_t step_utf8_mode(uint8_t mode, uint8_t b, bool &completed_cp) {
    completed_cp = false;
    if (mode == 0u) {
        if (b < 0x80u) {
            completed_cp = true;
            return 0u;
        }
        if (b >= 0xC2u && b <= 0xDFu) {
            return 10u;
        }
        if (b == 0xE0u) {
            return 11u;
        }
        if (b == 0xEDu) {
            return 12u;
        }
        if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) {
            return 13u;
        }
        if (b == 0xF0u) {
            return 14u;
        }
        if (b == 0xF4u) {
            return 15u;
        }
        if (b >= 0xF1u && b <= 0xF3u) {
            return 16u;
        }
        return 255u;
    }
    if (mode == 10u) {
        if ((b & 0xC0u) != 0x80u) {
            return 255u;
        }
        completed_cp = true;
        return 0u;
    }
    if (mode == 11u) {
        return (b >= 0xA0u && b <= 0xBFu) ? 10u : 255u;
    }
    if (mode == 12u) {
        return (b >= 0x80u && b <= 0x9Fu) ? 10u : 255u;
    }
    if (mode == 13u) {
        return ((b & 0xC0u) == 0x80u) ? 10u : 255u;
    }
    if (mode == 14u) {
        return (b >= 0x90u && b <= 0xBFu) ? 13u : 255u;
    }
    if (mode == 15u) {
        return (b >= 0x80u && b <= 0x8Fu) ? 13u : 255u;
    }
    if (mode == 16u) {
        return ((b & 0xC0u) == 0x80u) ? 13u : 255u;
    }
    return 255u;
}

inline uint64_t hash_thread(const Thread &t) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(uint64_t(t.sub0) | (uint64_t(t.sub1) << 32));
    mix(uint64_t(t.sub2));
    for (const auto &f : t.stack) {
        mix(uint64_t(f.rule) | (uint64_t(f.alt) << 32) | (uint64_t(f.elem) << 48));
        if (f.rep != 0u) {
            mix(uint64_t(f.rep));
        }
    }
    return h;
}

enum class ThinkPhase : uint8_t {
    Body = 0,
    ThinkOptional = 1,
    InThink = 2,
    PostThinkWs = 3,
    Done = 4
};

struct GrammarState {
    static constexpr size_t kMaxThreads = 1024u;
    std::shared_ptr<const GrammarProgram> prog;
    ThinkPhase phase = ThinkPhase::Body;
    uint32_t think_toks = 0u;
    bool failed = false;
    std::vector<Thread> threads;

    bool active() const {
        return bool(prog);
    }

    uint64_t state_hash() const {
        uint64_t h = 0x9E3779B97F4A7C15ull ^ uint64_t(phase) ^ (failed ? 0x55AA0000ull : 0ull);
        if (phase == ThinkPhase::InThink && prog && prog->think_budget > 0u) {
            h ^= uint64_t(think_toks >= prog->think_budget ? 1u : 0u) << 8;
        }
        for (const auto &t : threads) {
            h ^= hash_thread(t) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        }
        return h;
    }

    static GrammarState make_initial(std::shared_ptr<const GrammarProgram> p, bool prefilled_think = false) {
        GrammarState st;
        st.prog = std::move(p);
        st.phase = (prefilled_think && st.prog->allow_think)
                       ? ThinkPhase::InThink
                       : (st.prog->allow_think ? ThinkPhase::ThinkOptional : ThinkPhase::Body);
        st.failed = false;
        st.threads.clear();
        expand_root(*st.prog, st.threads);
        if (st.threads.empty()) {
            st.failed = true;
        }
        return st;
    }

    static void expand_root(const GrammarProgram &pr, std::vector<Thread> &out, bool *truncated = nullptr) {
        std::vector<Thread> work;
        const auto &r = pr.rules[pr.root_rule];
        for (uint16_t a = 0u; a < r.alts.size(); ++a) {
            Thread t;
            t.stack.push_back(Frame{pr.root_rule, a, 0u});
            work.push_back(std::move(t));
        }
        expand_epsilon(pr, work, out, truncated);
    }

    static void advance_elem(const GrammarProgram &pr, Thread t, std::vector<Thread> &work) {
        t.sub0 = 0u;
        t.sub1 = 0u;
        t.sub2 = 0u;
        if (!t.stack.empty()) {
            Frame &cur = t.stack.back();
            cur.rep = 0u;
            ++cur.elem;
        }
        while (!t.stack.empty()) {
            Frame &top = t.stack.back();
            if (top.elem < pr.rules[top.rule].alts[top.alt].elems.size()) {
                break;
            }
            t.stack.pop_back();
            if (t.stack.empty()) {
                break;
            }
            Frame &parent = t.stack.back();
            const Elem &pe = pr.rules[parent.rule].alts[parent.alt].elems[parent.elem];
            if (pe.kind == ElemKind::RuleRepeat) {
                if (pe.max_rep == 0xFFFFFFFFu) {
                    if (parent.rep < pe.min_rep) {
                        ++parent.rep;
                    }
                } else if (parent.rep < pe.max_rep) {
                    ++parent.rep;
                }
                break;
            }
            parent.rep = 0u;
            ++parent.elem;
        }
        work.push_back(std::move(t));
    }

    static void expand_epsilon(const GrammarProgram &pr, std::vector<Thread> &work, std::vector<Thread> &out,
                               bool *truncated = nullptr) {
        out.clear();
        if (truncated) {
            *truncated = false;
        }
        constexpr size_t kMaxExpandSteps = 16384u;
        constexpr size_t kMaxWorkQueue = 8192u;
        uint64_t stack_seen[512]{};
        std::vector<uint64_t> heap_seen;
        uint64_t *seen_ptr = stack_seen;
        uint32_t seen_mask = 511u;
        uint32_t seen_cnt = 0u;
        auto grow_seen = [&]() {
            const uint32_t old_cap = seen_mask + 1u;
            const uint32_t new_cap = old_cap * 2u;
            std::vector<uint64_t> next(new_cap, 0u);
            const uint32_t nmask = new_cap - 1u;
            for (uint32_t i = 0u; i < old_cap; ++i) {
                const uint64_t v = seen_ptr[i];
                if (v == 0u) {
                    continue;
                }
                uint32_t s = uint32_t(v) & nmask;
                while (next[s] != 0u) {
                    s = (s + 1u) & nmask;
                }
                next[s] = v;
            }
            heap_seen.swap(next);
            seen_ptr = heap_seen.data();
            seen_mask = nmask;
        };
        auto insert_seen = [&](uint64_t h) -> bool {
            if (h == 0u) {
                h = 1u;
            }
            if (seen_cnt * 2u >= seen_mask + 1u) {
                grow_seen();
            }
            uint32_t slot = uint32_t(h) & seen_mask;
            while (true) {
                const uint64_t cur = seen_ptr[slot];
                if (cur == 0u) {
                    seen_ptr[slot] = h;
                    ++seen_cnt;
                    return true;
                }
                if (cur == h) {
                    return false;
                }
                slot = (slot + 1u) & seen_mask;
            }
        };
        size_t steps = 0u;
        for (size_t wi = 0u; wi < work.size(); ++wi) {
            if (++steps > kMaxExpandSteps || out.size() >= kMaxThreads) {
                if (truncated) {
                    *truncated = true;
                }
                break;
            }
            Thread t = std::move(work[wi]);
            work[wi].stack.clear();
            if (t.stack.empty()) {
                if (insert_seen(hash_thread(t))) {
                    out.push_back(std::move(t));
                }
                continue;
            }
            const Frame &top = t.stack.back();
            const auto &elems = pr.rules[top.rule].alts[top.alt].elems;
            if (top.elem >= elems.size()) {
                if (work.size() < kMaxWorkQueue) {
                    advance_elem(pr, std::move(t), work);
                } else if (truncated) {
                    *truncated = true;
                }
                continue;
            }
            const Elem &e = elems[top.elem];
            if (e.kind == ElemKind::RuleRef) {
                // Tail-call optimization: when `RuleRef` is the last element of the current alt, replace the top
                // frame in-place instead of growing the stack so wide flat objects/tuples stay at O(1) depth!
                const bool is_tail = (top.elem + 1u == elems.size());
                if (!is_tail && t.stack.size() >= Thread::kMaxDepth) {
                    if (truncated) {
                        *truncated = true;
                    }
                    continue;
                }
                const uint64_t h = hash_thread(t);
                if (!insert_seen(h)) {
                    continue;
                }
                const auto &target = pr.rules[e.arg0];
                for (uint16_t a = 0u; a < target.alts.size(); ++a) {
                    if (work.size() >= kMaxWorkQueue) {
                        if (truncated) {
                            *truncated = true;
                        }
                        break;
                    }
                    Thread nt = t;
                    if (is_tail) {
                        nt.stack.back() = Frame{e.arg0, a, 0u, 0u};
                    } else {
                        nt.stack.push_back(Frame{e.arg0, a, 0u, 0u});
                    }
                    nt.sub0 = 0u;
                    nt.sub1 = 0u;
                    nt.sub2 = 0u;
                    work.push_back(std::move(nt));
                }
                continue;
            }
            if (e.kind == ElemKind::RuleRepeat) {
                const uint64_t h = hash_thread(t);
                if (!insert_seen(h)) {
                    continue;
                }
                const uint32_t cnt = top.rep;
                if (cnt >= e.min_rep) {
                    if (work.size() < kMaxWorkQueue) {
                        Thread skip = t;
                        advance_elem(pr, std::move(skip), work);
                    } else if (truncated) {
                        *truncated = true;
                    }
                }
                if (cnt < e.max_rep) {
                    if (t.stack.size() >= Thread::kMaxDepth) {
                        if (truncated) {
                            *truncated = true;
                        }
                    } else {
                        const auto &target = pr.rules[e.arg0];
                        for (uint16_t a = 0u; a < target.alts.size(); ++a) {
                            if (work.size() >= kMaxWorkQueue) {
                                if (truncated) {
                                    *truncated = true;
                                }
                                break;
                            }
                            Thread nt = t;
                            nt.stack.push_back(Frame{e.arg0, a, 0u, 0u});
                            nt.sub0 = 0u;
                            nt.sub1 = 0u;
                            nt.sub2 = 0u;
                            work.push_back(std::move(nt));
                        }
                    }
                }
                continue;
            }
            if (e.kind == ElemKind::Lit && e.arg1 == 0u) {
                advance_elem(pr, std::move(t), work);
                continue;
            }
            if (e.kind == ElemKind::CharClass) {
                if (t.sub0 >= e.min_rep) {
                    Thread skip = t;
                    advance_elem(pr, std::move(skip), work);
                }
                if (t.sub0 >= e.max_rep) {
                    continue;
                }
            } else if (e.kind == ElemKind::RawRegex) {
                const ByteDfa &dfa = pr.dfas[e.arg0];
                if (t.sub2 == 0u) {
                    t.sub0 = dfa.start;
                    t.sub2 = 1u;
                }
                if (dfa.is_accept(uint16_t(t.sub0)) && t.sub1 >= e.min_rep) {
                    Thread done = t;
                    advance_elem(pr, std::move(done), work);
                }
                if (t.sub1 >= e.max_rep) {
                    continue;
                }
            } else if (e.kind == ElemKind::JsonRegex && t.sub2 == 0u) {
                t.sub0 = pr.dfas[e.arg0].start;
                t.sub2 = 1u;
            } else if (e.kind == ElemKind::FreeText) {
                if (t.sub2 == 0u) {
                    Thread done = t;
                    if (e.arg0 == 0u) {
                        advance_elem(pr, std::move(done), work);
                    } else {
                        done.stack.clear();
                        done.sub0 = 0u;
                        done.sub1 = 0u;
                        done.sub2 = 0u;
                        work.push_back(std::move(done));
                    }
                }
            }
            if (insert_seen(hash_thread(t))) {
                out.push_back(std::move(t));
                if (out.size() >= kMaxThreads) {
                    if (truncated && wi + 1u < work.size()) {
                        *truncated = true;
                    }
                    break;
                }
            }
        }
    }
};

} // namespace q4gram
