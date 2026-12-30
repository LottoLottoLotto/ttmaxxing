// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// NemoChonk-Nano-95B Tekken v15 Grammar-Constrained Decoding Driver (`response_format` JSON Schema + `tool_choice`).
// Generates flat 32 KiB `ShardedStripMask` (`4 chips x 4,096 strips x uint16_t`) in `< 0.1 ms` for 100%
// on-device LM-head logit masking (`NC_LMH_FLAG_GRAMMAR_MASK`, zero PCIe logit readback!).
//
// Mistral V15 Structural Syntax:
//   - JsonResponse : ([THINK] ... [/THINK])? <Draft-2020-12 JSON> </s>
//   - ToolChoiceNone: all normal text + [THINK]/[/THINK] + </s>, masking out [TOOL_CALLS](9) & [ARGS](32)
//   - ToolRequired : ([THINK] ... [/THINK])? ([TOOL_CALLS] <fn_name> [ARGS] <params_json>)+ </s>
//   - ToolAuto     : unconstrained until [TOOL_CALLS](9), then constrains <fn_name> + [ARGS] + <params_json>
#pragma once

#include "nc_grammar_mask.h"
#include "nc_grammar_schema.h"
#include "nc_tekken.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nc {

enum class GrammarMode {
    None,           // Unconstrained
    ToolChoiceNone, // Mask out [TOOL_CALLS](9) and [ARGS](32)
    JsonResponse,   // Optional [THINK]...[/THINK], then strict Draft-2020-12 JSON Schema -> </s>
    ToolRequired,   // Optional [THINK]...[/THINK], then >= 1 [TOOL_CALLS]fn[ARGS]{...} -> </s>
    ToolAuto,       // Unconstrained until [TOOL_CALLS](9), then constrains declared fn + args JSON
};

struct CompiledGrammarSpec {
    GrammarMode mode = GrammarMode::None;
    bool parallel_tool_calls = true;
    bool allow_think = true; // false when reasoning_effort == "low"
    std::shared_ptr<q4gram::GrammarProgram> program; // Used for JsonResponse
    std::vector<std::string> tool_names;
    std::vector<std::string> tool_schemas; // Raw JSON schemas for tool parameters
    std::vector<std::shared_ptr<q4gram::GrammarProgram>> tool_programs; // Precompiled for ToolRequired
};

class NcGrammarCache {
  public:
    void init(const NcTekkenTokenizer &tok, size_t num_chips = 4u, uint32_t strips_per_chip = 4096u) {
        vocab_.build_from_tekken(tok, num_chips, strips_per_chip);
        const size_t n = vocab_.mask_u16_count();
        mask_all_valid_.assign(n, 0u);
        for (uint32_t id = 0u; id < tok.vocab_size(); ++id) {
            vocab_.set_mask_bit_raw(mask_all_valid_.data(), int32_t(id));
        }
        // Normal generation mask excluding unused control tokens? Keep all valid tokens except [TOOL_CALLS]/[ARGS] for None.
        mask_no_tools_ = mask_all_valid_;
        vocab_.clear_mask_bit_raw(mask_no_tools_.data(), int32_t(kTokToolCalls));
        vocab_.clear_mask_bit_raw(mask_no_tools_.data(), int32_t(kTokArgs));
    }

    const q4gram::VocabGrammarIndex &vocab() const { return vocab_; }
    const std::vector<uint16_t> &mask_all_valid() const { return mask_all_valid_; }
    const std::vector<uint16_t> &mask_no_tools() const { return mask_no_tools_; }
    q4gram::GrammarMaskCache &mask_cache() const { return mask_cache_; }

    // Compile (with 2048-entry thread-safe LRU cache) a Draft-2020-12 JSON Schema (`json_object` if empty).
    std::shared_ptr<q4gram::GrammarProgram> compile_json_schema(const std::string &schema_json,
                                                                bool permissive = false) {
        const std::string key = (permissive ? "P:" : "S:") + schema_json;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = map_.find(key);
            if (it != map_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second);
                return it->second->prog;
            }
        }
        auto prog = std::make_shared<q4gram::GrammarProgram>();
        prog->allow_think = false;
        const Json root = schema_json.empty() ? parse_json("{\"type\":\"object\"}") : parse_json(schema_json);
        if (root.type != Json::Type::object) {
            throw RequestError("JSON schema root must be a JSON object");
        }
        q4gram::JsonSchemaCompiler comp(*prog, root, permissive);
        prog->root_rule = comp.compile(root);
        prog->validate_productive();
        {
            std::vector<q4gram::Thread> init_threads;
            bool truncated = false;
            q4gram::GrammarState::expand_root(*prog, init_threads, &truncated);
            if (init_threads.empty()) {
                throw RequestError("JSON schema grammar is unsatisfiable (empty initial state)");
            }
            if (truncated) {
                throw RequestError("JSON schema exceeds grammar expansion budget");
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            prog->prog_id = ++next_prog_id_;
            put_locked(key, prog);
        }
        return prog;
    }

    // Compile a tool function's `parameters` JSON schema directly (V15 emits `[TOOL_CALLS]fn[ARGS]<params_json>`).
    // Permissive fallback to `{"type":"object"}` when `allow_fallback` is true (used in `tool_choice: "auto"`).
    std::shared_ptr<q4gram::GrammarProgram> compile_tool_args_schema(const std::string &params_schema_json,
                                                                     bool allow_fallback = true) {
        const std::string eff = params_schema_json.empty() ? "{\"type\":\"object\"}" : params_schema_json;
        try {
            return compile_json_schema(eff, /*permissive=*/true);
        } catch (const std::exception &) {
            if (!allow_fallback) {
                throw;
            }
            return compile_json_schema("{\"type\":\"object\"}", /*permissive=*/true);
        }
    }

  private:
    struct Node {
        std::string key;
        std::shared_ptr<q4gram::GrammarProgram> prog;
    };

    void put_locked(const std::string &key, const std::shared_ptr<q4gram::GrammarProgram> &prog) {
        if (map_.count(key)) {
            return;
        }
        while (lru_.size() >= 2048u) {
            map_.erase(lru_.back().key);
            lru_.pop_back();
        }
        lru_.push_front(Node{key, prog});
        map_[key] = lru_.begin();
    }

    q4gram::VocabGrammarIndex vocab_;
    std::vector<uint16_t> mask_all_valid_;
    std::vector<uint16_t> mask_no_tools_;
    std::mutex mu_;
    uint32_t next_prog_id_ = 0u;
    std::list<Node> lru_;
    std::unordered_map<std::string, std::list<Node>::iterator> map_;
    mutable q4gram::GrammarMaskCache mask_cache_;
};

// Copyable per-request grammar state machine (100% value-copyable for MTP-3 speculative drafting!).
class NcRequestGrammar {
  public:
    NcRequestGrammar(NcGrammarCache &cache, const CompiledGrammarSpec &spec) : cache_(&cache), spec_(spec) {
        if (spec_.mode == GrammarMode::JsonResponse && spec_.program) {
            json_state_ = q4gram::GrammarState::make_initial(spec_.program, false);
            phase_ = spec_.allow_think ? Phase::Start : Phase::InJsonBody;
        } else if (spec_.mode == GrammarMode::ToolRequired) {
            phase_ = spec_.allow_think ? Phase::Start : Phase::ExpectToolCallsTok;
        } else if (spec_.mode == GrammarMode::ToolAuto) {
            phase_ = Phase::FreeAuto;
        }
    }

    static bool state_can_accept(const q4gram::GrammarState &st) {
        for (const auto &t : st.threads) {
            if (t.stack.empty()) {
                return true;
            }
        }
        return false;
    }

    bool active() const {
        if (spec_.mode == GrammarMode::None) {
            return false;
        }
        if (spec_.mode == GrammarMode::ToolAuto) {
            return phase_ == Phase::ExpectToolName || phase_ == Phase::InJsonBody || phase_ == Phase::AfterToolAuto;
        }
        return phase_ != Phase::Done;
    }

    // Write flat 32 KiB `ShardedStripMask` (`4 x 4,096 = 16,384` uint16_ts) for the next generated token!
    void fill_mask(uint16_t *out_mask) const {
        const auto &v = cache_->vocab();
        const size_t n = v.mask_u16_count();
        if (spec_.mode == GrammarMode::None || phase_ == Phase::Done) {
            std::memcpy(out_mask, cache_->mask_all_valid().data(), n * sizeof(uint16_t));
            return;
        }
        if (spec_.mode == GrammarMode::ToolChoiceNone) {
            std::memcpy(out_mask, cache_->mask_no_tools().data(), n * sizeof(uint16_t));
            return;
        }

        if (spec_.mode == GrammarMode::JsonResponse) {
            switch (phase_) {
            case Phase::Start: {
                fill_json_mask(out_mask, /*allow_eos=*/true, /*allow_tool_calls=*/false);
                if (!did_think_ && spec_.allow_think) {
                    v.set_mask_bit_raw(out_mask, int32_t(kTokBeginThink));
                }
                return;
            }
            case Phase::InThinking:
                std::memcpy(out_mask, v.mask_all_text().data(), n * sizeof(uint16_t));
                v.set_mask_bit_raw(out_mask, int32_t(kTokEndThink));
                return;
            case Phase::InJsonBody:
                fill_json_mask(out_mask, /*allow_eos=*/true, /*allow_tool_calls=*/false);
                return;
            default:
                std::memcpy(out_mask, cache_->mask_all_valid().data(), n * sizeof(uint16_t));
                return;
            }
        }

        if (spec_.mode == GrammarMode::ToolRequired) {
            std::memset(out_mask, 0, n * sizeof(uint16_t));
            switch (phase_) {
            case Phase::Start:
                if (!did_think_ && spec_.allow_think && emitted_tools_ == 0u) {
                    v.set_mask_bit_raw(out_mask, int32_t(kTokBeginThink));
                }
                v.set_mask_bit_raw(out_mask, int32_t(kTokToolCalls));
                return;
            case Phase::InThinking:
                std::memcpy(out_mask, v.mask_all_text().data(), n * sizeof(uint16_t));
                v.set_mask_bit_raw(out_mask, int32_t(kTokEndThink));
                return;
            case Phase::ExpectToolCallsTok:
                v.set_mask_bit_raw(out_mask, int32_t(kTokToolCalls));
                if (emitted_tools_ > 0u) {
                    v.set_mask_bit_raw(out_mask, int32_t(kTokEos));
                }
                return;
            case Phase::ExpectToolName:
                fill_tool_name_mask(out_mask);
                return;
            case Phase::InJsonBody:
                fill_json_mask(out_mask, /*allow_eos=*/true, /*allow_tool_calls=*/spec_.parallel_tool_calls);
                return;
            default:
                std::memcpy(out_mask, cache_->mask_all_valid().data(), n * sizeof(uint16_t));
                return;
            }
        }

        if (spec_.mode == GrammarMode::ToolAuto) {
            switch (phase_) {
            case Phase::FreeAuto:
                std::memcpy(out_mask, cache_->mask_all_valid().data(), n * sizeof(uint16_t));
                return;
            case Phase::ExpectToolName:
                std::memset(out_mask, 0, n * sizeof(uint16_t));
                fill_tool_name_mask(out_mask);
                return;
            case Phase::InJsonBody:
                fill_json_mask(out_mask, /*allow_eos=*/true, /*allow_tool_calls=*/spec_.parallel_tool_calls);
                return;
            case Phase::AfterToolAuto:
                std::memset(out_mask, 0, n * sizeof(uint16_t));
                v.set_mask_bit_raw(out_mask, int32_t(kTokEos));
                if (spec_.parallel_tool_calls) {
                    v.set_mask_bit_raw(out_mask, int32_t(kTokToolCalls));
                }
                return;
            default:
                std::memcpy(out_mask, cache_->mask_all_valid().data(), n * sizeof(uint16_t));
                return;
            }
        }
    }

    void advance(int32_t tok_id) {
        if (spec_.mode == GrammarMode::None || spec_.mode == GrammarMode::ToolChoiceNone || phase_ == Phase::Done) {
            return;
        }
        const auto &v = cache_->vocab();

        if (spec_.mode == GrammarMode::JsonResponse) {
            if (phase_ == Phase::Start) {
                if (tok_id == int32_t(kTokBeginThink)) {
                    did_think_ = true;
                    phase_ = Phase::InThinking;
                } else if (tok_id == int32_t(kTokEos)) {
                    phase_ = Phase::Done;
                } else {
                    phase_ = Phase::InJsonBody;
                    q4gram::advance_token(v, json_state_, tok_id);
                }
            } else if (phase_ == Phase::InThinking) {
                if (tok_id == int32_t(kTokEndThink)) {
                    phase_ = Phase::InJsonBody;
                }
            } else if (phase_ == Phase::InJsonBody) {
                if (tok_id == int32_t(kTokEos)) {
                    phase_ = Phase::Done;
                } else {
                    q4gram::advance_token(v, json_state_, tok_id);
                }
            }
            return;
        }

        if (spec_.mode == GrammarMode::ToolRequired) {
            if (phase_ == Phase::Start || phase_ == Phase::ExpectToolCallsTok) {
                if (tok_id == int32_t(kTokBeginThink) && phase_ == Phase::Start) {
                    did_think_ = true;
                    phase_ = Phase::InThinking;
                } else if (tok_id == int32_t(kTokToolCalls)) {
                    cur_header_.clear();
                    phase_ = Phase::ExpectToolName;
                } else if (tok_id == int32_t(kTokEos)) {
                    phase_ = Phase::Done;
                }
            } else if (phase_ == Phase::InThinking) {
                if (tok_id == int32_t(kTokEndThink)) {
                    phase_ = Phase::ExpectToolCallsTok;
                }
            } else if (phase_ == Phase::ExpectToolName) {
                if (tok_id == int32_t(kTokArgs)) {
                    enter_tool_args_json();
                } else {
                    const std::string_view p = v.piece(tok_id);
                    cur_header_.append(p.data(), p.size());
                }
            } else if (phase_ == Phase::InJsonBody) {
                if (tok_id == int32_t(kTokToolCalls)) {
                    ++emitted_tools_;
                    cur_header_.clear();
                    phase_ = Phase::ExpectToolName;
                } else if (tok_id == int32_t(kTokEos)) {
                    ++emitted_tools_;
                    phase_ = Phase::Done;
                } else {
                    q4gram::advance_token(v, json_state_, tok_id);
                }
            }
            return;
        }

        if (spec_.mode == GrammarMode::ToolAuto) {
            if (phase_ == Phase::FreeAuto || phase_ == Phase::AfterToolAuto) {
                if (tok_id == int32_t(kTokToolCalls)) {
                    cur_header_.clear();
                    phase_ = Phase::ExpectToolName;
                } else if (tok_id == int32_t(kTokEos)) {
                    phase_ = Phase::Done;
                }
            } else if (phase_ == Phase::ExpectToolName) {
                if (tok_id == int32_t(kTokArgs)) {
                    enter_tool_args_json();
                } else if (tok_id == int32_t(kTokEos)) {
                    phase_ = Phase::Done;
                } else {
                    const std::string_view p = v.piece(tok_id);
                    cur_header_.append(p.data(), p.size());
                }
            } else if (phase_ == Phase::InJsonBody) {
                if (tok_id == int32_t(kTokToolCalls)) {
                    ++emitted_tools_;
                    cur_header_.clear();
                    phase_ = Phase::ExpectToolName;
                } else if (tok_id == int32_t(kTokEos)) {
                    ++emitted_tools_;
                    phase_ = Phase::Done;
                } else {
                    q4gram::advance_token(v, json_state_, tok_id);
                }
            }
        }
    }

  private:
    enum class Phase {
        Start,
        InThinking,
        ExpectToolCallsTok,
        ExpectToolName,
        InJsonBody,
        FreeAuto,
        AfterToolAuto,
        Done,
    };

    void enter_tool_args_json() {
        size_t match = 0u;
        for (size_t i = 0u; i < spec_.tool_names.size(); ++i) {
            if (spec_.tool_names[i] == cur_header_) {
                match = i;
                break;
            }
        }
        std::shared_ptr<q4gram::GrammarProgram> prog;
        if (match < spec_.tool_programs.size() && spec_.tool_programs[match]) {
            prog = spec_.tool_programs[match];
        } else if (match < spec_.tool_schemas.size()) {
            prog = cache_->compile_tool_args_schema(spec_.tool_schemas[match], /*allow_fallback=*/true);
        } else {
            prog = cache_->compile_tool_args_schema("", /*allow_fallback=*/true);
        }
        json_state_ = q4gram::GrammarState::make_initial(prog, false);
        phase_ = Phase::InJsonBody;
    }

    void fill_json_mask(uint16_t *out_mask, bool allow_eos, bool allow_tool_calls) const {
        const auto &v = cache_->vocab();
        const size_t n = v.mask_u16_count();
        std::vector<uint16_t> tmp;
        q4gram::compute_mask(v, json_state_, tmp, &cache_->mask_cache(), nullptr);
        // compute_mask sets im_end (kTokEos) iff dead/failed or Done, while allowing GrammarMaskCache hits!
        const bool dead = v.get_mask_bit_raw(tmp.data(), int32_t(kTokEos));
        const bool done_ok = state_can_accept(json_state_) || dead || json_state_.failed;
        std::memcpy(out_mask, tmp.data(), n * sizeof(uint16_t));
        // Clear all structural specials, then re-enable exact legal transitions!
        v.clear_mask_bit_raw(out_mask, int32_t(kTokEos));
        v.clear_mask_bit_raw(out_mask, int32_t(kTokBeginThink));
        v.clear_mask_bit_raw(out_mask, int32_t(kTokEndThink));
        v.clear_mask_bit_raw(out_mask, int32_t(kTokToolCalls));
        v.clear_mask_bit_raw(out_mask, int32_t(kTokArgs));
        if (done_ok) {
            if (allow_eos) {
                v.set_mask_bit_raw(out_mask, int32_t(kTokEos));
            }
            if (allow_tool_calls) {
                v.set_mask_bit_raw(out_mask, int32_t(kTokToolCalls));
            }
        }
    }

    void fill_tool_name_mask(uint16_t *out_mask) const {
        const auto &v = cache_->vocab();
        std::array<std::vector<std::string_view>, 256u> by_byte;
        std::vector<uint8_t> active_bytes;
        bool any_allowed = false;
        for (size_t i = 0u; i < spec_.tool_names.size(); ++i) {
            const std::string &tn = spec_.tool_names[i];
            if (tn == cur_header_) {
                v.set_mask_bit_raw(out_mask, int32_t(kTokArgs));
                any_allowed = true;
            } else if (tn.size() > cur_header_.size() &&
                       std::memcmp(tn.data(), cur_header_.data(), cur_header_.size()) == 0) {
                const uint8_t next_b = uint8_t(tn[cur_header_.size()]);
                if (by_byte[next_b].empty()) {
                    active_bytes.push_back(next_b);
                }
                by_byte[next_b].emplace_back(tn.data() + cur_header_.size(), tn.size() - cur_header_.size());
            }
        }
        for (uint8_t next_b : active_bytes) {
            const auto &rems = by_byte[next_b];
            for (int32_t tid : v.first_byte_bucket(next_b)) {
                const std::string_view p = v.piece(tid);
                if (p.empty()) {
                    continue;
                }
                for (const std::string_view &rem : rems) {
                    if (p.size() <= rem.size() && std::memcmp(p.data(), rem.data(), p.size()) == 0) {
                        v.set_mask_bit_raw(out_mask, tid);
                        any_allowed = true;
                        break;
                    }
                }
            }
        }
        if (!any_allowed) {
            // Defensive guard: never produce an all-zero mask
            v.set_mask_bit_raw(out_mask, int32_t(kTokArgs));
        }
    }

    NcGrammarCache *cache_ = nullptr;
    CompiledGrammarSpec spec_;
    Phase phase_ = Phase::Start;
    q4gram::GrammarState json_state_;
    std::string cur_header_;
    bool did_think_ = false;
    uint32_t emitted_tools_ = 0u;
};

} // namespace nc
