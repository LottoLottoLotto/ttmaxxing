// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Exact C++20 `tekken.json` v15 Tokenizer, `mistral_common` V15 Chat Template Encoder,
// and Streaming Token-ID-Aware Output Parser for NemoChonk-Nano-95B-A7B-Preview.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nc {

// Exact Tekken v15 special token IDs from mistralai/NemoChonk-Nano-95B-A7B-Preview tekken.json
inline constexpr int32_t kTokUnk = 0;
inline constexpr int32_t kTokBos = 1;
inline constexpr int32_t kTokEos = 2;
inline constexpr int32_t kTokBeginInst = 3;
inline constexpr int32_t kTokEndInst = 4;
inline constexpr int32_t kTokBeginTools = 5;
inline constexpr int32_t kTokEndTools = 6;
inline constexpr int32_t kTokBeginToolRes = 7;
inline constexpr int32_t kTokEndToolRes = 8;
inline constexpr int32_t kTokToolCalls = 9;
inline constexpr int32_t kTokImg = 10;
inline constexpr int32_t kTokPad = 11;
inline constexpr int32_t kTokImgBreak = 12;
inline constexpr int32_t kTokImgEnd = 13;
inline constexpr int32_t kTokBeginSys = 17;
inline constexpr int32_t kTokEndSys = 18;
inline constexpr int32_t kTokToolContent = 19;
inline constexpr int32_t kTokArgs = 32;
inline constexpr int32_t kTokCallId = 33;
inline constexpr int32_t kTokBeginThink = 34;
inline constexpr int32_t kTokEndThink = 35;
inline constexpr int32_t kTokBeginSettings = 36;
inline constexpr int32_t kTokEndSettings = 37;
inline constexpr uint32_t kTekkenNumSpecial = 1000u;
inline constexpr uint32_t kTekkenVocabSize = 262144u;

struct ToolSpec {
    std::string name;
    std::string description;
    std::string parameters_json; // Raw JSON object string (empty if omitted)
    std::string type = "function";
    bool has_description = false;
    bool has_parameters = false;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // Raw exact JSON string (preserves >2^53 integers!)
};

struct ContentPart {
    enum class Kind { Text, Image, Think };
    Kind kind = Kind::Text;
    std::string text;
    std::string image_url; // data: URI, local path, or base64
    uint32_t img_w_toks = 0u;
    uint32_t img_h_toks = 0u;
    bool think_closed = true;
    bool cache_control = false;
};

struct ChatMessage {
    std::string role; // "system", "developer", "user", "assistant", "tool"
    std::string name;
    std::string tool_call_id;
    std::string content;            // Plain text content (used when parts is empty)
    std::vector<ContentPart> parts; // Multimodal / structured chunks
    std::string reasoning_content;  // Optional assistant thinking
    std::vector<ToolCall> tool_calls;
    bool prefix = false;            // Assistant prefix continuation (no trailing </s>)
    bool cache_control = false;     // Explicit cache_control breakpoint at end of this message
};

struct ChatTemplateOptions {
    std::string reasoning_effort = "high"; // Strictly "low", "high", or "max"
    std::string json_schema_json;          // Non-empty for response_format json_schema / json_object
    bool has_json_schema = false;
};

struct ImageGridDim {
    uint32_t w_toks = 0u;
    uint32_t h_toks = 0u;
};

struct ChatEncodedPrompt {
    std::vector<int32_t> tokens;
    std::vector<uint32_t> image_token_offsets; // Start index of each image's token grid (first [IMG])
    std::vector<uint32_t> image_token_counts;  // Total [IMG] tokens (w_toks * h_toks) per image
    std::vector<uint32_t> image_span_lens;     // Total tokens in image grid incl. [IMG_BREAK]/[IMG_END]
    // Strategic CoW prefix-cache checkpoint offsets (in tokens, strictly ascending):
    uint32_t sys_end = 0u;
    uint32_t final_user_start = 0u;
    std::vector<uint32_t> extra_checkpoints; // Media ends + explicit cache_control breakpoints
};

// Format JSON string with exact Python `json.dumps(obj, ensure_ascii=False)` spacing (`", "` and `": "`),
// preserving key order and exact integer lexemes (`> 2^53`) verbatim!
std::string format_json_python_style(std::string_view raw_json);

class NcTekkenTokenizer {
  public:
    NcTekkenTokenizer() = default;

    // Load exact Tekken v15 vocabulary from `tekken.json` via yyjson.
    void load_tekken_json(const std::string &path);

    bool loaded() const { return !id_to_piece_.empty(); }
    uint32_t vocab_size() const { return uint32_t(id_to_piece_.size()); }
    uint32_t num_special_tokens() const { return num_special_; }

    bool is_special(int32_t id) const {
        return id >= 0 && uint32_t(id) < num_special_;
    }

    // Raw piece bytes (for BPE tokens) or control string (for special tokens).
    const std::string &raw_piece(int32_t id) const { return id_to_piece_[size_t(id)]; }

    // Exact ordinary Tekken v15 encoding (NEVER interprets special token strings inside `text`!).
    std::vector<int32_t> encode_ordinary(std::string_view text) const;
    void encode_ordinary_into(std::string_view text, std::vector<int32_t> &out) const;

    // Encode allowing control/special tokens if `allow_special == true` (for raw /v1/completions).
    std::vector<int32_t> encode(std::string_view text, bool add_bos = false, bool add_eos = false,
                                bool allow_special = false) const;

    // Decode single token ID to raw bytes (empty if special and !render_special).
    std::string decode_token(int32_t id, bool render_special = false) const;
    std::string decode(const std::vector<int32_t> &ids, bool skip_special = true) const;

    // Image config from `tekken.json` (`image_patch_size=14`, `max_image_size=1540`, `spatial_merge_size=2`).
    uint32_t image_patch_size() const { return image_patch_size_; }
    uint32_t max_image_size() const { return max_image_size_; }
    uint32_t spatial_merge_size() const { return spatial_merge_size_; }

    // Compute exact Pixtral/Mistral (w_toks, h_toks) merged grid for an image of pixel dimensions (w, h).
    ImageGridDim compute_image_grid(uint32_t img_w, uint32_t img_h) const;

  private:
    struct SvHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const noexcept {
            // FNV-1a 64-bit
            uint64_t h = 14695981039346656037ull;
            for (unsigned char c : s) {
                h ^= c;
                h *= 1099511628211ull;
            }
            return size_t(h);
        }
    };

    void bpe_encode_piece(std::string_view piece, std::vector<int32_t> &out) const;

    uint32_t num_special_ = kTekkenNumSpecial;
    uint32_t image_patch_size_ = 14u;
    uint32_t max_image_size_ = 1540u;
    uint32_t spatial_merge_size_ = 2u;

    std::vector<std::string> id_to_piece_;
    std::vector<uint8_t> is_control_;
    std::array<int32_t, 256> byte_to_id_{};
    // Contiguous byte arena backing `bytes_to_rank_` string_view keys (zero per-entry heap overhead!)
    std::string piece_arena_;
    std::unordered_map<std::string_view, uint32_t, SvHash> bytes_to_rank_;
    // Special tokens sorted longest-first for optional allow_special=true encoding
    std::vector<std::pair<std::string, int32_t>> special_longest_;
};

// Exact `mistral_common` InstructTokenizerV15 chat template encoder.
// Throws std::invalid_argument on invalid `reasoning_effort` (must be "low", "high", or "max").
ChatEncodedPrompt encode_nc_chat_tokens(const NcTekkenTokenizer &tok, const std::vector<ChatMessage> &messages,
                                        const std::vector<ToolSpec> &tools = {},
                                        const ChatTemplateOptions &opts = {},
                                        const std::vector<ImageGridDim> &image_grids = {});

// Generate exact Mistral 9-char alphanumeric tool call ID (`[A-Za-z0-9]{9}`).
std::string make_mistral_call_id(uint64_t &rng_state);

// Streaming token-ID-aware parser for NemoChonk Tekken v15 assistant output:
//   Optional `[THINK](34)...[/THINK](35)` -> `reasoning_delta`
//   Plain text -> `content_delta` (strict UTF-8 codepoint boundary buffering!)
//   Tool calls `[TOOL_CALLS](9)<name>[ARGS](32)<json>` (repeated for parallel calls) -> live `tool_args_delta`
//   EOS `</s>(2)` -> `saw_eos() == true`
struct NcStreamDelta {
    std::string reasoning_delta;
    std::string content_delta;
    bool has_tool_delta = false;
    int tool_index = -1;
    std::string tool_id;
    std::string tool_name;       // Emitted on first delta of a tool call
    std::string tool_args_delta; // Live incremental JSON substring
};

class NcResponseParser {
  public:
    NcResponseParser(const NcTekkenTokenizer &tok, uint64_t id_rng_seed, bool parse_tools = true);

    NcStreamDelta push_token(int32_t tok_id);
    NcStreamDelta finish();

    const std::string &full_reasoning() const { return full_reasoning_; }
    const std::string &full_content() const { return full_content_; }
    const std::vector<ToolCall> &tool_calls() const { return tool_calls_; }
    uint32_t reasoning_tokens() const { return reasoning_tokens_; }
    bool saw_eos() const { return saw_eos_; }

  private:
    enum class Mode { Content, Thinking, ToolName, ToolCallId, ToolArgs };

    static void flush_valid_utf8(std::string &buf, std::string &out);
    static void flush_remaining_utf8(std::string &buf, std::string &out);
    void emit_tool_header_if_needed(NcStreamDelta &delta);
    void close_active_tool(NcStreamDelta &delta);

    const NcTekkenTokenizer &tok_;
    uint64_t id_rng_ = 1u;
    bool parse_tools_ = true;
    Mode mode_ = Mode::Content;
    bool saw_eos_ = false;
    uint32_t reasoning_tokens_ = 0u;

    std::string utf8_buf_;
    std::string tool_name_buf_;
    std::string tool_call_id_buf_;
    std::string tool_args_utf8_buf_;
    std::string current_tool_id_;
    std::string current_tool_args_;
    bool tool_header_emitted_ = false;

    std::string full_reasoning_;
    std::string full_content_;
    std::vector<ToolCall> tool_calls_;
};

// CLI helper: `--render-prompt-json <path>` or `tt-lab nc-tekken-parity` for exact token-ID parity verification.
int run_nc_tekken_parity_cli(int argc, char **argv);

} // namespace nc
