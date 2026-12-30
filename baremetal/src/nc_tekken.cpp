// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "nc_tekken.h"

#include "../third_party/utf8proc/utf8proc.h"
#include "../third_party/yyjson/yyjson.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>

namespace nc {
namespace {

static std::string decode_base64(std::string_view in) {
    static constexpr int8_t kDec[256] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 62, -1, -1, -1, 63, 52, 53, 54, 55,
        56, 57, 58, 59, 60, 61, -1, -1, -1, -2, -1, -1, -1, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
        13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, -1, -1, -1, -1, -1, -1, 26, 27, 28, 29, 30, 31, 32,
        33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    std::string out;
    out.reserve((in.size() * 3u) / 4u);
    uint32_t acc = 0u;
    int bits = 0;
    for (unsigned char c : in) {
        const int8_t v = kDec[c];
        if (v < 0) {
            if (v == -2) {
                break;
            }
            continue;
        }
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(char((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

static void append_json_string_py(std::string_view s, std::string &out) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                out += buf;
            } else {
                out.push_back(char(c));
            }
            break;
        }
    }
    out.push_back('"');
}

static void write_yy_py_json(yyjson_val *v, std::string &out) {
    if (!v || yyjson_is_null(v)) {
        out += "null";
        return;
    }
    if (yyjson_is_bool(v)) {
        out += yyjson_get_bool(v) ? "true" : "false";
        return;
    }
    if (yyjson_is_str(v)) {
        append_json_string_py(std::string_view(yyjson_get_str(v), yyjson_get_len(v)), out);
        return;
    }
    if (yyjson_is_raw(v)) {
        out.append(yyjson_get_raw(v), yyjson_get_len(v));
        return;
    }
    if (yyjson_is_int(v)) {
        if (yyjson_is_uint(v)) {
            out += std::to_string(yyjson_get_uint(v));
        } else {
            out += std::to_string(yyjson_get_sint(v));
        }
        return;
    }
    if (yyjson_is_real(v)) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", yyjson_get_real(v));
        out += buf;
        return;
    }
    if (yyjson_is_arr(v)) {
        out.push_back('[');
        yyjson_arr_iter it = yyjson_arr_iter_with(v);
        yyjson_val *el = nullptr;
        bool first = true;
        while ((el = yyjson_arr_iter_next(&it)) != nullptr) {
            if (!first) {
                out += ", ";
            }
            first = false;
            write_yy_py_json(el, out);
        }
        out.push_back(']');
        return;
    }
    if (yyjson_is_obj(v)) {
        out.push_back('{');
        yyjson_obj_iter it = yyjson_obj_iter_with(v);
        yyjson_val *k = nullptr;
        bool first = true;
        while ((k = yyjson_obj_iter_next(&it)) != nullptr) {
            yyjson_val *val = yyjson_obj_iter_get_val(k);
            if (!first) {
                out += ", ";
            }
            first = false;
            append_json_string_py(std::string_view(yyjson_get_str(k), yyjson_get_len(k)), out);
            out += ": ";
            write_yy_py_json(val, out);
        }
        out.push_back('}');
        return;
    }
}

// ============================================================================
// Exact Tekken v15 Unicode Pretokenizer (matches `tekken.json` `config.pattern`)
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
// | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
// | \p{N}{1,2}
// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
// ============================================================================
struct CpSpan {
    int32_t cp;
    uint32_t byte_off;
    uint32_t byte_len;
    uint8_t flags;
};

static constexpr uint8_t kFlgL = 1u << 0;  // \p{L}
static constexpr uint8_t kFlgN = 1u << 1;  // \p{N}
static constexpr uint8_t kFlgU = 1u << 2;  // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
static constexpr uint8_t kFlgLo = 1u << 3; // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
static constexpr uint8_t kFlgWs = 1u << 4; // \s (Unicode White_Space)
static constexpr uint8_t kFlgNl = 1u << 5; // \r or \n

static inline bool is_unicode_ws(int32_t cp) {
    if (cp == 0x20 || (cp >= 0x09 && cp <= 0x0D)) {
        return true;
    }
    if (cp < 0x80) {
        return false;
    }
    return cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

static inline uint8_t classify_cp(int32_t cp) {
    uint8_t f = 0u;
    if (cp == '\r' || cp == '\n') {
        f |= kFlgNl | kFlgWs;
        return f;
    }
    if (cp < 0x80) {
        if (cp >= 'a' && cp <= 'z') {
            return kFlgL | kFlgLo;
        }
        if (cp >= 'A' && cp <= 'Z') {
            return kFlgL | kFlgU;
        }
        if (cp >= '0' && cp <= '9') {
            return kFlgN;
        }
        if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D)) {
            return kFlgWs;
        }
        return 0u;
    }
    if (is_unicode_ws(cp)) {
        f |= kFlgWs;
    }
    const utf8proc_category_t cat = utf8proc_category(cp);
    switch (cat) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LT:
        f |= kFlgL | kFlgU;
        break;
    case UTF8PROC_CATEGORY_LL:
        f |= kFlgL | kFlgLo;
        break;
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
        f |= kFlgL | kFlgU | kFlgLo;
        break;
    case UTF8PROC_CATEGORY_MN:
    case UTF8PROC_CATEGORY_MC:
    case UTF8PROC_CATEGORY_ME:
        f |= kFlgU | kFlgLo;
        break;
    case UTF8PROC_CATEGORY_ND:
    case UTF8PROC_CATEGORY_NL:
    case UTF8PROC_CATEGORY_NO:
        f |= kFlgN;
        break;
    default:
        break;
    }
    return f;
}

static void decode_utf8_spans(std::string_view text, std::vector<CpSpan> &out) {
    out.clear();
    out.reserve(text.size());
    const auto *p = reinterpret_cast<const uint8_t *>(text.data());
    const size_t n = text.size();
    size_t i = 0u;
    while (i < n) {
        if (p[i] < 0x80u) {
            const int32_t cp = int32_t(p[i]);
            out.push_back(CpSpan{cp, uint32_t(i), 1u, classify_cp(cp)});
            ++i;
            continue;
        }
        utf8proc_int32_t cp = 0;
        const utf8proc_ssize_t len = utf8proc_iterate(p + i, utf8proc_ssize_t(n - i), &cp);
        if (len <= 0 || cp < 0) {
            out.push_back(CpSpan{0xFFFD, uint32_t(i), 1u, 0u});
            ++i;
        } else {
            out.push_back(CpSpan{int32_t(cp), uint32_t(i), uint32_t(len), classify_cp(int32_t(cp))});
            i += size_t(len);
        }
    }
}

static inline bool is_prefix_ok(uint8_t flg) {
    return (flg & (kFlgNl | kFlgL | kFlgN)) == 0u;
}

static inline bool is_other(uint8_t flg) {
    return (flg & (kFlgWs | kFlgL | kFlgN)) == 0u;
}

// Match U* L+ greedily starting at index `p`; returns end index > p on match, else 0.
static inline size_t match_u_star_l_plus(const std::vector<CpSpan> &s, size_t p) {
    const size_t n = s.size();
    size_t q = p;
    while (q < n && (s[q].flags & kFlgU) != 0u) {
        ++q;
    }
    if (q < n && (s[q].flags & kFlgLo) != 0u) {
        size_t r = q + 1u;
        while (r < n && (s[r].flags & kFlgLo) != 0u) {
            ++r;
        }
        return r;
    }
    // Backtrack U* to the rightmost character in U ∩ L
    for (size_t k = q; k > p; --k) {
        if ((s[k - 1u].flags & kFlgLo) != 0u) {
            return k;
        }
    }
    return 0u;
}

// Match U+ L* greedily starting at index `p`; returns end index > p on match, else 0.
static inline size_t match_u_plus_l_star(const std::vector<CpSpan> &s, size_t p) {
    const size_t n = s.size();
    if (p >= n || (s[p].flags & kFlgU) == 0u) {
        return 0u;
    }
    size_t q = p + 1u;
    while (q < n && (s[q].flags & kFlgU) != 0u) {
        ++q;
    }
    size_t r = q;
    while (r < n && (s[r].flags & kFlgLo) != 0u) {
        ++r;
    }
    return r;
}

static size_t next_tekken_piece_end(const std::vector<CpSpan> &s, size_t i) {
    const size_t n = s.size();
    // Branch 1: [^\r\n\p{L}\p{N}]? U* L+
    if (is_prefix_ok(s[i].flags)) {
        const size_t e = match_u_star_l_plus(s, i + 1u);
        if (e > 0u) {
            return e;
        }
    }
    {
        const size_t e = match_u_star_l_plus(s, i);
        if (e > 0u) {
            return e;
        }
    }

    // Branch 2: [^\r\n\p{L}\p{N}]? U+ L*
    if (is_prefix_ok(s[i].flags)) {
        const size_t e = match_u_plus_l_star(s, i + 1u);
        if (e > 0u) {
            return e;
        }
    }
    {
        const size_t e = match_u_plus_l_star(s, i);
        if (e > 0u) {
            return e;
        }
    }

    // Branch 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
    if ((s[i].flags & kFlgN) != 0u) {
        size_t j = i + 1u;
        while (j < n && (s[j].flags & kFlgN) != 0u) {
            ++j;
        }
        const size_t d = j - i;
        const size_t rem = d % 3u;
        return i + ((rem == 0u) ? 3u : rem);
    }

    // Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        size_t j = i;
        bool matched = false;
        if (s[i].cp == ' ' && i + 1u < n && is_other(s[i + 1u].flags)) {
            j = i + 2u;
            matched = true;
        } else if (is_other(s[i].flags)) {
            j = i + 1u;
            matched = true;
        }
        if (matched) {
            while (j < n && is_other(s[j].flags)) {
                ++j;
            }
            while (j < n && (s[j].cp == '\r' || s[j].cp == '\n' || s[j].cp == '/')) {
                ++j;
            }
            return j;
        }
    }

    // Branch 6: \s*[\r\n]+
    if ((s[i].flags & kFlgWs) != 0u) {
        size_t j = i;
        size_t last_nl = 0u;
        bool saw_nl = false;
        while (j < n && (s[j].flags & kFlgWs) != 0u) {
            if ((s[j].flags & kFlgNl) != 0u) {
                last_nl = j;
                saw_nl = true;
            }
            ++j;
        }
        if (saw_nl) {
            return last_nl + 1u;
        }
        // Branch 7: \s+(?!\S)
        if (j == n) {
            return j;
        }
        if (j - i > 1u) {
            return j - 1u;
        }
        // Branch 8: \s+
        return j;
    }

    // Defensive fallback (should be unreachable as all codepoints are L, N, Ws, or Other)
    return i + 1u;
}

static bool has_valid_utf8_prefix(const std::string &buf, size_t &valid_len) {
    const size_t n = buf.size();
    size_t i = 0u;
    while (i < n) {
        const uint8_t b0 = uint8_t(buf[i]);
        if (b0 < 0x80u) {
            ++i;
            continue;
        }
        size_t need = 0u;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            need = 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            need = 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            need = 4u;
        } else {
            // Invalid leading byte -> emit replacement immediately
            valid_len = i;
            return false;
        }
        if (i + need > n) {
            // Check available continuation bytes; if already invalid, don't hold
            for (size_t k = 1u; i + k < n; ++k) {
                if ((uint8_t(buf[i + k]) & 0xC0u) != 0x80u) {
                    valid_len = i;
                    return false;
                }
            }
            // Genuine incomplete trailing UTF-8 sequence — hold in buffer!
            break;
        }
        bool ok = true;
        for (size_t k = 1u; k < need; ++k) {
            if ((uint8_t(buf[i + k]) & 0xC0u) != 0x80u) {
                ok = false;
                break;
            }
        }
        if (ok && need >= 3u) {
            const uint8_t b1 = uint8_t(buf[i + 1u]);
            if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u) || (b0 == 0xF0u && b1 < 0x90u) ||
                (b0 == 0xF4u && b1 >= 0x90u)) {
                ok = false;
            }
        }
        if (!ok) {
            valid_len = i;
            return false;
        }
        i += need;
    }
    valid_len = i;
    return true;
}

static std::string canonical_role(std::string_view r) {
    if (r == "developer") {
        return "system";
    }
    return std::string(r);
}

static bool msg_has_text_only_parts(const ChatMessage &m) {
    for (const auto &p : m.parts) {
        if (p.kind != ContentPart::Kind::Text) {
            return false;
        }
    }
    return true;
}

static std::string collect_text_from_msg(const ChatMessage &m) {
    if (m.parts.empty()) {
        return m.content;
    }
    std::string out;
    for (const auto &p : m.parts) {
        if (p.kind == ContentPart::Kind::Text) {
            out += p.text;
        }
    }
    return out;
}

} // namespace

std::string format_json_python_style(std::string_view raw_json) {
    if (raw_json.empty()) {
        return "{}";
    }
    yyjson_read_err err{};
    yyjson_doc *doc =
        yyjson_read_opts(const_cast<char *>(raw_json.data()), raw_json.size(), YYJSON_READ_NUMBER_AS_RAW, nullptr, &err);
    if (!doc) {
        return std::string(raw_json);
    }
    std::string out;
    out.reserve(raw_json.size() + 32u);
    write_yy_py_json(yyjson_doc_get_root(doc), out);
    yyjson_doc_free(doc);
    return out;
}

// ============================================================================
// NcTekkenTokenizer
// ============================================================================
void NcTekkenTokenizer::load_tekken_json(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("NcTekkenTokenizer: cannot open " + path);
    }
    const size_t fsz = size_t(f.tellg());
    f.seekg(0);
    std::string raw(fsz, '\0');
    f.read(raw.data(), std::streamsize(fsz));
    if (!f) {
        throw std::runtime_error("NcTekkenTokenizer: failed reading " + path);
    }

    yyjson_read_err err{};
    yyjson_doc *doc = yyjson_read_opts(raw.data(), raw.size(), YYJSON_READ_NOFLAG, nullptr, &err);
    if (!doc) {
        throw std::runtime_error("NcTekkenTokenizer: invalid JSON in " + path + ": " +
                                 (err.msg ? err.msg : "parse error"));
    }
    yyjson_val *root = yyjson_doc_get_root(doc);
    yyjson_val *cfg = yyjson_obj_get(root, "config");
    if (!cfg || !yyjson_is_obj(cfg)) {
        yyjson_doc_free(doc);
        throw std::runtime_error("NcTekkenTokenizer: missing config in " + path);
    }
    const uint32_t default_vocab = uint32_t(yyjson_get_uint(yyjson_obj_get(cfg, "default_vocab_size")));
    num_special_ = uint32_t(yyjson_get_uint(yyjson_obj_get(cfg, "default_num_special_tokens")));
    if (num_special_ == 0u) {
        num_special_ = kTekkenNumSpecial;
    }
    const uint32_t vocab_sz = (default_vocab > 0u) ? default_vocab : kTekkenVocabSize;

    yyjson_val *img_cfg = yyjson_obj_get(root, "image");
    if (img_cfg && yyjson_is_obj(img_cfg)) {
        if (yyjson_val *v = yyjson_obj_get(img_cfg, "image_patch_size")) {
            image_patch_size_ = uint32_t(yyjson_get_uint(v));
        }
        if (yyjson_val *v = yyjson_obj_get(img_cfg, "max_image_size")) {
            max_image_size_ = uint32_t(yyjson_get_uint(v));
        }
        if (yyjson_val *v = yyjson_obj_get(img_cfg, "spatial_merge_size")) {
            spatial_merge_size_ = uint32_t(yyjson_get_uint(v));
        }
    }

    id_to_piece_.assign(vocab_sz, {});
    is_control_.assign(vocab_sz, 0u);
    byte_to_id_.fill(-1);
    special_longest_.clear();

    // 1. Parse special tokens [0 .. num_special_-1]
    yyjson_val *spec_arr = yyjson_obj_get(root, "special_tokens");
    if (spec_arr && yyjson_is_arr(spec_arr)) {
        yyjson_arr_iter it = yyjson_arr_iter_with(spec_arr);
        yyjson_val *el = nullptr;
        while ((el = yyjson_arr_iter_next(&it)) != nullptr) {
            const uint32_t rank = uint32_t(yyjson_get_uint(yyjson_obj_get(el, "rank")));
            yyjson_val *ts = yyjson_obj_get(el, "token_str");
            yyjson_val *ic = yyjson_obj_get(el, "is_control");
            if (rank < num_special_ && ts && yyjson_is_str(ts)) {
                id_to_piece_[rank].assign(yyjson_get_str(ts), yyjson_get_len(ts));
                is_control_[rank] = (ic && yyjson_is_bool(ic) && yyjson_get_bool(ic)) ? 1u : 0u;
                if (!id_to_piece_[rank].empty()) {
                    special_longest_.emplace_back(id_to_piece_[rank], int32_t(rank));
                }
            }
        }
    }
    for (uint32_t i = 0u; i < num_special_; ++i) {
        if (id_to_piece_[i].empty()) {
            id_to_piece_[i] = "<SPECIAL_" + std::to_string(i) + ">";
            is_control_[i] = 1u;
        }
    }
    std::sort(special_longest_.begin(), special_longest_.end(),
              [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });

    // 2. Parse BPE vocab ranks [0 .. vocab_sz - num_special_ - 1] -> token IDs [num_special_ .. vocab_sz - 1]
    yyjson_val *voc_arr = yyjson_obj_get(root, "vocab");
    if (!voc_arr || !yyjson_is_arr(voc_arr)) {
        yyjson_doc_free(doc);
        throw std::runtime_error("NcTekkenTokenizer: missing vocab array in " + path);
    }
    const uint32_t max_bpe = vocab_sz - num_special_;
    std::vector<uint32_t> piece_off(max_bpe, 0u);
    std::vector<uint32_t> piece_len(max_bpe, 0u);
    std::vector<uint8_t> piece_seen(max_bpe, 0u);
    piece_arena_.clear();
    piece_arena_.reserve(size_t(max_bpe) * 8u);

    {
        yyjson_arr_iter it = yyjson_arr_iter_with(voc_arr);
        yyjson_val *el = nullptr;
        while ((el = yyjson_arr_iter_next(&it)) != nullptr) {
            const uint32_t rank = uint32_t(yyjson_get_uint(yyjson_obj_get(el, "rank")));
            if (rank >= max_bpe) {
                continue;
            }
            yyjson_val *tb = yyjson_obj_get(el, "token_bytes");
            if (!tb || !yyjson_is_str(tb)) {
                continue;
            }
            std::string bytes = decode_base64(std::string_view(yyjson_get_str(tb), yyjson_get_len(tb)));
            const uint32_t tid = num_special_ + rank;
            if (bytes.size() == 1u) {
                byte_to_id_[uint8_t(bytes[0])] = int32_t(tid);
            }
            piece_off[rank] = uint32_t(piece_arena_.size());
            piece_len[rank] = uint32_t(bytes.size());
            piece_seen[rank] = 1u;
            piece_arena_.append(bytes);
            id_to_piece_[tid] = std::move(bytes);
        }
    }
    yyjson_doc_free(doc);

    bytes_to_rank_.clear();
    bytes_to_rank_.reserve(size_t(max_bpe) * 2u);
    const char *base = piece_arena_.data();
    for (uint32_t rank = 0u; rank < max_bpe; ++rank) {
        if (piece_seen[rank]) {
            bytes_to_rank_.emplace(std::string_view(base + piece_off[rank], piece_len[rank]), rank);
        }
    }
}

void NcTekkenTokenizer::bpe_encode_piece(std::string_view piece, std::vector<int32_t> &out) const {
    const size_t n = piece.size();
    if (n == 0u) {
        return;
    }
    // Fast path: whole piece already in vocab!
    {
        auto it = bytes_to_rank_.find(piece);
        if (it != bytes_to_rank_.end()) {
            out.push_back(int32_t(num_special_ + it->second));
            return;
        }
    }
    if (n == 1u) {
        out.push_back(byte_to_id_[uint8_t(piece[0])]);
        return;
    }

    // Exact Tiktoken BPE merge:
    // For small pieces (n <= 64, >99.9% of words), inline O(n^2) linked-array beats heap overhead!
    // For large pieces (n > 64), O(n log n) min-heap over doubly-linked parts avoids quadratic blowup!
    constexpr uint32_t kInf = std::numeric_limits<uint32_t>::max();
    auto pair_rank = [&](uint32_t start, uint32_t end) -> uint32_t {
        auto it = bytes_to_rank_.find(piece.substr(start, end - start));
        return (it != bytes_to_rank_.end()) ? it->second : kInf;
    };

    if (n <= 64u) {
        uint32_t starts[65];
        uint32_t ranks[65];
        size_t len = n;
        for (size_t i = 0u; i <= n; ++i) {
            starts[i] = uint32_t(i);
        }
        for (size_t i = 0u; i + 1u < n; ++i) {
            ranks[i] = pair_rank(starts[i], starts[i + 2u]);
        }
        ranks[n - 1u] = kInf;
        ranks[n] = kInf;

        while (len > 1u) {
            uint32_t best_r = kInf;
            size_t best_i = 0u;
            for (size_t i = 0u; i + 1u < len; ++i) {
                if (ranks[i] < best_r) {
                    best_r = ranks[i];
                    best_i = i;
                }
            }
            if (best_r == kInf) {
                break;
            }
            // Merge parts[best_i] and parts[best_i + 1]
            for (size_t j = best_i + 1u; j < len; ++j) {
                starts[j] = starts[j + 1u];
                ranks[j] = ranks[j + 1u];
            }
            --len;
            ranks[best_i] = (best_i + 1u < len) ? pair_rank(starts[best_i], starts[best_i + 2u]) : kInf;
            if (best_i > 0u) {
                ranks[best_i - 1u] = pair_rank(starts[best_i - 1u], starts[best_i + 1u]);
            }
        }
        for (size_t i = 0u; i < len; ++i) {
            const std::string_view sub = piece.substr(starts[i], starts[i + 1u] - starts[i]);
            auto it = bytes_to_rank_.find(sub);
            if (it != bytes_to_rank_.end()) {
                out.push_back(int32_t(num_special_ + it->second));
            } else {
                for (unsigned char c : sub) {
                    out.push_back(byte_to_id_[c]);
                }
            }
        }
        return;
    }

    // O(L log L) min-heap over doubly-linked list for arbitrarily long tokens (e.g., long base64/code runs!)
    struct Node {
        uint32_t start;
        uint32_t end;
        int32_t prev;
        int32_t next;
        uint32_t ver;
        bool alive;
    };
    std::vector<Node> nodes(n);
    for (size_t i = 0u; i < n; ++i) {
        nodes[i] = Node{uint32_t(i), uint32_t(i + 1u), int32_t(i) - 1, (i + 1u < n) ? int32_t(i + 1u) : -1, 0u, true};
    }
    struct Cand {
        uint32_t rank;
        uint32_t pos; // start byte offset for deterministic left-most tie-breaking
        int32_t left;
        uint32_t lver;
        uint32_t rver;
        bool operator>(const Cand &o) const {
            if (rank != o.rank) {
                return rank > o.rank;
            }
            return pos > o.pos;
        }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
    for (size_t i = 0u; i + 1u < n; ++i) {
        const uint32_t r = pair_rank(nodes[i].start, nodes[i + 1u].end);
        if (r != kInf) {
            pq.push(Cand{r, nodes[i].start, int32_t(i), 0u, 0u});
        }
    }
    while (!pq.empty()) {
        const Cand c = pq.top();
        pq.pop();
        Node &ln = nodes[size_t(c.left)];
        if (!ln.alive || ln.ver != c.lver || ln.next < 0) {
            continue;
        }
        const int32_t ri = ln.next;
        Node &rn = nodes[size_t(ri)];
        if (!rn.alive || rn.ver != c.rver) {
            continue;
        }
        // Merge ln + rn
        ln.end = rn.end;
        ln.next = rn.next;
        ++ln.ver;
        rn.alive = false;
        if (ln.next >= 0) {
            nodes[size_t(ln.next)].prev = c.left;
            const uint32_t nr = pair_rank(ln.start, nodes[size_t(ln.next)].end);
            if (nr != kInf) {
                pq.push(Cand{nr, ln.start, c.left, ln.ver, nodes[size_t(ln.next)].ver});
            }
        }
        if (ln.prev >= 0) {
            const int32_t pi = ln.prev;
            const uint32_t pr = pair_rank(nodes[size_t(pi)].start, ln.end);
            if (pr != kInf) {
                pq.push(Cand{pr, nodes[size_t(pi)].start, pi, nodes[size_t(pi)].ver, ln.ver});
            }
        }
    }
    for (int32_t cur = 0; cur >= 0; cur = nodes[size_t(cur)].next) {
        const std::string_view sub = piece.substr(nodes[size_t(cur)].start, nodes[size_t(cur)].end - nodes[size_t(cur)].start);
        auto it = bytes_to_rank_.find(sub);
        if (it != bytes_to_rank_.end()) {
            out.push_back(int32_t(num_special_ + it->second));
        } else {
            for (unsigned char c : sub) {
                out.push_back(byte_to_id_[c]);
            }
        }
    }
}

void NcTekkenTokenizer::encode_ordinary_into(std::string_view text, std::vector<int32_t> &out) const {
    if (text.empty()) {
        return;
    }
    std::vector<CpSpan> spans;
    decode_utf8_spans(text, spans);
    const size_t n = spans.size();
    size_t i = 0u;
    while (i < n) {
        const size_t j = next_tekken_piece_end(spans, i);
        const uint32_t b0 = spans[i].byte_off;
        const uint32_t b1 = spans[j - 1u].byte_off + spans[j - 1u].byte_len;
        bpe_encode_piece(text.substr(b0, b1 - b0), out);
        i = j;
    }
}

std::vector<int32_t> NcTekkenTokenizer::encode_ordinary(std::string_view text) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3u + 8u);
    encode_ordinary_into(text, out);
    return out;
}

std::vector<int32_t> NcTekkenTokenizer::encode(std::string_view text, bool add_bos, bool add_eos,
                                               bool allow_special) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3u + 8u);
    if (add_bos) {
        out.push_back(kTokBos);
    }
    if (!allow_special) {
        encode_ordinary_into(text, out);
    } else {
        size_t pos = 0u;
        size_t ord_start = 0u;
        while (pos < text.size()) {
            bool matched = false;
            if (text[pos] == '[' || text[pos] == '<') {
                for (const auto &sp : special_longest_) {
                    if (sp.first.size() <= text.size() - pos &&
                        std::memcmp(text.data() + pos, sp.first.data(), sp.first.size()) == 0) {
                        if (pos > ord_start) {
                            encode_ordinary_into(text.substr(ord_start, pos - ord_start), out);
                        }
                        out.push_back(sp.second);
                        pos += sp.first.size();
                        ord_start = pos;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                ++pos;
            }
        }
        if (pos > ord_start) {
            encode_ordinary_into(text.substr(ord_start, pos - ord_start), out);
        }
    }
    if (add_eos) {
        out.push_back(kTokEos);
    }
    return out;
}

std::string NcTekkenTokenizer::decode_token(int32_t id, bool render_special) const {
    if (id < 0 || size_t(id) >= id_to_piece_.size()) {
        return {};
    }
    if (uint32_t(id) < num_special_ && !render_special) {
        return {};
    }
    return id_to_piece_[size_t(id)];
}

std::string NcTekkenTokenizer::decode(const std::vector<int32_t> &ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 4u);
    for (int32_t id : ids) {
        if (id < 0 || size_t(id) >= id_to_piece_.size()) {
            continue;
        }
        if (skip_special && uint32_t(id) < num_special_) {
            continue;
        }
        out += id_to_piece_[size_t(id)];
    }
    return out;
}

ImageGridDim NcTekkenTokenizer::compute_image_grid(uint32_t img_w, uint32_t img_h) const {
    if (img_w == 0u || img_h == 0u) {
        throw std::invalid_argument("Invalid zero image dimension");
    }
    uint32_t w = img_w;
    uint32_t h = img_h;
    const double ratio = std::max(double(h) / double(max_image_size_), double(w) / double(max_image_size_));
    if (ratio > 1.0) {
        // Match Python `round()` (round half to even)
        w = uint32_t(std::max<long long>(std::llrint(double(w) / ratio), 1ll));
        h = uint32_t(std::max<long long>(std::llrint(double(h) / ratio), 1ll));
    }
    const uint32_t div = image_patch_size_ * spatial_merge_size_; // 14 * 2 = 28
    ImageGridDim d{};
    d.w_toks = (w - 1u) / div + 1u;
    d.h_toks = (h - 1u) / div + 1u;
    return d;
}

// ============================================================================
// Exact `mistral_common` InstructTokenizerV15 Chat Template Encoder
// ============================================================================
ChatEncodedPrompt encode_nc_chat_tokens(const NcTekkenTokenizer &tok, const std::vector<ChatMessage> &raw_messages,
                                        const std::vector<ToolSpec> &tools, const ChatTemplateOptions &opts,
                                        const std::vector<ImageGridDim> &image_grids) {
    // 1. Validate `reasoning_effort` strictly against `tekken.json` `model_settings_builder`
    const std::string effort = opts.reasoning_effort.empty() ? std::string("high") : opts.reasoning_effort;
    if (effort != "low" && effort != "high" && effort != "max") {
        throw std::invalid_argument("reasoning_effort should be one of ['low', 'high', 'max'], got " + effort + ".");
    }

    // 2. Exact `InstructRequestNormalizerV15` message aggregation:
    //    - Map `developer` -> `system`
    //    - Keep each `system` message as its own `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` block
    //    - Merge consecutive `user` messages (joining text with "\n\n", or preserving multipart chunks)
    //    - Merge consecutive `assistant` messages
    //    - Reorder consecutive `tool` messages by `latest_call_ids` order from preceding assistant tool_calls
    std::vector<ChatMessage> msgs;
    std::vector<std::string> latest_call_ids;
    size_t idx = 0u;
    while (idx < raw_messages.size()) {
        const std::string role = canonical_role(raw_messages[idx].role);
        size_t end = idx + 1u;
        while (end < raw_messages.size() && canonical_role(raw_messages[end].role) == role) {
            ++end;
        }
        if (role == "system") {
            for (size_t k = idx; k < end; ++k) {
                ChatMessage m = raw_messages[k];
                m.role = "system";
                msgs.push_back(std::move(m));
            }
        } else if (role == "user") {
            ChatMessage agg;
            agg.role = "user";
            bool has_non_text = false;
            for (size_t k = idx; k < end; ++k) {
                if (!raw_messages[k].parts.empty() && !msg_has_text_only_parts(raw_messages[k])) {
                    has_non_text = true;
                }
                if (raw_messages[k].cache_control) {
                    agg.cache_control = true;
                }
            }
            if (!has_non_text) {
                for (size_t k = idx; k < end; ++k) {
                    const std::string t = collect_text_from_msg(raw_messages[k]);
                    if (k > idx && !agg.content.empty() && !t.empty()) {
                        agg.content += "\n\n";
                    }
                    agg.content += t;
                }
            } else {
                for (size_t k = idx; k < end; ++k) {
                    if (raw_messages[k].parts.empty()) {
                        if (!raw_messages[k].content.empty()) {
                            ContentPart cp;
                            cp.kind = ContentPart::Kind::Text;
                            cp.text = raw_messages[k].content;
                            cp.cache_control = raw_messages[k].cache_control;
                            agg.parts.push_back(std::move(cp));
                        }
                    } else {
                        for (const auto &p : raw_messages[k].parts) {
                            agg.parts.push_back(p);
                        }
                    }
                }
            }
            msgs.push_back(std::move(agg));
        } else if (role == "assistant") {
            ChatMessage agg;
            agg.role = "assistant";
            for (size_t k = idx; k < end; ++k) {
                const auto &m = raw_messages[k];
                if (!m.reasoning_content.empty()) {
                    if (!agg.reasoning_content.empty()) {
                        agg.reasoning_content += "\n\n";
                    }
                    agg.reasoning_content += m.reasoning_content;
                }
                if (m.parts.empty()) {
                    if (!m.content.empty()) {
                        if (!agg.content.empty()) {
                            agg.content += "\n\n";
                        }
                        agg.content += m.content;
                    }
                } else {
                    for (const auto &p : m.parts) {
                        agg.parts.push_back(p);
                    }
                }
                for (const auto &tc : m.tool_calls) {
                    agg.tool_calls.push_back(tc);
                    if (!tc.id.empty()) {
                        latest_call_ids.push_back(tc.id);
                    }
                }
                if (m.prefix) {
                    agg.prefix = true;
                }
                if (m.cache_control) {
                    agg.cache_control = true;
                }
            }
            msgs.push_back(std::move(agg));
        } else if (role == "tool") {
            std::vector<std::pair<size_t, ChatMessage>> tmsgs;
            tmsgs.reserve(end - idx);
            for (size_t k = idx; k < end; ++k) {
                ChatMessage m = raw_messages[k];
                m.role = "tool";
                tmsgs.emplace_back(k - idx, std::move(m));
            }
            if (!latest_call_ids.empty()) {
                auto rank_of = [&](const std::string &cid) -> size_t {
                    for (size_t ci = 0u; ci < latest_call_ids.size(); ++ci) {
                        if (latest_call_ids[ci] == cid) {
                            return ci;
                        }
                    }
                    return std::numeric_limits<size_t>::max();
                };
                std::stable_sort(tmsgs.begin(), tmsgs.end(), [&](const auto &a, const auto &b) {
                    const size_t ra = rank_of(a.second.tool_call_id);
                    const size_t rb = rank_of(b.second.tool_call_id);
                    if (ra != rb) {
                        return ra < rb;
                    }
                    return a.first < b.first;
                });
            }
            for (auto &tm : tmsgs) {
                msgs.push_back(std::move(tm.second));
            }
            latest_call_ids.clear();
        }
        idx = end;
    }

    // If no user message exists, insert an empty user message at end (or start if empty)
    int first_user_idx = -1;
    int last_user_idx = -1;
    for (size_t i = 0u; i < msgs.size(); ++i) {
        if (msgs[i].role == "user") {
            if (first_user_idx < 0) {
                first_user_idx = int(i);
            }
            last_user_idx = int(i);
        }
    }
    if (first_user_idx < 0) {
        ChatMessage empty_u;
        empty_u.role = "user";
        msgs.push_back(std::move(empty_u));
        first_user_idx = int(msgs.size() - 1u);
        last_user_idx = first_user_idx;
    }

    // Build `[AVAILABLE_TOOLS]` JSON string (exact `mistral_common` `tool.model_dump(exclude={"function": {"strict": True}})`!)
    std::string tools_json;
    if (!tools.empty()) {
        tools_json.push_back('[');
        for (size_t ti = 0u; ti < tools.size(); ++ti) {
            if (ti > 0u) {
                tools_json += ", ";
            }
            const auto &t = tools[ti];
            tools_json += "{\"type\": ";
            append_json_string_py(t.type.empty() ? std::string_view("function") : std::string_view(t.type), tools_json);
            tools_json += ", \"function\": {\"name\": ";
            append_json_string_py(t.name, tools_json);
            tools_json += ", \"description\": ";
            append_json_string_py(t.description, tools_json);
            tools_json += ", \"parameters\": ";
            if (t.parameters_json.empty()) {
                tools_json += "{}";
            } else {
                tools_json += format_json_python_style(t.parameters_json);
            }
            tools_json += "}}";
        }
        tools_json.push_back(']');
    }

    // Build `[MODEL_SETTINGS]` JSON string (top-level keys sorted alphabetically: `json_schema` < `reasoning_effort`!)
    std::string settings_json = "{";
    bool first_s = true;
    if (opts.has_json_schema && !opts.json_schema_json.empty()) {
        settings_json += "\"json_schema\": ";
        settings_json += format_json_python_style(opts.json_schema_json);
        first_s = false;
    }
    if (!first_s) {
        settings_json += ", ";
    }
    settings_json += "\"reasoning_effort\": ";
    append_json_string_py(effort, settings_json);
    settings_json.push_back('}');

    ChatEncodedPrompt res;
    res.tokens.reserve(512u);
    res.tokens.push_back(kTokBos);

    size_t img_cursor = 0u;
    auto push_image_tokens = [&](const ContentPart &part) {
        uint32_t wt = part.img_w_toks;
        uint32_t ht = part.img_h_toks;
        if ((wt == 0u || ht == 0u) && img_cursor < image_grids.size()) {
            wt = image_grids[img_cursor].w_toks;
            ht = image_grids[img_cursor].h_toks;
        }
        ++img_cursor;
        if (wt == 0u || ht == 0u) {
            throw std::invalid_argument("encode_nc_chat_tokens: missing image grid dimensions for image chunk");
        }
        const uint32_t start_off = uint32_t(res.tokens.size());
        for (uint32_t r = 0u; r < ht; ++r) {
            for (uint32_t c = 0u; c < wt; ++c) {
                res.tokens.push_back(kTokImg);
            }
            res.tokens.push_back((r + 1u < ht) ? kTokImgBreak : kTokImgEnd);
        }
        const uint32_t end_off = uint32_t(res.tokens.size());
        res.image_token_offsets.push_back(start_off);
        res.image_token_counts.push_back(wt * ht);
        res.image_span_lens.push_back(end_off - start_off);
        res.extra_checkpoints.push_back(end_off);
    };

    for (size_t mi = 0u; mi < msgs.size(); ++mi) {
        const auto &m = msgs[mi];
        if (m.role == "system") {
            res.tokens.push_back(kTokBeginSys);
            if (m.parts.empty()) {
                tok.encode_ordinary_into(m.content, res.tokens);
            } else {
                for (const auto &p : m.parts) {
                    if (p.kind == ContentPart::Kind::Text) {
                        tok.encode_ordinary_into(p.text, res.tokens);
                    }
                }
            }
            res.tokens.push_back(kTokEndSys);
            if (m.cache_control) {
                res.extra_checkpoints.push_back(uint32_t(res.tokens.size()));
            }
        } else if (m.role == "user") {
            if (int(mi) == first_user_idx) {
                if (!tools_json.empty()) {
                    res.tokens.push_back(kTokBeginTools);
                    tok.encode_ordinary_into(tools_json, res.tokens);
                    res.tokens.push_back(kTokEndTools);
                }
                res.tokens.push_back(kTokBeginSettings);
                tok.encode_ordinary_into(settings_json, res.tokens);
                res.tokens.push_back(kTokEndSettings);
                res.sys_end = uint32_t(res.tokens.size());
            }
            if (int(mi) == last_user_idx) {
                res.final_user_start = uint32_t(res.tokens.size());
            }
            res.tokens.push_back(kTokBeginInst);
            if (m.parts.empty()) {
                tok.encode_ordinary_into(m.content, res.tokens);
            } else {
                // Exact `InstructTokenizerV3._maybe_put_image_first` (when force_img_first=True):
                // If >= 2 parts, last is Image, and all preceding are Text, move trailing Image first!
                std::vector<const ContentPart *> ordered;
                ordered.reserve(m.parts.size());
                for (const auto &p : m.parts) {
                    ordered.push_back(&p);
                }
                if (ordered.size() >= 2u && ordered.back()->kind == ContentPart::Kind::Image) {
                    bool all_prev_text = true;
                    for (size_t k = 0u; k + 1u < ordered.size(); ++k) {
                        if (ordered[k]->kind != ContentPart::Kind::Text) {
                            all_prev_text = false;
                            break;
                        }
                    }
                    if (all_prev_text) {
                        const ContentPart *img_p = ordered.back();
                        ordered.pop_back();
                        ordered.insert(ordered.begin(), img_p);
                    }
                }
                for (const ContentPart *p : ordered) {
                    if (p->kind == ContentPart::Kind::Text) {
                        tok.encode_ordinary_into(p->text, res.tokens);
                    } else if (p->kind == ContentPart::Kind::Image) {
                        push_image_tokens(*p);
                    }
                    if (p->cache_control) {
                        res.extra_checkpoints.push_back(uint32_t(res.tokens.size()));
                    }
                }
            }
            res.tokens.push_back(kTokEndInst);
            if (m.cache_control) {
                res.extra_checkpoints.push_back(uint32_t(res.tokens.size()));
            }
        } else if (m.role == "assistant") {
            if (!m.reasoning_content.empty()) {
                res.tokens.push_back(kTokBeginThink);
                tok.encode_ordinary_into(m.reasoning_content, res.tokens);
                res.tokens.push_back(kTokEndThink);
            }
            if (!m.parts.empty()) {
                for (const auto &p : m.parts) {
                    if (p.kind == ContentPart::Kind::Think) {
                        res.tokens.push_back(kTokBeginThink);
                        tok.encode_ordinary_into(p.text, res.tokens);
                        if (p.think_closed) {
                            res.tokens.push_back(kTokEndThink);
                        }
                    } else if (p.kind == ContentPart::Kind::Text) {
                        tok.encode_ordinary_into(p.text, res.tokens);
                    }
                }
            } else if (!m.content.empty()) {
                tok.encode_ordinary_into(m.content, res.tokens);
            }
            for (const auto &tc : m.tool_calls) {
                res.tokens.push_back(kTokToolCalls);
                tok.encode_ordinary_into(tc.name, res.tokens);
                res.tokens.push_back(kTokArgs);
                const std::string fmt_args = format_json_python_style(tc.arguments_json.empty() ? "{}" : tc.arguments_json);
                tok.encode_ordinary_into(fmt_args, res.tokens);
            }
            if (!m.prefix) {
                res.tokens.push_back(kTokEos);
            }
            if (m.cache_control) {
                res.extra_checkpoints.push_back(uint32_t(res.tokens.size()));
            }
        } else if (m.role == "tool") {
            res.tokens.push_back(kTokBeginToolRes);
            if (m.parts.empty()) {
                tok.encode_ordinary_into(m.content, res.tokens);
            } else {
                for (const auto &p : m.parts) {
                    if (p.kind == ContentPart::Kind::Text) {
                        tok.encode_ordinary_into(p.text, res.tokens);
                    } else if (p.kind == ContentPart::Kind::Image) {
                        push_image_tokens(p);
                    }
                }
            }
            res.tokens.push_back(kTokEndToolRes);
            if (m.cache_control) {
                res.extra_checkpoints.push_back(uint32_t(res.tokens.size()));
            }
        }
    }

    // Deduplicate & sort strategic extra_checkpoints
    std::sort(res.extra_checkpoints.begin(), res.extra_checkpoints.end());
    res.extra_checkpoints.erase(std::unique(res.extra_checkpoints.begin(), res.extra_checkpoints.end()),
                                res.extra_checkpoints.end());
    return res;
}

// ============================================================================
// Streaming Token-ID-Aware Output Parser (`NcResponseParser`)
// ============================================================================
std::string make_mistral_call_id(uint64_t &rng_state) {
    static constexpr char kAlpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    std::string id(9u, 'a');
    for (size_t i = 0u; i < 9u; ++i) {
        uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= (z >> 31);
        id[i] = kAlpha[z % 62u];
    }
    return id;
}

NcResponseParser::NcResponseParser(const NcTekkenTokenizer &tok, uint64_t id_rng_seed, bool parse_tools)
    : tok_(tok), id_rng_(id_rng_seed ? id_rng_seed : 1ull), parse_tools_(parse_tools) {}

void NcResponseParser::flush_valid_utf8(std::string &buf, std::string &out) {
    while (!buf.empty()) {
        size_t vlen = 0u;
        const bool ok = has_valid_utf8_prefix(buf, vlen);
        if (vlen > 0u) {
            out.append(buf.data(), vlen);
            buf.erase(0u, vlen);
        }
        if (ok) {
            // Remaining bytes (if any) are a genuine incomplete trailing codepoint -> hold!
            break;
        }
        // Skip invalid byte and emit U+FFFD
        if (!buf.empty()) {
            out += "\xEF\xBF\xBD";
            buf.erase(0u, 1u);
        }
    }
}

void NcResponseParser::flush_remaining_utf8(std::string &buf, std::string &out) {
    flush_valid_utf8(buf, out);
    if (!buf.empty()) {
        // Incomplete codepoint truncated by max_tokens/EOS -> replace cleanly so JSON/SSE is ALWAYS strict UTF-8!
        out += "\xEF\xBF\xBD";
        buf.clear();
    }
}

void NcResponseParser::emit_tool_header_if_needed(NcStreamDelta &delta) {
    if (tool_header_emitted_) {
        return;
    }
    tool_header_emitted_ = true;
    current_tool_id_ = tool_call_id_buf_.empty() ? make_mistral_call_id(id_rng_) : tool_call_id_buf_;
    tool_call_id_buf_.clear();
    delta.has_tool_delta = true;
    delta.tool_index = int(tool_calls_.size());
    delta.tool_id = current_tool_id_;
    delta.tool_name = tool_name_buf_;
}

void NcResponseParser::close_active_tool(NcStreamDelta &delta) {
    if (mode_ == Mode::ToolArgs) {
        std::string tail;
        flush_remaining_utf8(tool_args_utf8_buf_, tail);
        if (!tail.empty()) {
            current_tool_args_ += tail;
            delta.has_tool_delta = true;
            delta.tool_index = int(tool_calls_.size());
            delta.tool_args_delta += tail;
        }
        if (!tool_name_buf_.empty()) {
            ToolCall tc;
            tc.id = current_tool_id_.empty() ? make_mistral_call_id(id_rng_) : current_tool_id_;
            tc.name = tool_name_buf_;
            tc.arguments_json = current_tool_args_.empty() ? "{}" : current_tool_args_;
            tool_calls_.push_back(std::move(tc));
        }
    }
    // If truncated mid-ToolName or mid-ToolCallId (e.g. max_tokens cut), drop incomplete header with 0 tag leak!
    tool_name_buf_.clear();
    tool_call_id_buf_.clear();
    tool_args_utf8_buf_.clear();
    current_tool_id_.clear();
    current_tool_args_.clear();
    tool_header_emitted_ = false;
}

NcStreamDelta NcResponseParser::push_token(int32_t tok_id) {
    NcStreamDelta delta;
    if (tok_id == kTokEos) {
        saw_eos_ = true;
        return finish();
    }
    if (tok_id == kTokBeginThink) {
        if (mode_ == Mode::Content) {
            flush_remaining_utf8(utf8_buf_, delta.content_delta);
            full_content_ += delta.content_delta;
        }
        mode_ = Mode::Thinking;
        return delta;
    }
    if (tok_id == kTokEndThink) {
        if (mode_ == Mode::Thinking) {
            flush_remaining_utf8(utf8_buf_, delta.reasoning_delta);
            full_reasoning_ += delta.reasoning_delta;
        }
        mode_ = Mode::Content;
        return delta;
    }
    if (parse_tools_ && tok_id == kTokToolCalls) {
        if (mode_ == Mode::Content) {
            flush_remaining_utf8(utf8_buf_, delta.content_delta);
            full_content_ += delta.content_delta;
        } else if (mode_ == Mode::Thinking) {
            flush_remaining_utf8(utf8_buf_, delta.reasoning_delta);
            full_reasoning_ += delta.reasoning_delta;
        } else if (mode_ == Mode::ToolArgs || mode_ == Mode::ToolName || mode_ == Mode::ToolCallId) {
            close_active_tool(delta);
        }
        tool_name_buf_.clear();
        tool_call_id_buf_.clear();
        tool_args_utf8_buf_.clear();
        current_tool_id_.clear();
        current_tool_args_.clear();
        tool_header_emitted_ = false;
        mode_ = Mode::ToolName;
        return delta;
    }
    if (tok_id == kTokCallId && mode_ == Mode::ToolName) {
        mode_ = Mode::ToolCallId;
        return delta;
    }
    if (tok_id == kTokArgs && (mode_ == Mode::ToolName || mode_ == Mode::ToolCallId)) {
        mode_ = Mode::ToolArgs;
        emit_tool_header_if_needed(delta);
        return delta;
    }
    if (tok_.is_special(tok_id)) {
        // Ignore any stray control token without leaking raw bracket tags!
        return delta;
    }

    const std::string &piece = tok_.raw_piece(tok_id);
    if (piece.empty()) {
        return delta;
    }
    switch (mode_) {
    case Mode::Thinking:
        ++reasoning_tokens_;
        utf8_buf_ += piece;
        flush_valid_utf8(utf8_buf_, delta.reasoning_delta);
        full_reasoning_ += delta.reasoning_delta;
        break;
    case Mode::Content:
        utf8_buf_ += piece;
        flush_valid_utf8(utf8_buf_, delta.content_delta);
        full_content_ += delta.content_delta;
        break;
    case Mode::ToolName:
        tool_name_buf_ += piece;
        break;
    case Mode::ToolCallId:
        tool_call_id_buf_ += piece;
        break;
    case Mode::ToolArgs: {
        emit_tool_header_if_needed(delta);
        tool_args_utf8_buf_ += piece;
        std::string ready;
        flush_valid_utf8(tool_args_utf8_buf_, ready);
        if (!ready.empty()) {
            current_tool_args_ += ready;
            delta.has_tool_delta = true;
            delta.tool_index = int(tool_calls_.size());
            delta.tool_args_delta += ready;
        }
        break;
    }
    }
    return delta;
}

NcStreamDelta NcResponseParser::finish() {
    NcStreamDelta delta;
    if (mode_ == Mode::Thinking) {
        flush_remaining_utf8(utf8_buf_, delta.reasoning_delta);
        full_reasoning_ += delta.reasoning_delta;
    } else if (mode_ == Mode::Content) {
        flush_remaining_utf8(utf8_buf_, delta.content_delta);
        full_content_ += delta.content_delta;
    } else if (mode_ == Mode::ToolArgs || mode_ == Mode::ToolName || mode_ == Mode::ToolCallId) {
        close_active_tool(delta);
    }
    mode_ = Mode::Content;
    return delta;
}

// ============================================================================
// CLI Parity Hook: `tt-lab nc-tekken-parity --tekken <path> [--render-prompt-json <file>]`
// ============================================================================
int run_nc_tekken_parity_cli(int argc, char **argv) {
    std::string tekken_path;
    std::string render_json_path;
    bool stdin_jsonl = false;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tekken" && i + 1 < argc) {
            tekken_path = argv[++i];
        } else if (a == "--render-prompt-json" && i + 1 < argc) {
            render_json_path = argv[++i];
        } else if (a == "--stdin-jsonl") {
            stdin_jsonl = true;
        }
    }

    if (tekken_path.empty()) {
        std::fprintf(stderr, "nc-tekken-parity requires --tekken <path/to/tekken.json>\n");
        return 2;
    }

    NcTekkenTokenizer tok;
    tok.load_tekken_json(tekken_path);

    auto process_one_json = [&](const std::string &body) {
        yyjson_read_err err{};
        yyjson_doc *doc =
            yyjson_read_opts(const_cast<char *>(body.data()), body.size(), YYJSON_READ_NUMBER_AS_RAW, nullptr, &err);
        if (!doc) {
            throw std::runtime_error(std::string("Invalid JSON: ") + (err.msg ? err.msg : "parse error"));
        }
        yyjson_val *root = yyjson_doc_get_root(doc);
        if (yyjson_val *raw_text = yyjson_obj_get(root, "raw_text")) {
            const std::string_view sv(yyjson_get_str(raw_text), yyjson_get_len(raw_text));
            const auto ids = tok.encode_ordinary(sv);
            std::printf("{\"token_ids\":[");
            for (size_t i = 0u; i < ids.size(); ++i) {
                std::printf("%s%d", (i ? "," : ""), ids[i]);
            }
            std::printf("]}\n");
            yyjson_doc_free(doc);
            return;
        }

        std::vector<ChatMessage> msgs;
        if (yyjson_val *marr = yyjson_obj_get(root, "messages"); marr && yyjson_is_arr(marr)) {
            yyjson_arr_iter it = yyjson_arr_iter_with(marr);
            yyjson_val *mv = nullptr;
            while ((mv = yyjson_arr_iter_next(&it)) != nullptr) {
                ChatMessage m;
                if (yyjson_val *r = yyjson_obj_get(mv, "role"); r && yyjson_is_str(r)) {
                    m.role.assign(yyjson_get_str(r), yyjson_get_len(r));
                }
                if (yyjson_val *tcid = yyjson_obj_get(mv, "tool_call_id"); tcid && yyjson_is_str(tcid)) {
                    m.tool_call_id.assign(yyjson_get_str(tcid), yyjson_get_len(tcid));
                }
                if (yyjson_val *rc = yyjson_obj_get(mv, "reasoning_content"); rc && yyjson_is_str(rc)) {
                    m.reasoning_content.assign(yyjson_get_str(rc), yyjson_get_len(rc));
                }
                if (yyjson_val *pf = yyjson_obj_get(mv, "prefix"); pf && yyjson_is_bool(pf)) {
                    m.prefix = yyjson_get_bool(pf);
                }
                if (yyjson_val *c = yyjson_obj_get(mv, "content")) {
                    if (yyjson_is_str(c)) {
                        m.content.assign(yyjson_get_str(c), yyjson_get_len(c));
                    } else if (yyjson_is_arr(c)) {
                        yyjson_arr_iter pit = yyjson_arr_iter_with(c);
                        yyjson_val *pv = nullptr;
                        while ((pv = yyjson_arr_iter_next(&pit)) != nullptr) {
                            yyjson_val *pt = yyjson_obj_get(pv, "type");
                            const std::string_view ptype =
                                (pt && yyjson_is_str(pt)) ? std::string_view(yyjson_get_str(pt), yyjson_get_len(pt))
                                                          : std::string_view();
                            ContentPart cp;
                            if (ptype == "thinking") {
                                cp.kind = ContentPart::Kind::Think;
                                if (yyjson_val *tv = yyjson_obj_get(pv, "thinking"); tv && yyjson_is_str(tv)) {
                                    cp.text.assign(yyjson_get_str(tv), yyjson_get_len(tv));
                                }
                                if (yyjson_val *cl = yyjson_obj_get(pv, "closed"); cl && yyjson_is_bool(cl)) {
                                    cp.think_closed = yyjson_get_bool(cl);
                                }
                            } else if (ptype == "image" || ptype == "image_url") {
                                cp.kind = ContentPart::Kind::Image;
                                uint32_t iw = 0u, ih = 0u;
                                if (yyjson_val *wv = yyjson_obj_get(pv, "width")) {
                                    iw = uint32_t(std::strtoul(yyjson_get_raw(wv), nullptr, 10));
                                }
                                if (yyjson_val *hv = yyjson_obj_get(pv, "height")) {
                                    ih = uint32_t(std::strtoul(yyjson_get_raw(hv), nullptr, 10));
                                }
                                if (iw > 0u && ih > 0u) {
                                    const ImageGridDim g = tok.compute_image_grid(iw, ih);
                                    cp.img_w_toks = g.w_toks;
                                    cp.img_h_toks = g.h_toks;
                                }
                            } else {
                                cp.kind = ContentPart::Kind::Text;
                                if (yyjson_val *tv = yyjson_obj_get(pv, "text"); tv && yyjson_is_str(tv)) {
                                    cp.text.assign(yyjson_get_str(tv), yyjson_get_len(tv));
                                }
                            }
                            m.parts.push_back(std::move(cp));
                        }
                    }
                }
                if (yyjson_val *tcs = yyjson_obj_get(mv, "tool_calls"); tcs && yyjson_is_arr(tcs)) {
                    yyjson_arr_iter tit = yyjson_arr_iter_with(tcs);
                    yyjson_val *tv = nullptr;
                    while ((tv = yyjson_arr_iter_next(&tit)) != nullptr) {
                        ToolCall tc;
                        if (yyjson_val *idv = yyjson_obj_get(tv, "id"); idv && yyjson_is_str(idv)) {
                            tc.id.assign(yyjson_get_str(idv), yyjson_get_len(idv));
                        }
                        yyjson_val *fn = yyjson_obj_get(tv, "function");
                        if (fn && yyjson_is_obj(fn)) {
                            if (yyjson_val *nv = yyjson_obj_get(fn, "name"); nv && yyjson_is_str(nv)) {
                                tc.name.assign(yyjson_get_str(nv), yyjson_get_len(nv));
                            }
                            if (yyjson_val *av = yyjson_obj_get(fn, "arguments")) {
                                if (yyjson_is_str(av)) {
                                    tc.arguments_json.assign(yyjson_get_str(av), yyjson_get_len(av));
                                } else {
                                    write_yy_py_json(av, tc.arguments_json);
                                }
                            }
                        }
                        m.tool_calls.push_back(std::move(tc));
                    }
                }
                msgs.push_back(std::move(m));
            }
        }

        std::vector<ToolSpec> tools;
        if (yyjson_val *tarr = yyjson_obj_get(root, "tools"); tarr && yyjson_is_arr(tarr)) {
            yyjson_arr_iter it = yyjson_arr_iter_with(tarr);
            yyjson_val *tv = nullptr;
            while ((tv = yyjson_arr_iter_next(&it)) != nullptr) {
                ToolSpec ts;
                if (yyjson_val *tp = yyjson_obj_get(tv, "type"); tp && yyjson_is_str(tp)) {
                    ts.type.assign(yyjson_get_str(tp), yyjson_get_len(tp));
                }
                yyjson_val *fn = yyjson_obj_get(tv, "function");
                if (fn && yyjson_is_obj(fn)) {
                    if (yyjson_val *nv = yyjson_obj_get(fn, "name"); nv && yyjson_is_str(nv)) {
                        ts.name.assign(yyjson_get_str(nv), yyjson_get_len(nv));
                    }
                    if (yyjson_val *dv = yyjson_obj_get(fn, "description"); dv && yyjson_is_str(dv)) {
                        ts.description.assign(yyjson_get_str(dv), yyjson_get_len(dv));
                        ts.has_description = true;
                    }
                    if (yyjson_val *pv = yyjson_obj_get(fn, "parameters")) {
                        write_yy_py_json(pv, ts.parameters_json);
                        ts.has_parameters = true;
                    }
                }
                tools.push_back(std::move(ts));
            }
        }

        ChatTemplateOptions opts;
        if (yyjson_val *re = yyjson_obj_get(root, "reasoning_effort"); re && yyjson_is_str(re)) {
            opts.reasoning_effort.assign(yyjson_get_str(re), yyjson_get_len(re));
        }
        if (yyjson_val *rf = yyjson_obj_get(root, "response_format"); rf && yyjson_is_obj(rf)) {
            yyjson_val *rft = yyjson_obj_get(rf, "type");
            const std::string_view rtype =
                (rft && yyjson_is_str(rft)) ? std::string_view(yyjson_get_str(rft), yyjson_get_len(rft))
                                            : std::string_view();
            if (rtype == "json_object") {
                opts.has_json_schema = true;
                opts.json_schema_json = "{\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}";
            } else if (rtype == "json_schema") {
                yyjson_val *js = yyjson_obj_get(rf, "json_schema");
                yyjson_val *sch = (js && yyjson_is_obj(js)) ? yyjson_obj_get(js, "schema") : nullptr;
                if (sch) {
                    opts.has_json_schema = true;
                    write_yy_py_json(sch, opts.json_schema_json);
                }
            }
        }

        const ChatEncodedPrompt enc = encode_nc_chat_tokens(tok, msgs, tools, opts);
        std::printf("{\"token_ids\":[");
        for (size_t i = 0u; i < enc.tokens.size(); ++i) {
            std::printf("%s%d", (i ? "," : ""), enc.tokens[i]);
        }
        std::printf("],\"rendered\":");
        std::string rendered = tok.decode(enc.tokens, false);
        std::string esc;
        append_json_string_py(rendered, esc);
        std::printf("%s}\n", esc.c_str());
        yyjson_doc_free(doc);
    };

    if (stdin_jsonl) {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty()) {
                process_one_json(line);
            }
        }
        return 0;
    }
    if (!render_json_path.empty()) {
        std::ifstream f(render_json_path);
        if (!f) {
            throw std::runtime_error("Cannot open " + render_json_path);
        }
        std::string body((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        process_one_json(body);
        return 0;
    }
    std::printf("[nc-tekken-parity] loaded %u vocab (%u special) from %s\n", tok.vocab_size(), tok.num_special_tokens(),
                tekken_path.c_str());
    return 0;
}

} // namespace nc
