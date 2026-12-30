// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Non-blocking HTTP/1.1 (`llhttp` v9.2.1 MIT) + RFC-8259 JSON (`yyjson` MIT) frontend helpers
// for `tt-lab nc-serve`:
//   - `>= 128 MiB` body limit, `Expect: 100-continue`, chunked transfer encoding, `X-Request-Id`
//     propagation/generation, `O(1)` send cursor `out_off`, immediate disconnect detection (`MSG_PEEK`).
//   - Crash / `std::terminate` signal handler printing full stack trace to stderr on fatal errors.
#pragma once

#include "../third_party/llhttp/include/llhttp.h"
#include "../third_party/yyjson/yyjson.h"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <execinfo.h>
#include <fcntl.h>
#include <memory>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <random>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace nc::serve {

static constexpr size_t kMaxHttpBodyBytes = 128ull * 1024ull * 1024ull; // 128 MiB (>= 64 MiB contract)
static constexpr size_t kMaxPendingQueue = 256u;

inline int64_t unix_epoch_sec() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

inline std::string utc_hms_now() {
    const std::time_t t = std::time(nullptr);
    std::tm g{};
    gmtime_r(&t, &g);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02dZ", g.tm_hour, g.tm_min, g.tm_sec);
    return std::string(buf);
}

inline uint64_t splitmix64_next(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

inline uint64_t draw_csprng_seed() {
    static std::atomic<uint64_t> counter{0u};
    std::random_device rd;
    uint64_t s = (uint64_t(rd()) << 32) ^ uint64_t(rd());
    s ^= uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    s ^= (counter.fetch_add(1u, std::memory_order_relaxed) + 1u) * 0x9e3779b97f4a7c15ull;
    return splitmix64_next(s);
}

inline uint64_t hash_seed_str(std::string_view raw) {
    int64_t iv = 0;
    const auto r = std::from_chars(raw.data(), raw.data() + raw.size(), iv);
    if (r.ec == std::errc() && r.ptr == raw.data() + raw.size()) {
        uint64_t u = uint64_t(iv) ^ 0x243f6a8885a308d3ull;
        return splitmix64_next(u);
    }
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : raw) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    return splitmix64_next(h);
}

inline std::string sanitize_utf8_str(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0u;
    while (i < s.size()) {
        const uint8_t b0 = uint8_t(s[i]);
        if (b0 < 0x80u) {
            out.push_back(char(b0));
            ++i;
            continue;
        }
        size_t need = 0u;
        uint32_t cp = 0u;
        if ((b0 & 0xE0u) == 0xC0u) {
            need = 2u;
            cp = b0 & 0x1Fu;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            need = 3u;
            cp = b0 & 0x0Fu;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            need = 4u;
            cp = b0 & 0x07u;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        bool ok = (i + need <= s.size());
        if (ok) {
            for (size_t k = 1u; k < need; ++k) {
                const uint8_t bk = uint8_t(s[i + k]);
                if ((bk & 0xC0u) != 0x80u) {
                    ok = false;
                    break;
                }
                cp = (cp << 6) | (bk & 0x3Fu);
            }
            if (ok) {
                if ((need == 2u && cp < 0x80u) || (need == 3u && (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu))) ||
                    (need == 4u && (cp < 0x10000u || cp > 0x10FFFFu))) {
                    ok = false;
                }
            }
        }
        if (ok) {
            out.append(s.data() + i, need);
            i += need;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out;
}

inline std::string json_escape_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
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
    return out;
}

inline std::string yy_val_to_json(yyjson_val *v) {
    if (!v) {
        return "null";
    }
    char *s = yyjson_val_write(v, YYJSON_WRITE_NOFLAG, nullptr);
    if (!s) {
        return "null";
    }
    std::string out(s);
    std::free(s);
    return out;
}

inline bool yy_as_double(yyjson_val *v, double &out) {
    if (!v) {
        return false;
    }
    if (yyjson_is_num(v)) {
        out = yyjson_get_num(v);
        return true;
    }
    if (yyjson_is_raw(v)) {
        const char *s = yyjson_get_raw(v);
        char *end = nullptr;
        const double d = std::strtod(s, &end);
        if (end && end != s) {
            out = d;
            return true;
        }
    }
    return false;
}

inline bool yy_as_int64_strict(yyjson_val *v, int64_t &out) {
    if (!v) {
        return false;
    }
    if (yyjson_is_sint(v)) {
        out = yyjson_get_sint(v);
        return true;
    }
    if (yyjson_is_uint(v)) {
        out = int64_t(yyjson_get_uint(v));
        return true;
    }
    if (yyjson_is_raw(v)) {
        const char *s = yyjson_get_raw(v);
        const size_t n = yyjson_get_len(v);
        int64_t val = 0;
        const auto r = std::from_chars(s, s + n, val);
        if (r.ec == std::errc() && r.ptr == s + n) {
            out = val;
            return true;
        }
    }
    return false;
}

inline std::string yy_as_string(yyjson_val *v) {
    if (!v || !yyjson_is_str(v)) {
        return {};
    }
    return std::string(yyjson_get_str(v), yyjson_get_len(v));
}

inline void crash_signal_handler(int sig) {
    void *frames[64];
    const int n = ::backtrace(frames, 64);
    const char *msg = "\n[FATAL] tt-lab nc-serve crashed with signal; stack trace:\n";
    const ssize_t ignored = ::write(STDERR_FILENO, msg, std::strlen(msg));
    (void)ignored;
    ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
    std::signal(sig, SIG_DFL);
    ::raise(sig);
}

inline void install_crash_handlers() {
    std::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = crash_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESETHAND;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGABRT, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGFPE, &sa, nullptr);
    sigaction(SIGILL, &sa, nullptr);
    std::set_terminate([]() {
        void *frames[64];
        const int n = ::backtrace(frames, 64);
        const char *msg = "\n[FATAL] tt-lab nc-serve std::terminate invoked; stack trace:\n";
        const ssize_t ignored = ::write(STDERR_FILENO, msg, std::strlen(msg));
        (void)ignored;
        ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
        std::_Exit(134);
    });
}

struct HttpRequest {
    std::string method;
    std::string url;
    std::string body;
    std::string x_request_id;
    bool keep_alive = true;
    bool expect_100 = false;
};

struct HttpConn {
    uint64_t conn_id = 0u;
    int fd = -1;
    llhttp_t parser{};
    llhttp_settings_t settings{};
    std::string cur_url;
    std::string cur_hdr_field;
    std::string cur_hdr_val;
    std::string cur_x_req_id;
    bool saw_hdr_val = false;
    std::string cur_body;
    bool cur_expect_100 = false;
    bool headers_done = false;
    bool body_too_large = false;
    bool parse_error = false;
    bool closed = false;
    bool close_after_write = false;
    bool in_flight = false;
    // Shared disconnect flag read by media pool & device engine threads!
    std::shared_ptr<std::atomic<bool>> active_disconnect_flag;

    // O(1) non-blocking write queue (`out_off` cursor avoids O(N^2) erase!)
    std::string out_buf;
    size_t out_off = 0u;

    std::vector<HttpRequest> ready_reqs;

    static constexpr size_t kMaxHeaderBytes = 64u * 1024u;

    void init(uint64_t id, int sock_fd) {
        conn_id = id;
        fd = sock_fd;
        llhttp_settings_init(&settings);
        settings.on_url = [](llhttp_t *p, const char *at, size_t len) -> int {
            auto *c = static_cast<HttpConn *>(p->data);
            if (c->cur_url.size() + len > kMaxHeaderBytes) {
                return HPE_USER;
            }
            c->cur_url.append(at, len);
            return 0;
        };
        settings.on_header_field = [](llhttp_t *p, const char *at, size_t len) -> int {
            auto *c = static_cast<HttpConn *>(p->data);
            if (c->saw_hdr_val) {
                c->finish_header();
            }
            if (c->cur_hdr_field.size() + len > kMaxHeaderBytes) {
                return HPE_USER;
            }
            c->cur_hdr_field.append(at, len);
            return 0;
        };
        settings.on_header_value = [](llhttp_t *p, const char *at, size_t len) -> int {
            auto *c = static_cast<HttpConn *>(p->data);
            c->saw_hdr_val = true;
            if (c->cur_hdr_val.size() + len > kMaxHeaderBytes) {
                return HPE_USER;
            }
            c->cur_hdr_val.append(at, len);
            return 0;
        };
        settings.on_header_value_complete = [](llhttp_t *p) -> int {
            static_cast<HttpConn *>(p->data)->finish_header();
            return 0;
        };
        settings.on_headers_complete = [](llhttp_t *p) -> int {
            auto *c = static_cast<HttpConn *>(p->data);
            if (!c->cur_hdr_field.empty()) {
                c->finish_header();
            }
            c->headers_done = true;
            if ((p->flags & F_CONTENT_LENGTH) && p->content_length > kMaxHttpBodyBytes) {
                c->body_too_large = true;
                return HPE_USER;
            }
            if (c->cur_expect_100) {
                c->queue_write("HTTP/1.1 100 Continue\r\n\r\n");
                c->flush_writes();
            }
            return 0;
        };
        settings.on_body = [](llhttp_t *p, const char *at, size_t len) -> int {
            auto *c = static_cast<HttpConn *>(p->data);
            if (c->cur_body.size() + len > kMaxHttpBodyBytes) {
                c->body_too_large = true;
                return HPE_USER;
            }
            c->cur_body.append(at, len);
            return 0;
        };
        settings.on_message_complete = [](llhttp_t *p) -> int {
            auto *c = static_cast<HttpConn *>(p->data);
            HttpRequest req;
            req.method = llhttp_method_name(llhttp_method_t(llhttp_get_method(p)));
            req.url = std::move(c->cur_url);
            req.body = std::move(c->cur_body);
            req.x_request_id = std::move(c->cur_x_req_id);
            req.keep_alive = (llhttp_should_keep_alive(p) != 0);
            req.expect_100 = c->cur_expect_100;
            c->cur_url.clear();
            c->cur_body.clear();
            c->cur_x_req_id.clear();
            c->cur_hdr_field.clear();
            c->cur_hdr_val.clear();
            c->saw_hdr_val = false;
            c->cur_expect_100 = false;
            c->headers_done = false;
            c->ready_reqs.push_back(std::move(req));
            return 0;
        };
        llhttp_init(&parser, HTTP_REQUEST, &settings);
        parser.data = this;
    }

    void finish_header() {
        auto ieq = [](std::string_view a, std::string_view b) {
            if (a.size() != b.size()) {
                return false;
            }
            for (size_t i = 0u; i < a.size(); ++i) {
                char ca = a[i], cb = b[i];
                if (ca >= 'A' && ca <= 'Z') {
                    ca = char(ca + ('a' - 'A'));
                }
                if (cb >= 'A' && cb <= 'Z') {
                    cb = char(cb + ('a' - 'A'));
                }
                if (ca != cb) {
                    return false;
                }
            }
            return true;
        };
        if (ieq(cur_hdr_field, "expect") && ieq(cur_hdr_val, "100-continue")) {
            cur_expect_100 = true;
        } else if (ieq(cur_hdr_field, "x-request-id")) {
            // Sanitize to safe printable ASCII (strip CR/LF)
            cur_x_req_id.clear();
            for (unsigned char ch : cur_hdr_val) {
                if (ch >= 0x20u && ch < 0x7Fu && cur_x_req_id.size() < 128u) {
                    cur_x_req_id.push_back(char(ch));
                }
            }
        }
        cur_hdr_field.clear();
        cur_hdr_val.clear();
        saw_hdr_val = false;
    }

    void mark_disconnected() {
        closed = true;
        if (active_disconnect_flag) {
            active_disconnect_flag->store(true, std::memory_order_relaxed);
        }
    }

    void queue_write(std::string_view data) {
        if (closed || data.empty()) {
            return;
        }
        if (out_off == out_buf.size()) {
            out_buf.clear();
            out_off = 0u;
        }
        out_buf.append(data.data(), data.size());
    }

    void queue_sse_end() {
        if (closed) {
            return;
        }
        queue_write("0\r\n\r\n");
        close_after_write = true;
        flush_writes();
    }

    bool has_pending_write() const { return out_off < out_buf.size(); }

    bool flush_writes() {
        while (out_off < out_buf.size()) {
            const ssize_t n =
                ::send(fd, out_buf.data() + out_off, out_buf.size() - out_off, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n > 0) {
                out_off += size_t(n);
            } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                break;
            } else {
                mark_disconnected();
                return false;
            }
        }
        if (out_off == out_buf.size()) {
            out_buf.clear();
            out_off = 0u;
            if (close_after_write) {
                if (fd >= 0) {
                    ::shutdown(fd, SHUT_WR);
                }
                closed = true;
            }
        }
        return !closed;
    }

    bool check_peer_alive() {
        if (closed || fd < 0) {
            return false;
        }
        char b = 0;
        const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) {
            mark_disconnected();
            return false;
        }
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            mark_disconnected();
            return false;
        }
        return true;
    }
};

inline std::string build_http_json_response(int status, const char *reason, std::string_view body,
                                            std::string_view req_id, bool keep_alive) {
    std::string hdr;
    hdr.reserve(256u + body.size());
    hdr += "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
    hdr += "Content-Type: application/json\r\n";
    hdr += "Access-Control-Allow-Origin: *\r\n";
    if (!req_id.empty()) {
        hdr += "X-Request-Id: ";
        hdr.append(req_id.data(), req_id.size());
        hdr += "\r\n";
    }
    hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    hdr += keep_alive ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n";
    hdr.append(body.data(), body.size());
    return hdr;
}

inline std::string build_http_error_response(int status, const char *reason, std::string_view msg,
                                             std::string_view req_id, const char *type = "invalid_request_error",
                                             bool keep_alive = false) {
    const std::string body =
        "{\"error\":{\"message\":" + json_escape_str(msg) + ",\"type\":" + json_escape_str(type) + "}}";
    return build_http_json_response(status, reason, body, req_id, keep_alive);
}

inline std::string build_sse_headers(std::string_view req_id) {
    std::string hdr = "HTTP/1.1 200 OK\r\n"
                      "Content-Type: text/event-stream\r\n"
                      "Cache-Control: no-cache\r\n"
                      "Access-Control-Allow-Origin: *\r\n";
    if (!req_id.empty()) {
        hdr += "X-Request-Id: ";
        hdr.append(req_id.data(), req_id.size());
        hdr += "\r\n";
    }
    hdr += "Transfer-Encoding: chunked\r\n"
           "Connection: close\r\n\r\n";
    return hdr;
}

inline std::string wrap_http_chunk(std::string_view payload) {
    if (payload.empty()) {
        return {};
    }
    char hex[32];
    const int n = std::snprintf(hex, sizeof(hex), "%zx\r\n", payload.size());
    std::string out;
    out.reserve(size_t(n) + payload.size() + 2u);
    out.append(hex, size_t(n));
    out.append(payload.data(), payload.size());
    out += "\r\n";
    return out;
}

} // namespace nc::serve
