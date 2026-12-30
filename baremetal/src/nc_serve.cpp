// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Production OpenAI-compatible HTTP/1.1 + SSE multimodal server (`tt-lab nc-serve`) on QuietBox 2.
#include "nc_serve.h"
#include "nc_serve_engine_dec.h"
#include "nc_serve_parse.h"

#include <arpa/inet.h>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace nc {
namespace {

std::atomic<bool> g_serve_stop{false};
int g_serve_wake_fd = -1;

void serve_signal_handler(int) {
    g_serve_stop.store(true, std::memory_order_release);
    if (g_serve_wake_fd >= 0) {
        const char b = 1;
        const ssize_t ignored = ::write(g_serve_wake_fd, &b, 1u);
        (void)ignored;
    }
}

void set_nonblocking_fd(int fd) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }
}

const char *http_reason(int status) {
    switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 422: return "Unprocessable Entity";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
    }
}

std::string strip_url_query(std::string_view url) {
    const size_t q = url.find('?');
    return std::string((q == std::string_view::npos) ? url : url.substr(0u, q));
}

struct RawHttpJob {
    uint64_t conn_id = 0u;
    uint64_t req_seq = 0u;
    EndpointKind ep = EndpointKind::ChatCompletions;
    bool is_tokenize = false;
    bool keep_alive = true;
    std::string body;
    std::shared_ptr<std::atomic<bool>> disconnect_flag;
};

class RequestPrepPool {
  public:
    RequestPrepPool(uint32_t n_threads, const NcTekkenTokenizer &tok, NcGrammarCache &gcache,
                    serve::VisionEmbedCache &vcache, NcServeEngine &engine, OutboundQueue &outq,
                    const ServeHealthSnapshot &health, const std::string &default_model)
        : tok_(tok),
          gcache_(gcache),
          vcache_(vcache),
          engine_(engine),
          outq_(outq),
          health_(health),
          default_model_(default_model),
          pool_(std::max<size_t>(1u, std::min<size_t>(n_threads, 16u))) {}

    void stop() { pool_.shutdown(); }

    void submit(RawHttpJob job) {
        auto sp = std::make_shared<RawHttpJob>(std::move(job));
        pool_.enqueue([this, sp]() { handle_job(*sp); });
    }

  private:
    void send_err(const RawHttpJob &job, int status, const std::string &msg,
                  const char *err_type = "invalid_request_error") {
        if (job.disconnect_flag && job.disconnect_flag->load(std::memory_order_acquire)) {
            return;
        }
        OutboundMsg m{};
        m.conn_id = job.conn_id;
        m.kind = OutboundMsg::Kind::HttpResponse;
        m.status = status;
        m.keep_alive = job.keep_alive && status < 500;
        m.payload = "{\"error\":{\"message\":";
        json_append_escaped(m.payload, msg);
        m.payload.append(",\"type\":\"");
        m.payload.append(err_type ? err_type : "invalid_request_error");
        m.payload.append("\"}}");
        outq_.push(std::move(m));
    }

    void handle_tokenize(const RawHttpJob &job) {
        ServeRequest req{};
        parse_serve_request(EndpointKind::ChatCompletions, job.body, default_model_, gcache_, req);
        const auto enc = encode_nc_chat_tokens(tok_, req.messages, req.tools, req.template_opts);
        std::string out = "{\"tokens\":[";
        for (size_t i = 0u; i < enc.tokens.size(); ++i) {
            if (i > 0u) {
                out.push_back(',');
            }
            out.append(std::to_string(enc.tokens[i]));
        }
        out.append("],\"count\":");
        out.append(std::to_string(enc.tokens.size()));
        out.push_back('}');
        OutboundMsg m{};
        m.conn_id = job.conn_id;
        m.kind = OutboundMsg::Kind::HttpResponse;
        m.status = 200;
        m.keep_alive = job.keep_alive;
        m.payload = std::move(out);
        outq_.push(std::move(m));
    }

    void handle_job(RawHttpJob &job) {
        if (job.disconnect_flag && job.disconnect_flag->load(std::memory_order_acquire)) {
            return;
        }
        try {
            if (job.is_tokenize) {
                handle_tokenize(job);
                return;
            }
            if (health_.faulted.load(std::memory_order_acquire)) {
                send_err(job, 503,
                         "Server is faulted after an unrecoverable device error: " + health_.get_fault_reason(),
                         "service_unavailable");
                return;
            }
            auto pr = std::make_unique<PreparedRequest>();
            parse_serve_request(job.ep, job.body, default_model_, gcache_, pr->req);
            pr->req.req_id = make_req_id(job.ep, job.req_seq);
            pr->req.conn_id = job.conn_id;
            pr->req.keep_alive = job.keep_alive;
            pr->req.disconnect_flag = job.disconnect_flag;

            if (job.ep == EndpointKind::Completions) {
                const auto ids = tok_.encode(pr->req.raw_prompt, /*add_bos=*/true, /*add_eos=*/false,
                                             /*allow_special=*/true);
                pr->prompt_tokens.reserve(ids.size() + 1u);
                for (int32_t id : ids) {
                    pr->prompt_tokens.push_back(uint32_t(id));
                }
                if (pr->prompt_tokens.empty()) {
                    pr->prompt_tokens.push_back(uint32_t(kTokBos));
                }
            } else {
                std::vector<ImageGridDim> grids;
                for (const auto &msg : pr->req.messages) {
                    for (const auto &part : msg.parts) {
                        if (part.kind != ContentPart::Kind::Image) {
                            continue;
                        }
                        if (pr->req.disconnected()) {
                            return;
                        }
                        serve::PreparedImage img =
                            serve::decode_and_prepare_image(part.image_url, vcache_, tok_.max_image_size());
                        grids.push_back(ImageGridDim{img.w_toks, img.h_toks});
                        pr->vision_embeds.push_back(img.embeds_bf16);
                        pr->images.push_back(std::move(img));
                    }
                }
                if (pr->req.disconnected()) {
                    return;
                }
                const auto enc = encode_nc_chat_tokens(tok_, pr->req.messages, pr->req.tools, pr->req.template_opts,
                                                       grids);
                pr->prompt_tokens.reserve(enc.tokens.size());
                for (int32_t id : enc.tokens) {
                    pr->prompt_tokens.push_back(uint32_t(id));
                }
                pr->sys_end = enc.sys_end;
                pr->image_tok_offsets = enc.image_token_offsets;
                pr->image_tok_counts = enc.image_token_counts;
                pr->image_span_lens = enc.image_span_lens;
                for (size_t im = 0u; im < pr->images.size() && im < enc.image_token_offsets.size(); ++im) {
                    pr->image_spans.push_back(ImageSpanTag{enc.image_token_offsets[im], enc.image_span_lens[im],
                                                           pr->images[im].hash.lo, pr->images[im].hash.hi});
                }
                std::vector<uint32_t> cks;
                if (enc.sys_end >= 64u && enc.sys_end < pr->prompt_tokens.size()) {
                    cks.push_back(enc.sys_end);
                }
                for (uint32_t c : enc.extra_checkpoints) {
                    if (c > 0u && c < pr->prompt_tokens.size()) {
                        cks.push_back(c);
                    }
                }
                for (uint32_t p = 16384u; p + 1024u < pr->prompt_tokens.size(); p += 16384u) {
                    uint32_t adj = p;
                    for (const auto &sp : pr->image_spans) {
                        if (adj > sp.offset && adj < sp.offset + sp.count) {
                            adj = sp.offset + sp.count;
                        }
                    }
                    if (adj < pr->prompt_tokens.size()) {
                        cks.push_back(adj);
                    }
                }
                std::sort(cks.begin(), cks.end());
                cks.erase(std::unique(cks.begin(), cks.end()), cks.end());
                pr->checkpoints = std::move(cks);
            }
            if (!pr->req.disconnected()) {
                engine_.enqueue(std::move(pr));
            }
        } catch (const std::exception &e) {
            send_err(job, 400, e.what());
        }
    }

    const NcTekkenTokenizer &tok_;
    NcGrammarCache &gcache_;
    serve::VisionEmbedCache &vcache_;
    NcServeEngine &engine_;
    OutboundQueue &outq_;
    const ServeHealthSnapshot &health_;
    std::string default_model_;
    serve::HostWorkerPool pool_;
};

int create_listen_socket(const std::string &host, uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        throw std::runtime_error("socket() failed");
    }
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    set_nonblocking_fd(fd);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (host.empty() || host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        throw std::runtime_error("Invalid listen host: " + host);
    }
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        const int e = errno;
        ::close(fd);
        throw std::runtime_error("bind(" + host + ":" + std::to_string(port) + ") failed: " + std::strerror(e));
    }
    if (::listen(fd, 512) != 0) {
        const int e = errno;
        ::close(fd);
        throw std::runtime_error("listen() failed: " + std::string(std::strerror(e)));
    }
    return fd;
}

void run_http_event_loop(int listen_fd, int wake_rfd, const NcServeConfig &cfg, int64_t created_unix,
                         const ServeHealthSnapshot &health, OutboundQueue &outq, RequestPrepPool &pool,
                         NcServeEngine &engine) {
    std::unordered_map<uint64_t, std::unique_ptr<serve::HttpConn>> conns;
    std::unordered_map<uint64_t, std::string> conn_xreq;
    uint64_t next_conn_id = 1u;
    uint64_t next_req_seq = 1u;
    std::vector<pollfd> pfds;
    std::vector<uint64_t> pfd_ids;
    std::vector<OutboundMsg> out_batch;

    auto dispatch_one = [&](serve::HttpConn &c, serve::HttpRequest &&req) {
        const std::string path = strip_url_query(req.url);
        if (req.method == "OPTIONS") {
            c.queue_write(serve::build_http_json_response(200, "OK", "{}", req.x_request_id, req.keep_alive));
            c.close_after_write = !req.keep_alive;
            c.flush_writes();
            return;
        }
        if (req.method == "GET" && (path == "/health" || path == "/healthz")) {
            const bool is_faulted = health.faulted.load(std::memory_order_acquire);
            const int status = is_faulted ? 503 : 200;
            c.queue_write(serve::build_http_json_response(status, http_reason(status), format_health_json(health),
                                                          req.x_request_id, req.keep_alive && !is_faulted));
            c.close_after_write = !req.keep_alive || is_faulted;
            c.flush_writes();
            return;
        }
        if (req.method == "GET" && path == "/v1/models") {
            c.queue_write(serve::build_http_json_response(200, "OK", format_models_json(cfg.model_id, created_unix),
                                                          req.x_request_id, req.keep_alive));
            c.close_after_write = !req.keep_alive;
            c.flush_writes();
            return;
        }
        if (req.method != "POST") {
            c.queue_write(
                serve::build_http_error_response(405, "Method Not Allowed", "Method not allowed", req.x_request_id));
            c.close_after_write = true;
            c.flush_writes();
            return;
        }
        EndpointKind ep = EndpointKind::ChatCompletions;
        bool is_tok = false;
        if (path == "/v1/chat/completions") {
            ep = EndpointKind::ChatCompletions;
        } else if (path == "/v1/completions") {
            ep = EndpointKind::Completions;
        } else if (path == "/v1/responses") {
            ep = EndpointKind::Responses;
        } else if (path == "/tokenize") {
            is_tok = true;
        } else {
            c.queue_write(serve::build_http_error_response(404, "Not Found", "Unknown endpoint: " + path,
                                                           req.x_request_id));
            c.close_after_write = true;
            c.flush_writes();
            return;
        }
        if (!is_tok && health.faulted.load(std::memory_order_acquire)) {
            std::string body = "{\"error\":{\"message\":";
            json_append_escaped(body, "Server is faulted after an unrecoverable device error: " +
                                          health.get_fault_reason());
            body.append(",\"type\":\"service_unavailable\"}}");
            c.queue_write(serve::build_http_json_response(503, "Service Unavailable", body, req.x_request_id, false));
            c.close_after_write = true;
            c.flush_writes();
            return;
        }
        c.in_flight = true;
        c.active_disconnect_flag = std::make_shared<std::atomic<bool>>(false);
        conn_xreq[c.conn_id] = req.x_request_id;
        RawHttpJob job{};
        job.conn_id = c.conn_id;
        job.req_seq = next_req_seq++;
        job.ep = ep;
        job.is_tokenize = is_tok;
        job.keep_alive = req.keep_alive && !req.expect_100;
        job.body = std::move(req.body);
        job.disconnect_flag = c.active_disconnect_flag;
        pool.submit(std::move(job));
    };

    bool fault_seen = false;
    std::chrono::steady_clock::time_point fault_seen_ts{};

    while (!g_serve_stop.load(std::memory_order_acquire)) {
        outq.drain(out_batch);
        for (auto &m : out_batch) {
            auto it = conns.find(m.conn_id);
            if (it == conns.end()) {
                continue;
            }
            serve::HttpConn &c = *it->second;
            const std::string &xrid = conn_xreq[m.conn_id];
            if (m.kind == OutboundMsg::Kind::HttpResponse) {
                c.in_flight = false;
                c.active_disconnect_flag.reset();
                c.queue_write(serve::build_http_json_response(m.status, http_reason(m.status), m.payload, xrid,
                                                              m.keep_alive));
                if (!m.keep_alive) {
                    c.close_after_write = true;
                }
                c.flush_writes();
                if (!c.closed && !c.close_after_write && !c.ready_reqs.empty()) {
                    auto next_r = std::move(c.ready_reqs.front());
                    c.ready_reqs.erase(c.ready_reqs.begin());
                    dispatch_one(c, std::move(next_r));
                }
            } else if (m.kind == OutboundMsg::Kind::SseStart) {
                c.queue_write(serve::build_sse_headers(xrid));
                c.flush_writes();
            } else if (m.kind == OutboundMsg::Kind::SseChunk) {
                c.queue_write(serve::wrap_http_chunk(m.payload));
                c.flush_writes();
            } else if (m.kind == OutboundMsg::Kind::SseEnd) {
                c.in_flight = false;
                c.active_disconnect_flag.reset();
                c.queue_sse_end();
            }
        }
        out_batch.clear();

        pfds.clear();
        pfd_ids.clear();
        pfds.push_back(pollfd{listen_fd, POLLIN, 0});
        pfds.push_back(pollfd{wake_rfd, POLLIN, 0});
        std::vector<uint64_t> dead_ids;
        bool any_abort = false;
        for (auto &kv : conns) {
            serve::HttpConn &c = *kv.second;
            if (c.in_flight && !c.check_peer_alive()) {
                any_abort = true;
            }
            if (c.closed || (c.close_after_write && !c.has_pending_write())) {
                if (c.active_disconnect_flag) {
                    c.active_disconnect_flag->store(true, std::memory_order_release);
                    any_abort = true;
                }
                dead_ids.push_back(kv.first);
                continue;
            }
            short ev = POLLIN;
            if (c.has_pending_write()) {
                ev = short(ev | POLLOUT);
            }
            pfds.push_back(pollfd{c.fd, ev, 0});
            pfd_ids.push_back(kv.first);
        }
        for (uint64_t id : dead_ids) {
            auto it = conns.find(id);
            if (it != conns.end() && it->second->fd >= 0) {
                ::close(it->second->fd);
                it->second->fd = -1;
            }
            conns.erase(id);
            conn_xreq.erase(id);
        }
        if (any_abort) {
            engine.notify();
        }
        if (health.faulted.load(std::memory_order_acquire)) {
            const auto now = std::chrono::steady_clock::now();
            if (!fault_seen) {
                fault_seen = true;
                fault_seen_ts = now;
                std::fprintf(stderr,
                             "[nc-serve] Fault latched (%s): /health returns 503, new requests fail fast 503; "
                             "fault_exit_delay_ms=%d\n",
                             health.get_fault_reason().c_str(), cfg.fault_exit_delay_ms);
                std::fflush(stderr);
            }
            if (cfg.fault_exit_delay_ms >= 0) {
                const int64_t elapsed_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - fault_seen_ts).count();
                bool any_pending_wr = false;
                for (const auto &kv : conns) {
                    if (kv.second->has_pending_write()) {
                        any_pending_wr = true;
                        break;
                    }
                }
                if (elapsed_ms >= int64_t(cfg.fault_exit_delay_ms) &&
                    (!any_pending_wr || elapsed_ms >= int64_t(cfg.fault_exit_delay_ms) + 500)) {
                    break;
                }
            }
        }

        const int pr = ::poll(pfds.data(), nfds_t(pfds.size()), 50);
        if (pr <= 0) {
            continue;
        }
        if (pfds[1].revents & POLLIN) {
            char drain_buf[256];
            while (::read(wake_rfd, drain_buf, sizeof(drain_buf)) > 0) {
            }
        }
        if (pfds[0].revents & POLLIN) {
            while (true) {
                const int cfd = ::accept(listen_fd, nullptr, nullptr);
                if (cfd < 0) {
                    break;
                }
                int one = 1;
                ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                set_nonblocking_fd(cfd);
                const uint64_t cid = next_conn_id++;
                auto conn = std::make_unique<serve::HttpConn>();
                conn->init(cid, cfd);
                conns.emplace(cid, std::move(conn));
            }
        }
        for (size_t i = 0u; i < pfd_ids.size(); ++i) {
            const short rev = pfds[i + 2u].revents;
            if (rev == 0) {
                continue;
            }
            auto it = conns.find(pfd_ids[i]);
            if (it == conns.end()) {
                continue;
            }
            serve::HttpConn &c = *it->second;
            if (rev & (POLLERR | POLLHUP | POLLNVAL)) {
                c.mark_disconnected();
                engine.notify();
                continue;
            }
            if (rev & POLLOUT) {
                c.flush_writes();
            }
            if ((rev & POLLIN) && !c.closed) {
                if (c.in_flight) {
                    if (!c.check_peer_alive()) {
                        engine.notify();
                    }
                    continue;
                }
                char rbuf[65536];
                while (!c.closed && !c.in_flight) {
                    const ssize_t n = ::recv(c.fd, rbuf, sizeof(rbuf), MSG_DONTWAIT);
                    if (n > 0) {
                        const llhttp_errno_t err = llhttp_execute(&c.parser, rbuf, size_t(n));
                        if (err != HPE_OK) {
                            if (c.body_too_large) {
                                c.queue_write(serve::build_http_error_response(413, "Payload Too Large",
                                                                               "Request body exceeds limit", ""));
                            } else {
                                c.queue_write(serve::build_http_error_response(400, "Bad Request",
                                                                               llhttp_errno_name(err), ""));
                            }
                            c.close_after_write = true;
                            c.flush_writes();
                            break;
                        }
                        while (!c.ready_reqs.empty() && !c.in_flight && !c.closed && !c.close_after_write) {
                            auto req = std::move(c.ready_reqs.front());
                            c.ready_reqs.erase(c.ready_reqs.begin());
                            dispatch_one(c, std::move(req));
                        }
                    } else if (n == 0) {
                        c.mark_disconnected();
                        break;
                    } else {
                        if (errno == EINTR) {
                            continue;
                        }
                        if (errno != EAGAIN && errno != EWOULDBLOCK) {
                            c.mark_disconnected();
                        }
                        break;
                    }
                }
            }
        }
    }
    for (auto &kv : conns) {
        if (kv.second->fd >= 0) {
            ::close(kv.second->fd);
        }
    }
}

} // namespace

int run_nc_serve_cli(int argc, char **argv) {
    NcServeConfig cfg{};
    if (const char *fed = std::getenv("TT_NC_FAULT_EXIT_DELAY_MS"); fed && *fed) {
        cfg.fault_exit_delay_ms = int(std::strtol(fed, nullptr, 10));
    }
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        const bool hv = (i + 1 < argc);
        if (a == "-h" || a == "--help") {
            std::printf("usage: tt-lab nc-serve [options]\n"
                        "  --host HOST               Bind address (default: 0.0.0.0)\n"
                        "  --port PORT               Listen port (default: 8000)\n"
                        "  --model-dir DIR           Directory containing .ttq archives (and fallback tekken.json)\n"
                        "  --hf-dir DIR              Hugging Face snapshot directory containing tekken.json\n"
                        "  --mode performance|accuracy  Weight precision preset (default: performance)\n"
                        "  --accuracy-mode           Alias for --mode accuracy (Tier 3 All-BFP8)\n"
                        "  --users N                 Maximum concurrent sequences (alias for --max-batch, default: 8)\n"
                        "  --kv-pages N              Cap active KV pool pages (>= 4, default: full runtime pool)\n"
                        "  --served-model-name NAME  Served model ID (aliases: --model-id, --model)\n"
                        "  --ttq PATH                Override backbone .ttq path\n"
                        "  --mtp-ttq PATH            Override MTP drafter .ttq path\n"
                        "  --draft-lmh-ttq PATH      Override BFP4 draft LM-head .ttq path\n"
                        "  --vision-ttq PATH         Override Pixtral ViT vision .ttq path\n"
                        "  --tekken PATH             Override tekken.json path\n"
                        "  --media-threads N         Host image prep worker threads (default: 4)\n"
                        "  --idle-stage1-sec N       Idle Stage 1 timeout in seconds (default: 5)\n"
                        "  --idle-stage2-sec N       Idle Stage 2 timeout in seconds (default: 30)\n"
                        "  --spec-r N                Override speculative verify width R in [0..4] (0=adaptive)\n"
                        "  --spec-r-batch N          Adaptive R for B>=2 when --spec-r 0 (2..4, default: 2)\n"
                        "  --prefill-quantum N       Max prefill tokens/turn while decoding active (default: 4096)\n"
                        "  --decode-steps-per-pf N   Decode steps per prefill turn when both active (default: 1)\n"
                        "  --decode-tail-max N       Max remaining tail tokens via DecodeB1 (0..256, default: 24)\n"
                        "  --fault-exit-delay-ms MS  Grace window before exit 2 on fatal device fault (default: 5000, <0=stay up)\n"
                        "  --no-mtp                  Disable MTP speculative decoding\n"
                        "  --no-vision               Disable on-device Pixtral ViT vision encoder\n"
                        "  --no-draft-bfp4           Use BFP8 target LM head for MTP drafting\n"
                        "  --no-prefix-cache         Disable CoW prefix caching\n");
            return 0;
        } else if (a == "--host" && hv) {
            cfg.host = argv[++i];
        } else if (a == "--port" && hv) {
            cfg.port = uint16_t(std::stoul(argv[++i]));
        } else if ((a == "--served-model-name" || a == "--model-id" || a == "--model") && hv) {
            cfg.model_id = argv[++i];
        } else if (a == "--model-dir" && hv) {
            cfg.model_dir = argv[++i];
        } else if (a == "--hf-dir" && hv) {
            cfg.hf_dir = argv[++i];
        } else if (a == "--mode" && hv) {
            cfg.mode = argv[++i];
            if (cfg.mode == "perf") {
                cfg.mode = "performance";
            }
        } else if (a == "--accuracy-mode") {
            cfg.mode = "accuracy";
        } else if (a == "--ttq" && hv) {
            cfg.ttq_path = argv[++i];
        } else if (a == "--mtp-ttq" && hv) {
            cfg.mtp_ttq_path = argv[++i];
        } else if (a == "--draft-lmh-ttq" && hv) {
            cfg.draft_lmh_ttq_path = argv[++i];
        } else if (a == "--vision-ttq" && hv) {
            cfg.vision_ttq_path = argv[++i];
        } else if (a == "--tekken" && hv) {
            cfg.tekken_path = argv[++i];
        } else if ((a == "--max-batch" || a == "--users") && hv) {
            cfg.max_batch = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--kv-pages" && hv) {
            cfg.kv_pages = uint32_t(std::stoul(argv[++i]));
            if (cfg.kv_pages < 4u) {
                std::fprintf(stderr, "Invalid --kv-pages %u (expected >= 4)\n", cfg.kv_pages);
                return 2;
            }
        } else if (a == "--media-threads" && hv) {
            cfg.media_threads = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--idle-stage1-sec" && hv) {
            cfg.idle_stage1_sec = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--idle-stage2-sec" && hv) {
            cfg.idle_stage2_sec = uint32_t(std::stoul(argv[++i]));
        } else if (a == "--spec-r" && hv) {
            cfg.spec_r = uint32_t(std::stoul(argv[++i]));
            if (cfg.spec_r > 4u) {
                std::fprintf(stderr, "Invalid --spec-r %u (expected 0..4)\n", cfg.spec_r);
                return 2;
            }
        } else if (a == "--spec-r-batch" && hv) {
            cfg.spec_r_batch = uint32_t(std::stoul(argv[++i]));
            if (cfg.spec_r_batch < 2u || cfg.spec_r_batch > 4u) {
                std::fprintf(stderr, "Invalid --spec-r-batch %u (expected 2..4)\n", cfg.spec_r_batch);
                return 2;
            }
        } else if (a == "--prefill-quantum" && hv) {
            cfg.prefill_quantum = uint32_t(std::stoul(argv[++i]));
            if (cfg.prefill_quantum < 256u || cfg.prefill_quantum > 32768u) {
                std::fprintf(stderr, "Invalid --prefill-quantum %u (expected 256..32768)\n", cfg.prefill_quantum);
                return 2;
            }
        } else if (a == "--decode-steps-per-pf" && hv) {
            cfg.decode_steps_per_pf = uint32_t(std::stoul(argv[++i]));
            if (cfg.decode_steps_per_pf == 0u || cfg.decode_steps_per_pf > 64u) {
                std::fprintf(stderr, "Invalid --decode-steps-per-pf %u (expected 1..64)\n", cfg.decode_steps_per_pf);
                return 2;
            }
        } else if (a == "--decode-tail-max" && hv) {
            cfg.decode_tail_max = uint32_t(std::stoul(argv[++i]));
            cfg.decode_tail_max_explicit = true;
            if (cfg.decode_tail_max > 256u) {
                std::fprintf(stderr, "Invalid --decode-tail-max %u (expected 0..256)\n", cfg.decode_tail_max);
                return 2;
            }
        } else if (a == "--fault-exit-delay-ms" && hv) {
            cfg.fault_exit_delay_ms = std::stoi(argv[++i]);
        } else if (a == "--no-mtp") {
            cfg.enable_mtp = false;
        } else if (a == "--no-vision") {
            cfg.enable_vision = false;
        } else if (a == "--no-draft-bfp4") {
            cfg.use_draft_bfp4 = false;
        } else if (a == "--no-prefix-cache") {
            cfg.enable_prefix_cache = false;
        } else {
            std::fprintf(stderr, "Unknown nc-serve option: %s\n", a.c_str());
            return 2;
        }
    }

    if (cfg.mode != "performance" && cfg.mode != "accuracy") {
        std::fprintf(stderr, "Invalid --mode '%s' (expected 'performance' or 'accuracy')\n", cfg.mode.c_str());
        return 2;
    }
    const bool acc_mode = (cfg.mode == "accuracy");
    namespace fs = std::filesystem;
    fs::path base_dir;
    if (!cfg.model_dir.empty()) {
        base_dir = fs::path(cfg.model_dir);
    } else if (!cfg.ttq_path.empty()) {
        base_dir = fs::path(cfg.ttq_path).parent_path();
        if (base_dir.empty()) {
            base_dir = fs::path(".");
        }
    } else {
        base_dir = fs::path(".");
    }
    auto in_base = [&](const char *fname) -> std::string { return (base_dir / fname).string(); };

    if (cfg.ttq_path.empty()) {
        cfg.ttq_path = in_base(acc_mode ? "nemochonk-nano-bfp8.ttq" : "nemochonk-nano-tier1b.ttq");
    }
    if (cfg.enable_mtp && cfg.mtp_ttq_path.empty()) {
        cfg.mtp_ttq_path = in_base(acc_mode ? "nemochonk-nano-mtp-bfp8.ttq" : "nemochonk-nano-mtp-expbfp4.ttq");
    }
    if (cfg.enable_mtp && cfg.use_draft_bfp4 && !acc_mode && cfg.draft_lmh_ttq_path.empty()) {
        cfg.draft_lmh_ttq_path = in_base("nemochonk-nano-lmh-bfp4.ttq");
    }
    if (cfg.enable_vision && cfg.vision_ttq_path.empty()) {
        cfg.vision_ttq_path = in_base("nemochonk-nano-vision-bfp8.ttq");
    }
    if (cfg.tekken_path.empty()) {
        if (!cfg.hf_dir.empty()) {
            cfg.tekken_path = (fs::path(cfg.hf_dir) / "tekken.json").string();
        } else {
            cfg.tekken_path = in_base("tekken.json");
        }
    }

    if (!fs::exists(cfg.ttq_path)) {
        std::fprintf(stderr,
                     "nc-serve: backbone .ttq not found: '%s'\n"
                     "  Pass --model-dir <DIR> (or --ttq <PATH>) pointing to converted .ttq archives.\n",
                     cfg.ttq_path.c_str());
        return 2;
    }
    if (!fs::exists(cfg.tekken_path)) {
        std::fprintf(stderr,
                     "nc-serve: tekken.json not found: '%s'\n"
                     "  Pass --hf-dir <HF_DIR> or --tekken <PATH/TO/tekken.json>.\n",
                     cfg.tekken_path.c_str());
        return 2;
    }

    serve::install_crash_handlers();
    std::printf("[nc-serve] Loading Tekken v15 tokenizer from %s ...\n", cfg.tekken_path.c_str());
    std::fflush(stdout);
    NcTekkenTokenizer tok;
    tok.load_tekken_json(cfg.tekken_path);

    NcGrammarCache gcache;
    gcache.init(tok);
    serve::VisionEmbedCache vcache;

    std::printf("[nc-serve] Booting 4-chip QB2 runtime (mode=%s, ttq=%s, mtp=%s, draft_lmh=%s, vision=%s) ...\n",
                cfg.mode.c_str(), cfg.ttq_path.c_str(), cfg.mtp_ttq_path.c_str(), cfg.draft_lmh_ttq_path.c_str(),
                cfg.vision_ttq_path.c_str());
    std::fflush(stdout);

    NcRuntime rt;
    rt.load_and_boot(cfg.ttq_path, TtFirmwareBackend::silicon, nullptr, /*load_prefill_weights=*/true, kNumBlocks,
                     cfg.enable_mtp ? cfg.mtp_ttq_path : "",
                     (cfg.enable_mtp && cfg.use_draft_bfp4 && !acc_mode) ? cfg.draft_lmh_ttq_path : "",
                     cfg.enable_vision ? cfg.vision_ttq_path : "");
    rt.print_memory_ledger();

    int wake_pipe[2] = {-1, -1};
    if (::pipe(wake_pipe) != 0) {
        throw std::runtime_error("pipe() failed");
    }
    set_nonblocking_fd(wake_pipe[0]);
    set_nonblocking_fd(wake_pipe[1]);
    g_serve_stop.store(false, std::memory_order_release);
    g_serve_wake_fd = wake_pipe[1];
    ::signal(SIGINT, serve_signal_handler);
    ::signal(SIGTERM, serve_signal_handler);

    OutboundQueue outq(wake_pipe[1]);
    ServeHealthSnapshot health{};
    NcServeEngine engine(rt, tok, gcache, vcache, outq, health, cfg);
    RequestPrepPool pool(cfg.media_threads, tok, gcache, vcache, engine, outq, health, cfg.model_id);
    const int listen_fd = create_listen_socket(cfg.host, cfg.port);
    const int64_t created_unix = int64_t(std::time(nullptr));

    engine.start();
    const uint32_t eff_kv_pages = health.kv_total_pages.load(std::memory_order_relaxed);
    std::printf("[nc-serve] READY on http://%s:%u (model=%s, kv_pages=%u [%u toks], snaps=%u, pcache=%s, B=%u, "
                "spec_r=%u(batch=%u), pf_q=%u, dec_per_pf=%u, tail_max=%u, "
                "pf_fmax=%uMHz, vis_fmax=%uMHz, idle=%us/%us)\n",
                cfg.host.c_str(), unsigned(cfg.port), cfg.model_id.c_str(), eff_kv_pages,
                eff_kv_pages * NC_DSA_PAGE_TOKS, rt.num_prefix_snap_slots(),
                cfg.enable_prefix_cache ? "on" : "off", cfg.max_batch, cfg.spec_r, cfg.spec_r_batch,
                cfg.prefill_quantum, cfg.decode_steps_per_pf, cfg.decode_tail_max,
                rt.prefill_fmax_mhz(), rt.vision_fmax_mhz(), cfg.idle_stage1_sec, cfg.idle_stage2_sec);
    std::fflush(stdout);

    run_http_event_loop(listen_fd, wake_pipe[0], cfg, created_unix, health, outq, pool, engine);

    const bool faulted_exit = health.faulted.load(std::memory_order_acquire);
    std::printf("[nc-serve] Shutting down %s ...\n", faulted_exit ? "(fatal device fault -> exit 2)" : "cleanly");
    std::fflush(stdout);
    ::close(listen_fd);
    pool.stop();
    engine.stop();
    rt.shutdown();
    g_serve_wake_fd = -1;
    ::close(wake_pipe[0]);
    ::close(wake_pipe[1]);
    return faulted_exit ? 2 : 0;
}

} // namespace nc
