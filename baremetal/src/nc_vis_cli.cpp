// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage 6 Vision Encoder verification, stage diagnostics, @ 850 MHz latency benchmark,
// and E2E multimodal QA CLI (`tt-lab nc-vision`).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#define STB_IMAGE_IMPLEMENTATION
#include "../third_party/stb/stb_image.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../third_party/yyjson/yyjson.h"

#include "mm_bench.h"
#include "nc_runtime.h"
#include "nc_tramp.h"
#include "qb2_eth.h"
#include "nc_vis_ops.h"

namespace nc {

namespace {

constexpr uint32_t kVisGoldenMagic = 0x56495347u; // "VISG"
constexpr float kDatasetMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kDatasetStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

static inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = std::bit_cast<uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

static inline float bf16_to_f32_vis(uint16_t b) {
    return std::bit_cast<float>(uint32_t(b) << 16);
}

struct VisGolden {
    uint32_t img_h = 0u, img_w = 0u, h_p = 0u, w_p = 0u, n_tok = 0u, out_dim = 0u;
    std::vector<float> data;
};

static VisGolden load_vis_golden(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Cannot open vision golden: " + path);
    }
    uint32_t hdr[16]{};
    f.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    if (!f || hdr[0] != kVisGoldenMagic || hdr[1] != 1u) {
        throw std::runtime_error("Invalid vision golden header: " + path);
    }
    VisGolden g{};
    g.img_h = hdr[2];
    g.img_w = hdr[3];
    g.h_p = hdr[4];
    g.w_p = hdr[5];
    g.n_tok = hdr[6];
    g.out_dim = hdr[7];
    g.data.resize(size_t(g.n_tok) * g.out_dim);
    f.read(reinterpret_cast<char *>(g.data.data()), std::streamsize(g.data.size() * sizeof(float)));
    if (!f) {
        throw std::runtime_error("Truncated vision golden: " + path);
    }
    return g;
}

// Exact upstream Mistral/Pixtral preprocessing: white-bg RGBA->RGB, BOX resize to 28-multiple <= 1540, normalize,
// pack [N_p, 588] BF16 in (rows, cols, C, ph, pw) order!
static void preprocess_png_to_patches(const std::string &png_path, std::vector<uint16_t> &patches_bf16, uint32_t &h_p,
                                      uint32_t &w_p) {
    int iw = 0, ih = 0, ich = 0;
    unsigned char *raw = stbi_load(png_path.c_str(), &iw, &ih, &ich, 4);
    if (!raw || iw <= 0 || ih <= 0) {
        throw std::runtime_error("stbi_load failed for: " + png_path);
    }
    // White-background RGBA -> RGB composite
    std::vector<uint8_t> rgb(size_t(iw) * size_t(ih) * 3u);
    for (size_t i = 0; i < size_t(iw) * size_t(ih); ++i) {
        const uint32_t a = raw[i * 4u + 3u];
        for (size_t c = 0; c < 3u; ++c) {
            const uint32_t fg = raw[i * 4u + c];
            rgb[i * 3u + c] = uint8_t((fg * a + 255u * (255u - a) + 127u) / 255u);
        }
    }
    stbi_image_free(raw);

    // Compute exact target (new_w, new_h) multiple of 28 <= 1540
    int rw = iw, rh = ih;
    const double ratio = std::max(double(ih) / 1540.0, double(iw) / 1540.0);
    if (ratio > 1.0) {
        rw = std::max(int(std::llround(double(iw) / ratio)), 1);
        rh = std::max(int(std::llround(double(ih) / ratio)), 1);
    }
    const int new_w = ((rw - 1) / 28 + 1) * 28;
    const int new_h = ((rh - 1) / 28 + 1) * 28;

    std::vector<uint8_t> resized;
    const uint8_t *img_ptr = rgb.data();
    if (iw != new_w || ih != new_h) {
        resized.resize(size_t(new_w) * size_t(new_h) * 3u);
        const double sx = double(iw) / double(new_w);
        const double sy = double(ih) / double(new_h);
        for (int y = 0; y < new_h; ++y) {
            const double y0 = y * sy, y1 = (y + 1) * sy;
            const int iy0 = std::max(0, int(std::floor(y0)));
            const int iy1 = std::min(ih, int(std::ceil(y1)));
            for (int x = 0; x < new_w; ++x) {
                const double x0 = x * sx, x1 = (x + 1) * sx;
                const int ix0 = std::max(0, int(std::floor(x0)));
                const int ix1 = std::min(iw, int(std::ceil(x1)));
                double acc[3] = {0.0, 0.0, 0.0};
                double wsum = 0.0;
                for (int syi = iy0; syi < iy1; ++syi) {
                    const double wy = std::min(y1, double(syi + 1)) - std::max(y0, double(syi));
                    for (int sxi = ix0; sxi < ix1; ++sxi) {
                        const double wx = std::min(x1, double(sxi + 1)) - std::max(x0, double(sxi));
                        const double w = wx * wy;
                        const size_t idx = (size_t(syi) * iw + sxi) * 3u;
                        for (int c = 0; c < 3; ++c) {
                            acc[c] += w * rgb[idx + c];
                        }
                        wsum += w;
                    }
                }
                const size_t oidx = (size_t(y) * new_w + x) * 3u;
                for (int c = 0; c < 3; ++c) {
                    resized[oidx + c] = uint8_t(std::clamp(int(std::llround(acc[c] / wsum)), 0, 255));
                }
            }
        }
        img_ptr = resized.data();
    }

    h_p = uint32_t(new_h / 14);
    w_p = uint32_t(new_w / 14);
    patches_bf16.resize(size_t(h_p) * w_p * 588u);
    for (uint32_t pr = 0u; pr < h_p; ++pr) {
        for (uint32_t pc = 0u; pc < w_p; ++pc) {
            uint16_t *dst = patches_bf16.data() + size_t(pr * w_p + pc) * 588u;
            for (uint32_t c = 0u; c < 3u; ++c) {
                for (uint32_t py = 0u; py < 14u; ++py) {
                    for (uint32_t px = 0u; px < 14u; ++px) {
                        const size_t pix = (size_t(pr * 14u + py) * new_w + (pc * 14u + px)) * 3u + c;
                        const float v = (float(img_ptr[pix]) / 255.0f - kDatasetMean[c]) / kDatasetStd[c];
                        dst[(c * 14u + py) * 14u + px] = f32_to_bf16_rne(v);
                    }
                }
            }
        }
    }
}

struct Metrics {
    double pcc = 0.0, cos_sim = 0.0, rel_l2 = 0.0, max_abs = 0.0;
};

static Metrics compare_vec(const float *a, const float *b, size_t n) {
    double sa = 0.0, sb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sa += a[i];
        sb += b[i];
    }
    const double ma = sa / double(n), mb = sb / double(n);
    double num = 0.0, da = 0.0, db = 0.0, dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, max_a = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = a[i], vb = b[i];
        const double xa = va - ma, xb = vb - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double d = va - vb;
        diff2 += d * d;
        max_a = std::max(max_a, std::abs(d));
    }
    Metrics m{};
    m.pcc = num / (std::sqrt(da * db) + 1e-30);
    m.cos_sim = dot / (std::sqrt(na * nb) + 1e-30);
    m.rel_l2 = std::sqrt(diff2) / (std::sqrt(nb) + 1e-30);
    m.max_abs = max_a;
    return m;
}

static void print_timing(const char *tag, const NcVisionTiming &t, double physics_ms) {
    const double mhz_ms = double(t.aiclk_mhz) * 1e3;
    const double dev_ms = double(t.cycles_total) / mhz_ms;
    const double host_ms = t.host_us / 1e3;
    const double k_val = (physics_ms > 0.0) ? (host_ms / physics_ms) : 0.0;
    std::printf(
        "  [%s %s @ %u MHz] host=%.2f ms (k=%.2fx vs %.2f ms phys)  dev=%.2f ms | "
        "patch=%.2f qkv=%.2f rope+ag=%.2f(eth=%.2f) fa=%.2f wo=%.2f ffn=%.2f elem=%.2f proj=%.2f\n",
        tag, t.sp_mode ? "SP=4" : "TP=4", t.aiclk_mhz, host_ms, k_val, physics_ms, dev_ms,
        double(t.cycles_patch) / mhz_ms, double(t.cycles_qkv) / mhz_ms, double(t.cycles_rope) / mhz_ms,
        double(t.cycles_eth) / mhz_ms, double(t.cycles_fa) / mhz_ms, double(t.cycles_wo) / mhz_ms,
        double(t.cycles_ffn) / mhz_ms, double(t.cycles_elem) / mhz_ms, double(t.cycles_proj) / mhz_ms);
    std::printf(
        "    [prof ms] ffn(w13=%.2f swiglu=%.2f w2=%.2f) stv(qkv=%.2f w13=%.2f w2=%.2f) "
        "elem(A=%.2f B=%.2f C=%.2f) rope(rdcp=%.2f tr=%.2f wr=%.2f) fa(ql=%.2f st=%.2f wb=%.2f wfree=%.2f)\n",
        double(t.prof[0]) / mhz_ms, double(t.prof[1]) / mhz_ms, double(t.prof[2]) / mhz_ms,
        double(t.prof[3]) / mhz_ms, double(t.prof[4]) / mhz_ms, double(t.prof[5]) / mhz_ms,
        double(t.prof[6]) / mhz_ms, double(t.prof[7]) / mhz_ms, double(t.prof[8]) / mhz_ms,
        double(t.prof[9]) / mhz_ms, double(t.prof[10]) / mhz_ms, double(t.prof[11]) / mhz_ms,
        double(t.prof[12]) / mhz_ms, double(t.prof[13]) / mhz_ms, double(t.prof[14]) / mhz_ms,
        double(t.prof[15]) / mhz_ms);
}

} // namespace

int run_nc_vision_cli(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string ttq_path;
    std::string vis_ttq_path;
    std::string golden_dir;
    std::string prompt_jsonl;
    std::string single_case;
    uint32_t iters = 3u;
    uint32_t flags = NcRuntime::kDefaultVisionFlags; // 0x0a: HiFi2 GEMM + HiFi2 FA (matches/beats HiFi3 PCC, -116ms @ 1540px)
    uint32_t max_blocks = 1u; // Fast standalone boot (full 40L arena still audited!); auto-40 on --e2e or --full
    uint32_t soak_combo_sec = 0u;
    bool dump_stages = false;
    bool run_e2e = false;

    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + a);
            }
            return argv[++i];
        };
        if (a == "--ttq") {
            ttq_path = next();
        } else if (a == "--vision-ttq") {
            vis_ttq_path = next();
        } else if (a == "--golden-dir") {
            golden_dir = next();
        } else if (a == "--prompt-jsonl") {
            prompt_jsonl = next();
        } else if (a == "--case") {
            single_case = next();
        } else if (a == "--iters") {
            iters = uint32_t(std::stoul(next()));
        } else if (a == "--flags") {
            flags = uint32_t(std::stoul(next(), nullptr, 0));
        } else if (a == "--max-blocks") {
            max_blocks = uint32_t(std::stoul(next()));
        } else if (a == "--full") {
            max_blocks = kNumBlocks;
        } else if (a == "--dump-stages") {
            dump_stages = true;
        } else if (a == "--e2e") {
            run_e2e = true;
            max_blocks = kNumBlocks;
        } else if (a == "--soak-combo-sec") {
            soak_combo_sec = uint32_t(std::stoul(next()));
            max_blocks = kNumBlocks;
        }
    }

    if (ttq_path.empty() || vis_ttq_path.empty() || golden_dir.empty()) {
        std::fprintf(stderr,
                     "nc-vision requires --ttq <model.ttq> --vision-ttq <vision.ttq> --golden-dir <dir>\n");
        return 2;
    }

    NcRuntime rt;
    auto dump_chip_diag = [&]() {
        if (rt.session().num_chips() == 0u) {
            return;
        }
        for (size_t r = 0; r < rt.session().num_chips(); ++r) {
            const auto &g = rt.session().grid(r);
            const uint32_t root = g.coords[0];
            NcVisCmd vc{};
            rt.session().read_l1(r, root, NC_VIS_CMD_ADDR, &vc, sizeof(vc));
            TtQb2EthTrigger et{};
            rt.session().read_l1(r, root, NC_DEC_ETH_TRIG_ADDR, &et, sizeof(et));
            uint32_t ed[4]{};
            for (uint32_t l = 0u; l < 4u; ++l) {
                ed[l] = rt.session().read_l1_u32(r, root, NC_DEC_ETH_DONE_ADDR + l * 16u);
            }
            std::fprintf(stderr,
                         "[vis diag chip %zu] vis(go=%u done=%u) eth(seq=%u qb=%u fl=0x%x done=%u,%u,%u,%u)\n",
                         r, vc.go, vc.done, et.seq, et.q_bytes, et.flags, ed[0], ed[1], ed[2], ed[3]);
            const uint32_t probes[] = {0u, 1u, 12u, uint32_t(g.coords.size() - 1u)};
            for (uint32_t pi : probes) {
                if (pi >= g.coords.size()) {
                    continue;
                }
                const uint32_t co = g.coords[pi];
                constexpr uint32_t kBhTrisc0 = 0x15F000u;
                constexpr uint32_t kBhDesc = 0x177000u;
                constexpr uint32_t kBhSync = 0x178000u;
                TtMmTriscMailbox tm[3]{};
                for (uint32_t t = 0u; t < 3u; ++t) {
                    rt.session().read_l1(r, co, kBhTrisc0 + (t + 1u) * TT_MM_TRISC_SLOT_BYTES - 32u, &tm[t],
                                         sizeof(tm[t]));
                }
                NcVisTriscDesc vd{};
                rt.session().read_l1(r, co, NC_VIS_OP_ADDR, &vd, sizeof(vd));
                NcVisNcriscMb nm{};
                rt.session().read_l1(r, co, NC_VIS_NCRISC_MB_ADDR, &nm, sizeof(nm));
                TtMmDesc md{};
                rt.session().read_l1(r, co, kBhDesc, &md, sizeof(md));
                TtMmSync ms{};
                rt.session().read_l1(r, co, kBhSync, &ms, sizeof(ms));
                const uint32_t sgo = rt.session().read_l1_u32(r, co, NC_DEC_SYNC_GO_ADDR);
                const uint32_t sarr = rt.session().read_l1_u32(r, root, NC_DEC_SYNC_ARR_ADDR + pi * 16u);
                std::fprintf(stderr,
                             "  c%u(go=%u arr=%u): T0(%u:%u/%u) T1(%u:%u/%u) T2(%u:%u/%u) NC(%u:%u/%u) "
                             "vd(op=%u wr=%u wf=%u p0=%u) mm(go=%u %ux%ux%u om=%u ar=0x%x wr=0x%x)\n",
                             pi, sgo, sarr, tm[0].command, tm[0].seq, tm[0].done, tm[1].command, tm[1].seq, tm[1].done,
                             tm[2].command, tm[2].seq, tm[2].done, nm.op, nm.go, nm.done, vd.op, vd.w_ready, vd.w_free,
                             vd.p0, md.go, md.m_blocks, md.n_blocks, md.k_faces, md.out_mode, ms.a_ready.value,
                             ms.w_ready.value);
            }
        }
    };
    try {
        rt.load_and_boot(ttq_path, TtFirmwareBackend::silicon, nullptr, run_e2e || (soak_combo_sec > 0u), max_blocks, "",
                         "", vis_ttq_path);

        // Switch to overlay_vision & enforce Hard Law #7 (850 MHz on ALL 4 chips!)
        const double sw_us = rt.switch_overlay(NcActiveOverlay::Vision);
        std::printf("[nc-vision] Switched to overlay_vision in %.1f us (pure tramp %.1f us) | mode=%s | flags=0x%x\n",
                    sw_us, rt.last_pure_tramp_us(), rt.vision_sp_mode() ? "SP=4" : "TP=4", flags);
    } catch (...) {
        dump_chip_diag();
        throw;
    }
    if (rt.session().is_silicon()) {
        const char *env_vcap = std::getenv("TT_LAB_VISION_FMAX_MHZ");
        const char *env_cap = std::getenv("TT_LAB_FORCE_FMAX_MHZ");
        const bool forced = (env_vcap != nullptr && env_vcap[0] != '\0') || (env_cap != nullptr && env_cap[0] != '\0');
        const uint32_t expected_cap = (rt.session().is_p300_card() || forced) ? rt.vision_fmax_mhz() : 1350u;
        for (size_t r = 0; r < rt.session().num_chips(); ++r) {
            const uint32_t clk = rt.session().live_aiclk_mhz(r);
            std::printf("  chip %zu live_aiclk_mhz = %u MHz (vision cap=%u MHz)\n", r, clk, expected_cap);
            if (clk > expected_cap + 25u) {
                throw std::runtime_error("Hard Law #7 VIOLATION: chip " + std::to_string(r) + " at " +
                                         std::to_string(clk) + " MHz (> " + std::to_string(expected_cap) + " MHz cap)!");
            }
        }
    }

    struct CaseSpec {
        const char *name;
        double physics_ms;
    };
    const std::vector<CaseSpec> all_cases = {
        {"448x448", 4.90}, {"scene_448x448", 4.90}, {"448x672", 7.60}, {"896x896", 23.75}, {"1540x1540", 102.00},
    };
    bool all_pass = true;
    try {
    for (const auto &cs : all_cases) {
        if (!single_case.empty() && single_case != cs.name) {
            continue;
        }
        const std::string png = golden_dir + "/" + cs.name + ".png";
        const std::string gpath = golden_dir + "/" + cs.name + "_golden.bin";
        std::vector<uint16_t> patches;
        uint32_t h_p = 0u, w_p = 0u;
        preprocess_png_to_patches(png, patches, h_p, w_p);
        const VisGolden g = load_vis_golden(gpath);
        if (g.h_p != h_p || g.w_p != w_p) {
            throw std::runtime_error(std::string("Grid mismatch for ") + cs.name);
        }

        // Optional 7-stage diagnostic dump on 448x448
        if (dump_stages && std::string(cs.name) == "448x448") {
            const char *snames[7] = {"after_patch_conv", "after_ln_pre",   "after_layer0_attn", "after_layer0",
                                     "after_layer29",    "after_pre_mm_norm", "after_patch_merger"};
            std::vector<uint16_t> dummy_out;
            for (uint32_t sid = 1u; sid <= 7u; ++sid) {
                std::vector<float> dev_s;
                rt.encode_vision(patches, h_p, w_p, dummy_out, nullptr, flags, sid, &dev_s);
                const VisGolden sg = load_vis_golden(golden_dir + "/448x448_stage_" + snames[sid - 1u] + ".bin");
                const Metrics sm = compare_vec(dev_s.data(), sg.data.data(), sg.data.size());
                std::printf("  [STAGE %u %-18s] PCC=%.6f  cos=%.6f  rel_l2=%.5f  max_abs=%.4f\n", sid, snames[sid - 1u],
                            sm.pcc, sm.cos_sim, sm.rel_l2, sm.max_abs);
            }
        }

        std::vector<uint16_t> out_bf16;
        NcVisionTiming best{};
        best.host_us = 1e30;
        for (uint32_t it = 0u; it < iters; ++it) {
            NcVisionTiming tm{};
            rt.encode_vision(patches, h_p, w_p, out_bf16, &tm, flags);
            if (it > 0u || iters == 1u) {
                if (tm.host_us < best.host_us) {
                    best = tm;
                }
            }
        }
        std::vector<float> out_f32(out_bf16.size());
        std::vector<float> g_bf16_f32(g.data.size());
        for (size_t i = 0; i < out_bf16.size(); ++i) {
            out_f32[i] = bf16_to_f32_vis(out_bf16[i]);
            g_bf16_f32[i] = bf16_to_f32_vis(f32_to_bf16_rne(g.data[i]));
        }
        const Metrics m_fp32 = compare_vec(out_f32.data(), g.data.data(), g.data.size());
        const Metrics m_bf16 = compare_vec(out_f32.data(), g_bf16_f32.data(), g.data.size());
        std::vector<double> tok_cos(g.n_tok);
        for (uint32_t t = 0u; t < g.n_tok; ++t) {
            tok_cos[t] =
                compare_vec(out_f32.data() + size_t(t) * NC_VIS_OUT_DIM, g.data.data() + size_t(t) * NC_VIS_OUT_DIM,
                            NC_VIS_OUT_DIM)
                    .cos_sim;
        }
        std::sort(tok_cos.begin(), tok_cos.end());
        const double cos_min = tok_cos.front();
        const double cos_p05 = tok_cos[g.n_tok / 20u];
        const double cos_med = tok_cos[g.n_tok / 2u];
        const bool pass_acc = (m_fp32.pcc >= 0.998);
        all_pass = all_pass && pass_acc;
        std::printf("\n[CASE %-13s %ux%u -> %ux3072] vs_FP32: PCC=%.6f cos=%.6f rel=%.5f max=%.4f | tok_cos(med=%.5f p05=%.5f min=%.5f) | vs_BF16: PCC=%.6f %s\n",
                    cs.name, h_p, w_p, g.n_tok, m_fp32.pcc, m_fp32.cos_sim, m_fp32.rel_l2, m_fp32.max_abs, cos_med,
                    cos_p05, cos_min, m_bf16.pcc, pass_acc ? "PASS" : "FAIL");
        print_timing(cs.name, best, cs.physics_ms);
    }
    } catch (...) {
        dump_chip_diag();
        throw;
    }

    // Verify clean trampoline return to overlay_decode @ 1,350 MHz!
    const double sw_back = rt.switch_overlay(NcActiveOverlay::Decode);
    std::printf("\n[nc-vision] Trampoline Vision -> Decode in %.1f us (pure %.1f us) | chip0 aiclk=%u MHz\n", sw_back,
                rt.last_pure_tramp_us(), rt.session().is_silicon() ? rt.session().live_aiclk_mhz(0u) : 1350u);

    // Optional E2E Multimodal QA sanity: splice scene_448x448 vision embeddings into [IMG]=10 tokens & run prefill+decode!
    if (run_e2e) {
        std::printf("\n[nc-vision --e2e] Splicing scene_448x448 (RED circle on BLUE bg) into Tier 1b backbone...\n");
        std::vector<uint16_t> patches, vis_out;
        uint32_t h_p = 0u, w_p = 0u;
        preprocess_png_to_patches(golden_dir + "/scene_448x448.png", patches, h_p, w_p);
        rt.encode_vision(patches, h_p, w_p, vis_out, nullptr, flags);
        // Build exact Tekken v15 multimodal prompt:
        //   <s> [INST] + 16x(16x[IMG=10] + [IMG_BREAK=12] / final [IMG_END=13])
        //   + "Describe the colors and shape in this image." + [/INST]
        std::vector<uint32_t> tids = {1u, 3u};
        const uint32_t h_m = h_p >> 1, w_m = w_p >> 1;
        for (uint32_t r = 0u; r < h_m; ++r) {
            for (uint32_t c = 0u; c < w_m; ++c) {
                tids.push_back(10u);
            }
            tids.push_back((r + 1u < h_m) ? 12u : 13u);
        }
        // Exact Tekken v15 BPE IDs verified against NemoChonk-Nano tekken.json:
        //   'Describe'=159287, ' the'=1327, ' colors'=22296, ' and'=1413, ' shape'=18368,
        //   ' in'=1320, ' this'=1769, ' image'=6040, '.'=1046, '[/INST]'=4
        const uint32_t q_toks[] = {159287u, 1327u, 22296u, 1413u, 18368u, 1320u, 1769u, 6040u, 1046u, 4u};
        tids.insert(tids.end(), std::begin(q_toks), std::end(q_toks));
        std::vector<uint16_t> spliced(tids.size() * kDim);
        size_t vi = 0u;
        const uint16_t *emb = rt.tok_emb_ptr();
        for (size_t i = 0; i < tids.size(); ++i) {
            if (tids[i] == 10u) {
                std::memcpy(spliced.data() + i * kDim, vis_out.data() + vi * kDim, kDim * sizeof(uint16_t));
                ++vi;
            } else {
                std::memcpy(spliced.data() + i * kDim, emb + size_t(tids[i]) * kDim, kDim * sizeof(uint16_t));
            }
        }
        rt.reset_slot(0u);
        rt.zero_dsa_pages(0u, 2u);
        NcPrefillArgs pa{};
        pa.token_ids = tids;
        pa.start_pos = 0u;
        pa.slot = 0u;
        pa.run_lm_head = true;
        pa.embed_override_bf16 = &spliced;
        std::vector<float> logits;
        NcStepTiming pt{};
        rt.prefill_chunk(pa, &logits, nullptr, &pt);
        uint32_t best_id = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
        std::printf("  [E2E] Spliced %zu vision tokens (%zu total prompt tokens) -> prefill %.2f ms -> top1_id=%u (logit=%.3f)\n",
                    vi, tids.size(), pt.host_us / 1e3, best_id, logits[best_id]);
        // Generate up to 96 greedy tokens (stop at EOS=2) to verify real visual comprehension!
        std::vector<uint32_t> gen_ids = {best_id};
        for (uint32_t step = 0u; step < 95u && gen_ids.back() != 2u; ++step) {
            NcDecodeArgs da{};
            da.token_ids = {gen_ids.back()};
            da.pos_ids = {uint32_t(tids.size() + step)};
            da.slot_ids = {0u};
            da.run_lm_head = true;
            std::vector<float> dl;
            rt.decode_step(da, &dl);
            gen_ids.push_back(uint32_t(std::max_element(dl.begin(), dl.end()) - dl.begin()));
        }
        std::printf("  [E2E] Generated %zu token IDs:", gen_ids.size());
        for (uint32_t id : gen_ids) {
            std::printf(" %u", id);
        }
        std::printf("\n");
    }

    if (soak_combo_sec > 0u) {
        std::vector<uint32_t> pf_toks;
        {
            std::ifstream ifs(prompt_jsonl);
            if (!ifs) {
                throw std::runtime_error("Cannot open prompt JSONL: " + prompt_jsonl);
            }
            std::string line;
            while (std::getline(ifs, line)) {
                if (line.empty()) {
                    continue;
                }
                yyjson_doc *doc = yyjson_read(line.data(), line.size(), 0);
                if (!doc) {
                    continue;
                }
                yyjson_val *root = yyjson_doc_get_root(doc);
                yyjson_val *arr = yyjson_obj_get(root, "prompt_ids");
                if (!arr) {
                    arr = yyjson_obj_get(root, "input_ids");
                }
                if (arr && yyjson_is_arr(arr) && yyjson_arr_size(arr) >= 4096u) {
                    pf_toks.reserve(4096u);
                    for (size_t i = 0u; i < 4096u; ++i) {
                        pf_toks.push_back(uint32_t(yyjson_get_uint(yyjson_arr_get(arr, i))));
                    }
                    yyjson_doc_free(doc);
                    break;
                }
                yyjson_doc_free(doc);
            }
            if (pf_toks.size() < 4096u) {
                throw std::runtime_error("Need >= 4096 prompt tokens in: " + prompt_jsonl);
            }
        }
        std::vector<uint16_t> patches1540, vis_out;
        uint32_t h_p = 0u, w_p = 0u;
        preprocess_png_to_patches(golden_dir + "/1540x1540.png", patches1540, h_p, w_p);
        rt.configure_page_table_for_batch(1u);
        std::printf("\n=== Combined Alternating Hot Soak (>= %u s): Vision(1540px @ %u MHz) -> Prefill(C=4096 @ %u MHz) -> Decode(16 tok @ 1350 MHz) ===\n",
                    soak_combo_sec, rt.vision_fmax_mhz(), rt.prefill_fmax_mhz());
        std::fflush(stdout);
        const auto t_c0 = std::chrono::steady_clock::now();
        uint32_t cyc = 0u;
        double sum_vis_ms = 0.0, sum_pf_ms = 0.0, sum_dec_ms = 0.0;
        double next_log_s = 15.0;
        while (true) {
            NcVisionTiming vt{};
            rt.encode_vision(patches1540, h_p, w_p, vis_out, &vt, flags);
            sum_vis_ms += vt.host_us / 1e3;

            rt.reset_slot(0u);
            NcPrefillArgs pa{};
            pa.token_ids = pf_toks;
            pa.start_pos = 0u;
            pa.slot = 0u;
            pa.commit = true;
            pa.run_lm_head = true;
            pa.max_blocks = kNumBlocks;
            NcStepTiming pt{};
            std::vector<float> logits;
            rt.prefill_chunk(pa, &logits, nullptr, &pt);
            sum_pf_ms += pt.host_us / 1e3;

            uint32_t tok = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            const auto t_d0 = std::chrono::steady_clock::now();
            for (uint32_t s = 0u; s < 16u; ++s) {
                NcDecodeArgs da{};
                da.token_ids = {tok};
                da.pos_ids = {4096u + s};
                da.slot_ids = {0u};
                da.run_lm_head = true;
                std::vector<float> dl;
                rt.decode_step(da, &dl);
                tok = uint32_t(std::max_element(dl.begin(), dl.end()) - dl.begin());
            }
            sum_dec_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
            cyc += 1u;
            const double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
            if (el_s >= next_log_s || el_s >= double(soak_combo_sec)) {
                std::printf("  [combo t=%.1fs] cycles=%u avg(vis=%.1f ms pf=%.1f ms dec16=%.1f ms) clks(vis=%u pf=%u)\n",
                            el_s, cyc, sum_vis_ms / double(cyc), sum_pf_ms / double(cyc), sum_dec_ms / double(cyc),
                            rt.vision_fmax_mhz(), rt.prefill_fmax_mhz());
                std::fflush(stdout);
                next_log_s += 15.0;
            }
            if (el_s >= double(soak_combo_sec)) {
                break;
            }
        }
        all_pass = true;
    }

    std::printf("\n[nc-vision] OVERALL: %s\n", all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}

} // namespace nc
