// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gguf.h"
#include "nc_convert.h"
#include "nc_runtime.h"
#include "nc_serve.h"
#include "nc_tekken.h"
#include "tokenizer.h"
#include "tt_backend.h"

#include <cstdio>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

void usage(const char *program) {
    std::cerr << "usage: " << program << " check (--sim LIBTTSIM | --device) [--tiles 1|8|32] [--only NAME] "
              << "[--repeat N]\n"
              << "       " << program << " eth-probe\n"
              << "       " << program << " eth-bench (--sim LIBTTSIM | --device) [--repeat N]\n"
              << "       " << program << " mm-bench (--sim LIBTTSIM | --device) [--chips 1|4] [--repeat N]\n"
              << "       " << program << " dram-bench (--sim LIBTTSIM | --device) [--chips 1|4] [--repeat N]\n"
              << "       " << program << " tramp-bench (--sim LIBTTSIM | --device) [--chips 1|4] [--repeat N]\n"
              << "       " << program
              << " convert --hf-dir DIR -o OUT.ttq [--expert-fmt bfp8|bfp4] [--dense-fmt bfp8|bfp4] "
                 "[--lmhead-fmt bfp8|bfp4] [--threads N]\n"
              << "       " << program << " inspect -m MODEL\n"
              << "       " << program << " tokenize -m MODEL -p PROMPT\n"
              << "check: run every firmware primitive check, bit-exact against the host proxy.\n"
              << "--tiles 1|8|32: 32 selects four chips.\n";
}

void print_value(const GgufFile &file, std::string_view key, const GgufValue &value) {
    if (value.type == GgufType::string) {
        constexpr size_t limit = 100;
        std::cout << std::quoted(std::string(value.text.substr(0, limit)));
        if (value.text.size() > limit) {
            std::cout << "...";
        }
    } else if (value.type == GgufType::array) {
        std::cout << gguf_type_name(value.element_type) << '[' << value.count << ']';
    } else if (value.type == GgufType::boolean) {
        std::cout << (file.boolean(key) ? "true" : "false");
    } else if (value.type == GgufType::f32 || value.type == GgufType::f64) {
        std::cout << file.number(key);
    } else {
        std::cout << file.integer(key);
    }
}

void print_info(const GgufFile &file) {
    std::cout << "GGUF version " << file.version() << ", " << file.keys().size() << " metadata keys, "
              << file.tensors().size() << " tensors\n";
    for (const std::string_view key : file.keys()) {
        std::cout << "  " << key << " = ";
        print_value(file, key, *file.find(key));
        std::cout << '\n';
    }
    std::cout << "tensor data offset: " << file.data_offset() << "\n";
    for (const GgufTensor &tensor : file.tensors()) {
        std::cout << "  " << tensor.name << " [";
        for (size_t d = 0; d < tensor.shape.size(); ++d) {
            if (d) {
                std::cout << " x ";
            }
            std::cout << tensor.shape[d];
        }
        std::cout << "] " << tensor_type_name(tensor.type) << " offset " << tensor.offset << '\n';
    }
}

bool parse_size(const std::string &text, size_t *output) {
    try {
        size_t used = 0;
        const unsigned long long parsed = std::stoull(text, &used);
        if (used != text.size() || parsed > std::numeric_limits<size_t>::max()) {
            return false;
        }
        *output = size_t(parsed);
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

void print_tokens(const std::string &prompt, const std::vector<int32_t> &tokens) {
    std::cout << "prompt: " << prompt << "\ntokens (" << tokens.size() << "): [";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) {
            std::cout << ", ";
        }
        std::cout << tokens[i];
    }
    std::cout << "]\n";
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        usage(argv[0]);
        return 2;
    }
    const std::string command = argv[1];
    if (command == "-h" || command == "--help") {
        usage(argv[0]);
        return 0;
    }
    const bool is_dev_cmd = (command == "check" || command == "eth-bench" || command == "mm-bench" ||
                             command == "dram-bench" || command == "tramp-bench");
    if (!is_dev_cmd && command != "eth-probe" && command != "convert" && command != "nc-verify" &&
        command != "nc-verify-prefill" && command != "nc-bench" && command != "nc-verify-mtp" &&
        command != "nc-spec-bench" && command != "nc-spec-gen" &&
        // --- S6_VISION ---
        command != "nc-vision" &&
        // --- /S6_VISION ---
        command != "nc-tekken-parity" && command != "nc-serve" &&
        command != "inspect" && command != "tokenize") {
        std::cerr << "unknown command: " << command << '\n';
        usage(argv[0]);
        return 2;
    }

    if (command == "nc-verify") {
        try {
            return nc::run_nc_verify_cli(argc - 2, argv + 2);
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
    if (command == "nc-verify-prefill") {
        try {
            return nc::run_nc_verify_prefill_cli(argc - 2, argv + 2);
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
    if (command == "nc-bench") {
        try {
            return nc::run_nc_bench_cli(argc - 2, argv + 2);
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
    if (command == "nc-verify-mtp") {
        try {
            return nc::run_nc_verify_mtp_cli(argc - 2, argv + 2);
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
    if (command == "nc-spec-bench") {
        try {
            return nc::run_nc_spec_bench_cli(argc - 2, argv + 2);
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
    if (command == "nc-spec-gen") {
        try {
            return nc::run_nc_spec_gen_cli(argc - 2, argv + 2);
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
    // --- S6_VISION ---
    if (command == "nc-vision") {
        try {
            return nc::run_nc_vision_cli(argc - 2, argv + 2);
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
    // --- /S6_VISION ---
    if (command == "nc-tekken-parity") {
        try {
            return nc::run_nc_tekken_parity_cli(argc - 2, argv + 2);
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
    if (command == "nc-serve") {
        try {
            return nc::run_nc_serve_cli(argc - 2, argv + 2);
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
    if (command == "convert") {
        nc::ConvertOptions opts{};
        auto parse_fmt = [](const std::string &s) -> nc::TtqFormat {
            if (s == "bfp8") {
                return nc::TtqFormat::BFP8_STRIP;
            }
            if (s == "bfp4") {
                return nc::TtqFormat::BFP4_STRIP;
            }
            throw std::runtime_error("Unsupported format (expected bfp8 or bfp4): " + s);
        };
        try {
            for (int i = 2; i < argc; ++i) {
                const std::string arg = argv[i];
                const bool has_value = i + 1 < argc;
                if (arg == "--hf-dir" && has_value) {
                    opts.hf_dir = argv[++i];
                } else if (arg == "-o" && has_value) {
                    opts.out_path = argv[++i];
                } else if (arg == "--mtp") {
                    opts.mode = nc::ConvertMode::MtpSidecar;
                } else if (arg == "--draft-lmhead") {
                    opts.mode = nc::ConvertMode::DraftLmHead;
                // --- S6_VISION ---
                } else if (arg == "--vision") {
                    opts.mode = nc::ConvertMode::VisionSidecar;
                // --- /S6_VISION ---
                } else if (arg == "--expert-fmt" && has_value) {
                    opts.expert_fmt = parse_fmt(argv[++i]);
                } else if (arg == "--dense-fmt" && has_value) {
                    opts.dense_fmt = parse_fmt(argv[++i]);
                } else if (arg == "--lmhead-fmt" && has_value) {
                    opts.lmhead_fmt = parse_fmt(argv[++i]);
                } else if (arg == "--exp-w1-fmt" && has_value) {
                    opts.exp_w1_fmt = uint32_t(parse_fmt(argv[++i]));
                } else if (arg == "--exp-w2-fmt" && has_value) {
                    opts.exp_w2_fmt = uint32_t(parse_fmt(argv[++i]));
                } else if (arg == "--gdp-qkv-fmt" && has_value) {
                    opts.gdp_qkv_fmt = uint32_t(parse_fmt(argv[++i]));
                } else if (arg == "--gdp-wo-fmt" && has_value) {
                    opts.gdp_wo_fmt = uint32_t(parse_fmt(argv[++i]));
                } else if (arg == "--dsa-fmt" && has_value) {
                    opts.dsa_fmt = uint32_t(parse_fmt(argv[++i]));
                } else if (arg == "--ffn-fmt" && has_value) {
                    const uint32_t ff = uint32_t(parse_fmt(argv[++i]));
                    opts.dense_ffn_fmt = ff;
                    opts.shared_ffn_fmt = ff;
                } else if (arg == "--dense-ffn-fmt" && has_value) {
                    opts.dense_ffn_fmt = uint32_t(parse_fmt(argv[++i]));
                } else if (arg == "--shared-ffn-fmt" && has_value) {
                    opts.shared_ffn_fmt = uint32_t(parse_fmt(argv[++i]));
                } else if (arg == "--latent-fmt" && has_value) {
                    opts.latent_fmt = uint32_t(parse_fmt(argv[++i]));
                } else if (arg == "--preset" && has_value) {
                    const std::string p = argv[++i];
                    if (p == "tier3") {
                        opts.expert_fmt = nc::TtqFormat::BFP8_STRIP;
                        opts.dense_fmt = nc::TtqFormat::BFP8_STRIP;
                        opts.lmhead_fmt = nc::TtqFormat::BFP8_STRIP;
                    } else if (p == "tier1b") {
                        opts.expert_fmt = nc::TtqFormat::BFP4_STRIP;
                        opts.dense_fmt = nc::TtqFormat::BFP8_STRIP;
                        opts.lmhead_fmt = nc::TtqFormat::BFP8_STRIP;
                    } else if (p == "tier1a") {
                        opts.expert_fmt = nc::TtqFormat::BFP4_STRIP;
                        opts.dense_fmt = nc::TtqFormat::BFP8_STRIP;
                        opts.lmhead_fmt = nc::TtqFormat::BFP8_STRIP;
                        opts.gdp_qkv_fmt = uint32_t(nc::TtqFormat::BFP4_STRIP);
                        opts.dense_ffn_fmt = uint32_t(nc::TtqFormat::BFP4_STRIP);
                        opts.shared_ffn_fmt = uint32_t(nc::TtqFormat::BFP4_STRIP);
                    } else if (p == "tier1a-gdp") {
                        opts.expert_fmt = nc::TtqFormat::BFP4_STRIP;
                        opts.dense_fmt = nc::TtqFormat::BFP8_STRIP;
                        opts.lmhead_fmt = nc::TtqFormat::BFP8_STRIP;
                        opts.gdp_qkv_fmt = uint32_t(nc::TtqFormat::BFP4_STRIP);
                    } else if (p == "tier1a-ffn") {
                        opts.expert_fmt = nc::TtqFormat::BFP4_STRIP;
                        opts.dense_fmt = nc::TtqFormat::BFP8_STRIP;
                        opts.lmhead_fmt = nc::TtqFormat::BFP8_STRIP;
                        opts.dense_ffn_fmt = uint32_t(nc::TtqFormat::BFP4_STRIP);
                        opts.shared_ffn_fmt = uint32_t(nc::TtqFormat::BFP4_STRIP);
                    } else {
                        throw std::runtime_error("Unsupported --preset: " + p);
                    }
                } else if (arg == "--threads" && has_value) {
                    size_t n = 0;
                    if (!parse_size(argv[++i], &n) || n == 0) {
                        throw std::runtime_error("Invalid --threads");
                    }
                    opts.threads = uint32_t(n);
                } else {
                    std::cerr << "invalid argument for convert: " << arg << '\n';
                    usage(argv[0]);
                    return 2;
                }
            }
            if (opts.hf_dir.empty() || opts.out_path.empty()) {
                std::cerr << "convert requires --hf-dir and -o\n";
                usage(argv[0]);
                return 2;
            }
            nc::convert_hf_to_ttq(opts);
            return 0;
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }

    const char *model_path = nullptr;
    const char *prompt = nullptr;
    const char *sim_path = nullptr;
    const char *only = nullptr;
    bool device = false;
    size_t shard_count = 1;
    size_t chips = 4;
    size_t repeat = 1;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (!is_dev_cmd && command != "eth-probe" && arg == "-m" && has_value) {
            model_path = argv[++i];
        } else if (command == "tokenize" && arg == "-p" && has_value) {
            prompt = argv[++i];
        } else if (is_dev_cmd && arg == "--sim" && has_value) {
            sim_path = argv[++i];
        } else if (is_dev_cmd && arg == "--device") {
            device = true;
        } else if (command == "check" && arg == "--only" && has_value) {
            only = argv[++i];
        } else if (command == "check" && arg == "--tiles" && has_value && parse_size(argv[i + 1], &shard_count)) {
            ++i;
        } else if ((command == "mm-bench" || command == "dram-bench" || command == "tramp-bench") &&
                   arg == "--chips" && has_value && parse_size(argv[i + 1], &chips) && (chips == 1 || chips == 4)) {
            ++i;
        } else if (is_dev_cmd && arg == "--repeat" && has_value && parse_size(argv[i + 1], &repeat) && repeat) {
            ++i;
        } else {
            std::cerr << "invalid argument for " << command << ": " << arg << '\n';
            usage(argv[0]);
            return 2;
        }
    }

    try {
        if (command == "eth-probe") {
            return run_qb2_eth_probe() ? 0 : 1;
        }
        if (is_dev_cmd) {
            if (device == bool(sim_path)) {
                std::cerr << command << " needs exactly one of --sim or --device\n";
                usage(argv[0]);
                return 2;
            }
            const TtFirmwareBackend backend = device ? TtFirmwareBackend::silicon : TtFirmwareBackend::sim;
            if (command == "check") {
                return run_tt_checks(backend, sim_path, TtMeshConfig{shard_count}, only, repeat) ? 0 : 1;
            }
            if (command == "eth-bench") {
                return run_qb2_eth_bench(backend, sim_path, repeat) ? 0 : 1;
            }
            if (command == "mm-bench") {
                return run_qb2_mm_bench(backend, sim_path, chips, repeat) ? 0 : 1;
            }
            if (command == "dram-bench") {
                return run_qb2_dram_bench(backend, sim_path, chips, repeat) ? 0 : 1;
            }
            return run_qb2_tramp_bench(backend, sim_path, chips, repeat) ? 0 : 1;
        }
        if (!model_path || (command == "tokenize") != bool(prompt)) {
            usage(argv[0]);
            return 2;
        }
        GgufFile file(model_path);
        if (command == "inspect") {
            print_info(file);
        } else {
            Tokenizer tokenizer(file);
            print_tokens(prompt, tokenizer.encode(prompt));
        }
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
