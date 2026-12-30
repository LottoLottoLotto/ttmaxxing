#pragma once
// 1-chip Blackhole P150a bare-metal runtime for DiffusionGemma-26B-A4B-it.

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "dg_common.h"
#include "tt_qb2_session.h"

namespace dg {

struct DgqEntry {
    char     name[96];
    uint64_t offset;
    uint64_t size_bytes;
    uint32_t format;
    uint32_t rows;
    uint32_t cols;
    uint32_t bank_mode;
};
static_assert(sizeof(DgqEntry) == 128, "DgqEntry must be 128B");

struct DgStepStats {
    double wall_ms = 0.0;
    double dev_ms = 0.0;
    double sc_ms = 0.0;
    double qkv_ms = 0.0;
    double fa_ms = 0.0;
    double o_ms = 0.0;
    double mlp_ms = 0.0;
    double moe_rtr_ms = 0.0;
    double moe_exp_ms = 0.0;
    double lmh_ms = 0.0;
    double host_ms = 0.0;
};

struct DgGenConfig {
    uint32_t max_new_tokens = 256u;
    uint32_t max_denoising_steps = 48u;
    float    t_max = 0.8f;
    float    t_min = 0.4f;
    float    entropy_bound = 0.1f;
    float    confidence_threshold = 0.005f;
    uint32_t stability_threshold = 1u;
    uint32_t seed = 42u;
    bool     eos_early_stop = true;
    bool     debug_norms = false;
    std::function<bool(const uint32_t *, uint32_t)> on_canvas;
};

struct DgGenResult {
    std::vector<uint32_t> tokens;
    uint32_t num_canvases = 0u;
    uint32_t total_steps = 0u;
    double   encode_ms = 0.0;
    double   decode_ms = 0.0;
    double   tok_per_s = 0.0;
    DgStepStats last_step{};
    std::vector<float> layer_norms;
};

class DiffusionGemmaRuntime {
  public:
    DiffusionGemmaRuntime() = default;
    ~DiffusionGemmaRuntime();

    DiffusionGemmaRuntime(const DiffusionGemmaRuntime &) = delete;
    DiffusionGemmaRuntime &operator=(const DiffusionGemmaRuntime &) = delete;

    void open(const std::string &dgq_path, const std::string &emb_bf16_path, uint32_t max_fa_kv_blocks = 2048u);
    void open_synthetic(const std::string &emb_bf16_path, uint32_t max_fa_kv_blocks = 256u);
    void close();

    bool is_open() const { return open_; }
    uint32_t num_cores() const { return num_cores_; }
    double boot_ms() const { return startup_ms_; }

    double ping();
    void reset_kv();

    DgStepStats encode_tokens(const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                              bool debug_norms = false, std::vector<float> *out_norms = nullptr);

    DgStepStats decode_canvas_step(const uint32_t *canvas_ids, uint32_t cached_len,
                                   const float *soft_embeds, float temperature, uint32_t rng_seed,
                                   DgTokenSample *out_samples, bool debug_norms = false,
                                   std::vector<float> *out_norms = nullptr, bool ignore_eos = false);

    DgGenResult generate(const std::vector<uint32_t> &prompt_ids, const DgGenConfig &cfg);

  private:
    void open_files(const std::string &dgq_path, const std::string &emb_bf16_path);
    void load_weights_to_dram();
    void boot_firmware();
    uint32_t launch_cmd_and_wait(DgCmd &cmd, double timeout_s = 30.0);
    void upload_rope(uint32_t start_pos, uint32_t N);
    void lookup_embeds_f32(const uint32_t *token_ids, uint32_t N, float *out_f32) const;
    void compute_soft_embeds_f32(const DgTokenSample *samples, uint32_t N, float *out_f32) const;

    TtQb2Session sess_;
    bool open_ = false;

    int dgq_fd_ = -1;
    void *dgq_map_ = nullptr;
    size_t dgq_size_ = 0u;
    std::unordered_map<std::string, DgqEntry> entries_;

    int emb_fd_ = -1;
    const uint16_t *emb_bf16_ = nullptr;
    size_t emb_size_ = 0u;

    uint32_t num_cores_ = 0u;
    uint32_t max_fa_kv_blocks_ = 2048u;
    double startup_ms_ = 0.0;
    uint32_t cmd_seq_ = 0u;

    uint32_t scratch_dram_addr_ = 0u;
    uint32_t swa_kv_base_ = 0u;
    uint32_t fa_kv_base_ = 0u;
    uint32_t swa_bytes_per_bank_ = 0u;

    // Bit-exact 64-token block KV prefix cache + SWA ring snapshot for long prompts (>= 1024 tok)
    std::vector<uint32_t> cached_tokens_;
    std::vector<uint32_t> swa_snap_tokens_;
    uint32_t swa_snap_len_ = 0u;
    std::vector<uint8_t> swa_snap_[8];
    uint32_t lm_head_dram_ = 0u;
    uint32_t lm_head_fmt_ = DG_WFMT_BFP8;
    uint32_t final_norm_dram_ = 0u;
    uint32_t sc_norm_dram_ = 0u;
    uint32_t sc_gu_dram_ = 0u;
    uint32_t sc_dn_dram_ = 0u;
    DgLayerDesc layers_[DG_NUM_LAYERS]{};

    std::vector<float> swa_inv_freq_;
    std::vector<float> fa_inv_freq_;
};

} // namespace dg
