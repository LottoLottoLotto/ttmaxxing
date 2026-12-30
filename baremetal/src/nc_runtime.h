// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 4-chip QuietBox 2 host runtime, audited GDDR6 arena allocator, parallel BAR4 WC weight uploader,
// resident ERISC1 + nc_tramp overlay manager, and PyTorch golden / Stage 2 verification harness
// for NemoChonk-Nano-95B-A7B-Preview.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "nc_fw_common.h"
#include "nc_sampler.h"
#include "nc_ttq.h"
// --- S6_VISION ---
#include "nc_vis_ops.h"
// --- /S6_VISION ---
#include "tt_qb2_session.h"

namespace nc {

struct NcMemoryLedger {
    uint64_t ch_cap_bytes = 0xF8000000ull; // 31.0 GiB / 8 channels (safe KMD headroom)
    uint64_t routed_experts_bytes = 0;     // single-copy 16-row strips across 8 ch
    uint64_t dense_decode_bytes = 0;       // all non-expert 16-row strips
    uint64_t dense_prefill_bytes = 0;      // 64x64 2D-mcast non-expert dense weights
    uint64_t lm_head_bytes = 0;            // 65,536 rows/chip BFP8/BFP4 LM head
    uint64_t draft_lmhead_bytes = 0;       // optional along-K BFP4 draft LM head (108 MiB/chip)
    uint64_t metadata_bytes = 0;           // norms, biases, conv1d, w_decay, w_beta, weights_proj
    uint64_t gdp_live_bytes = 0;           // 32 layers x 40 slots (5/user) FP32 SSM + conv states
    uint64_t gdp_snap_reserve_bytes = 0;   // 64-slot GDP snapshot pool reservation (435 MiB)
    uint64_t dsa_kv_pool_bytes = 0;        // 9-layer unified 256-tok paged BFP8 KV+Indexer pool + 24 tails/layer
    uint64_t mtp_reserve_bytes = 0;        // Stage 3 MTP weights (loaded) or 0.85 GiB explicit reservation
    uint64_t vision_reserve_bytes = 0;     // Stage 6 Vision encoder explicit reservation (0.41 GiB)
    uint64_t runtime_scratch_bytes = 0;    // scratch + overlay DRAM bundles + page table + logits + snaps
    uint64_t total_per_chip_bytes = 0;
    uint32_t max_kv_pages = 0;             // 256-token pages across 9 DSA layers
    uint32_t max_kv_tokens = 0;            // max_kv_pages * 256
    uint32_t dsa_kv_layers_reserved = 9u;  // 8 backbone + 1 MTP drafter KV layer
};

struct NcStepTiming {
    double host_us = 0.0;
    uint64_t device_cycles = 0;
    uint64_t eth_cycles = 0;
    uint64_t stage_cycles[4]{}; // [mixer, ffn, lm_head, norm]
    uint64_t prof_cycles[NC_PROF_SLOTS]{};
    uint32_t aiclk_mhz = 1350u;
};

// Optional per-row sampling hint enabling exact Band-0-only (64 B/row) Top-64 readback over BAR4 WC.
// Empty `top64_hints` always reads full 64 entries (100% backward compatible).
struct NcTop64ReadHint {
    float temperature = 1.0f;
    uint32_t top_k = 0u;
    float top_p = 1.0f;
    float min_p = 0.0f;
    bool allow_band0 = false;
};

struct NcDecodeArgs {
    std::vector<uint32_t> token_ids;  // [M]
    std::vector<uint32_t> pos_ids;    // [M]
    std::vector<uint32_t> slot_ids;   // [M], default 0
    std::vector<uint32_t> parent_pos; // [M], default 0xFFFFFFFF (no rollback/speculative branch)
    bool commit = true;
    bool run_lm_head = true;
    uint32_t lm_head_start = 0u;
    uint32_t max_blocks = NC_NUM_BLOCKS;
    bool dump_snaps = false;

    // Stage 3 speculative verify + zero-copy GDP rollback + on-device Top-64 fields:
    bool spec_verify_mode = false;
    bool gdp_defer_chk = false; // single-window SSM verify + exact rollback replay in commit_spec
    uint32_t lmh_flags = 0u;
    uint32_t grammar_row_mask = 0u; // bit mr (0..23): apply uploaded ShardedStripMask row mr on-device
    std::vector<uint8_t> lmh_row_idx;
    std::vector<NcTop64ReadHint> top64_hints;
    std::array<uint32_t, NC_MAX_BATCH> tok_base_pos{};
    std::array<uint8_t, NC_MAX_BATCH> spec_init_stage{};
    std::array<uint8_t, NC_MAX_BATCH> gdp_src_slot{}; // 1-based physical slot (0 => default u)
    std::array<std::array<uint8_t, 4>, NC_MAX_BATCH> gdp_dst_slot{};
};

struct NcPrefillArgs {
    std::vector<uint32_t> token_ids; // [C], 1 <= C <= NC_PF_MAX_CHUNK (4096)
    uint32_t start_pos = 0u;
    uint32_t slot = 0u;
    bool commit = true;
    bool run_lm_head = false;
    bool save_pf_hidden = false;     // save all C target final_norm rows + h_{C-1} for MTP prefill/step 0
    uint32_t mtp_h_row = UINT32_MAX; // target mtp_hidden row for h_{C-1} (UINT32_MAX => slot)
    uint32_t max_blocks = NC_NUM_BLOCKS;
    bool dump_snaps = false;
    bool profile_detail = false;
    // --- S6_VISION ---
    const std::vector<uint16_t> *embed_override_bf16 = nullptr; // optional [C, 3072] spliced multimodal embeddings
    // --- /S6_VISION ---
};

struct NcMtpStepArgs {
    std::vector<uint32_t> token_ids; // [M], 1..32
    std::vector<uint32_t> pos_ids;   // [M]
    std::vector<uint32_t> slot_ids;  // [M]
    std::vector<uint8_t> h_src_row;  // [M], source row index into mtp_hidden or mtp_step_h
    bool use_prev_hidden = false;    // false = target mtp_hidden_dram_addr; true = prev mtp_step_h_dram_addr
    bool commit = true;
    bool spec_verify_mode = false;
    bool run_lm_head = true;
    bool prefer_decode_b8 = false;   // stay on Decode (B8) overlay when A*R > 4 to avoid DecodeB1<->Decode thrash
    uint32_t lmh_flags = NC_LMH_FLAG_TOP64;
    uint32_t grammar_row_mask = 0u; // bit mr (0..23): apply uploaded ShardedStripMask row mr on-device
    std::vector<uint8_t> lmh_row_idx;
    std::vector<NcTop64ReadHint> top64_hints;
    const std::vector<uint16_t> *embed_override_bf16 = nullptr; // optional [M, 3072] multimodal override
    std::array<uint32_t, NC_MAX_BATCH> tok_base_pos{};
    std::array<uint8_t, NC_MAX_BATCH> spec_init_stage{};
};

struct NcCommitSpecArgs {
    uint32_t user_mask = 0u;
    std::array<uint32_t, NC_MAX_BATCH> first_pos{};
    std::array<uint32_t, NC_MAX_BATCH> last_pos{};
    std::array<uint8_t, NC_MAX_BATCH> gdp_k{};        // accepted count (acc + 1), 0 = no deferred GDP replay
    std::array<uint8_t, NC_MAX_BATCH> gdp_r{};        // verified count R (replay iff 0 < gdp_k < gdp_r)
    std::array<uint8_t, NC_MAX_BATCH> gdp_src_slot{}; // 1-based physical GDP slot BEFORE verify
    std::array<uint8_t, NC_MAX_BATCH> gdp_dst_slot{}; // 1-based target physical GDP slot for acc
};

// Full 4-chip warm prefix-cache snapshot including ALL 32 GDP layers, ALL 9 DSA KV layers (8 target + 1 MTP),
// and h_{P-1} for exact warm == cold speculative decoding parity!
struct NcPrefixCacheSnap {
    uint32_t prompt_len = 0u;
    uint32_t num_pages = 0u;
    // Per chip (4):
    std::array<std::vector<uint8_t>, 4> gdp_ssm;   // 32 layers x 8 ch x 24,576 B
    std::array<std::vector<uint8_t>, 4> gdp_conv;  // 32 layers x 36,864 B
    std::array<std::vector<uint8_t>, 4> dsa_pages; // 9 layers x num_pages x 8 ch x 21,760 B
    std::array<std::vector<uint8_t>, 4> dsa_tails; // 9 layers x 20,480 B
    std::array<std::vector<uint16_t>, 4> mtp_h;    // [3072] BF16 (h_{P-1})
};

enum class NcActiveOverlay : uint32_t {
    None = 0u,
    Decode = 1u,
    Prefill = 2u,
    // --- S6_VISION ---
    Vision = 3u,
    // --- /S6_VISION ---
    // --- S5A_V2_DECODE ---
    DecodeB1 = 4u,
    // --- /S5A_V2_DECODE ---
};

// --- S6_VISION ---
struct NcVisionTiming {
    double host_us = 0.0;
    uint32_t aiclk_mhz = 850u;
    uint32_t cycles_total = 0u;
    uint32_t cycles_patch = 0u;
    uint32_t cycles_qkv = 0u;
    uint32_t cycles_rope = 0u;
    uint32_t cycles_fa = 0u;
    uint32_t cycles_wo = 0u;
    uint32_t cycles_ffn = 0u;
    uint32_t cycles_elem = 0u;
    uint32_t cycles_proj = 0u;
    uint32_t cycles_eth = 0u;
    uint32_t prof[16] = {};
    bool sp_mode = true;
};
// --- /S6_VISION ---

class NcRuntime {
  public:
    NcRuntime() = default;
    ~NcRuntime();
    NcRuntime(const NcRuntime &) = delete;
    NcRuntime &operator=(const NcRuntime &) = delete;

    // Open 4-chip QB2 silicon session, stream TTQ weights across all 4 chips x 8 DRAM channels in parallel,
    // audit <= 31.0 GiB/chip GDDR6 ledger with explicit Stage 3/6/serving reserves, and boot ERISC1 + nc_tramp +
    // overlay_decode.
    void load_and_boot(const std::string &ttq_path, TtFirmwareBackend backend = TtFirmwareBackend::silicon,
                       const char *sim_path = nullptr, bool load_prefill_weights = false,
                       uint32_t max_blocks_to_load = kNumBlocks, const std::string &mtp_ttq_path = "",
                       const std::string &draft_lmhead_ttq_path = "",
                       // --- S6_VISION ---
                       const std::string &vision_ttq_path = ""
                       // --- /S6_VISION ---
    );

    void shutdown();
    void mark_faulted() { faulted_ = true; }
    bool is_faulted() const { return faulted_; }

    // Switch live overlay via resident 0x17F000 nc_tramp (< 0.5 ms, zero host BRISC/ERISC resets)
    // and enforce Hard Law #7 (850 MHz default cap on P300 for overlay_prefill, 1350 MHz for overlay_decode).
    double switch_overlay(NcActiveOverlay target);
    double last_pure_tramp_us() const {
        return last_pure_tramp_us_;
    }

    // Zero all GDP SSM/conv states (all 5 rollback slots for `slot`) and DSA tail metadata (all 9 layers,
    // live+stage0+stage1) for user slot `slot` (0..7) on all 4 chips.
    void reset_slot(uint32_t slot = 0u);
    void zero_dsa_pages(uint32_t slot, uint32_t num_pages);

    // Execute one decode step (B1R1..B8R4, M in [1..32]) on 4 chips.
    void decode_step(const NcDecodeArgs &args, std::vector<float> *logits_out = nullptr,
                     std::vector<float> *snaps_out = nullptr, NcStepTiming *timing_out = nullptr,
                     std::vector<NcTop64Row> *top64_out = nullptr);

    // Execute one prefill chunk (1 <= C <= 512) via 3-TRISC 64x64 GEMM + barrier-free 512-expert MoE on 4 chips
    // (automatically switches live via nc_tramp + enforces Hard Law #7 850 MHz default cap on P300).
    void prefill_chunk(const NcPrefillArgs &args, std::vector<float> *logits_out = nullptr,
                       std::vector<float> *snaps_out = nullptr, NcStepTiming *timing_out = nullptr);

    // Prefill an arbitrary prompt in chunks of `chunk_size` (<= 512), returning last-token logits/snaps if requested.
    void prefill_prompt(const std::vector<uint32_t> &token_ids, uint32_t start_pos = 0u, uint32_t slot = 0u,
                        uint32_t chunk_size = NC_PF_MAX_CHUNK, bool run_lm_head_on_last = true,
                        uint32_t max_blocks = NC_NUM_BLOCKS, bool dump_snaps_on_last = false,
                        std::vector<float> *logits_out = nullptr, std::vector<float> *snaps_out = nullptr,
                        NcStepTiming *total_timing_out = nullptr);

    // Interleaved chunked target + MTP prefill for a prompt [t_0 .. t_{P-1}]:
    // populates target GDP+DSA KV for [0..P-1], saves h_{P-1} to mtp_hidden[slot], and populates MTP KV layer 8
    // for [0..P-2] with ZERO overlay switches between target and MTP prefill chunks!
    void prefill_prompt_with_mtp(const std::vector<uint32_t> &token_ids, uint32_t start_pos = 0u, uint32_t slot = 0u,
                                 uint32_t chunk_size = NC_PF_MAX_CHUNK, bool run_lm_head_on_last = true,
                                 std::vector<float> *logits_out = nullptr, NcStepTiming *target_timing_out = nullptr,
                                 NcStepTiming *mtp_timing_out = nullptr);

    // Execute one MTP prefill chunk on overlay_prefill (kv_only=true by default; full_parity=true for Hard Law #6).
    void mtp_prefill_chunk(const std::vector<uint32_t> &next_tok_ids, uint32_t start_pos, uint32_t slot = 0u,
                           bool full_parity_mode = false, NcStepTiming *timing_out = nullptr,
                           const std::vector<uint16_t> *embed_override_bf16 = nullptr);

    // Execute one MTP decode step (NC_OP_MTP_STEP) on overlay_decode 5-RISC lockstep.
    void mtp_step(const NcMtpStepArgs &args, std::vector<NcTop64Row> *top64_out = nullptr,
                  std::vector<float> *logits_out = nullptr, NcStepTiming *timing_out = nullptr);

    // Commit accepted DSA KV tokens across all 8 target DSA layers in parallel (NC_OP_COMMIT_SPEC).
    void commit_spec(const NcCommitSpecArgs &args, NcStepTiming *timing_out = nullptr);

    // Fast Top-64 readback (64B-aligned split-band from ch0) and exact single-row 262K fallback readback / compute.
    void read_top64_rows(uint32_t n_rows, std::vector<NcTop64Row> &out) const;
    void read_top64_and_cycles(uint32_t n_rows, std::vector<NcTop64Row> *top64_out,
                               const std::vector<NcTop64ReadHint> *hints, uint32_t cyc_out[6]) const;
    void read_single_logit_row(bool is_draft, uint32_t total_lm_rows, uint32_t row_idx, std::vector<float> &out) const;
    void read_logit_rows_parallel(bool is_draft, uint32_t total_lm_rows, const std::vector<uint32_t> &want_rows,
                                  std::vector<std::vector<float>> &out_rows) const;
    void compute_single_logit_row(bool is_mtp, uint32_t h_row_idx, bool use_draft_bfp4, std::vector<float> &out);
    void compute_logit_rows_parallel(bool is_mtp, const std::vector<uint32_t> &h_row_indices, bool use_draft_bfp4,
                                     std::vector<std::vector<float>> &out_rows);
    void run_lmh_only_top64(uint32_t h_row_idx, bool is_mtp, bool use_draft_bfp4, bool use_grammar_mask,
                            NcTop64Row &out_row);
    void upload_grammar_mask(uint32_t row_idx, const uint16_t *masks_4chips);
    void write_page_table_slot(uint32_t slot, const uint32_t *pages, uint32_t n_pages);
    void cache_copy(uint32_t dir, uint32_t snap_slot, uint32_t slot, uint32_t gdp_phys_slot,
                    uint32_t mtp_h_row = UINT32_MAX);
    void zero_slot_fast(uint32_t slot, uint32_t gdp_phys_slot, uint32_t mtp_h_row = UINT32_MAX);
    void page_clone(uint32_t src_pid, uint32_t dst_pid);
    uint32_t num_kv_pages() const {
        return base_cfg_.max_pages_per_user;
    }
    uint32_t num_prefix_snap_slots() const {
        return (base_cfg_.num_snap_slots > 1u) ? (base_cfg_.num_snap_slots - 1u) : 0u;
    }
    void read_mtp_step_h(uint32_t row_idx, std::vector<float> &out) const;
    void read_mtp_hidden(uint32_t row_idx, std::vector<float> &out) const;
    void write_mtp_hidden(uint32_t row_idx, const std::vector<uint16_t> &bf16_row);
    void write_pf_hidden_rows(const std::vector<uint16_t> &bf16_rows, uint32_t num_rows);

    // Read raw GDP SSM + conv states or DSA paged KV blocks for parity / rollback verification.
    void read_gdp_state(uint32_t gdp_idx, uint32_t slot, std::vector<float> &ssm_out,
                        std::vector<uint16_t> &conv_out) const;
    void read_gdp_state_phys(uint32_t gdp_idx, uint32_t phys_slot, std::vector<float> &ssm_out,
                             std::vector<uint16_t> &conv_out) const;
    void read_dsa_tail(uint32_t dsa_idx, uint32_t slot, std::vector<uint8_t> &tail_out) const;
    void read_dsa_page(uint32_t dsa_idx, uint32_t page_id, std::vector<uint8_t> &page_out) const;
    void read_dsa_tail_layer(uint32_t layer_idx, uint32_t tail_slot, std::vector<uint8_t> &tail_out) const;
    void read_dsa_page_layer(uint32_t layer_idx, uint32_t page_id, std::vector<uint8_t> &page_out) const;

    // Re-partition the 1,024-page (256K-token) DSA KV pool equally across active batch size B (1..8):
    // B=1 gets all 1,024 pages (262,144 tokens!), B=2 -> 512 (131K), B=4 -> 256 (65K), B=8 -> 128 (32K).
    void configure_page_table_for_batch(uint32_t batch_size);
    uint32_t stitch_slot0_prepend_pages(const std::vector<uint32_t> &extra_pages);
    uint32_t active_pages_per_slot() const {
        return active_batch_pages_;
    }

    // Warm prefix-cache snapshot/restore (all 32 GDP + all 9 DSA incl. MTP KV layer 8 + h_{P-1}).
    void snapshot_prefix_state(uint32_t slot, uint32_t live_gdp_phys_slot, uint32_t prompt_len,
                               NcPrefixCacheSnap &snap, uint32_t mtp_h_row = UINT32_MAX) const;
    void restore_prefix_state(uint32_t slot, uint32_t dst_gdp_phys_slot, const NcPrefixCacheSnap &snap,
                              uint32_t mtp_h_row = UINT32_MAX);

    bool has_mtp() const {
        return mtp_loaded_;
    }
    bool has_draft_bfp4_lmhead() const {
        return draft_lmhead_loaded_;
    }
    bool is_expert_bfp4() const {
        return layers_[0].wfmt_expert == NC_WFMT_BFP4;
    }
    const NcMemoryLedger &ledger() const {
        return ledger_;
    }
    const TtQb2Session &session() const {
        return sess_;
    }
    TtQb2Session &session() {
        return sess_;
    }
    NcActiveOverlay active_overlay() const {
        return active_ovl_;
    }
    void set_profile_enabled(bool enabled) {
        profile_enabled_ = enabled;
    }
    uint32_t prefill_fmax_mhz() const {
        return prefill_fmax_mhz_;
    }
    uint32_t vision_fmax_mhz() const {
        return vision_fmax_mhz_;
    }
    bool profile_enabled() const {
        return profile_enabled_;
    }
    void print_memory_ledger() const;
    // --- S6_VISION ---
    static constexpr uint32_t kDefaultVisionFlags = NC_VIS_FLAG_HIFI2_GEMM | NC_VIS_FLAG_HIFI2_FA;
    void encode_vision(const std::vector<uint16_t> &patches_bf16_588, uint32_t h_p, uint32_t w_p,
                       std::vector<uint16_t> &out_bf16, NcVisionTiming *timing_out = nullptr,
                       uint32_t flags = kDefaultVisionFlags, uint32_t dump_stage_id = 0u,
                       std::vector<float> *stage_dump_out = nullptr);
    bool has_vision() const {
        return vis_loaded_;
    }
    bool vision_sp_mode() const {
        return vis_cfg_.sp_mode != 0u;
    }
    const uint16_t *tok_emb_ptr() const {
        return tok_emb_;
    }
    // --- /S6_VISION ---

  private:
    struct ChipArena {
        uint64_t ch_off[8]{};
        uint64_t ch_cap = 0xF8000000ull;

        void init(uint64_t start_off = 0x00100000ull, uint64_t cap = 0xF8000000ull) {
            ch_cap = cap;
            for (int i = 0; i < 8; ++i) {
                ch_off[i] = start_off;
            }
        }
        // Allocate identical offset across all 8 channels (64 B aligned)
        uint32_t alloc_all8(uint64_t per_ch_bytes, uint64_t align = 64ull) {
            uint64_t top = 0;
            for (int i = 0; i < 8; ++i) {
                top = std::max(top, ch_off[i]);
            }
            top = (top + align - 1ull) & ~(align - 1ull);
            if (top + per_ch_bytes > ch_cap) {
                throw std::runtime_error("GDDR6 arena overflow (all8): need " + std::to_string(top + per_ch_bytes) +
                                         " > cap " + std::to_string(ch_cap));
            }
            for (int i = 0; i < 8; ++i) {
                ch_off[i] = top + per_ch_bytes;
            }
            return uint32_t(top);
        }
        // Allocate on channel 0 only (64 B aligned)
        uint32_t alloc_ch0(uint64_t bytes, uint64_t align = 64ull) {
            const uint64_t base = (ch_off[0] + align - 1ull) & ~(align - 1ull);
            if (base + bytes > ch_cap) {
                throw std::runtime_error("GDDR6 arena overflow (ch0): need " + std::to_string(base + bytes) +
                                         " > cap " + std::to_string(ch_cap));
            }
            ch_off[0] = base + bytes;
            return uint32_t(base);
        }
    };

    void upload_weights(TtqReader &rd, bool load_prefill_weights, uint32_t max_blocks_to_load,
                        TtqReader *mtp_rd = nullptr, TtqReader *draft_lmh_rd = nullptr,
                        // --- S6_VISION ---
                        TtqReader *vis_rd = nullptr
                        // --- /S6_VISION ---
    );
    // --- S6_VISION ---
    void alloc_vision_arena(const TtqReader &vrd, bool sp_mode);
    void upload_vision_chip(size_t r, const TtqReader &vrd);
    // --- /S6_VISION ---
    void boot_trampoline_and_decode();
    void poll_decode_done(uint32_t expected_seq, uint32_t timeout_ms = 30000u);

    TtQb2Session sess_;
    std::unique_ptr<TtqReader> ttq_;
    std::unique_ptr<TtqReader> mtp_ttq_;
    std::unique_ptr<TtqReader> draft_lmh_ttq_;
    const uint16_t *tok_emb_ = nullptr; // Host-RAM mmap BF16 [262144, 3072]

    NcMemoryLedger ledger_{};
    ChipArena arena_{};
    std::array<BlockSpec, kNumBlocks> blocks_{};
    std::array<NcLayerDesc, NC_TOTAL_LAYERS> layers_{};
    NcDecCfg base_cfg_{};

    uint32_t tramp_zero_addr_ = 0u;
    uint32_t tramp_dec_bundle_addr_ = 0u;
    uint32_t tramp_dec_b1_bundle_addr_ = 0u;
    uint32_t tramp_pf_bundle_addr_ = 0u;
    uint32_t dec_brisc_dram_addr_ = 0u;
    uint32_t dec_worker_dram_addr_[4]{};
    uint32_t dec_b1_brisc_dram_addr_ = 0u;
    uint32_t dec_b1_worker_dram_addr_[4]{};
    uint32_t pf_brisc_dram_addr_ = 0u;
    uint32_t pf_ncrisc_dram_addr_ = 0u;
    uint32_t pf_trisc_dram_addr_[3]{};
    uint32_t tramp_seq_ = 0u;
    uint32_t dec_cmd_seq_ = 0u;
    uint32_t cached_dec_aiclk_mhz_ = 0u;
    uint32_t prefill_fmax_mhz_ = 1100u; // Stage 7B 1,000 Hz 4-Gate PSU certified P300 cap (4x p300c, fw 19.17.0.0)
    uint32_t vision_fmax_mhz_ = 1100u;  // Stage 7B 1,000 Hz 4-Gate PSU certified P300 cap (4x p300c, fw 19.17.0.0)
    uint32_t active_batch_pages_ = 128u;
    std::array<uint32_t, NC_MAX_BATCH> slot_page_base_{};
    std::array<uint32_t, NC_MAX_BATCH> slot_dynamic_pages_{};
    double last_pure_tramp_us_ = 0.0;
    NcActiveOverlay active_ovl_ = NcActiveOverlay::None;
    bool booted_ = false;
    bool faulted_ = false;
    bool prefill_weights_loaded_ = false;
    bool mtp_loaded_ = false;
    bool draft_lmhead_loaded_ = false;
    bool profile_enabled_ = false;
    // --- S6_VISION ---
    std::unique_ptr<TtqReader> vis_ttq_;
    NcVisCfg vis_cfg_{};
    uint32_t tramp_vis_bundle_addr_ = 0u;
    uint32_t vis_brisc_dram_addr_ = 0u;
    uint32_t vis_ncrisc_dram_addr_ = 0u;
    uint32_t vis_trisc_dram_addr_[3]{};
    bool vis_loaded_ = false;
    // --- /S6_VISION ---
};

// CLI entry points for verification and benchmarks.
int run_nc_verify_cli(int argc, char **argv);
int run_nc_verify_prefill_cli(int argc, char **argv);
int run_nc_bench_cli(int argc, char **argv);
int run_nc_verify_mtp_cli(int argc, char **argv);
int run_nc_spec_bench_cli(int argc, char **argv);
int run_nc_spec_gen_cli(int argc, char **argv);
// --- S6_VISION ---
int run_nc_vision_cli(int argc, char **argv);
// --- /S6_VISION ---

} // namespace nc
