// Host-side bare-metal runtime for DiffusionGemma-26B-A4B-it on 1x Blackhole P150a.
#include "dg_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace dg {
namespace {

constexpr uint8_t kBriscDgBin[] = {
#include "brisc_dg.inc"
};
constexpr uint8_t kWorkerDgNcriscBin[] = {
#include "worker_dg_ncrisc.inc"
};
constexpr uint8_t kWorkerDgTrisc0Bin[] = {
#include "worker_dg_trisc0.inc"
};
constexpr uint8_t kWorkerDgTrisc1Bin[] = {
#include "worker_dg_trisc1.inc"
};
constexpr uint8_t kWorkerDgTrisc2Bin[] = {
#include "worker_dg_trisc2.inc"
};

static_assert(sizeof(kBriscDgBin) < DG_CFG_ADDR, "brisc_dg overlaps DG_CFG_ADDR");
static_assert(sizeof(kWorkerDgNcriscBin) <= (DG_TRISC0_ADDR - DG_NCRISC_ADDR), "ncrisc overflow");
static_assert(sizeof(kWorkerDgTrisc0Bin) <= (DG_TRISC1_ADDR - DG_TRISC0_ADDR), "trisc0 overflow");
static_assert(sizeof(kWorkerDgTrisc1Bin) <= (DG_TRISC2_ADDR - DG_TRISC1_ADDR), "trisc1 overflow");
static_assert(sizeof(kWorkerDgTrisc2Bin) <= (0x17E000u - DG_TRISC2_ADDR), "trisc2 overflow");

constexpr uint32_t kNumBanks = 8u;
constexpr double kClkMhz = 1350.0;
constexpr float kEmbedScale = 53.0659966456864f; // sqrt(2816)

inline uint32_t align_up32(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

} // namespace

DiffusionGemmaRuntime::~DiffusionGemmaRuntime() { close(); }

void DiffusionGemmaRuntime::open_files(const std::string &dgq_path, const std::string &emb_bf16_path) {
    dgq_fd_ = ::open(dgq_path.c_str(), O_RDONLY);
    if (dgq_fd_ < 0) throw std::runtime_error("Failed to open " + dgq_path);
    struct stat st{};
    if (::fstat(dgq_fd_, &st) != 0 || st.st_size < 64) throw std::runtime_error("Invalid dgq file: " + dgq_path);
    dgq_size_ = size_t(st.st_size);
    dgq_map_ = ::mmap(nullptr, dgq_size_, PROT_READ, MAP_PRIVATE, dgq_fd_, 0);
    if (dgq_map_ == MAP_FAILED) { dgq_map_ = nullptr; throw std::runtime_error("mmap failed: " + dgq_path); }

    const auto *hdr = reinterpret_cast<const uint8_t *>(dgq_map_);
    if (std::memcmp(hdr, "DGQ1\0\0\0\0", 8) != 0) throw std::runtime_error("Bad DGQ1 magic");
    uint32_t num_entries = 0u;
    uint64_t index_off = 0u;
    std::memcpy(&num_entries, hdr + 12, 4);
    std::memcpy(&index_off, hdr + 16, 8);
    entries_.clear();
    const auto *ents = reinterpret_cast<const DgqEntry *>(hdr + index_off);
    for (uint32_t i = 0u; i < num_entries; ++i) {
        entries_[std::string(ents[i].name)] = ents[i];
    }

    emb_fd_ = ::open(emb_bf16_path.c_str(), O_RDONLY);
    if (emb_fd_ < 0) throw std::runtime_error("Failed to open " + emb_bf16_path);
    struct stat est{};
    if (::fstat(emb_fd_, &est) != 0) throw std::runtime_error("fstat failed: " + emb_bf16_path);
    emb_size_ = size_t(est.st_size);
    void *em = ::mmap(nullptr, emb_size_, PROT_READ, MAP_PRIVATE | MAP_POPULATE, emb_fd_, 0);
    if (em == MAP_FAILED) throw std::runtime_error("mmap failed: " + emb_bf16_path);
    emb_bf16_ = reinterpret_cast<const uint16_t *>(em);
}

void DiffusionGemmaRuntime::open(const std::string &dgq_path, const std::string &emb_bf16_path,
                                 uint32_t max_fa_kv_blocks) {
    close();
    const auto t0 = std::chrono::steady_clock::now();
    max_fa_kv_blocks_ = (max_fa_kv_blocks + 7u) & ~7u;

    open_files(dgq_path, emb_bf16_path);

    // Precompute SWA (theta=10000, hd=256) and FA proportional (theta=1e6, hd=512, 64 angles) RoPE inv_freq
    swa_inv_freq_.resize(DG_SWA_ROPE_ANGLES);
    for (uint32_t i = 0u; i < DG_SWA_ROPE_ANGLES; ++i) {
        swa_inv_freq_[i] = 1.0f / std::pow(10000.0f, float(2u * i) / float(DG_SWA_HDIM));
    }
    fa_inv_freq_.resize(DG_FA_ROPE_ANGLES);
    for (uint32_t i = 0u; i < DG_FA_ROPE_ANGLES; ++i) {
        fa_inv_freq_[i] = 1.0f / std::pow(1000000.0f, float(2u * i) / float(DG_FA_HDIM));
    }

    sess_.open(TtFirmwareBackend::silicon, nullptr, 1u);
    sess_.hold_all_brisc();
    sess_.apply_dvfs(1350u, true);
    num_cores_ = uint32_t(sess_.grid(0u).coords.size());

    load_weights_to_dram();
    boot_firmware();
    open_ = true;

    const double ping_ms = ping();
    startup_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[dg_runtime] Ready: DiffusionGemma-26B-A4B (30L = 25 SWA + 5 FA, 128 exp), %u cores, %u FA KV blks, boot=%.1f ms, ping=%.3f ms\n",
                num_cores_, max_fa_kv_blocks_, startup_ms_, ping_ms);
    std::fflush(stdout);
}

void DiffusionGemmaRuntime::open_synthetic(const std::string &emb_bf16_path, uint32_t max_fa_kv_blocks) {
    close();
    const auto t0 = std::chrono::steady_clock::now();
    max_fa_kv_blocks_ = (max_fa_kv_blocks + 7u) & ~7u;

    emb_fd_ = ::open(emb_bf16_path.c_str(), O_RDONLY);
    if (emb_fd_ < 0) throw std::runtime_error("Failed to open " + emb_bf16_path);
    struct stat est{};
    if (::fstat(emb_fd_, &est) != 0) throw std::runtime_error("fstat failed: " + emb_bf16_path);
    emb_size_ = size_t(est.st_size);
    void *em = ::mmap(nullptr, emb_size_, PROT_READ, MAP_PRIVATE | MAP_POPULATE, emb_fd_, 0);
    if (em == MAP_FAILED) throw std::runtime_error("mmap failed: " + emb_bf16_path);
    emb_bf16_ = reinterpret_cast<const uint16_t *>(em);

    swa_inv_freq_.resize(DG_SWA_ROPE_ANGLES);
    for (uint32_t i = 0u; i < DG_SWA_ROPE_ANGLES; ++i)
        swa_inv_freq_[i] = 1.0f / std::pow(10000.0f, float(2u * i) / float(DG_SWA_HDIM));
    fa_inv_freq_.resize(DG_FA_ROPE_ANGLES);
    for (uint32_t i = 0u; i < DG_FA_ROPE_ANGLES; ++i)
        fa_inv_freq_[i] = 1.0f / std::pow(1000000.0f, float(2u * i) / float(DG_FA_HDIM));

    sess_.open(TtFirmwareBackend::silicon, nullptr, 1u);
    sess_.hold_all_brisc();
    sess_.apply_dvfs(1350u, true);
    num_cores_ = uint32_t(sess_.grid(0u).coords.size());

    scratch_dram_addr_ = 0x00100000u;
    uint32_t bank_off = scratch_dram_addr_ + (64u << 20);

    // Helper: allocate safe non-zero BFP8/BFP4/FP32 buffers (never 0x80 / 0x08!)
    auto alloc_bfp = [&](size_t b_sz, uint8_t fill_byte) -> uint32_t {
        const uint32_t addr = bank_off;
        std::vector<uint8_t> buf(b_sz, fill_byte);
        for (uint32_t b = 0u; b < kNumBanks; ++b) sess_.write_dram(0u, b, addr, buf.data(), b_sz);
        bank_off = align_up32(bank_off + uint32_t(b_sz), 4096u);
        return addr;
    };
    auto alloc_ones_f32 = [&](size_t n_f32) -> uint32_t {
        const uint32_t addr = bank_off;
        std::vector<float> buf(n_f32, 1.0f);
        sess_.write_dram(0u, 0u, addr, buf.data(), buf.size() * sizeof(float));
        bank_off = align_up32(bank_off + uint32_t(buf.size() * sizeof(float)), 4096u);
        return addr;
    };

    // Valid small BFP8/BFP4: 0x01 has exp=1 (tiny ~2^-126) or 0x79 (121 -> ~2^-6) for exps;
    // using 0x01 everywhere gives exp=1, mant=1 -> finite tiny non-zero, zero 0x80/-0!
    lm_head_dram_ = alloc_bfp(size_t(DG_VOCAB_SPB) * DG_DIM_TILES * 272u, 0x01u);
    final_norm_dram_ = alloc_ones_f32(DG_DIM);
    sc_norm_dram_ = alloc_ones_f32(DG_DIM);
    sc_gu_dram_ = alloc_bfp(17u * 2u * DG_DIM_TILES * 272u, 0x01u);
    sc_dn_dram_ = alloc_bfp(DG_DIM_SPB * DG_DENSE_TILES * 272u, 0x01u);

    // One shared SWA weight set + one shared FA weight set (100% real sizes, realistic DRAM layout!)
    const uint32_t swa_qkv = alloc_bfp(64u * DG_DIM_TILES * 272u, 0x01u);
    const uint32_t fa_qkv  = alloc_bfp(72u * DG_DIM_TILES * 272u, 0x01u);
    const uint32_t swa_o   = alloc_bfp(DG_DIM_SPB * 256u * 272u, 0x01u);
    const uint32_t fa_o    = alloc_bfp(DG_DIM_SPB * 512u * 272u, 0x01u);
    const uint32_t mlp_gu  = alloc_bfp(17u * 2u * DG_DIM_TILES * 272u, 0x01u);
    const uint32_t mlp_dn  = alloc_bfp(DG_DIM_SPB * DG_DENSE_TILES * 272u, 0x01u);
    // Give router varied bytes (no 0x80) so all 128 experts get exercised!
    const uint32_t rtr_addr = bank_off;
    {
        const size_t rsz = 1u * DG_DIM_TILES * 272u;
        std::vector<uint8_t> rbuf(rsz);
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            for (size_t i = 0; i < rsz; ++i) rbuf[i] = uint8_t(1u + ((i * 37u + b * 13u) % 120u));
            sess_.write_dram(0u, b, rtr_addr, rbuf.data(), rsz);
        }
        bank_off = align_up32(bank_off + uint32_t(rsz), 4096u);
    }
    const uint32_t exp_gu  = alloc_bfp(size_t(DG_NUM_EXPERTS) * 6u * 2u * DG_DIM_TILES * 144u, 0x11u);
    const uint32_t exp_dn  = alloc_bfp(size_t(DG_NUM_EXPERTS) * DG_DIM_SPB * DG_MOE_TILES * 144u, 0x11u);
    const uint32_t swa_nrm = alloc_ones_f32(8u * DG_DIM + 2u * DG_SWA_HDIM + DG_NUM_EXPERTS + 1u);
    const uint32_t fa_nrm  = alloc_ones_f32(8u * DG_DIM + 2u * DG_FA_HDIM + DG_NUM_EXPERTS + 1u);

    uint32_t swa_idx = 0u, fa_idx = 0u;
    for (uint32_t l = 0u; l < DG_NUM_LAYERS; ++l) {
        const bool is_fa = ((l + 1u) % 6u == 0u);
        DgLayerDesc &L = layers_[l];
        std::memset(&L, 0, sizeof(L));
        L.is_fa = is_fa ? 1u : 0u;
        L.sub_idx = is_fa ? fa_idx : swa_idx;
        L.kv_layer_off = is_fa ? (fa_idx * DG_FA_LAYER_BLK_B) : (swa_idx * DG_SWA_LAYER_BLK_B);
        if (is_fa) ++fa_idx; else ++swa_idx;
        L.qkv_dram = is_fa ? fa_qkv : swa_qkv;
        L.o_dram = is_fa ? fa_o : swa_o;
        L.mlp_gu_dram = mlp_gu;
        L.mlp_dn_dram = mlp_dn;
        L.router_dram = rtr_addr;
        L.exp_gu_dram = exp_gu;
        L.exp_dn_dram = exp_dn;
        L.norms_dram = is_fa ? fa_nrm : swa_nrm;
        L.enc_layer_scalar = 1.0f;
        L.dec_layer_scalar = 1.0f;
        L.qkv_fmt = DG_WFMT_BFP8;
        L.o_fmt = DG_WFMT_BFP8;
        L.mlp_fmt = DG_WFMT_BFP8;
    }

    swa_kv_base_ = align_up32(bank_off, 65536u);
    bank_off = align_up32(swa_kv_base_ + 2u * DG_NUM_SWA_LAYERS * DG_SWA_LAYER_BLK_B, 65536u);
    fa_kv_base_ = bank_off;

    boot_firmware();
    open_ = true;
    const double ping_ms = ping();
    startup_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[dg_runtime] SYNTHETIC Ready: %u cores, boot=%.1f ms, ping=%.3f ms\n", num_cores_, startup_ms_, ping_ms);
    std::fflush(stdout);
}

void DiffusionGemmaRuntime::close() {
    if (open_) {
        try {
            DgCmd stop{};
            stop.cmd = DG_CMD_STOP;
            launch_cmd_and_wait(stop, 2.0);
        } catch (...) {
        }
        open_ = false;
    }
    sess_.close();
    if (dgq_map_) { ::munmap(dgq_map_, dgq_size_); dgq_map_ = nullptr; }
    if (dgq_fd_ >= 0) { ::close(dgq_fd_); dgq_fd_ = -1; }
    if (emb_bf16_) { ::munmap(const_cast<uint16_t *>(emb_bf16_), emb_size_); emb_bf16_ = nullptr; }
    if (emb_fd_ >= 0) { ::close(emb_fd_); emb_fd_ = -1; }
}

void DiffusionGemmaRuntime::load_weights_to_dram() {
    const auto *base_ptr = reinterpret_cast<const uint8_t *>(dgq_map_);
    auto req = [&](const std::string &name) -> const DgqEntry & {
        auto it = entries_.find(name);
        if (it == entries_.end()) throw std::runtime_error("Missing DGQ entry: " + name);
        return it->second;
    };

    // Reserve 64 MiB scratch at 0x00100000 on all 8 banks
    scratch_dram_addr_ = 0x00100000u;
    uint32_t bank_off = scratch_dram_addr_ + (64u << 20);

    // Upload bank-0 replicated FP32 blob
    auto upload_bank0 = [&](const std::string &name) -> uint32_t {
        const DgqEntry &e = req(name);
        const uint32_t addr = bank_off;
        sess_.write_dram(0u, 0u, addr, base_ptr + e.offset, e.size_bytes);
        bank_off = align_up32(bank_off + uint32_t(e.size_bytes), 4096u);
        return addr;
    };

    // Upload uniform 8-bank-striped tensor (each bank has equal size = size_bytes / 8)
    auto upload_uniform8 = [&](const std::string &name) -> uint32_t {
        const DgqEntry &e = req(name);
        const size_t b_sz = e.size_bytes / kNumBanks;
        const uint32_t addr = bank_off;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            sess_.write_dram(0u, b, addr, base_ptr + e.offset + b * b_sz, b_sz);
        }
        bank_off = align_up32(bank_off + uint32_t(b_sz), 4096u);
        return addr;
    };

    // Upload paired 8-bank tensor where banks 0..3 have sz_hi and banks 4..7 have sz_lo
    auto upload_paired8 = [&](const std::string &name, size_t sz_hi, size_t sz_lo) -> uint32_t {
        const DgqEntry &e = req(name);
        if (4u * sz_hi + 4u * sz_lo != e.size_bytes) {
            throw std::runtime_error("Size mismatch on " + name);
        }
        const uint32_t addr = bank_off;
        size_t cur = e.offset;
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            const size_t sz = (b < 4u) ? sz_hi : sz_lo;
            sess_.write_dram(0u, b, addr, base_ptr + cur, sz);
            cur += sz;
        }
        bank_off = align_up32(bank_off + uint32_t(sz_hi), 4096u);
        return addr;
    };

    // Encoder layer scalars
    const DgqEntry &enc_sc_e = req("enc_layer_scalars.f32");
    const auto *enc_sc = reinterpret_cast<const float *>(base_ptr + enc_sc_e.offset);

    auto has_entry = [&](const std::string &name) -> bool {
        return entries_.find(name) != entries_.end();
    };

    if (has_entry("lm_head.bfp4")) {
        lm_head_dram_ = upload_uniform8("lm_head.bfp4");
        lm_head_fmt_ = DG_WFMT_BFP4;
    } else {
        lm_head_dram_ = upload_uniform8("lm_head.bfp8");
        lm_head_fmt_ = DG_WFMT_BFP8;
    }
    final_norm_dram_ = upload_bank0("final_norm.f32");
    sc_norm_dram_ = upload_bank0("self_cond.norm.f32");
    const size_t mlp_gu_hi8 = 17u * 2u * DG_DIM_TILES * 272u;
    const size_t mlp_gu_lo8 = 16u * 2u * DG_DIM_TILES * 272u;
    const size_t mlp_gu_hi4 = 17u * 2u * DG_DIM_TILES * 144u;
    const size_t mlp_gu_lo4 = 16u * 2u * DG_DIM_TILES * 144u;
    sc_gu_dram_ = upload_paired8("self_cond.gu.bfp8", mlp_gu_hi8, mlp_gu_lo8);
    sc_dn_dram_ = upload_uniform8("self_cond.dn.bfp8");

    const size_t exp_gu_hi = DG_NUM_EXPERTS * 6u * 2u * DG_DIM_TILES * 144u;
    const size_t exp_gu_lo = DG_NUM_EXPERTS * 5u * 2u * DG_DIM_TILES * 144u;

    uint32_t swa_idx = 0u, fa_idx = 0u;
    for (uint32_t l = 0u; l < DG_NUM_LAYERS; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        const bool is_fa = ((l + 1u) % 6u == 0u);
        DgLayerDesc &L = layers_[l];
        std::memset(&L, 0, sizeof(L));
        L.is_fa = is_fa ? 1u : 0u;
        L.sub_idx = is_fa ? fa_idx : swa_idx;
        L.kv_layer_off = is_fa ? (fa_idx * DG_FA_LAYER_BLK_B) : (swa_idx * DG_SWA_LAYER_BLK_B);
        if (is_fa) ++fa_idx; else ++swa_idx;

        if (has_entry(p + "qkv.bfp4")) {
            L.qkv_dram = upload_uniform8(p + "qkv.bfp4");
            L.qkv_fmt = DG_WFMT_BFP4;
        } else {
            L.qkv_dram = upload_uniform8(p + "qkv.bfp8");
            L.qkv_fmt = DG_WFMT_BFP8;
        }
        if (has_entry(p + "o.bfp4")) {
            L.o_dram = upload_uniform8(p + "o.bfp4");
            L.o_fmt = DG_WFMT_BFP4;
        } else {
            L.o_dram = upload_uniform8(p + "o.bfp8");
            L.o_fmt = DG_WFMT_BFP8;
        }
        if (has_entry(p + "mlp_gu.bfp4")) {
            L.mlp_gu_dram = upload_paired8(p + "mlp_gu.bfp4", mlp_gu_hi4, mlp_gu_lo4);
            L.mlp_dn_dram = upload_uniform8(p + "mlp_dn.bfp4");
            L.mlp_fmt = DG_WFMT_BFP4;
        } else {
            L.mlp_gu_dram = upload_paired8(p + "mlp_gu.bfp8", mlp_gu_hi8, mlp_gu_lo8);
            L.mlp_dn_dram = upload_uniform8(p + "mlp_dn.bfp8");
            L.mlp_fmt = DG_WFMT_BFP8;
        }
        L.router_dram = upload_uniform8(p + "router.bfp8");
        L.exp_gu_dram = upload_paired8(p + "exp_gu.bfp4", exp_gu_hi, exp_gu_lo);
        L.exp_dn_dram = upload_uniform8(p + "exp_dn.bfp4");
        L.norms_dram = upload_bank0(p + "norms.f32");

        const DgqEntry &ne = req(p + "norms.f32");
        const auto *nf = reinterpret_cast<const float *>(base_ptr + ne.offset);
        L.dec_layer_scalar = nf[(ne.size_bytes / 4u) - 1u];
        L.enc_layer_scalar = enc_sc[l];
    }

    const uint32_t weights_end = bank_off;
    swa_kv_base_ = align_up32(bank_off, 65536u);
    // 16 SWA blocks across 8 banks = 2 local blocks/bank * 25 layers * 278,528 B = ~13.3 MiB/bank!
    swa_bytes_per_bank_ = 2u * DG_NUM_SWA_LAYERS * DG_SWA_LAYER_BLK_B;
    bank_off = align_up32(swa_kv_base_ + swa_bytes_per_bank_, 65536u);

    fa_kv_base_ = bank_off;
    const uint32_t fa_local_blks = max_fa_kv_blocks_ >> 3;
    const uint64_t end_per_bank = uint64_t(fa_kv_base_) + uint64_t(fa_local_blks) * uint64_t(DG_FA_ALL_LAYERS_B);
    if (end_per_bank > (4ull << 30) - (64ull << 20)) {
        throw std::runtime_error("DRAM per-bank overflow");
    }
    std::printf("[dg_runtime] DRAM/bank: weights=%.2f GiB, kv_end=%.2f GiB / 4.00 GiB (total %.2f / 32 GiB)\n",
                double(weights_end) / double(1ull << 30),
                double(end_per_bank) / double(1ull << 30),
                double(end_per_bank) * 8.0 / double(1ull << 30));
    std::fflush(stdout);
}

void DiffusionGemmaRuntime::boot_firmware() {
    const auto &g = sess_.grid(0u);
    const uint32_t nc = uint32_t(g.coords.size());
    const uint32_t root = g.coords[0];
    const uint32_t y0 = g.rows.front();
    const uint32_t y1 = g.rows.back();

    uint32_t bw_per_bank[8]{};
    uint32_t bank_head[8]{};
    for (uint32_t ti = 0u; ti < nc; ++ti) {
        const uint32_t b = ti & 7u;
        if (bw_per_bank[b] == 0u) bank_head[b] = g.coords[ti];
        bw_per_bank[b]++;
    }

    sess_.hold_all_brisc();
    sess_.load_brisc_program(0u, kBriscDgBin, sizeof(kBriscDgBin));
    sess_.multicast_l1(0u, DG_NCRISC_ADDR, kWorkerDgNcriscBin, sizeof(kWorkerDgNcriscBin));
    sess_.multicast_l1(0u, DG_TRISC0_ADDR, kWorkerDgTrisc0Bin, sizeof(kWorkerDgTrisc0Bin));
    sess_.multicast_l1(0u, DG_TRISC1_ADDR, kWorkerDgTrisc1Bin, sizeof(kWorkerDgTrisc1Bin));
    sess_.multicast_l1(0u, DG_TRISC2_ADDR, kWorkerDgTrisc2Bin, sizeof(kWorkerDgTrisc2Bin));
    sess_.multicast_l1(0u, DG_LAYERS_ADDR, layers_, sizeof(layers_));

    std::vector<uint8_t> z(4096u, 0u);
    sess_.multicast_l1(0u, DG_SYNC_ARR_ADDR, z.data(), 2048u);
    sess_.multicast_l1(0u, DG_SYNC_GO_ADDR, z.data(), 1024u);
    sess_.multicast_l1(0u, DG_MB_ADDR, z.data(), 1024u);
    sess_.multicast_l1(0u, DG_CMD_ADDR, z.data(), sizeof(DgCmd));

    for (uint32_t ti = 0u; ti < nc; ++ti) {
        const uint32_t coord = g.coords[ti];
        const uint32_t bank = ti & 7u;
        const uint32_t tile_y = coord >> 6;
        DgCfg cfg{};
        cfg.num_cores = nc;
        cfg.core_rank = ti;
        cfg.dram_bank = bank;
        cfg.bank_sub = ti >> 3;
        cfg.bank_workers = bw_per_bank[bank];
        cfg.dram_noc0 = TtQb2Session::dram_noc0_coord(bank, tile_y);
        cfg.dram_noc1 = TtQb2Session::dram_noc1_coord(bank);
        cfg.core0_noc0 = root;
        cfg.core0_noc1 = root;
        cfg.bank_head_noc0 = bank_head[bank];
        cfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 8u));
        for (uint32_t ri = 0u; ri < cfg.num_rects; ++ri) {
            cfg.rects[ri][0] = g.col_runs[ri].first;
            cfg.rects[ri][1] = y0;
            cfg.rects[ri][2] = g.col_runs[ri].second;
            cfg.rects[ri][3] = y1;
        }
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            cfg.dram_ch_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, tile_y);
            cfg.dram_ch_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
        }
        cfg.scratch_dram_addr = scratch_dram_addr_;
        cfg.swa_kv_base = swa_kv_base_;
        cfg.fa_kv_base = fa_kv_base_;
        cfg.fa_kv_blk_stride = DG_FA_ALL_LAYERS_B;
        cfg.lm_head_dram = lm_head_dram_;
        cfg.lm_head_fmt = lm_head_fmt_;
        cfg.final_norm_dram = final_norm_dram_;
        cfg.sc_norm_dram = sc_norm_dram_;
        cfg.sc_gu_dram = sc_gu_dram_;
        cfg.sc_dn_dram = sc_dn_dram_;
        for (uint32_t cj = 0u; cj < nc && cj < DG_MAX_CORES; ++cj) cfg.all_coords[cj] = g.coords[cj];
        sess_.write_l1(0u, coord, DG_CFG_ADDR, &cfg, sizeof(cfg));
    }

    // Identity FA page table [0..max_fa_kv_blocks-1]
    std::vector<uint16_t> pt(max_fa_kv_blocks_);
    std::iota(pt.begin(), pt.end(), uint16_t(0u));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + DG_DSCR_PAGE_TABLE, pt.data(), pt.size() * sizeof(uint16_t));

    sess_.release_all_brisc();
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (sess_.read_root_l1_u32(0u, DG_CMD_ADDR + uint32_t(offsetof(DgCmd, status))) != 1u) {
        if (std::chrono::steady_clock::now() >= dl) throw std::runtime_error("brisc_dg boot timed out");
        usleep(100);
    }
    cmd_seq_ = 0u;
}

uint32_t DiffusionGemmaRuntime::launch_cmd_and_wait(DgCmd &cmd, double timeout_s) {
    const uint32_t seq = ++cmd_seq_;
    cmd.seq = seq;
    cmd.done_seq = 0u;
    const uint32_t body_off = uint32_t(offsetof(DgCmd, cmd));
    const uint32_t body_len = uint32_t(offsetof(DgCmd, cyc_total)) - body_off;
    sess_.write_root_l1(0u, DG_CMD_ADDR + body_off, reinterpret_cast<const uint8_t *>(&cmd) + body_off, body_len);
    sess_.write_root_l1_u32(0u, DG_CMD_ADDR + uint32_t(offsetof(DgCmd, done_seq)), 0u);
    sess_.write_root_l1_u32(0u, DG_CMD_ADDR + uint32_t(offsetof(DgCmd, seq)), seq);

    const auto dl = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    uint32_t polls = 0u;
    while (sess_.read_root_l1_u32(0u, DG_CMD_ADDR + uint32_t(offsetof(DgCmd, done_seq))) != seq) {
        if ((++polls & 255u) == 0u && std::chrono::steady_clock::now() >= dl) {
            DgMailbox mb_snap{};
            sess_.read_root_l1(0u, DG_MB_ADDR, &mb_snap, sizeof(mb_snap));
            const uint32_t stage = sess_.read_root_l1_u32(0u, DG_CMD_ADDR + uint32_t(offsetof(DgCmd, reserved)));
            throw std::runtime_error("brisc_dg command timed out (cmd=" + std::to_string(cmd.cmd) +
                                     ", stage=" + std::to_string(stage) +
                                     ", mb_cmd=" + std::to_string(mb_snap.cmd) + " go=" + std::to_string(mb_snap.go) +
                                     " wr=" + std::to_string(mb_snap.w_ready) + " wf=" + std::to_string(mb_snap.w_free) +
                                     " or=" + std::to_string(mb_snap.out_ready) + " si=" + std::to_string(mb_snap.sem_init_done) +
                                     " done=" + std::to_string(mb_snap.done[1]) + "," + std::to_string(mb_snap.done[2]) +
                                     "," + std::to_string(mb_snap.done[3]) + "," + std::to_string(mb_snap.done[4]) + ")");
        }
    }
    sess_.read_root_l1(0u, DG_CMD_ADDR + uint32_t(offsetof(DgCmd, cyc_total)),
                       reinterpret_cast<uint8_t *>(&cmd) + offsetof(DgCmd, cyc_total),
                       sizeof(DgCmd) - offsetof(DgCmd, cyc_total));
    return cmd.cyc_total;
}

double DiffusionGemmaRuntime::ping() {
    const auto t0 = std::chrono::steady_clock::now();
    DgCmd cmd{};
    cmd.cmd = DG_CMD_PING;
    launch_cmd_and_wait(cmd, 5.0);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void DiffusionGemmaRuntime::reset_kv() {
    cached_tokens_.clear();
    swa_snap_tokens_.clear();
    swa_snap_len_ = 0u;
}

void DiffusionGemmaRuntime::upload_rope(uint32_t start_pos, uint32_t N) {
    std::vector<float> swa_buf(N * DG_SWA_ROPE_ANGLES * 2u);
    std::vector<float> fa_buf(N * DG_FA_ROPE_ANGLES * 2u);
    for (uint32_t r = 0u; r < N; ++r) {
        const float pos = float(start_pos + r);
        float *sc = swa_buf.data() + r * (DG_SWA_ROPE_ANGLES * 2u);
        float *ss = sc + DG_SWA_ROPE_ANGLES;
        for (uint32_t i = 0u; i < DG_SWA_ROPE_ANGLES; ++i) {
            const float th = pos * swa_inv_freq_[i];
            sc[i] = std::cos(th);
            ss[i] = std::sin(th);
        }
        float *fc = fa_buf.data() + r * (DG_FA_ROPE_ANGLES * 2u);
        float *fs = fc + DG_FA_ROPE_ANGLES;
        for (uint32_t i = 0u; i < DG_FA_ROPE_ANGLES; ++i) {
            const float th = pos * fa_inv_freq_[i];
            fc[i] = std::cos(th);
            fs[i] = std::sin(th);
        }
    }
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + DG_DSCR_ROPE_SWA, swa_buf.data(), swa_buf.size() * sizeof(float));
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + DG_DSCR_ROPE_FA, fa_buf.data(), fa_buf.size() * sizeof(float));
}

void DiffusionGemmaRuntime::lookup_embeds_f32(const uint32_t *token_ids, uint32_t N, float *out_f32) const {
    for (uint32_t r = 0u; r < N; ++r) {
        const uint32_t tid = std::min(token_ids[r], DG_VOCAB_SIZE - 1u);
        const uint16_t *src = emb_bf16_ + size_t(tid) * DG_DIM;
        float *dst = out_f32 + size_t(r) * DG_DIM;
        for (uint32_t d = 0u; d < DG_DIM; ++d) dst[d] = bf16_to_f32(src[d]) * kEmbedScale;
    }
}

void DiffusionGemmaRuntime::compute_soft_embeds_f32(const DgTokenSample *samples, uint32_t N, float *out_f32) const {
    // Parallel across 8 host threads: 256 tokens * 64 top-k * 2816 dims -> < 0.5 ms on Ryzen 9 9950X!
    const uint32_t n_thr = 8u;
    std::vector<std::thread> thrs;
    thrs.reserve(n_thr);
    for (uint32_t t = 0u; t < n_thr; ++t) {
        thrs.emplace_back([&, t]() {
            for (uint32_t r = t; r < N; r += n_thr) {
                float *dst = out_f32 + size_t(r) * DG_DIM;
                std::memset(dst, 0, DG_DIM * sizeof(float));
                const DgTokenSample &S = samples[r];
                for (uint32_t k = 0u; k < DG_TOP_SAMPLE_K; ++k) {
                    const float p = S.top_prob[k] * kEmbedScale;
                    if (p < 1e-7f) continue;
                    const uint32_t tid = std::min(S.top_id[k], DG_VOCAB_SIZE - 1u);
                    const uint16_t *src = emb_bf16_ + size_t(tid) * DG_DIM;
                    for (uint32_t d = 0u; d < DG_DIM; ++d) dst[d] += p * bf16_to_f32(src[d]);
                }
            }
        });
    }
    for (auto &th : thrs) th.join();
}

// RapidTT-inspired 300W TDP AICLK pacer for sustained long-context prefill on Blackhole P150a.
// Polls /sys/class/tenstorrent/tenstorrent!0/tt_aiclk (~14 us) between 64-token prefill chunks
// and inserts brief rests (<= 0.3 s) before Blackhole's 1-second 300W TDP window latches its
// sticky 1/3 matmul throttle at 800 MHz. Zero overhead on short prompts.
struct BlackholeTdpPacer {
    static constexpr double kLeastMhz = 800.0;
    static constexpr double kNearMhz  = 60.0;
    static constexpr double kSteep    = 3.0;
    static constexpr double kHorizonS = 0.8;
    static constexpr double kLongestS = 0.3;
    static constexpr double kEveryS   = 0.15;
    static constexpr double kShortS   = 1.25;
    static constexpr double kFreshS   = 3.0;
    static constexpr double kPauseS   = 1.0;

    bool enabled = true;
    double busy_s = 0.0;
    uint32_t rows = 0u;
    bool has_seen = false;
    double seen_t = 0.0;
    double seen_mhz = 1350.0;
    double began_t = 0.0;
    double until_t = -kPauseS;

    static double now_s() {
        using clk = std::chrono::steady_clock;
        return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
    }

    bool read_aiclk_mhz(double &out_mhz) {
        std::ifstream f("/sys/class/tenstorrent/tenstorrent!0/tt_aiclk");
        if (!f.is_open()) {
            enabled = false;
            return false;
        }
        double val = 0.0;
        if (!(f >> val) || val <= 0.0) {
            enabled = false;
            return false;
        }
        out_mhz = val;
        return true;
    }

    void record(double chunk_s, uint32_t chunk_rows) {
        busy_s += chunk_s;
        rows += chunk_rows;
        const double now = now_s();
        if (now - chunk_s > until_t + kPauseS) {
            began_t = now - chunk_s;
        }
        until_t = now;
    }

    double maybe_rest(uint32_t remaining_rows) {
        if (!enabled || rows == 0u || busy_s < kEveryS || remaining_rows == 0u) return 0.0;
        const double busy = busy_s;
        const uint32_t r = rows;
        busy_s = 0.0;
        rows = 0u;
        if (double(remaining_rows) * busy < kShortS * double(r) && until_t < began_t + kFreshS) {
            return 0.0;
        }
        double mhz = 0.0;
        if (!read_aiclk_mhz(mhz)) return 0.0;
        const double now = now_s();
        const double then = has_seen ? seen_t : 0.0;
        const double was = has_seen ? seen_mhz : mhz;
        has_seen = true;
        seen_t = now;
        seen_mhz = mhz;
        const double dt = std::max(now - then, 1e-4);
        const double drop = std::max(0.0, was - mhz);
        const double soon = mhz - kHorizonS * drop / dt;
        const double thresh = kLeastMhz + kNearMhz;
        if (soon >= thresh) return 0.0;
        const double rest_s = std::min(kLongestS, busy * kSteep * (thresh - soon) / thresh);
        if (rest_s > 0.001) {
            std::this_thread::sleep_for(std::chrono::duration<double>(rest_s));
            return rest_s;
        }
        return 0.0;
    }
};

DgStepStats DiffusionGemmaRuntime::encode_tokens(const uint32_t *token_ids, uint32_t num_tokens, uint32_t start_pos,
                                                 bool debug_norms, std::vector<float> *out_norms) {
    DgStepStats tot{};
    std::vector<float> x_in(DG_MAX_N * DG_DIM);
    BlackholeTdpPacer pacer{};
    if (const char *env = std::getenv("DG_NO_TDP_PACE"); env && env[0] == '1') {
        pacer.enabled = false;
    }
    for (uint32_t off = 0u; off < num_tokens; off += DG_MAX_N) {
        const uint32_t ch = std::min(DG_MAX_N, num_tokens - off);
        const auto t0 = std::chrono::steady_clock::now();
        lookup_embeds_f32(token_ids + off, ch, x_in.data());
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + DG_DSCR_X_IN, x_in.data(), ch * DG_DIM * sizeof(float));
        upload_rope(start_pos + off, ch);

        DgCmd cmd{};
        cmd.cmd = DG_CMD_ENCODE;
        cmd.num_tokens = ch;
        cmd.start_pos = start_pos + off;
        cmd.cached_len = start_pos + off;
        cmd.flags = debug_norms ? 1u : 0u;
        launch_cmd_and_wait(cmd, 30.0);

        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        pacer.record(wall / 1000.0, ch);
        const uint32_t rem = (off + ch < num_tokens) ? (num_tokens - (off + ch)) : 0u;
        const double rest_s = pacer.maybe_rest(rem);
        tot.wall_ms += wall + rest_s * 1000.0;
        tot.dev_ms += double(cmd.cyc_total) / (kClkMhz * 1000.0);
        tot.qkv_ms += double(cmd.cyc_attn_qkv) / (kClkMhz * 1000.0);
        tot.fa_ms += double(cmd.cyc_attn_fa) / (kClkMhz * 1000.0);
        tot.o_ms += double(cmd.cyc_attn_o) / (kClkMhz * 1000.0);
        tot.mlp_ms += double(cmd.cyc_mlp) / (kClkMhz * 1000.0);
        tot.moe_rtr_ms += double(cmd.cyc_moe_rtr) / (kClkMhz * 1000.0);
        tot.moe_exp_ms += double(cmd.cyc_moe_exp) / (kClkMhz * 1000.0);
    }
    if (debug_norms && out_norms) {
        out_norms->resize(DG_NUM_LAYERS);
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + DG_DSCR_LAYER_NORM, out_norms->data(), DG_NUM_LAYERS * sizeof(float));
    }
    return tot;
}

DgStepStats DiffusionGemmaRuntime::decode_canvas_step(const uint32_t *canvas_ids, uint32_t cached_len,
                                                      const float *soft_embeds, float temperature, uint32_t rng_seed,
                                                      DgTokenSample *out_samples, bool debug_norms,
                                                      std::vector<float> *out_norms, bool ignore_eos) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> x_in(DG_CANVAS_LEN * DG_DIM);
    lookup_embeds_f32(canvas_ids, DG_CANVAS_LEN, x_in.data());
    sess_.write_dram(0u, 0u, scratch_dram_addr_ + DG_DSCR_X_IN, x_in.data(), x_in.size() * sizeof(float));
    if (soft_embeds) {
        sess_.write_dram(0u, 0u, scratch_dram_addr_ + DG_DSCR_SOFT_IN, soft_embeds, DG_CANVAS_LEN * DG_DIM * sizeof(float));
    }
    upload_rope(cached_len, DG_CANVAS_LEN);
    const double host_pre = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    DgCmd cmd{};
    cmd.cmd = DG_CMD_DECODE_CANVAS;
    cmd.num_tokens = DG_CANVAS_LEN;
    cmd.start_pos = cached_len;
    cmd.cached_len = cached_len;
    cmd.use_self_cond = soft_embeds ? 1u : 0u;
    cmd.inv_temperature = 1.0f / std::max(temperature, 1e-4f);
    cmd.rng_seed = rng_seed;
    cmd.flags = (debug_norms ? DG_FLAG_DEBUG_NORMS : 0u) | (ignore_eos ? DG_FLAG_IGNORE_EOS : 0u);
    launch_cmd_and_wait(cmd, 60.0);

    sess_.read_dram(0u, 0u, scratch_dram_addr_ + DG_DSCR_LMH_OUT, out_samples, DG_CANVAS_LEN * sizeof(DgTokenSample));
    if (debug_norms && out_norms) {
        out_norms->resize(DG_NUM_LAYERS);
        sess_.read_dram(0u, 0u, scratch_dram_addr_ + DG_DSCR_LAYER_NORM, out_norms->data(), DG_NUM_LAYERS * sizeof(float));
    }
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    DgStepStats st{};
    st.wall_ms = wall;
    st.dev_ms = double(cmd.cyc_total) / (kClkMhz * 1000.0);
    st.sc_ms = double(cmd.cyc_sc) / (kClkMhz * 1000.0);
    st.qkv_ms = double(cmd.cyc_attn_qkv) / (kClkMhz * 1000.0);
    st.fa_ms = double(cmd.cyc_attn_fa) / (kClkMhz * 1000.0);
    st.o_ms = double(cmd.cyc_attn_o) / (kClkMhz * 1000.0);
    st.mlp_ms = double(cmd.cyc_mlp) / (kClkMhz * 1000.0);
    st.moe_rtr_ms = double(cmd.cyc_moe_rtr) / (kClkMhz * 1000.0);
    st.moe_exp_ms = double(cmd.cyc_moe_exp) / (kClkMhz * 1000.0);
    st.lmh_ms = double(cmd.cyc_lmh) / (kClkMhz * 1000.0);
    st.host_ms = host_pre;
    if (std::getenv("DG_PROF") != nullptr) {
        const double inv = 1.0 / (kClkMhz * 1000.0);
        std::fprintf(stderr,
                     "[prof] kv_pack=%.2f fa_1d=%.2f | rtr_norm=%.2f | exp_gath=%.2f exp_gu=%.2f exp_dn=%.2f exp_3c=%.2f ms\n",
                     cmd.cyc_sub[0] * inv, cmd.cyc_sub[1] * inv, cmd.cyc_sub[2] * inv,
                     cmd.cyc_sub[3] * inv, cmd.cyc_sub[4] * inv, cmd.cyc_sub[5] * inv, cmd.cyc_sub[6] * inv);
    }
    return st;
}

DgGenResult DiffusionGemmaRuntime::generate(const std::vector<uint32_t> &prompt_ids, const DgGenConfig &cfg) {
    DgGenResult res{};
    std::mt19937 rng(cfg.seed);
    std::uniform_int_distribution<uint32_t> vocab_dist(0u, DG_VOCAB_SIZE - 1u);

    std::vector<uint32_t> cur_ids = prompt_ids;
    uint32_t cached_len = 0u;

    // Bit-exact 64-token block prefix cache lookup!
    {
        auto lcp = [](const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) -> uint32_t {
            const uint32_t lim = uint32_t(std::min(a.size(), b.size()));
            uint32_t i = 0u;
            while (i < lim && a[i] == b[i]) ++i;
            return i;
        };
        const uint32_t c_live = lcp(prompt_ids, cached_tokens_);
        const uint32_t r_live = (c_live / 64u) * 64u;
        const uint32_t prev_end = uint32_t(cached_tokens_.size());
        const bool live_swa_intact = (r_live > 0u) && (prev_end <= r_live || (r_live < 1024u && prev_end <= 1024u));
        if (live_swa_intact) {
            cached_len = r_live;
        } else if (swa_snap_len_ >= 1024u && lcp(prompt_ids, swa_snap_tokens_) >= swa_snap_len_) {
            // Restore exact SWA ring snapshot for this 64-aligned prefix; FA KV blocks [0..swa_snap_len_) are untouched!
            const auto t_sr = std::chrono::steady_clock::now();
            for (uint32_t b = 0u; b < 8u; ++b) {
                sess_.write_dram(0u, b, swa_kv_base_, swa_snap_[b].data(), swa_bytes_per_bank_);
            }
            res.encode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sr).count();
            cached_len = swa_snap_len_;
        } else {
            // Prefix diverged: invalidate snapshot before overwriting FA KV blocks
            swa_snap_len_ = 0u;
            swa_snap_tokens_.clear();
        }
    }

    const uint32_t num_canvases = (cfg.max_new_tokens + DG_CANVAS_LEN - 1u) / DG_CANVAS_LEN;
    std::vector<DgTokenSample> samples(DG_CANVAS_LEN);
    std::vector<float> soft_embeds(DG_CANVAS_LEN * DG_DIM);

    for (uint32_t c_idx = 0u; c_idx < num_canvases; ++c_idx) {
        // 1. Encode uncached tokens into KV cache (split 1 block before prompt end on c_idx==0 for exact SWA snapshot!)
        if (c_idx == 0u && swa_bytes_per_bank_ > 0u && prompt_ids.size() >= 1088u) {
            const uint32_t snap_blk_len = ((uint32_t(prompt_ids.size()) - 64u) / 64u) * 64u;
            if (snap_blk_len >= 1024u && snap_blk_len != swa_snap_len_ && snap_blk_len > cached_len) {
                auto es0 = encode_tokens(cur_ids.data() + cached_len, snap_blk_len - cached_len, cached_len, false);
                res.encode_ms += es0.wall_ms;
                cached_len = snap_blk_len;
                for (uint32_t b = 0u; b < 8u; ++b) {
                    swa_snap_[b].resize(swa_bytes_per_bank_);
                    sess_.read_dram(0u, b, swa_kv_base_, swa_snap_[b].data(), swa_bytes_per_bank_);
                }
                swa_snap_len_ = snap_blk_len;
                swa_snap_tokens_.assign(prompt_ids.begin(), prompt_ids.begin() + snap_blk_len);
            }
        }
        const uint32_t n_enc = uint32_t(cur_ids.size()) - cached_len;
        if (n_enc > 0u) {
            auto es = encode_tokens(cur_ids.data() + cached_len, n_enc, cached_len, false);
            res.encode_ms += es.wall_ms;
            cached_len = uint32_t(cur_ids.size());
        }

        // 2. Start from random canvas and run EntropyBoundScheduler denoising loop!
        std::vector<uint32_t> canvas(DG_CANVAS_LEN);
        for (uint32_t i = 0u; i < DG_CANVAS_LEN; ++i) canvas[i] = vocab_dist(rng);

        std::vector<uint32_t> prev_argmax(DG_CANVAS_LEN, 0xFFFFFFFFu);
        uint32_t stable_streak = 0u;
        bool has_soft = false;

        for (uint32_t step = 0u; step < cfg.max_denoising_steps; ++step) {
            const float frac = float(cfg.max_denoising_steps - step) / float(cfg.max_denoising_steps);
            const float T = cfg.t_min + (cfg.t_max - cfg.t_min) * frac;

            auto ds = decode_canvas_step(canvas.data(), cached_len, has_soft ? soft_embeds.data() : nullptr,
                                         T, uint32_t(rng()), samples.data(),
                                         cfg.debug_norms && c_idx == 0u && step == 0u,
                                         (cfg.debug_norms && c_idx == 0u && step == 0u) ? &res.layer_norms : nullptr,
                                         !cfg.eos_early_stop);
            res.decode_ms += ds.wall_ms;
            res.last_step = ds;
            res.total_steps++;

            // EntropyBoundScheduler: sort positions by ascending entropy, accept cumsum - H <= entropy_bound
            std::vector<uint32_t> order(DG_CANVAS_LEN);
            std::iota(order.begin(), order.end(), 0u);
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return samples[a].entropy < samples[b].entropy;
            });
            float cum_h = 0.0f;
            std::vector<uint8_t> accepted(DG_CANVAS_LEN, 0u);
            float mean_h = 0.0f;
            for (uint32_t idx : order) {
                const float h = samples[idx].entropy;
                mean_h += h;
                if (cum_h <= cfg.entropy_bound) accepted[idx] = 1u;
                cum_h += h;
            }
            mean_h /= float(DG_CANVAS_LEN);

            // Check adaptive stopping: argmax stable across stability_threshold steps AND mean_h < confidence_threshold
            bool all_same = true;
            for (uint32_t i = 0u; i < DG_CANVAS_LEN; ++i) {
                if (samples[i].argmax_id != prev_argmax[i]) all_same = false;
                prev_argmax[i] = samples[i].argmax_id;
            }
            stable_streak = all_same ? (stable_streak + 1u) : 0u;

            if (cfg.debug_norms && (step < 6u || step + 1u == cfg.max_denoising_steps)) {
                uint32_t n_acc = 0u;
                float min_h = 1e9f, max_lg = -1e9f, sum_p0 = 0.0f;
                for (uint32_t i = 0u; i < DG_CANVAS_LEN; ++i) {
                    if (accepted[i]) ++n_acc;
                    if (samples[i].entropy < min_h) min_h = samples[i].entropy;
                    if (samples[i].max_logit > max_lg) max_lg = samples[i].max_logit;
                    sum_p0 += samples[i].top_prob[0];
                }
                std::printf("  [step %2u] T=%.3f mean_H=%.3f min_H=%.3f max_lg=%.2f mean_p0=%.4f acc=%u/256 tok0=%u/%u\n",
                            step, T, mean_h, min_h, max_lg, sum_p0 / float(DG_CANVAS_LEN), n_acc,
                            samples[0].argmax_id, samples[1].argmax_id);
            }

            if (cfg.confidence_threshold > 0.0f && stable_streak >= cfg.stability_threshold && mean_h < cfg.confidence_threshold) {
                for (uint32_t i = 0u; i < DG_CANVAS_LEN; ++i) canvas[i] = samples[i].argmax_id;
                break;
            }

            // Update canvas: accepted keep sampled_id, unaccepted renoised (or argmax on final step!)
            const bool last_step = (step + 1u >= cfg.max_denoising_steps);
            for (uint32_t i = 0u; i < DG_CANVAS_LEN; ++i) {
                canvas[i] = accepted[i] ? samples[i].sampled_id
                                        : (last_step ? samples[i].argmax_id : vocab_dist(rng));
            }

            // Compute next-step self-conditioning soft_embeddings on host from top-64 probs!
            if (step + 1u < cfg.max_denoising_steps) {
                const auto ts = std::chrono::steady_clock::now();
                compute_soft_embeds_f32(samples.data(), DG_CANVAS_LEN, soft_embeds.data());
                res.decode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
                has_soft = true;
            }
        }

        res.num_canvases++;
        bool hit_eos = false;
        const size_t prev_sz = res.tokens.size();
        for (uint32_t i = 0u; i < DG_CANVAS_LEN; ++i) {
            if (res.tokens.size() >= cfg.max_new_tokens) break;
            const uint32_t tid = canvas[i];
            cur_ids.push_back(tid);
            res.tokens.push_back(tid);
            if (cfg.eos_early_stop && (tid == 1u || tid == 106u || tid == 50u)) {
                hit_eos = true;
                break;
            }
        }
        const uint32_t emitted = uint32_t(res.tokens.size() - prev_sz);
        if (cfg.on_canvas && emitted > 0u) {
            if (!cfg.on_canvas(res.tokens.data() + prev_sz, emitted)) break;
        }
        if (hit_eos || res.tokens.size() >= cfg.max_new_tokens) break;
    }

    cached_tokens_.assign(cur_ids.begin(), cur_ids.begin() + cached_len);
    if (res.decode_ms > 0.0) {
        res.tok_per_s = double(res.tokens.size()) / (res.decode_ms / 1000.0);
    }
    return res;
}

} // namespace dg
