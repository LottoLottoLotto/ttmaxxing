// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Unified CoW Paged KV Allocator + 64-Slot On-Device Hybrid Prefix Cache for NemoChonk-Nano-95B on QB2.
//   - Single unified 9-layer (8 backbone DSA + 1 MTP DSA) 256-tok BFP8 physical page pool (`num_kv_pages()`).
//   - 64 on-device GDDR6 snapshot slots (32 GDP SSM+conv + 9 DSA live tails + h_{M-1}) copied in ~0.04 ms
//     by 120 cores in parallel (`NC_OP_CACHE_COPY`).
//   - Exact boundary CoW page sharing: pages `0 .. ((M - 1) / 256) - 1` are 100% immutable for BOTH Target
//     and MTP (which lags Target by 1 token) and shared zero-copy; the single boundary page `(M - 1) / 256`
//     is CoW-cloned on-device in ~0.01 ms (`NC_OP_PAGE_CLONE`) so neither Target nor the MTP stitch ever
//     mutates a cached snapshot!
//   - Multimodal-safe cache keys: exact token sequence + exact image content hash spans (`ImageSpanTag`).
#pragma once

#include "nc_runtime.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace nc {

struct ImageSpanTag {
    uint32_t offset = 0u; // Token index of first [IMG] in prompt
    uint32_t count = 0u;  // Number of [IMG] tokens in span
    uint64_t hash_lo = 0u;
    uint64_t hash_hi = 0u;
    bool operator==(const ImageSpanTag &o) const {
        return offset == o.offset && count == o.count && hash_lo == o.hash_lo && hash_hi == o.hash_hi;
    }
};

template <typename RuntimeT> class NcPrefixCacheT {
  public:
    struct Snapshot {
        bool valid = false;
        uint32_t snap_slot = 0u; // 0 .. num_snaps_ - 1
        std::vector<uint32_t> tokens;
        std::vector<ImageSpanTag> images;
        std::vector<uint32_t> pages; // unified physical page IDs [0 .. ((M-1)/256)]
        uint64_t last_use = 0u;
        uint64_t gen = 0u;
        uint32_t hit_count = 0u;
        uint32_t pinned_count = 0u;
        bool is_sys_ckpt = false;
        int parent_idx = -1;
    };

    struct MatchResult {
        int snap_idx = -1;
        uint32_t matched_tokens = 0u;
    };

    explicit NcPrefixCacheT(RuntimeT &rt, uint32_t max_pages_override = 0u)
        : rt_(rt),
          num_snaps_(rt.num_prefix_snap_slots()),
          num_pages_((max_pages_override > 0u && max_pages_override < rt.num_kv_pages()) ? max_pages_override
                                                                                         : rt.num_kv_pages()),
          active_refs_(num_pages_, 0u),
          cache_refs_(num_pages_, 0u),
          snaps_(num_snaps_) {
        free_stack_.reserve(num_pages_);
        for (uint32_t p = num_pages_; p > 0u; --p) {
            free_stack_.push_back(p - 1u);
        }
        for (uint32_t i = 0u; i < num_snaps_; ++i) {
            snaps_[i].snap_slot = i;
        }
    }

    uint32_t num_pages() const { return num_pages_; }
    uint32_t num_snaps() const { return num_snaps_; }
    uint32_t free_pages() const { return uint32_t(free_stack_.size()); }
    uint32_t max_sys_ckpts() const { return std::max<uint32_t>(4u, num_snaps_ / 4u); }
    uint32_t page_active_refs(uint32_t pid) const { return (pid < num_pages_) ? active_refs_[pid] : 0u; }
    uint32_t page_cache_refs(uint32_t pid) const { return (pid < num_pages_) ? cache_refs_[pid] : 0u; }
    uint32_t slot_page_id(uint32_t slot, uint32_t lp) const {
        return (slot < NC_MAX_BATCH && lp < slot_pages_[slot].size()) ? slot_pages_[slot][lp] : UINT32_MAX;
    }

    // Maximum admissible prompt length guaranteeing zero cold OR cached-prefix FIFO deadlock on an idle server:
    // tot_lp = ceil((plen + 1) / 256) <= num_pages - 3, so for ANY matching snapshot m (holding shared_lp + 1 pages),
    // need = (tot_lp - shared_lp) + 2 <= num_pages - shared_lp - 1 == available_pages_with_eviction(m.snap_idx).
    static uint32_t max_admissible_prompt_tokens(uint32_t num_pages) {
        return (num_pages > 3u) ? ((num_pages - 3u) * NC_DSA_PAGE_TOKS - 1u) : 0u;
    }

    uint32_t active_pages_count() const {
        uint32_t n = 0u;
        for (uint32_t r : active_refs_) {
            if (r > 0u) {
                ++n;
            }
        }
        return n;
    }

    uint32_t cached_only_pages_count() const {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < num_pages_; ++i) {
            if (active_refs_[i] == 0u && cache_refs_[i] > 0u) {
                ++n;
            }
        }
        return n;
    }

    uint32_t valid_snapshot_count() const {
        uint32_t n = 0u;
        for (const auto &s : snaps_) {
            if (s.valid) {
                ++n;
            }
        }
        return n;
    }

    uint32_t slot_allocated_pages(uint32_t slot) const {
        return (slot < NC_MAX_BATCH) ? uint32_t(slot_pages_[slot].size()) : 0u;
    }

    uint64_t snapshot_gen(int snap_idx) const {
        if (snap_idx >= 0 && uint32_t(snap_idx) < num_snaps_ && snaps_[size_t(snap_idx)].valid) {
            return snaps_[size_t(snap_idx)].gen;
        }
        return 0u;
    }

    // Total physical pages available right now (free + evictable unpinned cached-only pages, excluding `exclude_snap`).
    uint32_t available_pages_with_eviction(int exclude_snap = -1) const {
        uint32_t evictable = 0u;
        std::vector<uint32_t> tmp = cache_refs_;
        for (uint32_t si = 0u; si < num_snaps_; ++si) {
            const Snapshot &s = snaps_[si];
            if (!s.valid || s.pinned_count > 0u || int(si) == exclude_snap) {
                continue;
            }
            for (uint32_t pid : s.pages) {
                if (tmp[pid] > 0u && --tmp[pid] == 0u && active_refs_[pid] == 0u) {
                    ++evictable;
                }
            }
        }
        return free_pages() + evictable;
    }

    // Estimate new physical pages needed for a prompt of `total_tokens` with `matched_tokens` cache hit.
    static uint32_t estimate_new_pages(uint32_t total_tokens, uint32_t matched_tokens) {
        const uint32_t tot_lp = (total_tokens + NC_DSA_PAGE_TOKS - 1u) / NC_DSA_PAGE_TOKS;
        const uint32_t shared_lp = (matched_tokens > 0u) ? ((matched_tokens - 1u) / NC_DSA_PAGE_TOKS) : 0u;
        return (tot_lp > shared_lp) ? (tot_lp - shared_lp) : 0u;
    }

    bool can_ensure_slot_capacity(uint32_t slot, uint32_t max_pos) const {
        if (slot >= NC_MAX_BATCH) {
            return false;
        }
        const uint32_t need_lp = (max_pos / NC_DSA_PAGE_TOKS) + 1u;
        if (need_lp > num_pages_) {
            return false;
        }
        const uint32_t have_lp = uint32_t(slot_pages_[slot].size());
        if (need_lp <= have_lp) {
            return true;
        }
        return available_pages_with_eviction(-1) >= (need_lp - have_lp);
    }

    // Longest exact snapshot match strictly `< tokens.size()` (always run >= 1 token to obtain logits).
    MatchResult find_longest_match(const std::vector<uint32_t> &tokens,
                                   const std::vector<ImageSpanTag> &images) const {
        MatchResult best{};
        if (tokens.size() <= 1u || num_snaps_ == 0u) {
            return best;
        }
        const uint32_t max_match = uint32_t(tokens.size() - 1u);
        for (uint32_t i = 0u; i < num_snaps_; ++i) {
            const Snapshot &s = snaps_[i];
            if (!s.valid || s.tokens.empty()) {
                continue;
            }
            const uint32_t slen = uint32_t(s.tokens.size());
            if (slen > max_match || slen <= best.matched_tokens) {
                continue;
            }
            if (std::memcmp(s.tokens.data(), tokens.data(), size_t(slen) * sizeof(uint32_t)) != 0) {
                continue;
            }
            if (!images_match_prefix(s.images, images, slen)) {
                continue;
            }
            best.snap_idx = int(i);
            best.matched_tokens = slen;
        }
        return best;
    }

    void pin_snapshot(int snap_idx) {
        if (snap_idx >= 0 && uint32_t(snap_idx) < num_snaps_ && snaps_[size_t(snap_idx)].valid) {
            ++snaps_[size_t(snap_idx)].pinned_count;
            snaps_[size_t(snap_idx)].last_use = ++clock_;
        }
    }

    void unpin_snapshot(int snap_idx) {
        if (snap_idx >= 0 && uint32_t(snap_idx) < num_snaps_) {
            if (snaps_[size_t(snap_idx)].pinned_count > 0u) {
                --snaps_[size_t(snap_idx)].pinned_count;
            }
        }
    }

    void release_snapshot_if_unpinned(int snap_idx, uint64_t expected_gen) {
        if (snap_idx < 0 || uint32_t(snap_idx) >= num_snaps_) {
            return;
        }
        const Snapshot &s = snaps_[size_t(snap_idx)];
        if (s.valid && !s.is_sys_ckpt && s.pinned_count == 0u && s.hit_count == 0u &&
            (expected_gen == 0u || s.gen == expected_gen)) {
            evict_snapshot(uint32_t(snap_idx));
        }
    }

    // Release an active slot's physical KV pages cleanly (decrements active refcounts, frees 0-ref pages).
    void release_slot(uint32_t slot) {
        if (slot >= NC_MAX_BATCH) {
            return;
        }
        for (uint32_t pid : slot_pages_[slot]) {
            if (active_refs_[pid] > 0u) {
                --active_refs_[pid];
            }
            if (active_refs_[pid] == 0u && cache_refs_[pid] == 0u) {
                free_stack_.push_back(pid);
            }
        }
        slot_pages_[slot].clear();
        rt_.write_page_table_slot(slot, nullptr, 0u);
    }

    // Ensure active `slot` has physical KV pages allocated for positions `0 .. max_pos` and sync page table to device.
    void ensure_slot_capacity(uint32_t slot, uint32_t max_pos, int exclude_snap = -1) {
        if (slot >= NC_MAX_BATCH) {
            throw std::runtime_error("NcPrefixCache::ensure_slot_capacity: slot out of range");
        }
        const uint32_t need_lp = (max_pos / NC_DSA_PAGE_TOKS) + 1u;
        if (need_lp > num_pages_) {
            throw std::runtime_error("NcPrefixCache::ensure_slot_capacity: exceeds max KV pages");
        }
        auto &sp = slot_pages_[slot];
        if (sp.size() >= need_lp) {
            return;
        }
        sp.reserve(need_lp);
        while (sp.size() < need_lp) {
            const uint32_t pid = alloc_page_or_evict(exclude_snap);
            ++active_refs_[pid];
            sp.push_back(pid);
        }
        rt_.write_page_table_slot(slot, sp.data(), uint32_t(sp.size()));
    }

    // Restore snapshot `snap_idx` into active `slot` (with live `gdp_phys_slot = slot`):
    //   - Zero-copy shares pages `0 .. ((M-1)/256) - 1` (100% immutable for both Target & MTP!).
    //   - CoW-clones boundary page `(M-1)/256` on-device (`~0.01 ms`) so neither Target nor MTP stitch mutates cache!
    //   - Restores 32 GDP + 9 DSA tails + `mtp_hidden[slot]` on-device (`~0.04 ms`).
    // Returns matched length `M`.
    uint32_t restore_snapshot_to_slot(uint32_t slot, int snap_idx) {
        release_slot(slot);
        if (snap_idx < 0 || uint32_t(snap_idx) >= num_snaps_ || !snaps_[size_t(snap_idx)].valid) {
            rt_.zero_slot_fast(slot, slot, NC_PF_MTP_H_ROW);
            return 0u;
        }
        Snapshot &s = snaps_[size_t(snap_idx)];
        s.last_use = ++clock_;
        ++s.hit_count;
        const uint32_t mlen = uint32_t(s.tokens.size());
        if (mlen == 0u || s.pages.empty()) {
            rt_.zero_slot_fast(slot, slot, NC_PF_MTP_H_ROW);
            return 0u;
        }
        const uint32_t shared_lp = (mlen - 1u) / NC_DSA_PAGE_TOKS; // strict < boundary page
        auto &sp = slot_pages_[slot];
        sp.reserve(shared_lp + 1u);
        for (uint32_t lp = 0u; lp < shared_lp; ++lp) {
            const uint32_t pid = s.pages[lp];
            ++active_refs_[pid];
            sp.push_back(pid);
        }
        // CoW-clone the single boundary page `shared_lp` (must exclude `snap_idx` from eviction!)
        const uint32_t src_pid = s.pages[shared_lp];
        const uint32_t dst_pid = alloc_page_or_evict(snap_idx);
        ++active_refs_[dst_pid];
        rt_.page_clone(src_pid, dst_pid);
        sp.push_back(dst_pid);
        rt_.write_page_table_slot(slot, sp.data(), uint32_t(sp.size()));

        // Restore 32 GDP SSM+conv + 9 DSA tails + mtp_hidden[NC_PF_MTP_H_ROW] (~0.04 ms on-device)
        rt_.cache_copy(1u, s.snap_slot, slot, slot, NC_PF_MTP_H_ROW);
        return mlen;
    }

    // Save active `slot` (with live GDP physical slot `live_gdp_phys_slot`) after `prefix_len` tokens into a cache slot.
    // Returns snapshot index [0..num_snaps_-1] or -1 if caching skipped (e.g. duplicate or all slots pinned).
    int save_slot_snapshot(uint32_t slot, uint32_t live_gdp_phys_slot, const uint32_t *tok_data, uint32_t prefix_len,
                           const std::vector<ImageSpanTag> &images, bool is_sys_ckpt = false, int parent_idx = -1) {
        if (slot >= NC_MAX_BATCH || prefix_len == 0u || num_snaps_ == 0u) {
            return -1;
        }
        const uint32_t need_pages = ((prefix_len - 1u) / NC_DSA_PAGE_TOKS) + 1u;
        if (slot_pages_[slot].size() < need_pages) {
            return -1;
        }
        // 1. Deduplicate identical existing snapshot!
        for (uint32_t i = 0u; i < num_snaps_; ++i) {
            Snapshot &s = snaps_[i];
            if (s.valid && s.tokens.size() == prefix_len &&
                std::memcmp(s.tokens.data(), tok_data, size_t(prefix_len) * sizeof(uint32_t)) == 0 &&
                images_match_prefix(s.images, images, prefix_len)) {
                s.last_use = ++clock_;
                if (is_sys_ckpt) {
                    s.is_sys_ckpt = true;
                }
                return int(i);
            }
        }

        // Do not starve active slots of boundary-clone headroom when pool has 0 free/evictable pages.
        if (available_pages_with_eviction(-1) == 0u) {
            return -1;
        }

        // 2. If linear continuation of an unpinned non-branching parent, supersede parent slot cleanly!
        int dst_idx = -1;
        if (parent_idx >= 0 && uint32_t(parent_idx) < num_snaps_) {
            const Snapshot &p = snaps_[size_t(parent_idx)];
            if (p.valid && !p.is_sys_ckpt && p.pinned_count == 0u && p.hit_count < 2u &&
                p.tokens.size() < prefix_len) {
                dst_idx = parent_idx;
            }
        }
        if (dst_idx < 0) {
            dst_idx = choose_victim_slot(is_sys_ckpt);
        }
        if (dst_idx < 0) {
            return -1;
        }

        // Clear victim if occupied
        if (snaps_[size_t(dst_idx)].valid) {
            evict_snapshot(uint32_t(dst_idx));
        }

        // Populate new snapshot and copy device states (~0.04 ms)
        Snapshot &dst = snaps_[size_t(dst_idx)];
        dst.valid = true;
        dst.tokens.assign(tok_data, tok_data + prefix_len);
        dst.images.clear();
        for (const auto &im : images) {
            if (im.offset + im.count <= prefix_len) {
                dst.images.push_back(im);
            }
        }
        dst.pages.assign(slot_pages_[slot].begin(), slot_pages_[slot].begin() + ptrdiff_t(need_pages));
        for (uint32_t pid : dst.pages) {
            ++cache_refs_[pid];
        }
        dst.last_use = ++clock_;
        dst.gen = ++gen_seq_;
        dst.hit_count = 0u;
        dst.pinned_count = 0u;
        dst.is_sys_ckpt = is_sys_ckpt;
        dst.parent_idx = (parent_idx == dst_idx) ? -1 : parent_idx;

        rt_.cache_copy(0u, dst.snap_slot, slot, live_gdp_phys_slot, NC_PF_MTP_H_ROW);
        return dst_idx;
    }

    // After saving an intermediate snapshot at `prefix_len`, CoW-clone boundary page `(prefix_len - 1) / 256`
    // before the active slot writes further Target or MTP tokens into it, keeping cached pages 100% immutable.
    void cow_clone_boundary_if_shared(uint32_t slot, uint32_t prefix_len, int exclude_snap = -1) {
        if (slot >= NC_MAX_BATCH || prefix_len == 0u) {
            return;
        }
        const uint32_t lp = (prefix_len - 1u) / NC_DSA_PAGE_TOKS;
        auto &sp = slot_pages_[slot];
        if (lp >= sp.size()) {
            return;
        }
        const uint32_t src_pid = sp[lp];
        if (cache_refs_[src_pid] == 0u) {
            return;
        }
        if (available_pages_with_eviction(exclude_snap) == 0u) {
            if (exclude_snap >= 0 && uint32_t(exclude_snap) < num_snaps_ && snaps_[size_t(exclude_snap)].valid &&
                snaps_[size_t(exclude_snap)].pinned_count == 0u) {
                evict_snapshot(uint32_t(exclude_snap));
            }
            if (cache_refs_[src_pid] == 0u) {
                return;
            }
            if (available_pages_with_eviction(-1) == 0u) {
                for (uint32_t i = 0u; i < num_snaps_; ++i) {
                    const Snapshot &s = snaps_[i];
                    if (!s.valid || s.pinned_count > 0u) {
                        continue;
                    }
                    if (std::find(s.pages.begin(), s.pages.end(), src_pid) != s.pages.end()) {
                        evict_snapshot(i);
                    }
                }
                if (cache_refs_[src_pid] == 0u) {
                    return;
                }
                if (available_pages_with_eviction(-1) == 0u) {
                    throw std::runtime_error(
                        "NcPrefixCache::cow_clone_boundary_if_shared: boundary page pinned with no free pages");
                }
            }
        }
        const uint32_t dst_pid = alloc_page_or_evict(exclude_snap);
        ++active_refs_[dst_pid];
        rt_.page_clone(src_pid, dst_pid);
        if (active_refs_[src_pid] > 0u) {
            --active_refs_[src_pid];
        }
        if (active_refs_[src_pid] == 0u && cache_refs_[src_pid] == 0u) {
            free_stack_.push_back(src_pid);
        }
        sp[lp] = dst_pid;
        rt_.write_page_table_slot(slot, sp.data(), uint32_t(sp.size()));
    }

  private:
    static bool images_match_prefix(const std::vector<ImageSpanTag> &a, const std::vector<ImageSpanTag> &b,
                                    uint32_t prefix_len) {
        size_t ia = 0u, ib = 0u;
        while (true) {
            while (ia < a.size() && a[ia].offset >= prefix_len) {
                ++ia;
            }
            while (ib < b.size() && b[ib].offset >= prefix_len) {
                ++ib;
            }
            const bool da = (ia >= a.size());
            const bool db = (ib >= b.size());
            if (da && db) {
                return true;
            }
            if (da != db) {
                return false;
            }
            // If an image spans across `prefix_len`, it cannot match cleanly!
            if (a[ia].offset + a[ia].count > prefix_len || b[ib].offset + b[ib].count > prefix_len) {
                return false;
            }
            if (!(a[ia] == b[ib])) {
                return false;
            }
            ++ia;
            ++ib;
        }
    }

    void evict_snapshot(uint32_t idx) {
        Snapshot &s = snaps_[idx];
        if (!s.valid) {
            return;
        }
        for (uint32_t pid : s.pages) {
            if (cache_refs_[pid] > 0u) {
                --cache_refs_[pid];
            }
            if (active_refs_[pid] == 0u && cache_refs_[pid] == 0u) {
                free_stack_.push_back(pid);
            }
        }
        s.valid = false;
        s.tokens.clear();
        s.images.clear();
        s.pages.clear();
        s.hit_count = 0u;
        s.pinned_count = 0u;
        s.is_sys_ckpt = false;
        s.parent_idx = -1;
    }

    int choose_victim_slot(bool incoming_is_sys) const {
        for (uint32_t i = 0u; i < num_snaps_; ++i) {
            if (!snaps_[i].valid) {
                return int(i);
            }
        }
        uint32_t sys_cnt = 0u;
        for (const auto &s : snaps_) {
            if (s.valid && s.is_sys_ckpt) {
                ++sys_cnt;
            }
        }
        // Prefer evicting non-sys LRU snapshots first (unless sys cap reached and incoming is sys)
        int best = -1;
        uint64_t best_ts = UINT64_MAX;
        const bool evict_sys = incoming_is_sys && (sys_cnt >= max_sys_ckpts());
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t i = 0u; i < num_snaps_; ++i) {
                const Snapshot &s = snaps_[i];
                if (!s.valid || s.pinned_count > 0u) {
                    continue;
                }
                if (pass == 0 && (s.is_sys_ckpt != evict_sys)) {
                    continue;
                }
                if (s.last_use < best_ts) {
                    best_ts = s.last_use;
                    best = int(i);
                }
            }
            if (best >= 0) {
                return best;
            }
        }
        return -1;
    }

    uint32_t alloc_page_or_evict(int exclude_snap) {
        while (free_stack_.empty()) {
            // Evict LRU unpinned snapshot (preferring non-sys) that frees >= 1 page!
            int victim = -1;
            uint64_t best_ts = UINT64_MAX;
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t i = 0u; i < num_snaps_; ++i) {
                    const Snapshot &s = snaps_[i];
                    if (!s.valid || s.pinned_count > 0u || int(i) == exclude_snap) {
                        continue;
                    }
                    if (pass == 0 && s.is_sys_ckpt) {
                        continue;
                    }
                    if (s.last_use < best_ts) {
                        best_ts = s.last_use;
                        victim = int(i);
                    }
                }
                if (victim >= 0) {
                    break;
                }
            }
            if (victim < 0) {
                throw std::runtime_error("NcPrefixCache: KV page pool exhausted");
            }
            evict_snapshot(uint32_t(victim));
        }
        const uint32_t pid = free_stack_.back();
        free_stack_.pop_back();
        return pid;
    }

    RuntimeT &rt_;
    uint32_t num_snaps_ = 0u;
    uint32_t num_pages_ = 0u;
    std::vector<uint32_t> free_stack_;
    std::vector<uint32_t> active_refs_;
    std::vector<uint32_t> cache_refs_;
    std::array<std::vector<uint32_t>, NC_MAX_BATCH> slot_pages_;
    std::vector<Snapshot> snaps_;
    uint64_t clock_ = 0u;
    uint64_t gen_seq_ = 0u;
};

using NcPrefixCache = NcPrefixCacheT<NcRuntime>;

} // namespace nc
