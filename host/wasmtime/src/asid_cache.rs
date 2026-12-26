// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Multi-Process Software ASID `memory 1` Cache & Shared RO `.so` Pinning.
//!
//! On multi-process Linux workloads (`make -j4` switching `bash`/`cc1`/`as`/`ld`,
//! or Nginx + Postgres + Redis), a naive `mm_struct` context switch calls
//! `hwFlushAll()` (`MMU_OP_RESET`), tearing down every `memory 1` (`env.guest_va`)
//! mapping to `PROT_NONE` and faulting it back in on demand—even for identical
//! cross-process read-only `.so` / `.rodata` / `.text` mappings (`libc.so`,
//! `libpython.so`, etc.).
//!
//! [`AsidMmuCache`] maintains an LRU cache of up to `N` (default [`DEFAULT_ASID_SLOTS`] = 8)
//! recently active address spaces (`pgd` / ASID) alongside the exact shadow of
//! what is currently mapped in `memory 1` (`hw_active`) and a global refcounted
//! index of cross-process shared read-only mappings (`(va_slot, mem0_off)`).
//!
//! On [`AsidMmuCache::switch_asid`], it computes the exact minimal delta between
//! the live `memory 1` aperture and `target_pgd`:
//! - **Identical `(va_slot, mem0_off, prot)`** (shared RO `.so` pages): **0 OS syscalls**
//!   (`UNMAP` and `MAP` completely skipped).
//! - **Same `va_slot` & `mem0_off`, changed `prot`**: single coalesced `PROTECT`
//!   (0 `UNMAP`/`MAP`).
//! - **Only in `current_pgd` / conflicting `mem0_off`**: coalesced `UNMAP` to `PROT_NONE`
//!   (or single overwriting `MAP` in [`SwitchMode::EagerRemap`] with fail-closed rollback),
//!   guaranteeing **100% strict cross-process isolation (zero leakage)**.
//! - **Only in `target_pgd`**: either proactively re-mapped in coalesced runs
//!   ([`SwitchMode::EagerRemap`]) or left `PROT_NONE` for lazy demand paging
//!   ([`SwitchMode::LazyDemand`]).
//!
//! # Wiring Hook for `hw_mmu.rs`
//!
//! ```ignore
//! use crate::asid_cache::{AsidMmuCache, MmuOps, SwitchMode};
//!
//! impl MmuOps for &HwMmuController {
//!     fn alias_map(&mut self, guest_va: u64, mem0_off: u64, len: u64, prot: u32) -> i32 {
//!         HwMmuController::alias_map(self, guest_va, mem0_off, len, prot)
//!     }
//!     fn unmap(&mut self, guest_va: u64, len: u64) -> i32 {
//!         HwMmuController::unmap(self, guest_va, len)
//!     }
//!     fn protect(&mut self, guest_va: u64, len: u64, prot: u32) -> i32 {
//!         HwMmuController::protect(self, guest_va, len, prot)
//!     }
//!     fn reset(&mut self) -> i32 {
//!         HwMmuController::reset(self)
//!     }
//! }
//!
//! // In `HwMmuController::handle_op`:
//! //   MMU_OP_SWITCH_ASID (6): cache.switch_asid(a, &mut ctrl)
//! //   MMU_OP_EVICT_ASID  (7): cache.evict_asid(a, &mut ctrl)
//! //   MMU_OP_MAP         (1): cache.map_range(a, b, len, prot, &mut ctrl)
//! //   MMU_OP_UNMAP       (2): cache.unmap_range(a, b, &mut ctrl)
//! //   MMU_OP_PROTECT     (3): cache.protect_range(a, b, c as u32, &mut ctrl)
//! //   MMU_OP_RESET       (4): cache.reset_all(&mut ctrl)
//! //   MMU_OP_DISCARD     (5): cache.invalidate_mem0_range(a, b, &mut ctrl); discard_mem0(a, b)
//! ```

use std::collections::{BTreeMap, BTreeSet};

/// Fixed 4 GiB size of `memory 1` (`env.guest_va`).
pub const APERTURE_BYTES: u64 = 1u64 << 32;

/// Default number of concurrently cached software ASIDs (`mm_struct` / `pgd`).
pub const DEFAULT_ASID_SLOTS: usize = 8;

/// Hardware protection levels matching `hw_mmu.rs` / `kw_host_jit_mmu`.
pub const MMU_PROT_NONE: u32 = 0;
pub const MMU_PROT_R: u32 = 1;
pub const MMU_PROT_RW: u32 = 2;

/// Proposed `kw_host_jit_mmu` opcodes for ASID-aware host dispatch.
pub const MMU_OP_SWITCH_ASID: u32 = 6;
pub const MMU_OP_EVICT_ASID: u32 = 7;

/// Low-level hardware MMU operations on `memory 1` (`env.guest_va`).
///
/// Mirrors the exact signatures and return-code conventions of
/// `HwMmuController` (`1` = success, `0` = invalid/unaligned/out-of-range,
/// `< 0` = OS error).
pub trait MmuOps {
    /// Alias `[mem0_off, mem0_off + len)` into `memory 1` at `[guest_va, guest_va + len)`.
    fn alias_map(&mut self, guest_va: u64, mem0_off: u64, len: u64, prot: u32) -> i32;

    /// Unmap `[guest_va, guest_va + len)` in `memory 1` back to `PROT_NONE`.
    fn unmap(&mut self, guest_va: u64, len: u64) -> i32;

    /// Update hardware protection on already-mapped `[guest_va, guest_va + len)`.
    fn protect(&mut self, guest_va: u64, len: u64, prot: u32) -> i32;

    /// Unmap all currently mapped ranges in `memory 1` back to `PROT_NONE`.
    fn reset(&mut self) -> i32;
}

impl<T: MmuOps + ?Sized> MmuOps for &mut T {
    fn alias_map(&mut self, guest_va: u64, mem0_off: u64, len: u64, prot: u32) -> i32 {
        (**self).alias_map(guest_va, mem0_off, len, prot)
    }

    fn unmap(&mut self, guest_va: u64, len: u64) -> i32 {
        (**self).unmap(guest_va, len)
    }

    fn protect(&mut self, guest_va: u64, len: u64, prot: u32) -> i32 {
        (**self).protect(guest_va, len, prot)
    }

    fn reset(&mut self) -> i32 {
        (**self).reset()
    }
}

/// Strategy for handling `target_pgd`-only granules during [`AsidMmuCache::switch_asid`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum SwitchMode {
    /// Proactively re-map `target_pgd`'s cached granules (coalesced into contiguous
    /// OS `alias_map` runs), optionally capped at `max_proactive_remaps` hottest /
    /// shared-RO granules.
    EagerRemap {
        /// Maximum number of missing `target_pgd` granules to proactively re-map
        /// per switch (`None` = re-map all cached granules of `target_pgd`).
        max_proactive_remaps: Option<usize>,
    },
    /// Differential unmap only: keep identical `(va_slot, mem0_off, prot)` mappings
    /// live (0 syscalls), update same-PA prot changes via `PROTECT`, and `UNMAP` all
    /// `current_pgd`-only or conflicting slots to `PROT_NONE`. `target_pgd`-only
    /// granules remain `PROT_NONE` until touched on demand.
    #[default]
    LazyDemand,
}

/// A single hardware-granule mapping recorded for an ASID or active in `memory 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotMapping {
    /// Offset in `memory 0` (`env.memory`), aligned to `granularity`.
    pub mem0_off: u64,
    /// Hardware protection (`MMU_PROT_R` or `MMU_PROT_RW`).
    pub prot: u32,
    /// True when this read-only mapping (`prot == MMU_PROT_R`) is shared at the
    /// exact same `(va_slot, mem0_off)` across at least two cached ASIDs.
    pub ro_shared: bool,
    /// Monotonic recency counter for hot working-set prioritization.
    pub last_touch: u64,
}

/// Key identifying a potentially cross-process shared read-only granule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SharedRoKey {
    pub va_slot: u64,
    pub mem0_off: u64,
}

/// Per-switch delta report returned by [`AsidMmuCache::switch_asid`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SwitchReport {
    /// Target `pgd` / ASID active after the switch.
    pub target_pgd: u64,
    /// True when `target_pgd` was already present in the ASID cache.
    pub cache_hit: bool,
    /// True when `target_pgd` was already the active ASID (0-syscall no-op).
    pub same_asid: bool,
    /// Granules kept live in `memory 1` with 0 syscalls (identical VA/PA/prot).
    pub kept_identical_granules: usize,
    /// Subset of `kept_identical_granules` that are cross-process `ro_shared`.
    pub kept_shared_ro_granules: usize,
    /// Granules updated in place via `PROTECT` (same VA & PA, changed prot).
    pub protected_granules: usize,
    /// Granules unmapped to `PROT_NONE` for strict isolation.
    pub unmapped_granules: usize,
    /// `target_pgd` granules proactively re-mapped on switch.
    pub remapped_granules: usize,
    /// Coalesced OS `unmap` syscalls issued during this switch.
    pub unmap_syscalls: usize,
    /// Coalesced OS `protect` syscalls issued during this switch.
    pub protect_syscalls: usize,
    /// Coalesced OS `alias_map` syscalls issued during this switch.
    pub map_syscalls: usize,
    /// Fail-safe OS `reset` syscalls issued during this switch (0 on normal path).
    pub reset_syscalls: usize,
}

impl SwitchReport {
    /// Total OS syscalls executed during this context switch.
    pub fn total_syscalls(&self) -> usize {
        self.unmap_syscalls + self.protect_syscalls + self.map_syscalls + self.reset_syscalls
    }
}

/// Cumulative counters across the lifetime of an [`AsidMmuCache`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AsidCacheStats {
    pub switches: u64,
    pub same_asid_switches: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub asid_evictions: u64,
    pub kept_identical_granules: u64,
    pub kept_shared_ro_granules: u64,
    pub protected_granules: u64,
    pub unmapped_granules: u64,
    pub remapped_granules: u64,
    pub switch_unmap_syscalls: u64,
    pub switch_protect_syscalls: u64,
    pub switch_map_syscalls: u64,
    pub switch_reset_syscalls: u64,
    pub demand_map_syscalls: u64,
    pub demand_map_skips: u64,
    pub demand_protect_syscalls: u64,
    pub invalidations_va: u64,
    pub invalidations_mem0: u64,
    pub invalidated_granules: u64,
}

#[derive(Debug)]
struct AsidEntry {
    lru_tick: u64,
    mappings: BTreeMap<u64, SlotMapping>,
}

/// Software ASID differential `memory 1` cache and cross-process shared-RO index.
///
/// # Safety Invariants
/// 1. **Zero Leakage**: At every quiescent point, `hw_active` is a strict subset of
///    `asids[current_pgd].mappings` with identical `(mem0_off, prot)` on every granule.
///    When `current_pgd == None`, `hw_active` is empty.
/// 2. **Shared RO Accuracy**: `shared_ro[(va_slot, mem0_off)]` equals the exact number
///    of cached ASIDs mapping `va_slot -> (mem0_off, MMU_PROT_R)`, and `ro_shared` is
///    `true` iff `prot == MMU_PROT_R && refcount >= 2`.
/// 3. **Reverse `mem0` Index**: `mem0_index[mem0_off]` contains the exact set of
///    `(pgd, va_slot)` pairs across all cached ASIDs currently referencing `mem0_off`,
///    enabling fast O(log M + affected) cross-ASID invalidation for COW / `munmap` /
///    balloon `MMU_OP_DISCARD`.
#[derive(Debug)]
pub struct AsidMmuCache {
    granularity: u64,
    max_asids: usize,
    mode: SwitchMode,
    current_pgd: Option<u64>,
    lru_clock: u64,
    touch_clock: u64,
    /// Exact shadow of granules currently mapped in hardware `memory 1`.
    hw_active: BTreeMap<u64, SlotMapping>,
    /// Cached per-ASID mapping tables (`pgd -> AsidEntry`), bounded by `max_asids`.
    asids: BTreeMap<u64, AsidEntry>,
    /// Global refcounted index of read-only `(va_slot, mem0_off)` granules across ASIDs.
    shared_ro: BTreeMap<SharedRoKey, u32>,
    /// Reverse index `mem0_off -> {(pgd, va_slot)}` for fast cross-ASID invalidation.
    mem0_index: BTreeMap<u64, BTreeSet<(u64, u64)>>,
    stats: AsidCacheStats,
}

impl AsidMmuCache {
    /// Create a new ASID cache with the given host hardware alias `granularity`
    /// (must be a non-zero power of two, e.g. 4096, 16384, or 65536), maximum
    /// cached ASID slot count (`max_asids >= 1`), and [`SwitchMode`].
    ///
    /// # Panics
    /// Panics if `granularity == 0`, `!granularity.is_power_of_two()`,
    /// `granularity > APERTURE_BYTES`, or `max_asids == 0`.
    pub fn new(granularity: u64, max_asids: usize, mode: SwitchMode) -> Self {
        assert!(
            granularity > 0 && granularity.is_power_of_two() && granularity <= APERTURE_BYTES,
            "granularity must be a power of two in 1..=APERTURE_BYTES, got {granularity}"
        );
        assert!(max_asids > 0, "max_asids must be >= 1");
        Self {
            granularity,
            max_asids,
            mode,
            current_pgd: None,
            lru_clock: 0,
            touch_clock: 0,
            hw_active: BTreeMap::new(),
            asids: BTreeMap::new(),
            shared_ro: BTreeMap::new(),
            mem0_index: BTreeMap::new(),
            stats: AsidCacheStats::default(),
        }
    }

    /// Create a cache with [`DEFAULT_ASID_SLOTS`] (8) slots and the given `mode`.
    pub fn with_default_slots(granularity: u64, mode: SwitchMode) -> Self {
        Self::new(granularity, DEFAULT_ASID_SLOTS, mode)
    }

    /// Host hardware alias granularity in bytes.
    pub fn granularity(&self) -> u64 {
        self.granularity
    }

    /// Maximum number of cached ASIDs.
    pub fn max_asids(&self) -> usize {
        self.max_asids
    }

    /// Current switch mode.
    pub fn mode(&self) -> SwitchMode {
        self.mode
    }

    /// Update the switch mode for subsequent [`Self::switch_asid`] calls.
    pub fn set_mode(&mut self, mode: SwitchMode) {
        self.mode = mode;
    }

    /// Currently active `pgd` / ASID, if any.
    pub fn current_pgd(&self) -> Option<u64> {
        self.current_pgd
    }

    /// Number of ASIDs currently cached (`<= max_asids`).
    pub fn cached_asid_count(&self) -> usize {
        self.asids.len()
    }

    /// Number of granules currently mapped in hardware `memory 1`.
    pub fn hw_active_count(&self) -> usize {
        self.hw_active.len()
    }

    /// Inspect a granule currently mapped in hardware `memory 1`.
    pub fn hw_active_slot(&self, va_slot: u64) -> Option<SlotMapping> {
        self.hw_active.get(&va_slot).copied()
    }

    /// Number of cached granules for a specific `pgd`, if cached.
    pub fn asid_slot_count(&self, pgd: u64) -> Option<usize> {
        self.asids.get(&pgd).map(|e| e.mappings.len())
    }

    /// Inspect a cached granule for a specific `pgd`.
    pub fn asid_slot(&self, pgd: u64, va_slot: u64) -> Option<SlotMapping> {
        self.asids.get(&pgd).and_then(|e| e.mappings.get(&va_slot)).copied()
    }

    /// Number of distinct `(va_slot, mem0_off)` RO granules shared across `>= 2` cached ASIDs.
    pub fn shared_ro_count(&self) -> usize {
        self.shared_ro.values().filter(|&&c| c >= 2).count()
    }

    /// Reference count of cached ASIDs mapping `(va_slot, mem0_off)` read-only.
    pub fn shared_ro_refcount(&self, va_slot: u64, mem0_off: u64) -> u32 {
        self.shared_ro
            .get(&SharedRoKey { va_slot, mem0_off })
            .copied()
            .unwrap_or(0)
    }

    /// Returns `true` iff `(va_slot, mem0_off)` is shared RO across `>= 2` cached ASIDs.
    pub fn is_shared_ro(&self, va_slot: u64, mem0_off: u64) -> bool {
        self.shared_ro_refcount(va_slot, mem0_off) >= 2
    }

    /// Cumulative statistics.
    pub fn stats(&self) -> AsidCacheStats {
        self.stats
    }

    /// Reset cumulative statistics without modifying cached mappings.
    pub fn reset_stats(&mut self) {
        self.stats = AsidCacheStats::default();
    }

    /// Switch the active address space to `target_pgd`, applying the exact minimal
    /// hardware delta to `memory 1` through `backend`.
    ///
    /// Guarantees strict cross-process isolation: if any underlying OS `unmap` or
    /// `protect` fails, falls back to `backend.reset()` (fail-closed) so no stale
    /// mapping from the previous ASID can ever remain exposed.
    pub fn switch_asid<B: MmuOps>(&mut self, target_pgd: u64, backend: &mut B) -> SwitchReport {
        self.stats.switches += 1;
        let mut report = SwitchReport {
            target_pgd,
            ..SwitchReport::default()
        };

        // Fast path: switching to the already-active ASID is a 0-syscall no-op.
        if self.current_pgd == Some(target_pgd) && self.asids.contains_key(&target_pgd) {
            self.lru_clock += 1;
            if let Some(entry) = self.asids.get_mut(&target_pgd) {
                entry.lru_tick = self.lru_clock;
            }
            report.cache_hit = true;
            report.same_asid = true;
            report.kept_identical_granules = self.hw_active.len();
            report.kept_shared_ro_granules =
                self.hw_active.values().filter(|m| m.ro_shared).count();
            self.stats.same_asid_switches += 1;
            self.stats.cache_hits += 1;
            self.stats.kept_identical_granules += report.kept_identical_granules as u64;
            self.stats.kept_shared_ro_granules += report.kept_shared_ro_granules as u64;
            return report;
        }

        let cache_hit = self.asids.contains_key(&target_pgd);
        report.cache_hit = cache_hit;
        if cache_hit {
            self.stats.cache_hits += 1;
        } else {
            self.stats.cache_misses += 1;
            if self.asids.len() >= self.max_asids {
                self.evict_lru_victim(target_pgd);
            }
            self.asids.insert(
                target_pgd,
                AsidEntry {
                    lru_tick: 0,
                    mappings: BTreeMap::new(),
                },
            );
        }

        self.lru_clock += 1;
        if let Some(entry) = self.asids.get_mut(&target_pgd) {
            entry.lru_tick = self.lru_clock;
        }

        // Plan the exact minimal delta between `self.hw_active` (live memory 1)
        // and `target_pgd`'s cached mappings.
        let target_map = &self.asids[&target_pgd].mappings;

        let mut to_unmap: Vec<u64> = Vec::new();
        let mut to_protect: Vec<(u64, SlotMapping)> = Vec::new();
        let mut candidate_remaps: Vec<(u64, SlotMapping, bool)> = Vec::new(); // (va, slot, overwrites_hw)

        // 1. Classify every granule currently live in `memory 1`.
        for (&va_slot, &hw_m) in &self.hw_active {
            match target_map.get(&va_slot) {
                Some(&tgt_m) if tgt_m.mem0_off == hw_m.mem0_off && tgt_m.prot == hw_m.prot => {
                    // Exact match (e.g., shared RO libc.so): 0 OS syscalls!
                    report.kept_identical_granules += 1;
                    if tgt_m.ro_shared {
                        report.kept_shared_ro_granules += 1;
                    }
                }
                Some(&tgt_m) if tgt_m.mem0_off == hw_m.mem0_off => {
                    // Same VA and same physical page, only protection differs: fast PROTECT.
                    to_protect.push((va_slot, tgt_m));
                }
                Some(&tgt_m) => {
                    // Same VA, DIFFERENT physical page (private stack/heap collision).
                    match self.mode {
                        SwitchMode::EagerRemap { .. } => {
                            // Candidate for direct overwriting MAP (1 syscall); if dropped by
                            // proactive budget, we MUST still unmap it below!
                            candidate_remaps.push((va_slot, tgt_m, true));
                        }
                        SwitchMode::LazyDemand => {
                            // Must unmap immediately so previous ASID's page is never exposed.
                            to_unmap.push(va_slot);
                        }
                    }
                }
                None => {
                    // Present in `memory 1` from previous ASID, absent in `target_pgd`.
                    to_unmap.push(va_slot);
                }
            }
        }

        // 2. Collect `target_pgd`-only granules when in `EagerRemap` mode.
        if let SwitchMode::EagerRemap {
            max_proactive_remaps,
        } = self.mode
        {
            for (&va_slot, &tgt_m) in target_map {
                if !self.hw_active.contains_key(&va_slot) {
                    candidate_remaps.push((va_slot, tgt_m, false));
                }
            }

            if let Some(limit) = max_proactive_remaps
                && candidate_remaps.len() > limit
            {
                // Prioritize shared-RO granules, then most-recently-touched granules.
                candidate_remaps.sort_by(|a, b| {
                    b.1.ro_shared
                        .cmp(&a.1.ro_shared)
                        .then_with(|| b.1.last_touch.cmp(&a.1.last_touch))
                        .then_with(|| a.0.cmp(&b.0))
                });
                let dropped = candidate_remaps.split_off(limit);
                // Any dropped candidate that currently occupies `hw_active` with a
                // different physical page MUST be unmapped for strict isolation!
                for (va_slot, _, overwrites_hw) in dropped {
                    if overwrites_hw {
                        to_unmap.push(va_slot);
                    }
                }
            }
            // Re-sort by `va_slot` for contiguous run coalescing.
            candidate_remaps.sort_by_key(|&(va, _, _)| va);
        }

        to_unmap.sort_unstable();
        to_protect.sort_by_key(|&(va, _)| va);

        // 3. Apply UNMAPs first (coalesced contiguous VA runs) so no stale mapping
        //    from the previous ASID survives. Fail closed to `reset()` on OS error.
        let mut fail_closed = false;
        let gran = self.granularity;

        if !to_unmap.is_empty() {
            let mut idx = 0;
            while idx < to_unmap.len() {
                let run_start = to_unmap[idx];
                let mut run_count = 1usize;
                while idx + run_count < to_unmap.len()
                    && to_unmap[idx + run_count] == run_start + (run_count as u64) * gran
                {
                    run_count += 1;
                }
                let run_len = (run_count as u64) * gran;
                let rc = backend.unmap(run_start, run_len);
                report.unmap_syscalls += 1;
                if rc == 1 {
                    for &va in &to_unmap[idx..idx + run_count] {
                        self.hw_active.remove(&va);
                    }
                    report.unmapped_granules += run_count;
                } else {
                    fail_closed = true;
                    break;
                }
                idx += run_count;
            }
        }

        if fail_closed {
            // Fail closed: tear down the entire aperture so cross-process isolation is absolute.
            let _ = backend.reset();
            report.reset_syscalls += 1;
            self.hw_active.clear();
            self.current_pgd = Some(target_pgd);
            self.record_switch_stats(&report);
            return report;
        }

        // 4. Refresh `ro_shared` / `last_touch` metadata on kept identical slots.
        {
            let tgt_map = &self.asids[&target_pgd].mappings;
            for (&va_slot, hw_m) in &mut self.hw_active {
                if let Some(&tgt_m) = tgt_map.get(&va_slot)
                    && tgt_m.mem0_off == hw_m.mem0_off
                    && tgt_m.prot == hw_m.prot
                {
                    *hw_m = tgt_m;
                }
            }
        }

        // 5. Apply in-place PROTECT updates (coalesced contiguous runs with same prot).
        if !to_protect.is_empty() {
            let mut idx = 0;
            while idx < to_protect.len() {
                let (run_start, first_m) = to_protect[idx];
                let mut run_count = 1usize;
                while idx + run_count < to_protect.len() {
                    let (next_va, next_m) = to_protect[idx + run_count];
                    if next_va == run_start + (run_count as u64) * gran
                        && next_m.prot == first_m.prot
                    {
                        run_count += 1;
                    } else {
                        break;
                    }
                }
                let run_len = (run_count as u64) * gran;
                let rc = backend.protect(run_start, run_len, first_m.prot);
                report.protect_syscalls += 1;
                if rc == 1 {
                    for &(va, tgt_m) in &to_protect[idx..idx + run_count] {
                        self.hw_active.insert(va, tgt_m);
                    }
                    report.protected_granules += run_count;
                } else {
                    // Fallback: unmap the failed run so stale higher protection never lingers!
                    let urc = backend.unmap(run_start, run_len);
                    report.unmap_syscalls += 1;
                    if urc == 1 {
                        for &(va, _) in &to_protect[idx..idx + run_count] {
                            self.hw_active.remove(&va);
                        }
                        report.unmapped_granules += run_count;
                    } else {
                        let _ = backend.reset();
                        report.reset_syscalls += 1;
                        self.hw_active.clear();
                        self.current_pgd = Some(target_pgd);
                        self.record_switch_stats(&report);
                        return report;
                    }
                }
                idx += run_count;
            }
        }

        // 6. Apply proactive MAP runs in `EagerRemap` mode (coalesced contiguous VA + mem0 + prot).
        if !candidate_remaps.is_empty() {
            let mut idx = 0;
            while idx < candidate_remaps.len() {
                let (run_va, first_m, _) = candidate_remaps[idx];
                let mut run_count = 1usize;
                while idx + run_count < candidate_remaps.len() {
                    let (next_va, next_m, _) = candidate_remaps[idx + run_count];
                    let off = (run_count as u64) * gran;
                    if next_va == run_va + off
                        && next_m.mem0_off == first_m.mem0_off + off
                        && next_m.prot == first_m.prot
                    {
                        run_count += 1;
                    } else {
                        break;
                    }
                }
                let run_len = (run_count as u64) * gran;
                let rc = backend.alias_map(run_va, first_m.mem0_off, run_len, first_m.prot);
                report.map_syscalls += 1;
                if rc == 1 {
                    for &(va, tgt_m, _) in &candidate_remaps[idx..idx + run_count] {
                        self.hw_active.insert(va, tgt_m);
                    }
                    report.remapped_granules += run_count;
                } else {
                    // Any slot in this failed run that was overwriting a previous ASID's
                    // mapping MUST be unmapped so zero stale data remains exposed!
                    let any_overwrite = candidate_remaps[idx..idx + run_count]
                        .iter()
                        .any(|&(_, _, ow)| ow);
                    if any_overwrite {
                        let urc = backend.unmap(run_va, run_len);
                        report.unmap_syscalls += 1;
                        if urc == 1 {
                            for &(va, _, ow) in &candidate_remaps[idx..idx + run_count] {
                                if ow {
                                    self.hw_active.remove(&va);
                                    report.unmapped_granules += 1;
                                }
                            }
                        } else {
                            let _ = backend.reset();
                            report.reset_syscalls += 1;
                            self.hw_active.clear();
                            self.current_pgd = Some(target_pgd);
                            self.record_switch_stats(&report);
                            return report;
                        }
                    }
                }
                idx += run_count;
            }
        }

        self.current_pgd = Some(target_pgd);
        self.record_switch_stats(&report);
        report
    }

    /// Map `[guest_va, guest_va + len)` -> `[mem0_off, mem0_off + len)` with `prot`
    /// (`MMU_PROT_R` or `MMU_PROT_RW`) into the currently active ASID and `memory 1`.
    ///
    /// Fast paths:
    /// - If every granule in the range is already mapped in `memory 1` with the exact
    ///   same `(mem0_off, prot)`, skips the OS syscall completely and returns `1`.
    /// - If every granule is already mapped in `memory 1` with the exact same `mem0_off`
    ///   and only `prot` changed, upgrades/downgrades via a single `PROTECT` syscall.
    ///
    /// Returns `1` on success, `0` on invalid alignment/range/prot, `-1` if no ASID is
    /// active, or `< 0` on OS error.
    pub fn map_range<B: MmuOps>(
        &mut self,
        guest_va: u64,
        mem0_off: u64,
        len: u64,
        prot: u32,
        backend: &mut B,
    ) -> i32 {
        let Some(pgd) = self.current_pgd else {
            return -1;
        };
        if !self.validate_aligned_range(guest_va, len)
            || (mem0_off & (self.granularity - 1)) != 0
            || mem0_off.checked_add(len).is_none()
            || (prot != MMU_PROT_R && prot != MMU_PROT_RW)
        {
            return 0;
        }

        let gran = self.granularity;
        let count = (len / gran) as usize;

        // Check whether all granules are already resident in `hw_active`.
        let mut all_identical = true;
        let mut all_same_pa = true;
        for i in 0..count {
            let off = (i as u64) * gran;
            let va = guest_va + off;
            let m0 = mem0_off + off;
            match self.hw_active.get(&va) {
                Some(hw_m) if hw_m.mem0_off == m0 && hw_m.prot == prot => {}
                Some(hw_m) if hw_m.mem0_off == m0 => {
                    all_identical = false;
                }
                _ => {
                    all_identical = false;
                    all_same_pa = false;
                    break;
                }
            }
        }

        if all_identical {
            // Already live in `memory 1` (e.g., pinned shared RO `.so` page): 0 syscalls!
            self.stats.demand_map_skips += 1;
            self.touch_clock += 1;
            let tick = self.touch_clock;
            for i in 0..count {
                let va = guest_va + (i as u64) * gran;
                if let Some(hw_m) = self.hw_active.get_mut(&va) {
                    hw_m.last_touch = tick;
                }
                if let Some(entry) = self.asids.get_mut(&pgd)
                    && let Some(slot) = entry.mappings.get_mut(&va)
                {
                    slot.last_touch = tick;
                }
            }
            return 1;
        }

        if all_same_pa {
            let rc = backend.protect(guest_va, len, prot);
            self.stats.demand_protect_syscalls += 1;
            if rc != 1 {
                return rc;
            }
            self.touch_clock += 1;
            let tick = self.touch_clock;
            for i in 0..count {
                let off = (i as u64) * gran;
                let va = guest_va + off;
                let m0 = mem0_off + off;
                let slot = self.insert_asid_slot(pgd, va, m0, prot, tick);
                self.hw_active.insert(va, slot);
            }
            return 1;
        }

        let rc = backend.alias_map(guest_va, mem0_off, len, prot);
        self.stats.demand_map_syscalls += 1;
        if rc != 1 {
            return rc;
        }

        self.touch_clock += 1;
        let tick = self.touch_clock;
        for i in 0..count {
            let off = (i as u64) * gran;
            let va = guest_va + off;
            let m0 = mem0_off + off;
            let slot = self.insert_asid_slot(pgd, va, m0, prot, tick);
            self.hw_active.insert(va, slot);
        }
        1
    }

    /// Unmap `[guest_va, guest_va + len)` from the currently active ASID and `memory 1`.
    pub fn unmap_range<B: MmuOps>(&mut self, guest_va: u64, len: u64, backend: &mut B) -> i32 {
        let Some(pgd) = self.current_pgd else {
            return -1;
        };
        if !self.validate_aligned_range(guest_va, len) {
            return 0;
        }
        self.invalidate_va_range(pgd, guest_va, len, backend)
    }

    /// Update hardware protection on `[guest_va, guest_va + len)` for the active ASID.
    ///
    /// If `prot == MMU_PROT_NONE`, delegates to [`Self::unmap_range`] so `PROT_NONE`
    /// slots are removed from both `hw_active` and the active ASID cache.
    pub fn protect_range<B: MmuOps>(
        &mut self,
        guest_va: u64,
        len: u64,
        prot: u32,
        backend: &mut B,
    ) -> i32 {
        let Some(pgd) = self.current_pgd else {
            return -1;
        };
        if prot == MMU_PROT_NONE {
            return self.unmap_range(guest_va, len, backend);
        }
        if !self.validate_aligned_range(guest_va, len) || prot > MMU_PROT_RW {
            return 0;
        }

        let gran = self.granularity;
        let count = (len / gran) as usize;
        // Mirror `HwMmuController::protect`: require all granules to be currently mapped.
        for i in 0..count {
            let va = guest_va + (i as u64) * gran;
            if !self.hw_active.contains_key(&va) {
                return 0;
            }
        }

        let rc = backend.protect(guest_va, len, prot);
        self.stats.demand_protect_syscalls += 1;
        if rc != 1 {
            return rc;
        }

        self.touch_clock += 1;
        let tick = self.touch_clock;
        for i in 0..count {
            let va = guest_va + (i as u64) * gran;
            let mem0_off = self.hw_active[&va].mem0_off;
            let slot = self.insert_asid_slot(pgd, va, mem0_off, prot, tick);
            self.hw_active.insert(va, slot);
        }
        1
    }

    /// Invalidate `[va, va + len)` (outward-aligned to `granularity`) in a specific
    /// `pgd` (e.g. `munmap`, `mremap`, PTE zap, `hwFlushRange`).
    ///
    /// - Removes matching granules from `asids[pgd]` and updates `shared_ro` / `mem0_index`.
    /// - If `pgd` is the currently active ASID, unmaps any live granules in `memory 1`
    ///   in coalesced runs (failing closed to `backend.reset()` on OS error).
    /// - If `pgd` is NOT the currently active ASID, leaves `memory 1` untouched (0 syscalls),
    ///   so another process's mapping at the same VA (e.g. shared `libc.so`) stays live.
    ///
    /// Returns `1` on success, `0` if `len == 0` or `va >= APERTURE_BYTES`, `< 0` on OS error.
    pub fn invalidate_va_range<B: MmuOps>(
        &mut self,
        pgd: u64,
        va: u64,
        len: u64,
        backend: &mut B,
    ) -> i32 {
        if len == 0 || va >= APERTURE_BYTES {
            return 0;
        }
        let gran = self.granularity;
        let lo = align_down(va, gran);
        let hi_raw = va.saturating_add(len).min(APERTURE_BYTES);
        let hi = align_up(hi_raw, gran).unwrap_or(APERTURE_BYTES).min(APERTURE_BYTES);
        if hi <= lo {
            return 0;
        }

        self.stats.invalidations_va += 1;

        let keys: Vec<u64> = self
            .asids
            .get(&pgd)
            .map(|e| e.mappings.range(lo..hi).map(|(&k, _)| k).collect())
            .unwrap_or_default();

        for &va_slot in &keys {
            self.remove_asid_slot(pgd, va_slot);
            self.stats.invalidated_granules += 1;
        }

        if self.current_pgd == Some(pgd) {
            let hw_keys: Vec<u64> = self.hw_active.range(lo..hi).map(|(&k, _)| k).collect();
            return self.unmap_hw_slots(&hw_keys, backend);
        }

        1
    }

    /// Invalidate `[mem0_off, mem0_off + len)` (outward-aligned to `granularity`)
    /// across **ALL** cached ASIDs AND live `memory 1`!
    ///
    /// Must be called on:
    /// - Copy-on-Write (COW) physical folio breaks or shared-page `mprotect(PROT_WRITE)`,
    /// - Physical guest page free / page-table teardown before page reuse,
    /// - Memory balloon reclamation (`MMU_OP_DISCARD`).
    ///
    /// Returns `1` on success, `0` if `len == 0`, `< 0` on OS error (after fail-closed reset).
    pub fn invalidate_mem0_range<B: MmuOps>(
        &mut self,
        mem0_off: u64,
        len: u64,
        backend: &mut B,
    ) -> i32 {
        if len == 0 {
            return 0;
        }
        let gran = self.granularity;
        let lo = align_down(mem0_off, gran);
        let Some(end_raw) = mem0_off.checked_add(len) else {
            return 0;
        };
        let hi = align_up(end_raw, gran).unwrap_or(u64::MAX);

        self.stats.invalidations_mem0 += 1;

        // Collect all affected `(pgd, va_slot)` across every cached ASID via `mem0_index`.
        let mut affected: Vec<(u64, u64)> = Vec::new();
        for (_, pairs) in self.mem0_index.range(lo..hi) {
            affected.extend(pairs.iter().copied());
        }

        let mut hw_to_unmap: Vec<u64> = Vec::new();
        for (pgd, va_slot) in affected {
            self.remove_asid_slot(pgd, va_slot);
            self.stats.invalidated_granules += 1;
            if self.current_pgd == Some(pgd) && self.hw_active.contains_key(&va_slot) {
                hw_to_unmap.push(va_slot);
            }
        }

        if hw_to_unmap.is_empty() {
            return 1;
        }
        hw_to_unmap.sort_unstable();
        hw_to_unmap.dedup();
        self.unmap_hw_slots(&hw_to_unmap, backend)
    }

    /// Evict a process's ASID slot (e.g. Linux `exit_mmap` / process exit).
    ///
    /// - Removes `pgd` from the ASID cache and decrements all `shared_ro` refcounts.
    /// - If `pgd` is currently active, resets `memory 1` to `PROT_NONE` and clears
    ///   `current_pgd`.
    /// - If `pgd` is inactive (or not cached), issues **0 OS syscalls**.
    pub fn evict_asid<B: MmuOps>(&mut self, pgd: u64, backend: &mut B) -> i32 {
        self.remove_asid_entry(pgd);
        if self.current_pgd == Some(pgd) {
            self.current_pgd = None;
            if !self.hw_active.is_empty() {
                let rc = backend.reset();
                self.hw_active.clear();
                return rc;
            }
        }
        1
    }

    /// Hard reset of `memory 1` and all cached ASID state (`MMU_OP_RESET`).
    pub fn reset_all<B: MmuOps>(&mut self, backend: &mut B) -> i32 {
        let rc = backend.reset();
        self.hw_active.clear();
        self.asids.clear();
        self.shared_ro.clear();
        self.mem0_index.clear();
        self.current_pgd = None;
        rc
    }

    /// Verify all internal data-structure and zero-leakage isolation invariants.
    ///
    /// Intended for tests, fuzzers, and debug assertions.
    pub fn verify_invariants(&self) -> Result<(), String> {
        let gran_mask = self.granularity - 1;

        if self.asids.len() > self.max_asids {
            return Err(format!(
                "asids.len() {} exceeds max_asids {}",
                self.asids.len(),
                self.max_asids
            ));
        }

        // 1. Zero-leakage invariant: `hw_active` must be a strict subset of `asids[current_pgd]`.
        match self.current_pgd {
            None => {
                if !self.hw_active.is_empty() {
                    return Err(format!(
                        "current_pgd is None but hw_active has {} slots",
                        self.hw_active.len()
                    ));
                }
            }
            Some(cur) => {
                let Some(entry) = self.asids.get(&cur) else {
                    return Err(format!("current_pgd {cur:#x} missing from asids map"));
                };
                for (&va, &hw_m) in &self.hw_active {
                    if (va & gran_mask) != 0 || va >= APERTURE_BYTES {
                        return Err(format!("unaligned/oob hw_active va {va:#x}"));
                    }
                    let Some(&asid_m) = entry.mappings.get(&va) else {
                        return Err(format!(
                            "LEAK: hw_active va {va:#x} not present in current_pgd {cur:#x}"
                        ));
                    };
                    if hw_m.mem0_off != asid_m.mem0_off || hw_m.prot != asid_m.prot {
                        return Err(format!(
                            "LEAK/MISMATCH at va {va:#x}: hw=({:#x}, {}) vs asid=({:#x}, {})",
                            hw_m.mem0_off, hw_m.prot, asid_m.mem0_off, asid_m.prot
                        ));
                    }
                    if hw_m.ro_shared != asid_m.ro_shared {
                        return Err(format!(
                            "ro_shared mismatch at va {va:#x}: hw={} vs asid={}",
                            hw_m.ro_shared, asid_m.ro_shared
                        ));
                    }
                }
            }
        }

        // 2. Recompute expected `shared_ro` and `mem0_index` from scratch and compare.
        let mut expected_ro: BTreeMap<SharedRoKey, u32> = BTreeMap::new();
        let mut expected_m0: BTreeMap<u64, BTreeSet<(u64, u64)>> = BTreeMap::new();

        for (&pgd, entry) in &self.asids {
            for (&va, &slot) in &entry.mappings {
                if (va & gran_mask) != 0 || va >= APERTURE_BYTES {
                    return Err(format!("unaligned/oob va {va:#x} in pgd {pgd:#x}"));
                }
                if (slot.mem0_off & gran_mask) != 0 {
                    return Err(format!(
                        "unaligned mem0_off {:#x} in pgd {pgd:#x}",
                        slot.mem0_off
                    ));
                }
                if slot.prot != MMU_PROT_R && slot.prot != MMU_PROT_RW {
                    return Err(format!("invalid prot {} in pgd {pgd:#x}", slot.prot));
                }
                expected_m0
                    .entry(slot.mem0_off)
                    .or_default()
                    .insert((pgd, va));
                if slot.prot == MMU_PROT_R {
                    *expected_ro
                        .entry(SharedRoKey {
                            va_slot: va,
                            mem0_off: slot.mem0_off,
                        })
                        .or_insert(0) += 1;
                }
            }
        }

        if self.shared_ro != expected_ro {
            return Err(format!(
                "shared_ro index mismatch: actual={:?} expected={:?}",
                self.shared_ro, expected_ro
            ));
        }
        if self.mem0_index != expected_m0 {
            return Err("mem0_index mismatch vs per-ASID tables".to_string());
        }

        // 3. Check `ro_shared` flag on every slot of every ASID.
        for (&pgd, entry) in &self.asids {
            for (&va, &slot) in &entry.mappings {
                let expect_shared = slot.prot == MMU_PROT_R
                    && expected_ro
                        .get(&SharedRoKey {
                            va_slot: va,
                            mem0_off: slot.mem0_off,
                        })
                        .copied()
                        .unwrap_or(0)
                        >= 2;
                if slot.ro_shared != expect_shared {
                    return Err(format!(
                        "ro_shared flag mismatch in pgd {pgd:#x} va {va:#x}: got {}, expected {expect_shared}",
                        slot.ro_shared
                    ));
                }
            }
        }

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    fn validate_aligned_range(&self, va: u64, len: u64) -> bool {
        let mask = self.granularity - 1;
        if len == 0 || (va & mask) != 0 || (len & mask) != 0 {
            return false;
        }
        matches!(va.checked_add(len), Some(end) if end <= APERTURE_BYTES)
    }

    fn record_switch_stats(&mut self, report: &SwitchReport) {
        self.stats.kept_identical_granules += report.kept_identical_granules as u64;
        self.stats.kept_shared_ro_granules += report.kept_shared_ro_granules as u64;
        self.stats.protected_granules += report.protected_granules as u64;
        self.stats.unmapped_granules += report.unmapped_granules as u64;
        self.stats.remapped_granules += report.remapped_granules as u64;
        self.stats.switch_unmap_syscalls += report.unmap_syscalls as u64;
        self.stats.switch_protect_syscalls += report.protect_syscalls as u64;
        self.stats.switch_map_syscalls += report.map_syscalls as u64;
        self.stats.switch_reset_syscalls += report.reset_syscalls as u64;
    }

    /// Coalesced unmap of sorted `hw_keys` from `memory 1` and `self.hw_active`.
    /// Fails closed to `backend.reset()` if any OS `unmap` fails.
    fn unmap_hw_slots<B: MmuOps>(&mut self, hw_keys: &[u64], backend: &mut B) -> i32 {
        if hw_keys.is_empty() {
            return 1;
        }
        let gran = self.granularity;
        let mut idx = 0;
        while idx < hw_keys.len() {
            let run_start = hw_keys[idx];
            let mut run_count = 1usize;
            while idx + run_count < hw_keys.len()
                && hw_keys[idx + run_count] == run_start + (run_count as u64) * gran
            {
                run_count += 1;
            }
            let run_len = (run_count as u64) * gran;
            let rc = backend.unmap(run_start, run_len);
            if rc != 1 {
                let _ = backend.reset();
                self.hw_active.clear();
                return rc;
            }
            for &va in &hw_keys[idx..idx + run_count] {
                self.hw_active.remove(&va);
            }
            idx += run_count;
        }
        1
    }

    fn insert_asid_slot(
        &mut self,
        pgd: u64,
        va_slot: u64,
        mem0_off: u64,
        prot: u32,
        last_touch: u64,
    ) -> SlotMapping {
        // Detach any prior mapping at `va_slot` in `pgd` first.
        self.remove_asid_slot(pgd, va_slot);

        self.mem0_index
            .entry(mem0_off)
            .or_default()
            .insert((pgd, va_slot));

        let ro_shared = if prot == MMU_PROT_R {
            let key = SharedRoKey { va_slot, mem0_off };
            let count = self.shared_ro.entry(key).or_insert(0);
            *count += 1;
            let new_count = *count;
            if new_count == 2 {
                // Upgrade the previously sole owner to `ro_shared = true`.
                self.set_ro_shared_flag(va_slot, mem0_off, true);
            }
            new_count >= 2
        } else {
            false
        };

        let slot = SlotMapping {
            mem0_off,
            prot,
            ro_shared,
            last_touch,
        };
        if let Some(entry) = self.asids.get_mut(&pgd) {
            entry.mappings.insert(va_slot, slot);
        }
        slot
    }

    fn remove_asid_slot(&mut self, pgd: u64, va_slot: u64) {
        let old = self
            .asids
            .get_mut(&pgd)
            .and_then(|entry| entry.mappings.remove(&va_slot));
        let Some(old) = old else {
            return;
        };

        if let Some(set) = self.mem0_index.get_mut(&old.mem0_off) {
            set.remove(&(pgd, va_slot));
            if set.is_empty() {
                self.mem0_index.remove(&old.mem0_off);
            }
        }

        if old.prot == MMU_PROT_R {
            let key = SharedRoKey {
                va_slot,
                mem0_off: old.mem0_off,
            };
            let new_count = if let Some(c) = self.shared_ro.get_mut(&key) {
                *c -= 1;
                *c
            } else {
                0
            };
            if new_count == 0 {
                self.shared_ro.remove(&key);
            } else if new_count == 1 {
                // Only one owner left: no longer cross-process shared RO.
                self.set_ro_shared_flag(va_slot, old.mem0_off, false);
            }
        }
    }

    /// Update `ro_shared` across all cached ASIDs (and `hw_active`) that currently
    /// map `va_slot -> (mem0_off, MMU_PROT_R)`.
    fn set_ro_shared_flag(&mut self, va_slot: u64, mem0_off: u64, shared: bool) {
        let owners: Vec<u64> = self
            .mem0_index
            .get(&mem0_off)
            .map(|pairs| {
                pairs
                    .iter()
                    .filter_map(|&(pgd, va)| if va == va_slot { Some(pgd) } else { None })
                    .collect()
            })
            .unwrap_or_default();

        for pgd in owners {
            if let Some(entry) = self.asids.get_mut(&pgd)
                && let Some(slot) = entry.mappings.get_mut(&va_slot)
                && slot.mem0_off == mem0_off
                && slot.prot == MMU_PROT_R
            {
                slot.ro_shared = shared;
            }
        }

        if let Some(hw_m) = self.hw_active.get_mut(&va_slot)
            && hw_m.mem0_off == mem0_off
            && hw_m.prot == MMU_PROT_R
        {
            hw_m.ro_shared = shared;
        }
    }

    fn remove_asid_entry(&mut self, pgd: u64) {
        let Some(entry) = self.asids.remove(&pgd) else {
            return;
        };
        for (va_slot, old) in entry.mappings {
            if let Some(set) = self.mem0_index.get_mut(&old.mem0_off) {
                set.remove(&(pgd, va_slot));
                if set.is_empty() {
                    self.mem0_index.remove(&old.mem0_off);
                }
            }
            if old.prot == MMU_PROT_R {
                let key = SharedRoKey {
                    va_slot,
                    mem0_off: old.mem0_off,
                };
                let new_count = if let Some(c) = self.shared_ro.get_mut(&key) {
                    *c -= 1;
                    *c
                } else {
                    0
                };
                if new_count == 0 {
                    self.shared_ro.remove(&key);
                } else if new_count == 1 {
                    self.set_ro_shared_flag(va_slot, old.mem0_off, false);
                }
            }
        }
    }

    fn evict_lru_victim(&mut self, exclude_pgd: u64) {
        let avoid_current = self.max_asids > 1;
        let victim = self
            .asids
            .iter()
            .filter(|&(&pgd, _)| {
                pgd != exclude_pgd && (!avoid_current || self.current_pgd != Some(pgd))
            })
            .min_by_key(|&(&pgd, e)| (e.lru_tick, pgd))
            .map(|(&pgd, _)| pgd);

        if let Some(v) = victim {
            self.remove_asid_entry(v);
            self.stats.asid_evictions += 1;
        }
    }
}

fn align_down(v: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    v & !(align - 1)
}

fn align_up(v: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    v.checked_add(align - 1).map(|x| x & !(align - 1))
}

// ===========================================================================
// Tests & Multi-Process Realistic Switch Benchmark
// ===========================================================================
#[cfg(test)]
mod tests {
    use super::*;

    /// Full physical-memory-backed mock of `memory 0` + `memory 1` hardware MMU.
    ///
    /// Accurately enforces alignment, protection faults (`PROT_NONE`, `PROT_R` writes),
    /// bidirectional zero-copy aliasing to `mem0`, OS syscall counts, and optional
    /// error injection for fail-closed isolation tests.
    struct MockHwMmu {
        gran: u64,
        mem0: Vec<u8>,
        /// Live `memory 1` page table: `va_slot -> (mem0_off, prot)`.
        mem1: BTreeMap<u64, (u64, u32)>,
        // Syscall & granule telemetry:
        map_calls: u64,
        unmap_calls: u64,
        protect_calls: u64,
        reset_calls: u64,
        mapped_granules: u64,
        unmapped_granules: u64,
        protected_granules: u64,
        reset_cleared_granules: u64,
        // Error injection hooks:
        fail_next_map: bool,
        fail_next_unmap: bool,
        fail_next_protect: bool,
    }

    impl MockHwMmu {
        fn new(gran: u64, mem0_granules: usize) -> Self {
            Self {
                gran,
                mem0: vec![0u8; mem0_granules * gran as usize],
                mem1: BTreeMap::new(),
                map_calls: 0,
                unmap_calls: 0,
                protect_calls: 0,
                reset_calls: 0,
                mapped_granules: 0,
                unmapped_granules: 0,
                protected_granules: 0,
                reset_cleared_granules: 0,
                fail_next_map: false,
                fail_next_unmap: false,
                fail_next_protect: false,
            }
        }

        fn total_syscalls(&self) -> u64 {
            self.map_calls + self.unmap_calls + self.protect_calls + self.reset_calls
        }

        fn reset_counters(&mut self) {
            self.map_calls = 0;
            self.unmap_calls = 0;
            self.protect_calls = 0;
            self.reset_calls = 0;
            self.mapped_granules = 0;
            self.unmapped_granules = 0;
            self.protected_granules = 0;
            self.reset_cleared_granules = 0;
        }

        /// Write a `u64` tag directly into `memory 0` at `mem0_off`.
        fn stamp_mem0_u64(&mut self, mem0_off: u64, val: u64) {
            let off = mem0_off as usize;
            self.mem0[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }

        /// Hardware read through `memory 1` at `guest_va` (enforces `PROT_R`/`PROT_RW`).
        fn read_va_u64(&self, guest_va: u64) -> Result<u64, &'static str> {
            let va_slot = align_down(guest_va, self.gran);
            let in_slot = (guest_va - va_slot) as usize;
            let &(mem0_off, prot) = self.mem1.get(&va_slot).ok_or("SIGSEGV: unmapped")?;
            if prot < MMU_PROT_R {
                return Err("SIGSEGV: PROT_NONE");
            }
            let off = mem0_off as usize + in_slot;
            Ok(u64::from_le_bytes(
                self.mem0[off..off + 8].try_into().unwrap(),
            ))
        }

        /// Hardware write through `memory 1` at `guest_va` (enforces `PROT_RW`).
        fn write_va_u64(&mut self, guest_va: u64, val: u64) -> Result<(), &'static str> {
            let va_slot = align_down(guest_va, self.gran);
            let in_slot = (guest_va - va_slot) as usize;
            let &(mem0_off, prot) = self.mem1.get(&va_slot).ok_or("SIGSEGV: unmapped")?;
            if prot != MMU_PROT_RW {
                return Err("SIGSEGV: write to read-only page");
            }
            let off = mem0_off as usize + in_slot;
            self.mem0[off..off + 8].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
    }

    impl MmuOps for MockHwMmu {
        fn alias_map(&mut self, guest_va: u64, mem0_off: u64, len: u64, prot: u32) -> i32 {
            self.map_calls += 1;
            if self.fail_next_map {
                self.fail_next_map = false;
                return -1;
            }
            let mask = self.gran - 1;
            if len == 0
                || (guest_va & mask) != 0
                || (mem0_off & mask) != 0
                || (len & mask) != 0
                || (prot != MMU_PROT_R && prot != MMU_PROT_RW)
            {
                return 0;
            }
            if guest_va.saturating_add(len) > APERTURE_BYTES
                || mem0_off.saturating_add(len) > self.mem0.len() as u64
            {
                return 0;
            }
            let n = len / self.gran;
            for i in 0..n {
                let off = i * self.gran;
                self.mem1.insert(guest_va + off, (mem0_off + off, prot));
            }
            self.mapped_granules += n;
            1
        }

        fn unmap(&mut self, guest_va: u64, len: u64) -> i32 {
            self.unmap_calls += 1;
            if self.fail_next_unmap {
                self.fail_next_unmap = false;
                return -2;
            }
            let mask = self.gran - 1;
            if len == 0
                || (guest_va & mask) != 0
                || (len & mask) != 0
                || guest_va.saturating_add(len) > APERTURE_BYTES
            {
                return 0;
            }
            let n = len / self.gran;
            for i in 0..n {
                self.mem1.remove(&(guest_va + i * self.gran));
            }
            self.unmapped_granules += n;
            1
        }

        fn protect(&mut self, guest_va: u64, len: u64, prot: u32) -> i32 {
            self.protect_calls += 1;
            if self.fail_next_protect {
                self.fail_next_protect = false;
                return -3;
            }
            let mask = self.gran - 1;
            if len == 0
                || (guest_va & mask) != 0
                || (len & mask) != 0
                || prot > MMU_PROT_RW
                || guest_va.saturating_add(len) > APERTURE_BYTES
            {
                return 0;
            }
            let n = len / self.gran;
            for i in 0..n {
                if !self.mem1.contains_key(&(guest_va + i * self.gran)) {
                    return 0;
                }
            }
            for i in 0..n {
                let va = guest_va + i * self.gran;
                if prot == MMU_PROT_NONE {
                    self.mem1.remove(&va);
                } else if let Some(entry) = self.mem1.get_mut(&va) {
                    entry.1 = prot;
                }
            }
            self.protected_granules += n;
            1
        }

        fn reset(&mut self) -> i32 {
            self.reset_calls += 1;
            self.reset_cleared_granules += self.mem1.len() as u64;
            self.mem1.clear();
            1
        }
    }

    /// Deterministic xorshift64* PRNG for reproducible fuzzing & traces.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn range(&mut self, n: usize) -> usize {
            (self.next_u64() as usize) % n
        }
    }

    #[test]
    fn shared_ro_zero_syscall_switch_and_strict_private_isolation() {
        let g = 16384u64; // Apple Silicon 16 KiB granularity
        let mut hw = MockHwMmu::new(g, 128);
        let mut cache = AsidMmuCache::with_default_slots(g, SwitchMode::LazyDemand);

        let libc_va = 0x7000_0000u64;
        let libc_m0 = 0x0000_0000u64;
        let libc_slots = 16u64; // 256 KiB shared libc.so
        for i in 0..libc_slots {
            hw.stamp_mem0_u64(libc_m0 + i * g, 0x11bc_0000 + i);
        }

        let priv_va_a = 0x1000_0000u64;
        let priv_m0_a = 32 * g;
        hw.stamp_mem0_u64(priv_m0_a, 0xaaaa_1111_aaaa_1111);

        let priv_va_b = 0x2000_0000u64;
        let priv_m0_b = 48 * g;
        hw.stamp_mem0_u64(priv_m0_b, 0xbbbb_2222_bbbb_2222);

        // Process A (PGD 0x1000) boots and maps libc.so (RO) + private heap (RW).
        let r0 = cache.switch_asid(0x1000, &mut hw);
        assert!(!r0.cache_hit);
        assert_eq!(cache.map_range(libc_va, libc_m0, libc_slots * g, MMU_PROT_R, &mut hw), 1);
        assert_eq!(cache.map_range(priv_va_a, priv_m0_a, 4 * g, MMU_PROT_RW, &mut hw), 1);
        assert_eq!(cache.shared_ro_count(), 0); // only 1 process so far
        assert_eq!(hw.read_va_u64(libc_va).unwrap(), 0x11bc_0000);
        assert_eq!(hw.read_va_u64(priv_va_a).unwrap(), 0xaaaa_1111_aaaa_1111);
        assert!(hw.write_va_u64(libc_va, 0xdead).is_err());

        // Switch to cold Process B (PGD 0x2000): MUST unmap EVERYTHING from A (0 leakage!).
        let r1 = cache.switch_asid(0x2000, &mut hw);
        assert!(!r1.cache_hit);
        assert_eq!(r1.kept_identical_granules, 0);
        assert_eq!(r1.unmapped_granules, 20);
        assert_eq!(r1.unmap_syscalls, 2); // 2 coalesced runs (libc + priv_a)
        assert!(hw.read_va_u64(priv_va_a).is_err());
        assert!(hw.read_va_u64(libc_va).is_err());

        // Process B maps the exact same libc.so (RO) + its own private heap (RW).
        assert_eq!(cache.map_range(libc_va, libc_m0, libc_slots * g, MMU_PROT_R, &mut hw), 1);
        assert_eq!(cache.map_range(priv_va_b, priv_m0_b, 4 * g, MMU_PROT_RW, &mut hw), 1);
        assert_eq!(cache.shared_ro_count(), libc_slots as usize);
        assert!(cache.is_shared_ro(libc_va, libc_m0));
        assert_eq!(cache.shared_ro_refcount(libc_va, libc_m0), 2);
        cache.verify_invariants().unwrap();

        // Switch B -> A: ALL 16 libc.so granules stay live with 0 OS syscalls!
        // Only B's 4 private granules are unmapped in 1 coalesced syscall!
        hw.reset_counters();
        let r2 = cache.switch_asid(0x1000, &mut hw);
        assert!(r2.cache_hit);
        assert_eq!(r2.kept_identical_granules, 16);
        assert_eq!(r2.kept_shared_ro_granules, 16);
        assert_eq!(r2.unmapped_granules, 4);
        assert_eq!(r2.unmap_syscalls, 1);
        assert_eq!(r2.map_syscalls, 0);
        assert_eq!(r2.protect_syscalls, 0);
        assert_eq!(hw.total_syscalls(), 1);
        // Process A immediately reads libc.so without any fault, and CANNOT read B's private heap!
        assert_eq!(hw.read_va_u64(libc_va).unwrap(), 0x11bc_0000);
        assert!(hw.read_va_u64(priv_va_b).is_err());

        // If A redundantly asks to map libc.so again, 0 syscalls (skip fast path).
        hw.reset_counters();
        assert_eq!(cache.map_range(libc_va, libc_m0, libc_slots * g, MMU_PROT_R, &mut hw), 1);
        assert_eq!(hw.total_syscalls(), 0);
        assert_eq!(cache.stats().demand_map_skips, 1);

        // Same-ASID switch is a 0-syscall no-op.
        let r3 = cache.switch_asid(0x1000, &mut hw);
        assert!(r3.same_asid);
        assert_eq!(r3.total_syscalls(), 0);
        assert_eq!(hw.total_syscalls(), 0);
        cache.verify_invariants().unwrap();
    }

    #[test]
    fn same_va_pa_prot_change_uses_fast_protect_zero_unmap_map() {
        let g = 4096u64;
        let mut hw = MockHwMmu::new(g, 32);
        let mut cache = AsidMmuCache::with_default_slots(g, SwitchMode::EagerRemap {
            max_proactive_remaps: None,
        });

        let shared_va = 0x4000_0000u64;
        let shared_m0 = 4 * g;
        hw.stamp_mem0_u64(shared_m0, 0x5555_6666);

        // Process A maps shared buffer RW; Process B maps the exact same VA/PA RO.
        cache.switch_asid(1, &mut hw);
        assert_eq!(cache.map_range(shared_va, shared_m0, 4 * g, MMU_PROT_RW, &mut hw), 1);
        assert!(hw.write_va_u64(shared_va, 0x7777_8888).is_ok());

        cache.switch_asid(2, &mut hw);
        assert_eq!(cache.map_range(shared_va, shared_m0, 4 * g, MMU_PROT_R, &mut hw), 1);
        assert_eq!(hw.read_va_u64(shared_va).unwrap(), 0x7777_8888);
        assert!(hw.write_va_u64(shared_va, 0x9999).is_err());

        // Switch B (R) -> A (RW): MUST issue 1 coalesced PROTECT, 0 UNMAP, 0 MAP!
        hw.reset_counters();
        let r_b_to_a = cache.switch_asid(1, &mut hw);
        assert_eq!(r_b_to_a.protected_granules, 4);
        assert_eq!(r_b_to_a.protect_syscalls, 1);
        assert_eq!(r_b_to_a.unmap_syscalls, 0);
        assert_eq!(r_b_to_a.map_syscalls, 0);
        assert_eq!(hw.protect_calls, 1);
        assert_eq!(hw.unmap_calls, 0);
        assert_eq!(hw.map_calls, 0);
        assert!(hw.write_va_u64(shared_va, 0x1234_5678).is_ok());

        // Switch A (RW) -> B (R): MUST downgrade via 1 coalesced PROTECT, 0 UNMAP, 0 MAP!
        hw.reset_counters();
        let r_a_to_b = cache.switch_asid(2, &mut hw);
        assert_eq!(r_a_to_b.protected_granules, 4);
        assert_eq!(r_a_to_b.protect_syscalls, 1);
        assert_eq!(r_a_to_b.unmap_syscalls, 0);
        assert_eq!(r_a_to_b.map_syscalls, 0);
        assert_eq!(hw.read_va_u64(shared_va).unwrap(), 0x1234_5678);
        assert!(hw.write_va_u64(shared_va, 0xdead).is_err());
        cache.verify_invariants().unwrap();
    }

    #[test]
    fn eager_remap_proactive_budget_prioritizes_shared_ro_and_unmaps_conflicts() {
        let g = 16384u64;
        let mut hw = MockHwMmu::new(g, 64);
        let mut cache = AsidMmuCache::with_default_slots(
            g,
            SwitchMode::EagerRemap {
                max_proactive_remaps: Some(2),
            },
        );

        let shared_va = 0x7000_0000u64;
        let conflict_va = 0x1000_0000u64;
        let cold_va = 0x2000_0000u64;

        hw.stamp_mem0_u64(0, 0x1111);
        hw.stamp_mem0_u64(g, 0x2222);
        hw.stamp_mem0_u64(2 * g, 0xaaaa);
        hw.stamp_mem0_u64(3 * g, 0xbbbb);
        hw.stamp_mem0_u64(4 * g, 0xcccc);
        hw.stamp_mem0_u64(5 * g, 0xdddd);

        // Process 1 maps shared_va (2 RO), conflict_va (m0=2g), cold_va (m0=4g).
        cache.switch_asid(1, &mut hw);
        assert_eq!(cache.map_range(shared_va, 0, 2 * g, MMU_PROT_R, &mut hw), 1);
        assert_eq!(cache.map_range(conflict_va, 2 * g, g, MMU_PROT_RW, &mut hw), 1);
        assert_eq!(cache.map_range(cold_va, 4 * g, g, MMU_PROT_RW, &mut hw), 1);

        // Process 2 maps shared_va (2 RO, now ro_shared=true) + conflict_va (m0=3g).
        cache.switch_asid(2, &mut hw);
        assert_eq!(cache.map_range(shared_va, 0, 2 * g, MMU_PROT_R, &mut hw), 1);
        assert_eq!(cache.map_range(conflict_va, 3 * g, g, MMU_PROT_RW, &mut hw), 1);

        // Process 3 does NOT map shared_va, forcing shared_va out of hw_active,
        // and maps conflict_va to its own private page (m0=5g).
        cache.switch_asid(3, &mut hw);
        assert_eq!(cache.map_range(conflict_va, 5 * g, g, MMU_PROT_RW, &mut hw), 1);
        assert_eq!(hw.read_va_u64(conflict_va).unwrap(), 0xdddd);

        // Switch 3 -> 1 with budget = 2:
        // Process 1 has 4 missing granules (2 ro_shared + conflict_va + cold_va).
        // Budget = 2 MUST select the 2 ro_shared granules AND MUST unmap Process 3's
        // conflicting page at `conflict_va` so Process 1 NEVER sees 0xdddd!
        let r = cache.switch_asid(1, &mut hw);
        assert_eq!(r.remapped_granules, 2);
        assert_eq!(r.unmapped_granules, 1);
        assert_eq!(hw.read_va_u64(shared_va).unwrap(), 0x1111);
        assert_eq!(hw.read_va_u64(shared_va + g).unwrap(), 0x2222);
        assert!(hw.read_va_u64(conflict_va).is_err()); // strictly isolated!
        assert!(hw.read_va_u64(cold_va).is_err());
        cache.verify_invariants().unwrap();
    }

    #[test]
    fn invalidation_va_range_mem0_range_cow_balloon_and_evict_asid() {
        let g = 16384u64;
        let mut hw = MockHwMmu::new(g, 64);
        let mut cache = AsidMmuCache::with_default_slots(g, SwitchMode::LazyDemand);

        let shared_va = 0x7000_0000u64;
        let shared_m0 = 0u64;
        let cow_va = 0x3000_0000u64;
        let cow_m0 = 10 * g;

        hw.stamp_mem0_u64(shared_m0, 0x5050_5050);
        hw.stamp_mem0_u64(cow_m0, 0xc000_0001);

        // 3 processes map shared_va (4 granules) and cow_va (2 granules) RO.
        for pgd in [10u64, 20, 30] {
            cache.switch_asid(pgd, &mut hw);
            assert_eq!(cache.map_range(shared_va, shared_m0, 4 * g, MMU_PROT_R, &mut hw), 1);
            assert_eq!(cache.map_range(cow_va, cow_m0, 2 * g, MMU_PROT_R, &mut hw), 1);
        }
        assert_eq!(cache.current_pgd(), Some(30));
        assert_eq!(cache.shared_ro_refcount(shared_va, shared_m0), 3);
        assert_eq!(cache.shared_ro_refcount(cow_va, cow_m0), 3);

        // 1. Inactive ASID 10 `munmap`s 1 granule of shared_va (unaligned sub-granule range):
        //    MUST NOT disturb active ASID 30's live memory 1 mapping (0 OS syscalls)!
        hw.reset_counters();
        assert_eq!(cache.invalidate_va_range(10, shared_va + 123, 64, &mut hw), 1);
        assert_eq!(hw.total_syscalls(), 0);
        assert_eq!(cache.shared_ro_refcount(shared_va, shared_m0), 2);
        assert_eq!(hw.read_va_u64(shared_va).unwrap(), 0x5050_5050);

        // 2. Active ASID 30 `munmap`s that same granule: unmaps from memory 1, refcount -> 1,
        //    so ASID 20's `ro_shared` flag clears to false!
        assert_eq!(cache.invalidate_va_range(30, shared_va, g, &mut hw), 1);
        assert_eq!(cache.shared_ro_refcount(shared_va, shared_m0), 1);
        assert!(!cache.is_shared_ro(shared_va, shared_m0));
        assert!(!cache.asid_slot(20, shared_va).unwrap().ro_shared);
        assert!(hw.read_va_u64(shared_va).is_err());

        // 3. COW / Balloon `MMU_OP_DISCARD` on `cow_m0` (unaligned across both cow granules):
        //    MUST purge `cow_va` from ALL 3 cached ASIDs AND unmap from live memory 1!
        assert_eq!(cache.invalidate_mem0_range(cow_m0 + 100, g, &mut hw), 1);
        assert!(hw.read_va_u64(cow_va).is_err());
        assert!(hw.read_va_u64(cow_va + g).is_err());
        for pgd in [10u64, 20, 30] {
            assert!(cache.asid_slot(pgd, cow_va).is_none());
            assert!(cache.asid_slot(pgd, cow_va + g).is_none());
        }
        assert_eq!(cache.shared_ro_refcount(cow_va, cow_m0), 0);

        // 4. `evict_asid` on inactive ASID 20: 0 OS syscalls, decrements shared_ro refcounts.
        hw.reset_counters();
        assert_eq!(cache.evict_asid(20, &mut hw), 1);
        assert_eq!(hw.total_syscalls(), 0);
        assert_eq!(cache.cached_asid_count(), 2);

        // 5. `evict_asid` on active ASID 30 (`exit_mmap`): resets memory 1 to PROT_NONE.
        assert_eq!(cache.evict_asid(30, &mut hw), 1);
        assert_eq!(cache.current_pgd(), None);
        assert_eq!(cache.hw_active_count(), 0);
        assert!(hw.mem1.is_empty());
        cache.verify_invariants().unwrap();
    }

    #[test]
    fn lru_eviction_at_8_slot_capacity_and_cross_platform_granularities() {
        for &gran in &[4096u64, 16384u64, 65536u64] {
            let mut hw = MockHwMmu::new(gran, 64);
            let mut cache = AsidMmuCache::with_default_slots(gran, SwitchMode::LazyDemand);
            let shared_va = 0x7000_0000u64;

            // Populate 8 ASIDs (PGD 1..=8), all sharing `shared_va -> m0=0 (RO)`.
            for pgd in 1..=8u64 {
                cache.switch_asid(pgd, &mut hw);
                assert_eq!(cache.map_range(shared_va, 0, gran, MMU_PROT_R, &mut hw), 1);
                assert_eq!(
                    cache.map_range(0x1000_0000 + pgd * gran, pgd * gran, gran, MMU_PROT_RW, &mut hw),
                    1
                );
            }
            assert_eq!(cache.cached_asid_count(), 8);
            assert_eq!(cache.shared_ro_refcount(shared_va, 0), 8);

            // Touch PGD 1 so PGD 2 becomes the LRU victim.
            let r_hit = cache.switch_asid(1, &mut hw);
            assert!(r_hit.cache_hit);
            assert_eq!(r_hit.kept_shared_ro_granules, 1);

            // Insert PGD 9..=12 -> must evict PGD 2, 3, 4, 5 in exact LRU order!
            for pgd in 9..=12u64 {
                let r = cache.switch_asid(pgd, &mut hw);
                assert!(!r.cache_hit);
                assert_eq!(cache.map_range(shared_va, 0, gran, MMU_PROT_R, &mut hw), 1);
                cache.verify_invariants().unwrap();
            }
            assert_eq!(cache.cached_asid_count(), 8);
            assert_eq!(cache.stats().asid_evictions, 4);
            assert!(cache.asid_slot_count(1).is_some()); // touched -> survived!
            for evicted in 2..=5u64 {
                assert!(cache.asid_slot_count(evicted).is_none());
            }
            assert_eq!(cache.shared_ro_refcount(shared_va, 0), 8);
        }
    }

    #[test]
    fn os_error_injection_fails_closed_with_zero_leakage() {
        let g = 16384u64;
        let mut hw = MockHwMmu::new(g, 32);
        let mut cache = AsidMmuCache::with_default_slots(
            g,
            SwitchMode::EagerRemap {
                max_proactive_remaps: None,
            },
        );

        let va_priv = 0x1000_0000u64;
        let va_prot = 0x2000_0000u64;
        hw.stamp_mem0_u64(0, 0xaaaa);
        hw.stamp_mem0_u64(g, 0xbbbb);
        hw.stamp_mem0_u64(2 * g, 0xcccc);

        // Process 1 maps va_priv -> m0=0 (RW), va_prot -> m0=2g (RW).
        cache.switch_asid(1, &mut hw);
        assert_eq!(cache.map_range(va_priv, 0, g, MMU_PROT_RW, &mut hw), 1);
        assert_eq!(cache.map_range(va_prot, 2 * g, g, MMU_PROT_RW, &mut hw), 1);

        // Process 2 maps va_priv -> m0=g (RW), va_prot -> m0=2g (R).
        cache.switch_asid(2, &mut hw);
        assert_eq!(cache.map_range(va_priv, g, g, MMU_PROT_RW, &mut hw), 1);
        assert_eq!(cache.map_range(va_prot, 2 * g, g, MMU_PROT_R, &mut hw), 1);

        // Case A: OS `alias_map` fails on overwriting conflict (`va_priv`):
        // MUST fall back to unmapping `va_priv` so Process 2's 0xbbbb NEVER leaks to Process 1!
        hw.fail_next_map = true;
        let r_a = cache.switch_asid(1, &mut hw);
        assert!(hw.read_va_u64(va_priv).is_err());
        assert_eq!(r_a.unmap_syscalls, 1);
        cache.verify_invariants().unwrap();

        // Restore Process 1's va_priv, then inject `protect` failure when switching 1 -> 2.
        assert_eq!(cache.map_range(va_priv, 0, g, MMU_PROT_RW, &mut hw), 1);
        hw.fail_next_protect = true;
        let _ = cache.switch_asid(2, &mut hw);
        // `va_prot` must have been unmapped (not left RW for Process 2!).
        assert!(hw.read_va_u64(va_prot).is_err());
        assert_eq!(hw.read_va_u64(va_priv).unwrap(), 0xbbbb);
        cache.verify_invariants().unwrap();

        // Case B: OS `unmap` fails when switching 2 -> cold Process 3:
        // MUST fail closed via `reset()`, leaving 0 mappings in `memory 1`!
        hw.fail_next_unmap = true;
        let r_b = cache.switch_asid(3, &mut hw);
        assert_eq!(r_b.reset_syscalls, 1);
        assert!(hw.mem1.is_empty());
        assert_eq!(cache.hw_active_count(), 0);
        cache.verify_invariants().unwrap();
    }

    #[test]
    fn fuzz_8_asid_zero_cross_process_memory_leaks() {
        let g = 16384u64;
        // Physical pool:
        //   0..16   : shared RO `.so` frames
        //   16..144 : dynamically allocated private frames (with generation tags)
        let num_shared = 16usize;
        let num_priv_frames = 128usize;
        let mut rng = Rng::new(0x5eed_c0de_2026_1104);

        for &mode in &[
            SwitchMode::LazyDemand,
            SwitchMode::EagerRemap {
                max_proactive_remaps: None,
            },
            SwitchMode::EagerRemap {
                max_proactive_remaps: Some(8),
            },
        ] {
            let mut hw = MockHwMmu::new(g, num_shared + num_priv_frames);
            let mut cache = AsidMmuCache::with_default_slots(g, mode);

            // Tag shared RO frames.
            for s in 0..num_shared {
                hw.stamp_mem0_u64((s as u64) * g, 0x5a00_0000_0000_0000 | (s as u64));
            }

            // Ground-truth per-PGD logical mappings: `pgd -> (va_slot -> (mem0_off, prot, tag))`.
            // 10 distinct processes cycling through an 8-slot cache (forces continuous LRU churn!).
            let pgds: Vec<u64> = (1..=10u64).map(|i| i * 0x1000).collect();
            let mut truth: BTreeMap<u64, BTreeMap<u64, (u64, u32, u64)>> =
                pgds.iter().map(|&p| (p, BTreeMap::new())).collect();
            let mut next_frame = num_shared;
            let mut gen_counter = 1u64;

            let shared_va_base = 0x7000_0000u64;
            let priv_va_base = 0x1000_0000u64;
            let num_priv_va_slots = 16usize;

            let mut cur_pgd = pgds[0];
            cache.switch_asid(cur_pgd, &mut hw);

            for _step in 0..1500 {
                let action = rng.range(100);
                if action < 30 {
                    // Context switch to another process.
                    cur_pgd = pgds[rng.range(pgds.len())];
                    cache.switch_asid(cur_pgd, &mut hw);
                } else if action < 55 {
                    // Map a shared RO `.so` granule into current process.
                    let idx = rng.range(num_shared);
                    let va = shared_va_base + (idx as u64) * g;
                    let m0 = (idx as u64) * g;
                    let tag = 0x5a00_0000_0000_0000 | (idx as u64);
                    assert_eq!(cache.map_range(va, m0, g, MMU_PROT_R, &mut hw), 1);
                    truth.get_mut(&cur_pgd).unwrap().insert(va, (m0, MMU_PROT_R, tag));
                } else if action < 78 {
                    // Allocate a private frame (with COW/reclaim invalidation if reused!)
                    // and map into current process (RW or R), then write through memory 1.
                    let va_idx = rng.range(num_priv_va_slots);
                    let va = priv_va_base + (va_idx as u64) * g;
                    let frame = num_shared + (next_frame % num_priv_frames);
                    next_frame += 1;
                    let m0 = (frame as u64) * g;

                    // Linux frees/reclaims physical page `m0` before handing it to `cur_pgd`:
                    assert_eq!(cache.invalidate_mem0_range(m0, g, &mut hw), 1);
                    for map in truth.values_mut() {
                        map.retain(|_, v| v.0 != m0);
                    }

                    gen_counter += 1;
                    let tag = (cur_pgd << 32) | (va_idx as u64) << 16 | (gen_counter & 0xffff);
                    hw.stamp_mem0_u64(m0, tag);

                    let prot = if rng.range(4) == 0 {
                        MMU_PROT_R
                    } else {
                        MMU_PROT_RW
                    };
                    assert_eq!(cache.map_range(va, m0, g, prot, &mut hw), 1);
                    truth.get_mut(&cur_pgd).unwrap().insert(va, (m0, prot, tag));

                    if prot == MMU_PROT_RW {
                        // Exercise hardware write through memory 1!
                        let new_tag = tag ^ 0x00ff_0000;
                        hw.write_va_u64(va, new_tag).unwrap();
                        truth.get_mut(&cur_pgd).unwrap().insert(va, (m0, prot, new_tag));
                    }
                } else if action < 88 {
                    // `munmap` a random VA in a random process (active or inactive!).
                    let victim_pgd = pgds[rng.range(pgds.len())];
                    let va = if rng.range(2) == 0 {
                        shared_va_base + (rng.range(num_shared) as u64) * g
                    } else {
                        priv_va_base + (rng.range(num_priv_va_slots) as u64) * g
                    };
                    assert_eq!(cache.invalidate_va_range(victim_pgd, va, g, &mut hw), 1);
                    truth.get_mut(&victim_pgd).unwrap().remove(&va);
                } else if action < 95 {
                    // Balloon discard / COW break on a random physical frame across ALL ASIDs.
                    let frame = num_shared + rng.range(num_priv_frames);
                    let m0 = (frame as u64) * g;
                    assert_eq!(cache.invalidate_mem0_range(m0, g, &mut hw), 1);
                    for map in truth.values_mut() {
                        map.retain(|_, v| v.0 != m0);
                    }
                } else {
                    // `exit_mmap` on a random process.
                    let victim_pgd = pgds[rng.range(pgds.len())];
                    assert_eq!(cache.evict_asid(victim_pgd, &mut hw), 1);
                    truth.get_mut(&victim_pgd).unwrap().clear();
                    if victim_pgd == cur_pgd {
                        cur_pgd = pgds[rng.range(pgds.len())];
                        cache.switch_asid(cur_pgd, &mut hw);
                    }
                }

                // STRICT VERIFICATION AFTER EVERY SINGLE STEP:
                cache.verify_invariants().unwrap();
                assert_eq!(cache.hw_active_count(), hw.mem1.len());

                let cur_truth = &truth[&cur_pgd];
                let live_entries: Vec<(u64, u64, u32)> = hw
                    .mem1
                    .iter()
                    .map(|(&va, &(m0, p))| (va, m0, p))
                    .collect();
                for (va, hw_m0, hw_prot) in live_entries {
                    let Some(&(exp_m0, exp_prot, exp_tag)) = cur_truth.get(&va) else {
                        panic!(
                            "CROSS-PROCESS MEMORY LEAK: mode={mode:?} pgd={cur_pgd:#x} va={va:#x} mapped to m0={hw_m0:#x}"
                        );
                    };
                    assert_eq!(hw_m0, exp_m0, "physical alias mismatch at va {va:#x}");
                    assert_eq!(hw_prot, exp_prot, "prot mismatch at va {va:#x}");
                    assert_eq!(
                        hw.read_va_u64(va).unwrap(),
                        exp_tag,
                        "cross-process data corruption at va {va:#x}"
                    );
                    if exp_prot == MMU_PROT_R {
                        assert!(hw.write_va_u64(va, 0).is_err());
                    }
                }
                // Verify every private VA slot not owned by `cur_pgd` faults cleanly.
                for va_idx in 0..num_priv_va_slots {
                    let va = priv_va_base + (va_idx as u64) * g;
                    if !cur_truth.contains_key(&va) {
                        assert!(
                            hw.read_va_u64(va).is_err(),
                            "LEAK: unowned private va {va:#x} readable in pgd {cur_pgd:#x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn contiguous_run_coalescing_and_validation_edge_cases() {
        let g = 16384u64;
        let mut hw = MockHwMmu::new(g, 64);
        let mut cache = AsidMmuCache::with_default_slots(
            g,
            SwitchMode::EagerRemap {
                max_proactive_remaps: None,
            },
        );

        // Operations before any active ASID return -1.
        assert_eq!(cache.map_range(0, 0, g, MMU_PROT_R, &mut hw), -1);
        assert_eq!(cache.unmap_range(0, g, &mut hw), -1);
        assert_eq!(cache.protect_range(0, g, MMU_PROT_R, &mut hw), -1);

        // Process 1: map 3 contiguous VA+PA granules (RW) + 2 contiguous VA with scattered PA (RW).
        cache.switch_asid(1, &mut hw);
        assert_eq!(cache.map_range(0x1000_0000, 0, 3 * g, MMU_PROT_RW, &mut hw), 1);
        assert_eq!(cache.map_range(0x2000_0000, 10 * g, g, MMU_PROT_RW, &mut hw), 1);
        assert_eq!(cache.map_range(0x2000_0000 + g, 20 * g, g, MMU_PROT_RW, &mut hw), 1);

        // Unaligned / zero-length / invalid-prot / out-of-aperture calls return 0 safely.
        assert_eq!(cache.map_range(123, 0, g, MMU_PROT_R, &mut hw), 0);
        assert_eq!(cache.map_range(0, 123, g, MMU_PROT_R, &mut hw), 0);
        assert_eq!(cache.map_range(0, 0, 0, MMU_PROT_R, &mut hw), 0);
        assert_eq!(cache.map_range(0, 0, g, MMU_PROT_NONE, &mut hw), 0);
        assert_eq!(cache.map_range(APERTURE_BYTES, 0, g, MMU_PROT_R, &mut hw), 0);
        assert_eq!(cache.protect_range(0x3000_0000, g, MMU_PROT_R, &mut hw), 0); // not mapped

        // `protect_range` downgrades 1 granule to R, then `MMU_PROT_NONE` unmaps it cleanly.
        assert_eq!(cache.protect_range(0x1000_0000, g, MMU_PROT_R, &mut hw), 1);
        assert_eq!(cache.hw_active_slot(0x1000_0000).unwrap().prot, MMU_PROT_R);
        assert_eq!(cache.protect_range(0x1000_0000, g, MMU_PROT_NONE, &mut hw), 1);
        assert!(cache.hw_active_slot(0x1000_0000).is_none());

        // Switch 1 -> 2 (cold): 2 runs unmapped (`0x1000_0000+g..+3g` and `0x2000_0000..+2g`).
        hw.reset_counters();
        let r12 = cache.switch_asid(2, &mut hw);
        assert_eq!(r12.unmapped_granules, 4);
        assert_eq!(r12.unmap_syscalls, 2);

        // Switch 2 -> 1 (EagerRemap):
        // - `0x1000_0000+g..+3g` (2 granules, contiguous VA & PA) -> 1 coalesced MAP syscall
        // - `0x2000_0000` (m0=10g) and `0x2000_0000+g` (m0=20g, non-contiguous PA!) -> 2 MAP syscalls
        hw.reset_counters();
        let r21 = cache.switch_asid(1, &mut hw);
        assert_eq!(r21.remapped_granules, 4);
        assert_eq!(r21.map_syscalls, 3);
        assert_eq!(hw.map_calls, 3);

        // `reset_all` wipes everything cleanly.
        assert_eq!(cache.reset_all(&mut hw), 1);
        assert_eq!(cache.current_pgd(), None);
        assert_eq!(cache.cached_asid_count(), 0);
        assert_eq!(cache.hw_active_count(), 0);
        assert!(hw.mem1.is_empty());
        cache.verify_invariants().unwrap();
    }

    /// Realistic 4-process Linux build workload (`make -j4`: `bash`, `cc1`, `as`, `ld`)
    /// over 1,000 context switches comparing:
    /// 1. Naive `hwFlushAll()` (`MMU_OP_RESET` + on-demand fault remap)
    /// 2. `AsidMmuCache` (`LazyDemand` mode: differential unmap + shared-RO zero-syscall pinning)
    /// 3. `AsidMmuCache` (`EagerRemap` mode: differential unmap + shared-RO + coalesced proactive remap)
    #[test]
    fn benchmark_4proc_make_j4_1000_switches_syscall_reduction() {
        struct ProcProfile {
            name: &'static str,
            pgd: u64,
            /// Shared RO `.so` segments `(va_base, mem0_base, granules)` mapped in this process.
            shared_ro: Vec<(u64, u64, usize)>,
            /// Private RO executable `.text`/`.rodata` `(va_base, mem0_base, granules)`.
            priv_text: (u64, u64, usize),
            /// Private RW heap + stack `(va_base, mem0_base, granules)`.
            priv_rw: (u64, u64, usize),
            /// How many granules of `shared_ro`, `priv_text`, `priv_rw` are touched per quantum.
            quantum_shared_touches: usize,
            quantum_text_touches: usize,
            quantum_rw_touches: usize,
        }

        struct QuantumStep {
            pid: usize,
            touches: Vec<(u64, u64, u32)>,
            munmap_va: Option<u64>,
        }

        let g = 16384u64; // Apple Silicon 16 KiB hardware granularity
        // Shared libraries in physical memory 0:
        //   libc.so   : 64 granules (1.0 MiB) at VA 0x7000_0000, m0 0
        //   libz/gmp  : 32 granules (512 KiB) at VA 0x7100_0000, m0 64*g (shared by cc1/as/ld)
        let libc_seg = (0x7000_0000u64, 0u64, 64usize);
        let libtool_seg = (0x7100_0000u64, 64 * g, 32usize);

        let procs = [
            ProcProfile {
                name: "bash",
                pgd: 0x1000_0000,
                shared_ro: vec![libc_seg],
                priv_text: (0x0040_0000, 128 * g, 16),
                priv_rw: (0x0100_0000, 160 * g, 12),
                quantum_shared_touches: 24,
                quantum_text_touches: 8,
                quantum_rw_touches: 6,
            },
            ProcProfile {
                name: "cc1",
                pgd: 0x2000_0000,
                shared_ro: vec![libc_seg, libtool_seg],
                priv_text: (0x0040_0000, 200 * g, 48),
                priv_rw: (0x0200_0000, 260 * g, 40),
                quantum_shared_touches: 48,
                quantum_text_touches: 24,
                quantum_rw_touches: 20,
            },
            ProcProfile {
                name: "as",
                pgd: 0x3000_0000,
                shared_ro: vec![libc_seg, libtool_seg],
                priv_text: (0x0040_0000, 320 * g, 24),
                priv_rw: (0x0300_0000, 360 * g, 20),
                quantum_shared_touches: 36,
                quantum_text_touches: 12,
                quantum_rw_touches: 10,
            },
            ProcProfile {
                name: "ld",
                pgd: 0x4000_0000,
                shared_ro: vec![libc_seg, libtool_seg],
                priv_text: (0x0040_0000, 400 * g, 28),
                priv_rw: (0x0400_0000, 440 * g, 24),
                quantum_shared_touches: 40,
                quantum_text_touches: 16,
                quantum_rw_touches: 12,
            },
        ];

        // Stamp physical frames so every switch verifies 0 cross-process leakage!
        let stamp_mem = |hw: &mut MockHwMmu| {
            for i in 0..libc_seg.2 {
                hw.stamp_mem0_u64(libc_seg.1 + (i as u64) * g, 0x11bc_0000 | (i as u64));
            }
            for i in 0..libtool_seg.2 {
                hw.stamp_mem0_u64(libtool_seg.1 + (i as u64) * g, 0x11b2_0000 | (i as u64));
            }
            for p in &procs {
                for i in 0..p.priv_text.2 {
                    hw.stamp_mem0_u64(p.priv_text.1 + (i as u64) * g, p.pgd | 0x1000 | (i as u64));
                }
                for i in 0..p.priv_rw.2 {
                    hw.stamp_mem0_u64(p.priv_rw.1 + (i as u64) * g, p.pgd | 0x2000 | (i as u64));
                }
            }
        };

        // Pre-generate an identical deterministic 1,000-switch schedule + per-quantum accesses
        // (including occasional private heap `munmap` events every 50 switches).
        let num_switches = 1_000usize;
        let mut rng = Rng::new(0x4d41_4b45_2d6a_3400);
        let mut schedule: Vec<QuantumStep> = Vec::with_capacity(num_switches);

        let mut prev_pid = 99usize;
        for step in 0..num_switches {
            // Weighted scheduler: cc1 (40%), ld (25%), as (20%), bash (15%), avoiding no-op same-proc.
            let pid = loop {
                let r = rng.range(100);
                let cand = if r < 15 {
                    0 // bash
                } else if r < 55 {
                    1 // cc1
                } else if r < 75 {
                    2 // as
                } else {
                    3 // ld
                };
                if cand != prev_pid {
                    break cand;
                }
            };
            prev_pid = pid;
            let p = &procs[pid];
            let mut touches: Vec<(u64, u64, u32)> = Vec::new();

            // Hot prefix working-set touches in shared RO `.so` segments.
            let mut rem_shared = p.quantum_shared_touches;
            for &(va_b, m0_b, len_g) in &p.shared_ro {
                let take = rem_shared.min(len_g);
                for i in 0..take {
                    let off = (i as u64) * g;
                    touches.push((va_b + off, m0_b + off, MMU_PROT_R));
                }
                rem_shared = rem_shared.saturating_sub(take);
            }
            for i in 0..p.quantum_text_touches {
                let off = (i as u64) * g;
                touches.push((p.priv_text.0 + off, p.priv_text.1 + off, MMU_PROT_R));
            }
            for i in 0..p.quantum_rw_touches {
                let off = (i as u64) * g;
                touches.push((p.priv_rw.0 + off, p.priv_rw.1 + off, MMU_PROT_RW));
            }

            // Every 50 switches, simulate a private heap `munmap` on the last RW granule.
            let munmap_va = if step > 0 && step % 50 == 0 {
                Some(p.priv_rw.0 + ((p.quantum_rw_touches - 1) as u64) * g)
            } else {
                None
            };
            schedule.push(QuantumStep {
                pid,
                touches,
                munmap_va,
            });
        }

        // ---- 1. Baseline: Naive `hwFlushAll()` on every context switch ----
        let mut naive_hw = MockHwMmu::new(g, 512);
        stamp_mem(&mut naive_hw);
        for q in &schedule {
            let _ = procs[q.pid].name;
            assert_eq!(naive_hw.reset(), 1);
            for &(va, m0, prot) in &q.touches {
                if !naive_hw.mem1.contains_key(&va) {
                    assert_eq!(naive_hw.alias_map(va, m0, g, prot), 1);
                }
            }
            if let Some(va) = q.munmap_va {
                assert_eq!(naive_hw.unmap(va, g), 1);
            }
        }
        let naive_syscalls = naive_hw.total_syscalls();
        let naive_granule_ops =
            naive_hw.mapped_granules + naive_hw.unmapped_granules + naive_hw.reset_cleared_granules;

        // ---- 2. `AsidMmuCache` (`LazyDemand`) ----
        let mut lazy_hw = MockHwMmu::new(g, 512);
        stamp_mem(&mut lazy_hw);
        let mut lazy_cache = AsidMmuCache::with_default_slots(g, SwitchMode::LazyDemand);
        for q in &schedule {
            let p = &procs[q.pid];
            lazy_cache.switch_asid(p.pgd, &mut lazy_hw);
            // Verify strict isolation immediately after switch: no other process's private RW VA is readable!
            for (other_id, other) in procs.iter().enumerate() {
                if other_id != q.pid {
                    assert!(lazy_hw.read_va_u64(other.priv_rw.0).is_err());
                }
            }
            for &(va, m0, prot) in &q.touches {
                if lazy_cache.hw_active_slot(va).is_none() {
                    assert_eq!(lazy_cache.map_range(va, m0, g, prot, &mut lazy_hw), 1);
                }
            }
            assert_eq!(
                lazy_hw.read_va_u64(p.priv_text.0).unwrap(),
                p.pgd | 0x1000
            );
            assert_eq!(lazy_hw.read_va_u64(p.priv_rw.0).unwrap(), p.pgd | 0x2000);
            if let Some(va) = q.munmap_va {
                assert_eq!(
                    lazy_cache.invalidate_va_range(p.pgd, va, g, &mut lazy_hw),
                    1
                );
            }
        }
        lazy_cache.verify_invariants().unwrap();
        let lazy_syscalls = lazy_hw.total_syscalls();
        let lazy_granule_ops = lazy_hw.mapped_granules
            + lazy_hw.unmapped_granules
            + lazy_hw.protected_granules
            + lazy_hw.reset_cleared_granules;

        // ---- 3. `AsidMmuCache` (`EagerRemap`) ----
        let mut eager_hw = MockHwMmu::new(g, 512);
        stamp_mem(&mut eager_hw);
        let mut eager_cache = AsidMmuCache::with_default_slots(
            g,
            SwitchMode::EagerRemap {
                max_proactive_remaps: None,
            },
        );
        for q in &schedule {
            let p = &procs[q.pid];
            eager_cache.switch_asid(p.pgd, &mut eager_hw);
            for (other_id, other) in procs.iter().enumerate() {
                if other_id != q.pid {
                    assert!(eager_hw.read_va_u64(other.priv_rw.0).is_err());
                }
            }
            for &(va, m0, prot) in &q.touches {
                if eager_cache.hw_active_slot(va).is_none() {
                    assert_eq!(eager_cache.map_range(va, m0, g, prot, &mut eager_hw), 1);
                }
            }
            assert_eq!(
                eager_hw.read_va_u64(p.priv_text.0).unwrap(),
                p.pgd | 0x1000
            );
            assert_eq!(eager_hw.read_va_u64(p.priv_rw.0).unwrap(), p.pgd | 0x2000);
            if let Some(va) = q.munmap_va {
                assert_eq!(
                    eager_cache.invalidate_va_range(p.pgd, va, g, &mut eager_hw),
                    1
                );
            }
        }
        eager_cache.verify_invariants().unwrap();
        let eager_syscalls = eager_hw.total_syscalls();
        let eager_granule_ops = eager_hw.mapped_granules
            + eager_hw.unmapped_granules
            + eager_hw.protected_granules
            + eager_hw.reset_cleared_granules;

        let lazy_syscall_red =
            100.0 * (1.0 - (lazy_syscalls as f64) / (naive_syscalls as f64));
        let lazy_gran_red =
            100.0 * (1.0 - (lazy_granule_ops as f64) / (naive_granule_ops as f64));
        let eager_syscall_red =
            100.0 * (1.0 - (eager_syscalls as f64) / (naive_syscalls as f64));
        let eager_gran_red =
            100.0 * (1.0 - (eager_granule_ops as f64) / (naive_granule_ops as f64));

        println!(
            "\n=== 4-Process make -j4 Benchmark (bash/cc1/as/ld, 1,000 switches, 16 KiB gran) ==="
        );
        println!(
            "Naive hwFlushAll : syscalls={naive_syscalls:>6} (map={}, unmap={}, reset={}) | granule_ops={naive_granule_ops:>7}",
            naive_hw.map_calls, naive_hw.unmap_calls, naive_hw.reset_calls
        );
        println!(
            "ASID LazyDemand  : syscalls={lazy_syscalls:>6} (map={}, unmap={}, prot={})  | granule_ops={lazy_granule_ops:>7} | syscall -{lazy_syscall_red:.1}%, granule -{lazy_gran_red:.1}% | kept_shared_ro={}",
            lazy_hw.map_calls,
            lazy_hw.unmap_calls,
            lazy_hw.protect_calls,
            lazy_cache.stats().kept_shared_ro_granules
        );
        println!(
            "ASID EagerRemap  : syscalls={eager_syscalls:>6} (map={}, unmap={}, prot={})  | granule_ops={eager_granule_ops:>7} | syscall -{eager_syscall_red:.1}%, granule -{eager_gran_red:.1}% | kept_shared_ro={}",
            eager_hw.map_calls,
            eager_hw.unmap_calls,
            eager_hw.protect_calls,
            eager_cache.stats().kept_shared_ro_granules
        );

        // Verify massive syscall & granule-op reductions in both modes!
        assert!(
            lazy_syscall_red >= 40.0,
            "expected >=40% syscall reduction in LazyDemand, got {lazy_syscall_red:.1}%"
        );
        assert!(
            lazy_gran_red >= 45.0,
            "expected >=45% granule-op reduction in LazyDemand, got {lazy_gran_red:.1}%"
        );
        assert!(
            eager_syscall_red >= 90.0,
            "expected >=90% syscall reduction in EagerRemap (coalesced), got {eager_syscall_red:.1}%"
        );
        assert!(
            eager_gran_red >= 55.0,
            "expected >=55% granule-op reduction in EagerRemap, got {eager_gran_red:.1}%"
        );
        assert!(lazy_cache.stats().kept_shared_ro_granules > 25_000);
        assert!(eager_cache.stats().kept_shared_ro_granules > 25_000);
    }
}
