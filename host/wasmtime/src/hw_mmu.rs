// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Safe Hardware MMU (`CAP_HW_MMU`, bit 15 = 32768) backing memory creator and
//! 4 GiB `memory 1` (`env.guest_va`) guest VA aperture controller.
//!
//! Provides zero-copy bidirectional virtual aliasing between:
//! - `memory 0` (`env.memory`): harness/emulator linear memory
//! - `memory 1` (`env.guest_va`): 4 GiB `memory32` hardware-protected guest VA
//!   aperture (`PROT_NONE` / placeholder by default; 0 physical RAM until mapped)
//!
//! Platform backends:
//! - **macOS** (`#[cfg(target_os = "macos")]`): `mmap(PROT_NONE)` + `mprotect`
//!   for `memory 0`; `mach_vm_remap(..., copy=FALSE)` + `mprotect` for aliasing;
//!   `mmap(MAP_PRIVATE|MAP_ANON|MAP_FIXED, PROT_NONE)` for unmapping.
//!   Granularity = `sysconf(_SC_PAGESIZE)` (16384 on Apple Silicon, 4096 on x86_64).
//! - **Linux** (`#[cfg(target_os = "linux")]`): anonymous `memfd_create` +
//!   `ftruncate` + `mmap(MAP_SHARED|MAP_FIXED)` for `memory 0` and aliasing;
//!   `mmap(MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED, PROT_NONE)` for unmapping.
//!   Granularity = `sysconf(_SC_PAGESIZE)` (4096).
//! - **Windows** (`#[cfg(target_os = "windows")]`): `CreateFileMappingW(SEC_RESERVE)`
//!   + `VirtualAlloc2(MEM_RESERVE|MEM_RESERVE_PLACEHOLDER)` +
//!   `VirtualFree(MEM_RELEASE|MEM_PRESERVE_PLACEHOLDER)` +
//!   `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)` + `UnmapViewOfFileEx(MEM_PRESERVE_PLACEHOLDER)`
//!   + 4 KiB `VirtualProtect`. Granularity = 65536.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use wasmtime::{LinearMemory, MemoryCreator, MemoryRequest, Result, bail};

/// Fixed 4 GiB size of `memory 1` (`env.guest_va`, 65536 Wasm 64 KiB pages).
pub const APERTURE_PAGES: u32 = 65536;
pub const APERTURE_BYTES: usize = 1usize << 32;
/// Guest AArch64 MMU page size (4 KiB).
pub const GUEST_PAGE_SIZE: u64 = 4096;

// `unkernel.kw_host_jit_mmu(op, a, b, c) -> i32` operation codes.
pub const MMU_OP_GRANULARITY: u32 = 0;
pub const MMU_OP_MAP: u32 = 1;
pub const MMU_OP_UNMAP: u32 = 2;
pub const MMU_OP_PROTECT: u32 = 3;
pub const MMU_OP_RESET: u32 = 4;
pub const MMU_OP_DISCARD: u32 = 5;
/// Exact 4 KiB hardware-MMU query & mixed-superpage enforcement ops (leaving
/// ops 6/7 reserved for ASID cache switch/evict).
pub const MMU_OP_EXACT_STATUS: u32 = 8;
pub const MMU_OP_MAP_EXACT: u32 = 9;
pub const MMU_OP_PROTECT_4K: u32 = 10;
/// Register `hw_perm` base & `cpu.priv.jit.{cur, cur_slot}` offsets for
/// speculative zero-`hw_perm` hardware-protection sync and trap recovery.
pub const MMU_OP_SPEC_REGISTER: u32 = 11;

// Hardware protection levels encoded in `kw_host_jit_mmu`.
pub const MMU_PROT_NONE: u32 = 0;
pub const MMU_PROT_R: u32 = 1;
pub const MMU_PROT_RW: u32 = 2;

const MODE_GENERIC: u8 = 0;
const MODE_EXPECT_MEM0: u8 = 1;
const MODE_EXPECT_MEM1: u8 = 2;

fn align_up(v: usize, align: usize) -> Result<usize> {
    debug_assert!(align.is_power_of_two());
    v.checked_add(align - 1)
        .map(|x| x & !(align - 1))
        .ok_or_else(|| wasmtime::format_err!("align_up overflow for {v} (align={align})"))
}

fn align_up_u64(v: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    v.checked_add(align - 1).map(|x| x & !(align - 1))
}

fn align_down_u64(v: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    v & !(align - 1)
}

#[derive(Debug)]
struct Mem0Backing {
    #[allow(dead_code)]
    base: usize,
    committed: usize,
    #[cfg(target_os = "linux")]
    memfd: i32,
    #[cfg(target_os = "windows")]
    mapping_handle: usize,
}

/// Per-host-protection-page sub-page permission tracker for exact 4 KiB
/// hardware MMU enforcement on coarse hosts (e.g. macOS 16 KiB = 4 × 4 KiB).
///
/// On 4 KiB `page_size` hosts (Linux, Windows `VirtualProtect`), every host
/// protection page IS a 4 KiB guest page, so `is_mixed` is ALWAYS `false` and
/// `mixed_host_pages` is ALWAYS `0`.
/// On coarse hosts (`page_size > 4096`), a host page is mixed whenever its
/// `page_size / 4096` guest sub-pages do not all share identical `(R, W)`
/// permissions; `strict_prot()` computes the strictest sub-page permission so
/// OS `mprotect` NEVER allows an illegal read/write to a protected 4 KiB
/// sub-page to succeed silently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HostPagePerms {
    sub_prot: [u8; 16],
    n_sub: u8,
    is_mixed: bool,
}

impl HostPagePerms {
    fn uniform(prot: u32, n_sub: usize) -> Self {
        debug_assert!(n_sub >= 1 && n_sub <= 16);
        let mut sub_prot = [0u8; 16];
        let p = prot.min(MMU_PROT_RW) as u8;
        for slot in &mut sub_prot[..n_sub] {
            *slot = p;
        }
        Self {
            sub_prot,
            n_sub: n_sub as u8,
            is_mixed: false,
        }
    }

    fn from_slice(prots: &[u8]) -> Self {
        let n_sub = prots.len().clamp(1, 16);
        let mut sub_prot = [0u8; 16];
        for (i, &p) in prots[..n_sub].iter().enumerate() {
            sub_prot[i] = p.min(MMU_PROT_RW as u8);
        }
        let mut s = Self {
            sub_prot,
            n_sub: n_sub as u8,
            is_mixed: false,
        };
        s.recompute();
        s
    }

    fn recompute(&mut self) {
        let n = self.n_sub as usize;
        let first = self.sub_prot[0];
        self.is_mixed = self.sub_prot[1..n].iter().any(|&p| p != first);
    }

    /// Strictest hardware protection across all 4 KiB sub-pages in this host page:
    /// `PROT_NONE` if ANY sub-page is NONE, `PROT_READ` if ANY sub-page is R-only,
    /// `PROT_RW` iff ALL sub-pages are RW.
    fn strict_prot(&self) -> u32 {
        let n = self.n_sub as usize;
        self.sub_prot[..n].iter().copied().min().unwrap_or(0) as u32
    }
}

#[derive(Debug)]
struct Mem1Backing {
    base: usize,
    size: usize,
    /// Tracked mapped VA ranges: `start_va -> len`.
    /// On macOS/Linux intervals are coalesced and disjoint; on Windows every
    /// entry is a fixed 64 KiB (`WIN_GRANULARITY`) `MapViewOfFile3` view so
    /// partial unmap, remap, and `VirtualProtect` across views work cleanly.
    mapped: BTreeMap<u64, u64>,
    /// Per-host-protection-page (`page_size`-aligned) 4 KiB sub-page permissions.
    /// Populated on coarse hosts (`page_size > 4096`) when `alias_map_exact` or
    /// `protect_4k` tracks sub-page state; stays empty on 4 KiB `page_size` hosts.
    sub_pages: BTreeMap<u64, HostPagePerms>,
    /// Count of mapped host protection pages with non-uniform 4 KiB sub-pages.
    /// Always 0 on 4 KiB `page_size` hosts (Linux / Windows).
    mixed_host_pages: usize,
    /// Monotonic counter incremented whenever mixed-page state changes or a
    /// sub-page protection tightens (for exact-mode deopt / invalidation).
    mixed_epoch: u64,
    /// Last OS hardware protection (`MMU_PROT_*`) applied to each host protection
    /// page (`page_size`-aligned) so `sync_from_hw_perm` performs 0 syscalls on
    /// steady state across macOS (16 KiB), Linux (4 KiB), and Windows (4 KiB).
    applied_prot: BTreeMap<u64, u8>,
    /// On Windows, tracks exact placeholder intervals covering `[0, APERTURE_BYTES)`
    /// so each 64 KiB granule is split cleanly with `MEM_PRESERVE_PLACEHOLDER` once.
    #[cfg(target_os = "windows")]
    placeholders: BTreeMap<u64, u64>,
}

#[derive(Debug, Default)]
struct HwMmuInner {
    mem0: Option<Mem0Backing>,
    mem1: Option<Mem1Backing>,
}

/// Coordinates `memory 0` (`env.memory`) and `memory 1` (`env.guest_va`)
/// physical aliasing for a single `Store`.
pub struct HwMmuController {
    granularity: u32,
    page_size: u32,
    next_mode: AtomicU8,
    spec_hw_perm_base: AtomicU64,
    spec_jit_cur_off: AtomicU64,
    spec_jit_cur_slot_off: AtomicU64,
    spec_trap_count: AtomicU64,
    spec_disabled: AtomicBool,
    sync_dirty: AtomicBool,
    inner: Mutex<HwMmuInner>,
}

impl HwMmuController {
    /// Detect host aliasing support and create an unarmed controller.
    pub fn new() -> Result<Self> {
        let (granularity, page_size) = os::detect_granularity()?;
        Ok(Self {
            granularity,
            page_size,
            next_mode: AtomicU8::new(MODE_GENERIC),
            spec_hw_perm_base: AtomicU64::new(0),
            spec_jit_cur_off: AtomicU64::new(0),
            spec_jit_cur_slot_off: AtomicU64::new(0),
            spec_trap_count: AtomicU64::new(0),
            spec_disabled: AtomicBool::new(false),
            sync_dirty: AtomicBool::new(true),
            inner: Mutex::new(HwMmuInner::default()),
        })
    }

    /// Permanently disable speculative zero-`hw_perm` elision for subsequent JIT
    /// compiles on this Store (anti-trap-storm guard for unmappable coarse slots).
    pub fn disable_spec_elide(&self) {
        self.spec_disabled.store(true, Ordering::Release);
    }

    /// True if speculative zero-`hw_perm` elision was tripped off by a trap storm.
    #[allow(dead_code)]
    pub fn is_spec_disabled(&self) -> bool {
        self.spec_disabled.load(Ordering::Acquire)
    }

    /// Mark `memory 1` hardware protections as needing a `sync_from_hw_perm` check
    /// before the next speculative JIT entry (called on syscalls, faults, hand-backs,
    /// new compiles, or `kw_host_jit_mmu` ops).
    #[inline]
    pub fn mark_sync_dirty(&self) {
        self.sync_dirty.store(true, Ordering::Release);
    }

    /// Fast-path `sync_from_hw_perm`: single atomic check (~1 ns, 0 mutex locks,
    /// 0 page scans) when `sync_dirty` is false!
    #[inline]
    pub fn sync_from_hw_perm_if_dirty(&self, mem0: &[u8]) -> usize {
        if !self.sync_dirty.swap(false, Ordering::AcqRel) {
            return 0;
        }
        self.sync_from_hw_perm(mem0)
    }

    /// Record a speculative zero-`hw_perm` `Trap::MemoryOutOfBounds` recovery.
    pub fn record_spec_trap(&self) -> u64 {
        self.spec_trap_count.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Total speculative zero-`hw_perm` `Trap::MemoryOutOfBounds` recoveries.
    pub fn spec_traps(&self) -> u64 {
        self.spec_trap_count.load(Ordering::Relaxed)
    }

    /// Registered `(hw_perm_base, jit_cur_off, jit_cur_slot_off)` from `MMU_OP_SPEC_REGISTER`.
    #[allow(dead_code)]
    pub fn spec_offsets(&self) -> Option<(u64, u64, u64)> {
        let base = self.spec_hw_perm_base.load(Ordering::Acquire);
        if base == 0 {
            return None;
        }
        Some((
            base,
            self.spec_jit_cur_off.load(Ordering::Relaxed),
            self.spec_jit_cur_slot_off.load(Ordering::Relaxed),
        ))
    }

    /// Synchronize `memory 1` hardware OS protections (`mprotect`/`VirtualProtect`)
    /// for all mapped host pages against live 4 KiB `hw_perm` bytes in `memory 0`.
    ///
    /// - On 4 KiB `page_size` hosts (Linux / Windows, `n_sub == 1`): enforces exact
    ///   4 KiB `PROT_NONE` / `PROT_READ` (incl. SMC code pages) / `PROT_RW` with
    ///   `mixed_host_pages == 0` always.
    /// - On coarse `page_size` hosts (macOS 16 KiB, `n_sub == 4`): applies the
    ///   maximum permitted sub-page hardware protection (`NONE` if all 4 lack R,
    ///   `R` if none have W — e.g. RO `.rodata` or SMC code pages — and `RW` if
    ///   any sub-page has W, so Wasm `memory.fill`/`memory.copy` libcalls on valid
    ///   RW sub-pages never trigger uncatchable host `SIGBUS`) while accurately
    ///   tracking `mixed_host_pages` for `MMU_OP_EXACT_STATUS`!
    ///
    /// Zero heap allocations and zero OS syscalls when steady-state permissions are unchanged.
    pub fn sync_from_hw_perm(&self, mem0: &[u8]) -> usize {
        let perm_base = self.spec_hw_perm_base.load(Ordering::Acquire) as usize;
        if perm_base == 0 || self.page_size == 0 {
            return 0;
        }
        let psize = self.page_size as u64;
        let n_sub = (psize / GUEST_PAGE_SIZE).clamp(1, 16) as usize;
        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return 0,
        };
        let Some(mem1) = inner.mem1.as_mut() else {
            return 0;
        };
        if mem1.mapped.is_empty() {
            return 0;
        }

        let mut pending: Vec<(u64, u32)> = Vec::new();
        let mut mixed_count = 0usize;
        for (&start, &len) in &mem1.mapped {
            let mut hp_va = start;
            let end = start.saturating_add(len);
            while hp_va < end {
                let vpn0 = (hp_va >> 12) as usize;
                let Some(slice) = mem0.get(perm_base + vpn0..perm_base + vpn0 + n_sub) else {
                    hp_va += psize;
                    continue;
                };
                let mut min_p = MMU_PROT_RW;
                let mut max_p = MMU_PROT_NONE;
                for &b in slice {
                    let sub_p = if (b & 1) == 0 {
                        MMU_PROT_NONE
                    } else if (b & 2) == 0 {
                        MMU_PROT_R
                    } else {
                        MMU_PROT_RW
                    };
                    if sub_p < min_p {
                        min_p = sub_p;
                    }
                    if sub_p > max_p {
                        max_p = sub_p;
                    }
                }
                if n_sub > 1 && min_p != max_p {
                    mixed_count += 1;
                }
                // On 4 KiB hosts (`n_sub == 1`), `min_p == max_p` always. On coarse hosts
                // (`n_sub > 1`), preserve strict protection (`min_p`) for any superpage
                // explicitly marked mixed by `alias_map_exact`/`protect_4k`, and apply
                // `max_p` on demand-populated superpages so `memory.fill`/`memory.copy`
                // libcalls on valid RW sub-pages never SIGBUS while pure-NONE and
                // pure-RO/SMC slots trap in hardware!
                let explicit_mixed = n_sub > 1
                    && mem1
                        .sub_pages
                        .get(&hp_va)
                        .map(|s| s.is_mixed)
                        .unwrap_or(false);
                let target_prot = if explicit_mixed { min_p } else { max_p };
                if mem1.applied_prot.get(&hp_va).copied() != Some(target_prot as u8) {
                    pending.push((hp_va, target_prot));
                }
                hp_va += psize;
            }
        }
        if n_sub > 1 && mem1.mixed_host_pages != mixed_count {
            mem1.mixed_host_pages = mixed_count;
            mem1.mixed_epoch = mem1.mixed_epoch.wrapping_add(1);
        }

        let mut updates = 0usize;
        for (hp_va, prot) in pending {
            if os::protect(mem1, hp_va, psize, prot) == 1 {
                mem1.applied_prot.insert(hp_va, prot as u8);
                updates += 1;
            }
        }
        updates
    }

    /// Host hardware alias granularity in bytes (e.g. 16384 on Apple Silicon,
    /// 4096 on Linux, 65536 on Windows), or 0 if unsupported.
    pub fn granularity(&self) -> u32 {
        self.granularity
    }

    /// Host page protection granularity in bytes (16384 on Apple Silicon,
    /// 4096 on Linux/Windows).
    #[allow(dead_code)]
    pub fn page_size(&self) -> u32 {
        self.page_size
    }

    /// True when the host OS natively enforces 4 KiB page protection granularity
    /// (Linux 4 KiB, Windows 4 KiB `VirtualProtect`), so `mixed_host_pages == 0` always.
    #[allow(dead_code)]
    pub fn is_exact_host_page_size(&self) -> bool {
        self.page_size == GUEST_PAGE_SIZE as u32
    }

    /// Number of currently mapped host superpages whose 4 KiB guest sub-pages
    /// have heterogeneous `(R, W)` permissions. Always 0 on 4 KiB `page_size` hosts.
    #[allow(dead_code)]
    pub fn mixed_host_pages(&self) -> usize {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.mem1.as_ref().map(|m| m.mixed_host_pages))
            .unwrap_or(0)
    }

    /// Monotonic epoch bumped whenever `mixed_host_pages` changes or any 4 KiB
    /// sub-page protection tightens (used to drive exact-mode block deopt).
    #[allow(dead_code)]
    pub fn mixed_epoch(&self) -> u64 {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.mem1.as_ref().map(|m| m.mixed_epoch))
            .unwrap_or(0)
    }

    /// True iff `memory 1` is ready and every currently mapped host superpage
    /// has uniform 4 KiB sub-page permissions (`mixed_host_pages == 0`).
    pub fn exact_safe(&self) -> bool {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return false,
        };
        match (&guard.mem0, &guard.mem1) {
            (Some(_), Some(m1)) => self.granularity > 0 && m1.mixed_host_pages == 0,
            _ => false,
        }
    }

    /// Arm the creator so the very next `LinearMemory` allocation binds as `memory 0`.
    pub fn arm_mem0(&self) {
        self.next_mode.store(MODE_EXPECT_MEM0, Ordering::Release);
    }

    /// Arm the creator so the very next `LinearMemory` allocation binds as `memory 1`
    /// (4 GiB `env.guest_va` aperture).
    pub fn arm_mem1(&self) {
        self.next_mode.store(MODE_EXPECT_MEM1, Ordering::Release);
    }

    /// Disarm back to generic memory allocation mode.
    pub fn disarm(&self) {
        self.next_mode.store(MODE_GENERIC, Ordering::Release);
    }

    /// Returns true once both `memory 0` and `memory 1` are attached.
    pub fn is_ready(&self) -> bool {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return false,
        };
        guard.mem0.is_some() && guard.mem1.is_some() && self.granularity > 0
    }

    /// Dispatch `unkernel.kw_host_jit_mmu(op, a, b, c) -> i32`.
    pub fn handle_op(&self, op: u32, a: u64, b: u64, c: u64) -> i32 {
        match op {
            MMU_OP_GRANULARITY => {
                if self.is_ready() {
                    self.granularity as i32
                } else {
                    0
                }
            }
            MMU_OP_MAP => {
                let len = c >> 8;
                let prot = (c & 0xff) as u32;
                self.alias_map(a, b, len, prot)
            }
            MMU_OP_UNMAP => self.unmap(a, b),
            MMU_OP_PROTECT => self.protect(a, b, c as u32),
            MMU_OP_RESET => self.reset(),
            MMU_OP_DISCARD => self.discard_mem0(a, b),
            MMU_OP_EXACT_STATUS => i32::from(self.exact_safe()),
            MMU_OP_MAP_EXACT => {
                let n_sub = (self.granularity as u64 / GUEST_PAGE_SIZE).clamp(1, 16) as usize;
                let mut sub = [0u8; 16];
                for (k, slot) in sub[..n_sub].iter_mut().enumerate() {
                    *slot = ((c >> (2 * k)) & 0x3) as u8;
                }
                self.alias_map_exact(a, b, &sub[..n_sub])
            }
            MMU_OP_PROTECT_4K => self.protect_4k(a, b, c as u32),
            MMU_OP_SPEC_REGISTER => {
                self.spec_jit_cur_off.store(b, Ordering::Relaxed);
                self.spec_jit_cur_slot_off.store(c, Ordering::Relaxed);
                self.spec_hw_perm_base.store(a, Ordering::Release);
                self.mark_sync_dirty();
                if self.spec_disabled.load(Ordering::Acquire) {
                    0
                } else {
                    1
                }
            }
            _ => -1,
        }
    }

    /// Alias `[mem0_off, mem0_off + len)` into `memory 1` at `[guest_va, guest_va + len)`.
    /// Returns `1` on success, `0` if alignment/range/prot cannot be hardware-aliased,
    /// `<0` on OS error.
    pub fn alias_map(&self, guest_va: u64, mem0_off: u64, len: u64, prot: u32) -> i32 {
        let gran = self.granularity as u64;
        if gran == 0 || len == 0 || (prot != MMU_PROT_R && prot != MMU_PROT_RW) {
            return 0;
        }
        if (guest_va & (gran - 1)) != 0 || (mem0_off & (gran - 1)) != 0 || (len & (gran - 1)) != 0
        {
            return 0;
        }
        let Some(va_end) = guest_va.checked_add(len) else {
            return 0;
        };
        let Some(m0_end) = mem0_off.checked_add(len) else {
            return 0;
        };

        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return -1,
        };
        let HwMmuInner {
            mem0: Some(mem0),
            mem1: Some(mem1),
        } = &mut *inner
        else {
            return -1;
        };

        if va_end > mem1.size as u64 || m0_end > mem0.committed as u64 {
            return 0;
        }

        let rc = os::alias_map(mem0, mem1, guest_va, mem0_off, len, prot);
        if rc == 1 {
            #[cfg(not(target_os = "windows"))]
            insert_coalesced_range(&mut mem1.mapped, guest_va, len);
            record_applied_prot(mem1, guest_va, len, self.page_size as u64, prot);
            if self.page_size as u64 > GUEST_PAGE_SIZE {
                update_uniform_sub_pages(mem1, guest_va, len, self.page_size as u64, prot);
            }
            self.mark_sync_dirty();
        }
        rc
    }

    /// Map a single `granularity`-aligned superpage `[guest_va, guest_va + gran)`
    /// aliasing `mem0[mem0_off..mem0_off + gran)` with exact per-4 KiB sub-page
    /// permissions (`0=NONE, 1=R, 2=RW`).
    ///
    /// On 4 KiB `page_size` hosts (Linux & Windows), applies exact 4 KiB OS
    /// protection to every sub-page (`mixed_host_pages` stays 0).
    /// On coarse `page_size` hosts (macOS 16 KiB), computes `is_mixed` per host
    /// page and enforces **strictest-subpage** hardware protection (`PROT_NONE`
    /// if any sub-page is unmapped, `PROT_READ` if any sub-page is R-only,
    /// `PROT_RW` iff all sub-pages are RW) so an illegal read/write to a
    /// protected 4 KiB sub-page can NEVER succeed silently!
    pub fn alias_map_exact(&self, guest_va: u64, mem0_off: u64, sub_prots: &[u8]) -> i32 {
        let gran = self.granularity as u64;
        let psize = self.page_size as u64;
        if gran == 0 || psize == 0 {
            return 0;
        }
        let expected_sub = (gran / GUEST_PAGE_SIZE) as usize;
        if sub_prots.len() != expected_sub || expected_sub == 0 || expected_sub > 16 {
            return 0;
        }
        if sub_prots.iter().any(|&p| p as u32 > MMU_PROT_RW) {
            return 0;
        }
        if (guest_va & (gran - 1)) != 0 || (mem0_off & (gran - 1)) != 0 {
            return 0;
        }
        let Some(va_end) = guest_va.checked_add(gran) else {
            return 0;
        };
        let Some(m0_end) = mem0_off.checked_add(gran) else {
            return 0;
        };

        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return -1,
        };
        let HwMmuInner {
            mem0: Some(mem0),
            mem1: Some(mem1),
        } = &mut *inner
        else {
            return -1;
        };
        if va_end > mem1.size as u64 || m0_end > mem0.committed as u64 {
            return 0;
        }

        // First establish the zero-copy physical alias at the strictest initial
        // non-NONE protection (or R then tighten to NONE if any sub-page is NONE).
        let init_prot = if psize <= GUEST_PAGE_SIZE {
            // 4 KiB protect granularity (Linux / Windows): map RW, then tighten
            // each 4 KiB sub-page individually below.
            MMU_PROT_RW
        } else {
            let hp = HostPagePerms::from_slice(sub_prots);
            let strict = hp.strict_prot();
            if strict == MMU_PROT_RW { MMU_PROT_RW } else { MMU_PROT_R }
        };

        let rc = os::alias_map(mem0, mem1, guest_va, mem0_off, gran, init_prot);
        if rc != 1 {
            return rc;
        }
        #[cfg(not(target_os = "windows"))]
        insert_coalesced_range(&mut mem1.mapped, guest_va, gran);

        if psize <= GUEST_PAGE_SIZE {
            for (k, &p) in sub_prots.iter().enumerate() {
                let p32 = p as u32;
                let sub_va = guest_va + (k as u64) * GUEST_PAGE_SIZE;
                if p32 != init_prot {
                    let prc = os::protect(mem1, sub_va, GUEST_PAGE_SIZE, p32);
                    if prc != 1 {
                        return prc;
                    }
                }
                mem1.applied_prot.insert(sub_va, p32 as u8);
            }
            return 1;
        }

        // Coarse host `page_size > 4096` (e.g. macOS 16 KiB): track each host page
        // and enforce strictest-subpage hardware protection.
        let sub_per_hp = (psize / GUEST_PAGE_SIZE) as usize;
        let mut off = 0u64;
        let mut idx = 0usize;
        while off < gran {
            let hp_va = guest_va + off;
            let next_state = HostPagePerms::from_slice(&sub_prots[idx..idx + sub_per_hp]);
            let strict = next_state.strict_prot();
            if strict != init_prot {
                let prc = os::protect(mem1, hp_va, psize, strict);
                if prc != 1 {
                    return prc;
                }
            }
            mem1.applied_prot.insert(hp_va, strict as u8);
            let prev_mixed = mem1
                .sub_pages
                .insert(hp_va, next_state)
                .map(|p| p.is_mixed)
                .unwrap_or(false);
            if prev_mixed != next_state.is_mixed {
                if next_state.is_mixed {
                    mem1.mixed_host_pages += 1;
                } else {
                    mem1.mixed_host_pages = mem1.mixed_host_pages.saturating_sub(1);
                }
                mem1.mixed_epoch = mem1.mixed_epoch.wrapping_add(1);
            } else if next_state.is_mixed {
                mem1.mixed_epoch = mem1.mixed_epoch.wrapping_add(1);
            }
            off += psize;
            idx += sub_per_hp;
        }
        1
    }

    /// Update exact 4 KiB hardware protection on `[guest_va, guest_va + len)`.
    ///
    /// - On 4 KiB `page_size` hosts (Linux & Windows): delegates directly to
    ///   4 KiB `os::protect` (`mixed_host_pages` stays 0 always).
    /// - On coarse `page_size` hosts (macOS 16 KiB): updates per-4 KiB sub-page
    ///   permissions, updates `mixed_host_pages` / `mixed_epoch`, and applies
    ///   strictest-subpage `os::protect` to every affected host superpage so
    ///   protected 4 KiB sub-pages ALWAYS trap in hardware.
    pub fn protect_4k(&self, guest_va: u64, len: u64, prot: u32) -> i32 {
        let psize = self.page_size as u64;
        if psize == 0 || len == 0 || prot > MMU_PROT_RW {
            return 0;
        }
        if (guest_va & (GUEST_PAGE_SIZE - 1)) != 0 || (len & (GUEST_PAGE_SIZE - 1)) != 0 {
            return 0;
        }
        let Some(va_end) = guest_va.checked_add(len) else {
            return 0;
        };

        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return -1,
        };
        let Some(mem1) = inner.mem1.as_mut() else {
            return -1;
        };
        if va_end > mem1.size as u64 {
            return 0;
        }
        if !is_range_fully_mapped(&mem1.mapped, guest_va, va_end) {
            return 0;
        }

        if psize <= GUEST_PAGE_SIZE {
            let rc = os::protect(mem1, guest_va, len, prot);
            if rc == 1 {
                record_applied_prot(mem1, guest_va, len, psize, prot);
            }
            return rc;
        }

        let sub_per_hp = (psize / GUEST_PAGE_SIZE) as usize;
        let hp_lo = align_down_u64(guest_va, psize);
        let Some(hp_hi) = align_up_u64(va_end, psize) else {
            return 0;
        };
        let mut hp_va = hp_lo;
        while hp_va < hp_hi {
            let mut state = mem1
                .sub_pages
                .get(&hp_va)
                .copied()
                .unwrap_or_else(|| HostPagePerms::uniform(MMU_PROT_RW, sub_per_hp));
            let prev_mixed = state.is_mixed;
            let prev_strict = state.strict_prot();
            for k in 0..sub_per_hp {
                let sub_va = hp_va + (k as u64) * GUEST_PAGE_SIZE;
                if sub_va >= guest_va && sub_va < va_end {
                    state.sub_prot[k] = prot as u8;
                }
            }
            state.recompute();
            let new_strict = state.strict_prot();
            let prc = os::protect(mem1, hp_va, psize, new_strict);
            if prc != 1 {
                return prc;
            }
            mem1.applied_prot.insert(hp_va, new_strict as u8);
            mem1.sub_pages.insert(hp_va, state);
            if prev_mixed != state.is_mixed {
                if state.is_mixed {
                    mem1.mixed_host_pages += 1;
                } else {
                    mem1.mixed_host_pages = mem1.mixed_host_pages.saturating_sub(1);
                }
                mem1.mixed_epoch = mem1.mixed_epoch.wrapping_add(1);
            } else if new_strict < prev_strict {
                mem1.mixed_epoch = mem1.mixed_epoch.wrapping_add(1);
            }
            hp_va += psize;
        }
        1
    }

    /// Unmap `[guest_va, guest_va + len)` in `memory 1`, restoring `PROT_NONE`.
    /// Returns `1` on success, `0` on unaligned/out-of-range, `<0` on OS error.
    pub fn unmap(&self, guest_va: u64, len: u64) -> i32 {
        let gran = self.granularity as u64;
        if gran == 0 || len == 0 {
            return 0;
        }
        if (guest_va & (gran - 1)) != 0 || (len & (gran - 1)) != 0 {
            return 0;
        }
        let Some(va_end) = guest_va.checked_add(len) else {
            return 0;
        };

        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return -1,
        };
        let Some(mem1) = inner.mem1.as_mut() else {
            return -1;
        };
        if va_end > mem1.size as u64 {
            return 0;
        }

        let rc = os::unmap(mem1, guest_va, len);
        if rc == 1 {
            #[cfg(not(target_os = "windows"))]
            remove_range(&mut mem1.mapped, guest_va, len);
            remove_applied_prot(mem1, guest_va, len, self.page_size as u64);
            if self.page_size as u64 > GUEST_PAGE_SIZE {
                remove_sub_pages(mem1, guest_va, len, self.page_size as u64);
            }
            self.mark_sync_dirty();
        }
        rc
    }

    /// Update hardware protection on `memory 1` `[guest_va, guest_va + len)`.
    /// `prot`: `0 = NONE`, `1 = R`, `2 = RW`.
    /// Returns `1` on success, `0` on unaligned/out-of-range/invalid prot, `<0` on OS error.
    pub fn protect(&self, guest_va: u64, len: u64, prot: u32) -> i32 {
        let psize = self.page_size as u64;
        if psize == 0 || len == 0 || prot > MMU_PROT_RW {
            return 0;
        }
        if (guest_va & (psize - 1)) != 0 || (len & (psize - 1)) != 0 {
            return 0;
        }
        let Some(va_end) = guest_va.checked_add(len) else {
            return 0;
        };

        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return -1,
        };
        let Some(mem1) = inner.mem1.as_mut() else {
            return -1;
        };
        if va_end > mem1.size as u64 {
            return 0;
        }
        // Only permit protection updates on ranges currently mapped in `memory 1` so
        // `mprotect(PROT_READ|PROT_WRITE)` can never turn unmapped `PROT_NONE` slots
        // into untracked private RW anonymous RAM that escapes `reset()`.
        if !is_range_fully_mapped(&mem1.mapped, guest_va, va_end) {
            return 0;
        }

        let rc = os::protect(mem1, guest_va, len, prot);
        if rc == 1 {
            record_applied_prot(mem1, guest_va, len, self.page_size as u64, prot);
            if self.page_size as u64 > GUEST_PAGE_SIZE {
                update_uniform_sub_pages(mem1, guest_va, len, self.page_size as u64, prot);
            }
            self.mark_sync_dirty();
        }
        rc
    }

    /// Unmap all currently mapped ranges in `memory 1` back to `PROT_NONE` in O(mapped).
    pub fn reset(&self) -> i32 {
        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return -1,
        };
        let Some(mem1) = inner.mem1.as_mut() else {
            return -1;
        };
        let rc = os::reset(mem1);
        if rc == 1 {
            if mem1.mixed_host_pages > 0 {
                mem1.mixed_epoch = mem1.mixed_epoch.wrapping_add(1);
            }
            mem1.sub_pages.clear();
            mem1.applied_prot.clear();
            mem1.mixed_host_pages = 0;
            self.mark_sync_dirty();
        }
        rc
    }

    /// Reclaim physical host RAM for `memory 0` `[off, off + len)` by inward-aligning
    /// to the host OS page size so sub-page slices never corrupt adjacent data.
    /// Returns `1` on success (including safe no-op for sub-page ranges), `0` if out of range,
    /// `<0` on OS error.
    pub fn discard_mem0(&self, off: u64, len: u64) -> i32 {
        let psize = self.page_size as u64;
        if psize == 0 {
            return 0;
        }
        if len == 0 {
            return 1;
        }
        let Some(end) = off.checked_add(len) else {
            return 0;
        };

        let inner = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return -1,
        };
        let Some(mem0) = inner.mem0.as_ref() else {
            return -1;
        };
        if end > mem0.committed as u64 {
            return 0;
        }

        let Some(lo) = align_up_u64(off, psize) else {
            return 1;
        };
        let hi = align_down_u64(end, psize);
        if hi <= lo {
            return 1;
        }

        os::discard_mem0(mem0, lo, hi - lo)
    }

    #[cfg(test)]
    fn mapped_range_count(&self) -> usize {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.mem1.as_ref().map(|m| m.mapped.len()))
            .unwrap_or(0)
    }
}

/// Record last-applied hardware OS protection for `[start, start + len)`.
fn record_applied_prot(mem1: &mut Mem1Backing, start: u64, len: u64, psize: u64, prot: u32) {
    if psize == 0 {
        return;
    }
    let mut va = start;
    let end = start.saturating_add(len);
    let p = prot.min(MMU_PROT_RW) as u8;
    while va < end {
        mem1.applied_prot.insert(va, p);
        va += psize;
    }
}

/// Remove tracked hardware OS protection entries for `[start, start + len)`.
fn remove_applied_prot(mem1: &mut Mem1Backing, start: u64, len: u64, psize: u64) {
    if psize == 0 {
        return;
    }
    let mut va = start;
    let end = start.saturating_add(len);
    while va < end {
        mem1.applied_prot.remove(&va);
        va += psize;
    }
}

/// Update tracked `sub_pages` on a coarse host (`page_size > 4096`) when a full
/// host-page-aligned range `[start, start + len)` is mapped or protected uniformly.
fn update_uniform_sub_pages(
    mem1: &mut Mem1Backing,
    start: u64,
    len: u64,
    psize: u64,
    prot: u32,
) {
    let sub_per_hp = (psize / GUEST_PAGE_SIZE).clamp(1, 16) as usize;
    let uniform = HostPagePerms::uniform(prot, sub_per_hp);
    let mut va = start;
    let end = start.saturating_add(len);
    while va < end {
        if let Some(prev) = mem1.sub_pages.insert(va, uniform) {
            if prev.is_mixed {
                mem1.mixed_host_pages = mem1.mixed_host_pages.saturating_sub(1);
                mem1.mixed_epoch = mem1.mixed_epoch.wrapping_add(1);
            }
        }
        va += psize;
    }
}

/// Remove tracked `sub_pages` entries when `[start, start + len)` is unmapped.
fn remove_sub_pages(mem1: &mut Mem1Backing, start: u64, len: u64, psize: u64) {
    let mut va = start;
    let end = start.saturating_add(len);
    while va < end {
        if let Some(prev) = mem1.sub_pages.remove(&va) {
            if prev.is_mixed {
                mem1.mixed_host_pages = mem1.mixed_host_pages.saturating_sub(1);
                mem1.mixed_epoch = mem1.mixed_epoch.wrapping_add(1);
            }
        }
        va += psize;
    }
}

/// Returns true iff `[start, end)` is completely covered by tracked mappings in `mapped`
/// (works for both coalesced Unix ranges and fixed-64 KiB Windows granules).
fn is_range_fully_mapped(mapped: &BTreeMap<u64, u64>, start: u64, end: u64) -> bool {
    let mut cur = start;
    while cur < end {
        let Some((&k, &l)) = mapped.range(..=cur).next_back() else {
            return false;
        };
        let k_end = k.saturating_add(l);
        if k_end <= cur {
            return false;
        }
        cur = k_end;
    }
    true
}

/// Insert `[start, start + len)` into a disjoint, coalesced `BTreeMap<start, len>`.
#[cfg(any(not(target_os = "windows"), test))]
fn insert_coalesced_range(map: &mut BTreeMap<u64, u64>, start: u64, len: u64) {
    let mut new_start = start;
    let mut new_end = start + len;

    // Check predecessor that may overlap or touch `new_start`.
    let prev_key = map
        .range(..=new_start)
        .next_back()
        .and_then(|(&k, &l)| if k + l >= new_start { Some(k) } else { None });
    if let Some(k) = prev_key {
        let l = map.remove(&k).unwrap();
        new_start = new_start.min(k);
        new_end = new_end.max(k + l);
    }

    // Absorb all successors starting at or before `new_end`.
    loop {
        let next_key = map
            .range(new_start..=new_end)
            .next()
            .map(|(&k, _)| k);
        match next_key {
            Some(k) => {
                let l = map.remove(&k).unwrap();
                new_end = new_end.max(k + l);
            }
            None => break,
        }
    }

    map.insert(new_start, new_end - new_start);
}

/// Subtract `[start, start + len)` from a disjoint `BTreeMap<start, len>`.
#[cfg(any(not(target_os = "windows"), test))]
fn remove_range(map: &mut BTreeMap<u64, u64>, start: u64, len: u64) {
    let end = start + len;

    // Check predecessor overlapping `start`.
    if let Some((&k, &l)) = map.range(..start).next_back() {
        let k_end = k + l;
        if k_end > start {
            map.insert(k, start - k);
            if k_end > end {
                map.insert(end, k_end - end);
                return;
            }
        }
    }

    // Remove or trim any entries starting inside `[start, end)`.
    let keys: Vec<u64> = map.range(start..end).map(|(&k, _)| k).collect();
    for k in keys {
        let l = map.remove(&k).unwrap();
        let k_end = k + l;
        if k_end > end {
            map.insert(end, k_end - end);
        }
    }
}

/// Check whether `[slot_va, slot_va + gran)` needs splitting out of an enclosing
/// Windows placeholder interval. Returns `Ok(None)` if already an exact `gran`-byte
/// placeholder, `Ok(Some((p_start, p_len)))` if splitting is needed, or `Err(())`
/// if not covered.
#[cfg(any(target_os = "windows", test))]
fn plan_placeholder_split(
    placeholders: &BTreeMap<u64, u64>,
    slot_va: u64,
    gran: u64,
) -> std::result::Result<Option<(u64, u64)>, ()> {
    let Some((&p_start, &p_len)) = placeholders.range(..=slot_va).next_back() else {
        return Err(());
    };
    if slot_va + gran > p_start + p_len {
        return Err(());
    }
    if p_start == slot_va && p_len == gran {
        Ok(None)
    } else {
        Ok(Some((p_start, p_len)))
    }
}

/// Record a completed `VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)` split
/// of `[slot_va, slot_va + gran)` out of `[p_start, p_start + p_len)`.
#[cfg(any(target_os = "windows", test))]
fn commit_placeholder_split(
    placeholders: &mut BTreeMap<u64, u64>,
    p_start: u64,
    p_len: u64,
    slot_va: u64,
    gran: u64,
) {
    let p_end = p_start + p_len;
    let slot_end = slot_va + gran;
    placeholders.remove(&p_start);
    if slot_va > p_start {
        placeholders.insert(p_start, slot_va - p_start);
    }
    placeholders.insert(slot_va, gran);
    if slot_end < p_end {
        placeholders.insert(slot_end, p_end - slot_end);
    }
}

/// Reclaim physical host RAM on a stock anonymous Wasm linear memory (used when
/// `MMU_OP_DISCARD` is invoked with `--no-hw-mmu` / `--mem64`). Inward-aligns
/// `[off, off + len)` to the host OS page size.
pub fn discard_anonymous_range(base: *const u8, mem_len: usize, off: u64, len: u64) -> i32 {
    if len == 0 {
        return 1;
    }
    let Some(end) = off.checked_add(len) else {
        return 0;
    };
    if end > mem_len as u64 {
        return 0;
    }
    let Ok((_, psize)) = os::detect_granularity() else {
        return 0;
    };
    let psize = psize as u64;
    if psize == 0 {
        return 0;
    }
    let Some(abs_start) = (base as u64).checked_add(off) else {
        return 0;
    };
    let Some(abs_end) = (base as u64).checked_add(end) else {
        return 0;
    };
    let Some(lo) = align_up_u64(abs_start, psize) else {
        return 1;
    };
    let hi = align_down_u64(abs_end, psize);
    if hi <= lo {
        return 1;
    }
    os::discard_anonymous(lo as usize as *mut c_void, (hi - lo) as usize)
}

/// Custom Wasmtime `MemoryCreator` registered on `Config::with_host_memory`.
pub struct HwMmuMemoryCreator {
    controller: Arc<HwMmuController>,
    guard_before_memory: bool,
}

impl HwMmuMemoryCreator {
    pub fn new(controller: Arc<HwMmuController>, guard_before_memory: bool) -> Self {
        Self {
            controller,
            guard_before_memory,
        }
    }
}

// SAFETY: Every `LinearMemory` implementation returned satisfies Wasmtime's
// reservation, guard-region (pre-guard and post-guard), zero-fill, and pointer
// stability invariants.
unsafe impl MemoryCreator for HwMmuMemoryCreator {
    fn new_memory(&self, request: &MemoryRequest<'_>) -> Result<Box<dyn LinearMemory>> {
        let mode = self
            .controller
            .next_mode
            .swap(MODE_GENERIC, Ordering::AcqRel);
        let page_size = self.controller.page_size.max(4096) as usize;
        let post_guard = align_up(request.guard_size_in_bytes(), page_size)?;
        let pre_guard = if self.guard_before_memory {
            post_guard
        } else {
            0
        };

        match mode {
            MODE_EXPECT_MEM0 => {
                let minimum = request.minimum();
                let reserved = request.reserved_size_in_bytes();
                let capacity = align_up(reserved.max(minimum).max(page_size), page_size)?;
                let mem = os::AllocMem0::new(
                    Arc::clone(&self.controller),
                    minimum,
                    capacity,
                    pre_guard,
                    post_guard,
                    page_size,
                )?;
                Ok(Box::new(mem))
            }
            MODE_EXPECT_MEM1 => {
                if request.minimum() != APERTURE_BYTES {
                    bail!(
                        "expected 4 GiB aperture for memory 1, got {} bytes",
                        request.minimum()
                    );
                }
                let capacity = align_up(
                    request.reserved_size_in_bytes().max(APERTURE_BYTES),
                    page_size,
                )?;
                let mem = os::GuestVaAperture::new(
                    Arc::clone(&self.controller),
                    capacity,
                    pre_guard,
                    post_guard,
                )?;
                Ok(Box::new(mem))
            }
            _ => {
                let minimum = request.minimum();
                let mut capacity = request.reserved_size_in_bytes().max(minimum);
                if capacity == 0 {
                    capacity = minimum.max(64 * 1024 * 1024);
                } else if capacity == minimum {
                    // Allow dynamic growth when Wasmtime did not specify a static reservation.
                    let max_hint = request.maximum().unwrap_or(256 * 1024 * 1024);
                    capacity = capacity.max(max_hint.min(APERTURE_BYTES));
                }
                capacity = align_up(capacity.max(page_size), page_size)?;
                let mem = os::GenericMmapMemory::new(
                    minimum,
                    capacity,
                    pre_guard,
                    post_guard,
                    page_size,
                )?;
                Ok(Box::new(mem))
            }
        }
    }
}

// ===========================================================================
// Platform backend: macOS (mach_vm_remap + mprotect + mmap)
// ===========================================================================
#[cfg(target_os = "macos")]
mod os {
    use super::*;

    const PROT_NONE: i32 = 0;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;

    const MAP_PRIVATE: i32 = 0x0002;
    const MAP_FIXED: i32 = 0x0010;
    const MAP_ANON: i32 = 0x1000;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    const _SC_PAGESIZE: i32 = 29;

    const VM_FLAGS_FIXED: i32 = 0x0000;
    const VM_FLAGS_OVERWRITE: i32 = 0x4000;
    const VM_INHERIT_NONE: u32 = 2;
    const VM_PROT_READ: i32 = 1;
    const VM_PROT_WRITE: i32 = 2;
    const KERN_SUCCESS: i32 = 0;
    const MADV_FREE: i32 = 5;
    const MADV_FREE_REUSABLE: i32 = 7;

    unsafe extern "C" {
        static mach_task_self_: u32;
        fn sysconf(name: i32) -> isize;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        fn mach_vm_remap(
            target_task: u32,
            target_address: *mut u64,
            size: u64,
            mask: u64,
            flags: i32,
            src_task: u32,
            src_address: u64,
            copy: i32,
            cur_protection: *mut i32,
            max_protection: *mut i32,
            inheritance: u32,
        ) -> i32;
    }

    pub fn detect_granularity() -> Result<(u32, u32)> {
        let ps = unsafe { sysconf(_SC_PAGESIZE) };
        if ps <= 0 || !(ps as usize).is_power_of_two() {
            bail!("invalid macOS page size from sysconf(_SC_PAGESIZE): {ps}");
        }
        let ps = ps as u32;
        Ok((ps, ps))
    }

    fn mmap_reserve_none(total_bytes: usize) -> Result<*mut u8> {
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                total_bytes,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED || ptr.is_null() {
            bail!(
                "mmap(PROT_NONE, {} bytes) failed: {}",
                total_bytes,
                std::io::Error::last_os_error()
            );
        }
        Ok(ptr.cast::<u8>())
    }

    fn prot_to_unix(prot: u32) -> i32 {
        match prot {
            MMU_PROT_NONE => PROT_NONE,
            MMU_PROT_R => PROT_READ,
            MMU_PROT_RW => PROT_READ | PROT_WRITE,
            _ => PROT_NONE,
        }
    }

    pub struct AllocMem0 {
        controller: Arc<HwMmuController>,
        raw_base: *mut u8,
        total_bytes: usize,
        data_base: *mut u8,
        len: usize,
        committed: usize,
        capacity: usize,
        page_size: usize,
    }

    // SAFETY: Raw pointers refer to an owned OS mmap reservation whose lifetime
    // is tied to `self`.
    unsafe impl Send for AllocMem0 {}
    unsafe impl Sync for AllocMem0 {}

    impl AllocMem0 {
        pub fn new(
            controller: Arc<HwMmuController>,
            minimum: usize,
            capacity: usize,
            pre_guard: usize,
            post_guard: usize,
            page_size: usize,
        ) -> Result<Self> {
            let total_bytes = pre_guard
                .checked_add(capacity)
                .and_then(|v| v.checked_add(post_guard))
                .ok_or_else(|| wasmtime::format_err!("mem0 reservation overflow"))?;
            let raw_base = mmap_reserve_none(total_bytes)?;
            let data_base = unsafe { raw_base.add(pre_guard) };
            let committed = if minimum > 0 {
                let commit = align_up(minimum, page_size)?;
                let rc = unsafe { mprotect(data_base.cast(), commit, PROT_READ | PROT_WRITE) };
                if rc != 0 {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        let _ = munmap(raw_base.cast(), total_bytes);
                    }
                    bail!("mprotect initial mem0 ({commit} bytes) failed: {err}");
                }
                commit
            } else {
                0
            };

            if let Ok(mut inner) = controller.inner.lock() {
                inner.mem0 = Some(Mem0Backing {
                    base: data_base as usize,
                    committed,
                });
            }

            Ok(Self {
                controller,
                raw_base,
                total_bytes,
                data_base,
                len: minimum,
                committed,
                capacity,
                page_size,
            })
        }
    }

    impl Drop for AllocMem0 {
        fn drop(&mut self) {
            if let Ok(mut inner) = self.controller.inner.lock() {
                inner.mem0 = None;
            }
            unsafe {
                let _ = munmap(self.raw_base.cast(), self.total_bytes);
            }
        }
    }

    unsafe impl LinearMemory for AllocMem0 {
        fn byte_size(&self) -> usize {
            self.len
        }
        fn byte_capacity(&self) -> usize {
            self.capacity
        }
        fn as_ptr(&self) -> *mut u8 {
            self.data_base
        }
        fn grow_to(&mut self, new_size: usize) -> Result<()> {
            if new_size <= self.len {
                self.len = new_size;
                return Ok(());
            }
            if new_size > self.capacity {
                bail!(
                    "mem0 grow_to({new_size}) exceeds capacity {}",
                    self.capacity
                );
            }
            let new_committed = align_up(new_size, self.page_size)?;
            if new_committed > self.committed {
                let delta = new_committed - self.committed;
                let rc = unsafe {
                    mprotect(
                        self.data_base.add(self.committed).cast(),
                        delta,
                        PROT_READ | PROT_WRITE,
                    )
                };
                if rc != 0 {
                    bail!(
                        "mprotect grow mem0 (+{delta} bytes) failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
                self.committed = new_committed;
                if let Ok(mut inner) = self.controller.inner.lock() {
                    if let Some(m0) = inner.mem0.as_mut() {
                        m0.committed = new_committed;
                    }
                }
            }
            self.len = new_size;
            Ok(())
        }
    }

    pub struct GuestVaAperture {
        controller: Arc<HwMmuController>,
        raw_base: *mut u8,
        total_bytes: usize,
        data_base: *mut u8,
        capacity: usize,
    }

    unsafe impl Send for GuestVaAperture {}
    unsafe impl Sync for GuestVaAperture {}

    impl GuestVaAperture {
        pub fn new(
            controller: Arc<HwMmuController>,
            capacity: usize,
            pre_guard: usize,
            post_guard: usize,
        ) -> Result<Self> {
            let total_bytes = pre_guard
                .checked_add(capacity)
                .and_then(|v| v.checked_add(post_guard))
                .ok_or_else(|| wasmtime::format_err!("mem1 reservation overflow"))?;
            let raw_base = mmap_reserve_none(total_bytes)?;
            let data_base = unsafe { raw_base.add(pre_guard) };

            if let Ok(mut inner) = controller.inner.lock() {
                inner.mem1 = Some(Mem1Backing {
                    base: data_base as usize,
                    size: APERTURE_BYTES,
                    mapped: BTreeMap::new(),
                    sub_pages: BTreeMap::new(),
                    mixed_host_pages: 0,
                    mixed_epoch: 0,
                    applied_prot: BTreeMap::new(),
                });
            }

            Ok(Self {
                controller,
                raw_base,
                total_bytes,
                data_base,
                capacity,
            })
        }
    }

    impl Drop for GuestVaAperture {
        fn drop(&mut self) {
            if let Ok(mut inner) = self.controller.inner.lock() {
                inner.mem1 = None;
            }
            unsafe {
                let _ = munmap(self.raw_base.cast(), self.total_bytes);
            }
        }
    }

    unsafe impl LinearMemory for GuestVaAperture {
        fn byte_size(&self) -> usize {
            APERTURE_BYTES
        }
        fn byte_capacity(&self) -> usize {
            self.capacity
        }
        fn as_ptr(&self) -> *mut u8 {
            self.data_base
        }
        fn grow_to(&mut self, new_size: usize) -> Result<()> {
            if new_size == APERTURE_BYTES {
                Ok(())
            } else {
                bail!("guest VA aperture has fixed 4 GiB size")
            }
        }
    }

    pub struct GenericMmapMemory {
        raw_base: *mut u8,
        total_bytes: usize,
        data_base: *mut u8,
        len: usize,
        committed: usize,
        capacity: usize,
        page_size: usize,
    }

    unsafe impl Send for GenericMmapMemory {}
    unsafe impl Sync for GenericMmapMemory {}

    impl GenericMmapMemory {
        pub fn new(
            minimum: usize,
            capacity: usize,
            pre_guard: usize,
            post_guard: usize,
            page_size: usize,
        ) -> Result<Self> {
            let total_bytes = pre_guard
                .checked_add(capacity)
                .and_then(|v| v.checked_add(post_guard))
                .ok_or_else(|| wasmtime::format_err!("generic memory reservation overflow"))?;
            let raw_base = mmap_reserve_none(total_bytes)?;
            let data_base = unsafe { raw_base.add(pre_guard) };
            let committed = if minimum > 0 {
                let commit = align_up(minimum, page_size)?;
                let rc = unsafe { mprotect(data_base.cast(), commit, PROT_READ | PROT_WRITE) };
                if rc != 0 {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        let _ = munmap(raw_base.cast(), total_bytes);
                    }
                    bail!("mprotect initial generic memory ({commit} bytes) failed: {err}");
                }
                commit
            } else {
                0
            };
            Ok(Self {
                raw_base,
                total_bytes,
                data_base,
                len: minimum,
                committed,
                capacity,
                page_size,
            })
        }
    }

    impl Drop for GenericMmapMemory {
        fn drop(&mut self) {
            unsafe {
                let _ = munmap(self.raw_base.cast(), self.total_bytes);
            }
        }
    }

    unsafe impl LinearMemory for GenericMmapMemory {
        fn byte_size(&self) -> usize {
            self.len
        }
        fn byte_capacity(&self) -> usize {
            self.capacity
        }
        fn as_ptr(&self) -> *mut u8 {
            self.data_base
        }
        fn grow_to(&mut self, new_size: usize) -> Result<()> {
            if new_size <= self.len {
                self.len = new_size;
                return Ok(());
            }
            if new_size > self.capacity {
                bail!(
                    "generic memory grow_to({new_size}) exceeds capacity {}",
                    self.capacity
                );
            }
            let new_committed = align_up(new_size, self.page_size)?;
            if new_committed > self.committed {
                let delta = new_committed - self.committed;
                let rc = unsafe {
                    mprotect(
                        self.data_base.add(self.committed).cast(),
                        delta,
                        PROT_READ | PROT_WRITE,
                    )
                };
                if rc != 0 {
                    bail!(
                        "mprotect grow generic memory (+{delta} bytes) failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
                self.committed = new_committed;
            }
            self.len = new_size;
            Ok(())
        }
    }

    pub fn alias_map(
        mem0: &Mem0Backing,
        mem1: &mut Mem1Backing,
        guest_va: u64,
        mem0_off: u64,
        len: u64,
        prot: u32,
    ) -> i32 {
        let task = unsafe { mach_task_self_ };
        let expected_target = (mem1.base as u64).wrapping_add(guest_va);
        let mut target = expected_target;
        let src = (mem0.base as u64).wrapping_add(mem0_off);
        let mut cur_prot: i32 = 0;
        let mut max_prot: i32 = 0;

        let kr = unsafe {
            mach_vm_remap(
                task,
                &mut target,
                len,
                0,
                VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                task,
                src,
                0, // copy = FALSE (shared zero-copy physical alias)
                &mut cur_prot,
                &mut max_prot,
                VM_INHERIT_NONE,
            )
        };
        if kr != KERN_SUCCESS || target != expected_target {
            return -(kr.abs().max(1));
        }

        let want_vm_prot = if prot == MMU_PROT_RW {
            VM_PROT_READ | VM_PROT_WRITE
        } else {
            VM_PROT_READ
        };
        if cur_prot != want_vm_prot {
            let rc = unsafe { mprotect(target as *mut c_void, len as usize, prot_to_unix(prot)) };
            if rc != 0 {
                // Roll back the remapped alias so no untracked RW mapping survives on error.
                let _ = unmap(mem1, guest_va, len);
                return -2;
            }
        }
        1
    }

    pub fn unmap(mem1: &mut Mem1Backing, guest_va: u64, len: u64) -> i32 {
        let target = (mem1.base as usize).wrapping_add(guest_va as usize) as *mut c_void;
        let ptr = unsafe {
            mmap(
                target,
                len as usize,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANON | MAP_FIXED,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED || ptr != target {
            return -3;
        }
        1
    }

    pub fn protect(mem1: &mut Mem1Backing, guest_va: u64, len: u64, prot: u32) -> i32 {
        let target = (mem1.base as usize).wrapping_add(guest_va as usize) as *mut c_void;
        let rc = unsafe { mprotect(target, len as usize, prot_to_unix(prot)) };
        if rc != 0 {
            return -4;
        }
        1
    }

    pub fn reset(mem1: &mut Mem1Backing) -> i32 {
        let ranges = std::mem::take(&mut mem1.mapped);
        let mut failed = BTreeMap::new();
        for (va, len) in ranges {
            let target = (mem1.base as usize).wrapping_add(va as usize) as *mut c_void;
            let ptr = unsafe {
                mmap(
                    target,
                    len as usize,
                    PROT_NONE,
                    MAP_PRIVATE | MAP_ANON | MAP_FIXED,
                    -1,
                    0,
                )
            };
            if ptr == MAP_FAILED || ptr != target {
                failed.insert(va, len);
            }
        }
        if !failed.is_empty() {
            mem1.mapped = failed;
            return -5;
        }
        1
    }

    pub fn discard_anonymous(target: *mut c_void, len: usize) -> i32 {
        let rc = unsafe { madvise(target, len, MADV_FREE_REUSABLE) };
        if rc == 0 {
            return 1;
        }
        let rc2 = unsafe { madvise(target, len, MADV_FREE) };
        if rc2 == 0 { 1 } else { -6 }
    }

    pub fn discard_mem0(mem0: &Mem0Backing, lo: u64, len: u64) -> i32 {
        let target = (mem0.base as usize).wrapping_add(lo as usize) as *mut c_void;
        discard_anonymous(target, len as usize)
    }
}

// ===========================================================================
// Platform backend: Linux (memfd_create + ftruncate + mmap(MAP_SHARED|MAP_FIXED))
// ===========================================================================
#[cfg(target_os = "linux")]
mod os {
    use super::*;

    const PROT_NONE: i32 = 0;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;

    const MAP_SHARED: i32 = 0x01;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_FIXED: i32 = 0x10;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    const _SC_PAGESIZE: i32 = 30;
    const MFD_CLOEXEC: u32 = 0x0001;
    const FALLOC_FL_KEEP_SIZE: i32 = 0x01;
    const FALLOC_FL_PUNCH_HOLE: i32 = 0x02;
    const MADV_DONTNEED: i32 = 4;

    unsafe extern "C" {
        fn sysconf(name: i32) -> isize;
        fn memfd_create(name: *const u8, flags: u32) -> i32;
        fn ftruncate(fd: i32, length: i64) -> i32;
        fn fallocate(fd: i32, mode: i32, offset: i64, len: i64) -> i32;
        fn close(fd: i32) -> i32;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }

    pub fn detect_granularity() -> Result<(u32, u32)> {
        let ps = unsafe { sysconf(_SC_PAGESIZE) };
        if ps <= 0 || !(ps as usize).is_power_of_two() {
            bail!("invalid Linux page size from sysconf(_SC_PAGESIZE): {ps}");
        }
        let ps = ps as u32;
        Ok((ps, ps))
    }

    fn mmap_reserve_none(total_bytes: usize) -> Result<*mut u8> {
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                total_bytes,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED || ptr.is_null() {
            bail!(
                "mmap(PROT_NONE, {} bytes) failed: {}",
                total_bytes,
                std::io::Error::last_os_error()
            );
        }
        Ok(ptr.cast::<u8>())
    }

    fn prot_to_unix(prot: u32) -> i32 {
        match prot {
            MMU_PROT_NONE => PROT_NONE,
            MMU_PROT_R => PROT_READ,
            MMU_PROT_RW => PROT_READ | PROT_WRITE,
            _ => PROT_NONE,
        }
    }

    pub struct AllocMem0 {
        controller: Arc<HwMmuController>,
        raw_base: *mut u8,
        total_bytes: usize,
        data_base: *mut u8,
        memfd: i32,
        len: usize,
        committed: usize,
        capacity: usize,
        page_size: usize,
    }

    unsafe impl Send for AllocMem0 {}
    unsafe impl Sync for AllocMem0 {}

    impl AllocMem0 {
        pub fn new(
            controller: Arc<HwMmuController>,
            minimum: usize,
            capacity: usize,
            pre_guard: usize,
            post_guard: usize,
            page_size: usize,
        ) -> Result<Self> {
            let total_bytes = pre_guard
                .checked_add(capacity)
                .and_then(|v| v.checked_add(post_guard))
                .ok_or_else(|| wasmtime::format_err!("mem0 reservation overflow"))?;
            let memfd = unsafe { memfd_create(b"kwemu-mem0\0".as_ptr(), MFD_CLOEXEC) };
            if memfd < 0 {
                bail!(
                    "memfd_create failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            let raw_base = match mmap_reserve_none(total_bytes) {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        let _ = close(memfd);
                    }
                    return Err(e);
                }
            };
            let data_base = unsafe { raw_base.add(pre_guard) };
            let committed = if minimum > 0 {
                let commit = align_up(minimum, page_size)?;
                if unsafe { ftruncate(memfd, commit as i64) } != 0 {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        let _ = munmap(raw_base.cast(), total_bytes);
                        let _ = close(memfd);
                    }
                    bail!("ftruncate(memfd, {commit}) failed: {err}");
                }
                let p = unsafe {
                    mmap(
                        data_base.cast(),
                        commit,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED,
                        memfd,
                        0,
                    )
                };
                if p == MAP_FAILED || p != data_base.cast() {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        let _ = munmap(raw_base.cast(), total_bytes);
                        let _ = close(memfd);
                    }
                    bail!("mmap initial mem0 ({commit} bytes) failed: {err}");
                }
                commit
            } else {
                0
            };

            if let Ok(mut inner) = controller.inner.lock() {
                inner.mem0 = Some(Mem0Backing {
                    base: data_base as usize,
                    committed,
                    memfd,
                });
            }

            Ok(Self {
                controller,
                raw_base,
                total_bytes,
                data_base,
                memfd,
                len: minimum,
                committed,
                capacity,
                page_size,
            })
        }
    }

    impl Drop for AllocMem0 {
        fn drop(&mut self) {
            if let Ok(mut inner) = self.controller.inner.lock() {
                inner.mem0 = None;
            }
            unsafe {
                let _ = munmap(self.raw_base.cast(), self.total_bytes);
                let _ = close(self.memfd);
            }
        }
    }

    unsafe impl LinearMemory for AllocMem0 {
        fn byte_size(&self) -> usize {
            self.len
        }
        fn byte_capacity(&self) -> usize {
            self.capacity
        }
        fn as_ptr(&self) -> *mut u8 {
            self.data_base
        }
        fn grow_to(&mut self, new_size: usize) -> Result<()> {
            if new_size <= self.len {
                self.len = new_size;
                return Ok(());
            }
            if new_size > self.capacity {
                bail!(
                    "mem0 grow_to({new_size}) exceeds capacity {}",
                    self.capacity
                );
            }
            let new_committed = align_up(new_size, self.page_size)?;
            if new_committed > self.committed {
                if unsafe { ftruncate(self.memfd, new_committed as i64) } != 0 {
                    bail!(
                        "ftruncate grow mem0 ({new_committed}) failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
                let delta = new_committed - self.committed;
                let target = unsafe { self.data_base.add(self.committed) };
                let p = unsafe {
                    mmap(
                        target.cast(),
                        delta,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED,
                        self.memfd,
                        self.committed as i64,
                    )
                };
                if p == MAP_FAILED || p != target.cast() {
                    bail!(
                        "mmap grow mem0 (+{delta} bytes) failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
                self.committed = new_committed;
                if let Ok(mut inner) = self.controller.inner.lock() {
                    if let Some(m0) = inner.mem0.as_mut() {
                        m0.committed = new_committed;
                    }
                }
            }
            self.len = new_size;
            Ok(())
        }
    }

    pub struct GuestVaAperture {
        controller: Arc<HwMmuController>,
        raw_base: *mut u8,
        total_bytes: usize,
        data_base: *mut u8,
        capacity: usize,
    }

    unsafe impl Send for GuestVaAperture {}
    unsafe impl Sync for GuestVaAperture {}

    impl GuestVaAperture {
        pub fn new(
            controller: Arc<HwMmuController>,
            capacity: usize,
            pre_guard: usize,
            post_guard: usize,
        ) -> Result<Self> {
            let total_bytes = pre_guard
                .checked_add(capacity)
                .and_then(|v| v.checked_add(post_guard))
                .ok_or_else(|| wasmtime::format_err!("mem1 reservation overflow"))?;
            let raw_base = mmap_reserve_none(total_bytes)?;
            let data_base = unsafe { raw_base.add(pre_guard) };

            if let Ok(mut inner) = controller.inner.lock() {
                inner.mem1 = Some(Mem1Backing {
                    base: data_base as usize,
                    size: APERTURE_BYTES,
                    mapped: BTreeMap::new(),
                    sub_pages: BTreeMap::new(),
                    mixed_host_pages: 0,
                    mixed_epoch: 0,
                    applied_prot: BTreeMap::new(),
                });
            }

            Ok(Self {
                controller,
                raw_base,
                total_bytes,
                data_base,
                capacity,
            })
        }
    }

    impl Drop for GuestVaAperture {
        fn drop(&mut self) {
            if let Ok(mut inner) = self.controller.inner.lock() {
                inner.mem1 = None;
            }
            unsafe {
                let _ = munmap(self.raw_base.cast(), self.total_bytes);
            }
        }
    }

    unsafe impl LinearMemory for GuestVaAperture {
        fn byte_size(&self) -> usize {
            APERTURE_BYTES
        }
        fn byte_capacity(&self) -> usize {
            self.capacity
        }
        fn as_ptr(&self) -> *mut u8 {
            self.data_base
        }
        fn grow_to(&mut self, new_size: usize) -> Result<()> {
            if new_size == APERTURE_BYTES {
                Ok(())
            } else {
                bail!("guest VA aperture has fixed 4 GiB size")
            }
        }
    }

    pub struct GenericMmapMemory {
        raw_base: *mut u8,
        total_bytes: usize,
        data_base: *mut u8,
        len: usize,
        committed: usize,
        capacity: usize,
        page_size: usize,
    }

    unsafe impl Send for GenericMmapMemory {}
    unsafe impl Sync for GenericMmapMemory {}

    impl GenericMmapMemory {
        pub fn new(
            minimum: usize,
            capacity: usize,
            pre_guard: usize,
            post_guard: usize,
            page_size: usize,
        ) -> Result<Self> {
            let total_bytes = pre_guard
                .checked_add(capacity)
                .and_then(|v| v.checked_add(post_guard))
                .ok_or_else(|| wasmtime::format_err!("generic memory reservation overflow"))?;
            let raw_base = mmap_reserve_none(total_bytes)?;
            let data_base = unsafe { raw_base.add(pre_guard) };
            let committed = if minimum > 0 {
                let commit = align_up(minimum, page_size)?;
                let rc = unsafe { mprotect(data_base.cast(), commit, PROT_READ | PROT_WRITE) };
                if rc != 0 {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        let _ = munmap(raw_base.cast(), total_bytes);
                    }
                    bail!("mprotect initial generic memory ({commit} bytes) failed: {err}");
                }
                commit
            } else {
                0
            };
            Ok(Self {
                raw_base,
                total_bytes,
                data_base,
                len: minimum,
                committed,
                capacity,
                page_size,
            })
        }
    }

    impl Drop for GenericMmapMemory {
        fn drop(&mut self) {
            unsafe {
                let _ = munmap(self.raw_base.cast(), self.total_bytes);
            }
        }
    }

    unsafe impl LinearMemory for GenericMmapMemory {
        fn byte_size(&self) -> usize {
            self.len
        }
        fn byte_capacity(&self) -> usize {
            self.capacity
        }
        fn as_ptr(&self) -> *mut u8 {
            self.data_base
        }
        fn grow_to(&mut self, new_size: usize) -> Result<()> {
            if new_size <= self.len {
                self.len = new_size;
                return Ok(());
            }
            if new_size > self.capacity {
                bail!(
                    "generic memory grow_to({new_size}) exceeds capacity {}",
                    self.capacity
                );
            }
            let new_committed = align_up(new_size, self.page_size)?;
            if new_committed > self.committed {
                let delta = new_committed - self.committed;
                let rc = unsafe {
                    mprotect(
                        self.data_base.add(self.committed).cast(),
                        delta,
                        PROT_READ | PROT_WRITE,
                    )
                };
                if rc != 0 {
                    bail!(
                        "mprotect grow generic memory (+{delta} bytes) failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
                self.committed = new_committed;
            }
            self.len = new_size;
            Ok(())
        }
    }

    pub fn alias_map(
        mem0: &Mem0Backing,
        mem1: &mut Mem1Backing,
        guest_va: u64,
        mem0_off: u64,
        len: u64,
        prot: u32,
    ) -> i32 {
        let target = (mem1.base as usize).wrapping_add(guest_va as usize) as *mut c_void;
        let ptr = unsafe {
            mmap(
                target,
                len as usize,
                prot_to_unix(prot),
                MAP_SHARED | MAP_FIXED,
                mem0.memfd,
                mem0_off as i64,
            )
        };
        if ptr == MAP_FAILED || ptr != target {
            return -1;
        }
        1
    }

    pub fn unmap(mem1: &mut Mem1Backing, guest_va: u64, len: u64) -> i32 {
        let target = (mem1.base as usize).wrapping_add(guest_va as usize) as *mut c_void;
        let ptr = unsafe {
            mmap(
                target,
                len as usize,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED || ptr != target {
            return -3;
        }
        1
    }

    pub fn protect(mem1: &mut Mem1Backing, guest_va: u64, len: u64, prot: u32) -> i32 {
        let target = (mem1.base as usize).wrapping_add(guest_va as usize) as *mut c_void;
        let rc = unsafe { mprotect(target, len as usize, prot_to_unix(prot)) };
        if rc != 0 {
            return -4;
        }
        1
    }

    pub fn reset(mem1: &mut Mem1Backing) -> i32 {
        let ranges = std::mem::take(&mut mem1.mapped);
        let mut failed = BTreeMap::new();
        for (va, len) in ranges {
            let target = (mem1.base as usize).wrapping_add(va as usize) as *mut c_void;
            let ptr = unsafe {
                mmap(
                    target,
                    len as usize,
                    PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                    -1,
                    0,
                )
            };
            if ptr == MAP_FAILED || ptr != target {
                failed.insert(va, len);
            }
        }
        if !failed.is_empty() {
            mem1.mapped = failed;
            return -5;
        }
        1
    }

    pub fn discard_anonymous(target: *mut c_void, len: usize) -> i32 {
        let rc = unsafe { madvise(target, len, MADV_DONTNEED) };
        if rc == 0 { 1 } else { -6 }
    }

    pub fn discard_mem0(mem0: &Mem0Backing, lo: u64, len: u64) -> i32 {
        let rc = unsafe {
            fallocate(
                mem0.memfd,
                FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                lo as i64,
                len as i64,
            )
        };
        if rc == 0 { 1 } else { -6 }
    }
}

// ===========================================================================
// Platform backend: Windows (CreateFileMappingW + VirtualAlloc2 + MapViewOfFile3)
// ===========================================================================
#[cfg(target_os = "windows")]
mod os {
    use super::*;
    use std::sync::OnceLock;

    const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;
    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;
    const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;
    const MEM_COMMIT: u32 = 0x0000_1000;
    const MEM_RESERVE: u32 = 0x0000_2000;
    const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
    const MEM_RELEASE: u32 = 0x0000_8000;
    const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
    const MEM_RESET: u32 = 0x0008_0000;

    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const SEC_RESERVE: u32 = 0x0400_0000;

    const WIN_GRANULARITY: u32 = 65536;
    const WIN_PAGE_SIZE: u32 = 4096;

    type VirtualAlloc2Fn = unsafe extern "system" fn(
        process: *mut c_void,
        base_address: *mut c_void,
        size: usize,
        allocation_type: u32,
        page_protection: u32,
        extended_parameters: *mut c_void,
        parameter_count: u32,
    ) -> *mut c_void;

    type MapViewOfFile3Fn = unsafe extern "system" fn(
        file_mapping: *mut c_void,
        process: *mut c_void,
        base_address: *mut c_void,
        offset: u64,
        view_size: usize,
        allocation_type: u32,
        page_protection: u32,
        extended_parameters: *mut c_void,
        parameter_count: u32,
    ) -> *mut c_void;

    type UnmapViewOfFileExFn =
        unsafe extern "system" fn(base_address: *mut c_void, unmap_flags: u32) -> i32;

    type DiscardVirtualMemoryFn =
        unsafe extern "system" fn(virtual_address: *mut c_void, size: usize) -> u32;

    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetModuleHandleA(lp_module_name: *const u8) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *const c_void;
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_attributes: *mut c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
        fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
    }

    struct WinPlaceholderApi {
        virtual_alloc2: VirtualAlloc2Fn,
        map_view_of_file3: MapViewOfFile3Fn,
        unmap_view_of_file_ex: UnmapViewOfFileExFn,
        discard_virtual_memory: Option<DiscardVirtualMemoryFn>,
    }

    fn placeholder_api() -> Option<&'static WinPlaceholderApi> {
        static API: OnceLock<Option<WinPlaceholderApi>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            let kb = GetModuleHandleA(b"kernelbase.dll\0".as_ptr());
            if kb.is_null() {
                return None;
            }
            let va2 = GetProcAddress(kb, b"VirtualAlloc2\0".as_ptr());
            let mv3 = GetProcAddress(kb, b"MapViewOfFile3\0".as_ptr());
            let umx = GetProcAddress(kb, b"UnmapViewOfFileEx\0".as_ptr());
            if va2.is_null() || mv3.is_null() || umx.is_null() {
                return None;
            }
            let dvm = GetProcAddress(kb, b"DiscardVirtualMemory\0".as_ptr());
            let discard_virtual_memory = if dvm.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*const c_void, DiscardVirtualMemoryFn>(dvm))
            };
            Some(WinPlaceholderApi {
                virtual_alloc2: std::mem::transmute::<*const c_void, VirtualAlloc2Fn>(va2),
                map_view_of_file3: std::mem::transmute::<*const c_void, MapViewOfFile3Fn>(mv3),
                unmap_view_of_file_ex: std::mem::transmute::<*const c_void, UnmapViewOfFileExFn>(
                    umx,
                ),
                discard_virtual_memory,
            })
        })
        .as_ref()
    }

    pub fn detect_granularity() -> Result<(u32, u32)> {
        if placeholder_api().is_some() {
            Ok((WIN_GRANULARITY, WIN_PAGE_SIZE))
        } else {
            Ok((0, WIN_PAGE_SIZE))
        }
    }

    fn prot_to_win(prot: u32) -> u32 {
        match prot {
            MMU_PROT_NONE => PAGE_NOACCESS,
            MMU_PROT_R => PAGE_READONLY,
            MMU_PROT_RW => PAGE_READWRITE,
            _ => PAGE_NOACCESS,
        }
    }

    pub struct AllocMem0 {
        controller: Arc<HwMmuController>,
        raw_base: *mut u8,
        total_bytes: usize,
        data_base: *mut u8,
        mapping_handle: *mut c_void,
        len: usize,
        committed: usize,
        capacity: usize,
        page_size: usize,
    }

    unsafe impl Send for AllocMem0 {}
    unsafe impl Sync for AllocMem0 {}

    impl AllocMem0 {
        pub fn new(
            controller: Arc<HwMmuController>,
            minimum: usize,
            capacity: usize,
            pre_guard: usize,
            post_guard: usize,
            page_size: usize,
        ) -> Result<Self> {
            let api = placeholder_api()
                .ok_or_else(|| wasmtime::format_err!("Windows VirtualAlloc2/MapViewOfFile3 unavailable"))?;
            let capacity = align_up(capacity, WIN_GRANULARITY as usize)?;
            let pre_guard = align_up(pre_guard, WIN_GRANULARITY as usize)?;
            let post_guard = align_up(post_guard, WIN_GRANULARITY as usize)?;
            let total_bytes = pre_guard
                .checked_add(capacity)
                .and_then(|v| v.checked_add(post_guard))
                .ok_or_else(|| wasmtime::format_err!("mem0 reservation overflow"))?;

            let proc = unsafe { GetCurrentProcess() };
            let raw = unsafe {
                (api.virtual_alloc2)(
                    proc,
                    std::ptr::null_mut(),
                    total_bytes,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if raw.is_null() {
                bail!(
                    "VirtualAlloc2(mem0, {total_bytes}) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            let raw_base = raw.cast::<u8>();
            let data_base = unsafe { raw_base.add(pre_guard) };
            if pre_guard > 0 || post_guard > 0 {
                let split_ok = unsafe {
                    VirtualFree(
                        data_base.cast(),
                        capacity,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    )
                };
                if split_ok == 0 {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        let _ = VirtualFree(raw, 0, MEM_RELEASE);
                    }
                    bail!("VirtualFree split mem0 placeholder failed: {err}");
                }
            }

            let cap64 = capacity as u64;
            let h_map = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null_mut(),
                    PAGE_READWRITE | SEC_RESERVE,
                    (cap64 >> 32) as u32,
                    cap64 as u32,
                    std::ptr::null(),
                )
            };
            if h_map.is_null() {
                let err = std::io::Error::last_os_error();
                unsafe {
                    let _ = VirtualFree(raw, total_bytes, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS);
                    let _ = VirtualFree(raw, 0, MEM_RELEASE);
                }
                bail!("CreateFileMappingW({capacity}) failed: {err}");
            }

            let view = unsafe {
                (api.map_view_of_file3)(
                    h_map,
                    proc,
                    data_base.cast(),
                    0,
                    capacity,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if view.is_null() || view != data_base.cast() {
                let err = std::io::Error::last_os_error();
                unsafe {
                    let _ = CloseHandle(h_map);
                    let _ = VirtualFree(raw, total_bytes, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS);
                    let _ = VirtualFree(raw, 0, MEM_RELEASE);
                }
                bail!("MapViewOfFile3(mem0) failed: {err}");
            }

            let committed = if minimum > 0 {
                let commit = align_up(minimum, page_size)?;
                let cptr =
                    unsafe { VirtualAlloc(data_base.cast(), commit, MEM_COMMIT, PAGE_READWRITE) };
                if cptr.is_null() {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        let _ = (api.unmap_view_of_file_ex)(
                            data_base.cast(),
                            MEM_PRESERVE_PLACEHOLDER,
                        );
                        let _ = CloseHandle(h_map);
                        let _ =
                            VirtualFree(raw, total_bytes, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS);
                        let _ = VirtualFree(raw, 0, MEM_RELEASE);
                    }
                    bail!("VirtualAlloc(MEM_COMMIT, {commit}) failed: {err}");
                }
                commit
            } else {
                0
            };

            if let Ok(mut inner) = controller.inner.lock() {
                inner.mem0 = Some(Mem0Backing {
                    base: data_base as usize,
                    committed,
                    mapping_handle: h_map as usize,
                });
            }

            Ok(Self {
                controller,
                raw_base,
                total_bytes,
                data_base,
                mapping_handle: h_map,
                len: minimum,
                committed,
                capacity,
                page_size,
            })
        }
    }

    impl Drop for AllocMem0 {
        fn drop(&mut self) {
            if let Ok(mut inner) = self.controller.inner.lock() {
                inner.mem0 = None;
            }
            unsafe {
                if let Some(api) = placeholder_api() {
                    let _ = (api.unmap_view_of_file_ex)(
                        self.data_base.cast(),
                        MEM_PRESERVE_PLACEHOLDER,
                    );
                }
                let _ = CloseHandle(self.mapping_handle);
                let _ = VirtualFree(
                    self.raw_base.cast(),
                    self.total_bytes,
                    MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
                );
                let _ = VirtualFree(self.raw_base.cast(), 0, MEM_RELEASE);
            }
        }
    }

    unsafe impl LinearMemory for AllocMem0 {
        fn byte_size(&self) -> usize {
            self.len
        }
        fn byte_capacity(&self) -> usize {
            self.capacity
        }
        fn as_ptr(&self) -> *mut u8 {
            self.data_base
        }
        fn grow_to(&mut self, new_size: usize) -> Result<()> {
            if new_size <= self.len {
                self.len = new_size;
                return Ok(());
            }
            if new_size > self.capacity {
                bail!(
                    "mem0 grow_to({new_size}) exceeds capacity {}",
                    self.capacity
                );
            }
            let new_committed = align_up(new_size, self.page_size)?;
            if new_committed > self.committed {
                let delta = new_committed - self.committed;
                let ptr = unsafe {
                    VirtualAlloc(
                        self.data_base.add(self.committed).cast(),
                        delta,
                        MEM_COMMIT,
                        PAGE_READWRITE,
                    )
                };
                if ptr.is_null() {
                    bail!(
                        "VirtualAlloc grow mem0 (+{delta} bytes) failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
                self.committed = new_committed;
                if let Ok(mut inner) = self.controller.inner.lock() {
                    if let Some(m0) = inner.mem0.as_mut() {
                        m0.committed = new_committed;
                    }
                }
            }
            self.len = new_size;
            Ok(())
        }
    }

    pub struct GuestVaAperture {
        controller: Arc<HwMmuController>,
        raw_base: *mut u8,
        total_bytes: usize,
        data_base: *mut u8,
        capacity: usize,
    }

    unsafe impl Send for GuestVaAperture {}
    unsafe impl Sync for GuestVaAperture {}

    impl GuestVaAperture {
        pub fn new(
            controller: Arc<HwMmuController>,
            capacity: usize,
            pre_guard: usize,
            post_guard: usize,
        ) -> Result<Self> {
            let api = placeholder_api()
                .ok_or_else(|| wasmtime::format_err!("Windows VirtualAlloc2 unavailable"))?;
            let capacity = align_up(capacity, WIN_GRANULARITY as usize)?;
            let pre_guard = align_up(pre_guard, WIN_GRANULARITY as usize)?;
            let post_guard = align_up(post_guard, WIN_GRANULARITY as usize)?;
            let total_bytes = pre_guard
                .checked_add(capacity)
                .and_then(|v| v.checked_add(post_guard))
                .ok_or_else(|| wasmtime::format_err!("mem1 reservation overflow"))?;

            let proc = unsafe { GetCurrentProcess() };
            let raw = unsafe {
                (api.virtual_alloc2)(
                    proc,
                    std::ptr::null_mut(),
                    total_bytes,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if raw.is_null() {
                bail!(
                    "VirtualAlloc2(mem1, {total_bytes}) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            let raw_base = raw.cast::<u8>();
            let data_base = unsafe { raw_base.add(pre_guard) };
            if pre_guard > 0 || post_guard > 0 {
                let split_ok = unsafe {
                    VirtualFree(
                        data_base.cast(),
                        APERTURE_BYTES,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    )
                };
                if split_ok == 0 {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        let _ = VirtualFree(raw, 0, MEM_RELEASE);
                    }
                    bail!("VirtualFree split mem1 aperture placeholder failed: {err}");
                }
            }

            if let Ok(mut inner) = controller.inner.lock() {
                let mut placeholders = BTreeMap::new();
                placeholders.insert(0, APERTURE_BYTES as u64);
                inner.mem1 = Some(Mem1Backing {
                    base: data_base as usize,
                    size: APERTURE_BYTES,
                    mapped: BTreeMap::new(),
                    sub_pages: BTreeMap::new(),
                    mixed_host_pages: 0,
                    mixed_epoch: 0,
                    applied_prot: BTreeMap::new(),
                    placeholders,
                });
            }

            Ok(Self {
                controller,
                raw_base,
                total_bytes,
                data_base,
                capacity,
            })
        }
    }

    impl Drop for GuestVaAperture {
        fn drop(&mut self) {
            if let Ok(mut inner) = self.controller.inner.lock() {
                if let Some(mut m1) = inner.mem1.take() {
                    let _ = reset(&mut m1);
                }
            }
            unsafe {
                let _ = VirtualFree(
                    self.raw_base.cast(),
                    self.total_bytes,
                    MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
                );
                let _ = VirtualFree(self.raw_base.cast(), 0, MEM_RELEASE);
            }
        }
    }

    unsafe impl LinearMemory for GuestVaAperture {
        fn byte_size(&self) -> usize {
            APERTURE_BYTES
        }
        fn byte_capacity(&self) -> usize {
            self.capacity
        }
        fn as_ptr(&self) -> *mut u8 {
            self.data_base
        }
        fn grow_to(&mut self, new_size: usize) -> Result<()> {
            if new_size == APERTURE_BYTES {
                Ok(())
            } else {
                bail!("guest VA aperture has fixed 4 GiB size")
            }
        }
    }

    pub struct GenericMmapMemory {
        raw_base: *mut u8,
        data_base: *mut u8,
        len: usize,
        committed: usize,
        capacity: usize,
        page_size: usize,
    }

    unsafe impl Send for GenericMmapMemory {}
    unsafe impl Sync for GenericMmapMemory {}

    impl GenericMmapMemory {
        pub fn new(
            minimum: usize,
            capacity: usize,
            pre_guard: usize,
            post_guard: usize,
            page_size: usize,
        ) -> Result<Self> {
            let total_bytes = pre_guard
                .checked_add(capacity)
                .and_then(|v| v.checked_add(post_guard))
                .ok_or_else(|| wasmtime::format_err!("generic memory reservation overflow"))?;
            let raw = unsafe {
                VirtualAlloc(
                    std::ptr::null_mut(),
                    total_bytes,
                    MEM_RESERVE,
                    PAGE_NOACCESS,
                )
            };
            if raw.is_null() {
                bail!(
                    "VirtualAlloc(MEM_RESERVE, {total_bytes}) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            let raw_base = raw.cast::<u8>();
            let data_base = unsafe { raw_base.add(pre_guard) };
            let committed = if minimum > 0 {
                let commit = align_up(minimum, page_size)?;
                let ptr =
                    unsafe { VirtualAlloc(data_base.cast(), commit, MEM_COMMIT, PAGE_READWRITE) };
                if ptr.is_null() {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        let _ = VirtualFree(raw, 0, MEM_RELEASE);
                    }
                    bail!("VirtualAlloc(MEM_COMMIT, {commit}) failed: {err}");
                }
                commit
            } else {
                0
            };
            Ok(Self {
                raw_base,
                data_base,
                len: minimum,
                committed,
                capacity,
                page_size,
            })
        }
    }

    impl Drop for GenericMmapMemory {
        fn drop(&mut self) {
            unsafe {
                let _ = VirtualFree(self.raw_base.cast(), 0, MEM_RELEASE);
            }
        }
    }

    unsafe impl LinearMemory for GenericMmapMemory {
        fn byte_size(&self) -> usize {
            self.len
        }
        fn byte_capacity(&self) -> usize {
            self.capacity
        }
        fn as_ptr(&self) -> *mut u8 {
            self.data_base
        }
        fn grow_to(&mut self, new_size: usize) -> Result<()> {
            if new_size <= self.len {
                self.len = new_size;
                return Ok(());
            }
            if new_size > self.capacity {
                bail!(
                    "generic memory grow_to({new_size}) exceeds capacity {}",
                    self.capacity
                );
            }
            let new_committed = align_up(new_size, self.page_size)?;
            if new_committed > self.committed {
                let delta = new_committed - self.committed;
                let ptr = unsafe {
                    VirtualAlloc(
                        self.data_base.add(self.committed).cast(),
                        delta,
                        MEM_COMMIT,
                        PAGE_READWRITE,
                    )
                };
                if ptr.is_null() {
                    bail!(
                        "VirtualAlloc grow generic memory (+{delta} bytes) failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
                self.committed = new_committed;
            }
            self.len = new_size;
            Ok(())
        }
    }

    fn ensure_64k_placeholder(mem1: &mut Mem1Backing, slot_va: u64) -> i32 {
        let gran = WIN_GRANULARITY as u64;
        let split = match plan_placeholder_split(&mem1.placeholders, slot_va, gran) {
            Ok(Some(s)) => s,
            Ok(None) => return 1,
            Err(()) => return -2,
        };
        let target = (mem1.base as usize).wrapping_add(slot_va as usize) as *mut c_void;
        let ok = unsafe {
            VirtualFree(
                target,
                WIN_GRANULARITY as usize,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
        };
        if ok == 0 {
            return -2;
        }
        commit_placeholder_split(&mut mem1.placeholders, split.0, split.1, slot_va, gran);
        1
    }

    pub fn alias_map(
        mem0: &Mem0Backing,
        mem1: &mut Mem1Backing,
        guest_va: u64,
        mem0_off: u64,
        len: u64,
        prot: u32,
    ) -> i32 {
        let Some(api) = placeholder_api() else {
            return -1;
        };
        let gran = WIN_GRANULARITY as u64;
        let proc = unsafe { GetCurrentProcess() };
        let mut mapped_this_call: Vec<u64> = Vec::new();
        let mut off = 0u64;
        while off < len {
            let slot_va = guest_va + off;
            let slot_m0 = mem0_off + off;
            let target = (mem1.base as usize).wrapping_add(slot_va as usize) as *mut c_void;

            // If this 64 KiB slot is already mapped, unmap it back to its exact 64 KiB placeholder.
            if mem1.mapped.contains_key(&slot_va) {
                if unsafe { (api.unmap_view_of_file_ex)(target, MEM_PRESERVE_PLACEHOLDER) } == 0 {
                    return -2;
                }
                mem1.mapped.remove(&slot_va);
            } else if ensure_64k_placeholder(mem1, slot_va) != 1 {
                for prev_va in mapped_this_call {
                    let prev_target =
                        (mem1.base as usize).wrapping_add(prev_va as usize) as *mut c_void;
                    let _ =
                        unsafe { (api.unmap_view_of_file_ex)(prev_target, MEM_PRESERVE_PLACEHOLDER) };
                    mem1.mapped.remove(&prev_va);
                }
                return -2;
            }

            // Always map with `PAGE_READWRITE` AllocationProtect so later `VirtualProtect`
            // can freely upgrade `R -> RW` or downgrade `RW -> R/NONE`.
            let view = unsafe {
                (api.map_view_of_file3)(
                    mem0.mapping_handle as *mut c_void,
                    proc,
                    target,
                    slot_m0,
                    WIN_GRANULARITY as usize,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if view.is_null() || view != target {
                for prev_va in mapped_this_call {
                    let prev_target =
                        (mem1.base as usize).wrapping_add(prev_va as usize) as *mut c_void;
                    let _ =
                        unsafe { (api.unmap_view_of_file_ex)(prev_target, MEM_PRESERVE_PLACEHOLDER) };
                    mem1.mapped.remove(&prev_va);
                }
                return -1;
            }
            if prot == MMU_PROT_R {
                let mut old: u32 = 0;
                if unsafe { VirtualProtect(target, WIN_GRANULARITY as usize, PAGE_READONLY, &mut old) }
                    == 0
                {
                    let _ = unsafe { (api.unmap_view_of_file_ex)(target, MEM_PRESERVE_PLACEHOLDER) };
                    for prev_va in mapped_this_call {
                        let prev_target =
                            (mem1.base as usize).wrapping_add(prev_va as usize) as *mut c_void;
                        let _ = unsafe {
                            (api.unmap_view_of_file_ex)(prev_target, MEM_PRESERVE_PLACEHOLDER)
                        };
                        mem1.mapped.remove(&prev_va);
                    }
                    return -4;
                }
            }
            mem1.mapped.insert(slot_va, gran);
            mapped_this_call.push(slot_va);
            off += gran;
        }
        1
    }

    pub fn unmap(mem1: &mut Mem1Backing, guest_va: u64, len: u64) -> i32 {
        let Some(api) = placeholder_api() else {
            return -1;
        };
        let gran = WIN_GRANULARITY as u64;
        let mut off = 0u64;
        while off < len {
            let slot_va = guest_va + off;
            if mem1.mapped.contains_key(&slot_va) {
                let target = (mem1.base as usize).wrapping_add(slot_va as usize) as *mut c_void;
                if unsafe { (api.unmap_view_of_file_ex)(target, MEM_PRESERVE_PLACEHOLDER) } == 0 {
                    return -3;
                }
                mem1.mapped.remove(&slot_va);
            }
            off += gran;
        }
        1
    }

    pub fn protect(mem1: &mut Mem1Backing, guest_va: u64, len: u64, prot: u32) -> i32 {
        let gran = WIN_GRANULARITY as u64;
        let win_prot = prot_to_win(prot);
        let end = guest_va + len;
        let mut cur = guest_va;
        while cur < end {
            // Never cross a 64 KiB `MapViewOfFile3` AllocationBase boundary in one VirtualProtect.
            let gran_end = (cur & !(gran - 1)) + gran;
            let chunk = end.min(gran_end) - cur;
            let target = (mem1.base as usize).wrapping_add(cur as usize) as *mut c_void;
            let mut old: u32 = 0;
            let ok = unsafe { VirtualProtect(target, chunk as usize, win_prot, &mut old) };
            if ok == 0 {
                return -4;
            }
            cur += chunk;
        }
        1
    }

    pub fn reset(mem1: &mut Mem1Backing) -> i32 {
        let Some(api) = placeholder_api() else {
            return -1;
        };
        let views = std::mem::take(&mut mem1.mapped);
        let mut failed = BTreeMap::new();
        for (va, len) in views {
            let target = (mem1.base as usize).wrapping_add(va as usize) as *mut c_void;
            if unsafe { (api.unmap_view_of_file_ex)(target, MEM_PRESERVE_PLACEHOLDER) } == 0 {
                failed.insert(va, len);
            }
        }
        if !failed.is_empty() {
            mem1.mapped = failed;
            return -5;
        }
        1
    }

    pub fn discard_anonymous(target: *mut c_void, len: usize) -> i32 {
        if let Some(dvm) = placeholder_api().and_then(|a| a.discard_virtual_memory) {
            if unsafe { dvm(target, len) } == 0 {
                return 1;
            }
        }
        let ptr = unsafe { VirtualAlloc(target, len, MEM_RESET, PAGE_READWRITE) };
        if !ptr.is_null() { 1 } else { -6 }
    }

    pub fn discard_mem0(_mem0: &Mem0Backing, _lo: u64, _len: u64) -> i32 {
        // `AllocMem0` on Windows is backed by a `MapViewOfFile3` section view (`MEM_MAPPED`);
        // both `DiscardVirtualMemory` and `VirtualAlloc(MEM_RESET)` reject `MEM_MAPPED` with
        // `ERROR_INVALID_PARAMETER`, so treat reclamation as a safe advisory no-op.
        1
    }
}

// ===========================================================================
// Fallback for other unsupported OS targets
// ===========================================================================
#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
mod os {
    use super::*;

    pub fn detect_granularity() -> Result<(u32, u32)> {
        Ok((0, 4096))
    }

    pub struct AllocMem0;
    impl AllocMem0 {
        pub fn new(
            _: Arc<HwMmuController>,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) -> Result<Self> {
            bail!("hw_mmu not supported on this OS")
        }
    }
    unsafe impl LinearMemory for AllocMem0 {
        fn byte_size(&self) -> usize {
            0
        }
        fn byte_capacity(&self) -> usize {
            0
        }
        fn as_ptr(&self) -> *mut u8 {
            std::ptr::null_mut()
        }
        fn grow_to(&mut self, _: usize) -> Result<()> {
            bail!("hw_mmu not supported on this OS")
        }
    }

    pub struct GuestVaAperture;
    impl GuestVaAperture {
        pub fn new(_: Arc<HwMmuController>, _: usize, _: usize, _: usize) -> Result<Self> {
            bail!("hw_mmu not supported on this OS")
        }
    }
    unsafe impl LinearMemory for GuestVaAperture {
        fn byte_size(&self) -> usize {
            0
        }
        fn byte_capacity(&self) -> usize {
            0
        }
        fn as_ptr(&self) -> *mut u8 {
            std::ptr::null_mut()
        }
        fn grow_to(&mut self, _: usize) -> Result<()> {
            bail!("hw_mmu not supported on this OS")
        }
    }

    pub struct GenericMmapMemory;
    impl GenericMmapMemory {
        pub fn new(_: usize, _: usize, _: usize, _: usize, _: usize) -> Result<Self> {
            bail!("hw_mmu not supported on this OS")
        }
    }
    unsafe impl LinearMemory for GenericMmapMemory {
        fn byte_size(&self) -> usize {
            0
        }
        fn byte_capacity(&self) -> usize {
            0
        }
        fn as_ptr(&self) -> *mut u8 {
            std::ptr::null_mut()
        }
        fn grow_to(&mut self, _: usize) -> Result<()> {
            bail!("hw_mmu not supported on this OS")
        }
    }

    pub fn alias_map(_: &Mem0Backing, _: &mut Mem1Backing, _: u64, _: u64, _: u64, _: u32) -> i32 {
        -1
    }
    pub fn unmap(_: &mut Mem1Backing, _: u64, _: u64) -> i32 {
        -1
    }
    pub fn protect(_: &mut Mem1Backing, _: u64, _: u64, _: u32) -> i32 {
        -1
    }
    pub fn reset(_: &mut Mem1Backing) -> i32 {
        -1
    }
    pub fn discard_anonymous(_: *mut c_void, _: usize) -> i32 {
        0
    }
    pub fn discard_mem0(_: &Mem0Backing, _: u64, _: u64) -> i32 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmtime::{
        Config, Engine, Extern, Instance, Memory, MemoryType, Module, Store, StoreLimitsBuilder,
        Strategy,
    };

    /// Build a minimal multi-memory Wasm module importing:
    /// - `("env", "memory")` (`memory 0`, min=1)
    /// - `("env", "guest_va")` (`memory 1`, min=65536, max=65536)
    /// and exporting:
    /// - `r0(addr: i32) -> i64` (`i64.load` on mem 0)
    /// - `w0(addr: i32, val: i64)` (`i64.store` on mem 0)
    /// - `r1(addr: i32) -> i64` (`i64.load` on mem 1)
    /// - `w1(addr: i32, val: i64)` (`i64.store` on mem 1)
    fn build_alias_test_wasm() -> Vec<u8> {
        fn uleb(out: &mut Vec<u8>, mut v: u32) {
            loop {
                let mut b = (v & 0x7f) as u8;
                v >>= 7;
                if v != 0 {
                    b |= 0x80;
                }
                out.push(b);
                if v == 0 {
                    break;
                }
            }
        }
        fn section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
            out.push(id);
            uleb(out, payload.len() as u32);
            out.extend_from_slice(payload);
        }

        let mut wasm = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

        // Type section: type 0 = (i32) -> i64, type 1 = (i32, i64) -> ()
        section(
            &mut wasm,
            1,
            &[
                0x02, // 2 types
                0x60, 0x01, 0x7f, 0x01, 0x7e, // (i32) -> i64
                0x60, 0x02, 0x7f, 0x7e, 0x00, // (i32, i64) -> ()
            ],
        );

        // Import section: ("env", "memory") mem min=1, ("env", "guest_va") mem min=65536 max=65536
        let mut imp = vec![0x02];
        // import 0
        imp.push(3);
        imp.extend_from_slice(b"env");
        imp.push(6);
        imp.extend_from_slice(b"memory");
        imp.extend_from_slice(&[0x02, 0x00, 0x01]);
        // import 1
        imp.push(3);
        imp.extend_from_slice(b"env");
        imp.push(8);
        imp.extend_from_slice(b"guest_va");
        imp.extend_from_slice(&[0x02, 0x01]); // memory with max
        uleb(&mut imp, APERTURE_PAGES);
        uleb(&mut imp, APERTURE_PAGES);
        section(&mut wasm, 2, &imp);

        // Function section: 4 funcs [0, 1, 0, 1]
        section(&mut wasm, 3, &[0x04, 0x00, 0x01, 0x00, 0x01]);

        // Export section: r0=0, w0=1, r1=2, w1=3
        let mut exp = vec![0x04];
        for (idx, name) in ["r0", "w0", "r1", "w1"].iter().enumerate() {
            exp.push(name.len() as u8);
            exp.extend_from_slice(name.as_bytes());
            exp.push(0x00);
            exp.push(idx as u8);
        }
        section(&mut wasm, 7, &exp);

        // Code section
        let bodies: [&[u8]; 4] = [
            // r0: local.get 0; i64.load align=3 offset=0; end
            &[0x00, 0x20, 0x00, 0x29, 0x03, 0x00, 0x0b],
            // w0: local.get 0; local.get 1; i64.store align=3 offset=0; end
            &[0x00, 0x20, 0x00, 0x20, 0x01, 0x37, 0x03, 0x00, 0x0b],
            // r1: local.get 0; i64.load align=3|0x40 memidx=1 offset=0; end
            &[0x00, 0x20, 0x00, 0x29, 0x43, 0x01, 0x00, 0x0b],
            // w1: local.get 0; local.get 1; i64.store align=3|0x40 memidx=1 offset=0; end
            &[0x00, 0x20, 0x00, 0x20, 0x01, 0x37, 0x43, 0x01, 0x00, 0x0b],
        ];
        let mut code = vec![bodies.len() as u8];
        for b in bodies {
            uleb(&mut code, b.len() as u32);
            code.extend_from_slice(b);
        }
        section(&mut wasm, 10, &code);
        wasm
    }

    #[test]
    fn coalesced_interval_tracking() {
        let mut m = BTreeMap::new();
        insert_coalesced_range(&mut m, 0x10000, 0x4000);
        insert_coalesced_range(&mut m, 0x14000, 0x4000);
        assert_eq!(m.len(), 1);
        assert_eq!(m.get(&0x10000), Some(&0x8000));

        // Merge with gap then fill gap
        insert_coalesced_range(&mut m, 0x20000, 0x4000);
        assert_eq!(m.len(), 2);
        insert_coalesced_range(&mut m, 0x18000, 0x8000);
        assert_eq!(m.len(), 1);
        assert_eq!(m.get(&0x10000), Some(&0x14000));

        // Punch a hole in the middle
        remove_range(&mut m, 0x14000, 0x4000);
        assert_eq!(m.len(), 2);
        assert_eq!(m.get(&0x10000), Some(&0x4000));
        assert_eq!(m.get(&0x18000), Some(&0xc000));

        // Remove spanning both pieces
        remove_range(&mut m, 0x10000, 0x14000);
        assert!(m.is_empty());
    }

    #[test]
    fn windows_placeholder_granule_splitting() {
        let gran = 65536u64;
        let mut ph = BTreeMap::new();
        ph.insert(0, APERTURE_BYTES as u64);

        // Split middle granule -> 3 pieces
        let s1 = plan_placeholder_split(&ph, 0x1000_0000, gran).unwrap().unwrap();
        commit_placeholder_split(&mut ph, s1.0, s1.1, 0x1000_0000, gran);
        assert_eq!(ph.len(), 3);
        assert_eq!(ph.get(&0x1000_0000), Some(&gran));
        // Second time at same slot -> already exact (None, zero VirtualFree calls)
        assert_eq!(plan_placeholder_split(&ph, 0x1000_0000, gran), Ok(None));

        // Split adjacent next granule (head of right remainder)
        let s2 = plan_placeholder_split(&ph, 0x1001_0000, gran).unwrap().unwrap();
        commit_placeholder_split(&mut ph, s2.0, s2.1, 0x1001_0000, gran);
        assert_eq!(ph.get(&0x1001_0000), Some(&gran));
        assert_eq!(plan_placeholder_split(&ph, 0x1001_0000, gran), Ok(None));

        // Split VA 0 (start edge) and last granule (end edge)
        let s0 = plan_placeholder_split(&ph, 0, gran).unwrap().unwrap();
        commit_placeholder_split(&mut ph, s0.0, s0.1, 0, gran);
        let last = (APERTURE_BYTES as u64) - gran;
        let sl = plan_placeholder_split(&ph, last, gran).unwrap().unwrap();
        commit_placeholder_split(&mut ph, sl.0, sl.1, last, gran);

        // Verify total coverage remains exactly 4 GiB with zero gaps or overlaps.
        let mut cursor = 0u64;
        for (&start, &len) in &ph {
            assert_eq!(start, cursor);
            assert!(len > 0);
            cursor += len;
        }
        assert_eq!(cursor, APERTURE_BYTES as u64);
    }

    #[test]
    fn hw_mmu_zero_copy_alias_protect_unmap_reset() {
        let ctrl = Arc::new(HwMmuController::new().expect("HwMmuController::new"));
        let gran = ctrl.granularity() as u64;
        assert!(gran > 0 && gran.is_power_of_two(), "unexpected granularity {gran}");

        let mut cfg = Config::new();
        cfg.strategy(Strategy::Cranelift);
        cfg.wasm_multi_memory(true);
        cfg.guard_before_linear_memory(true);
        cfg.with_host_memory(Arc::new(HwMmuMemoryCreator::new(Arc::clone(&ctrl), true)));
        let engine = Engine::new(&cfg).expect("Engine::new");

        let limits = StoreLimitsBuilder::new()
            .memory_size(usize::MAX)
            .memories(usize::MAX)
            .build();
        let mut store = Store::new(&engine, limits);
        store.limiter(|l| l);

        // Create memory 0 (2 Wasm pages = 128 KiB initially)
        ctrl.arm_mem0();
        let mem0 = Memory::new(&mut store, MemoryType::new(2, Some(1024)).expect("mem0 ty"))
            .expect("mem0");

        // Create memory 1 (4 GiB PROT_NONE aperture, 0 physical RAM)
        ctrl.arm_mem1();
        let mem1 = Memory::new(
            &mut store,
            MemoryType::new(APERTURE_PAGES, Some(APERTURE_PAGES)).expect("mem1 ty"),
        )
        .expect("mem1");

        assert!(ctrl.is_ready());
        assert_eq!(ctrl.handle_op(MMU_OP_GRANULARITY, 0, 0, 0), gran as i32);

        let wasm = build_alias_test_wasm();
        let module = Module::new(&engine, &wasm).expect("compile multi-memory module");
        let inst = Instance::new(
            &mut store,
            &module,
            &[Extern::Memory(mem0), Extern::Memory(mem1)],
        )
        .expect("instantiate multi-memory module");

        let r0 = inst.get_typed_func::<i32, i64>(&mut store, "r0").unwrap();
        let w0 = inst.get_typed_func::<(i32, i64), ()>(&mut store, "w0").unwrap();
        let r1 = inst.get_typed_func::<i32, i64>(&mut store, "r1").unwrap();
        let w1 = inst.get_typed_func::<(i32, i64), ()>(&mut store, "w1").unwrap();

        let va = 0x1000_0000u64; // 256 MiB inside 4 GiB aperture
        let m0_off = gran; // 1 granule into mem0

        // Unmapped VA must trap cleanly via hardware PROT_NONE -> Wasmtime trap handler,
        // and `protect()` on an unmapped VA MUST return 0 without creating untracked RW RAM!
        assert!(r1.call(&mut store, va as i32).is_err(), "unmapped mem1 read must trap");
        assert_eq!(ctrl.protect(va, gran, MMU_PROT_RW), 0);
        assert!(
            r1.call(&mut store, va as i32).is_err(),
            "rejected protect() on unmapped VA must keep PROT_NONE"
        );

        // Non-aligned & out-of-range rejections must return 0.
        assert_eq!(ctrl.alias_map(va + 4096.min(gran - 1), m0_off, gran, MMU_PROT_RW), 0);
        assert_eq!(ctrl.alias_map(va, m0_off + 1, gran, MMU_PROT_RW), 0);
        assert_eq!(ctrl.alias_map(va, m0_off, gran / 2, MMU_PROT_RW), 0);
        assert_eq!(ctrl.alias_map(va, m0_off, 0, MMU_PROT_RW), 0);
        assert_eq!(ctrl.alias_map(va, m0_off, gran, 0), 0); // prot=0 invalid for MAP
        assert_eq!(ctrl.alias_map(va, m0_off, gran, 3), 0); // prot=3 invalid
        assert_eq!(ctrl.alias_map(va, 512 * 1024, gran, MMU_PROT_RW), 0); // past mem0.committed (128 KiB)
        assert_eq!(ctrl.alias_map(APERTURE_BYTES as u64, m0_off, gran, MMU_PROT_RW), 0);
        assert_eq!(ctrl.unmap(va + 1, gran), 0);
        assert_eq!(ctrl.protect(va + 1, gran, MMU_PROT_R), 0);

        // Map RW via kw_host_jit_mmu op=1 and test zero-copy bidirectional aliasing!
        let c_rw = (gran << 8) | (MMU_PROT_RW as u64);
        assert_eq!(ctrl.handle_op(MMU_OP_MAP, va, m0_off, c_rw), 1);
        assert_eq!(ctrl.mapped_range_count(), 1);

        // First write via mem1 on a fresh zero-fill page must be visible in mem0!
        w1.call(&mut store, (va as i32 + 16, 0x1122_3344_5566_7788u64 as i64))
            .expect("w1 on RW alias");
        assert_eq!(
            r0.call(&mut store, (m0_off + 16) as i32).unwrap(),
            0x1122_3344_5566_7788u64 as i64
        );

        // Write via mem0 must be immediately visible in mem1!
        w0.call(&mut store, ((m0_off + 24) as i32, -0x0fed_cba9_8765_4321i64))
            .expect("w0 on mem0");
        assert_eq!(
            r1.call(&mut store, (va + 24) as i32).unwrap(),
            -0x0fed_cba9_8765_4321i64
        );

        // Grow mem0 and alias a page in the newly-grown region!
        mem0.grow(&mut store, 4).expect("mem0.grow");
        let grown_off = 2 * 65536u64; // 128 KiB (page 2, newly grown)
        let va2 = 0x2000_0000u64;
        assert_eq!(ctrl.handle_op(MMU_OP_MAP, va2, grown_off, c_rw), 1);
        w0.call(&mut store, (grown_off as i32, 0x0bad_c0de)).unwrap();
        assert_eq!(r1.call(&mut store, va2 as i32).unwrap(), 0x0bad_c0de);

        // Downgrade va to R-only via op=3 (PROTECT): reads succeed, writes trap, mem0 stays RW!
        assert_eq!(ctrl.handle_op(MMU_OP_PROTECT, va, gran, MMU_PROT_R as u64), 1);
        assert_eq!(
            r1.call(&mut store, (va + 16) as i32).unwrap(),
            0x1122_3344_5566_7788u64 as i64
        );
        assert!(
            w1.call(&mut store, (va as i32 + 16, 0)).is_err(),
            "write to R-only alias must trap"
        );
        // mem0 must still be writable!
        w0.call(&mut store, ((m0_off + 16) as i32, 0x4242)).unwrap();
        assert_eq!(r1.call(&mut store, (va + 16) as i32).unwrap(), 0x4242);

        // Downgrade va to NONE via PROTECT: read traps!
        assert_eq!(ctrl.handle_op(MMU_OP_PROTECT, va, gran, MMU_PROT_NONE as u64), 1);
        assert!(
            r1.call(&mut store, (va + 16) as i32).is_err(),
            "read on PROT_NONE alias must trap"
        );

        // Upgrade back to RW via PROTECT: write succeeds again!
        assert_eq!(ctrl.handle_op(MMU_OP_PROTECT, va, gran, MMU_PROT_RW as u64), 1);
        w1.call(&mut store, (va as i32 + 16, 0x9999)).unwrap();
        assert_eq!(r0.call(&mut store, (m0_off + 16) as i32).unwrap(), 0x9999);

        // Overwrite va directly with a different mem0 offset (without explicit unmap):
        // mem1[va] must now alias mem0[grown_off] zero-copy!
        assert_eq!(ctrl.handle_op(MMU_OP_MAP, va, grown_off, c_rw), 1);
        assert_eq!(r1.call(&mut store, va as i32).unwrap(), 0x0bad_c0de);
        w1.call(&mut store, (va as i32, 0x55aa_55aa)).unwrap();
        assert_eq!(r0.call(&mut store, grown_off as i32).unwrap(), 0x55aa_55aa);
        // Original m0_off must still hold 0x9999 untouched!
        assert_eq!(r0.call(&mut store, (m0_off + 16) as i32).unwrap(), 0x9999);

        // Unmap va via op=2 (UNMAP): restores PROT_NONE, read traps, mem0 data preserved!
        assert_eq!(ctrl.handle_op(MMU_OP_UNMAP, va, gran, 0), 1);
        assert!(
            r1.call(&mut store, (va + 16) as i32).is_err(),
            "read after unmap must trap"
        );
        assert_eq!(r0.call(&mut store, (m0_off + 16) as i32).unwrap(), 0x9999);

        // Multi-granule map (2 * gran) + partial unmap of second granule.
        let va3 = 0x2800_0000u64;
        let c_2g_rw = ((2 * gran) << 8) | (MMU_PROT_RW as u64);
        assert_eq!(ctrl.handle_op(MMU_OP_MAP, va3, 0, c_2g_rw), 1);
        w1.call(&mut store, (va3 as i32, 0x1111)).unwrap();
        w1.call(&mut store, ((va3 + gran) as i32, 0x2222)).unwrap();
        assert_eq!(r0.call(&mut store, 0).unwrap(), 0x1111);
        assert_eq!(r0.call(&mut store, gran as i32).unwrap(), 0x2222);
        assert_eq!(ctrl.handle_op(MMU_OP_UNMAP, va3 + gran, gran, 0), 1);
        assert_eq!(r1.call(&mut store, va3 as i32).unwrap(), 0x1111);
        assert!(r1.call(&mut store, (va3 + gran) as i32).is_err());

        // Reset via op=4 (RESET): unmaps all remaining ranges cleanly in O(mapped)!
        assert!(ctrl.mapped_range_count() >= 1);
        assert_eq!(ctrl.handle_op(MMU_OP_RESET, 0, 0, 0), 1);
        assert_eq!(ctrl.mapped_range_count(), 0);
        assert!(
            r1.call(&mut store, va2 as i32).is_err(),
            "read after reset must trap"
        );
        assert!(
            r1.call(&mut store, va3 as i32).is_err(),
            "read va3 after reset must trap"
        );
        assert_eq!(r0.call(&mut store, grown_off as i32).unwrap(), 0x55aa_55aa);
    }

    #[test]
    fn hw_mmu_aot_precompile_and_deserialize() {
        // Precompile on a plain Engine (no MemoryCreator, matching `precompile` / `--winch-to-aot`),
        // then deserialize & execute on an Engine with `HwMmuMemoryCreator`!
        let mut pre_cfg = Config::new();
        pre_cfg.strategy(Strategy::Cranelift);
        pre_cfg.wasm_multi_memory(true);
        pre_cfg.guard_before_linear_memory(true);
        let pre_engine = Engine::new(&pre_cfg).expect("precompile Engine");
        let wasm = build_alias_test_wasm();
        let cwasm = pre_engine
            .precompile_module(&wasm)
            .expect("precompile multi-memory module");

        let ctrl = Arc::new(HwMmuController::new().expect("HwMmuController::new"));
        let gran = ctrl.granularity() as u64;
        let mut run_cfg = Config::new();
        run_cfg.strategy(Strategy::Cranelift);
        run_cfg.wasm_multi_memory(true);
        run_cfg.guard_before_linear_memory(true);
        run_cfg.with_host_memory(Arc::new(HwMmuMemoryCreator::new(Arc::clone(&ctrl), true)));
        let run_engine = Engine::new(&run_cfg).expect("run Engine");

        // SAFETY: `cwasm` was just produced by `pre_engine.precompile_module` with matching tunables.
        let module = unsafe { Module::deserialize(&run_engine, &cwasm) }
            .expect("deserialize multi-memory .cwasm with HwMmuMemoryCreator");

        let limits = StoreLimitsBuilder::new()
            .memory_size(usize::MAX)
            .memories(usize::MAX)
            .build();
        let mut store = Store::new(&run_engine, limits);
        store.limiter(|l| l);

        ctrl.arm_mem0();
        let mem0 = Memory::new(&mut store, MemoryType::new(2, Some(1024)).unwrap()).unwrap();
        ctrl.arm_mem1();
        let mem1 = Memory::new(
            &mut store,
            MemoryType::new(APERTURE_PAGES, Some(APERTURE_PAGES)).unwrap(),
        )
        .unwrap();

        let inst = Instance::new(
            &mut store,
            &module,
            &[Extern::Memory(mem0), Extern::Memory(mem1)],
        )
        .expect("instantiate deserialized multi-memory .cwasm");
        let w1 = inst.get_typed_func::<(i32, i64), ()>(&mut store, "w1").unwrap();
        let r0 = inst.get_typed_func::<i32, i64>(&mut store, "r0").unwrap();

        let va = 0x4000_0000u64;
        assert_eq!(ctrl.alias_map(va, 0, gran, MMU_PROT_RW), 1);
        w1.call(&mut store, (va as i32 + 32, 0x0123_4567_89ab_cdef)).unwrap();
        assert_eq!(r0.call(&mut store, 32).unwrap(), 0x0123_4567_89ab_cdef);
        assert_eq!(ctrl.reset(), 1);
    }

    #[test]
    fn probed_caps_multi_memory_and_cap_hw_mmu() {
        use crate::caps::{CAP_HW_MMU, ProbedCaps};
        use crate::engine::{CompilerKind, EngineTuning, InliningArg, OptLevelArg, RegallocArg, build_engine};

        let tuning = EngineTuning {
            opt_level: OptLevelArg::Speed,
            regalloc: RegallocArg::Backtracking,
            inlining: InliningArg::No,
            enable_branch_hinting: true,
            unwind_info: false,
            address_map: true,
            table_lazy_init: false,
            guard_before_memory: true,
            memory_init_cow: true,
            alias_analysis: true,
            licm: true,
            func_align_log2: 0,
            spectre_mitigations: false,
            pauth: true,
            parallel_compilation: true,
            pooling: false,
        };
        for (compiler, is_winch) in [(CompilerKind::Cranelift, false), (CompilerKind::Winch, true)]
        {
            let eng = build_engine(compiler, tuning).expect("build_engine");
            let probed = ProbedCaps::probe(&eng, is_winch);
            assert!(
                probed.multi_memory.supported,
                "{:?} should support multi-memory: {:?}",
                compiler,
                probed.multi_memory.error
            );
            assert_ne!(probed.base_caps(true, is_winch, false, true) & CAP_HW_MMU, 0);
            assert_eq!(probed.base_caps(false, is_winch, false, true) & CAP_HW_MMU, 0);
            assert_eq!(probed.base_caps(true, is_winch, false, false) & CAP_HW_MMU, 0);
        }
    }

    #[test]
    fn hw_mmu_works_on_winch_too() {
        let ctrl = Arc::new(HwMmuController::new().expect("HwMmuController::new"));
        let gran = ctrl.granularity() as u64;

        let mut cfg = Config::new();
        cfg.strategy(Strategy::Winch);
        cfg.wasm_multi_memory(true);
        cfg.wasm_memory64(true);
        cfg.wasm_simd(true);
        cfg.wasm_relaxed_simd(false);
        cfg.wasm_tail_call(false);
        cfg.wasm_wide_arithmetic(false);
        cfg.wasm_branch_hinting(false);
        cfg.guard_before_linear_memory(true);
        cfg.with_host_memory(Arc::new(HwMmuMemoryCreator::new(Arc::clone(&ctrl), true)));
        let engine = Engine::new(&cfg).expect("Winch Engine::new");

        let wasm = build_alias_test_wasm();
        let Ok(module) = Module::new(&engine, &wasm) else {
            // If Winch on this Wasmtime version does not support multi-memory,
            // live probing will disable CAP_HW_MMU on Winch automatically.
            return;
        };

        let limits = StoreLimitsBuilder::new()
            .memory_size(usize::MAX)
            .memories(usize::MAX)
            .build();
        let mut store = Store::new(&engine, limits);
        store.limiter(|l| l);

        ctrl.arm_mem0();
        let mem0 = Memory::new(&mut store, MemoryType::new(2, Some(1024)).expect("mem0 ty"))
            .expect("mem0");
        ctrl.arm_mem1();
        let mem1 = Memory::new(
            &mut store,
            MemoryType::new(APERTURE_PAGES, Some(APERTURE_PAGES)).expect("mem1 ty"),
        )
        .expect("mem1");

        let inst = Instance::new(
            &mut store,
            &module,
            &[Extern::Memory(mem0), Extern::Memory(mem1)],
        )
        .expect("Winch instantiate multi-memory");
        let w0 = inst.get_typed_func::<(i32, i64), ()>(&mut store, "w0").unwrap();
        let r1 = inst.get_typed_func::<i32, i64>(&mut store, "r1").unwrap();

        let va = 0x3000_0000u64;
        assert_eq!(ctrl.alias_map(va, 0, gran, MMU_PROT_RW), 1);
        w0.call(&mut store, (8, 0x1357_9bdf_2468_ace0u64 as i64)).unwrap();
        assert_eq!(r1.call(&mut store, (va + 8) as i32).unwrap(), 0x1357_9bdf_2468_ace0u64 as i64);
        assert_eq!(ctrl.reset(), 1);
    }

    #[test]
    fn hw_mmu_discard_mem0_inward_align_and_preserve_neighbors() {
        let ctrl = Arc::new(HwMmuController::new().expect("HwMmuController::new"));
        let psize = ctrl.page_size() as u64;
        assert!(psize >= 4096 && psize.is_power_of_two());

        let mut cfg = Config::new();
        cfg.strategy(Strategy::Cranelift);
        cfg.wasm_multi_memory(true);
        cfg.guard_before_linear_memory(true);
        cfg.with_host_memory(Arc::new(HwMmuMemoryCreator::new(Arc::clone(&ctrl), true)));
        let engine = Engine::new(&cfg).expect("Engine::new");

        let limits = StoreLimitsBuilder::new()
            .memory_size(usize::MAX)
            .memories(usize::MAX)
            .build();
        let mut store = Store::new(&engine, limits);
        store.limiter(|l| l);

        // 4 Wasm pages = 256 KiB (>= 16 Apple Silicon 16 KiB pages).
        ctrl.arm_mem0();
        let mem0 = Memory::new(&mut store, MemoryType::new(4, Some(16)).unwrap()).unwrap();

        // Fill first 4 host pages with distinct non-zero byte patterns.
        {
            let data = mem0.data_mut(&mut store);
            for p in 0..4usize {
                let start = p * psize as usize;
                let end = start + psize as usize;
                data[start..end].fill(0xa0u8 + p as u8);
            }
        }

        // 1. Sub-page range strictly inside page 1: must safely no-op without modifying any byte.
        assert_eq!(ctrl.discard_mem0(psize + 128, psize - 256), 1);
        // 2. Straddling range across page 0/1 boundary containing no full page: must safely no-op.
        assert_eq!(ctrl.discard_mem0(psize - 64, 128), 1);
        {
            let data = mem0.data(&store);
            for p in 0..4usize {
                let start = p * psize as usize;
                assert!(data[start..start + psize as usize].iter().all(|&b| b == 0xa0u8 + p as u8));
            }
        }

        // 3. Unaligned range `[psize - 64, 2*psize + 64)` inward-aligns to `[psize, 2*psize)` (page 1 only).
        //    Adjacent bytes in page 0 (including `[psize - 64..psize)`) and page 2 (`[2*psize..2*psize + 64)`)
        //    MUST remain completely intact!
        assert_eq!(ctrl.discard_mem0(psize - 64, psize + 128), 1);
        {
            let data = mem0.data(&store);
            assert!(data[0..psize as usize].iter().all(|&b| b == 0xa0));
            assert!(data[2 * psize as usize..3 * psize as usize].iter().all(|&b| b == 0xa2));
            assert!(data[3 * psize as usize..4 * psize as usize].iter().all(|&b| b == 0xa3));
        }

        // 4. Exact aligned discard via `handle_op(MMU_OP_DISCARD, ...)` on page 2.
        assert_eq!(ctrl.handle_op(MMU_OP_DISCARD, 2 * psize, psize, 0), 1);
        {
            let data = mem0.data(&store);
            assert!(data[0..psize as usize].iter().all(|&b| b == 0xa0));
            assert!(data[3 * psize as usize..4 * psize as usize].iter().all(|&b| b == 0xa3));
        }

        // 5. Discarded pages remain writable and readable after reclamation.
        {
            let data = mem0.data_mut(&mut store);
            data[psize as usize] = 0x55;
            data[2 * psize as usize + 7] = 0x77;
            assert_eq!(data[psize as usize], 0x55);
            assert_eq!(data[2 * psize as usize + 7], 0x77);
        }

        // 6. Out-of-range discard returns 0; zero-length discard safely returns 1.
        assert_eq!(ctrl.discard_mem0(4 * 65536, psize), 0);
        assert_eq!(ctrl.discard_mem0(0, 0), 1);

        // 7. Stock anonymous fallback helper (`discard_anonymous_range`) preserves neighbors too.
        {
            let data = mem0.data(&store);
            assert_eq!(
                discard_anonymous_range(data.as_ptr(), data.len(), psize - 32, psize + 64),
                1
            );
            assert_eq!(
                discard_anonymous_range(data.as_ptr(), data.len(), data.len() as u64, psize),
                0
            );
            assert!(data[0..psize as usize].iter().all(|&b| b == 0xa0));
            assert!(data[3 * psize as usize..4 * psize as usize].iter().all(|&b| b == 0xa3));
        }
    }

    #[test]
    fn hw_mmu_exact_mixed_subpage_fault_precision_and_deopt_epoch() {
        let ctrl = Arc::new(HwMmuController::new().expect("HwMmuController::new"));
        let gran = ctrl.granularity() as u64;
        let psize = ctrl.page_size() as u64;
        let n_sub = (gran / GUEST_PAGE_SIZE) as usize;
        assert!(n_sub >= 1 && n_sub <= 16);

        let mut cfg = Config::new();
        cfg.strategy(Strategy::Cranelift);
        cfg.wasm_multi_memory(true);
        cfg.guard_before_linear_memory(true);
        cfg.with_host_memory(Arc::new(HwMmuMemoryCreator::new(Arc::clone(&ctrl), true)));
        let engine = Engine::new(&cfg).expect("Engine::new");

        let limits = StoreLimitsBuilder::new()
            .memory_size(usize::MAX)
            .memories(usize::MAX)
            .build();
        let mut store = Store::new(&engine, limits);
        store.limiter(|l| l);

        ctrl.arm_mem0();
        let mem0 = Memory::new(&mut store, MemoryType::new(4, Some(16)).unwrap()).unwrap();
        ctrl.arm_mem1();
        let mem1 = Memory::new(
            &mut store,
            MemoryType::new(APERTURE_PAGES, Some(APERTURE_PAGES)).unwrap(),
        )
        .unwrap();

        let wasm = build_alias_test_wasm();
        let module = Module::new(&engine, &wasm).unwrap();
        let inst = Instance::new(
            &mut store,
            &module,
            &[Extern::Memory(mem0), Extern::Memory(mem1)],
        )
        .unwrap();
        let r0 = inst.get_typed_func::<i32, i64>(&mut store, "r0").unwrap();
        let w0 = inst.get_typed_func::<(i32, i64), ()>(&mut store, "w0").unwrap();
        let r1 = inst.get_typed_func::<i32, i64>(&mut store, "r1").unwrap();
        let w1 = inst.get_typed_func::<(i32, i64), ()>(&mut store, "w1").unwrap();

        // Initially homogeneous: mixed_host_pages == 0, exact_safe() == true, OP_EXACT_STATUS == 1.
        assert_eq!(ctrl.mixed_host_pages(), 0);
        assert!(ctrl.exact_safe());
        assert_eq!(ctrl.handle_op(MMU_OP_EXACT_STATUS, 0, 0, 0), 1);

        let va = 0x1800_0000u64;
        let m0_off = gran;
        w0.call(&mut store, (m0_off as i32, 0x1234_5678)).unwrap();

        // 1. Homogeneous RW superpage via MMU_OP_MAP_EXACT.
        let mut pack_rw: u64 = 0;
        for k in 0..n_sub {
            pack_rw |= (MMU_PROT_RW as u64) << (2 * k);
        }
        assert_eq!(ctrl.handle_op(MMU_OP_MAP_EXACT, va, m0_off, pack_rw), 1);
        assert_eq!(ctrl.mixed_host_pages(), 0);
        assert!(ctrl.exact_safe());
        assert_eq!(r1.call(&mut store, va as i32).unwrap(), 0x1234_5678);
        w1.call(&mut store, (va as i32 + 8, 0x55aa)).unwrap();
        assert_eq!(r0.call(&mut store, (m0_off + 8) as i32).unwrap(), 0x55aa);

        // 2. Downgrade sub-page 0 (first 4 KiB) to Read-Only via MMU_OP_PROTECT_4K
        //    (simulates ELF `.rodata`/`.data` boundary or partial `mprotect(PROT_READ)`!).
        let ep0 = ctrl.mixed_epoch();
        assert_eq!(
            ctrl.handle_op(MMU_OP_PROTECT_4K, va, GUEST_PAGE_SIZE, MMU_PROT_R as u64),
            1
        );
        // Reads from sub-page 0 succeed; writes to RO sub-page 0 MUST trap in hardware!
        assert_eq!(r1.call(&mut store, va as i32).unwrap(), 0x1234_5678);
        assert!(
            w1.call(&mut store, (va as i32, 0xdead)).is_err(),
            "write to RO 4 KiB sub-page MUST trap in hardware"
        );
        assert_eq!(r0.call(&mut store, m0_off as i32).unwrap(), 0x1234_5678);

        if psize > GUEST_PAGE_SIZE {
            // Coarse host (macOS 16 KiB): superpage is now mixed, epoch bumped, exact_safe() == false,
            // and strictest-subpage hardware protection (PROT_READ) blocks silent writes everywhere in the slot!
            assert_eq!(ctrl.mixed_host_pages(), 1);
            assert!(ctrl.mixed_epoch() > ep0);
            assert!(!ctrl.exact_safe());
            assert_eq!(ctrl.handle_op(MMU_OP_EXACT_STATUS, 0, 0, 0), 0);
            assert!(
                w1.call(&mut store, ((va + GUEST_PAGE_SIZE) as i32, 0xbeef))
                    .is_err(),
                "coarse mixed superpage enforces strictest-subpage PROT_READ so illegal writes never slip through"
            );
        } else {
            // 4 KiB page_size host (Linux / Windows): exact 4 KiB hardware protection, ALWAYS 0 mixed pages!
            assert_eq!(ctrl.mixed_host_pages(), 0);
            assert!(ctrl.exact_safe());
            assert_eq!(ctrl.handle_op(MMU_OP_EXACT_STATUS, 0, 0, 0), 1);
        }

        // 3. Guard/unmapped sub-page inside a superpage (`[RW, NONE, ...]` on coarse host,
        //    or `[NONE]` on 4 KiB host): access to the NONE 4 KiB sub-page MUST trap!
        let va2 = 0x1900_0000u64;
        let mut sub_guard = vec![MMU_PROT_NONE as u8; n_sub];
        if n_sub > 1 {
            sub_guard[0] = MMU_PROT_RW as u8;
            sub_guard[1] = MMU_PROT_NONE as u8;
        }
        assert_eq!(ctrl.alias_map_exact(va2, 0, &sub_guard), 1);
        let guard_probe_va = if n_sub > 1 { va2 + GUEST_PAGE_SIZE } else { va2 };
        assert!(
            r1.call(&mut store, guard_probe_va as i32).is_err(),
            "read on PROT_NONE 4 KiB guard sub-page MUST trap in hardware"
        );
        if psize > GUEST_PAGE_SIZE {
            assert_eq!(ctrl.mixed_host_pages(), 2);
            // Strictest prot = NONE, so even sub-page 0 traps for deopt-safe recovery!
            assert!(r1.call(&mut store, va2 as i32).is_err());
        }

        // 4. Re-homogenize `va` back to full RW -> mixed_host_pages drops by 1 and writes succeed again!
        assert_eq!(
            ctrl.handle_op(MMU_OP_PROTECT_4K, va, GUEST_PAGE_SIZE, MMU_PROT_RW as u64),
            1
        );
        w1.call(&mut store, (va as i32, 0x7777_8888)).unwrap();
        assert_eq!(r0.call(&mut store, m0_off as i32).unwrap(), 0x7777_8888);
        if psize > GUEST_PAGE_SIZE {
            assert_eq!(ctrl.mixed_host_pages(), 1);
        }

        // 5. Unmap `va2` -> mixed_host_pages returns to 0 and exact_safe() returns to true!
        assert_eq!(ctrl.unmap(va2, gran), 1);
        assert_eq!(ctrl.mixed_host_pages(), 0);
        assert!(ctrl.exact_safe());
        assert_eq!(ctrl.handle_op(MMU_OP_EXACT_STATUS, 0, 0, 0), 1);

        // 6. Reset cleans everything.
        assert_eq!(ctrl.reset(), 1);
        assert_eq!(ctrl.mixed_host_pages(), 0);
    }

    #[test]
    fn hw_mmu_sync_from_hw_perm_enforces_exact_4k_guard_ro_and_smc_traps() {
        let ctrl = Arc::new(HwMmuController::new().unwrap());
        let gran = ctrl.granularity() as u64;
        if gran == 0 {
            return;
        }
        let mut cfg = Config::new();
        cfg.strategy(Strategy::Cranelift);
        cfg.wasm_multi_memory(true);
        cfg.guard_before_linear_memory(true);
        cfg.with_host_memory(Arc::new(HwMmuMemoryCreator::new(Arc::clone(&ctrl), true)));
        let engine = Engine::new(&cfg).expect("Engine::new");
        let limits = StoreLimitsBuilder::new()
            .memory_size(usize::MAX)
            .memories(usize::MAX)
            .build();
        let mut store = Store::new(&engine, limits);
        store.limiter(|l| l);

        ctrl.arm_mem0();
        // Allocate enough mem0 to hold a 1 MiB `hw_perm` table + data folio.
        let mem0 = Memory::new(&mut store, MemoryType::new(32, Some(64)).unwrap()).unwrap();
        ctrl.arm_mem1();
        let mem1 = Memory::new(
            &mut store,
            MemoryType::new(APERTURE_PAGES, Some(APERTURE_PAGES)).unwrap(),
        )
        .unwrap();

        let wasm = build_alias_test_wasm();
        let module = Module::new(&engine, &wasm).unwrap();
        let inst = Instance::new(
            &mut store,
            &module,
            &[Extern::Memory(mem0), Extern::Memory(mem1)],
        )
        .unwrap();
        let r1 = inst.get_typed_func::<i32, i64>(&mut store, "r1").unwrap();
        let w1 = inst.get_typed_func::<(i32, i64), ()>(&mut store, "w1").unwrap();

        let perm_base: usize = 65536; // offset inside mem0
        let va: u64 = 0x0010_0000; // vpn 256
        let vpn0 = (va >> 12) as usize;
        let n_sub = (gran / GUEST_PAGE_SIZE) as usize;
        assert_eq!(ctrl.handle_op(MMU_OP_SPEC_REGISTER, perm_base as u64, 16, 24), 1);
        assert_eq!(ctrl.spec_offsets(), Some((perm_base as u64, 16, 24)));

        // Alias `va` as RW via standard `alias_map` (simulates `kwemu.zig::hwMapBlock`).
        assert_eq!(ctrl.alias_map(va, 0, gran, MMU_PROT_RW), 1);
        for k in 0..n_sub {
            mem0.data_mut(&mut store)[perm_base + vpn0 + k] = 3; // R | W
        }
        // Steady-state sync: 0 syscalls, RW works!
        assert_eq!(ctrl.sync_from_hw_perm(mem0.data(&store)), 0);
        w1.call(&mut store, (va as i32, 0x1122_3344)).unwrap();
        assert_eq!(r1.call(&mut store, va as i32).unwrap(), 0x1122_3344);

        // Simulate SMC / RO code superpage (`hw_perm` bit 1 cleared across host page WITHOUT `mprotect`):
        for k in 0..n_sub {
            mem0.data_mut(&mut store)[perm_base + vpn0 + k] = 1; // R only (code-marked!)
        }
        assert_eq!(ctrl.sync_from_hw_perm(mem0.data(&store)), 1);
        // Second sync is 0 syscalls!
        assert_eq!(ctrl.sync_from_hw_perm(mem0.data(&store)), 0);
        // Reads still succeed, unguarded write MUST trap with `Trap::MemoryOutOfBounds`!
        assert_eq!(r1.call(&mut store, va as i32).unwrap(), 0x1122_3344);
        let err = w1.call(&mut store, (va as i32, 0xdead)).unwrap_err();
        assert_eq!(err.downcast_ref::<wasmtime::Trap>(), Some(&wasmtime::Trap::MemoryOutOfBounds));

        // Simulate unmapped/guard host page (`hw_perm = 0`):
        for k in 0..n_sub {
            mem0.data_mut(&mut store)[perm_base + vpn0 + k] = 0;
        }
        assert_eq!(ctrl.sync_from_hw_perm(mem0.data(&store)), 1);
        let err_r = r1.call(&mut store, va as i32).unwrap_err();
        assert_eq!(err_r.downcast_ref::<wasmtime::Trap>(), Some(&wasmtime::Trap::MemoryOutOfBounds));

        // On coarse hosts (`n_sub > 1`), verify mixed sub-page tracking sets `mixed_host_pages == 1`
        // (keeping valid RW sub-page safe for Wasm `memory.fill` libcalls while reporting `!exact_safe()`).
        if n_sub > 1 {
            mem0.data_mut(&mut store)[perm_base + vpn0] = 3;
            assert_eq!(ctrl.sync_from_hw_perm(mem0.data(&store)), 1);
            assert_eq!(ctrl.mixed_host_pages(), 1);
            assert!(!ctrl.exact_safe());
        }

        // Restore all sub-pages to RW (`hw_perm = 3`): writes succeed again and mixed_host_pages == 0!
        for k in 0..n_sub {
            mem0.data_mut(&mut store)[perm_base + vpn0 + k] = 3;
        }
        let expected_updates = if n_sub > 1 { 0 } else { 1 };
        assert_eq!(ctrl.sync_from_hw_perm(mem0.data(&store)), expected_updates);
        assert_eq!(ctrl.mixed_host_pages(), 0);
        assert!(ctrl.exact_safe());
        w1.call(&mut store, (va as i32, 0x5566_7788)).unwrap();
        assert_eq!(r1.call(&mut store, va as i32).unwrap(), 0x5566_7788);
    }
}
