// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Executable native code arena (cross-platform W^X + icache flush + bucketed free-list)
//! and patchable `TailLink` slab pool.

use std::collections::HashMap;
use std::ffi::c_void;

use crate::abi::NativeBlockFn;
use crate::wire::WireError;

/// Patchable 32-byte direct cross-region native tail-call link slot.
///
/// Allocated in a stable-address slab (`TailLinkPool`) so compiled native code
/// embeds the raw pointer directly. Starts unlinked (`target_fn == 0`); once
/// the source region is closed (`own_slot >= 0x8000`) and the target slot is
/// resolved via `xfer`, `jit_host.rs` patches this slot in place. On SMC or
/// slot eviction (`handle_jit_free`), `target_fn` is cleared back to `0`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct TailLink {
    pub target_fn: usize,     // offset 0:  0 = unlinked/evicted, else CallConv::Tail fn ptr (v2 region)
    pub target_pc: u64,       // offset 8:  expected target PC (checked on dynamic IC; constant on static edge)
    pub entry_and_ninsn: u64, // offset 16: low 32 = entry_m, high 32 = target_ninsn (0 if target.no_budget)
    pub slot_word: u64,       // offset 24: target `slot_word` (low 32 bits)
}


pub(crate) const TAIL_LINK_CHUNK_LEN: usize = 4096;

/// Stable-address slab allocator for patchable `TailLink` slots with
/// same-chunk contiguous range recycling.
pub struct TailLinkPool {
    pub(crate) chunks: Vec<Box<[TailLink; TAIL_LINK_CHUNK_LEN]>>,
    pub(crate) len: usize,
    /// Sorted, non-overlapping, same-chunk coalesced free ranges `[start, end)`.
    pub(crate) free_ranges: Vec<(u32, u32)>,
}

impl TailLinkPool {
    pub fn new() -> Self {
        Self {
            chunks: Vec::new(),
            len: 0,
            free_ranges: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> u32 {
        self.len as u32
    }

    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    #[inline]
    pub(crate) fn ptr_at_mut(&mut self, idx: usize) -> *mut TailLink {
        &mut self.chunks[idx / TAIL_LINK_CHUNK_LEN][idx % TAIL_LINK_CHUNK_LEN] as *mut TailLink
    }

    pub(crate) fn insert_free_range_in_chunk(&mut self, start: u32, end: u32) {
        if start >= end {
            return;
        }
        let chunk = (start as usize) / TAIL_LINK_CHUNK_LEN;
        let pos = self.free_ranges.partition_point(|&(s, _)| s < start);
        debug_assert!(
            pos == 0 || self.free_ranges[pos - 1].1 <= start,
            "TailLinkPool overlapping free range (left): {:?} vs ({start}, {end})",
            self.free_ranges[pos - 1]
        );
        debug_assert!(
            pos == self.free_ranges.len() || end <= self.free_ranges[pos].0,
            "TailLinkPool overlapping free range (right): ({start}, {end}) vs {:?}",
            self.free_ranges[pos]
        );
        let merge_left = pos > 0
            && self.free_ranges[pos - 1].1 == start
            && (self.free_ranges[pos - 1].0 as usize) / TAIL_LINK_CHUNK_LEN == chunk;
        let merge_right = pos < self.free_ranges.len()
            && self.free_ranges[pos].0 == end
            && (self.free_ranges[pos].0 as usize) / TAIL_LINK_CHUNK_LEN == chunk;
        match (merge_left, merge_right) {
            (true, true) => {
                let right_end = self.free_ranges[pos].1;
                self.free_ranges[pos - 1].1 = right_end;
                self.free_ranges.remove(pos);
            }
            (true, false) => {
                self.free_ranges[pos - 1].1 = end;
            }
            (false, true) => {
                self.free_ranges[pos].0 = start;
            }
            (false, false) => {
                self.free_ranges.insert(pos, (start, end));
            }
        }
    }

    /// Allocate `count` contiguous zeroed `TailLink` slots within a single chunk
    /// (reusing a first-fit recycled range from `free_ranges` before bumping).
    pub fn alloc_contiguous(&mut self, count: usize) -> (u32, *mut TailLink) {
        if count == 0 {
            return (0, std::ptr::null_mut());
        }
        assert!(
            count <= TAIL_LINK_CHUNK_LEN,
            "TailLinkPool::alloc_contiguous({count}) exceeds chunk size"
        );
        if let Some(pos) = self
            .free_ranges
            .iter()
            .position(|&(s, e)| (e - s) as usize >= count)
        {
            let (s, e) = self.free_ranges[pos];
            let alloc_end = s + count as u32;
            if alloc_end == e {
                self.free_ranges.remove(pos);
            } else {
                self.free_ranges[pos] = (alloc_end, e);
            }
            for idx in (s as usize)..(alloc_end as usize) {
                self.chunks[idx / TAIL_LINK_CHUNK_LEN][idx % TAIL_LINK_CHUNK_LEN] =
                    TailLink::default();
            }
            return (s, self.ptr_at_mut(s as usize));
        }

        let in_chunk = self.len % TAIL_LINK_CHUNK_LEN;
        if in_chunk != 0 && in_chunk + count > TAIL_LINK_CHUNK_LEN {
            let chunk_end = (self.len / TAIL_LINK_CHUNK_LEN + 1) * TAIL_LINK_CHUNK_LEN;
            let slack_start = self.len as u32;
            let slack_end = chunk_end as u32;
            self.len = chunk_end;
            self.insert_free_range_in_chunk(slack_start, slack_end);
        }

        let start = self.len;
        let chunk_idx = start / TAIL_LINK_CHUNK_LEN;
        let off = start % TAIL_LINK_CHUNK_LEN;
        while chunk_idx >= self.chunks.len() {
            self.chunks.push(
                vec![TailLink::default(); TAIL_LINK_CHUNK_LEN]
                    .into_boxed_slice()
                    .try_into()
                    .unwrap(),
            );
        }
        self.len += count;
        for i in 0..count {
            self.chunks[chunk_idx][off + i] = TailLink::default();
        }
        (start as u32, &mut self.chunks[chunk_idx][off] as *mut TailLink)
    }

    pub fn alloc(&mut self, target_pc: u64) -> (u32, *mut TailLink) {
        let (idx, ptr) = self.alloc_contiguous(1);
        unsafe {
            (*ptr).target_pc = target_pc;
        }
        (idx, ptr)
    }

    /// Allocate 2 contiguous `TailLink` slots within the same chunk (`link1 == link0.add(1)`).
    pub fn alloc_pair(&mut self, target_pc: u64) -> (u32, *mut TailLink) {
        let (idx, ptr) = self.alloc_contiguous(2);
        unsafe {
            (*ptr).target_pc = target_pc;
            (*ptr.add(1)).target_pc = target_pc;
        }
        (idx, ptr)
    }

    /// Unlink (`target_fn = 0`) all `TailLink` slots in `[start, end)`, preserving
    /// `target_pc` so static links can be pre-linked again on cached reuse.
    pub fn clear_range(&mut self, start: u32, end: u32) {
        let s = (start as usize).min(self.len);
        let e = (end as usize).min(self.len);
        for idx in s..e {
            let slot = &mut self.chunks[idx / TAIL_LINK_CHUNK_LEN][idx % TAIL_LINK_CHUNK_LEN];
            unsafe {
                std::sync::atomic::AtomicUsize::from_ptr(&raw mut slot.target_fn)
                    .store(0, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Return the contiguous base pointer and length for an allocated `[start, end)`
    /// range within a single chunk (read-only snapshot for lock-free Tier-1 recompilation).
    pub fn range_base_ptr(&self, start: u32, end: u32) -> Option<(*mut TailLink, usize)> {
        if start == end {
            return Some((std::ptr::null_mut(), 0));
        }
        if start > end {
            return None;
        }
        let s = start as usize;
        let e = end as usize;
        if e > self.len {
            return None;
        }
        let c_start = s / TAIL_LINK_CHUNK_LEN;
        let c_end = (e - 1) / TAIL_LINK_CHUNK_LEN;
        if c_start != c_end || c_start >= self.chunks.len() {
            return None;
        }
        let off = s % TAIL_LINK_CHUNK_LEN;
        let ptr = &self.chunks[c_start][off] as *const TailLink as *mut TailLink;
        Some((ptr, e - s))
    }

    /// Zero and recycle `[start, end)` back into `free_ranges` (coalesced within each chunk).
    pub fn free_range(&mut self, start: u32, end: u32) {
        let mut s = (start as usize).min(self.len);
        let e = (end as usize).min(self.len);
        if s >= e {
            return;
        }
        for idx in s..e {
            let slot = &mut self.chunks[idx / TAIL_LINK_CHUNK_LEN][idx % TAIL_LINK_CHUNK_LEN];
            unsafe {
                std::sync::atomic::AtomicUsize::from_ptr(&raw mut slot.target_fn)
                    .store(0, std::sync::atomic::Ordering::Release);
            }
            slot.target_pc = 0;
            slot.entry_and_ninsn = 0;
            slot.slot_word = 0;
        }
        while s < e {
            let chunk_end = ((s / TAIL_LINK_CHUNK_LEN) + 1) * TAIL_LINK_CHUNK_LEN;
            let seg_end = e.min(chunk_end);
            self.insert_free_range_in_chunk(s as u32, seg_end as u32);
            s = seg_end;
        }
    }
}

/// Cranelift `UserExternalName` namespace reserved for position-independent
/// `TailLink` relocations (`index` = zero-based slot offset into this block's
/// contiguous `TailLink` slice).
pub(crate) const TAIL_LINK_RELOC_NS: u32 = 1;

/// Cranelift `UserExternalName` namespace reserved for ASLR `pc_base`-relative
/// guest PC relocations (`index` = zero-based index into `PcRelEmitter::deltas`).
pub(crate) const PC_REL_RELOC_NS: u32 = 2;

/// One position-independent `Reloc::Abs8` relocation entry referencing a
/// `TailLink` slot at `link_base + link_index * sizeof(TailLink) + addend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TailLinkReloc {
    /// Byte offset inside compiled machine code where the 8-byte little-endian
    /// absolute pointer must be written.
    pub code_offset: u32,
    /// Zero-based index into the block's contiguous `TailLink` slice (`0..link_count`).
    pub link_index: u32,
    /// Signed byte addend (normally 0; preserved if Cranelift folded an offset).
    pub addend: i64,
}

/// One ASLR `pc_base`-relative `Reloc::Abs8` relocation entry whose patched
/// 64-bit value is `new_pc_base.wrapping_add(delta)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcRelReloc {
    /// Byte offset inside compiled machine code where the 8-byte little-endian
    /// rebased guest PC must be written.
    pub code_offset: u32,
    /// Wrapping offset from `pc_base` (`target_pc.wrapping_sub(pc_base)`).
    pub delta: u64,
}

/// Initial `target_pc` descriptor for one `TailLink` slot inside a
/// `RelocatableKwirArtifact`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocLinkTarget {
    /// Dynamic indirect PIC slot (`target_pc = 0` until lazily filled at runtime).
    Dynamic,
    /// Static edge targeting `new_pc_base.wrapping_add(delta)`.
    PcRel(u64),
}

/// Patch all `PcRelReloc` entries in `code` to `new_pc_base.wrapping_add(r.delta)`.
pub fn patch_pc_rel_relocations(
    code: &mut [u8],
    new_pc_base: u64,
    relocs: &[PcRelReloc],
) -> Result<(), WireError> {
    for r in relocs {
        let off = r.code_offset as usize;
        let end = off.checked_add(8).ok_or_else(|| {
            WireError::CodegenError("patch_pc_rel_relocations: code_offset overflow".into())
        })?;
        if end > code.len() {
            return Err(WireError::CodegenError(format!(
                "patch_pc_rel_relocations: code_offset {off}+8 exceeds code len {}",
                code.len()
            )));
        }
        let val = new_pc_base.wrapping_add(r.delta);
        code[off..end].copy_from_slice(&val.to_le_bytes());
    }
    Ok(())
}

/// Patch all `TailLinkReloc` entries in `code` to point into the contiguous
/// `TailLink` slice rooted at `link_base` (`link_count` slots of 32 bytes each).
pub fn patch_relocations(
    code: &mut [u8],
    link_base: usize,
    link_count: usize,
    relocs: &[TailLinkReloc],
) -> Result<(), WireError> {
    if relocs.is_empty() {
        return Ok(());
    }
    if link_base == 0 || link_count == 0 {
        return Err(WireError::CodegenError(
            "patch_relocations: non-empty relocs with null/empty TailLink range".into(),
        ));
    }
    let stride = std::mem::size_of::<TailLink>();
    for r in relocs {
        if (r.link_index as usize) >= link_count {
            return Err(WireError::CodegenError(format!(
                "patch_relocations: link_index {} out of range (count {link_count})",
                r.link_index
            )));
        }
        let off = r.code_offset as usize;
        let end = off.checked_add(8).ok_or_else(|| {
            WireError::CodegenError("patch_relocations: code_offset overflow".into())
        })?;
        if end > code.len() {
            return Err(WireError::CodegenError(format!(
                "patch_relocations: code_offset {off}+8 exceeds code len {}",
                code.len()
            )));
        }
        let slot_addr = (link_base as u64)
            .wrapping_add((r.link_index as u64).wrapping_mul(stride as u64))
            .wrapping_add(r.addend as u64);
        code[off..end].copy_from_slice(&slot_addr.to_le_bytes());
    }
    Ok(())
}

/// Reference to a `TailLink` slot emitted during CLIF construction.
#[derive(Debug, Clone, Copy)]
pub(crate) enum TailLinkRef {
    /// Concrete host pointer (non-relocatable fast path / Tier-1 existing links).
    Direct(usize),
    /// Symbolic zero-based slot offset (position-independent relocatable artifact).
    RelocIdx(u32),
}

/// Source of contiguous `TailLink` slots during CLIF construction:
/// - `Pool`: allocate a fresh contiguous range from `TailLinkPool` (Tier-0 compile).
/// - `Existing`: bind the exact same pre-allocated contiguous addresses `[base .. base + len)`
///   strictly read-only without ever touching or mutating `TailLinkPool` or any `TailLink`
///   slot (lock-free background Tier-1 recompilation).
/// - `Relocatable`: emit symbolic `ExternalName::user(TAIL_LINK_RELOC_NS, idx)` references
///   and record each slot's `RelocLinkTarget` (`Dynamic` or `PcRel(delta)`) for `.kwbin`.
pub(crate) enum TailLinkSource<'a> {
    Pool(&'a mut TailLinkPool),
    Existing { base: *mut TailLink, len: usize },
    Relocatable { link_targets: &'a mut Vec<RelocLinkTarget> },
}

/// Contiguous single-chunk bump cursor used during one compilation so every
/// compiled block's links form ONE contiguous `[link_start, link_end)` range
/// and every `alloc_pair_dynamic` is guaranteed contiguous in memory.
pub(crate) struct TailLinkBump {
    pub(crate) start: u32,
    pub(crate) base: *mut TailLink,
    pub(crate) cap: u32,
    pub(crate) used: u32,
    pub(crate) read_only: bool,
    pub(crate) pc_base: u64,
    pub(crate) reloc_targets: Option<Vec<RelocLinkTarget>>,
}

impl TailLinkBump {
    pub(crate) fn from_source(
        src: &mut TailLinkSource<'_>,
        count: usize,
        pc_base: u64,
    ) -> Result<Self, WireError> {
        match src {
            TailLinkSource::Pool(pool) => Ok(Self::new(pool, count, pc_base)),
            TailLinkSource::Existing { base, len } => {
                if count != *len {
                    return Err(WireError::CodegenError(format!(
                        "existing TailLink count mismatch: needed {count}, got {len}"
                    )));
                }
                if count > 0 && base.is_null() {
                    return Err(WireError::CodegenError(
                        "null existing TailLink base for non-empty link range".into(),
                    ));
                }
                Ok(Self {
                    start: 0,
                    base: *base,
                    cap: count as u32,
                    used: 0,
                    read_only: true,
                    pc_base,
                    reloc_targets: None,
                })
            }
            TailLinkSource::Relocatable { .. } => {
                if count > TAIL_LINK_CHUNK_LEN {
                    return Err(WireError::CodegenError(format!(
                        "relocatable TailLink count {count} exceeds chunk size {TAIL_LINK_CHUNK_LEN}"
                    )));
                }
                Ok(Self {
                    start: 0,
                    base: std::ptr::null_mut(),
                    cap: count as u32,
                    used: 0,
                    read_only: true,
                    pc_base,
                    reloc_targets: Some(Vec::with_capacity(count)),
                })
            }
        }
    }

    pub(crate) fn new(pool: &mut TailLinkPool, count: usize, pc_base: u64) -> Self {
        if count == 0 {
            return Self {
                start: 0,
                base: std::ptr::null_mut(),
                cap: 0,
                used: 0,
                read_only: false,
                pc_base,
                reloc_targets: None,
            };
        }
        let (start, base) = pool.alloc_contiguous(count);
        Self {
            start,
            base,
            cap: count as u32,
            used: 0,
            read_only: false,
            pc_base,
            reloc_targets: None,
        }
    }

    pub(crate) fn alloc_static(&mut self, target_pc: u64) -> TailLinkRef {
        assert!(self.used < self.cap, "TailLinkBump overflow");
        let off = self.used;
        self.used += 1;
        if let Some(ref mut targets) = self.reloc_targets {
            targets.push(RelocLinkTarget::PcRel(target_pc.wrapping_sub(self.pc_base)));
            return TailLinkRef::RelocIdx(off);
        }
        let ptr = unsafe { self.base.add(off as usize) };
        if !self.read_only {
            unsafe {
                *ptr = TailLink {
                    target_fn: 0,
                    target_pc,
                    entry_and_ninsn: 0,
                    slot_word: 0,
                };
            }
        }
        TailLinkRef::Direct(ptr as usize)
    }

    pub(crate) fn alloc_dynamic(&mut self) -> TailLinkRef {
        assert!(self.used < self.cap, "TailLinkBump overflow");
        let off = self.used;
        self.used += 1;
        if let Some(ref mut targets) = self.reloc_targets {
            targets.push(RelocLinkTarget::Dynamic);
            return TailLinkRef::RelocIdx(off);
        }
        let ptr = unsafe { self.base.add(off as usize) };
        if !self.read_only {
            unsafe {
                *ptr = TailLink {
                    target_fn: 0,
                    target_pc: 0,
                    entry_and_ninsn: 0,
                    slot_word: 0,
                };
            }
        }
        TailLinkRef::Direct(ptr as usize)
    }

    pub(crate) fn alloc_pair_dynamic(&mut self) -> TailLinkRef {
        assert!(self.used + 2 <= self.cap, "TailLinkBump overflow (pair)");
        let off = self.used;
        self.used += 2;
        if let Some(ref mut targets) = self.reloc_targets {
            targets.push(RelocLinkTarget::Dynamic);
            targets.push(RelocLinkTarget::Dynamic);
            return TailLinkRef::RelocIdx(off);
        }
        let ptr0 = unsafe { self.base.add(off as usize) };
        if !self.read_only {
            let ptr1 = unsafe { self.base.add(off as usize + 1) };
            unsafe {
                *ptr0 = TailLink {
                    target_fn: 0,
                    target_pc: 0,
                    entry_and_ninsn: 0,
                    slot_word: 0,
                };
                *ptr1 = TailLink {
                    target_fn: 0,
                    target_pc: 0,
                    entry_and_ninsn: 0,
                    slot_word: 0,
                };
            }
        }
        TailLinkRef::Direct(ptr0 as usize)
    }

    pub(crate) fn finish_source(self, src: &mut TailLinkSource<'_>) -> Result<(u32, u32), WireError> {
        match src {
            TailLinkSource::Pool(pool) => Ok(self.finish(pool)),
            TailLinkSource::Existing { len, .. } => {
                if self.used as usize != *len {
                    return Err(WireError::CodegenError(format!(
                        "existing TailLink used count mismatch: used {}, expected {len}",
                        self.used
                    )));
                }
                Ok((0, 0))
            }
            TailLinkSource::Relocatable { link_targets } => {
                if let Some(targets) = self.reloc_targets {
                    **link_targets = targets;
                }
                Ok((0, self.used))
            }
        }
    }

    pub(crate) fn abort_source(self, src: &mut TailLinkSource<'_>) {
        if let TailLinkSource::Pool(pool) = src {
            self.abort(pool);
        }
    }

    pub(crate) fn finish(self, pool: &mut TailLinkPool) -> (u32, u32) {
        if self.read_only {
            return (0, 0);
        }
        let used_end = self.start + self.used;
        let cap_end = self.start + self.cap;
        if used_end < cap_end {
            pool.free_range(used_end, cap_end);
        }
        if self.used == 0 {
            (0, 0)
        } else {
            (self.start, used_end)
        }
    }

    pub(crate) fn abort(self, pool: &mut TailLinkPool) {
        if !self.read_only && self.cap > 0 {
            pool.free_range(self.start, self.start + self.cap);
        }
    }
}


// ============================================================================
// Direct Cranelift Compilation & Executable Native Code Arena (Phase 2)
// ============================================================================

pub(crate) const ARENA_CHUNK_SIZE: usize = 4 * 1024 * 1024; // 4 MiB executable JIT slab
pub(crate) const ARENA_MIN_BUCKET_SHIFT: u32 = 6; // 64 B
pub(crate) const ARENA_MAX_BUCKET_SHIFT: u32 = 16; // 64 KiB
pub(crate) const ARENA_MAX_BUCKET_SIZE: usize = 1usize << ARENA_MAX_BUCKET_SHIFT;
pub(crate) const ARENA_NUM_BUCKETS: usize = (ARENA_MAX_BUCKET_SHIFT - ARENA_MIN_BUCKET_SHIFT + 1) as usize;

#[cfg(unix)]
unsafe extern "C" {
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
    fn sysconf(name: i32) -> isize;
    #[cfg(target_os = "macos")]
    fn pthread_jit_write_protect_np(enabled: i32);
    #[cfg(target_os = "macos")]
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
}

#[cfg(windows)]
unsafe extern "system" {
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
    fn GetCurrentProcess() -> *mut c_void;
    fn FlushInstructionCache(
        h_process: *mut c_void,
        lp_base_address: *const c_void,
        dw_size: usize,
    ) -> i32;
}

#[cfg(unix)]
pub(crate) const PROT_READ: i32 = 1;
#[cfg(unix)]
pub(crate) const PROT_WRITE: i32 = 2;
#[cfg(unix)]
pub(crate) const PROT_EXEC: i32 = 4;

#[cfg(target_os = "macos")]
pub(crate) const MAP_FLAGS: i32 = 0x0002 | 0x1000 | 0x0800; // MAP_PRIVATE | MAP_ANON | MAP_JIT
#[cfg(target_os = "linux")]
pub(crate) const MAP_FLAGS: i32 = 0x0002 | 0x0020; // MAP_PRIVATE | MAP_ANONYMOUS
#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
pub(crate) const MAP_FLAGS: i32 = 0x0002 | 0x1000; // MAP_PRIVATE | MAP_ANON

#[cfg(target_os = "macos")]
pub(crate) const SC_PAGESIZE: i32 = 29;
#[cfg(target_os = "linux")]
pub(crate) const SC_PAGESIZE: i32 = 30;
#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
pub(crate) const SC_PAGESIZE: i32 = 47;

#[cfg(windows)]
pub(crate) const MEM_COMMIT: u32 = 0x1000;
#[cfg(windows)]
pub(crate) const MEM_RESERVE: u32 = 0x2000;
#[cfg(windows)]
pub(crate) const MEM_RELEASE: u32 = 0x8000;
#[cfg(windows)]
pub(crate) const PAGE_READWRITE: u32 = 0x04;
#[cfg(windows)]
pub(crate) const PAGE_EXECUTE_READ: u32 = 0x20;

#[inline]
pub(crate) fn host_page_size() -> usize {
    static CACHED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let ps = CACHED.load(std::sync::atomic::Ordering::Relaxed);
    if ps != 0 {
        return ps;
    }
    let detected = {
        #[cfg(unix)]
        {
            let v = unsafe { sysconf(SC_PAGESIZE) };
            if v >= 4096 && (v as usize).is_power_of_two() {
                v as usize
            } else {
                4096
            }
        }
        #[cfg(not(unix))]
        {
            4096usize
        }
    };
    CACHED.store(detected, std::sync::atomic::Ordering::Relaxed);
    detected
}

#[inline]
pub(crate) fn align_up(v: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (v + align - 1) & !(align - 1)
}

#[cfg(target_os = "macos")]
pub(crate) struct JitWriteGuard;

#[cfg(target_os = "macos")]
impl JitWriteGuard {
    #[inline]
    pub(crate) fn enter() -> Self {
        unsafe { pthread_jit_write_protect_np(0) };
        Self
    }
}

#[cfg(target_os = "macos")]
impl Drop for JitWriteGuard {
    #[inline]
    fn drop(&mut self) {
        unsafe { pthread_jit_write_protect_np(1) };
    }
}

/// Cross-platform instruction cache invalidation for newly emitted or
/// overwritten JIT machine code in `[start, start + len)`.
#[inline]
pub(crate) unsafe fn flush_icache(start: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    unsafe {
        sys_icache_invalidate(start as *mut c_void, len);
    }
    #[cfg(all(unix, not(target_os = "macos"), target_arch = "aarch64"))]
    unsafe {
        // ARMv8-A EL0 PoU cache maintenance (`CTR_EL0` DminLine/IminLine +
        // `dc cvau` + `dsb ish` + `ic ivau` + `dsb ish` + `isb`). Zero
        // dependency on external libgcc `__clear_cache` symbols across
        // glibc/musl/lld toolchains.
        let ctr: u64;
        core::arch::asm!(
            "mrs {}, ctr_el0",
            out(reg) ctr,
            options(nomem, nostack, preserves_flags),
        );
        let dline = 4usize << ((ctr >> 16) & 0xf);
        let iline = 4usize << (ctr & 0xf);
        let begin = start as usize;
        let end = begin.saturating_add(len);
        // Clean data cache to Point of Unification unless `CTR_EL0.IDC == 1`.
        if (ctr & (1 << 28)) == 0 {
            let mut addr = begin & !(dline - 1);
            while addr < end {
                core::arch::asm!(
                    "dc cvau, {}",
                    in(reg) addr,
                    options(nostack, preserves_flags),
                );
                addr = addr.saturating_add(dline);
            }
        }
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        // Invalidate instruction cache to Point of Unification unless `CTR_EL0.DIC == 1`.
        if (ctr & (1 << 29)) == 0 {
            let mut addr = begin & !(iline - 1);
            while addr < end {
                core::arch::asm!(
                    "ic ivau, {}",
                    in(reg) addr,
                    options(nostack, preserves_flags),
                );
                addr = addr.saturating_add(iline);
            }
            core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        }
        core::arch::asm!("isb", options(nostack, preserves_flags));
    }
    #[cfg(all(unix, not(target_os = "macos"), target_arch = "x86_64"))]
    {
        let _ = (start, len);
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
    #[cfg(all(
        unix,
        not(target_os = "macos"),
        not(any(target_arch = "aarch64", target_arch = "x86_64"))
    ))]
    {
        let _ = (start, len);
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
    #[cfg(windows)]
    unsafe {
        let _ = FlushInstructionCache(GetCurrentProcess(), start as *const c_void, len);
    }
}

/// Write machine code into `[dst, dst + code.len())` while strictly enforcing
/// W^X on every platform, then invalidate the instruction cache.
///
/// # Safety
/// - `[dst, dst + code.len())` must lie inside an allocated `CodeChunk` owned
///   exclusively by the caller's `NativeCodeArena`.
/// - On non-macOS Unix/Windows, no thread may be executing any instruction on
///   the page(s) overlapping `[dst, dst + code.len())` while this function runs.
///   This holds because `NativeCodeArena` is owned by a single-threaded vCPU
///   `NativeJitCompiler` (`&mut self`) and compilation only runs from Rust
///   while no compiled JIT code from this arena is on the call stack.
pub(crate) unsafe fn write_code_wx(dst: *mut u8, code: &[u8]) -> Result<(), WireError> {
    if code.is_empty() {
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    unsafe {
        {
            let _guard = JitWriteGuard::enter();
            std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
        }
        flush_icache(dst as *const u8, code.len());
        Ok(())
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    unsafe {
        let ps = host_page_size();
        let start = (dst as usize) & !(ps - 1);
        let end = align_up((dst as usize).saturating_add(code.len()), ps);
        let map_len = end - start;
        if mprotect(start as *mut c_void, map_len, PROT_READ | PROT_WRITE) != 0 {
            return Err(WireError::ArenaAllocFailed);
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
        if mprotect(start as *mut c_void, map_len, PROT_READ | PROT_EXEC) != 0 {
            return Err(WireError::ArenaAllocFailed);
        }
        flush_icache(dst as *const u8, code.len());
        Ok(())
    }
    #[cfg(windows)]
    unsafe {
        let ps = host_page_size();
        let start = (dst as usize) & !(ps - 1);
        let end = align_up((dst as usize).saturating_add(code.len()), ps);
        let map_len = end - start;
        let mut old: u32 = 0;
        if VirtualProtect(start as *mut c_void, map_len, PAGE_READWRITE, &mut old) == 0 {
            return Err(WireError::ArenaAllocFailed);
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
        if VirtualProtect(start as *mut c_void, map_len, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Err(WireError::ArenaAllocFailed);
        }
        flush_icache(dst as *const u8, code.len());
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (dst, code);
        Err(WireError::ArenaAllocFailed)
    }
}

#[inline]
pub(crate) fn arena_bucket_for(req: usize) -> Option<(usize, usize)> {
    if req > ARENA_MAX_BUCKET_SIZE {
        return None;
    }
    let min_sz = 1usize << ARENA_MIN_BUCKET_SHIFT;
    let slot_sz = req.max(min_sz).next_power_of_two();
    let idx = (slot_sz.trailing_zeros() - ARENA_MIN_BUCKET_SHIFT) as usize;
    Some((idx, slot_sz))
}

pub(crate) struct CodeChunk {
    pub(crate) base: *mut u8,
    pub(crate) len: usize,
    pub(crate) used: usize,
    /// True while this chunk is held writable during an active write batch
    /// (`batch_depth > 0`) and awaiting `end_write_batch` sealing + icache flush.
    pub(crate) is_rw: bool,
    /// Dirty byte range `[dirty_min, dirty_max)` written during the active batch
    /// for single-pass icache invalidation when `batch_depth` returns to 0.
    pub(crate) dirty_min: usize,
    pub(crate) dirty_max: usize,
}

// Safety: chunks are owned exclusively by `NativeCodeArena` on the host thread,
// and emitted code pointers are immutable once written and icache-flushed.
unsafe impl Send for CodeChunk {}

impl CodeChunk {
    /// Allocate a page-rounded chunk.
    /// - macOS uses `MAP_JIT` with per-thread hardware W^X (`pthread_jit_write_protect_np`).
    /// - Non-macOS Unix allocates `PROT_READ | PROT_WRITE` (never RWX!) and transitions
    ///   written pages to `PROT_READ | PROT_EXEC` via `mprotect` in `write_code_wx` or
    ///   at the end of a write batch.
    /// - Windows allocates `PAGE_READWRITE` (never RWX!) and transitions written pages
    ///   to `PAGE_EXECUTE_READ` via `VirtualProtect` in `write_code_wx` or at batch end.
    pub(crate) fn alloc_raw(min_size: usize) -> Result<Self, WireError> {
        let ps = host_page_size();
        let len = align_up(min_size.max(ps), ps);
        #[cfg(target_os = "macos")]
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_FLAGS,
                -1,
                0,
            )
        };
        #[cfg(all(unix, not(target_os = "macos")))]
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_FLAGS,
                -1,
                0,
            )
        };
        #[cfg(windows)]
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        #[cfg(not(any(unix, windows)))]
        let ptr: *mut c_void = std::ptr::null_mut();

        #[cfg(unix)]
        let failed = ptr.is_null() || ptr == (!0usize as *mut c_void);
        #[cfg(not(unix))]
        let failed = ptr.is_null();

        if failed {
            return Err(WireError::ArenaAllocFailed);
        }
        Ok(CodeChunk {
            base: ptr as *mut u8,
            len,
            used: 0,
            is_rw: false,
            dirty_min: usize::MAX,
            dirty_max: 0,
        })
    }

    #[inline]
    pub(crate) fn mark_dirty(&mut self, start: usize, end: usize) {
        self.is_rw = true;
        if start < self.dirty_min {
            self.dirty_min = start;
        }
        if end > self.dirty_max {
            self.dirty_max = end;
        }
    }

    /// Write `code` at byte offset `off` inside this chunk.
    ///
    /// - When `in_batch == false`, enforces immediate per-write strict W^X + icache flush.
    /// - When `in_batch == true`, transitions the chunk to RW at most once per batch
    ///   (skipping `mprotect(RW)` altogether on freshly mapped non-macOS chunks),
    ///   copies `code`, and accumulates `[dirty_min, dirty_max)` for single-pass
    ///   RX transition + icache flush in `seal_batch_chunk`.
    pub(crate) unsafe fn write_code(
        &mut self,
        off: usize,
        code: &[u8],
        in_batch: bool,
        is_fresh_rw: bool,
    ) -> Result<(), WireError> {
        debug_assert!(off.saturating_add(code.len()) <= self.len);
        let dst = unsafe { self.base.add(off) };
        if !in_batch {
            return unsafe { write_code_wx(dst, code) };
        }
        let _ = is_fresh_rw;
        #[cfg(target_os = "macos")]
        unsafe {
            // `begin_write_batch` already toggled `pthread_jit_write_protect_np(0)`.
            std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            self.mark_dirty(off, off + code.len());
            Ok(())
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        unsafe {
            if !self.is_rw && !is_fresh_rw {
                if mprotect(self.base as *mut c_void, self.len, PROT_READ | PROT_WRITE) != 0 {
                    return Err(WireError::ArenaAllocFailed);
                }
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            self.mark_dirty(off, off + code.len());
            Ok(())
        }
        #[cfg(windows)]
        unsafe {
            if !self.is_rw && !is_fresh_rw {
                let mut old: u32 = 0;
                if VirtualProtect(self.base as *mut c_void, self.len, PAGE_READWRITE, &mut old) == 0
                {
                    return Err(WireError::ArenaAllocFailed);
                }
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            self.mark_dirty(off, off + code.len());
            Ok(())
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (dst, code);
            Err(WireError::ArenaAllocFailed)
        }
    }

    /// Seal a batch-dirty chunk back to `RX` (on non-macOS Unix / Windows) and
    /// invalidate icache once over `[dirty_min, dirty_max)`.
    pub(crate) fn seal_batch(&mut self) {
        if !self.is_rw {
            return;
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        unsafe {
            let rc = mprotect(self.base as *mut c_void, self.len, PROT_READ | PROT_EXEC);
            let _ = rc;
            debug_assert_eq!(
                rc, 0,
                "mprotect(PROT_READ | PROT_EXEC) failed in end_write_batch"
            );
        }
        #[cfg(windows)]
        unsafe {
            let mut old: u32 = 0;
            let ok = VirtualProtect(
                self.base as *mut c_void,
                self.len,
                PAGE_EXECUTE_READ,
                &mut old,
            );
            let _ = ok;
            debug_assert_ne!(
                ok, 0,
                "VirtualProtect(PAGE_EXECUTE_READ) failed in end_write_batch"
            );
        }
        if self.dirty_min < self.dirty_max {
            unsafe {
                flush_icache(
                    self.base.add(self.dirty_min) as *const u8,
                    self.dirty_max - self.dirty_min,
                );
            }
        }
        self.is_rw = false;
        self.dirty_min = usize::MAX;
        self.dirty_max = 0;
    }
}

impl Drop for CodeChunk {
    fn drop(&mut self) {
        if !self.base.is_null() && self.len > 0 {
            #[cfg(unix)]
            unsafe {
                munmap(self.base as *mut c_void, self.len);
            }
            #[cfg(windows)]
            unsafe {
                let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
            }
        }
    }
}

/// W^X-enforcing executable JIT memory arena with size-bucketed free-list
/// recycling (`64 B ..= 64 KiB`), dedicated OS-returned large allocations
/// (`> 64 KiB`), batched W^X + icache sealing, and a separate permanently-RX
/// entry trampoline allocation.
///
/// Safety invariant: owned exclusively by a single-threaded vCPU
/// `NativeJitCompiler` (`&mut self`). All `emit_*` / `free_*` operations run
/// from Rust while no compiled JIT block from this arena is on the call stack,
/// so page/chunk `RX -> RW -> RX` transitions on non-macOS hosts cannot race
/// with executing code.
pub struct NativeCodeArena {
    /// Dedicated permanently-RX chunks holding the entry trampoline and
    /// precompiled `CallConv::PreserveAll` cold helpers (sealed once at init;
    /// never freed or toggled RW again).
    pub(crate) trampoline_chunks: Vec<CodeChunk>,
    /// 4 MiB slab chunks backing bucketed (`<= 64 KiB`) code slots.
    pub(crate) chunks: Vec<CodeChunk>,
    /// Per-size-class (`64 B ..= 64 KiB`) free lists of reusable code slots.
    pub(crate) free_lists: [Vec<*mut u8>; ARENA_NUM_BUCKETS],
    /// Live bucketed allocations (`entry_ptr -> bucket_idx`) preventing
    /// double-frees, trampoline frees, or bucket mismatches.
    pub(crate) live_buckets: HashMap<usize, u8>,
    /// Dedicated page-rounded chunks for allocations `> 64 KiB`, returned
    /// directly to the OS (`munmap` / `VirtualFree`) on `free_raw`.
    pub(crate) large_allocs: HashMap<usize, CodeChunk>,
    /// Nesting depth of active `begin_write_batch` / `with_write_batch` scopes.
    pub(crate) batch_depth: usize,
}

// Safety: all raw pointers in `free_lists` point inside `self.chunks`, which
// are exclusively owned by `self`.
unsafe impl Send for NativeCodeArena {}

impl Drop for NativeCodeArena {
    fn drop(&mut self) {
        if self.batch_depth > 0 {
            self.batch_depth = 1;
            self.end_write_batch();
        }
    }
}

impl NativeCodeArena {
    pub fn new() -> Self {
        Self {
            trampoline_chunks: Vec::new(),
            chunks: Vec::new(),
            free_lists: std::array::from_fn(|_| Vec::new()),
            live_buckets: HashMap::new(),
            large_allocs: HashMap::new(),
            batch_depth: 0,
        }
    }

    /// Current nesting depth of active write-batch scopes (`0` = normal per-block W^X).
    #[inline]
    pub fn batch_depth(&self) -> usize {
        self.batch_depth
    }

    /// Begin a batched W^X write scope (nestable).
    ///
    /// While `batch_depth > 0`:
    /// - On Linux / non-macOS Unix: each chunk transitions `RX -> RW` at most once
    ///   (0 `mprotect(RW)` on freshly allocated chunks) and stays RW until the
    ///   outermost `end_write_batch` seals it back to `RX` and flushes icache once.
    /// - On macOS: brackets `pthread_jit_write_protect_np(0)` once on `0 -> 1` and
    ///   restores `(1)` + flushes dirty chunk spans once on `1 -> 0`.
    ///
    /// Prefer `with_write_batch` for automatic panic-safe sealing. Never execute
    /// JIT code from this arena while a write batch is active.
    pub fn begin_write_batch(&mut self) {
        if self.batch_depth == 0 {
            #[cfg(target_os = "macos")]
            unsafe {
                pthread_jit_write_protect_np(0);
            }
        }
        self.batch_depth = self
            .batch_depth
            .checked_add(1)
            .expect("NativeCodeArena write batch depth overflow");
    }

    /// End a batched W^X write scope. When `batch_depth` returns to `0`, seals
    /// every dirty chunk back to `PROT_READ | PROT_EXEC` (or restores macOS
    /// `pthread_jit_write_protect_np(1)`) and flushes icache once per dirty span.
    pub fn end_write_batch(&mut self) {
        if self.batch_depth == 0 {
            return;
        }
        self.batch_depth -= 1;
        if self.batch_depth > 0 {
            return;
        }
        #[cfg(target_os = "macos")]
        unsafe {
            pthread_jit_write_protect_np(1);
        }
        for tc in &mut self.trampoline_chunks {
            tc.seal_batch();
        }
        for chunk in &mut self.chunks {
            chunk.seal_batch();
        }
        for chunk in self.large_allocs.values_mut() {
            chunk.seal_batch();
        }
    }

    /// Execute `f` inside a panic-safe batched W^X write scope. Even if `f`
    /// unwinds via panic, the RAII guard restores `RX` permissions and flushes
    /// icache (and on macOS always restores `pthread_jit_write_protect_np(1)`).
    pub fn with_write_batch<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        struct WriteBatchGuard<'a>(&'a mut NativeCodeArena);
        impl Drop for WriteBatchGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.end_write_batch();
            }
        }
        self.begin_write_batch();
        let guard = WriteBatchGuard(self);
        f(guard.0)
    }

    /// Allocate a dedicated page-aligned chunk for the entry trampoline, write
    /// `code`, and seal it permanently `RX`. Never freed or toggled back to RW.
    pub fn emit_sealed_trampoline(&mut self, code: &[u8]) -> Result<*const u8, WireError> {
        if code.is_empty() {
            return Err(WireError::CodegenError(
                "emit_sealed_trampoline: empty code buffer".into(),
            ));
        }
        let mut chunk = CodeChunk::alloc_raw(code.len())?;
        let dst = chunk.base;
        unsafe { chunk.write_code(0, code, self.batch_depth > 0, true)? };
        chunk.used = code.len();
        self.trampoline_chunks.push(chunk);
        Ok(dst as *const u8)
    }

    /// Copy `code` into an executable aligned slot (reusing a matching
    /// size-class free-list slot when available, or bumping a slab chunk /
    /// allocating a dedicated large chunk for `> 64 KiB`), enforce W^X, flush
    /// icache (or defer to `end_write_batch` when inside a write batch), and
    /// return the raw executable entry pointer.
    pub fn emit_raw_aligned(&mut self, code: &[u8], align_log2: u8) -> Result<*const u8, WireError> {
        if code.is_empty() {
            return Err(WireError::CodegenError(
                "emit_raw_aligned: empty code buffer".into(),
            ));
        }
        let align = (1usize << align_log2.clamp(4, 7)).max(16);
        let req = code.len().max(align);
        let in_batch = self.batch_depth > 0;

        let Some((bucket, slot_size)) = arena_bucket_for(req) else {
            // Large allocation (> 64 KiB): dedicated page-rounded mapping
            // returned straight to the OS on `free_raw`.
            let mut chunk = CodeChunk::alloc_raw(req)?;
            let dst = chunk.base;
            unsafe { chunk.write_code(0, code, in_batch, true)? };
            chunk.used = code.len();
            self.large_allocs.insert(dst as usize, chunk);
            return Ok(dst as *const u8);
        };

        // 1. Try size-class free list first (every slot in bucket `bucket` was
        //    allocated aligned to `slot_size.min(128) >= align`).
        if let Some(dst) = self.free_lists[bucket].pop() {
            debug_assert_eq!((dst as usize) & (align - 1), 0);
            let write_res = if in_batch {
                let addr = dst as usize;
                let chunk = self
                    .chunks
                    .iter_mut()
                    .find(|c| {
                        let base = c.base as usize;
                        addr >= base && addr.saturating_sub(base) < c.len
                    })
                    .expect("free_lists slot must belong to a live arena chunk");
                let off = addr - (chunk.base as usize);
                unsafe { chunk.write_code(off, code, true, false) }
            } else {
                unsafe { write_code_wx(dst, code) }
            };
            if let Err(e) = write_res {
                self.free_lists[bucket].push(dst);
                return Err(e);
            }
            self.live_buckets.insert(dst as usize, bucket as u8);
            return Ok(dst as *const u8);
        }

        // 2. Bump-allocate a new size-class slot from the active slab chunk.
        let slot_align = slot_size.min(128).max(align);
        let need_new = self.chunks.last().is_none_or(|c| {
            let start = align_up(c.used, slot_align);
            start.saturating_add(slot_size) > c.len
        });
        if need_new {
            self.chunks.push(CodeChunk::alloc_raw(ARENA_CHUNK_SIZE)?);
        }
        let chunk = self.chunks.last_mut().unwrap();
        let start = align_up(chunk.used, slot_align);
        let dst = unsafe { chunk.base.add(start) };

        unsafe { chunk.write_code(start, code, in_batch, need_new)? };

        chunk.used = start + slot_size;
        self.live_buckets.insert(dst as usize, bucket as u8);
        Ok(dst as *const u8)
    }

    /// Reclaim a previously emitted raw code block:
    /// - Bucketed allocations (`<= 64 KiB`) are returned to their size-class
    ///   free list for immediate reuse by future compiles.
    /// - Large allocations (`> 64 KiB`) are immediately unmapped back to the OS.
    /// - Unknown, already-freed, or trampoline pointers are safely ignored.
    pub fn free_raw(&mut self, ptr: *const u8, _code_len: usize) -> bool {
        let addr = ptr as usize;
        if addr == 0 {
            return false;
        }
        if self.large_allocs.remove(&addr).is_some() {
            return true;
        }
        if let Some(bucket) = self.live_buckets.remove(&addr) {
            self.free_lists[bucket as usize].push(ptr as *mut u8);
            return true;
        }
        false
    }

    /// Copy `code` into an executable aligned slot, flush icache, and
    /// return the callable `NativeBlockFn` pointer.
    pub fn emit_code_aligned(
        &mut self,
        code: &[u8],
        align_log2: u8,
    ) -> Result<NativeBlockFn, WireError> {
        let ptr = self.emit_raw_aligned(code, align_log2)?;
        Ok(unsafe { std::mem::transmute::<*const u8, NativeBlockFn>(ptr) })
    }

    pub fn emit_code(&mut self, code: &[u8]) -> Result<NativeBlockFn, WireError> {
        self.emit_code_aligned(code, 4)
    }

    /// Reclaim a previously emitted `NativeBlockFn` code block.
    pub fn free_code(&mut self, func: NativeBlockFn, code_len: usize) -> bool {
        self.free_raw(func as *const u8, code_len)
    }

    /// Number of 4 MiB slab chunks currently mapped (excluding trampoline & large allocs).
    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Number of live dedicated large (`> 64 KiB`) OS mappings.
    #[inline]
    pub fn large_alloc_count(&self) -> usize {
        self.large_allocs.len()
    }

    /// Total number of currently live allocated code blocks (bucketed + large).
    #[inline]
    pub fn live_block_count(&self) -> usize {
        self.live_buckets.len() + self.large_allocs.len()
    }

    /// Total number of recycled slots sitting in free lists ready for reuse.
    #[inline]
    pub fn free_list_len(&self) -> usize {
        self.free_lists.iter().map(Vec::len).sum()
    }
}

