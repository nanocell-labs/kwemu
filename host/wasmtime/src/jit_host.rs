// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Wasmtime implementation of kwemu's `unkernel` JIT host ABI:
//! - `unkernel.kw_host_jit_caps() -> i32`
//! - `unkernel.kw_host_jit_compile(ptr: i64, len: i64, slot: i32, flags: i32) -> i32`
//! - `unkernel.kw_host_jit_free(slot: i32)`
//!
//! Supports Cranelift JIT, Winch FastJIT, and content-addressed AOT `.cwasm`
//! disk caching (`<cache_dir>/<engine_fingerprint>/<sha256>.cwasm`).

use crate::bg_aot::{
    AotPrefetcher, BgAotPool, engine_compat_key, fast_wasm_hash64, global_cwasm_pool,
};
use crate::engine::atomic_write;
use crate::hw_mmu::{HwMmuController, MMU_OP_DISCARD, discard_anonymous_range};
use kwemu_clif::{
    KWIR_MAGIC, NATIVE_XFER_LEN, NATIVE_XFER_WAYS, NativeBlockFn, NativeCtx, NativeJitCompiler,
    TailLink, native_xfer_set_idx,
};
use crate::super_aot::{InputModule, SuperModuleRuntime};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use wasmtime::error::Context;
use wasmtime::{
    Caller, Extern, Instance, Linker, Memory, Module, Ref, Result, StoreLimits, StoreLimitsBuilder,
    Table, TypedFunc, bail,
};

#[derive(Debug, Clone, Default, Serialize)]
pub struct JitStats {
    pub compiles: u64,
    pub frees: u64,
    pub failures: u64,
    pub bytes: u64,
    pub aot_cache_hits: u64,
    pub aot_cache_misses: u64,
    pub installed_end: u64,
    pub bg_aot_queued: u64,
    pub bg_aot_compiled: u64,
    pub bg_aot_cpu_ms: f64,
    pub bg_aot_drain_wait_ms: f64,
    pub super_aot_loaded: bool,
    pub super_aot_members: u64,
    pub super_aot_hits: u64,
    pub super_aot_misses: u64,
    pub super_aot_build_ms: f64,
    pub super_aot_cwasm_bytes: u64,
    pub ir_wire_compiles: u64,
    pub ir_wire_code_bytes: u64,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct TimingStats {
    pub harness_load_ns: u64,
    pub harness_instantiate_ns: u64,
    pub guest_run_ns: u64,
    pub jit_compile_ns: u64,
    pub jit_instantiate_ns: u64,
    pub jit_first_call_ns: u64,
    pub jit_serialize_ns: u64,
    pub jit_deserialize_ns: u64,
    pub ir_wire_compile_ns: u64,
    pub super_aot_load_ns: u64,
    pub super_aot_instantiate_ns: u64,
}

pub struct JitConfig {
    pub caps: u32,
    pub strict: bool,
    pub is_mem32: bool,
    pub aot_cache_dir: Option<PathBuf>,
    pub winch_to_aot_dir: Option<PathBuf>,
    pub guest_idx_path: Option<PathBuf>,
    pub aot_wasm_opt: bool,
    pub mmap_cache: bool,
    pub adaptive_cost: bool,
    pub dump_jit_dir: Option<PathBuf>,
    pub super_aot_collect: bool,
    pub native_tuning: kwemu_clif::NativeJitTuning,
}

/// Native-to-native cross-region `xfer` chaining, Software D-TLB, and
/// non-RO-sealed staleness check offsets registered once by `jitcore.applyCaps`
/// via `kw_host_jit_mmu(12/13/14/15, ...)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct KwirChainMeta {
    pub reg1: bool,
    pub reg2: bool,
    pub reg3: bool,
    pub reg4: bool,
    pub reg5: bool,
    pub xfer_off: usize,
    pub cur_slot_off: usize,
    pub cur_entry_off: usize,
    pub cur_off: usize,
    pub slot_ref_off: usize,
    pub grow_thresh_off: usize,
    pub hw_perm_off: usize,
    pub block_hits_off: usize,
    pub npool_max: usize,
    pub chain_grow_shift: u32,
    pub tlb_r_off: usize,
    pub tlb_w_off: usize,
    pub dtlb_len: usize,
    pub is_mem32: bool,
    pub block_op_off: usize,
    pub block_tgen_off: usize,
    pub tlb_x_off: usize,
    pub xtlb_sets: usize,
    pub sizeof_block: usize,
    pub sizeof_xtlb: usize,
    pub xtlb_gen_off: usize,
    pub xfer_epoch_off: usize,
}

/// Host-side dispatch table entry for a compiled native KWIR slot (indexed by
/// Wasm table slot `tidx`). Cleared on `kw_host_jit_free` for 100% SMC safety.
#[derive(Debug, Clone, Copy, Default)]
pub struct NativeSlotMeta {
    pub func: usize,
    pub n_insn: u16,
    pub is_region: bool,
    pub has_side_exit: bool,
    pub no_budget: bool,
    pub has_mem: bool,
    pub is_hw_mmu: bool,
    pub ro_sealed: bool,
    pub grow_scale: u32,
    pub max_block_off: u32,
    pub link_start: u32,
    pub link_end: u32,
}

/// Maximum guest file descriptor index accelerated by `DirectFdTable`.
pub const MAX_DIRECT_FDS: usize = 64;
/// Permission bit: guest `SYS_read` (63) fast-path allowed.
pub const DIRECT_FD_READ: u8 = 1 << 0;
/// Permission bit: guest `SYS_write` (64) fast-path allowed.
pub const DIRECT_FD_WRITE: u8 = 1 << 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(dead_code)]
pub enum DirectFdKind {
    #[default]
    None,
    GuestStdout,
    GuestStderr,
    HostFd(i32),
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DirectFdSlot {
    pub active: bool,
    pub kind: DirectFdKind,
    pub perms: u8,
}

/// Fixed-size O(1) direct FD table used by `kwir_fast_syscall` to service
/// zero-copy `SYS_read (63)` / `SYS_write (64)` directly in the host without
/// bouncing back through Wasm `harness_wasm.zig`.
#[derive(Debug, Clone)]
pub struct DirectFdTable {
    pub slots: [DirectFdSlot; MAX_DIRECT_FDS],
}

impl Default for DirectFdTable {
    fn default() -> Self {
        Self::new_harness_default()
    }
}

impl DirectFdTable {
    pub fn new_empty() -> Self {
        Self {
            slots: [DirectFdSlot::default(); MAX_DIRECT_FDS],
        }
    }

    pub fn new_harness_default() -> Self {
        let mut t = Self::new_empty();
        t.register_direct_fd(1, DirectFdKind::GuestStdout, DIRECT_FD_WRITE);
        t.register_direct_fd(2, DirectFdKind::GuestStderr, DIRECT_FD_WRITE);
        t
    }

    pub fn register_direct_fd(&mut self, fd: u32, kind: DirectFdKind, perms: u8) -> bool {
        let idx = fd as usize;
        if idx >= MAX_DIRECT_FDS || kind == DirectFdKind::None || perms == 0 {
            return false;
        }
        self.slots[idx] = DirectFdSlot {
            active: true,
            kind,
            perms,
        };
        true
    }

    pub fn invalidate_direct_fd(&mut self, fd: u32) {
        let idx = fd as usize;
        if idx < MAX_DIRECT_FDS {
            self.slots[idx] = DirectFdSlot::default();
        }
    }

    pub fn clear_direct_fds(&mut self) {
        self.slots.fill(DirectFdSlot::default());
    }
}

pub struct HostState {
    pub start_time: Instant,
    pub quiet_guest: bool,
    pub guest_stdout: Vec<u8>,
    pub guest_stderr: Vec<u8>,

    // Attached harness exports (populated right after harness instantiation).
    pub memory: Option<Memory>,
    pub guest_va: Option<Memory>,
    pub hw_mmu: Option<Arc<HwMmuController>>,
    pub table: Option<Table>,
    pub compile_hook: Option<TypedFunc<(), ()>>,
    pub compile_refuse: Option<TypedFunc<(), i32>>,

    // JIT host state.
    pub jit_cfg: JitConfig,
    pub bg_pool: Option<BgAotPool>,
    pub prefetcher: Option<AotPrefetcher>,
    pub super_rt: Option<SuperModuleRuntime>,
    pub super_collected: Vec<InputModule>,
    pub super_collected_set: HashSet<String>,
    pub recorded_hashes: Vec<String>,
    pub recorded_set: HashSet<String>,
    pub saved_slots: HashMap<u32, Ref>,
    /// Per-run lock-free content-addressed `Module` cache (SHA-256 -> `Module`)
    /// eliminating duplicate recompiles and duplicate mmap deserializations.
    pub local_modules: HashMap<[u8; 32], Module>,
    /// Per-run fast Winch deduplication cache keyed by 64-bit content hash +
    /// exact byte slice (`Arc<[u8]>` shared with `BgAotPool` zero-copy), capped
    /// to stay OOM-safe.
    pub winch_local_modules: HashMap<u64, Vec<(Arc<[u8]>, Module)>>,
    pub winch_local_bytes: usize,
    /// Active installed slot -> Wasm SHA-256 mapping for SMC-safe non-blocking
    /// background tier-up hot-swapping.
    pub slot_hashes: HashMap<u32, [u8; 32]>,
    /// Phase 2 direct `KWIR` v1/v2 -> Cranelift native JIT compiler (lazily initialized).
    pub native_jit: Option<NativeJitCompiler>,
    /// Host-side native KWIR slot table indexed by Wasm table `slot` (`tidx`)
    /// enabling direct Native-to-Native `xfer` chaining without returning to Wasm.
    pub native_slots: Vec<NativeSlotMeta>,
    /// Incoming direct-tail-call `TailLink` pointers targeting each Wasm table
    /// `slot` (`tidx`), cleared in O(incoming) on SMC / eviction (`handle_jit_free`).
    pub slot_incoming_links: HashMap<u32, Vec<usize>>,
    /// Per-vCPU 2048-entry direct-mapped `TailLink` cache probed inline on
    /// megamorphic `SharedPicExit` misses (when both PIC slots are full & miss).
    pub native_xfer: Box<[TailLink; NATIVE_XFER_LEN]>,
    /// Known live `v2` region targets (`pc -> (tidx, func, entry_m, eff_ninsn, slot_word)`)
    /// populated lazily from resolved `xfer` transitions so newly compiled closed
    /// `v2` regions can pre-link static `TailLink` edges immediately at compile time.
    pub known_targets: HashMap<u64, (u32, usize, u32, u32, u32)>,
    /// Reverse index `slot -> Vec<pc>` for O(1) SMC cleanup of `known_targets`.
    pub slot_known_pcs: HashMap<u32, Vec<u64>>,
    /// Reusable scratch buffer for single-pass TOCTOU-safe KWIR wire decoding
    /// (zero heap allocations per compile after warmup).
    pub kwir_scratch: Vec<u8>,
    /// Fast per-run content-addressed KWIR compile deduplication cache keyed by
    /// 64-bit content hash + exact wire bytes (capped to stay OOM-safe, with
    /// FIFO eviction releasing unreferenced blocks back to `NativeCodeArena`).
    pub kwir_cache: HashMap<u64, Vec<(Box<[u8]>, kwemu_clif::CompiledNativeBlock)>>,
    pub kwir_cache_order: VecDeque<(u64, usize)>,
    pub kwir_cache_bytes: usize,
    pub kwir_cache_max_bytes: usize,
    /// Reference counts `(refcount, code_len)` for live native blocks across
    /// active `native_slots` and `kwir_cache`. `NativeJitCompiler::free_block`
    /// is invoked ONLY when a block's refcount reaches 0 (zero UAF).
    pub native_block_refs: HashMap<usize, (u32, usize)>,
    /// Registered `jitcore.State` offsets for Native-to-Native `xfer` chaining.
    pub kwir_chain: KwirChainMeta,
    /// Last observed `cpu.priv.jit.xfer_epoch` (invalidates all patched
    /// `TailLink`s / `native_xfer` / `known_targets` whenever `setPgd` /
    /// `flushAll` / `flushRange` / `hostReset` increments the epoch).
    pub last_xfer_epoch: u64,
    pub has_xfer_epoch: bool,
    /// Direct FD fast-path table for zero-copy `SYS_read`/`SYS_write` from native KWIR.
    pub direct_fds: DirectFdTable,
    pub jit_stats: JitStats,
    pub timing: TimingStats,
    pub total_branch_hints: u64,
    pub limits: StoreLimits,
}

impl HostState {
    pub fn new(
        jit_cfg: JitConfig,
        bg_pool: Option<BgAotPool>,
        prefetcher: Option<AotPrefetcher>,
        quiet_guest: bool,
    ) -> Self {
        Self {
            start_time: Instant::now(),
            quiet_guest,
            guest_stdout: Vec::new(),
            guest_stderr: Vec::new(),
            memory: None,
            guest_va: None,
            hw_mmu: None,
            table: None,
            compile_hook: None,
            compile_refuse: None,
            jit_cfg,
            bg_pool,
            prefetcher,
            super_rt: None,
            super_collected: Vec::new(),
            super_collected_set: HashSet::new(),
            recorded_hashes: Vec::new(),
            recorded_set: HashSet::new(),
            saved_slots: HashMap::new(),
            local_modules: HashMap::new(),
            winch_local_modules: HashMap::new(),
            winch_local_bytes: 0,
            slot_hashes: HashMap::new(),
            native_jit: None,
            native_slots: Vec::new(),
            slot_incoming_links: HashMap::new(),
            native_xfer: vec![TailLink::default(); NATIVE_XFER_LEN]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            known_targets: HashMap::new(),
            slot_known_pcs: HashMap::new(),
            kwir_scratch: Vec::new(),
            kwir_cache: HashMap::new(),
            kwir_cache_order: VecDeque::new(),
            kwir_cache_bytes: 0,
            kwir_cache_max_bytes: 16 * 1024 * 1024,
            native_block_refs: HashMap::new(),
            kwir_chain: KwirChainMeta::default(),
            last_xfer_epoch: 0,
            has_xfer_epoch: false,
            direct_fds: DirectFdTable::new_harness_default(),
            jit_stats: JitStats::default(),
            timing: TimingStats::default(),
            total_branch_hints: 0,
            limits: StoreLimitsBuilder::new()
                .memory_size(usize::MAX)
                .instances(usize::MAX)
                .tables(usize::MAX)
                .memories(usize::MAX)
                .build(),
        }
    }

    pub fn record_hash(&mut self, hash: &str) {
        if self.jit_cfg.guest_idx_path.is_some() && self.recorded_set.insert(hash.to_string()) {
            self.recorded_hashes.push(hash.to_string());
        }
    }

    pub fn drain_bg_pool(&mut self) {
        if let Some(ref mut pf) = self.prefetcher {
            pf.stop_and_join();
        }
        let is_winch_to_aot = self.jit_cfg.winch_to_aot_dir.is_some();
        // For regular AOT runs, enqueue per-guest `.idx` manifest into the
        // background worker before draining so short cold runs avoid an extra
        // synchronous disk write. For `--winch-to-aot`, worker threads compute
        // the SHA-256 hashes off the foreground path, so collect & write `.idx`
        // right after draining.
        let mut sync_idx_write: Option<(PathBuf, Vec<u8>)> = None;
        if !is_winch_to_aot {
            if let Some(ref idx_path) = self.jit_cfg.guest_idx_path {
                if self.recorded_hashes.len() >= 4
                    && (!idx_path.exists() || self.jit_stats.aot_cache_misses > 0)
                {
                    let mut content = String::with_capacity(self.recorded_hashes.len() * 65);
                    for h in &self.recorded_hashes {
                        content.push_str(h);
                        content.push('\n');
                    }
                    if let Some(ref mut pool) = self.bg_pool {
                        pool.enqueue_write(content.into_bytes(), idx_path.clone());
                    } else {
                        sync_idx_write = Some((idx_path.clone(), content.into_bytes()));
                    }
                }
            }
        }
        if let Some(ref mut pool) = self.bg_pool {
            let s = pool.drain();
            self.jit_stats.bg_aot_queued = s.queued;
            self.jit_stats.bg_aot_compiled = s.compiled;
            self.jit_stats.bg_aot_cpu_ms = s.cpu_ns as f64 / 1e6;
            self.jit_stats.bg_aot_drain_wait_ms = s.drain_wait_ns as f64 / 1e6;
            // NOTE: Do NOT add background worker `s.cpu_ns` to foreground
            // `timing.jit_serialize_ns`: foreground serialization time is
            // strictly 0.0 ms when async background serialization is active.
            // Background CPU & post-run drain wait are already reported in
            // `bg_aot_cpu_ms` and `bg_aot_drain_wait_ms`.
            if is_winch_to_aot {
                let worker_hashes = pool.take_worker_recorded_hashes();
                if let Some(ref idx_path) = self.jit_cfg.guest_idx_path {
                    if worker_hashes.len() >= 4 {
                        let mut content = String::with_capacity(worker_hashes.len() * 65);
                        for h in &worker_hashes {
                            content.push_str(h);
                            content.push('\n');
                        }
                        sync_idx_write = Some((idx_path.clone(), content.into_bytes()));
                    }
                }
            }
        }
        if let Some((path, bytes)) = sync_idx_write {
            let _ = atomic_write(&path, &bytes);
        }
    }

    pub fn push_error(&mut self, msg: String) {
        if self.jit_stats.errors.len() < 20 {
            self.jit_stats.errors.push(msg);
        }
    }

    #[allow(dead_code)]
    pub fn register_direct_fd(&mut self, fd: u32, kind: DirectFdKind, perms: u8) -> bool {
        self.direct_fds.register_direct_fd(fd, kind, perms)
    }

    #[allow(dead_code)]
    pub fn invalidate_direct_fd(&mut self, fd: u32) {
        self.direct_fds.invalidate_direct_fd(fd);
    }

    #[allow(dead_code)]
    pub fn clear_direct_fds(&mut self) {
        self.direct_fds.clear_direct_fds();
    }
}

/// Register `env` and `unkernel` host imports on the given `Linker`.
pub fn register_host_imports(linker: &mut Linker<HostState>, has_unkernel: bool) -> Result<()> {
    linker.func_wrap(
        "env",
        "host_write",
        |mut caller: Caller<'_, HostState>, fd: i32, ptr: i64, len: i64| {
            let Some(memory) = caller.data().memory else {
                return;
            };
            let start = ptr as usize;
            let n = len as usize;
            let bytes = {
                let data = memory.data(&caller);
                let Some(slice) = data.get(start..start.saturating_add(n)) else {
                    return;
                };
                slice.to_vec()
            };
            let quiet = caller.data().quiet_guest;
            if fd == 2 {
                caller.data_mut().guest_stderr.extend_from_slice(&bytes);
                if !quiet {
                    let _ = std::io::stderr().write_all(&bytes);
                }
            } else {
                caller.data_mut().guest_stdout.extend_from_slice(&bytes);
                if !quiet {
                    let _ = std::io::stdout().write_all(&bytes);
                }
            }
        },
    )?;

    linker.func_wrap(
        "env",
        "host_now_ns",
        |caller: Caller<'_, HostState>| -> f64 {
            caller.data().start_time.elapsed().as_nanos() as f64
        },
    )?;

    if has_unkernel {
        linker.func_wrap(
            "unkernel",
            "kw_host_jit_caps",
            |caller: Caller<'_, HostState>| -> i32 { caller.data().jit_cfg.caps as i32 },
        )?;

        linker.func_wrap(
            "unkernel",
            "kw_host_jit_compile",
            |mut caller: Caller<'_, HostState>,
             ptr: i64,
             len: i64,
             slot: i32,
             flags: i32|
             -> i32 { handle_jit_compile(&mut caller, ptr, len, slot as u32, flags as u32) },
        )?;

        linker.func_wrap(
            "unkernel",
            "kw_host_jit_free",
            |mut caller: Caller<'_, HostState>, slot: i32| {
                handle_jit_free(&mut caller, slot as u32);
            },
        )?;

        linker.func_wrap(
            "unkernel",
            "kw_host_jit_mmu",
            |mut caller: Caller<'_, HostState>, op: i32, a: i64, b: i64, c: i64| -> i32 {
                let op_u32 = op as u32;
                if op_u32 == 12 {
                    let au = a as u64;
                    let bu = b as u64;
                    let cu = c as u64;
                    let m = &mut caller.data_mut().kwir_chain;
                    m.xfer_off = (au & 0xffff_ffff) as usize;
                    m.cur_slot_off = (au >> 32) as usize;
                    m.cur_entry_off = (bu & 0xffff_ffff) as usize;
                    m.cur_off = (bu >> 32) as usize;
                    m.slot_ref_off = (cu & 0xffff_ffff) as usize;
                    m.grow_thresh_off = (cu >> 32) as usize;
                    m.reg1 = true;
                    return 0;
                }
                if op_u32 == 13 {
                    let au = a as u64;
                    let bu = b as u64;
                    let m = &mut caller.data_mut().kwir_chain;
                    m.hw_perm_off = (au & 0xffff_ffff) as usize;
                    m.block_hits_off = (au >> 32) as usize;
                    m.npool_max = (bu & 0xffff_ffff) as usize;
                    m.chain_grow_shift = ((bu >> 32) as u32).min(16);
                    m.reg2 = true;
                    return 0;
                }
                if op_u32 == 14 {
                    let au = a as u64;
                    let bu = b as u64;
                    let m = &mut caller.data_mut().kwir_chain;
                    m.tlb_r_off = (au & 0xffff_ffff) as usize;
                    m.tlb_w_off = (au >> 32) as usize;
                    m.is_mem32 = (bu & 0xffff_ffff) != 0;
                    m.dtlb_len = (bu >> 32) as usize;
                    m.reg3 = true;
                    return 0;
                }
                if op_u32 == 15 {
                    let au = a as u64;
                    let bu = b as u64;
                    let cu = c as u64;
                    let block_op_off = (au & 0xffff_ffff) as usize;
                    let block_tgen_off = (au >> 32) as usize;
                    let tlb_x_off = (bu & 0xffff_ffff) as usize;
                    let xtlb_sets = (bu >> 32) as usize;
                    let sizeof_block = (cu & 0xffff) as usize;
                    let sizeof_xtlb = ((cu >> 16) & 0xffff) as usize;
                    let xtlb_gen_off = ((cu >> 32) & 0xffff) as usize;
                    if xtlb_sets > 0
                        && xtlb_sets.is_power_of_two()
                        && sizeof_block > 0
                        && sizeof_xtlb > 0
                        && block_op_off
                            .checked_add(4)
                            .is_some_and(|e| e <= sizeof_block)
                        && block_tgen_off
                            .checked_add(8)
                            .is_some_and(|e| e <= sizeof_block)
                        && xtlb_gen_off
                            .checked_add(8)
                            .is_some_and(|e| e <= sizeof_xtlb)
                    {
                        let m = &mut caller.data_mut().kwir_chain;
                        m.block_op_off = block_op_off;
                        m.block_tgen_off = block_tgen_off;
                        m.tlb_x_off = tlb_x_off;
                        m.xtlb_sets = xtlb_sets;
                        m.sizeof_block = sizeof_block;
                        m.sizeof_xtlb = sizeof_xtlb;
                        m.xtlb_gen_off = xtlb_gen_off;
                        m.reg4 = true;
                    }
                    return 0;
                }
                if op_u32 == 16 {
                    let st = caller.data_mut();
                    st.kwir_chain.xfer_epoch_off = a as usize;
                    st.kwir_chain.reg5 = true;
                    invalidate_all_tail_links(st);
                    st.has_xfer_epoch = false;
                    return 0;
                }
                if let Some(ctrl) = caller.data().hw_mmu.as_ref() {
                    return ctrl.handle_op(op_u32, a as u64, b as u64, c as u64);
                }
                if op_u32 == MMU_OP_DISCARD {
                    if let Some(mem) = caller.data().memory {
                        let data = mem.data(&caller);
                        return discard_anonymous_range(
                            data.as_ptr(),
                            data.len(),
                            a as u64,
                            b as u64,
                        );
                    }
                }
                0
            },
        )?;
    }

    Ok(())
}

fn handle_jit_compile(
    caller: &mut Caller<'_, HostState>,
    ptr: i64,
    len: i64,
    slot: u32,
    flags: u32,
) -> i32 {
    // Honor unit test compile refusal hook if present.
    if let Some(refuse_fn) = caller.data().compile_refuse.clone() {
        match refuse_fn.call(&mut *caller, ()) {
            Ok(r) if r != 0 => return -1,
            Ok(_) => {}
            Err(e) => {
                caller
                    .data_mut()
                    .push_error(format!("compile_refuse trap: {e}"));
                return -1;
            }
        }
    }

    let (memory, table) = match (caller.data().memory, caller.data().table) {
        (Some(m), Some(t)) => (m, t),
        _ => {
            caller.data_mut().jit_stats.failures += 1;
            caller
                .data_mut()
                .push_error("missing memory or __indirect_function_table export".into());
            return -1;
        }
    };

    let start = ptr as usize;
    let byte_len = len as usize;
    let Some(end) = start.checked_add(byte_len) else {
        caller.data_mut().jit_stats.failures += 1;
        caller
            .data_mut()
            .push_error(format!("pointer overflow for slot {slot}"));
        return -1;
    };

    // Phase 2 fast path: detect `KWIR` v1 direct SSA IR stream ("KWIR" magic)
    // and compile directly via `cranelift-codegen` into our executable native
    // arena, bypassing Wasm validation, FuncTranslator, `.cwasm` ELF packaging,
    // and `Instance::new`.
    let is_kwir = {
        let data = memory.data(&*caller);
        match data.get(start..end) {
            Some(slice) => {
                slice.len() >= 4
                    && u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) == KWIR_MAGIC
            }
            None => {
                caller.data_mut().jit_stats.failures += 1;
                caller.data_mut().push_error(format!(
                    "module slice out of bounds (slot {slot}, ptr={ptr}, len={len})"
                ));
                return -1;
            }
        }
    };
    if is_kwir {
        return handle_kwir_compile(caller, memory, table, start, end, slot, flags);
    }

    // Fast-path: operate directly on Wasm linear memory slice with zero extra
    // Vec copies when strict/dump aren't enabled.
    let need_bytes_upfront =
        caller.data().jit_cfg.strict || caller.data().jit_cfg.dump_jit_dir.is_some();

    // Super-Module AOT fast path & cold-run collection:
    // 1. Always clear any previous Super-Module witness global bound to `slot`
    //    before reinstalling (100% SMC / overwrite safety).
    let prev_super_global = caller
        .data_mut()
        .super_rt
        .as_mut()
        .and_then(|s| s.slot_to_global.remove(&slot));
    if let Some(old_g) = prev_super_global {
        if matches!(old_g.get(&mut *caller), wasmtime::Val::I32(v) if v == slot as i32) {
            let _ = old_g.set(&mut *caller, wasmtime::Val::I32(0));
        }
    }

    // 2. If a Super-Module is loaded, try O(1) SHA-256 lookup before touching
    //    individual `.cwasm` files or compiling.
    if caller.data().super_rt.is_some() {
        let hash = {
            let data = memory.data(&*caller);
            let Some(slice) = data.get(start..end) else {
                caller.data_mut().jit_stats.failures += 1;
                caller.data_mut().push_error(format!(
                    "module slice out of bounds (slot {slot}, ptr={ptr}, len={len})"
                ));
                return -1;
            };
            hex::encode(Sha256::digest(slice))
        };

        if let Some(dump_dir) = caller.data().jit_cfg.dump_jit_dir.clone() {
            let bytes = {
                let data = memory.data(&*caller);
                data.get(start..end).map(|s| s.to_vec())
            };
            if let Some(bytes) = bytes {
                let idx = caller.data().jit_stats.compiles;
                let _ = std::fs::create_dir_all(&dump_dir);
                let _ = std::fs::write(dump_dir.join(format!("{idx:04}.wasm")), &bytes);
            }
        }

        let hit = caller
            .data()
            .super_rt
            .as_ref()
            .and_then(|s| s.entries.get(&hash).cloned());
        if let Some((_member_idx, f_func, g_tidx)) = hit {
            caller.data_mut().record_hash(&hash);
            if caller.data().saved_slots.contains_key(&slot) {
                if caller.data().jit_cfg.strict {
                    caller
                        .data_mut()
                        .push_error(format!("compile into installed slot {slot}"));
                }
            } else {
                match table.get(&mut *caller, slot as u64) {
                    Some(old) => {
                        caller.data_mut().saved_slots.insert(slot, old);
                    }
                    None => {
                        caller.data_mut().jit_stats.failures += 1;
                        caller
                            .data_mut()
                            .push_error(format!("table slot {slot} out of bounds"));
                        return -1;
                    }
                }
            }

            if let Err(e) = table.set(&mut *caller, slot as u64, Ref::Func(Some(f_func))) {
                caller.data_mut().jit_stats.failures += 1;
                caller
                    .data_mut()
                    .push_error(format!("table.set failed (slot {slot}): {e}"));
                return -1;
            }
            invalidate_native_slot(caller.data_mut(), slot);
            if slot > 0 && slot <= i32::MAX as u32 {
                if g_tidx
                    .set(&mut *caller, wasmtime::Val::I32(slot as i32))
                    .is_ok()
                {
                    if let Some(ref mut srt) = caller.data_mut().super_rt {
                        srt.slot_to_global.insert(slot, g_tidx);
                    }
                }
            }

            if caller.data().jit_cfg.strict {
                if flags & 1 == 0 {
                    caller
                        .data_mut()
                        .push_error(format!("compile without flags bit 0 (slot {slot})"));
                } else {
                    match f_func.typed::<(i64, i64, i64, i64), i64>(&*caller) {
                        Ok(typed_f) => match typed_f.call(&mut *caller, (0, 0, 0, 0)) {
                            Ok(0) => {}
                            Ok(other) => {
                                caller.data_mut().push_error(format!(
                                    "f(0, 0, 0, 0) returned {other}, expected 0 (slot {slot})"
                                ));
                            }
                            Err(e) => {
                                caller.data_mut().push_error(format!(
                                    "f(0, 0, 0, 0) trapped (slot {slot}): {e}"
                                ));
                            }
                        },
                        Err(e) => {
                            caller
                                .data_mut()
                                .push_error(format!("f signature mismatch (slot {slot}): {e}"));
                        }
                    }
                }
            }

            caller.data_mut().jit_stats.compiles += 1;
            caller.data_mut().jit_stats.bytes += byte_len as u64;
            caller.data_mut().jit_stats.aot_cache_hits += 1;
            caller.data_mut().jit_stats.super_aot_hits += 1;

            if let Some(hook) = caller.data().compile_hook.clone() {
                if let Err(e) = hook.call(&mut *caller, ()) {
                    caller
                        .data_mut()
                        .push_error(format!("compile_hook trap: {e}"));
                }
            }

            if caller.data().jit_cfg.adaptive_cost {
                return 1;
            }
            return 0;
        } else {
            caller.data_mut().jit_stats.super_aot_misses += 1;
        }
    }

    // 3. Cold `--super-aot` collection: retain unique Wasm micro-modules in memory
    //    so `run_guest` links and precompiles 1 unified Super-Module at end of run.
    if caller.data().jit_cfg.super_aot_collect {
        let collected_opt = {
            let data = memory.data(&*caller);
            data.get(start..end).map(|slice| {
                let hash = hex::encode(Sha256::digest(slice));
                (hash, slice)
            })
        };
        if let Some((hash, slice)) = collected_opt {
            if !caller.data().super_collected_set.contains(&hash) {
                let bytes = slice.to_vec();
                let cidx = caller.data().jit_stats.compiles as usize;
                let st = caller.data_mut();
                st.super_collected_set.insert(hash.clone());
                st.super_collected.push(InputModule {
                    sha256: hash,
                    wasm_bytes: bytes,
                    compile_idx: cidx,
                });
            }
        }
    }

    // Non-blocking poll for completed background tier-up `.cwasm` modules
    // (1 relaxed atomic load when empty -> ~0.5 ns overhead; zero stalls).
    if caller
        .data()
        .bg_pool
        .as_ref()
        .is_some_and(BgAotPool::has_ready)
    {
        poll_ready_tierups(caller, memory, table);
    }

    let engine = caller.engine().clone();
    let cache_dir = caller.data().jit_cfg.aot_cache_dir.clone();
    let winch_to_aot_dir = caller.data().jit_cfg.winch_to_aot_dir.clone();

    let (module, was_cache_hit, compile_ns, module_sha256) = if !need_bytes_upfront {
        if let Some(w2a_dir) = winch_to_aot_dir {
            // Winch -> AOT fast path: fast 64-bit content hash + exact byte
            // comparison deduplicates repeated Winch compiles & duplicate
            // background Cranelift enqueues with ZERO foreground SHA-256 and
            // ZERO extra byte copies (shared `Arc<[u8]>`).
            let (fast_h, cached_hit) = {
                let data = memory.data(&*caller);
                let Some(slice) = data.get(start..end) else {
                    caller.data_mut().jit_stats.failures += 1;
                    caller.data_mut().push_error(format!(
                        "module slice out of bounds (slot {slot}, ptr={ptr}, len={len})"
                    ));
                    return -1;
                };
                let fh = fast_wasm_hash64(slice);
                let hit = caller
                    .data()
                    .winch_local_modules
                    .get(&fh)
                    .and_then(|bucket| {
                        bucket
                            .iter()
                            .find(|(b, _)| &**b == slice)
                            .map(|(_, m)| m.clone())
                    });
                (fh, hit)
            };
            if let Some(m) = cached_hit {
                (m, true, 0u64, None)
            } else {
                let wasm_arc: Arc<[u8]> = {
                    let data = memory.data(&*caller);
                    match data.get(start..end) {
                        Some(slice) => Arc::from(slice),
                        None => {
                            caller.data_mut().jit_stats.failures += 1;
                            caller.data_mut().push_error(format!(
                                "module slice out of bounds (slot {slot}, ptr={ptr}, len={len})"
                            ));
                            return -1;
                        }
                    }
                };
                let is_mem32 = caller.data().jit_cfg.is_mem32;
                if let Some(ref mut pool) = caller.data_mut().bg_pool {
                    pool.enqueue_compile_raw_arc(Arc::clone(&wasm_arc), w2a_dir, is_mem32);
                }
                let t_comp = Instant::now();
                let res = Module::new(&engine, &wasm_arc);
                let comp_ns = t_comp.elapsed().as_nanos() as u64;
                match res {
                    Ok(m) => {
                        let st = caller.data_mut();
                        st.timing.jit_compile_ns += comp_ns;
                        // Keep bounded in-process Winch dedup cache (<= 8 MiB).
                        const MAX_WINCH_LOCAL_BYTES: usize = 8 * 1024 * 1024;
                        if st.winch_local_bytes.saturating_add(wasm_arc.len())
                            <= MAX_WINCH_LOCAL_BYTES
                        {
                            st.winch_local_bytes += wasm_arc.len();
                            st.winch_local_modules
                                .entry(fast_h)
                                .or_default()
                                .push((wasm_arc, m.clone()));
                        }
                        (m, false, comp_ns, None)
                    }
                    Err(e) => {
                        caller.data_mut().jit_stats.failures += 1;
                        caller.data_mut().push_error(format!(
                            "compile failed (slot {slot}, {byte_len} bytes): {e:#}"
                        ));
                        return -1;
                    }
                }
            }
        } else if let Some(ref dir) = cache_dir {
            let digest: [u8; 32] = {
                let data = memory.data(&*caller);
                let Some(slice) = data.get(start..end) else {
                    caller.data_mut().jit_stats.failures += 1;
                    caller.data_mut().push_error(format!(
                        "module slice out of bounds (slot {slot}, ptr={ptr}, len={len})"
                    ));
                    return -1;
                };
                Sha256::digest(slice).into()
            };
            let hash = hex::encode(digest);
            // 1. Lock-free per-run in-process hit (~20 ns, zero syscalls).
            if let Some(m) = caller.data().local_modules.get(&digest).cloned() {
                caller.data_mut().record_hash(&hash);
                caller.data_mut().jit_stats.aot_cache_hits += 1;
                (m, true, 0u64, Some(digest))
            } else if let Some(m) = global_cwasm_pool().get_for_engine(&engine, digest) {
                // 2. Global content-addressed in-process pool hit (zero disk I/O).
                let st = caller.data_mut();
                st.local_modules.insert(digest, m.clone());
                st.record_hash(&hash);
                st.jit_stats.aot_cache_hits += 1;
                (m, true, 0u64, Some(digest))
            } else {
                let cwasm_path = dir.join(format!("{hash}.cwasm"));
                let use_mmap = caller.data().jit_cfg.mmap_cache;
                let t_deser = Instant::now();
                let prefetched = caller
                    .data()
                    .prefetcher
                    .as_ref()
                    .and_then(|pf| pf.take(&hash));
                let loaded = if prefetched.is_some() {
                    prefetched
                } else if use_mmap {
                    // SAFETY: `.cwasm` files in our engine-fingerprinted cache directory
                    // are produced by this exact Wasmtime engine and written atomically.
                    unsafe { Module::deserialize_file(&engine, &cwasm_path) }.ok()
                } else if cwasm_path.exists() {
                    std::fs::read(&cwasm_path)
                        .ok()
                        .and_then(|b| unsafe { Module::deserialize(&engine, &b) }.ok())
                } else {
                    None
                };
                caller.data_mut().record_hash(&hash);
                if let Some(m) = loaded {
                    let dt = t_deser.elapsed().as_nanos() as u64;
                    let st = caller.data_mut();
                    st.timing.jit_deserialize_ns += dt;
                    st.jit_stats.aot_cache_hits += 1;
                    st.local_modules.insert(digest, m.clone());
                    global_cwasm_pool().insert_module(&engine, digest, m.clone());
                    (m, true, 0u64, Some(digest))
                } else {
                    let t_comp = Instant::now();
                    let need_opt_copy = caller.data().jit_cfg.aot_wasm_opt;
                    let (mod_res, opt_bytes) = {
                        let data = memory.data(&*caller);
                        match data.get(start..end) {
                            Some(slice) => {
                                let m = Module::new(&engine, slice);
                                let ob = if need_opt_copy && m.is_ok() {
                                    Some(slice.to_vec())
                                } else {
                                    None
                                };
                                (m, ob)
                            }
                            None => {
                                caller.data_mut().jit_stats.failures += 1;
                                caller.data_mut().push_error(format!(
                                    "module slice out of bounds (slot {slot}, ptr={ptr}, len={len})"
                                ));
                                return -1;
                            }
                        }
                    };
                    let comp_ns = t_comp.elapsed().as_nanos() as u64;
                    let module = match mod_res {
                        Ok(m) => m,
                        Err(e) => {
                            caller.data_mut().jit_stats.failures += 1;
                            caller.data_mut().push_error(format!(
                                "compile failed (slot {slot}, {byte_len} bytes): {e:#}"
                            ));
                            return -1;
                        }
                    };
                    let compat_hash = engine_compat_key(&engine);
                    {
                        let st = caller.data_mut();
                        st.timing.jit_compile_ns += comp_ns;
                        st.jit_stats.aot_cache_misses += 1;
                        st.local_modules.insert(digest, module.clone());
                    }
                    global_cwasm_pool().insert_module(&engine, digest, module.clone());
                    let is_mem32 = caller.data().jit_cfg.is_mem32;
                    if let Some(ref mut pool) = caller.data_mut().bg_pool {
                        if let Some(ob) = opt_bytes {
                            pool.enqueue_compile_with_hash(
                                ob,
                                Some(module.clone()),
                                cwasm_path,
                                is_mem32,
                                digest,
                                compat_hash,
                            );
                        } else {
                            pool.enqueue_serialize_with_hash(
                                module.clone(),
                                cwasm_path,
                                digest,
                                compat_hash,
                            );
                        }
                    } else {
                        let t_ser = Instant::now();
                        match module
                            .serialize()
                            .context("Module::serialize failed for AOT cache")
                            .and_then(|s| {
                                atomic_write(&cwasm_path, &s)?;
                                Ok(s)
                            }) {
                            Ok(s) => {
                                caller.data_mut().timing.jit_serialize_ns +=
                                    t_ser.elapsed().as_nanos() as u64;
                                global_cwasm_pool().insert_cwasm(
                                    compat_hash,
                                    digest,
                                    Arc::new(s),
                                    Some(module.clone()),
                                );
                            }
                            Err(e) => {
                                caller.data_mut().jit_stats.failures += 1;
                                caller.data_mut().push_error(format!(
                                    "serialize failed (slot {slot}, {byte_len} bytes): {e:#}"
                                ));
                                return -1;
                            }
                        }
                    }
                    (module, false, comp_ns, Some(digest))
                }
            }
        } else {
            // Plain Winch / Cranelift JIT: zero-copy compile directly from Wasm linear memory.
            let t_comp = Instant::now();
            let res = {
                let data = memory.data(&*caller);
                match data.get(start..end) {
                    Some(slice) => Module::new(&engine, slice),
                    None => {
                        caller.data_mut().jit_stats.failures += 1;
                        caller.data_mut().push_error(format!(
                            "module slice out of bounds (slot {slot}, ptr={ptr}, len={len})"
                        ));
                        return -1;
                    }
                }
            };
            let comp_ns = t_comp.elapsed().as_nanos() as u64;
            match res {
                Ok(m) => {
                    caller.data_mut().timing.jit_compile_ns += comp_ns;
                    (m, false, comp_ns, None)
                }
                Err(e) => {
                    caller.data_mut().jit_stats.failures += 1;
                    caller.data_mut().push_error(format!(
                        "compile failed (slot {slot}, {byte_len} bytes): {e:#}"
                    ));
                    return -1;
                }
            }
        }
    } else {
        let bytes = {
            let data = memory.data(&*caller);
            match data.get(start..end) {
                Some(slice) => slice.to_vec(),
                None => {
                    caller.data_mut().jit_stats.failures += 1;
                    caller.data_mut().push_error(format!(
                        "module slice out of bounds (slot {slot}, ptr={ptr}, len={len})"
                    ));
                    return -1;
                }
            }
        };

        if let Some(dump_dir) = caller.data().jit_cfg.dump_jit_dir.clone() {
            let idx = caller.data().jit_stats.compiles;
            let _ = std::fs::create_dir_all(&dump_dir);
            let path = dump_dir.join(format!("{idx:04}.wasm"));
            let _ = std::fs::write(path, &bytes);
        }

        // Validate & count branch hints in strict mode (unit tests).
        if caller.data().jit_cfg.strict {
            match count_branch_hints(&bytes) {
                Ok(h) => caller.data_mut().total_branch_hints += h,
                Err(e) => {
                    caller.data_mut().jit_stats.failures += 1;
                    caller.data_mut().push_error(format!(
                        "branch hint validation failed (slot {slot}): {e}"
                    ));
                    return -1;
                }
            }
        }

        match compile_or_load_module(&engine, &bytes, cache_dir.as_deref(), caller) {
            Ok((m, hit, cns, sha)) => (m, hit, cns, sha),
            Err(e) => {
                caller.data_mut().jit_stats.failures += 1;
                caller.data_mut().push_error(format!(
                    "compile failed (slot {slot}, {byte_len} bytes): {e:#}"
                ));
                return -1;
            }
        }
    };

    // Match imports dynamically (`env.memory`, optional `env.guest_va`, optional
    // `env.table`) on the stack with zero heap allocation.
    let guest_va = caller.data().guest_va;
    let mut imports_buf: [Extern; 3] = [
        Extern::Memory(memory),
        Extern::Memory(memory),
        Extern::Memory(memory),
    ];
    let mut n_imports = 0usize;
    for imp in module.imports() {
        if n_imports >= imports_buf.len() {
            caller.data_mut().jit_stats.failures += 1;
            caller.data_mut().push_error(format!(
                "too many JIT module imports (slot {slot})"
            ));
            return -1;
        }
        match (imp.module(), imp.name()) {
            ("env", "memory") => {
                imports_buf[n_imports] = Extern::Memory(memory);
                n_imports += 1;
            }
            ("env", "guest_va") => {
                let Some(mem1) = guest_va else {
                    caller.data_mut().jit_stats.failures += 1;
                    caller.data_mut().push_error(format!(
                        "JIT module imports env.guest_va but hardware MMU aperture is not active (slot {slot})"
                    ));
                    return -1;
                };
                imports_buf[n_imports] = Extern::Memory(mem1);
                n_imports += 1;
            }
            ("env", "table") => {
                imports_buf[n_imports] = Extern::Table(table);
                n_imports += 1;
            }
            (m, n) => {
                caller.data_mut().jit_stats.failures += 1;
                caller.data_mut().push_error(format!(
                    "unexpected JIT module import {m}.{n} (slot {slot})"
                ));
                return -1;
            }
        }
    }

    let t_inst = Instant::now();
    let inst = match Instance::new(&mut *caller, &module, &imports_buf[..n_imports]) {
        Ok(i) => i,
        Err(e) => {
            caller.data_mut().jit_stats.failures += 1;
            caller.data_mut().push_error(format!(
                "instantiate failed (slot {slot}, {byte_len} bytes): {e:#}"
            ));
            return -1;
        }
    };
    caller.data_mut().timing.jit_instantiate_ns += t_inst.elapsed().as_nanos() as u64;

    let Some(f_func) = inst.get_func(&mut *caller, "f") else {
        caller.data_mut().jit_stats.failures += 1;
        caller
            .data_mut()
            .push_error(format!("missing export 'f' (slot {slot})"));
        return -1;
    };

    if caller.data().saved_slots.contains_key(&slot) {
        if caller.data().jit_cfg.strict {
            caller
                .data_mut()
                .push_error(format!("compile into installed slot {slot}"));
        }
    } else {
        match table.get(&mut *caller, slot as u64) {
            Some(old) => {
                caller.data_mut().saved_slots.insert(slot, old);
            }
            None => {
                invalidate_native_slot(caller.data_mut(), slot);
                caller.data_mut().jit_stats.failures += 1;
                caller
                    .data_mut()
                    .push_error(format!("table slot {slot} out of bounds"));
                return -1;
            }
        }
    }

    if let Err(e) = table.set(&mut *caller, slot as u64, Ref::Func(Some(f_func))) {
        invalidate_native_slot(caller.data_mut(), slot);
        caller.data_mut().jit_stats.failures += 1;
        caller
            .data_mut()
            .push_error(format!("table.set failed (slot {slot}): {e}"));
        return -1;
    }
    invalidate_native_slot(caller.data_mut(), slot);
    if let Some(sha) = module_sha256 {
        caller.data_mut().slot_hashes.insert(slot, sha);
    } else {
        caller.data_mut().slot_hashes.remove(&slot);
    }

    // flags bit 0 (`compile_warm`): Wasmtime compiles eagerly before `Instance::new`,
    // so only run the `f(0, 0, 0, 0) == 0` contract check in strict (unit test) mode.
    if caller.data().jit_cfg.strict {
        if flags & 1 == 0 {
            caller
                .data_mut()
                .push_error(format!("compile without flags bit 0 (slot {slot})"));
        } else {
            let t_call = Instant::now();
            match f_func.typed::<(i64, i64, i64, i64), i64>(&*caller) {
                Ok(typed_f) => match typed_f.call(&mut *caller, (0, 0, 0, 0)) {
                    Ok(0) => {}
                    Ok(other) => {
                        caller.data_mut().push_error(format!(
                            "f(0, 0, 0, 0) returned {other}, expected 0 (slot {slot})"
                        ));
                    }
                    Err(e) => {
                        caller
                            .data_mut()
                            .push_error(format!("f(0, 0, 0, 0) trapped (slot {slot}): {e}"));
                    }
                },
                Err(e) => {
                    caller
                        .data_mut()
                        .push_error(format!("f signature mismatch (slot {slot}): {e}"));
                }
            }
            caller.data_mut().timing.jit_first_call_ns += t_call.elapsed().as_nanos() as u64;
        }
    }

    caller.data_mut().jit_stats.compiles += 1;
    caller.data_mut().jit_stats.bytes += byte_len as u64;

    if let Some(hook) = caller.data().compile_hook.clone() {
        if let Err(e) = hook.call(&mut *caller, ()) {
            caller
                .data_mut()
                .push_error(format!("compile_hook trap: {e}"));
        }
    }

    // Optional adaptive costShift signal (see `src/emu/jitcore.zig`):
    // return 2 (2x compile threshold) when JIT compiles are slow (>180 us/KiB),
    // or 1 (reset to 1x) when fast / AOT cache hit.
    if caller.data().jit_cfg.adaptive_cost {
        if was_cache_hit {
            return 1;
        }
        let us_per_kib = (compile_ns as f64 / 1000.0) / ((byte_len.max(1) as f64) / 1024.0);
        if us_per_kib > 180.0 {
            return 2;
        }
        return 1;
    }

    0
}

/// Non-blocking hot-swap of completed background tier-up `.cwasm` modules
/// (e.g. `wasm-opt -O3` Cranelift upgrades) into currently-active table slots.
/// Preserves full SMC / eviction safety by checking `slot_hashes` before
/// replacing any slot.
fn poll_ready_tierups(caller: &mut Caller<'_, HostState>, memory: Memory, table: Table) {
    let ready = match caller.data().bg_pool.as_ref() {
        Some(pool) => pool.try_drain_ready(),
        None => return,
    };
    if ready.is_empty() {
        return;
    }
    let fg_engine = caller.engine().clone();
    let fg_compat = engine_compat_key(&fg_engine);
    let guest_va = caller.data().guest_va;

    for item in ready {
        if item.compat_hash != fg_compat {
            continue;
        }
        let matching_slots: Vec<u32> = caller
            .data()
            .slot_hashes
            .iter()
            .filter_map(|(&slot, &sha)| (sha == item.sha256).then_some(slot))
            .collect();
        let module = match item.module {
            Some(m) if wasmtime::Engine::same(&fg_engine, m.engine()) => m,
            _ => {
                // SAFETY: `ReadyTierUp` `.cwasm` bytes were produced in-process
                // by an engine with matching `precompile_compatibility_hash()`.
                match unsafe { Module::deserialize(&fg_engine, item.cwasm_bytes.as_slice()) } {
                    Ok(m) => m,
                    Err(_) => continue,
                }
            }
        };
        caller
            .data_mut()
            .local_modules
            .insert(item.sha256, module.clone());
        global_cwasm_pool().insert_module(&fg_engine, item.sha256, module.clone());

        if matching_slots.is_empty() {
            continue;
        }
        let mut imports_buf: [Extern; 3] = [
            Extern::Memory(memory),
            Extern::Memory(memory),
            Extern::Memory(memory),
        ];
        let mut n_imports = 0usize;
        let mut imports_ok = true;
        for imp in module.imports() {
            if n_imports >= imports_buf.len() {
                imports_ok = false;
                break;
            }
            match (imp.module(), imp.name()) {
                ("env", "memory") => {
                    imports_buf[n_imports] = Extern::Memory(memory);
                    n_imports += 1;
                }
                ("env", "guest_va") => {
                    let Some(mem1) = guest_va else {
                        imports_ok = false;
                        break;
                    };
                    imports_buf[n_imports] = Extern::Memory(mem1);
                    n_imports += 1;
                }
                ("env", "table") => {
                    imports_buf[n_imports] = Extern::Table(table);
                    n_imports += 1;
                }
                _ => {
                    imports_ok = false;
                    break;
                }
            }
        }
        if !imports_ok {
            continue;
        }
        let Ok(inst) = Instance::new(&mut *caller, &module, &imports_buf[..n_imports]) else {
            continue;
        };
        let Some(f_func) = inst.get_func(&mut *caller, "f") else {
            continue;
        };
        for slot in matching_slots {
            if caller.data().slot_hashes.get(&slot) == Some(&item.sha256) {
                let _ = table.set(&mut *caller, slot as u64, Ref::Func(Some(f_func)));
            }
        }
    }
}

fn compile_or_load_module(
    engine: &wasmtime::Engine,
    wasm_bytes: &[u8],
    cache_dir: Option<&std::path::Path>,
    caller: &mut Caller<'_, HostState>,
) -> Result<(Module, bool, u64, Option<[u8; 32]>)> {
    // Winch -> AOT background precompilation path (when strict/dump is active).
    if let Some(winch_aot_dir) = caller.data().jit_cfg.winch_to_aot_dir.clone() {
        let fast_h = fast_wasm_hash64(wasm_bytes);
        if let Some(m) = caller
            .data()
            .winch_local_modules
            .get(&fast_h)
            .and_then(|bucket| {
                bucket
                    .iter()
                    .find(|(b, _)| &**b == wasm_bytes)
                    .map(|(_, m)| m.clone())
            })
        {
            return Ok((m, true, 0, None));
        }
        let is_mem32 = caller.data().jit_cfg.is_mem32;
        let wasm_arc: Arc<[u8]> = Arc::from(wasm_bytes);
        if let Some(ref mut pool) = caller.data_mut().bg_pool {
            pool.enqueue_compile_raw_arc(Arc::clone(&wasm_arc), winch_aot_dir, is_mem32);
        }
        let t_comp = Instant::now();
        let module = Module::new(engine, &wasm_arc)?;
        let comp_ns = t_comp.elapsed().as_nanos() as u64;
        let st = caller.data_mut();
        st.timing.jit_compile_ns += comp_ns;
        const MAX_WINCH_LOCAL_BYTES: usize = 8 * 1024 * 1024;
        if st.winch_local_bytes.saturating_add(wasm_arc.len()) <= MAX_WINCH_LOCAL_BYTES {
            st.winch_local_bytes += wasm_arc.len();
            st.winch_local_modules
                .entry(fast_h)
                .or_default()
                .push((wasm_arc, module.clone()));
        }
        return Ok((module, false, comp_ns, None));
    }

    if let Some(dir) = cache_dir {
        let digest: [u8; 32] = Sha256::digest(wasm_bytes).into();
        let hash = hex::encode(digest);
        if let Some(m) = caller.data().local_modules.get(&digest).cloned() {
            caller.data_mut().record_hash(&hash);
            caller.data_mut().jit_stats.aot_cache_hits += 1;
            return Ok((m, true, 0, Some(digest)));
        }
        if let Some(m) = global_cwasm_pool().get_for_engine(engine, digest) {
            let st = caller.data_mut();
            st.local_modules.insert(digest, m.clone());
            st.record_hash(&hash);
            st.jit_stats.aot_cache_hits += 1;
            return Ok((m, true, 0, Some(digest)));
        }
        let cwasm_path = dir.join(format!("{hash}.cwasm"));
        let use_mmap = caller.data().jit_cfg.mmap_cache;

        let t_deser = Instant::now();
        let loaded = if use_mmap {
            // Zero-copy mmap directly from `.cwasm` on disk (skips stat, heap copy,
            // memcpy, and icache flush).
            // SAFETY: `.cwasm` files in our engine-fingerprinted cache directory
            // are produced by this exact Wasmtime engine and written atomically.
            unsafe { Module::deserialize_file(engine, &cwasm_path) }.ok()
        } else if cwasm_path.exists() {
            std::fs::read(&cwasm_path)
                .ok()
                .and_then(|bytes| unsafe { Module::deserialize(engine, &bytes) }.ok())
        } else {
            None
        };

        caller.data_mut().record_hash(&hash);
        if let Some(module) = loaded {
            let dt = t_deser.elapsed().as_nanos() as u64;
            let st = caller.data_mut();
            st.timing.jit_deserialize_ns += dt;
            st.jit_stats.aot_cache_hits += 1;
            st.local_modules.insert(digest, module.clone());
            global_cwasm_pool().insert_module(engine, digest, module.clone());
            return Ok((module, true, 0, Some(digest)));
        }

        let t_comp = Instant::now();
        let module = Module::new(engine, wasm_bytes)?;
        let comp_ns = t_comp.elapsed().as_nanos() as u64;
        let compat_hash = engine_compat_key(engine);
        {
            let st = caller.data_mut();
            st.timing.jit_compile_ns += comp_ns;
            st.jit_stats.aot_cache_misses += 1;
            st.local_modules.insert(digest, module.clone());
        }
        global_cwasm_pool().insert_module(engine, digest, module.clone());

        let use_wasm_opt = caller.data().jit_cfg.aot_wasm_opt;
        let is_mem32 = caller.data().jit_cfg.is_mem32;
        if let Some(ref mut pool) = caller.data_mut().bg_pool {
            if use_wasm_opt {
                pool.enqueue_compile_with_hash(
                    wasm_bytes.to_vec(),
                    Some(module.clone()),
                    cwasm_path,
                    is_mem32,
                    digest,
                    compat_hash,
                );
            } else {
                pool.enqueue_serialize_with_hash(module.clone(), cwasm_path, digest, compat_hash);
            }
        } else {
            let t_ser = Instant::now();
            let serialized = module
                .serialize()
                .context("Module::serialize failed for AOT cache")?;
            atomic_write(&cwasm_path, &serialized)?;
            caller.data_mut().timing.jit_serialize_ns += t_ser.elapsed().as_nanos() as u64;
            global_cwasm_pool().insert_cwasm(
                compat_hash,
                digest,
                Arc::new(serialized),
                Some(module.clone()),
            );
        }
        Ok((module, false, comp_ns, Some(digest)))
    } else {
        let t_comp = Instant::now();
        let module = Module::new(engine, wasm_bytes)?;
        let comp_ns = t_comp.elapsed().as_nanos() as u64;
        caller.data_mut().timing.jit_compile_ns += comp_ns;
        Ok((module, false, comp_ns, None))
    }
}

#[repr(C)]
struct SyscallFastHostCtx {
    guest_stdout: *mut Vec<u8>,
    guest_stderr: *mut Vec<u8>,
    quiet_guest: bool,
    start_time: Instant,
    direct_fds: *const DirectFdTable,
    is_mem32: bool,
}

#[cfg(unix)]
unsafe extern "C" {
    #[link_name = "read"]
    fn posix_read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
    #[link_name = "write"]
    fn posix_write(fd: i32, buf: *const std::ffi::c_void, count: usize) -> isize;
}

#[inline]
unsafe fn kwir_guest_hw_slice_mut(
    ctx: &NativeCtx,
    va: u64,
    len: usize,
    req_bit: u8,
) -> Option<*mut u8> {
    if ctx.hw_perm_ptr.is_null() || ctx.guest_va_ptr.is_null() || len == 0 {
        return None;
    }
    let end = va.checked_add(len as u64)?;
    if end > ctx.hw_va_limit {
        return None;
    }
    let first_vpn = (va >> 12) as usize;
    let last_vpn = ((end - 1) >> 12) as usize;
    for vpn in first_vpn..=last_vpn {
        if (unsafe { *ctx.hw_perm_ptr.add(vpn) } & req_bit) == 0 {
            return None;
        }
    }
    Some(unsafe { ctx.guest_va_ptr.add(va as usize) })
}

#[inline]
unsafe fn kwir_guest_sw_chunks(
    ctx: &NativeCtx,
    va: u64,
    len: usize,
    is_write: bool,
    is_mem32: bool,
    out: &mut [(*mut u8, usize); 17],
) -> Option<usize> {
    let tlb_ptr = if is_write {
        ctx.tlb_w_ptr
    } else {
        ctx.tlb_r_ptr
    };
    if tlb_ptr.is_null() || ctx.mem0_ptr.is_null() || len == 0 || len > 65536 {
        return None;
    }
    let mem0_len = ctx.mem0_safe_limit.saturating_add(16);
    let mut rem = len;
    let mut cur_va = va;
    let mut n = 0usize;
    while rem > 0 {
        if n >= out.len() {
            return None;
        }
        let page_rem = (4096 - (cur_va & 0xfff)) as usize;
        let chunk = rem.min(page_rem);
        let vpn = cur_va >> 12;
        let byte_off = (((cur_va >> 8) ^ ((cur_va >> 15) & 0x3f000)) & 0x3fff0) as usize;
        let entry = unsafe { tlb_ptr.add(byte_off) };
        let tag = u64::from_le(unsafe { std::ptr::read_unaligned(entry as *const u64) });
        if tag != vpn {
            return None;
        }
        let host_off = if is_mem32 {
            u32::from_le(unsafe { std::ptr::read_unaligned(entry.add(8) as *const u32) })
                .wrapping_add(cur_va as u32) as u64
        } else {
            u64::from_le(unsafe { std::ptr::read_unaligned(entry.add(8) as *const u64) })
                .wrapping_add(cur_va)
        };
        if host_off
            .checked_add(chunk as u64)
            .is_none_or(|e| e > mem0_len)
        {
            return None;
        }
        out[n] = (unsafe { ctx.mem0_ptr.add(host_off as usize) }, chunk);
        n += 1;
        cur_va = cur_va.checked_add(chunk as u64)?;
        rem -= chunk;
    }
    Some(n)
}

/// C-ABI host syscall fast-path invoked directly from native `KWIR` `TermSvc`
/// (returns `1` when handled directly with `x[0]` updated, or `0` to fall back
/// cleanly through `CODE_SYSCALL` to `harness_wasm.zig`).
///
/// Only accelerates syscalls whose behavior is 100% bit-for-bit identical to
/// `src/emu/harness.zig`!
unsafe extern "C" fn kwir_fast_syscall(ctx_ptr: *mut NativeCtx) -> i32 {
    if ctx_ptr.is_null() {
        return 0;
    }
    let ctx = unsafe { &*ctx_ptr };
    if ctx.x_ptr.is_null() || ctx.syscall_host_data.is_null() {
        return 0;
    }
    if !ctx.irqp_ptr.is_null()
        && u32::from_le(unsafe { std::ptr::read_unaligned(ctx.irqp_ptr as *const u32) }) != 0
    {
        return 0;
    }
    let host_ctx = unsafe { &*(ctx.syscall_host_data as *const SyscallFastHostCtx) };
    let regs = ctx.x_ptr as *mut u64;
    let nr = u64::from_le(unsafe { std::ptr::read_unaligned(regs.add(8)) });

    match nr {
        // `getpid` (172), `gettid` (178) -> 1 (matches `harness.zig`)
        172 | 178 => {
            unsafe {
                std::ptr::write_unaligned(regs.add(0), 1u64.to_le());
            }
            1
        }
        // `sched_yield` (124), `getppid` (173), `getuid/euid/gid/egid` (174..=177) -> 0
        124 | 173..=177 => {
            unsafe {
                std::ptr::write_unaligned(regs.add(0), 0u64.to_le());
            }
            1
        }
        // `clock_gettime` (113): writes `{ tv_sec, tv_nsec }` to `x[1]` using host `start_time`
        113 => {
            let tp_va = u64::from_le(unsafe { std::ptr::read_unaligned(regs.add(1)) });
            if tp_va == 0 {
                return 0;
            }
            let dst = if let Some(p) = unsafe { kwir_guest_hw_slice_mut(ctx, tp_va, 16, 0x02) } {
                p
            } else {
                let mut chunks = [(std::ptr::null_mut(), 0usize); 17];
                let Some(n) =
                    (unsafe { kwir_guest_sw_chunks(ctx, tp_va, 16, true, host_ctx.is_mem32, &mut chunks) })
                else {
                    return 0;
                };
                if n != 1 {
                    return 0;
                }
                chunks[0].0
            };
            let ns = host_ctx.start_time.elapsed().as_nanos() as u64;
            let sec = ns / 1_000_000_000;
            let nsec = ns % 1_000_000_000;
            unsafe {
                std::ptr::write_unaligned(dst as *mut u64, sec.to_le());
                std::ptr::write_unaligned(dst.add(8) as *mut u64, nsec.to_le());
                std::ptr::write_unaligned(regs.add(0), 0u64.to_le());
            }
            1
        }
        // `SYS_write` (64) via `DirectFdTable` (zero-copy!)
        64 => {
            let fd = u64::from_le(unsafe { std::ptr::read_unaligned(regs.add(0)) });
            if fd >= MAX_DIRECT_FDS as u64 {
                return 0;
            }
            let slot = unsafe { (*host_ctx.direct_fds).slots[fd as usize] };
            if !slot.active || (slot.perms & DIRECT_FD_WRITE) == 0 {
                return 0;
            }
            let buf_va = u64::from_le(unsafe { std::ptr::read_unaligned(regs.add(1)) });
            let count_u64 = u64::from_le(unsafe { std::ptr::read_unaligned(regs.add(2)) });
            if count_u64 == 0 {
                unsafe {
                    std::ptr::write_unaligned(regs.add(0), 0u64.to_le());
                }
                return 1;
            }
            if count_u64 > 65536 {
                return 0;
            }
            let count = count_u64 as usize;

            let mut chunks = [(std::ptr::null_mut(), 0usize); 17];
            let n_chunks = if let Some(p) =
                unsafe { kwir_guest_hw_slice_mut(ctx, buf_va, count, 0x01) }
            {
                chunks[0] = (p, count);
                1usize
            } else {
                let Some(n) = (unsafe {
                    kwir_guest_sw_chunks(ctx, buf_va, count, false, host_ctx.is_mem32, &mut chunks)
                }) else {
                    return 0;
                };
                n
            };

            match slot.kind {
                DirectFdKind::GuestStdout => {
                    let out = unsafe { &mut *host_ctx.guest_stdout };
                    for &(ptr, len) in &chunks[..n_chunks] {
                        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
                        out.extend_from_slice(slice);
                        if !host_ctx.quiet_guest {
                            let _ = std::io::stdout().write_all(slice);
                        }
                    }
                    unsafe {
                        std::ptr::write_unaligned(regs.add(0), count_u64.to_le());
                    }
                    1
                }
                DirectFdKind::GuestStderr => {
                    let err = unsafe { &mut *host_ctx.guest_stderr };
                    for &(ptr, len) in &chunks[..n_chunks] {
                        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
                        err.extend_from_slice(slice);
                        if !host_ctx.quiet_guest {
                            let _ = std::io::stderr().write_all(slice);
                        }
                    }
                    unsafe {
                        std::ptr::write_unaligned(regs.add(0), count_u64.to_le());
                    }
                    1
                }
                DirectFdKind::HostFd(hfd) => {
                    #[cfg(unix)]
                    {
                        if n_chunks != 1 {
                            return 0;
                        }
                        let (ptr, len) = chunks[0];
                        let written =
                            unsafe { posix_write(hfd, ptr as *const std::ffi::c_void, len) };
                        if written < 0 {
                            return 0;
                        }
                        unsafe {
                            std::ptr::write_unaligned(regs.add(0), (written as u64).to_le());
                        }
                        1
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = hfd;
                        0
                    }
                }
                DirectFdKind::None => 0,
            }
        }
        // `SYS_read` (63) via `DirectFdTable` (`HostFd` non-blocking zero-copy!)
        63 => {
            let fd = u64::from_le(unsafe { std::ptr::read_unaligned(regs.add(0)) });
            if fd >= MAX_DIRECT_FDS as u64 {
                return 0;
            }
            let slot = unsafe { (*host_ctx.direct_fds).slots[fd as usize] };
            if !slot.active || (slot.perms & DIRECT_FD_READ) == 0 {
                return 0;
            }
            let DirectFdKind::HostFd(hfd) = slot.kind else {
                return 0;
            };
            let buf_va = u64::from_le(unsafe { std::ptr::read_unaligned(regs.add(1)) });
            let count_u64 = u64::from_le(unsafe { std::ptr::read_unaligned(regs.add(2)) });
            if count_u64 == 0 {
                unsafe {
                    std::ptr::write_unaligned(regs.add(0), 0u64.to_le());
                }
                return 1;
            }
            if count_u64 > 65536 {
                return 0;
            }
            let count = count_u64 as usize;

            let dst = if let Some(p) = unsafe { kwir_guest_hw_slice_mut(ctx, buf_va, count, 0x02) }
            {
                p
            } else {
                let mut chunks = [(std::ptr::null_mut(), 0usize); 17];
                let Some(n) = (unsafe {
                    kwir_guest_sw_chunks(ctx, buf_va, count, true, host_ctx.is_mem32, &mut chunks)
                }) else {
                    return 0;
                };
                if n != 1 {
                    return 0;
                }
                chunks[0].0
            };

            #[cfg(unix)]
            {
                let got = unsafe { posix_read(hfd, dst as *mut std::ffi::c_void, count) };
                if got < 0 {
                    return 0;
                }
                unsafe {
                    std::ptr::write_unaligned(regs.add(0), (got as u64).to_le());
                }
                1
            }
            #[cfg(not(unix))]
            {
                let _ = (hfd, dst);
                0
            }
        }
        _ => 0,
    }
}

#[inline]
fn kwir_grow_scale(wire_len: usize, n_members: u16) -> u32 {
    let kb = ((wire_len >> 10) as u32).max(1);
    let extra_shift = if n_members >= 16 {
        2
    } else if n_members >= 6 {
        1
    } else {
        0
    };
    kb.saturating_mul(1u32 << extra_shift)
}

fn handle_kwir_compile(
    caller: &mut Caller<'_, HostState>,
    memory: Memory,
    table: Table,
    start: usize,
    end: usize,
    slot: u32,
    flags: u32,
) -> i32 {
    // Clear any previous Super-Module witness global bound to `slot`.
    let prev_super_global = caller
        .data_mut()
        .super_rt
        .as_mut()
        .and_then(|s| s.slot_to_global.remove(&slot));
    if let Some(old_g) = prev_super_global {
        if matches!(old_g.get(&mut *caller), wasmtime::Val::I32(v) if v == slot as i32) {
            let _ = old_g.set(&mut *caller, wasmtime::Val::I32(0));
        }
    }

    // Single-pass copy out of Wasm memory into reusable scratch buffer
    // (zero heap allocation after warmup; TOCTOU-safe).
    let wire_len = {
        let (mem_data, host) = memory.data_and_store_mut(&mut *caller);
        let Some(slice) = mem_data.get(start..end) else {
            host.jit_stats.failures += 1;
            host.push_error(format!("KWIR slice out of bounds (slot {slot})"));
            return -1;
        };
        host.kwir_scratch.clear();
        host.kwir_scratch.extend_from_slice(slice);
        host.kwir_scratch.len()
    };

    if let Some(dump_dir) = caller.data().jit_cfg.dump_jit_dir.clone() {
        let idx = caller.data().jit_stats.compiles;
        let _ = std::fs::create_dir_all(&dump_dir);
        let _ = std::fs::write(
            dump_dir.join(format!("{idx:04}.kwir")),
            &caller.data().kwir_scratch,
        );
    }

    let fast_h = fast_wasm_hash64(&caller.data().kwir_scratch);
    let cached_blk = {
        let st = caller.data();
        st.kwir_cache.get(&fast_h).and_then(|bucket| {
            bucket
                .iter()
                .find(|(b, _)| &**b == st.kwir_scratch.as_slice())
                .map(|(_, blk)| *blk)
        })
    };

    let (compiled_blk, comp_ns, was_cache_hit) = if let Some(blk) = cached_blk {
        // Clear any previously patched outgoing `TailLink`s on cached reuse so
        // open-region growth accounting (`own_slot < 0x8000`) is preserved.
        if let Some(ref mut nj) = caller.data_mut().native_jit {
            nj.clear_link_range(blk.link_start, blk.link_end);
        }
        (blk, 0u64, true)
    } else {
        if caller.data().native_jit.is_none() {
            let mut tuning = caller.data().jit_cfg.native_tuning;
            tuning.full_hw_perm = true;
            tuning.va_limit_is_4gib = true;
            match NativeJitCompiler::with_tuning(tuning) {
                Ok(c) => caller.data_mut().native_jit = Some(c),
                Err(e) => {
                    caller.data_mut().jit_stats.failures += 1;
                    caller
                        .data_mut()
                        .push_error(format!("NativeJitCompiler init failed: {e}"));
                    return -1;
                }
            }
        }

        let st = caller.data_mut();
        let t_comp = Instant::now();
        let compiled = st
            .native_jit
            .as_mut()
            .unwrap()
            .compile_kwir(&st.kwir_scratch);
        let comp_ns = t_comp.elapsed().as_nanos() as u64;

        match compiled {
            Ok(res) => {
                let wire_sz = st.kwir_scratch.len();
                let max_bytes = st.kwir_cache_max_bytes;
                if max_bytes > 0 && wire_sz <= max_bytes {
                    while st.kwir_cache_bytes.saturating_add(wire_sz) > max_bytes {
                        let Some((old_h, old_fn)) = st.kwir_cache_order.pop_front() else {
                            break;
                        };
                        let mut removed_len = 0usize;
                        let mut remove_bucket = false;
                        if let Some(bucket) = st.kwir_cache.get_mut(&old_h) {
                            if let Some(pos) =
                                bucket.iter().position(|(_, b)| b.func as usize == old_fn)
                            {
                                let (old_bytes, _) = bucket.swap_remove(pos);
                                removed_len = old_bytes.len();
                                remove_bucket = bucket.is_empty();
                            }
                        }
                        if remove_bucket {
                            st.kwir_cache.remove(&old_h);
                        }
                        st.kwir_cache_bytes = st.kwir_cache_bytes.saturating_sub(removed_len);
                        release_native_block(st, old_fn);
                    }
                    st.kwir_cache_bytes += wire_sz;
                    let boxed: Box<[u8]> = st.kwir_scratch.as_slice().into();
                    let fn_addr = res.func as usize;
                    st.kwir_cache
                        .entry(fast_h)
                        .or_default()
                        .push((boxed, res));
                    st.kwir_cache_order.push_back((fast_h, fn_addr));
                    retain_native_block(st, fn_addr, res.code_len);
                }
                (res, comp_ns, false)
            }
            Err(e) => {
                st.jit_stats.failures += 1;
                st.push_error(format!("KWIR compile failed (slot {slot}): {e}"));
                return -1;
            }
        }
    };
    let native_fn = compiled_blk.func;
    let (tail_entry, cold_sw_probe_fn, cold_sw_straddle_fn) = {
        let nj = caller
            .data()
            .native_jit
            .as_ref()
            .expect("native_jit initialized");
        (
            nj.entry_trampoline(),
            nj.cold_sw_probe_fn(),
            nj.cold_sw_straddle_fn(),
        )
    };
    let code_len = compiled_blk.code_len;
    let has_mem = compiled_blk.has_mem;
    let is_hw_mmu = compiled_blk.is_hw_mmu;
    let is_self_loop = compiled_blk.is_self_loop;
    let is_region = compiled_blk.is_region;
    let blk_has_side_exit = compiled_blk.has_side_exit;
    let blk_n_insn = compiled_blk.n_insn;
    let blk_no_budget = compiled_blk.no_budget;
    let blk_ro_sealed = compiled_blk.ro_sealed;
    let blk_grow_scale = kwir_grow_scale(wire_len, compiled_blk.n_members);
    let blk_max_block_off = compiled_blk.max_block_off;
    let hw_perm_off = compiled_blk.hw_perm_off as usize;
    let cur_entry_off = compiled_blk.cur_entry_off as usize;
    let cur_off = compiled_blk.cur_off as usize;
    let link_start = compiled_blk.link_start;
    let link_end = compiled_blk.link_end;

    // Retain the new block BEFORE invalidating the previous slot so replacing a
    // slot with the same cached `native_fn` never drops its refcount to 0, then
    // register the new native slot metadata for direct chaining & TailLink patching.
    {
        let st = caller.data_mut();
        retain_native_block(st, native_fn as usize, code_len);
        invalidate_native_slot(st, slot);
        let slots = &mut st.native_slots;
        let sidx = slot as usize;
        if sidx >= slots.len() {
            slots.resize(sidx + 1, NativeSlotMeta::default());
        }
        slots[sidx] = NativeSlotMeta {
            func: native_fn as usize,
            n_insn: blk_n_insn,
            is_region,
            has_side_exit: blk_has_side_exit,
            no_budget: blk_no_budget,
            has_mem,
            is_hw_mmu,
            ro_sealed: blk_ro_sealed,
            grow_scale: blk_grow_scale,
            max_block_off: blk_max_block_off,
            link_start,
            link_end,
        };
        if is_region
            && compiled_blk.n_members >= 32
            && link_start < link_end
            && !st.known_targets.is_empty()
        {
            let known = &st.known_targets;
            let patched = st
                .native_jit
                .as_mut()
                .expect("native_jit initialized")
                .prelink_range(link_start, link_end, |pc| known.get(&pc).copied());
            for (tidx, lptr) in patched {
                let v = st.slot_incoming_links.entry(tidx).or_default();
                if !v.contains(&lptr) {
                    v.push(lptr);
                }
            }
        }
    }

    static ZERO_IRQ_HOST: u32 = 0;

    let f_func = wasmtime::Func::wrap(
        &mut *caller,
        move |mut inner: Caller<'_, HostState>, x: i64, cpu: i64, irqp: i64, jl: i64| -> i64 {
            if cpu == 0 {
                return 0;
            }
            let Some(mem) = inner.data().memory else {
                return 0;
            };
            let chain = inner.data().kwir_chain;
            let chain_ready = chain.reg1 && chain.reg2;
            let gva_mem = if (has_mem && is_hw_mmu) || chain_ready {
                inner.data().guest_va
            } else {
                None
            };

            let (gva_ptr, gva_len) = if let Some(gm) = gva_mem {
                let gd = gm.data_mut(&mut inner);
                (gd.as_mut_ptr(), gd.len() as u64)
            } else {
                (std::ptr::null_mut(), 0u64)
            };

            let x_off = x as usize;
            let cpu_off = cpu as usize;
            let (data, host) = mem.data_and_store_mut(&mut inner);
            let data_len = data.len();
            if chain.reg5 {
                if let Some(ep_off) = cpu_off
                    .checked_add(chain.xfer_epoch_off)
                    .filter(|o| o.checked_add(8).is_some_and(|e| e <= data_len))
                {
                    let cur_epoch =
                        u64::from_le_bytes(data[ep_off..ep_off + 8].try_into().unwrap());
                    if !host.has_xfer_epoch || host.last_xfer_epoch != cur_epoch {
                        if host.has_xfer_epoch {
                            invalidate_all_tail_links(host);
                        }
                        host.last_xfer_epoch = cur_epoch;
                        host.has_xfer_epoch = true;
                    }
                }
            }
            let (slots_ptr, slots_len) =
                (host.native_slots.as_ptr(), host.native_slots.len());
            // Cover full `struct kw_regs` (x[0..31] + sp + pc + nzcv/fpcr/fpsr + tpidr + v[0..31] = 800B).
            if x_off.checked_add(800).is_none_or(|e| e > data_len) {
                return 0;
            }
            let mem0_ptr = data.as_mut_ptr();
            let mem0_safe_limit = data_len.saturating_sub(16) as u64;
            let x_ptr = unsafe { mem0_ptr.add(x_off) };

            let mut host_syscall_ctx = SyscallFastHostCtx {
                guest_stdout: &raw mut host.guest_stdout,
                guest_stderr: &raw mut host.guest_stderr,
                quiet_guest: host.quiet_guest,
                start_time: host.start_time,
                direct_fds: &raw const host.direct_fds,
                is_mem32: chain.is_mem32,
            };

            let (tlb_r_ptr, tlb_w_ptr) = if chain.reg3 && chain.dtlb_len == 16384 {
                let dtlb_bytes = chain.dtlb_len.saturating_mul(16);
                let r_ok = cpu_off
                    .checked_add(chain.tlb_r_off)
                    .and_then(|o| o.checked_add(dtlb_bytes).map(|e| (o, e)))
                    .filter(|&(_, e)| e <= data_len);
                let w_ok = cpu_off
                    .checked_add(chain.tlb_w_off)
                    .and_then(|o| o.checked_add(dtlb_bytes).map(|e| (o, e)))
                    .filter(|&(_, e)| e <= data_len);
                match (r_ok, w_ok) {
                    (Some((ro, _)), Some((wo, _))) => unsafe {
                        (data.as_ptr().add(ro), data.as_ptr().add(wo))
                    },
                    _ => (std::ptr::null(), std::ptr::null()),
                }
            } else {
                (std::ptr::null(), std::ptr::null())
            };

            let eff_hw_perm_off = if hw_perm_off != 0 {
                hw_perm_off
            } else if chain_ready {
                chain.hw_perm_off
            } else {
                0
            };

            const HW_PERM_FULL_BYTES: usize = (1 << 20) + 2;
            let (hw_perm_ptr, hw_va_limit) = if eff_hw_perm_off != 0 && gva_len >= (1u64 << 32) {
                if let Some(meta_off) = cpu_off.checked_add(eff_hw_perm_off) {
                    if let Some(meta_end) = meta_off.checked_add(16) {
                        if meta_end <= data_len {
                            let perm_base = u64::from_le_bytes(
                                data[meta_off..meta_off + 8].try_into().unwrap(),
                            ) as usize;
                            let va_lim = u64::from_le_bytes(
                                data[meta_off + 8..meta_off + 16].try_into().unwrap(),
                            );
                            if perm_base != 0
                                && va_lim == (1u64 << 32)
                                && perm_base
                                    .checked_add(HW_PERM_FULL_BYTES)
                                    .is_some_and(|pe| pe <= data_len)
                            {
                                (unsafe { data.as_ptr().add(perm_base) }, va_lim)
                            } else {
                                (std::ptr::null(), 0)
                            }
                        } else {
                            (std::ptr::null(), 0)
                        }
                    } else {
                        (std::ptr::null(), 0)
                    }
                } else {
                    (std::ptr::null(), 0)
                }
            } else {
                (std::ptr::null(), 0)
            };

            if has_mem {
                let mem_ok = if is_hw_mmu {
                    !hw_perm_ptr.is_null()
                } else {
                    !tlb_r_ptr.is_null() && !tlb_w_ptr.is_null()
                };
                if !mem_ok {
                    return (jl << 8) | 0;
                }
            }

            let cpu_rem_len = data_len.saturating_sub(cpu_off);
            let non_ro_setup = if chain.reg4 && cpu_off <= data_len {
                let xtlb_bytes = chain
                    .xtlb_sets
                    .checked_mul(2)
                    .and_then(|n| n.checked_mul(chain.sizeof_xtlb));
                xtlb_bytes.and_then(|xb| {
                    cpu_off
                        .checked_add(chain.tlb_x_off)
                        .filter(|o| o.checked_add(xb).is_some_and(|e| e <= data_len))
                        .map(|xo| unsafe {
                            (
                                data.as_ptr().add(cpu_off),
                                data.as_ptr().add(xo),
                                (chain.xtlb_sets - 1) as u64,
                                (chain.block_op_off as u64) | ((chain.block_tgen_off as u64) << 32),
                                (chain.sizeof_xtlb as u64) | ((chain.xtlb_gen_off as u64) << 32),
                                chain.sizeof_block,
                            )
                        })
                })
            } else {
                None
            };

            if chain.reg4 && non_ro_setup.is_none() {
                return (jl << 8) | 66;
            }
            if is_region && !blk_ro_sealed {
                let ok = non_ro_setup.is_some_and(|(_, _, _, _, _, sb)| {
                    (blk_max_block_off as usize)
                        .checked_add(sb)
                        .is_some_and(|e| e <= cpu_rem_len)
                });
                if !ok {
                    return (jl << 8) | 66;
                }
            }

            let irqp_ptr = if (is_self_loop || is_region || chain_ready) && irqp != 0 {
                let ip_off = irqp as usize;
                if ip_off.checked_add(4).is_some_and(|e| e <= data_len) {
                    unsafe { data.as_ptr().add(ip_off) }
                } else {
                    (&raw const ZERO_IRQ_HOST) as *const u8
                }
            } else {
                (&raw const ZERO_IRQ_HOST) as *const u8
            };

            let eff_ce_off = if is_region {
                cur_entry_off
            } else {
                chain.cur_entry_off
            };
            let eff_cur_off = if is_region { cur_off } else { chain.cur_off };

            let (init_cur_entry, init_cur_ptr, cur_entry_ptr) = if is_region || chain_ready {
                let ce_off = match cpu_off.checked_add(eff_ce_off) {
                    Some(o) if o.checked_add(4).is_some_and(|e| e <= data_len) => o,
                    _ => return (jl << 8) | 66,
                };
                let c_off = match cpu_off.checked_add(eff_cur_off) {
                    Some(o) if o.checked_add(8).is_some_and(|e| e <= data_len) => o,
                    _ => return (jl << 8) | 66,
                };
                let ce = u32::from_le_bytes(data[ce_off..ce_off + 4].try_into().unwrap());
                let cp = unsafe { data.as_mut_ptr().add(c_off) as *mut i64 };
                let cep = unsafe { data.as_mut_ptr().add(ce_off) as *mut u32 };
                (ce, cp, cep)
            } else {
                (0u32, std::ptr::null_mut(), std::ptr::null_mut())
            };

            // Validate `xfer` + `cur_slot` + `slot_ref` + `grow_threshold` bounds once
            // before entering the Native-to-Native cross-region chaining loop.
            const XFER_BYTES: usize = 2048 * 2 * 16; // 64 KiB
            let chain_ptrs = if chain_ready && !init_cur_ptr.is_null() && slots_len > 0 {
                let xfer_ok = cpu_off
                    .checked_add(chain.xfer_off)
                    .and_then(|o| o.checked_add(XFER_BYTES).map(|e| (o, e)))
                    .filter(|&(_, e)| e <= data_len);
                let cslot_ok = cpu_off
                    .checked_add(chain.cur_slot_off)
                    .and_then(|o| o.checked_add(4).map(|e| (o, e)))
                    .filter(|&(_, e)| e <= data_len);
                let sref_ok = cpu_off
                    .checked_add(chain.slot_ref_off)
                    .and_then(|o| o.checked_add(chain.npool_max).map(|e| (o, e)))
                    .filter(|&(_, e)| e <= data_len);
                let gth_ok = cpu_off
                    .checked_add(chain.grow_thresh_off)
                    .and_then(|o| o.checked_add(4).map(|e| (o, e)))
                    .filter(|&(_, e)| e <= data_len);
                match (xfer_ok, cslot_ok, sref_ok, gth_ok) {
                    (Some((xo, _)), Some((cso, _)), Some((sro, _)), Some((gto, _))) => unsafe {
                        let base = data.as_mut_ptr();
                        Some((
                            base.add(cpu_off),
                            base.add(xo) as *const u8,
                            base.add(cso) as *mut u32,
                            base.add(sro),
                            base.add(gto) as *const u32,
                        ))
                    },
                    _ => None,
                }
            } else {
                None
            };

            let Some((cpu_ptr, xfer_ptr, cur_slot_ptr, slot_ref_ptr, grow_thresh_ptr)) = chain_ptrs
            else {
                let mut ctx = NativeCtx::new_fast(
                    x_ptr,
                    gva_ptr,
                    hw_perm_ptr,
                    hw_va_limit,
                    irqp_ptr,
                    init_cur_entry,
                    0,
                    init_cur_ptr,
                    cur_entry_ptr,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    cpu as u64,
                    mem0_ptr,
                    mem0_safe_limit,
                    tlb_r_ptr,
                    tlb_w_ptr,
                    native_fn as usize,
                );
                if let Some((cp, txp, xmask, op_tgen, stride_gen, _)) = non_ro_setup {
                    ctx.cpu_ptr = cp;
                    ctx.tlb_x_ptr = txp;
                    ctx.xtlb_set_mask = xmask;
                    ctx.block_op_tgen_off = op_tgen;
                    ctx.xtlb_stride_gen = stride_gen;
                }
                ctx.syscall_fast_fn = kwir_fast_syscall as *const () as usize;
                ctx.syscall_host_data =
                    (&raw mut host_syscall_ctx) as *mut std::ffi::c_void;
                ctx.set_cold_helpers(cold_sw_probe_fn, cold_sw_straddle_fn);
                return unsafe {
                    tail_entry(native_fn, &mut ctx as *mut NativeCtx, jl, init_cur_entry)
                };
            };

            let native_xfer_ptr: *mut TailLink = host.native_xfer.as_mut_ptr();
            let mut ctx = NativeCtx::new_fast(
                x_ptr,
                gva_ptr,
                hw_perm_ptr,
                hw_va_limit,
                irqp_ptr,
                init_cur_entry,
                chain.npool_max as u32,
                init_cur_ptr,
                cur_entry_ptr,
                cur_slot_ptr,
                slot_ref_ptr,
                cpu as u64,
                mem0_ptr,
                mem0_safe_limit,
                tlb_r_ptr,
                tlb_w_ptr,
                native_fn as usize,
            );
            if let Some((cp, txp, xmask, op_tgen, stride_gen, _)) = non_ro_setup {
                ctx.cpu_ptr = cp;
                ctx.tlb_x_ptr = txp;
                ctx.xtlb_set_mask = xmask;
                ctx.block_op_tgen_off = op_tgen;
                ctx.xtlb_stride_gen = stride_gen;
            }
            ctx.syscall_fast_fn = kwir_fast_syscall as *const () as usize;
            ctx.syscall_host_data = (&raw mut host_syscall_ctx) as *mut std::ffi::c_void;
            ctx.native_xfer_ptr = native_xfer_ptr as *const TailLink;
            ctx.set_cold_helpers(cold_sw_probe_fn, cold_sw_straddle_fn);

            let mut cur_fn = native_fn;
            let mut cur_is_region = is_region;
            let mut cur_n_insn = blk_n_insn;
            let mut cur_no_budget = blk_no_budget;
            let mut cur_grow_scale = blk_grow_scale;
            let mut cur_jl = jl;

            // Stack-resident buffers of newly patched `(target_tidx, link_ptr)`
            // and newly discovered `(pc, tidx, func, entry_m, eff_ninsn, slot_word)`
            // flushed into `HostState` once `data` borrow ends (zero heap allocs in hot loop).
            let mut new_links: [(u32, usize); 16] = [(0, 0); 16];
            let mut n_new_links: usize = 0;
            let mut new_known: [(u64, u32, usize, u32, u32, u32); 16] = [(0, 0, 0, 0, 0, 0); 16];
            let mut n_new_known: usize = 0;

            // P3A: 4-entry per-`enter()` stack-resident L1 hot-target cache.
            // `xfer` and `native_slots` are strictly immutable during a single
            // `enter()` call (no compile/free/mprotect can happen until
            // `Func::wrap` returns to Wasm), so this is 100% SMC-safe.
            let mut l1_cache: [(u64, u64, u32, NativeSlotMeta); 4] =
                [(u64::MAX ^ 1, 0, 0, NativeSlotMeta::default()); 4];
            let mut cache_idx: usize = 0;

            // Tight Native-to-Native cross-region `xfer` chaining loop +
            // inline `TailLink` direct-jump patcher (stays 100% in native ARM64
            // with ZERO Wasm round-trips, and after first hit on closed regions
            // stays 100% inside direct `return_call_indirect` native tail calls!).
            let final_ret = loop {
                ctx.pending_link = std::ptr::null_mut();
                ctx.cur_fn = cur_fn as usize;
                let ret = unsafe {
                    tail_entry(cur_fn, &mut ctx as *mut NativeCtx, cur_jl, ctx.cur_entry)
                };
                let pending_link = ctx.pending_link;
                let mut code = (ret & 0xff) as u32;
                let mut jl_left = ((ret as u64) >> 8) as i64;

                if !cur_is_region && code >= 128 {
                    let k = (code - 128) as u16;
                    if !cur_no_budget && cur_n_insn > k + 1 {
                        jl_left += (cur_n_insn - (k + 1)) as i64;
                    }
                    code = 65; // CODE_DONE_SIDE
                }

                if code != 64 && code != 65 {
                    break (jl_left << 8) | (code as i64);
                }

                let npc =
                    u64::from_le(unsafe { std::ptr::read_unaligned(x_ptr.add(256) as *const u64) });

                // Unrolled 4-entry stack-resident L1 hot-target lookup: skips
                // both the 64 KiB `xfer` hash probe and `native_slots[tidx]`.
                let (info, tidx, next_meta, was_l1_miss) = if l1_cache[0].0 == npc {
                    (l1_cache[0].1, l1_cache[0].2, l1_cache[0].3, false)
                } else if l1_cache[1].0 == npc {
                    (l1_cache[1].1, l1_cache[1].2, l1_cache[1].3, false)
                } else if l1_cache[2].0 == npc {
                    (l1_cache[2].1, l1_cache[2].2, l1_cache[2].3, false)
                } else if l1_cache[3].0 == npc {
                    (l1_cache[3].1, l1_cache[3].2, l1_cache[3].3, false)
                } else {
                    // Miss: probe 2-way `cpu.priv.jit.xfer` cache directly in host RAM.
                    let xs = (((npc >> 2) ^ (npc >> 13)) as usize) & 2047;
                    let info = unsafe {
                        let w = xfer_ptr.add(xs * 32);
                        if u64::from_le(std::ptr::read_unaligned(w as *const u64)) == npc {
                            u64::from_le(std::ptr::read_unaligned(w.add(8) as *const u64))
                        } else if u64::from_le(std::ptr::read_unaligned(w.add(16) as *const u64))
                            == npc
                        {
                            u64::from_le(std::ptr::read_unaligned(w.add(24) as *const u64))
                        } else {
                            break (jl_left << 8) | (code as i64);
                        }
                    };
                    let tidx = (info >> 48) as usize;
                    if tidx >= slots_len {
                        break (jl_left << 8) | (code as i64);
                    }
                    let next_meta = unsafe { *slots_ptr.add(tidx) };
                    if next_meta.func == 0 {
                        break (jl_left << 8) | (code as i64);
                    }
                    l1_cache[cache_idx & 3] = (npc, info, tidx as u32, next_meta);
                    cache_idx = cache_idx.wrapping_add(1);
                    (info, tidx as u32, next_meta, true)
                };

                let next_mem_ok = !next_meta.has_mem
                    || if next_meta.is_hw_mmu {
                        !hw_perm_ptr.is_null()
                    } else {
                        !tlb_r_ptr.is_null() && !tlb_w_ptr.is_null()
                    };
                let next_non_ro_ok = !next_meta.is_region
                    || next_meta.ro_sealed
                    || non_ro_setup.is_some_and(|(_, _, _, _, _, sb)| {
                        (next_meta.max_block_off as usize)
                            .checked_add(sb)
                            .is_some_and(|e| e <= cpu_rem_len)
                    });
                if next_meta.func == 0 || !next_mem_ok || !next_non_ro_ok {
                    break (jl_left << 8) | (code as i64);
                }

                let boff = ((info & 0xfffff) << 3) as usize;
                let entry_m = ((info >> 20) & 31) as u32;
                let target_ninsn = ((info >> 25) & 0x7f) as i64;
                let slot_word = (info >> 32) as u32;
                let target_pool_slot = (slot_word & 0x7fff) as usize;
                let eff_ninsn = if next_meta.no_budget {
                    0u32
                } else {
                    target_ninsn as u32
                };

                let next_tail_ok = if next_meta.is_region {
                    // `!ro_sealed` `v2` regions run `emit_non_ro_is_stale` on EVERY
                    // entry (including via `TailLink` / `native_xfer` / `SharedPicExit`),
                    // refunding `mem.n_insn` and bailing with `CODE_DONE_STOP (66)` if
                    // `Block.op` or `tlb_x.gen` is stale; `next_non_ro_ok` above already
                    // verified `non_ro_setup.is_some()` and `max_block_off` bounds.
                    next_meta.ro_sealed || non_ro_setup.is_some()
                } else {
                    entry_m == 0 && next_meta.ro_sealed && !next_meta.has_side_exit
                };

                // Open-region exit-growth accounting (mirrors `jitcore.chainOut`).
                let own_slot =
                    u16::from_le(unsafe { std::ptr::read_unaligned(cur_slot_ptr as *const u16) });
                let mut patched_link = false;
                if own_slot < 0x8000 && (own_slot as usize) != target_pool_slot {
                    let hits_off = boff.saturating_add(chain.block_hits_off);
                    if hits_off + 4 <= cpu_rem_len {
                        let hits_ptr = unsafe { cpu_ptr.add(hits_off) as *mut u32 };
                        let h = unsafe { u32::from_le(std::ptr::read_unaligned(hits_ptr)).wrapping_add(1) };
                        unsafe {
                            std::ptr::write_unaligned(hits_ptr, h.to_le());
                        }
                        let gth =
                            u32::from_le(unsafe { std::ptr::read_unaligned(grow_thresh_ptr) });
                        let scale = cur_grow_scale
                            .max(1)
                            .saturating_mul(1u32 << chain.chain_grow_shift);
                        let need = gth.saturating_mul(scale);
                        if h >= need {
                            break (jl_left << 8) | (code as i64);
                        }
                    }
                } else if own_slot >= 0x8000
                    && !pending_link.is_null()
                    && n_new_links < new_links.len()
                    && next_tail_ok
                {
                    // Source region/block is CLOSED (`own_slot >= 0x8000`) and target is
                    // either a `v2` region (`ro_sealed`, or `!ro_sealed` with entry stale
                    // check and `non_ro_setup`) or a `ro_sealed` `!has_side_exit` `v1`
                    // block that writes `-1` to `*cur_ptr` and never returns `CODE_SIDE`:
                    // patch `TailLink` in place ONCE per empty slot (`target_fn == 0`),
                    // stopping megamorphic `BR xReg` 2-way PIC slot-1 thrashing and
                    // steady-state lock storms.
                    let lk = unsafe { &mut *pending_link };
                    if lk.target_fn == 0 {
                        lk.target_pc = npc;
                        lk.entry_and_ninsn = (entry_m as u64) | ((eff_ninsn as u64) << 32);
                        lk.slot_word = slot_word as u64;
                        lk.target_fn = next_meta.func;
                        new_links[n_new_links] = (tidx, pending_link as usize);
                        n_new_links += 1;
                        patched_link = true;
                    }
                } else if own_slot >= 0x8000
                    && pending_link.is_null()
                    && code == 64
                    && n_new_links < new_links.len()
                    && next_tail_ok
                {
                    // Megamorphic PIC miss or `native_xfer` miss (exclude budget/IRQ
                    // returns from `dispatch_blk`): populate 4-way set-associative
                    // `native_xfer[set * 4 + way]` cleanly (skip if already present;
                    // pick first empty way `0..NATIVE_XFER_WAYS`; keep fill-once on full
                    // set) with Release ordering and register `entry_ptr` in `slot_incoming_links`.
                    let irq_nz = u32::from_le(unsafe {
                        std::ptr::read_unaligned(irqp_ptr as *const u32)
                    }) != 0;
                    let budget_ok = next_meta.no_budget || jl_left >= target_ninsn;
                    if !irq_nz && budget_ok {
                        let base_idx = native_xfer_set_idx(npc) * NATIVE_XFER_WAYS;
                        let mut already_present = false;
                        let mut target_slot: Option<(*mut TailLink, &AtomicUsize)> = None;
                        for way in 0..NATIVE_XFER_WAYS {
                            let w = unsafe { native_xfer_ptr.add(base_idx + way) };
                            let fn_atomic =
                                unsafe { &*(&raw const (*w).target_fn as *const AtomicUsize) };
                            let tfn = fn_atomic.load(Ordering::Acquire);
                            if tfn != 0 {
                                if unsafe { (*w).target_pc } == npc {
                                    already_present = true;
                                    break;
                                }
                            } else if target_slot.is_none() {
                                target_slot = Some((w, fn_atomic));
                            }
                        }
                        if !already_present {
                            if let Some((entry_ptr, cur_fn_atomic)) = target_slot {
                                unsafe {
                                    (*entry_ptr).target_pc = npc;
                                    (*entry_ptr).entry_and_ninsn =
                                        (entry_m as u64) | ((eff_ninsn as u64) << 32);
                                    (*entry_ptr).slot_word = slot_word as u64;
                                }
                                cur_fn_atomic.store(next_meta.func, Ordering::Release);
                                new_links[n_new_links] = (tidx, entry_ptr as usize);
                                n_new_links += 1;
                                patched_link = true;
                            }
                        }
                    }
                }

                // CRITICAL SMC safety: record `v2` regions (`ro_sealed`, or `!ro_sealed`
                // with `non_ro_setup` + entry stale check) and `ro_sealed`
                // `!has_side_exit` `v1` blocks into `known_targets`, and only while
                // warming up (`own_slot < 0x8000`) or when a fresh `TailLink` was patched
                // so steady-state closed-region megamorphic exits take zero post-loop
                // HashMap/Mutex work.
                if was_l1_miss
                    && (own_slot < 0x8000 || patched_link)
                    && next_tail_ok
                    && n_new_known < new_known.len()
                {
                    new_known[n_new_known] =
                        (npc, tidx, next_meta.func, entry_m, eff_ninsn, slot_word);
                    n_new_known += 1;
                }

                // Poll IRQ pending & budget before entering target region.
                let irq_nz =
                    u32::from_le(unsafe { std::ptr::read_unaligned(irqp_ptr as *const u32) }) != 0;
                if irq_nz || (!next_meta.no_budget && jl_left < target_ninsn) {
                    break (jl_left << 8) | (code as i64);
                }

                if !next_meta.no_budget {
                    jl_left -= target_ninsn;
                }
                unsafe {
                    std::ptr::write_unaligned(
                        init_cur_ptr,
                        ((cpu as u64).wrapping_add(boff as u64) as i64).to_le(),
                    );
                    std::ptr::write_unaligned(cur_entry_ptr, entry_m.to_le());
                    std::ptr::write_unaligned(cur_slot_ptr, slot_word.to_le());
                    if target_pool_slot < chain.npool_max {
                        *slot_ref_ptr.add(target_pool_slot) = 1;
                    }
                }
                ctx.cur_entry = entry_m;
                ctx.cur_fn = next_meta.func;
                cur_fn = unsafe { std::mem::transmute::<usize, NativeBlockFn>(next_meta.func) };
                cur_is_region = next_meta.is_region;
                cur_n_insn = next_meta.n_insn;
                cur_no_budget = next_meta.no_budget;
                cur_grow_scale = next_meta.grow_scale;
                cur_jl = jl_left;
            };

            if n_new_links > 0 || n_new_known > 0 {
                for &(tidx, lptr) in &new_links[..n_new_links] {
                    let v = host.slot_incoming_links.entry(tidx).or_default();
                    if !v.contains(&lptr) {
                        v.push(lptr);
                    }
                }
                for &(pc, tidx, tfn, em, en, sw) in &new_known[..n_new_known] {
                    if host
                        .native_slots
                        .get(tidx as usize)
                        .is_some_and(|m| {
                            m.func == tfn
                                && tfn != 0
                                && if m.is_region {
                                    m.ro_sealed || chain.reg4
                                } else {
                                    em == 0 && m.ro_sealed && !m.has_side_exit
                                }
                        })
                    {
                        host.known_targets.insert(pc, (tidx, tfn, em, en, sw));
                        let pcs = host.slot_known_pcs.entry(tidx).or_default();
                        if !pcs.contains(&pc) {
                            pcs.push(pc);
                        }
                    }
                }
            }
            final_ret
        },
    );

    if caller.data().saved_slots.contains_key(&slot) {
        if caller.data().jit_cfg.strict {
            caller
                .data_mut()
                .push_error(format!("compile into installed slot {slot}"));
        }
    } else {
        match table.get(&mut *caller, slot as u64) {
            Some(old) => {
                caller.data_mut().saved_slots.insert(slot, old);
            }
            None => {
                invalidate_native_slot(caller.data_mut(), slot);
                caller.data_mut().jit_stats.failures += 1;
                caller
                    .data_mut()
                    .push_error(format!("table slot {slot} out of bounds"));
                return -1;
            }
        }
    }

    if let Err(e) = table.set(&mut *caller, slot as u64, Ref::Func(Some(f_func))) {
        invalidate_native_slot(caller.data_mut(), slot);
        caller.data_mut().jit_stats.failures += 1;
        caller
            .data_mut()
            .push_error(format!("table.set failed (slot {slot}): {e}"));
        return -1;
    }
    caller.data_mut().slot_hashes.remove(&slot);

    if caller.data().jit_cfg.strict && (flags & 1 != 0) {
        if let Ok(typed_f) = f_func.typed::<(i64, i64, i64, i64), i64>(&*caller) {
            if let Ok(r) = typed_f.call(&mut *caller, (0, 0, 0, 0)) {
                if r != 0 {
                    caller.data_mut().push_error(format!(
                        "KWIR f(0,0,0,0) returned {r}, expected 0 (slot {slot})"
                    ));
                }
            }
        }
    }

    {
        let st = caller.data_mut();
        st.jit_stats.compiles += 1;
        st.jit_stats.bytes += wire_len as u64;
        st.jit_stats.ir_wire_compiles += 1;
        if !was_cache_hit {
            st.jit_stats.ir_wire_code_bytes += code_len as u64;
        }
        st.timing.jit_compile_ns += comp_ns;
        st.timing.ir_wire_compile_ns += comp_ns;
    }

    if let Some(hook) = caller.data().compile_hook.clone() {
        if let Err(e) = hook.call(&mut *caller, ()) {
            caller
                .data_mut()
                .push_error(format!("compile_hook trap: {e}"));
        }
    }

    0
}

fn retain_native_block(st: &mut HostState, func: usize, code_len: usize) {
    if func == 0 {
        return;
    }
    let entry = st.native_block_refs.entry(func).or_insert((0, code_len));
    entry.0 = entry.0.saturating_add(1);
}

fn release_native_block(st: &mut HostState, func: usize) {
    if func == 0 {
        return;
    }
    let mut free_len = None;
    if let Some(entry) = st.native_block_refs.get_mut(&func) {
        if entry.0 <= 1 {
            free_len = Some(entry.1);
        } else {
            entry.0 -= 1;
        }
    }
    if let Some(code_len) = free_len {
        st.native_block_refs.remove(&func);
        if let Some(ref mut nj) = st.native_jit {
            let fn_ptr = unsafe { std::mem::transmute::<usize, NativeBlockFn>(func) };
            nj.free_block(fn_ptr, code_len);
        }
    }
}

fn invalidate_all_tail_links(st: &mut HostState) {
    if let Some(ref mut nj) = st.native_jit {
        for meta in &st.native_slots {
            if meta.func != 0 && meta.link_start < meta.link_end {
                nj.clear_link_range(meta.link_start, meta.link_end);
            }
        }
    }
    for (_slot, links) in st.slot_incoming_links.drain() {
        for lptr in links {
            unsafe {
                let lk = &*(lptr as *const TailLink);
                let atomic = &*(&raw const lk.target_fn as *const AtomicUsize);
                atomic.store(0, Ordering::Release);
            }
        }
    }
    for lk in st.native_xfer.iter_mut() {
        lk.target_fn = 0;
        lk.target_pc = u64::MAX;
        lk.entry_and_ninsn = 0;
        lk.slot_word = 0;
    }
    st.known_targets.clear();
    st.slot_known_pcs.clear();
}

fn invalidate_native_slot(st: &mut HostState, slot: u32) {
    if let Some(pcs) = st.slot_known_pcs.remove(&slot) {
        for pc in pcs {
            if st.known_targets.get(&pc).is_some_and(|&(t, ..)| t == slot) {
                st.known_targets.remove(&pc);
            }
        }
    }
    let old_fn = if let Some(entry) = st.native_slots.get_mut(slot as usize) {
        let old = entry.func;
        let (ls, le) = (entry.link_start, entry.link_end);
        entry.func = 0;
        entry.link_start = 0;
        entry.link_end = 0;
        if ls < le {
            if let Some(ref mut nj) = st.native_jit {
                nj.clear_link_range(ls, le);
            }
        }
        old
    } else {
        0
    };
    if let Some(links) = st.slot_incoming_links.remove(&slot) {
        if old_fn != 0 {
            for lptr in links {
                unsafe {
                    let lk = &*(lptr as *const TailLink);
                    let atomic = &*(&raw const lk.target_fn as *const AtomicUsize);
                    if atomic.load(Ordering::Acquire) == old_fn {
                        atomic.store(0, Ordering::Release);
                    }
                }
            }
        }
    }
    release_native_block(st, old_fn);
}

fn handle_jit_free(caller: &mut Caller<'_, HostState>, slot: u32) {
    caller.data_mut().slot_hashes.remove(&slot);
    invalidate_native_slot(caller.data_mut(), slot);
    // SMC / eviction safety: reset any Super-Module witness global bound to `slot` to 0
    // so direct `return_call` guards immediately fall back to `return_call_indirect`.
    let super_global = caller
        .data_mut()
        .super_rt
        .as_mut()
        .and_then(|s| s.slot_to_global.remove(&slot));
    if let Some(g) = super_global {
        if matches!(g.get(&mut *caller), wasmtime::Val::I32(v) if v == slot as i32) {
            let _ = g.set(&mut *caller, wasmtime::Val::I32(0));
        }
    }

    let Some(saved) = caller.data_mut().saved_slots.remove(&slot) else {
        caller
            .data_mut()
            .push_error(format!("free of slot {slot} that is not installed"));
        return;
    };
    if let Some(table) = caller.data().table {
        if let Err(e) = table.set(&mut *caller, slot as u64, saved) {
            caller
                .data_mut()
                .push_error(format!("table.set on free failed (slot {slot}): {e}"));
        }
    }
    caller.data_mut().jit_stats.frees += 1;
}

/// Validates and counts entries in a Wasm 3.0 `metadata.code.branch_hint` custom
/// section (multi-function, ascending funcIdx, ascending `if`/`br_if` offsets,
/// values 0=unlikely or 1=likely), matching `test/kwemu-jit-host.mjs`.
pub fn count_branch_hints(bytes: &[u8]) -> Result<u64> {
    if bytes.len() < 8 {
        bail!("module shorter than 8 bytes");
    }
    let mut at = 8usize;
    let read_uleb = |at: &mut usize| -> Result<usize> {
        let mut val = 0usize;
        let mut shift = 0u32;
        loop {
            let b = *bytes.get(*at).context("unexpected EOF in uleb128")?;
            *at += 1;
            val |= ((b & 0x7f) as usize) << shift;
            if b & 0x80 == 0 {
                return Ok(val);
            }
            shift += 7;
            if shift > 35 {
                bail!("uleb128 overflow");
            }
        }
    };

    let mut hints_by_func: Option<HashMap<usize, Vec<usize>>> = None;
    let mut total_hints = 0u64;
    let mut saw_code = false;

    while at < bytes.len() {
        let id = bytes[at];
        at += 1;
        let size = read_uleb(&mut at)?;
        let end = at.checked_add(size).context("section size overflow")?;
        if end > bytes.len() {
            bail!("section extends past EOF");
        }
        if id == 0 {
            let name_len = read_uleb(&mut at)?;
            let name = bytes
                .get(at..at + name_len)
                .context("custom section name out of bounds")?;
            at += name_len;
            if name == b"metadata.code.branch_hint" {
                if hints_by_func.is_some() || saw_code {
                    bail!("duplicate branch hint section or placed after code section");
                }
                let nfuncs = read_uleb(&mut at)?;
                if nfuncs == 0 {
                    bail!("empty branch hint section");
                }
                let mut map = HashMap::with_capacity(nfuncs);
                let mut last_func: isize = -1;
                for _ in 0..nfuncs {
                    let func_idx = read_uleb(&mut at)?;
                    if (func_idx as isize) <= last_func {
                        bail!("branch hint function indices not strictly ascending");
                    }
                    last_func = func_idx as isize;
                    let nhints = read_uleb(&mut at)?;
                    if nhints == 0 {
                        bail!("empty hint list for function {func_idx}");
                    }
                    let mut list = Vec::with_capacity(nhints);
                    for _ in 0..nhints {
                        let off = read_uleb(&mut at)?;
                        let hlen = read_uleb(&mut at)?;
                        let hval = *bytes.get(at).context("EOF in branch hint value")?;
                        at += 1;
                        if hlen != 1 || (hval != 0 && hval != 1) {
                            bail!("branch hint at {off} has invalid value {hval} (expected 0 or 1)");
                        }
                        list.push(off);
                    }
                    total_hints += list.len() as u64;
                    map.insert(func_idx, list);
                }
                if at != end {
                    bail!("branch hint section has trailing bytes");
                }
                hints_by_func = Some(map);
            }
        } else if id == 10 {
            saw_code = true;
            let nfuncs = read_uleb(&mut at)?;
            for func_idx in 0..nfuncs {
                let body_size = read_uleb(&mut at)?;
                let body_start = at;
                let body_end = body_start
                    .checked_add(body_size)
                    .context("function body size overflow")?;
                let mut cur = body_start;
                let ngroups = read_uleb(&mut cur)?;
                for _ in 0..ngroups {
                    let _count = read_uleb(&mut cur)?;
                    cur += 1; // valtype
                }
                let mut last = (cur - body_start) as isize - 1;
                if let Some(ref map) = hints_by_func {
                    if let Some(list) = map.get(&func_idx) {
                        for &off in list {
                            let op = bytes.get(body_start + off).copied();
                            if (off as isize) <= last
                                || off >= body_size
                                || (op != Some(0x04) && op != Some(0x0d))
                            {
                                bail!(
                                    "branch hint at func {func_idx} offset {off} is out of order or not at `if`/`br_if`"
                                );
                            }
                            last = off as isize;
                        }
                    }
                }
                at = body_end;
            }
            if let Some(ref map) = hints_by_func {
                for &func_idx in map.keys() {
                    if func_idx >= nfuncs {
                        bail!("branch hint refers to out-of-range function {func_idx}");
                    }
                }
            }
        }
        at = end;
    }

    if hints_by_func.is_some() && !saw_code {
        bail!("branch hint section without a code section");
    }
    Ok(total_hints)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bg_aot::{BgAotLimits, BgQos};
    use crate::engine::{
        CompilerKind, EngineTuning, InliningArg, OptLevelArg, RegallocArg, build_engine,
    };
    use std::sync::atomic::{AtomicU64, Ordering};
    use wasm_encoder::{
        CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
        ImportSection, Instruction, MemorySection, MemoryType as EncMemoryType,
        Module as EncModule, RefType, TableSection, TableType as EncTableType, TypeSection,
        ValType,
    };
    use wasmtime::Store;

    fn test_tuning() -> EngineTuning {
        EngineTuning {
            opt_level: OptLevelArg::Speed,
            regalloc: RegallocArg::Backtracking,
            inlining: InliningArg::No,
            enable_branch_hinting: false,
            unwind_info: false,
            address_map: false,
            table_lazy_init: false,
            guard_before_memory: false,
            memory_init_cow: true,
            alias_analysis: true,
            licm: true,
            func_align_log2: 0,
            spectre_mitigations: false,
            pauth: false,
            parallel_compilation: false,
            pooling: false,
        }
    }

    fn make_temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "kwemu-jit-host-test-{}-{}-{seq}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Minimal harness exporting `memory`, `__indirect_function_table`, and
    /// wrappers calling `unkernel.kw_host_jit_{compile,free}` + indirect slot dispatch.
    fn build_mini_harness_wasm() -> Vec<u8> {
        let mut types = TypeSection::new();
        // 0: (i64, i64, i32, i32) -> i32   (kw_host_jit_compile)
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I32, ValType::I32],
            [ValType::I32],
        );
        // 1: (i32) -> ()                   (kw_host_jit_free)
        types.ty().function([ValType::I32], []);
        // 2: (i64, i64, i64, i64) -> i64   (JIT slot entry `f`)
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        // 3: (i32) -> i64                  (call_slot)
        types.ty().function([ValType::I32], [ValType::I64]);

        let mut imports = ImportSection::new();
        imports.import("unkernel", "kw_host_jit_compile", EntityType::Function(0));
        imports.import("unkernel", "kw_host_jit_free", EntityType::Function(1));

        let mut funcs = FunctionSection::new();
        funcs.function(0); // func 2: do_compile
        funcs.function(1); // func 3: do_free
        funcs.function(3); // func 4: call_slot

        let mut tables = TableSection::new();
        tables.table(EncTableType {
            element_type: RefType::FUNCREF,
            minimum: 16,
            maximum: Some(16),
            table64: false,
            shared: false,
        });

        let mut mems = MemorySection::new();
        mems.memory(EncMemoryType {
            minimum: 2,
            maximum: Some(2),
            memory64: false,
            shared: false,
            page_size_log2: None,
        });

        let mut exports = ExportSection::new();
        exports.export("memory", ExportKind::Memory, 0);
        exports.export("__indirect_function_table", ExportKind::Table, 0);
        exports.export("do_compile", ExportKind::Func, 2);
        exports.export("do_free", ExportKind::Func, 3);
        exports.export("call_slot", ExportKind::Func, 4);

        let mut codes = CodeSection::new();
        // do_compile(ptr, len, slot, flags) -> i32
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::Call(0));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // do_free(slot)
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::Call(1));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // call_slot(slot) -> i64
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::I64Const(0));
            f.instruction(&Instruction::I64Const(0));
            f.instruction(&Instruction::I64Const(0));
            f.instruction(&Instruction::I64Const(0));
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::CallIndirect {
                type_index: 2,
                table_index: 0,
            });
            f.instruction(&Instruction::End);
            codes.function(&f);
        }

        let mut m = EncModule::new();
        m.section(&types);
        m.section(&imports);
        m.section(&funcs);
        m.section(&tables);
        m.section(&mems);
        m.section(&exports);
        m.section(&codes);
        m.finish()
    }

    /// Minimal JIT micro-module importing `env.memory` and exporting `f(4x i64) -> i64`.
    fn build_jit_module_wasm(ret_val: i64) -> Vec<u8> {
        let mut types = TypeSection::new();
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(EncMemoryType {
                minimum: 1,
                maximum: None,
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        let mut codes = CodeSection::new();
        let mut f = Function::new([]);
        f.instruction(&Instruction::I64Const(ret_val));
        f.instruction(&Instruction::End);
        codes.function(&f);

        let mut m = EncModule::new();
        m.section(&types);
        m.section(&imports);
        m.section(&funcs);
        m.section(&exports);
        m.section(&codes);
        m.finish()
    }

    fn default_jit_cfg(cache_dir: Option<PathBuf>) -> JitConfig {
        JitConfig {
            caps: 0,
            strict: false,
            is_mem32: true,
            aot_cache_dir: cache_dir,
            winch_to_aot_dir: None,
            guest_idx_path: None,
            aot_wasm_opt: false,
            mmap_cache: true,
            adaptive_cost: false,
            dump_jit_dir: None,
            super_aot_collect: false,
            native_tuning: kwemu_clif::NativeJitTuning::default(),
        }
    }

    #[test]
    fn async_aot_serialize_has_zero_foreground_ser_ms_and_sync_honors_flag() {
        let engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let harness_wasm = build_mini_harness_wasm();
        let harness_mod = Module::new(&engine, &harness_wasm).unwrap();

        // 1. Default async serialization path: `jit_serialize_ns == 0` while `.cwasm` is persisted on drain.
        let async_dir = make_temp_dir("async-fg-zero");
        let jit_a = build_jit_module_wasm(4201);
        let hash_a = hex::encode(Sha256::digest(&jit_a));
        {
            let pool = BgAotPool::spawn_with_limits(
                2,
                None,
                None,
                None,
                BgQos::Utility,
                BgAotLimits::default(),
            );
            let mut store = Store::new(
                &engine,
                HostState::new(default_jit_cfg(Some(async_dir.clone())), Some(pool), None, true),
            );
            let mut linker = Linker::new(&engine);
            register_host_imports(&mut linker, true).unwrap();
            let inst = linker.instantiate(&mut store, &harness_mod).unwrap();
            let mem = inst.get_memory(&mut store, "memory").unwrap();
            let tbl = inst.get_table(&mut store, "__indirect_function_table");
            store.data_mut().memory = Some(mem);
            store.data_mut().table = tbl;

            mem.data_mut(&mut store)[0..jit_a.len()].copy_from_slice(&jit_a);
            let do_compile = inst
                .get_typed_func::<(i64, i64, i32, i32), i32>(&mut store, "do_compile")
                .unwrap();
            let call_slot = inst
                .get_typed_func::<i32, i64>(&mut store, "call_slot")
                .unwrap();

            assert_eq!(do_compile.call(&mut store, (0, jit_a.len() as i64, 1, 1)).unwrap(), 0);
            assert_eq!(call_slot.call(&mut store, 1).unwrap(), 4201);

            // Second compile of identical Wasm bytes hits in-process cache (no extra miss!).
            assert_eq!(do_compile.call(&mut store, (0, jit_a.len() as i64, 2, 1)).unwrap(), 0);
            assert_eq!(call_slot.call(&mut store, 2).unwrap(), 4201);

            store.data_mut().drain_bg_pool();
            assert_eq!(
                store.data().timing.jit_serialize_ns,
                0,
                "async AOT serialization must report exact 0 foreground ser_ms"
            );
            assert_eq!(store.data().jit_stats.aot_cache_misses, 1);
            assert_eq!(store.data().jit_stats.aot_cache_hits, 1);
            assert_eq!(store.data().jit_stats.bg_aot_queued, 1);
            assert_eq!(store.data().jit_stats.bg_aot_compiled, 1);
        }
        let cwasm_a = async_dir.join(format!("{hash_a}.cwasm"));
        assert!(cwasm_a.is_file(), "async .cwasm must exist after drain");

        // 2. Explicit synchronous serialization (`bg_pool: None`, matching `--sync-serialize`).
        let sync_dir = make_temp_dir("sync-fg-nonzero");
        let jit_b = build_jit_module_wasm(4202);
        let hash_b = hex::encode(Sha256::digest(&jit_b));
        {
            let mut store = Store::new(
                &engine,
                HostState::new(default_jit_cfg(Some(sync_dir.clone())), None, None, true),
            );
            let mut linker = Linker::new(&engine);
            register_host_imports(&mut linker, true).unwrap();
            let inst = linker.instantiate(&mut store, &harness_mod).unwrap();
            let mem = inst.get_memory(&mut store, "memory").unwrap();
            let tbl = inst.get_table(&mut store, "__indirect_function_table");
            store.data_mut().memory = Some(mem);
            store.data_mut().table = tbl;

            mem.data_mut(&mut store)[0..jit_b.len()].copy_from_slice(&jit_b);
            let do_compile = inst
                .get_typed_func::<(i64, i64, i32, i32), i32>(&mut store, "do_compile")
                .unwrap();
            assert_eq!(do_compile.call(&mut store, (0, jit_b.len() as i64, 1, 1)).unwrap(), 0);
            assert!(
                store.data().timing.jit_serialize_ns > 0,
                "--sync-serialize must measure foreground serialization time"
            );
            assert!(sync_dir.join(format!("{hash_b}.cwasm")).is_file());
        }

        let _ = std::fs::remove_dir_all(&async_dir);
        let _ = std::fs::remove_dir_all(&sync_dir);
    }

    #[test]
    fn nonblocking_tierup_hotswap_and_smc_free_safety() {
        let engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let harness_wasm = build_mini_harness_wasm();
        let harness_mod = Module::new(&engine, &harness_wasm).unwrap();
        let dir = make_temp_dir("hotswap-smc");

        // Install a module into slots 1 and 2 via AOT cache + compile pool,
        // free slot 2 before the next compile triggers `poll_ready_tierups`,
        // and confirm slot 1 stays upgraded while freed slot 2 is untouched.
        let jit_1 = build_jit_module_wasm(5101);
        let jit_2 = build_jit_module_wasm(5102);

        let pool = BgAotPool::spawn_with_limits(
            2,
            Some(engine.clone()),
            None,
            None,
            BgQos::Utility,
            BgAotLimits::default(),
        );
        let mut cfg = default_jit_cfg(Some(dir.clone()));
        cfg.aot_wasm_opt = true; // routes misses through CompileWasm -> ReadyTierUp

        let mut store = Store::new(&engine, HostState::new(cfg, Some(pool), None, true));
        let mut linker = Linker::new(&engine);
        register_host_imports(&mut linker, true).unwrap();
        let inst = linker.instantiate(&mut store, &harness_mod).unwrap();
        let mem = inst.get_memory(&mut store, "memory").unwrap();
        let tbl = inst.get_table(&mut store, "__indirect_function_table").unwrap();
        store.data_mut().memory = Some(mem);
        store.data_mut().table = Some(tbl);

        let do_compile = inst
            .get_typed_func::<(i64, i64, i32, i32), i32>(&mut store, "do_compile")
            .unwrap();
        let do_free = inst
            .get_typed_func::<i32, ()>(&mut store, "do_free")
            .unwrap();
        let call_slot = inst
            .get_typed_func::<i32, i64>(&mut store, "call_slot")
            .unwrap();

        mem.data_mut(&mut store)[0..jit_1.len()].copy_from_slice(&jit_1);
        assert_eq!(do_compile.call(&mut store, (0, jit_1.len() as i64, 1, 1)).unwrap(), 0);
        assert_eq!(do_compile.call(&mut store, (0, jit_1.len() as i64, 2, 1)).unwrap(), 0);
        assert_eq!(call_slot.call(&mut store, 1).unwrap(), 5101);
        assert_eq!(call_slot.call(&mut store, 2).unwrap(), 5101);

        // Wait briefly for the background worker to finish and publish ReadyTierUp.
        for _ in 0..200 {
            if store.data().bg_pool.as_ref().is_some_and(BgAotPool::has_ready) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(store.data().bg_pool.as_ref().unwrap().has_ready());

        // Free slot 2 BEFORE polling ready tier-ups (SMC / eviction test).
        do_free.call(&mut store, 2).unwrap();
        assert!(!store.data().slot_hashes.contains_key(&2));

        // Compiling jit_2 triggers non-blocking `poll_ready_tierups`.
        mem.data_mut(&mut store)[0..jit_2.len()].copy_from_slice(&jit_2);
        assert_eq!(do_compile.call(&mut store, (0, jit_2.len() as i64, 3, 1)).unwrap(), 0);

        // Slot 1 still executes cleanly (hot-swapped), slot 3 works, and freed slot 2 stayed null.
        assert_eq!(call_slot.call(&mut store, 1).unwrap(), 5101);
        assert_eq!(call_slot.call(&mut store, 3).unwrap(), 5102);
        assert!(
            matches!(tbl.get(&mut store, 2), Some(Ref::Func(None))),
            "freed slot 2 must never be re-populated by stale tier-up"
        );
        store.data_mut().drain_bg_pool();
        assert_eq!(store.data().timing.jit_serialize_ns, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Encode a minimal valid KWIR v1 block: `x0 = x0 + delta; pc = next_pc; return DONE`.
    fn build_kwir_v1_add_goto(pc_base: u64, delta: u64, next_pc: u64, n_insn: u16) -> Vec<u8> {
        use kwemu_clif::{IrOp, IrTy, KWIR_HEADER_SIZE, KWIR_INST_SIZE, KWIR_VERSION, NO_VAL};
        let imms = [delta, next_pc];
        let insts: [(u8, u8, u8, u8, u16, u16, u16, u16); 5] = [
            (IrOp::GetX as u8, IrTy::I64 as u8, 0, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            (IrOp::K64 as u8, IrTy::I64 as u8, 0, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            (IrOp::Add64 as u8, IrTy::I64 as u8, 0, 0, 0, 1, NO_VAL, 0),
            (IrOp::SetX as u8, IrTy::Void as u8, 0, 0, 2, NO_VAL, NO_VAL, 0),
            (IrOp::TermGoto as u8, IrTy::Void as u8, 0, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        let mut out =
            Vec::with_capacity(KWIR_HEADER_SIZE + imms.len() * 8 + insts.len() * KWIR_INST_SIZE);
        out.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
        out.extend_from_slice(&KWIR_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&(insts.len() as u16).to_le_bytes());
        out.extend_from_slice(&(imms.len() as u16).to_le_bytes());
        out.extend_from_slice(&n_insn.to_le_bytes());
        out.extend_from_slice(&4u16.to_le_bytes()); // end_pc_offset
        out.extend_from_slice(&pc_base.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // start_pc_offset
        out.extend_from_slice(&0u16.to_le_bytes()); // handback_op
        out.extend_from_slice(&0u32.to_le_bytes()); // hw_perm_off
        out.extend_from_slice(&1u32.to_le_bytes()); // read_mask
        out.extend_from_slice(&1u32.to_le_bytes()); // write_mask
        for &imm in &imms {
            out.extend_from_slice(&imm.to_le_bytes());
        }
        for &(op, ty, fl, aux, a, b, c, aux16) in &insts {
            out.push(op);
            out.push(ty);
            out.push(fl);
            out.push(aux);
            out.extend_from_slice(&a.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
            out.extend_from_slice(&c.to_le_bytes());
            out.extend_from_slice(&aux16.to_le_bytes());
        }
        out
    }

    /// Extended mini harness with 4 memory pages, `kw_host_jit_mmu`, and full-arg `call_slot_args`.
    fn build_kwir_chain_harness_wasm() -> Vec<u8> {
        let mut types = TypeSection::new();
        // 0: (i64, i64, i32, i32) -> i32   (kw_host_jit_compile)
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I32, ValType::I32],
            [ValType::I32],
        );
        // 1: (i32, i64, i64, i64) -> i32   (kw_host_jit_mmu)
        types.ty().function(
            [ValType::I32, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I32],
        );
        // 2: (i64, i64, i64, i64) -> i64   (JIT slot entry `f`)
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        // 3: (i32, i64, i64, i64, i64) -> i64 (call_slot_args)
        types.ty().function(
            [
                ValType::I32,
                ValType::I64,
                ValType::I64,
                ValType::I64,
                ValType::I64,
            ],
            [ValType::I64],
        );
        // 4: (i32) -> ()                   (kw_host_jit_free)
        types.ty().function([ValType::I32], []);

        let mut imports = ImportSection::new();
        imports.import("unkernel", "kw_host_jit_compile", EntityType::Function(0));
        imports.import("unkernel", "kw_host_jit_mmu", EntityType::Function(1));
        imports.import("unkernel", "kw_host_jit_free", EntityType::Function(4));

        let mut funcs = FunctionSection::new();
        funcs.function(0); // func 3: do_compile
        funcs.function(1); // func 4: do_mmu
        funcs.function(3); // func 5: call_slot_args
        funcs.function(4); // func 6: do_free

        let mut tables = TableSection::new();
        tables.table(EncTableType {
            element_type: RefType::FUNCREF,
            minimum: 16,
            maximum: Some(16),
            table64: false,
            shared: false,
        });

        let mut mems = MemorySection::new();
        mems.memory(EncMemoryType {
            minimum: 4,
            maximum: Some(4),
            memory64: false,
            shared: false,
            page_size_log2: None,
        });

        let mut exports = ExportSection::new();
        exports.export("memory", ExportKind::Memory, 0);
        exports.export("__indirect_function_table", ExportKind::Table, 0);
        exports.export("do_compile", ExportKind::Func, 3);
        exports.export("do_mmu", ExportKind::Func, 4);
        exports.export("call_slot_args", ExportKind::Func, 5);
        exports.export("do_free", ExportKind::Func, 6);

        let mut codes = CodeSection::new();
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::Call(0));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::Call(1));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::LocalGet(4));
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::CallIndirect {
                type_index: 2,
                table_index: 0,
            });
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::Call(2));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }

        let mut m = EncModule::new();
        m.section(&types);
        m.section(&imports);
        m.section(&funcs);
        m.section(&tables);
        m.section(&mems);
        m.section(&exports);
        m.section(&codes);
        m.finish()
    }

    #[test]
    fn kwir_dedup_scratch_reuse_and_wasm_slot_overwrite_consistency() {
        let engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let harness_mod = Module::new(&engine, &build_mini_harness_wasm()).unwrap();
        let mut store = Store::new(
            &engine,
            HostState::new(default_jit_cfg(None), None, None, true),
        );
        let mut linker = Linker::new(&engine);
        register_host_imports(&mut linker, true).unwrap();
        let inst = linker.instantiate(&mut store, &harness_mod).unwrap();
        let mem = inst.get_memory(&mut store, "memory").unwrap();
        let tbl = inst.get_table(&mut store, "__indirect_function_table");
        store.data_mut().memory = Some(mem);
        store.data_mut().table = tbl;

        let do_compile = inst
            .get_typed_func::<(i64, i64, i32, i32), i32>(&mut store, "do_compile")
            .unwrap();
        let call_slot = inst
            .get_typed_func::<i32, i64>(&mut store, "call_slot")
            .unwrap();

        let kwir = build_kwir_v1_add_goto(0x1000, 7, 0x1004, 1);
        mem.data_mut(&mut store)[0..kwir.len()].copy_from_slice(&kwir);
        assert_eq!(
            do_compile.call(&mut store, (0, kwir.len() as i64, 1, 1)).unwrap(),
            0
        );

        let cap_after_first = store.data().kwir_scratch.capacity();
        let ptr_after_first = store.data().kwir_scratch.as_ptr();
        let fn1 = store.data().native_slots[1].func;
        let code_bytes_after_first = store.data().jit_stats.ir_wire_code_bytes;
        let comp_ns_after_first = store.data().timing.ir_wire_compile_ns;
        assert_ne!(fn1, 0);
        assert!(code_bytes_after_first > 0);
        assert_eq!(store.data().kwir_cache_bytes, kwir.len());

        // Second compile of identical KWIR bytes into slot 2 hits `kwir_cache`:
        // zero reallocation on `kwir_scratch`, zero new arena bytes, zero compile_ns,
        // and identical native function pointer registered for slot 2.
        assert_eq!(
            do_compile.call(&mut store, (0, kwir.len() as i64, 2, 1)).unwrap(),
            0
        );
        assert_eq!(store.data().kwir_scratch.capacity(), cap_after_first);
        assert_eq!(store.data().kwir_scratch.as_ptr(), ptr_after_first);
        assert_eq!(store.data().native_slots[2].func, fn1);
        assert_eq!(
            store.data().jit_stats.ir_wire_code_bytes,
            code_bytes_after_first
        );
        assert_eq!(store.data().timing.ir_wire_compile_ns, comp_ns_after_first);
        assert_eq!(store.data().jit_stats.ir_wire_compiles, 2);

        // Overwriting slot 2 with a non-KWIR Wasm module must clear `native_slots[2].func`.
        let wasm_blk = build_jit_module_wasm(9876);
        mem.data_mut(&mut store)[0..wasm_blk.len()].copy_from_slice(&wasm_blk);
        assert_eq!(
            do_compile
                .call(&mut store, (0, wasm_blk.len() as i64, 2, 1))
                .unwrap(),
            0
        );
        assert_eq!(store.data().native_slots[2].func, 0);
        assert_eq!(store.data().native_slots[1].func, fn1);
        assert_eq!(call_slot.call(&mut store, 2).unwrap(), 9876);
    }

    #[test]
    fn kwir_p3a_l1_hot_target_cache_chains_across_xfer_and_respects_budget() {
        let engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let harness_mod = Module::new(&engine, &build_kwir_chain_harness_wasm()).unwrap();
        let mut store = Store::new(
            &engine,
            HostState::new(default_jit_cfg(None), None, None, true),
        );
        let mut linker = Linker::new(&engine);
        register_host_imports(&mut linker, true).unwrap();
        let inst = linker.instantiate(&mut store, &harness_mod).unwrap();
        let mem = inst.get_memory(&mut store, "memory").unwrap();
        let tbl = inst.get_table(&mut store, "__indirect_function_table");
        store.data_mut().memory = Some(mem);
        store.data_mut().table = tbl;

        let do_compile = inst
            .get_typed_func::<(i64, i64, i32, i32), i32>(&mut store, "do_compile")
            .unwrap();
        let do_mmu = inst
            .get_typed_func::<(i32, i64, i64, i64), i32>(&mut store, "do_mmu")
            .unwrap();
        let call_slot_args = inst
            .get_typed_func::<(i32, i64, i64, i64, i64), i64>(&mut store, "call_slot_args")
            .unwrap();

        // Memory layout inside 256 KiB linear memory:
        // - 0x0000..0x0400: compile staging buffer
        // - 0x1000..0x1400: `struct kw_regs` (800B)
        // - 0x2000: `cpu` base
        //   - +0x00000..+0x10000: 64 KiB `xfer` table (2048 * 2 * 16)
        //   - +0x10000: cur_slot (u32)
        //   - +0x10008: cur_entry (u32)
        //   - +0x10010: cur (i64)
        //   - +0x10020: slot_ref[16]
        //   - +0x10040: grow_thresh (u32)
        //   - +0x10050: irq_pending (u32)
        let x_off: usize = 0x1000;
        let cpu_off: usize = 0x2000;
        let xfer_off: usize = 0;
        let cur_slot_off: usize = 0x10000;
        let cur_entry_off: usize = 0x10008;
        let cur_off: usize = 0x10010;
        let slot_ref_off: usize = 0x10020;
        let grow_thresh_off: usize = 0x10040;
        let irqp_off: usize = cpu_off + 0x10050;

        let a12 = (xfer_off as u64) | ((cur_slot_off as u64) << 32);
        let b12 = (cur_entry_off as u64) | ((cur_off as u64) << 32);
        let c12 = (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32);
        assert_eq!(do_mmu.call(&mut store, (12, a12 as i64, b12 as i64, c12 as i64)).unwrap(), 0);
        let b13 = 16u64; // npool_max = 16, chain_grow_shift = 0
        assert_eq!(do_mmu.call(&mut store, (13, 0, b13 as i64, 0)).unwrap(), 0);

        let kwir_a = build_kwir_v1_add_goto(0x1000, 1, 0x2000, 1);
        let kwir_b = build_kwir_v1_add_goto(0x2000, 10, 0x1000, 1);

        mem.data_mut(&mut store)[0..kwir_a.len()].copy_from_slice(&kwir_a);
        assert_eq!(
            do_compile.call(&mut store, (0, kwir_a.len() as i64, 1, 1)).unwrap(),
            0
        );
        mem.data_mut(&mut store)[0..kwir_b.len()].copy_from_slice(&kwir_b);
        assert_eq!(
            do_compile.call(&mut store, (0, kwir_b.len() as i64, 2, 1)).unwrap(),
            0
        );

        // Populate `xfer` entries for pc=0x1000 (slot 1) and pc=0x2000 (slot 2).
        // Mark `cur_slot` closed (`0x8000`) so exit-growth hits check doesn't bail out.
        {
            let data = mem.data_mut(&mut store);
            let put_xfer = |data: &mut [u8], pc: u64, tidx: u64, pool_slot: u64| {
                let xs = (((pc >> 2) ^ (pc >> 13)) as usize) & 2047;
                let off = cpu_off + xfer_off + xs * 32;
                let slot_word = (tidx << 16) | 0x8000 | pool_slot;
                let info = (1u64 << 25) | (slot_word << 32); // target_ninsn = 1, boff = 0, entry_m = 0
                data[off..off + 8].copy_from_slice(&pc.to_le_bytes());
                data[off + 8..off + 16].copy_from_slice(&info.to_le_bytes());
            };
            put_xfer(data, 0x1000, 1, 1);
            put_xfer(data, 0x2000, 2, 2);
            let init_slot_word: u32 = (1 << 16) | 0x8000 | 1;
            data[cpu_off + cur_slot_off..cpu_off + cur_slot_off + 4]
                .copy_from_slice(&init_slot_word.to_le_bytes());
        }

        // Enter slot 1 with `jl = 9`: executes A (1) -> B (10) -> A -> B -> ...
        // 5x A + 5x B = 10 total blocks (9 chained transitions, 7 of them L1 cache hits!).
        let ret = call_slot_args
            .call(
                &mut store,
                (1, x_off as i64, cpu_off as i64, irqp_off as i64, 9),
            )
            .unwrap();
        assert_eq!(ret, 64); // jl_left == 0, CODE_DONE == 64
        {
            let data = mem.data(&store);
            let x0 = u64::from_le_bytes(data[x_off..x_off + 8].try_into().unwrap());
            let pc = u64::from_le_bytes(data[x_off + 256..x_off + 264].try_into().unwrap());
            assert_eq!(x0, 55);
            assert_eq!(pc, 0x1000);
            assert_eq!(data[cpu_off + slot_ref_off + 1], 1);
            assert_eq!(data[cpu_off + slot_ref_off + 2], 1);
        }

        // Overwrite slot 2 with a non-KWIR Wasm module -> clears `native_slots[2].func`,
        // so entering slot 1 stops cleanly after 1 block instead of chaining into slot 2.
        let wasm_blk = build_jit_module_wasm(123);
        mem.data_mut(&mut store)[0..wasm_blk.len()].copy_from_slice(&wasm_blk);
        assert_eq!(
            do_compile
                .call(&mut store, (0, wasm_blk.len() as i64, 2, 1))
                .unwrap(),
            0
        );
        mem.data_mut(&mut store)[x_off..x_off + 8].copy_from_slice(&0u64.to_le_bytes());
        let ret2 = call_slot_args
            .call(
                &mut store,
                (1, x_off as i64, cpu_off as i64, irqp_off as i64, 9),
            )
            .unwrap();
        assert_eq!(ret2, (9 << 8) | 64);
        let x0_after = u64::from_le_bytes(
            mem.data(&store)[x_off..x_off + 8].try_into().unwrap(),
        );
        assert_eq!(x0_after, 1);
    }

    #[test]
    fn kwir_cache_eviction_and_refcounted_arena_reclamation_zero_uaf() {
        let engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let harness_mod = Module::new(&engine, &build_kwir_chain_harness_wasm()).unwrap();
        let mut store = Store::new(
            &engine,
            HostState::new(default_jit_cfg(None), None, None, true),
        );
        let mut linker = Linker::new(&engine);
        register_host_imports(&mut linker, true).unwrap();
        let inst = linker.instantiate(&mut store, &harness_mod).unwrap();
        let mem = inst.get_memory(&mut store, "memory").unwrap();
        let tbl = inst.get_table(&mut store, "__indirect_function_table");
        store.data_mut().memory = Some(mem);
        store.data_mut().table = tbl;

        let do_compile = inst
            .get_typed_func::<(i64, i64, i32, i32), i32>(&mut store, "do_compile")
            .unwrap();
        let do_free = inst
            .get_typed_func::<i32, ()>(&mut store, "do_free")
            .unwrap();
        let call_slot_args = inst
            .get_typed_func::<(i32, i64, i64, i64, i64), i64>(&mut store, "call_slot_args")
            .unwrap();

        let kwir_a = build_kwir_v1_add_goto(0x1000, 7, 0x1004, 1);
        // Cap `kwir_cache` to fit at most 2 blocks so inserting a 3rd evicts A.
        store.data_mut().kwir_cache_max_bytes = kwir_a.len() * 2;

        let x_off: usize = 0x1000;
        let cpu_off: usize = 0x2000;

        // Compile A into slot 1 and slot 2 -> refcount(fn_a) == 3 (cache + slot 1 + slot 2).
        mem.data_mut(&mut store)[0..kwir_a.len()].copy_from_slice(&kwir_a);
        assert_eq!(do_compile.call(&mut store, (0, kwir_a.len() as i64, 1, 1)).unwrap(), 0);
        assert_eq!(do_compile.call(&mut store, (0, kwir_a.len() as i64, 2, 1)).unwrap(), 0);
        let fn_a = store.data().native_slots[1].func;
        assert_eq!(store.data().native_slots[2].func, fn_a);
        assert_eq!(store.data().native_block_refs.get(&fn_a).map(|e| e.0), Some(3));

        // Compile distinct B and C into slots 3 and 4 -> evicts A from `kwir_cache`,
        // dropping A's refcount from 3 -> 2 (MUST NOT free A while slots 1 & 2 are active!).
        let kwir_b = build_kwir_v1_add_goto(0x2000, 11, 0x2004, 1);
        let kwir_c = build_kwir_v1_add_goto(0x3000, 13, 0x3004, 1);
        mem.data_mut(&mut store)[0..kwir_b.len()].copy_from_slice(&kwir_b);
        assert_eq!(do_compile.call(&mut store, (0, kwir_b.len() as i64, 3, 1)).unwrap(), 0);
        mem.data_mut(&mut store)[0..kwir_c.len()].copy_from_slice(&kwir_c);
        assert_eq!(do_compile.call(&mut store, (0, kwir_c.len() as i64, 4, 1)).unwrap(), 0);
        assert_eq!(store.data().native_block_refs.get(&fn_a).map(|e| e.0), Some(2));

        // Both slot 1 and slot 2 still execute accurately (zero UAF!).
        mem.data_mut(&mut store)[x_off..x_off + 8].copy_from_slice(&100u64.to_le_bytes());
        assert_eq!(
            call_slot_args.call(&mut store, (1, x_off as i64, cpu_off as i64, 0, 10)).unwrap(),
            (10 << 8) | 64
        );
        assert_eq!(
            u64::from_le_bytes(mem.data(&store)[x_off..x_off + 8].try_into().unwrap()),
            107
        );

        // Free slot 2 -> refcount(fn_a) drops 2 -> 1; slot 1 still executes accurately.
        do_free.call(&mut store, 2).unwrap();
        assert_eq!(store.data().native_block_refs.get(&fn_a).map(|e| e.0), Some(1));
        assert_eq!(
            call_slot_args.call(&mut store, (1, x_off as i64, cpu_off as i64, 0, 10)).unwrap(),
            (10 << 8) | 64
        );
        assert_eq!(
            u64::from_le_bytes(mem.data(&store)[x_off..x_off + 8].try_into().unwrap()),
            114
        );

        // Free slot 1 -> refcount(fn_a) drops 1 -> 0 -> freed back to NativeCodeArena!
        do_free.call(&mut store, 1).unwrap();
        assert!(!store.data().native_block_refs.contains_key(&fn_a));
        assert!(
            store.data().native_jit.as_ref().unwrap().arena().free_list_len() >= 1,
            "unreferenced evicted block must be reclaimed to arena free list"
        );

        // Stress 120 distinct compile+free cycles: chunk count stays bounded at 1.
        for i in 0..120u64 {
            let kw = build_kwir_v1_add_goto(0x10_0000 + i * 4, i + 1, 0x10_0004 + i * 4, 1);
            mem.data_mut(&mut store)[0..kw.len()].copy_from_slice(&kw);
            assert_eq!(do_compile.call(&mut store, (0, kw.len() as i64, 5, 1)).unwrap(), 0);
            do_free.call(&mut store, 5).unwrap();
        }
        let nj = store.data().native_jit.as_ref().unwrap();
        assert_eq!(nj.arena().chunk_count(), 1);
    }

    #[test]
    fn kwir_direct_fd_table_and_fast_syscall_read_write_and_fallback() {
        let mut table = DirectFdTable::new_harness_default();
        assert!(table.slots[1].active && table.slots[1].kind == DirectFdKind::GuestStdout);
        assert!(table.slots[2].active && table.slots[2].kind == DirectFdKind::GuestStderr);
        assert!(!table.slots[3].active);
        assert!(!table.register_direct_fd(MAX_DIRECT_FDS as u32, DirectFdKind::GuestStdout, DIRECT_FD_WRITE));

        let mut stdout_buf = Vec::new();
        let mut stderr_buf = Vec::new();
        let mut gva = vec![0u8; 0x4000];
        let mut hw_perm = vec![0u8; (1 << 20) + 2];
        // Page 0 = RW, Page 1 = RW, Page 2 = unmapped (0).
        hw_perm[0] = 0x03;
        hw_perm[1] = 0x03;
        hw_perm[2] = 0x00;

        let msg = b"hello direct fd fast path across page!";
        gva[0xff0..0xff0 + msg.len()].copy_from_slice(msg);

        let mut regs = [0u64; 40];
        let irq = std::sync::atomic::AtomicU32::new(0);
        let mut host_ctx = SyscallFastHostCtx {
            guest_stdout: &raw mut stdout_buf,
            guest_stderr: &raw mut stderr_buf,
            quiet_guest: true,
            start_time: Instant::now(),
            direct_fds: &raw const table,
            is_mem32: true,
        };
        let mut ctx = NativeCtx::default();
        ctx.x_ptr = regs.as_mut_ptr() as *mut u8;
        ctx.guest_va_ptr = gva.as_mut_ptr();
        ctx.hw_perm_ptr = hw_perm.as_ptr();
        ctx.hw_va_limit = 0x4000;
        ctx.irqp_ptr = irq.as_ptr() as *const u8;
        ctx.syscall_host_data = (&raw mut host_ctx) as *mut std::ffi::c_void;

        // 1. Multi-page straddling SYS_write(1, 0xff0, msg.len()) -> zero-copy direct hit!
        regs[8] = 64;
        regs[0] = 1;
        regs[1] = 0xff0;
        regs[2] = msg.len() as u64;
        assert_eq!(unsafe { kwir_fast_syscall(&mut ctx) }, 1);
        assert_eq!(regs[0], msg.len() as u64);
        assert_eq!(stdout_buf, msg);

        // 2. Unmapped page SYS_write(1, 0x2000, 8) -> clean fallback (0), no bytes written!
        regs[8] = 64;
        regs[0] = 1;
        regs[1] = 0x2000;
        regs[2] = 8;
        assert_eq!(unsafe { kwir_fast_syscall(&mut ctx) }, 0);
        assert_eq!(stdout_buf, msg);

        // 3. clock_gettime (113), getpid (172), getuid (174), sched_yield (124)
        regs[8] = 113;
        regs[0] = 1;
        regs[1] = 0x200;
        assert_eq!(unsafe { kwir_fast_syscall(&mut ctx) }, 1);
        assert_eq!(regs[0], 0);
        let nsec = u64::from_le_bytes(gva[0x208..0x210].try_into().unwrap());
        assert!(nsec < 1_000_000_000);

        regs[8] = 172;
        assert_eq!(unsafe { kwir_fast_syscall(&mut ctx) }, 1);
        assert_eq!(regs[0], 1);

        regs[8] = 174;
        assert_eq!(unsafe { kwir_fast_syscall(&mut ctx) }, 1);
        assert_eq!(regs[0], 0);

        regs[8] = 124;
        assert_eq!(unsafe { kwir_fast_syscall(&mut ctx) }, 1);
        assert_eq!(regs[0], 0);

        // 4. Pipe HostFd zero-copy SYS_write (64) + SYS_read (63) + invalidate_direct_fd!
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn pipe(fds: *mut i32) -> i32;
                fn close(fd: i32) -> i32;
            }
            let mut fds = [-1i32; 2];
            assert_eq!(unsafe { pipe(fds.as_mut_ptr()) }, 0);
            assert!(table.register_direct_fd(10, DirectFdKind::HostFd(fds[1]), DIRECT_FD_WRITE));
            assert!(table.register_direct_fd(11, DirectFdKind::HostFd(fds[0]), DIRECT_FD_READ));

            let payload = b"pipe-zero-copy-ok";
            gva[0x300..0x300 + payload.len()].copy_from_slice(payload);
            regs[8] = 64;
            regs[0] = 10;
            regs[1] = 0x300;
            regs[2] = payload.len() as u64;
            assert_eq!(unsafe { kwir_fast_syscall(&mut ctx) }, 1);
            assert_eq!(regs[0], payload.len() as u64);

            regs[8] = 63;
            regs[0] = 11;
            regs[1] = 0x400;
            regs[2] = payload.len() as u64;
            assert_eq!(unsafe { kwir_fast_syscall(&mut ctx) }, 1);
            assert_eq!(regs[0], payload.len() as u64);
            assert_eq!(&gva[0x400..0x400 + payload.len()], payload);

            // Invalidating fd 10 immediately forces fallback (0)!
            table.invalidate_direct_fd(10);
            regs[8] = 64;
            regs[0] = 10;
            regs[1] = 0x300;
            regs[2] = 4;
            assert_eq!(unsafe { kwir_fast_syscall(&mut ctx) }, 0);
            assert_eq!(regs[2], 4);

            unsafe {
                close(fds[0]);
                close(fds[1]);
            }
        }

        table.clear_direct_fds();
        assert!(!table.slots[1].active);
        assert!(!table.slots[2].active);
    }

    #[test]
    fn native_xfer_alias_safe_invalidation_preserves_live_slot() {
        let cfg = JitConfig {
            caps: 0,
            strict: false,
            is_mem32: false,
            aot_cache_dir: None,
            winch_to_aot_dir: None,
            guest_idx_path: None,
            aot_wasm_opt: false,
            mmap_cache: false,
            adaptive_cost: false,
            dump_jit_dir: None,
            super_aot_collect: false,
            native_tuning: kwemu_clif::NativeJitTuning::default(),
        };
        let mut st = HostState::new(cfg, None, None, true);
        let pc_a = 0x4000_1000u64;
        let pc_b = pc_a ^ (1u64 << 30);
        let idx = kwemu_clif::native_xfer_idx(pc_a);
        assert_eq!(idx, kwemu_clif::native_xfer_idx(pc_b));

        let fn_a = 0x1111_0000usize;
        let fn_b = 0x2222_0000usize;
        st.native_slots.resize(4, NativeSlotMeta::default());
        st.native_slots[1].func = fn_a;
        st.native_slots[2].func = fn_b;

        let entry_ptr = (&raw mut st.native_xfer[idx]) as usize;
        // Slot 1 populates native_xfer[idx].
        st.native_xfer[idx] = TailLink {
            target_fn: fn_a,
            target_pc: pc_a,
            entry_and_ninsn: 0,
            slot_word: 0x8001,
        };
        st.slot_incoming_links.entry(1).or_default().push(entry_ptr);

        // Slot 2 collides on the same direct-mapped index and overwrites it.
        st.native_xfer[idx] = TailLink {
            target_fn: fn_b,
            target_pc: pc_b,
            entry_and_ninsn: 0,
            slot_word: 0x8002,
        };
        st.slot_incoming_links.entry(2).or_default().push(entry_ptr);

        // Invalidating slot 1 MUST NOT clobber slot 2's live entry!
        invalidate_native_slot(&mut st, 1);
        assert_eq!(st.native_xfer[idx].target_fn, fn_b);
        assert_eq!(st.native_xfer[idx].target_pc, pc_b);

        // Invalidating slot 2 MUST clear target_fn back to 0!
        invalidate_native_slot(&mut st, 2);
        assert_eq!(st.native_xfer[idx].target_fn, 0);
    }

    #[test]
    fn kwir_xfer_epoch_op16_invalidates_tail_links_native_xfer_and_known_targets() {
        let engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let harness_mod = Module::new(&engine, &build_kwir_chain_harness_wasm()).unwrap();
        let mut store = Store::new(
            &engine,
            HostState::new(default_jit_cfg(None), None, None, true),
        );
        let mut linker = Linker::new(&engine);
        register_host_imports(&mut linker, true).unwrap();
        let inst = linker.instantiate(&mut store, &harness_mod).unwrap();
        let mem = inst.get_memory(&mut store, "memory").unwrap();
        let tbl = inst.get_table(&mut store, "__indirect_function_table");
        store.data_mut().memory = Some(mem);
        store.data_mut().table = tbl;

        let do_compile = inst
            .get_typed_func::<(i64, i64, i32, i32), i32>(&mut store, "do_compile")
            .unwrap();
        let do_mmu = inst
            .get_typed_func::<(i32, i64, i64, i64), i32>(&mut store, "do_mmu")
            .unwrap();
        let call_slot_args = inst
            .get_typed_func::<(i32, i64, i64, i64, i64), i64>(&mut store, "call_slot_args")
            .unwrap();

        assert_eq!(kwir_grow_scale(512, 1), 1);
        assert_eq!(kwir_grow_scale(2048, 5), 2);
        assert_eq!(kwir_grow_scale(2048, 6), 4);
        assert_eq!(kwir_grow_scale(3072, 16), 12);

        let x_off: usize = 0x1000;
        let cpu_off: usize = 0x2000;
        let xfer_epoch_off: usize = 0x10060;
        assert_eq!(
            do_mmu.call(&mut store, (16, xfer_epoch_off as i64, 0, 0)).unwrap(),
            0
        );

        let kwir = build_kwir_v1_add_goto(0x1000, 1, 0x1004, 1);
        mem.data_mut(&mut store)[0..kwir.len()].copy_from_slice(&kwir);
        assert_eq!(
            do_compile.call(&mut store, (0, kwir.len() as i64, 1, 1)).unwrap(),
            0
        );

        // Initial enter observes epoch = 0.
        mem.data_mut(&mut store)[cpu_off + xfer_epoch_off..cpu_off + xfer_epoch_off + 8]
            .copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            call_slot_args.call(&mut store, (1, x_off as i64, cpu_off as i64, 0, 10)).unwrap(),
            (10 << 8) | 64
        );
        assert!(store.data().has_xfer_epoch);
        assert_eq!(store.data().last_xfer_epoch, 0);

        // Seed native_xfer and known_targets to verify epoch bump clears both.
        let pc = 0x4000_1000u64;
        let idx = kwemu_clif::native_xfer_idx(pc);
        let fn1 = store.data().native_slots[1].func;
        {
            let st = store.data_mut();
            st.native_xfer[idx] = TailLink {
                target_fn: fn1,
                target_pc: pc,
                entry_and_ninsn: 0,
                slot_word: 0x8001,
            };
            let entry_ptr = (&raw mut st.native_xfer[idx]) as usize;
            st.slot_incoming_links.entry(1).or_default().push(entry_ptr);
            st.known_targets.insert(pc, (1, fn1, 0, 1, 0x8001));
            st.slot_known_pcs.entry(1).or_default().push(pc);
        }

        // Same epoch (0): caches remain intact.
        assert_eq!(
            call_slot_args.call(&mut store, (1, x_off as i64, cpu_off as i64, 0, 10)).unwrap(),
            (10 << 8) | 64
        );
        assert_eq!(store.data().native_xfer[idx].target_fn, fn1);
        assert!(store.data().known_targets.contains_key(&pc));

        // Bump xfer_epoch to 1 (simulating setPgd / flushAll / flushRange):
        // next enter MUST invalidate native_xfer, slot_incoming_links, and known_targets.
        mem.data_mut(&mut store)[cpu_off + xfer_epoch_off..cpu_off + xfer_epoch_off + 8]
            .copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            call_slot_args.call(&mut store, (1, x_off as i64, cpu_off as i64, 0, 10)).unwrap(),
            (10 << 8) | 64
        );
        assert_eq!(store.data().last_xfer_epoch, 1);
        assert_eq!(store.data().native_xfer[idx].target_fn, 0);
        assert!(store.data().known_targets.is_empty());
        assert!(store.data().slot_incoming_links.is_empty());
        assert!(store.data().slot_known_pcs.is_empty());
    }

    #[test]
    fn native_xfer_two_way_set_invalidation_preserves_other_way() {
        let mut st = HostState::new(default_jit_cfg(None), None, None, true);
        let pc_a = 0x4000_3000u64;
        let pc_b = pc_a ^ (1u64 << 30);
        let set = native_xfer_set_idx(pc_a);
        assert_eq!(set, native_xfer_set_idx(pc_b));
        let w0 = set * NATIVE_XFER_WAYS;
        let w1 = w0 + 1;

        let fn_a = 0x1111_0000usize;
        let fn_b = 0x2222_0000usize;
        st.native_slots.resize(4, NativeSlotMeta::default());
        st.native_slots[1] = NativeSlotMeta {
            func: fn_a,
            is_region: false,
            has_side_exit: false,
            ro_sealed: true,
            ..Default::default()
        };
        st.native_slots[2] = NativeSlotMeta {
            func: fn_b,
            is_region: false,
            has_side_exit: false,
            ro_sealed: true,
            ..Default::default()
        };

        let ptr0 = (&raw mut st.native_xfer[w0]) as usize;
        let ptr1 = (&raw mut st.native_xfer[w1]) as usize;
        st.native_xfer[w0] = TailLink {
            target_fn: fn_a,
            target_pc: pc_a,
            entry_and_ninsn: 2u64 << 32,
            slot_word: 0x8001,
        };
        st.native_xfer[w1] = TailLink {
            target_fn: fn_b,
            target_pc: pc_b,
            entry_and_ninsn: 3u64 << 32,
            slot_word: 0x8002,
        };
        st.slot_incoming_links.entry(1).or_default().push(ptr0);
        st.slot_incoming_links.entry(2).or_default().push(ptr1);

        // Invalidating slot 1 clears way 0 while preserving way 1 in the same set!
        invalidate_native_slot(&mut st, 1);
        assert_eq!(st.native_xfer[w0].target_fn, 0);
        assert_eq!(st.native_xfer[w1].target_fn, fn_b);
        assert_eq!(st.native_xfer[w1].target_pc, pc_b);

        // Invalidating slot 2 clears way 1 as well.
        invalidate_native_slot(&mut st, 2);
        assert_eq!(st.native_xfer[w1].target_fn, 0);
    }

    #[test]
    fn kwir_ro_sealed_v2_to_non_ro_sealed_v2_tail_link_and_stale_op_stop66() {
        let engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let harness_mod = Module::new(&engine, &build_kwir_chain_harness_wasm()).unwrap();
        let mut store = Store::new(
            &engine,
            HostState::new(default_jit_cfg(None), None, None, true),
        );
        let mut linker = Linker::new(&engine);
        register_host_imports(&mut linker, true).unwrap();
        let inst = linker.instantiate(&mut store, &harness_mod).unwrap();
        let mem = inst.get_memory(&mut store, "memory").unwrap();
        let tbl = inst.get_table(&mut store, "__indirect_function_table");
        store.data_mut().memory = Some(mem);
        store.data_mut().table = tbl;

        let do_compile = inst
            .get_typed_func::<(i64, i64, i32, i32), i32>(&mut store, "do_compile")
            .unwrap();
        let do_mmu = inst
            .get_typed_func::<(i32, i64, i64, i64), i32>(&mut store, "do_mmu")
            .unwrap();
        let call_slot_args = inst
            .get_typed_func::<(i32, i64, i64, i64, i64), i64>(&mut store, "call_slot_args")
            .unwrap();

        let x_off: usize = 0x1000;
        let cpu_off: usize = 0x2000;
        let xfer_off: usize = 0;
        let cur_slot_off: usize = 0x10000;
        let cur_entry_off: usize = 0x10008;
        let cur_off: usize = 0x10010;
        let slot_ref_off: usize = 0x10020;
        let grow_thresh_off: usize = 0x10040;
        let irqp_off: usize = cpu_off + 0x10050;

        // Non-RO layout inside `cpu`:
        // - Block at +0x10100 (sizeof_block=0x40, op at +4, tgen at +8)
        // - tlb_x at +0x10200 (16 sets x 2 ways x 24B = 768B, gen at +8)
        let block_off: u32 = 0x10100;
        let block_op_off: usize = 4;
        let block_tgen_off: usize = 8;
        let sizeof_block: usize = 0x40;
        let tlb_x_off: usize = 0x10200;
        let xtlb_sets: usize = 16;
        let sizeof_xtlb: usize = 24;
        let xtlb_gen_off: usize = 8;

        let a12 = (xfer_off as u64) | ((cur_slot_off as u64) << 32);
        let b12 = (cur_entry_off as u64) | ((cur_off as u64) << 32);
        let c12 = (slot_ref_off as u64) | ((grow_thresh_off as u64) << 32);
        assert_eq!(
            do_mmu
                .call(&mut store, (12, a12 as i64, b12 as i64, c12 as i64))
                .unwrap(),
            0
        );
        assert_eq!(do_mmu.call(&mut store, (13, 0, 16, 0)).unwrap(), 0);
        let a15 = (block_op_off as u64) | ((block_tgen_off as u64) << 32);
        let b15 = (tlb_x_off as u64) | ((xtlb_sets as u64) << 32);
        let c15 = (sizeof_block as u64)
            | ((sizeof_xtlb as u64) << 16)
            | ((xtlb_gen_off as u64) << 32);
        assert_eq!(
            do_mmu
                .call(&mut store, (15, a15 as i64, b15 as i64, c15 as i64))
                .unwrap(),
            0
        );

        let build_v2_single = |flags: u16,
                               start_pc: u64,
                               add_imm: u64,
                               target_pc: u64,
                               n_insn: u16,
                               expected_op: u32,
                               boff: u32|
         -> Vec<u8> {
            let imms = [add_imm, target_pc];
            let insts = [
                kwemu_clif::WireInst {
                    op: kwemu_clif::IrOp::GetX,
                    ty: kwemu_clif::IrTy::I64,
                    fl: 0,
                    aux: 0,
                    a: kwemu_clif::NO_VAL,
                    b: kwemu_clif::NO_VAL,
                    c: kwemu_clif::NO_VAL,
                    aux16: 0,
                },
                kwemu_clif::WireInst {
                    op: kwemu_clif::IrOp::K64,
                    ty: kwemu_clif::IrTy::I64,
                    fl: 0,
                    aux: 0,
                    a: kwemu_clif::NO_VAL,
                    b: kwemu_clif::NO_VAL,
                    c: kwemu_clif::NO_VAL,
                    aux16: 0,
                },
                kwemu_clif::WireInst {
                    op: kwemu_clif::IrOp::Add64,
                    ty: kwemu_clif::IrTy::I64,
                    fl: 0,
                    aux: 0,
                    a: 0,
                    b: 1,
                    c: kwemu_clif::NO_VAL,
                    aux16: 0,
                },
                kwemu_clif::WireInst {
                    op: kwemu_clif::IrOp::SetX,
                    ty: kwemu_clif::IrTy::Void,
                    fl: 0,
                    aux: 0,
                    a: 2,
                    b: kwemu_clif::NO_VAL,
                    c: kwemu_clif::NO_VAL,
                    aux16: 0,
                },
                kwemu_clif::WireInst {
                    op: kwemu_clif::IrOp::TermGoto,
                    ty: kwemu_clif::IrTy::Void,
                    fl: 0,
                    aux: 0,
                    a: kwemu_clif::NO_VAL,
                    b: kwemu_clif::NO_VAL,
                    c: kwemu_clif::NO_VAL,
                    aux16: 1,
                },
            ];
            let mut w = Vec::new();
            w.extend_from_slice(&kwemu_clif::KWIR_MAGIC.to_le_bytes());
            w.extend_from_slice(&kwemu_clif::KWIR_VERSION_V2.to_le_bytes());
            w.extend_from_slice(&flags.to_le_bytes());
            w.extend_from_slice(&1u16.to_le_bytes());
            w.extend_from_slice(&0u16.to_le_bytes());
            w.extend_from_slice(&0u32.to_le_bytes());
            w.extend_from_slice(&start_pc.to_le_bytes());
            w.extend_from_slice(&(cur_entry_off as u32).to_le_bytes());
            w.extend_from_slice(&(cur_off as u32).to_le_bytes());
            let payload_off =
                (kwemu_clif::KWIR_V2_HEADER_SIZE + kwemu_clif::KWIR_V2_MEMBER_SIZE) as u32;
            w.extend_from_slice(&0u16.to_le_bytes());
            w.extend_from_slice(&(insts.len() as u16).to_le_bytes());
            w.extend_from_slice(&(imms.len() as u16).to_le_bytes());
            w.extend_from_slice(&n_insn.to_le_bytes());
            w.extend_from_slice(&0x10u16.to_le_bytes());
            w.extend_from_slice(&0u16.to_le_bytes());
            w.extend_from_slice(&expected_op.to_le_bytes());
            w.extend_from_slice(&start_pc.to_le_bytes());
            w.extend_from_slice(&boff.to_le_bytes());
            w.extend_from_slice(&payload_off.to_le_bytes());
            for &imm in &imms {
                w.extend_from_slice(&imm.to_le_bytes());
            }
            for wi in &insts {
                w.push(wi.op as u8);
                w.push(wi.ty as u8);
                w.push(wi.fl);
                w.push(wi.aux);
                w.extend_from_slice(&wi.a.to_le_bytes());
                w.extend_from_slice(&wi.b.to_le_bytes());
                w.extend_from_slice(&wi.c.to_le_bytes());
                w.extend_from_slice(&wi.aux16.to_le_bytes());
            }
            w
        };

        // Slot 1: `ro_sealed` v2 caller A (0x1000): X0 += 5; goto 0x2000
        let kwir_a = build_v2_single(kwemu_clif::FLAG_RO_SEALED, 0x1000, 5, 0x2000, 2, 0, 0);
        // Slot 2: `!ro_sealed` v2 target B (0x2000): X0 += 100; goto 0x9000 (n_insn = 3)
        let kwir_b = build_v2_single(0, 0x2000, 100, 0x9000, 3, 777, block_off);

        mem.data_mut(&mut store)[0..kwir_a.len()].copy_from_slice(&kwir_a);
        assert_eq!(
            do_compile
                .call(&mut store, (0, kwir_a.len() as i64, 1, 1))
                .unwrap(),
            0
        );
        mem.data_mut(&mut store)[0..kwir_b.len()].copy_from_slice(&kwir_b);
        assert_eq!(
            do_compile
                .call(&mut store, (0, kwir_b.len() as i64, 2, 1))
                .unwrap(),
            0
        );
        assert!(store.data().native_slots[1].ro_sealed);
        assert!(!store.data().native_slots[2].ro_sealed);

        // Seed `xfer` for pc=0x2000 -> slot 2 (`n_insn = 3`), plus valid Block & tlb_x for B.
        let xs_b = (((0x2000u64 >> 2) ^ (0x2000u64 >> 13)) as usize) & 2047;
        let xfer_b_off = cpu_off + xfer_off + xs_b * 32;
        {
            let data = mem.data_mut(&mut store);
            let slot_word_b: u64 = (2u64 << 16) | 0x8000 | 2;
            let info_b = ((block_off as u64) >> 3) | (3u64 << 25) | (slot_word_b << 32);
            data[xfer_b_off..xfer_b_off + 8].copy_from_slice(&0x2000u64.to_le_bytes());
            data[xfer_b_off + 8..xfer_b_off + 16].copy_from_slice(&info_b.to_le_bytes());
            // Mark caller A closed (`0x8001`).
            let slot_word_a: u32 = (1 << 16) | 0x8000 | 1;
            data[cpu_off + cur_slot_off..cpu_off + cur_slot_off + 4]
                .copy_from_slice(&slot_word_a.to_le_bytes());
            // Populate valid Block.op = 777, Block.tgen = 42, and tlb_x[xset][0].gen = 42.
            let b_addr = cpu_off + block_off as usize;
            data[b_addr + block_op_off..b_addr + block_op_off + 4]
                .copy_from_slice(&777u32.to_le_bytes());
            data[b_addr + block_tgen_off..b_addr + block_tgen_off + 8]
                .copy_from_slice(&42u64.to_le_bytes());
            let xset = ((0x2000u64 >> 12) as usize) & (xtlb_sets - 1);
            let xtlb_addr = cpu_off + tlb_x_off + (2 * xset) * sizeof_xtlb + xtlb_gen_off;
            data[xtlb_addr..xtlb_addr + 8].copy_from_slice(&42u64.to_le_bytes());
        }

        // 1. First call warms & patches `ro_sealed A -> !ro_sealed B` TailLink!
        mem.data_mut(&mut store)[x_off..x_off + 8].copy_from_slice(&1u64.to_le_bytes());
        let r1 = call_slot_args
            .call(
                &mut store,
                (1, x_off as i64, cpu_off as i64, irqp_off as i64, 50),
            )
            .unwrap();
        assert_eq!(r1, ((50 - 3) << 8) | 64);
        assert_eq!(
            u64::from_le_bytes(mem.data(&store)[x_off..x_off + 8].try_into().unwrap()),
            106
        );
        assert!(
            store
                .data()
                .slot_incoming_links
                .get(&2)
                .is_some_and(|v| !v.is_empty()),
            "!ro_sealed v2 target B must be patched into A's TailLink and tracked for SMC"
        );
        assert!(store.data().known_targets.contains_key(&0x2000));

        // 2. Wipe `xfer` entry for 0x2000 so the ONLY way A reaches B is via the patched
        //    direct native `TailLink`! Reset `cur_slot` to A and verify direct execution.
        {
            let data = mem.data_mut(&mut store);
            data[xfer_b_off..xfer_b_off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
            let slot_word_a: u32 = (1 << 16) | 0x8000 | 1;
            data[cpu_off + cur_slot_off..cpu_off + cur_slot_off + 4]
                .copy_from_slice(&slot_word_a.to_le_bytes());
            data[x_off..x_off + 8].copy_from_slice(&2u64.to_le_bytes());
        }
        let r2 = call_slot_args
            .call(
                &mut store,
                (1, x_off as i64, cpu_off as i64, irqp_off as i64, 50),
            )
            .unwrap();
        assert_eq!(r2, ((50 - 3) << 8) | 64);
        assert_eq!(
            u64::from_le_bytes(mem.data(&store)[x_off..x_off + 8].try_into().unwrap()),
            107
        );
        assert_eq!(
            u64::from_le_bytes(
                mem.data(&store)[x_off + 256..x_off + 264]
                    .try_into()
                    .unwrap()
            ),
            0x9000
        );

        // 3. Mutate `Block.op` for B to stale (`9999`): direct native `TailLink` A -> B
        //    MUST bail cleanly on B's entry check with `CODE_DONE_STOP (66)`, refunding
        //    `n_insn = 3` back to `50`, preserving A's `X0 += 5`, setting `PC = 0x2000`,
        //    `*cur_slot = B's slot_word`, and `*cur = -1`!
        {
            let data = mem.data_mut(&mut store);
            let b_addr = cpu_off + block_off as usize;
            data[b_addr + block_op_off..b_addr + block_op_off + 4]
                .copy_from_slice(&9999u32.to_le_bytes());
            let slot_word_a: u32 = (1 << 16) | 0x8000 | 1;
            data[cpu_off + cur_slot_off..cpu_off + cur_slot_off + 4]
                .copy_from_slice(&slot_word_a.to_le_bytes());
            data[x_off..x_off + 8].copy_from_slice(&10u64.to_le_bytes());
        }
        let r3 = call_slot_args
            .call(
                &mut store,
                (1, x_off as i64, cpu_off as i64, irqp_off as i64, 50),
            )
            .unwrap();
        assert_eq!(r3, (50 << 8) | 66);
        {
            let data = mem.data(&store);
            let x0 = u64::from_le_bytes(data[x_off..x_off + 8].try_into().unwrap());
            let pc = u64::from_le_bytes(data[x_off + 256..x_off + 264].try_into().unwrap());
            let cur_slot = u32::from_le_bytes(
                data[cpu_off + cur_slot_off..cpu_off + cur_slot_off + 4]
                    .try_into()
                    .unwrap(),
            );
            let cur = i64::from_le_bytes(
                data[cpu_off + cur_off..cpu_off + cur_off + 8]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(x0, 15, "A's X0 update must be preserved on B stale stop66");
            assert_eq!(pc, 0x2000);
            assert_eq!(cur_slot, (2 << 16) | 0x8000 | 2);
            assert_eq!(cur, -1);
        }
    }
}
