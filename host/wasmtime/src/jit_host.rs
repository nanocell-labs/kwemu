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
use crate::super_aot::{InputModule, SuperModuleRuntime};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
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
            |caller: Caller<'_, HostState>, op: i32, a: i64, b: i64, c: i64| -> i32 {
                let op_u32 = op as u32;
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

fn handle_jit_free(caller: &mut Caller<'_, HostState>, slot: u32) {
    caller.data_mut().slot_hashes.remove(&slot);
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
}
