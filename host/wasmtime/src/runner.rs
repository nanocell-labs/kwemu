// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Harness loader and runners for guest ELFs (`kwh_buf` / `kwh_run`) and
//! kwemu Wasm unit-test modules (`run_tests`).

use crate::bg_aot::{AotPrefetcher, BgAotPool, BgQos};
use crate::caps::{
    CAP_CHAIN, CAP_EAGER, CAP_FAST_FP, CAP_FAST_JIT, CAP_FMA, CAP_HW_MMU, CAP_NO_BRANCH_HINT,
    CAP_NO_BUDGET, CAP_RELOCATABLE, CAP_RO_ZERO_SMC, CAP_SDOT, CAP_SIMD, CAP_TAIL, CAP_V2,
    CAP_WIDE_MUL, ProbedCaps,
};
use crate::engine::{
    AotProfileArg, BackendKind, CompilerKind, EngineTuning, InliningArg, OptLevelArg, RegallocArg,
    atomic_write, build_engine, build_engine_with_options, effective_compiler, engine_fingerprint,
    file_stat_key, find_wasm_opt, lower_to_mem32,
};
use crate::hw_mmu::{APERTURE_PAGES, HwMmuController, HwMmuMemoryCreator};
use crate::jit_host::{HostState, JitConfig, JitStats, TimingStats, register_host_imports};
use crate::super_aot::{
    InputModule, SUPER_MANIFEST_VERSION, SuperAotManifest, SuperLinkOptions, SuperModuleRuntime,
    SuperPgoProfile, get_reg_abi_adaptive, get_reg_abi_k, link_super_module,
};
use clap::ValueEnum;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use wasm_encoder::reencode::{self, Reencode};
use wasm_encoder::{EntityType, Instruction, Module as EncModule, TypeSection, ValType};
use wasmparser::{CompositeInnerType, Operator, Parser, Payload, TypeRef};
use wasmtime::error::Context;
use wasmtime::{Engine, Linker, Memory, MemoryType, Module, Result, Store, Trap, bail};

/// Speculative zero-`hw_perm` host-trap recovery capability bit (bit 20 = 1048576;
/// opt-in via `--spec-zero-hwperm` / `KWEMU_SPEC_ZERO_HWPERM=1`, requires `CAP_HW_MMU`
/// + `CAP_HW_MMU_EXACT` + `kw_spec_jit_tramp`).
pub const CAP_SPEC_ZERO_HWPERM: u32 = 1 << 20;

/// Check whether `KWEMU_SPEC_ZERO_HWPERM` env override enables speculative zero-`hw_perm`.
pub fn spec_zero_hwperm_env_enabled() -> bool {
    std::env::var("KWEMU_SPEC_ZERO_HWPERM")
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum JitModePreset {
    Off,
    Default,
    Eager,
    V2,
    Chain,
    Nosimd,
    Nofma,
    Relocatable,
}

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub backend: BackendKind,
    pub aot_compiler: CompilerKind,
    pub aot_profile: AotProfileArg,
    pub opt_level: OptLevelArg,
    pub regalloc: RegallocArg,
    pub inlining: InliningArg,
    pub unwind_info: bool,
    pub address_map: bool,
    pub table_lazy_init: bool,
    pub guard_before_memory: bool,
    pub memory_init_cow: bool,
    pub alias_analysis: bool,
    pub licm: bool,
    pub func_align_log2: u8,
    pub spectre_mitigations: bool,
    pub pauth: bool,
    pub pooling: bool,
    pub bg_serialize: bool,
    pub bg_threads: usize,
    pub harness_threads: Option<usize>,
    pub bg_qos: BgQos,
    pub harness_qos: BgQos,
    pub aot_wasm_opt: bool,
    pub aot_wasm_opt_level: String,
    pub winch_to_aot: Option<PathBuf>,
    pub mmap_cache: bool,
    pub prefetch_cache: bool,
    pub adaptive_cost: bool,
    pub wasm_path: PathBuf,
    pub mem32: bool,
    pub hw_mmu: bool,
    pub spec_zero_hwperm: bool,
    pub no_budget: bool,
    pub fast_fp: bool,
    pub ir_wire: bool,
    pub ro_zero_smc: bool,
    pub no_ro_zero_smc: bool,
    pub epoch_timeout_ms: u64,
    pub wasm_opt: Option<PathBuf>,
    pub aot_cache: Option<PathBuf>,
    pub jit_mode: Option<JitModePreset>,
    pub jit_off: bool,
    pub eager: bool,
    pub v2: bool,
    pub no_v2: bool,
    pub chain: bool,
    pub no_chain: bool,
    pub relocatable: bool,
    pub fast_jit: bool,
    pub no_fast_jit: bool,
    pub no_simd: bool,
    pub no_fma: bool,
    pub no_sdot: bool,
    pub no_tail: bool,
    pub no_wide_mul: bool,
    pub no_branch_hint: bool,
    pub branch_hint: bool,
    pub dump_jit: Option<PathBuf>,
    pub super_aot: bool,
    pub super_aot_dir: Option<PathBuf>,
    pub super_aot_pgo: bool,
    pub super_aot_direct_calls: bool,
    pub super_aot_max_targets: usize,
    pub super_aot_pgo_recompile: bool,
    pub super_aot_pgo_profile: Option<PathBuf>,
    pub quiet_guest: bool,
    pub strict: bool,
}

#[derive(Debug, Serialize)]
pub struct RunReport {
    pub backend: String,
    pub opt_level: String,
    pub mem32: bool,
    pub hw_mmu: bool,
    pub spec_zero_hwperm: bool,
    pub spec_hwperm_traps: u64,
    pub caps: u32,
    pub guest: String,
    pub exit_status: i32,
    pub instret: u64,
    pub mips: f64,
    pub stdout_sha256: String,
    pub stdout_bytes: usize,
    pub timing_ns: TimingStats,
    pub jit: JitStats,
}

#[derive(Debug, Serialize)]
pub struct UnitReport {
    pub backend: String,
    pub opt_level: String,
    pub mem32: bool,
    pub caps: u32,
    pub unit_wasm: String,
    pub passed: u64,
    pub skipped: u64,
    pub failed: u32,
    pub branch_hints: u64,
    pub timing_ns: TimingStats,
    pub jit: JitStats,
}

/// Resolve final `kw_host_jit_caps` bitmask from probed features + CLI flags.
pub fn compute_caps(
    opts: &RunOptions,
    probed: &ProbedCaps,
    actual_mem32: bool,
    hw_mmu_ready: bool,
) -> u32 {
    if opts.jit_off || opts.jit_mode == Some(JitModePreset::Off) {
        return 0;
    }
    let compiler = effective_compiler(opts.backend, opts.aot_compiler);
    let is_winch = compiler == CompilerKind::Winch;
    let winch_compat = opts.aot_profile == AotProfileArg::WinchCompat;
    let reloc = opts.relocatable
        || opts.backend == BackendKind::Aot
        || opts.aot_cache.is_some()
        || opts.winch_to_aot.is_some()
        || opts.super_aot
        || opts.super_aot_dir.is_some()
        || opts.jit_mode == Some(JitModePreset::Relocatable);
    let enable_hw_mmu = actual_mem32 && opts.hw_mmu && hw_mmu_ready && !opts.pooling;

    let mut caps = probed.base_caps(
        actual_mem32,
        is_winch || winch_compat,
        reloc,
        enable_hw_mmu,
    );
    if winch_compat {
        // Match the exact capability mask Winch emits on aarch64 so `--backend aot
        // --aot-profile winch-compat` achieves 100% cache hits on `.cwasm` files
        // precompiled in the background by `--backend winch --winch-to-aot <dir>`.
        caps &= !(CAP_FMA | CAP_SDOT | CAP_TAIL | CAP_V2 | CAP_WIDE_MUL);
        caps |= CAP_FAST_JIT | CAP_NO_BRANCH_HINT;
    }

    // Preset modes
    if let Some(mode) = opts.jit_mode {
        match mode {
            JitModePreset::Off => return 0,
            JitModePreset::Default => {}
            JitModePreset::Eager => caps |= CAP_EAGER,
            JitModePreset::V2 => caps |= CAP_V2,
            JitModePreset::Chain => caps |= CAP_CHAIN,
            JitModePreset::Nosimd => caps &= !(CAP_SIMD | CAP_FMA | CAP_SDOT),
            JitModePreset::Nofma => caps &= !CAP_FMA,
            JitModePreset::Relocatable => caps |= CAP_RELOCATABLE,
        }
    }

    // Explicit flag overrides
    if opts.eager {
        caps |= CAP_EAGER;
    }
    if opts.v2 && !winch_compat {
        caps |= CAP_V2;
    }
    if opts.no_v2 {
        caps &= !CAP_V2;
    }
    if opts.chain {
        caps |= CAP_CHAIN;
    }
    if opts.no_chain {
        caps &= !CAP_CHAIN;
    }
    if opts.relocatable {
        caps |= CAP_RELOCATABLE;
    }
    if opts.fast_jit {
        caps |= CAP_FAST_JIT;
    }
    if opts.no_fast_jit {
        caps &= !CAP_FAST_JIT;
    }
    if opts.no_simd {
        caps &= !(CAP_SIMD | CAP_FMA | CAP_SDOT);
    }
    if opts.no_fma {
        caps &= !CAP_FMA;
    }
    if opts.no_sdot {
        caps &= !CAP_SDOT;
    }
    if opts.no_tail {
        caps &= !CAP_TAIL;
    }
    if opts.no_wide_mul {
        caps &= !CAP_WIDE_MUL;
    }
    if opts.no_branch_hint {
        caps |= CAP_NO_BRANCH_HINT;
    }
    if opts.branch_hint {
        caps &= !CAP_NO_BRANCH_HINT;
    }
    if opts.no_budget {
        caps |= CAP_NO_BUDGET;
    }
    if opts.fast_fp {
        caps |= CAP_FAST_FP;
    }
    if opts.ir_wire {
        caps |= crate::caps::CAP_IR_WIRE;
    }
    if opts.ro_zero_smc {
        caps |= CAP_RO_ZERO_SMC;
    }
    if opts.no_ro_zero_smc {
        caps &= !CAP_RO_ZERO_SMC;
    }
    if opts.spec_zero_hwperm && enable_hw_mmu && (caps & crate::caps::CAP_HW_MMU_EXACT) != 0 {
        caps |= CAP_SPEC_ZERO_HWPERM;
    }

    caps
}

/// Rewrite a lowered memory32/table32 harness `.wasm` so all `call_indirect`
/// entries of `JitFn` signature `(i64, i64, i64, i64) -> i64` on table 0
/// (`jitcore.zig::enter` and `enterXfer`) invoke host import
/// `env.kw_spec_jit_tramp(x, cpu, irqp, budget, tidx) -> i64`, enabling
/// `Trap::MemoryOutOfBounds` catch & resume without unwinding `kwh_run`.
pub fn instrument_harness_spec_tramp(wasm_bytes: &[u8]) -> Result<(Vec<u8>, usize)> {
    let mut num_imported_funcs: u32 = 0;
    let mut total_types: u32 = 0;
    let mut jit_fn_types: HashSet<u32> = HashSet::new();

    for payload in Parser::new(0).parse_all(wasm_bytes) {
        match payload.context("wasmparser scan of harness failed")? {
            Payload::TypeSection(reader) => {
                for rec_group in reader {
                    let rg = rec_group.context("bad rec group in harness")?;
                    for st in rg.into_types() {
                        if let CompositeInnerType::Func(ft) = st.composite_type.inner {
                            if ft.params()
                                == [
                                    wasmparser::ValType::I64,
                                    wasmparser::ValType::I64,
                                    wasmparser::ValType::I64,
                                    wasmparser::ValType::I64,
                                ]
                                && ft.results() == [wasmparser::ValType::I64]
                            {
                                jit_fn_types.insert(total_types);
                            }
                        }
                        total_types += 1;
                    }
                }
            }
            Payload::ImportSection(reader) => {
                for imp in reader.into_imports() {
                    let imp = imp.context("bad import in harness")?;
                    if matches!(imp.ty, TypeRef::Func(_) | TypeRef::FuncExact(_)) {
                        num_imported_funcs += 1;
                    }
                }
            }
            _ => {}
        }
    }

    if jit_fn_types.is_empty() {
        return Ok((wasm_bytes.to_vec(), 0));
    }

    struct SpecTrampReencoder {
        num_imported_funcs: u32,
        tramp_type_idx: u32,
        jit_fn_types: HashSet<u32>,
        replaced: usize,
    }

    impl Reencode for SpecTrampReencoder {
        type Error = std::convert::Infallible;

        fn function_index(&mut self, func: u32) -> std::result::Result<u32, reencode::Error<Self::Error>> {
            Ok(if func >= self.num_imported_funcs {
                func + 1
            } else {
                func
            })
        }

        fn parse_type_section(
            &mut self,
            types: &mut TypeSection,
            section: wasmparser::TypeSectionReader<'_>,
        ) -> std::result::Result<(), reencode::Error<Self::Error>> {
            reencode::utils::parse_type_section(self, types, section)?;
            types.ty().function(
                [
                    ValType::I64,
                    ValType::I64,
                    ValType::I64,
                    ValType::I64,
                    ValType::I32,
                ],
                [ValType::I64],
            );
            Ok(())
        }

        fn parse_import_section(
            &mut self,
            imports: &mut wasm_encoder::ImportSection,
            section: wasmparser::ImportSectionReader<'_>,
        ) -> std::result::Result<(), reencode::Error<Self::Error>> {
            reencode::utils::parse_import_section(self, imports, section)?;
            imports.import(
                "env",
                "kw_spec_jit_tramp",
                EntityType::Function(self.tramp_type_idx),
            );
            Ok(())
        }

        fn parse_function_body(
            &mut self,
            code: &mut wasm_encoder::CodeSection,
            func: wasmparser::FunctionBody<'_>,
        ) -> std::result::Result<(), reencode::Error<Self::Error>> {
            let mut locals = Vec::new();
            for local in func.get_locals_reader()? {
                let (cnt, ty) = local?;
                locals.push((cnt, self.val_type(ty)?));
            }
            let mut out = wasm_encoder::Function::new(locals);
            for op in func.get_operators_reader()? {
                let op = op?;
                match op {
                    Operator::CallIndirect {
                        type_index,
                        table_index: 0,
                    } if self.jit_fn_types.contains(&type_index) => {
                        out.instruction(&Instruction::Call(self.num_imported_funcs));
                        self.replaced += 1;
                    }
                    other => {
                        let inst = self.instruction(other)?;
                        out.instruction(&inst);
                    }
                }
            }
            code.function(&out);
            Ok(())
        }
    }

    let mut re = SpecTrampReencoder {
        num_imported_funcs,
        tramp_type_idx: total_types,
        jit_fn_types,
        replaced: 0,
    };
    let mut out_mod = EncModule::new();
    re.parse_core_module(&mut out_mod, Parser::new(0), wasm_bytes)
        .map_err(|e| wasmtime::format_err!("failed to instrument harness for spec-zero-hwperm: {e}"))?;
    Ok((out_mod.finish(), re.replaced))
}

/// Register the `env.kw_spec_jit_tramp` host trap-recovery trampoline on `linker`.
fn register_spec_jit_tramp(linker: &mut Linker<HostState>) -> Result<()> {
    let debug = std::env::var_os("KWEMU_SPEC_DEBUG").is_some();
    let call_count = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let sync_count = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let cc_bg = Arc::clone(&call_count);
    let sc_bg = Arc::clone(&sync_count);

    thread_local! {
        static SPEC_CACHE: std::cell::RefCell<(
            usize, // store/engine generation tag (hw_mmu Arc ptr)
            u64,   // last_compiles
            u64,   // last_frees
            Vec<Option<wasmtime::TypedFunc<(i64, i64, i64, i64), i64>>>,
        )> = const { std::cell::RefCell::new((0, 0, 0, Vec::new())) };
    }

    linker.func_wrap(
        "env",
        "kw_spec_jit_tramp",
        move |mut caller: wasmtime::Caller<'_, HostState>,
              x: i64,
              cpu: i64,
              irqp: i64,
              budget: i64,
              tidx: i32|
              -> Result<i64> {
            let tidx_u = tidx as usize;
            let compiles_now = caller.data().jit_stats.compiles;
            let frees_now = caller.data().jit_stats.frees;
            let store_tag = caller
                .data()
                .hw_mmu
                .as_ref()
                .map_or(0usize, |c| Arc::as_ptr(c) as usize);

            if debug {
                let n = cc_bg.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n == 1 || n % 50_000 == 0 {
                    eprintln!(
                        "[spec-tramp] calls={n} syncs={}",
                        sc_bg.load(std::sync::atomic::Ordering::Relaxed)
                    );
                }
            }

            let (cached_fn, need_compile_sync) = SPEC_CACHE.with(|cell| {
                let mut st = cell.borrow_mut();
                let changed = st.0 != store_tag || st.1 != compiles_now || st.2 != frees_now;
                if changed {
                    st.0 = store_tag;
                    st.1 = compiles_now;
                    st.2 = frees_now;
                    st.3.clear();
                }
                let f = st.3.get(tidx_u).and_then(|o| o.clone());
                (f, changed)
            });

            if let (Some(ctrl), Some(mem)) = (caller.data().hw_mmu.clone(), caller.data().memory) {
                if need_compile_sync {
                    ctrl.mark_sync_dirty();
                }
                let synced = ctrl.sync_from_hw_perm_if_dirty(mem.data(&caller));
                if debug && synced > 0 {
                    sc_bg.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }

            let typed_fn = match cached_fn {
                Some(f) => f,
                None => {
                    let Some(table) = caller.data().table else {
                        return Ok(budget << 8);
                    };
                    let Some(wasmtime::Ref::Func(Some(func))) = table.get(&mut caller, tidx as u64)
                    else {
                        return Ok(budget << 8);
                    };
                    let f = func.typed::<(i64, i64, i64, i64), i64>(&caller)?;
                    if tidx_u < 16384 {
                        SPEC_CACHE.with(|cell| {
                            let mut st = cell.borrow_mut();
                            if st.3.len() <= tidx_u {
                                st.3.resize(tidx_u + 1, None);
                            }
                            st.3[tidx_u] = Some(f.clone());
                        });
                    }
                    f
                }
            };

            match typed_fn.call(&mut caller, (x, cpu, irqp, budget)) {
                Ok(res) => {
                    // Syscalls (67: mprotect/munmap/brk/mmap) can modify `hw_perm` in place
                    // without calling `kw_host_jit_mmu`; mark dirty so the next entry syncs.
                    let code = (res & 0xff) as u32;
                    if code == 67 {
                        if let Some(ctrl) = caller.data().hw_mmu.as_ref() {
                            ctrl.mark_sync_dirty();
                        }
                    }
                    Ok(res)
                }
                Err(err) => {
                    if err.downcast_ref::<Trap>() == Some(&Trap::MemoryOutOfBounds) {
                        let trap_n = if let Some(ctrl) = caller.data().hw_mmu.as_ref() {
                            ctrl.mark_sync_dirty();
                            let n = ctrl.record_spec_trap();
                            if n >= 64 {
                                ctrl.disable_spec_elide();
                            }
                            n
                        } else {
                            0
                        };
                        if debug && (trap_n <= 10 || trap_n % 5000 == 0) {
                            let cur_pc = caller
                                .data()
                                .hw_mmu
                                .as_ref()
                                .and_then(|c| c.spec_offsets())
                                .and_then(|(_, cur_off, _)| {
                                    let mem = caller.data().memory?;
                                    let data = mem.data(&caller);
                                    let cur_addr = u64::from_le_bytes(
                                        data.get(
                                            (cpu as usize + cur_off as usize)
                                                ..(cpu as usize + cur_off as usize + 8),
                                        )?
                                        .try_into()
                                        .ok()?,
                                    ) as usize;
                                    let pc = u64::from_le_bytes(
                                        data.get(cur_addr..cur_addr + 8)?.try_into().ok()?,
                                    );
                                    Some((cur_addr, pc))
                                });
                            eprintln!(
                                "[spec-trap #{trap_n}] tidx={tidx} budget={budget} cur={cur_pc:?} comp={} frees={}",
                                caller.data().jit_stats.compiles,
                                caller.data().jit_stats.frees
                            );
                        }
                        // Clean op-0 hand-back to `jitcore.zig::enter()` -> `tier.zig` runs
                        // the exact interpreter on `lastBlock(cpu)`, resolving demand paging,
                        // A/D faults, `hwMapBlock`, SMC, or exact SIGSEGV without unwinding `kwh_run`!
                        Ok(budget << 8)
                    } else {
                        Err(err)
                    }
                }
            }
        },
    )?;
    Ok(())
}

/// Resolve the automatic harness `.cwasm` disk cache directory from a raw
/// `KWEMU_HARNESS_CACHE_DIR` env value (`"0"` or `"none"` disables caching).
fn resolve_harness_cache_dir_from_val(val: Option<&str>) -> Option<PathBuf> {
    match val.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("none") => None,
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => Some(std::env::temp_dir().join("kwemu-harness-cache")),
    }
}

/// Resolve the automatic harness `.cwasm` disk cache directory, honoring
/// `KWEMU_HARNESS_CACHE_DIR` (defaults to `<temp_dir>/kwemu-harness-cache`;
/// `"0"` or `"none"` disables caching).
fn resolve_harness_cache_dir() -> Option<PathBuf> {
    let env_val = std::env::var("KWEMU_HARNESS_CACHE_DIR").ok();
    resolve_harness_cache_dir_from_val(env_val.as_deref())
}

/// Compute the deterministic 32-hex-char cache key for a harness Wasm module
/// bound to an engine fingerprint: `sha256(harness_bytes || b"|fp|" || engine_fp)`.
fn harness_cache_key(harness_bytes: &[u8], engine_fp: &str) -> String {
    let mut h = Sha256::new();
    h.update(harness_bytes);
    h.update(b"|fp|");
    h.update(engine_fp.as_bytes());
    hex::encode(h.finalize())[..32].to_string()
}

/// Atomically persist precompiled `.cwasm` bytes to `dest` via a unique private
/// temp file (`<dir>/.tmp-<pid>-<tid>-<seq>.cwasm`) followed by `std::fs::rename`.
fn persist_harness_cwasm(dir: &Path, dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::hash::{Hash, Hasher};
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    std::fs::create_dir_all(dir)?;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let mut th = std::collections::hash_map::DefaultHasher::new();
    std::thread::current().id().hash(&mut th);
    let tid = th.finish();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".tmp-{}-{tid:x}-{seq}.cwasm", std::process::id()));

    let mut open_opts = std::fs::OpenOptions::new();
    open_opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.mode(0o600);
    }

    let write_res = (|| -> std::io::Result<()> {
        let mut f = open_opts.open(&tmp_path)?;
        f.write_all(bytes)?;
        f.flush()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp_path, dest) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    Ok(())
}

/// Load a precompiled harness `Module` from `cache_dir` (if present and valid),
/// or compile from `harness_bytes` and atomically persist `<dir>/harness-<key>.cwasm`.
/// Returns `(module, cache_hit)`.
fn load_or_compile_harness_module_in_dir(
    engine: &Engine,
    harness_bytes: &[u8],
    engine_fp: &str,
    use_mmap: bool,
    cache_dir: Option<&Path>,
) -> Result<(Module, bool)> {
    let cache_path = cache_dir.map(|dir| {
        let key = harness_cache_key(harness_bytes, engine_fp);
        dir.join(format!("harness-{key}.cwasm"))
    });

    if let Some(ref path) = cache_path {
        if let Ok(meta) = std::fs::symlink_metadata(path) {
            if meta.file_type().is_file() && !meta.file_type().is_symlink() {
                let loaded = if use_mmap {
                    // SAFETY: `path` was verified via `symlink_metadata` to be a
                    // regular non-symlink file keyed by `sha256(harness_bytes |fp| engine_fp)`.
                    unsafe { Module::deserialize_file(engine, path) }
                } else {
                    std::fs::read(path)
                        .map_err(wasmtime::Error::from)
                        .and_then(|bytes| {
                            // SAFETY: Same verified regular file and engine fingerprint binding.
                            unsafe { Module::deserialize(engine, &bytes) }
                        })
                };
                match loaded {
                    Ok(module) => return Ok((module, true)),
                    Err(_) => {
                        // Engine mismatch or corrupt cache entry: remove and heal below.
                        let _ = std::fs::remove_file(path);
                    }
                }
            }
        }
    }

    let module = Module::new(engine, harness_bytes)?;

    if let (Some(dir), Some(path)) = (cache_dir, cache_path.as_ref()) {
        if let Ok(cwasm_bytes) = module.serialize() {
            let _ = persist_harness_cwasm(dir, path, &cwasm_bytes);
        }
    }

    Ok((module, false))
}

/// Automatic zero-copy `.cwasm` disk cache for harness/unit-test Wasm modules.
fn load_or_compile_harness_module(
    engine: &Engine,
    harness_bytes: &[u8],
    engine_fp: &str,
    use_mmap: bool,
) -> Result<Module> {
    let cache_dir = resolve_harness_cache_dir();
    let (module, _hit) = load_or_compile_harness_module_in_dir(
        engine,
        harness_bytes,
        engine_fp,
        use_mmap,
        cache_dir.as_deref(),
    )?;
    Ok(module)
}

/// Load (compile or deserialize) the harness or unit-test module for the chosen backend.
/// Also returns the harness Wasm bytes when loaded from disk (for optional
/// background Cranelift precompilation during `--winch-to-aot`).
fn load_harness_module(
    engine: &Engine,
    opts: &RunOptions,
    engine_fp: &str,
    cache_subdir: Option<&Path>,
) -> Result<(Module, bool, u64, Option<Vec<u8>>)> {
    let t0 = Instant::now();

    // Check if the input file is already a precompiled `.cwasm` (ELF container).
    if matches!(Engine::detect_precompiled_file(&opts.wasm_path), Ok(Some(_))) {
        // SAFETY: User explicitly supplied a precompiled `.cwasm` module.
        let module = unsafe { Module::deserialize_file(engine, &opts.wasm_path) }
            .with_context(|| format!("failed to deserialize {}", opts.wasm_path.display()))?;
        let is_mem32 = module_is_mem32(&module);
        return Ok((module, is_mem32, t0.elapsed().as_nanos() as u64, None));
    }

    let want_spec_tramp = opts.spec_zero_hwperm
        && opts.hw_mmu
        && opts.mem32
        && !opts.pooling
        && !opts.jit_off
        && opts.jit_mode != Some(JitModePreset::Off);

    // Fast AOT warm path: check precompiled harness `.cwasm` by file metadata key
    // before reading or lowering the `.wasm` bytes.
    if opts.backend == BackendKind::Aot {
        if let Some(dir) = cache_subdir {
            let mode = match (opts.mem32, want_spec_tramp) {
                (true, true) => "m32-spec",
                (true, false) => "m32",
                (false, _) => "m64",
            };
            let key = file_stat_key(&opts.wasm_path)?;
            let cwasm_path = dir.join(format!("harness-{mode}-{key}.cwasm"));
            // SAFETY: Produced by this exact engine fingerprint via precompile_module + atomic_write.
            if let Ok(m) = unsafe { Module::deserialize_file(engine, &cwasm_path) } {
                let is_mem32 = module_is_mem32(&m);
                return Ok((m, is_mem32, t0.elapsed().as_nanos() as u64, None));
            }

            let mut wasm_bytes = if opts.mem32 {
                lower_to_mem32(&opts.wasm_path, opts.wasm_opt.as_deref())?
            } else {
                std::fs::read(&opts.wasm_path)
                    .with_context(|| format!("failed to read {}", opts.wasm_path.display()))?
            };
            if want_spec_tramp {
                let (inst_bytes, _) = instrument_harness_spec_tramp(&wasm_bytes)?;
                wasm_bytes = inst_bytes;
            }
            let cwasm = engine.precompile_module(&wasm_bytes)?;
            atomic_write(&cwasm_path, &cwasm)?;
            // SAFETY: Just produced by `engine.precompile_module`.
            let module = unsafe { Module::deserialize(engine, &cwasm) }?;
            let is_mem32 = module_is_mem32(&module);
            return Ok((module, is_mem32, t0.elapsed().as_nanos() as u64, None));
        }
    }

    // Obtain Wasm bytes (lowered to memory32 if requested).
    let mut wasm_bytes = if opts.mem32 {
        lower_to_mem32(&opts.wasm_path, opts.wasm_opt.as_deref())?
    } else {
        std::fs::read(&opts.wasm_path)
            .with_context(|| format!("failed to read {}", opts.wasm_path.display()))?
    };
    if want_spec_tramp {
        let (inst_bytes, _) = instrument_harness_spec_tramp(&wasm_bytes)?;
        wasm_bytes = inst_bytes;
    }

    let module = load_or_compile_harness_module(engine, &wasm_bytes, engine_fp, opts.mmap_cache)
        .with_context(|| format!("failed to compile {}", opts.wasm_path.display()))?;

    let is_mem32 = module_is_mem32(&module);
    let keep_bytes = if opts.winch_to_aot.is_some() {
        Some(wasm_bytes)
    } else {
        None
    };
    Ok((module, is_mem32, t0.elapsed().as_nanos() as u64, keep_bytes))
}

fn module_is_mem32(module: &Module) -> bool {
    for exp in module.exports() {
        if exp.name() == "memory" {
            if let Some(mem_ty) = exp.ty().memory() {
                return !mem_ty.is_64();
            }
        }
    }
    false
}

/// Run a guest AArch64 ELF through `kwemu-harness*.wasm`.
pub fn run_guest(opts: &RunOptions, guest_elf: &Path, guest_args: &[String]) -> Result<RunReport> {
    crate::bg_aot::set_thread_qos_foreground();
    let compiler = effective_compiler(opts.backend, opts.aot_compiler);
    let enable_bh = compiler == CompilerKind::Cranelift && !opts.no_branch_hint;
    let tuning = EngineTuning {
        opt_level: opts.opt_level,
        regalloc: opts.regalloc,
        inlining: opts.inlining,
        enable_branch_hinting: enable_bh,
        unwind_info: opts.unwind_info,
        address_map: opts.address_map,
        table_lazy_init: opts.table_lazy_init,
        guard_before_memory: opts.guard_before_memory,
        memory_init_cow: opts.memory_init_cow,
        alias_analysis: opts.alias_analysis,
        licm: opts.licm,
        func_align_log2: opts.func_align_log2,
        spectre_mitigations: opts.spectre_mitigations,
        pauth: opts.pauth,
        parallel_compilation: true,
        pooling: opts.pooling,
    };
    let hw_ctrl = if opts.hw_mmu
        && !opts.pooling
        && !opts.jit_off
        && opts.jit_mode != Some(JitModePreset::Off)
    {
        HwMmuController::new()
            .ok()
            .filter(|c| c.granularity() > 0)
            .map(Arc::new)
    } else {
        None
    };
    let mem_creator = hw_ctrl.as_ref().map(|ctrl| {
        Arc::new(HwMmuMemoryCreator::new(
            Arc::clone(ctrl),
            opts.guard_before_memory,
        )) as Arc<dyn wasmtime::MemoryCreator>
    });
    let engine = build_engine_with_options(
        compiler,
        tuning,
        mem_creator,
        opts.epoch_timeout_ms > 0,
    )?;
    let wopt_lvl = if opts.aot_wasm_opt {
        Some(opts.aot_wasm_opt_level.as_str())
    } else {
        None
    };
    let fp = engine_fingerprint(&engine, compiler, tuning, wopt_lvl);
    let cache_subdir = opts.aot_cache.as_ref().map(|d| d.join(&fp));
    if let Some(ref dir) = cache_subdir {
        std::fs::create_dir_all(dir)?;
    }

    let probed = if opts.aot_profile == AotProfileArg::WinchCompat
        && compiler != CompilerKind::Winch
    {
        // Probe an actual Winch engine (cached by fingerprint) so `winch-compat`
        // matches Winch's exact capabilities on this Wasmtime version.
        let winch_engine = build_engine(CompilerKind::Winch, tuning)?;
        let winch_fp = engine_fingerprint(&winch_engine, CompilerKind::Winch, tuning, None);
        ProbedCaps::probe_cached(&winch_engine, &winch_fp, true)
    } else {
        ProbedCaps::probe_cached(&engine, &fp, compiler == CompilerKind::Winch)
    };

    // If Winch cannot compile memory64/table64 natively, fall back automatically to mem32 lowering.
    // Conversely, if mem32 was requested by default but `wasm-opt` is absent on the host, gracefully
    // fall back to native memory64 when the engine supports it.
    let mut effective_opts = opts.clone();
    if !effective_opts.mem32 && (!probed.memory64.supported || !probed.table64.supported) {
        effective_opts.mem32 = true;
    } else if effective_opts.mem32
        && find_wasm_opt(effective_opts.wasm_opt.as_deref()).is_none()
        && probed.memory64.supported
        && probed.table64.supported
    {
        effective_opts.mem32 = false;
    }

    let (module, actual_mem32, harness_load_ns, harness_wasm_bytes) =
        load_harness_module(&engine, &effective_opts, &fp, cache_subdir.as_deref())?;

    // Optional Whole-ELF AOT Pack seeding via `KWEMU_AOT_PACK=<path.kw-aot.wasm>`.
    let aot_pack_seed: Option<(PathBuf, String)> = match std::env::var_os("KWEMU_AOT_PACK") {
        Some(raw) if !raw.is_empty() => {
            let p = PathBuf::from(raw);
            let k = file_stat_key(&p).with_context(|| {
                format!(
                    "KWEMU_AOT_PACK path unreadable or missing: {}",
                    p.display()
                )
            })?;
            Some((p, k))
        }
        _ => None,
    };

    let has_unkernel = module.imports().any(|i| i.module() == "unkernel");
    let has_spec_tramp = module
        .imports()
        .any(|i| i.module() == "env" && i.name() == "kw_spec_jit_tramp");
    if !has_spec_tramp {
        effective_opts.spec_zero_hwperm = false;
    }
    if aot_pack_seed.is_some()
        && has_unkernel
        && !effective_opts.jit_off
        && effective_opts.jit_mode != Some(JitModePreset::Off)
        && effective_opts.super_aot_dir.is_none()
    {
        effective_opts.super_aot = true;
    }

    let mut caps = if has_unkernel {
        compute_caps(&effective_opts, &probed, actual_mem32, hw_ctrl.is_some())
    } else {
        0
    };

    // Per-guest index filename `<dir>/guest-<elf_stat_key>-<caps>.idx` for
    // parallel warm-AOT prefetching (works in both per-guest and shared caches!).
    let guest_key = file_stat_key(guest_elf).ok();
    let idx_filename = guest_key.as_ref().map(|k| format!("guest-{k}-{caps}.idx"));
    let pgo_recompile_enabled = effective_opts.super_aot_pgo_recompile
        || std::env::var("KWEMU_SUPER_AOT_PGO")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let super_cache_stem = {
        let key = guest_key.as_deref().unwrap_or("guest");
        let k_tag = if get_reg_abi_adaptive() {
            "auto".to_string()
        } else {
            format!("k{}", get_reg_abi_k())
        };
        if let Some((_, ref aot_key)) = aot_pack_seed {
            format!("super-{key}-{caps}-{k_tag}-aot-{aot_key}")
        } else {
            format!("super-{key}-{caps}-{k_tag}")
        }
    };

    // Resolve optional Super-Module AOT paths (`--super-aot` / `--super-aot-dir` / `KWEMU_AOT_PACK`).
    let want_super_aot = effective_opts.super_aot || effective_opts.super_aot_dir.is_some();
    let super_load_paths: Option<(PathBuf, PathBuf, bool)> = if let Some(ref explicit_dir) =
        effective_opts.super_aot_dir
    {
        let cwasm = explicit_dir.join("super.cwasm");
        let manifest = explicit_dir.join("super.manifest.json");
        if cwasm.exists() && manifest.exists() {
            Some((cwasm, manifest, true))
        } else {
            None
        }
    } else if effective_opts.super_aot && effective_opts.winch_to_aot.is_none() {
        let base_dir = cache_subdir
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().join("kwemu-super-aot-cache").join(&fp));
        let cwasm = base_dir.join(format!("{super_cache_stem}.cwasm"));
        let manifest = base_dir.join(format!("{super_cache_stem}.json"));
        if cwasm.exists() && manifest.exists() {
            Some((cwasm, manifest, false))
        } else {
            None
        }
    } else {
        None
    };

    // Validate Super-Module manifest upfront before spawning per-module prefetcher.
    let validated_super: Option<(PathBuf, SuperAotManifest)> =
        super_load_paths.and_then(|(cwasm_path, manifest_path, is_explicit)| {
            let text = std::fs::read_to_string(&manifest_path).ok()?;
            let manifest: SuperAotManifest = serde_json::from_str(&text).ok()?;
            if manifest.version != SUPER_MANIFEST_VERSION {
                return None;
            }
            if manifest.engine_fingerprint != fp {
                return None;
            }
            if !is_explicit && manifest.caps != caps {
                return None;
            }
            if manifest.is_mem32 != actual_mem32 {
                return None;
            }
            let want_hw = (caps & CAP_HW_MMU) != 0 && hw_ctrl.is_some();
            if manifest.has_guest_va && !want_hw {
                return None;
            }
            Some((cwasm_path, manifest))
        });

    let need_super_build = want_super_aot
        && validated_super.is_none()
        && effective_opts.super_aot_dir.is_none();

    // Set up optional background AOT precompiler / super-optimizer pool.
    let (winch_to_aot_subdir, bg_pool, guest_idx_path, prefetcher) =
        if let Some(ref w2a_root) = effective_opts.winch_to_aot {
            // Guest modules use `parallel_compilation: false` so worker threads
            // don't oversubscribe cores against the foreground Winch thread.
            let cl_tuning = EngineTuning {
                opt_level: effective_opts.opt_level,
                regalloc: effective_opts.regalloc,
                inlining: effective_opts.inlining,
                enable_branch_hinting: !effective_opts.no_branch_hint,
                unwind_info: effective_opts.unwind_info,
                address_map: effective_opts.address_map,
                table_lazy_init: effective_opts.table_lazy_init,
                guard_before_memory: effective_opts.guard_before_memory,
                memory_init_cow: effective_opts.memory_init_cow,
                alias_analysis: effective_opts.alias_analysis,
                licm: effective_opts.licm,
                func_align_log2: effective_opts.func_align_log2,
                spectre_mitigations: effective_opts.spectre_mitigations,
                pauth: effective_opts.pauth,
                parallel_compilation: false,
                pooling: false,
            };
            let cl_engine = build_engine(CompilerKind::Cranelift, cl_tuning)?;
            let cl_fp =
                engine_fingerprint(&cl_engine, CompilerKind::Cranelift, cl_tuning, wopt_lvl);
            let dir = w2a_root.join(&cl_fp);
            std::fs::create_dir_all(&dir)?;
            let wopt_bin = if effective_opts.aot_wasm_opt {
                find_wasm_opt(effective_opts.wasm_opt.as_deref())
            } else {
                None
            };
            let mut pool = BgAotPool::spawn(
                effective_opts.bg_threads,
                Some(cl_engine),
                wopt_bin,
                wopt_lvl.map(str::to_string),
                effective_opts.bg_qos,
            );
            // Precompile the 1.4 MiB harness `.wasm` using a dedicated
            // `parallel_compilation: true` Cranelift engine (~4x faster: ~125ms vs ~550ms!)
            // while keeping identical `precompile_compatibility_hash`.
            if let Some(hbytes) = harness_wasm_bytes {
                let mode = if actual_mem32 { "m32" } else { "m64" };
                if let Ok(key) = file_stat_key(&effective_opts.wasm_path) {
                    let hdest = dir.join(format!("harness-{mode}-{key}.cwasm"));
                    if !hdest.exists() {
                        let mut par_tuning = cl_tuning;
                        par_tuning.parallel_compilation = true;
                        let par_engine = build_engine(CompilerKind::Cranelift, par_tuning)?;
                        pool.spawn_parallel_harness(
                            par_engine,
                            hbytes,
                            hdest,
                            effective_opts.harness_threads,
                            effective_opts.harness_qos,
                        );
                    }
                }
            }
            let idx_path = idx_filename.as_ref().map(|n| dir.join(n));
            (Some(dir), Some(pool), idx_path, None)
        } else if let Some(ref cdir) = cache_subdir {
            let idx_path = idx_filename.as_ref().map(|n| cdir.join(n));
            // Skip spawning per-module prefetcher when a Super-Module `.cwasm` will load cleanly!
            let pf = if validated_super.is_none()
                && effective_opts.prefetch_cache
                && effective_opts.mmap_cache
            {
                idx_path
                    .as_deref()
                    .and_then(|p| AotPrefetcher::spawn(engine.clone(), cdir.clone(), p))
            } else {
                None
            };
            let pool = if effective_opts.bg_serialize {
                let (threads, comp_eng, wopt_bin, wopt_s) = if effective_opts.aot_wasm_opt {
                    (
                        effective_opts.bg_threads,
                        Some(engine.clone()),
                        find_wasm_opt(effective_opts.wasm_opt.as_deref()),
                        wopt_lvl.map(str::to_string),
                    )
                } else {
                    (1, None, None, None)
                };
                Some(BgAotPool::spawn(
                    threads,
                    comp_eng,
                    wopt_bin,
                    wopt_s,
                    effective_opts.bg_qos,
                ))
            } else {
                None
            };
            (None, pool, idx_path, pf)
        } else {
            (None, None, None, None)
        };

    let super_build_dir = if need_super_build {
        if let Some(ref dir) = winch_to_aot_subdir {
            Some(dir.clone())
        } else if let Some(ref dir) = cache_subdir {
            Some(dir.clone())
        } else {
            let d = std::env::temp_dir().join("kwemu-super-aot-cache").join(&fp);
            let _ = std::fs::create_dir_all(&d);
            Some(d)
        }
    } else {
        None
    };

    let jit_cfg = JitConfig {
        caps,
        strict: effective_opts.strict,
        is_mem32: actual_mem32,
        aot_cache_dir: cache_subdir,
        winch_to_aot_dir: winch_to_aot_subdir,
        guest_idx_path,
        aot_wasm_opt: effective_opts.aot_wasm_opt,
        mmap_cache: effective_opts.mmap_cache,
        adaptive_cost: effective_opts.adaptive_cost,
        dump_jit_dir: effective_opts.dump_jit.clone(),
        super_aot_collect: need_super_build,
        native_tuning: tuning.to_native_jit_tuning(),
    };

    let mut store = Store::new(
        &engine,
        HostState::new(jit_cfg, bg_pool, prefetcher, effective_opts.quiet_guest),
    );
    store.limiter(|s| &mut s.limits);
    if opts.epoch_timeout_ms > 0 {
        store.set_epoch_deadline(1);
        store.epoch_deadline_trap();
    }
    store.data_mut().timing.harness_load_ns = harness_load_ns;

    let mut linker = Linker::new(&engine);
    if has_spec_tramp {
        register_spec_jit_tramp(&mut linker)?;
    }
    register_host_imports(&mut linker, has_unkernel)?;

    let want_hw_mmu = (caps & CAP_HW_MMU) != 0 && hw_ctrl.is_some();
    if want_hw_mmu {
        if let Some(ref ctrl) = hw_ctrl {
            ctrl.arm_mem0();
        }
    }
    let t_inst = Instant::now();
    let inst_res = linker.instantiate(&mut store, &module);
    if let Some(ref ctrl) = hw_ctrl {
        ctrl.disarm();
    }
    let instance = inst_res.context("failed to instantiate harness module")?;
    store.data_mut().timing.harness_instantiate_ns = t_inst.elapsed().as_nanos() as u64;

    let memory = instance
        .get_memory(&mut store, "memory")
        .context("harness module does not export 'memory'")?;
    let table = instance.get_table(&mut store, "__indirect_function_table");
    store.data_mut().memory = Some(memory);
    store.data_mut().table = table;

    if want_hw_mmu {
        if let Some(ref ctrl) = hw_ctrl {
            ctrl.arm_mem1();
            let mem1_res = MemoryType::new(APERTURE_PAGES, Some(APERTURE_PAGES))
                .and_then(|ty| Memory::new(&mut store, ty));
            ctrl.disarm();
            match mem1_res {
                Ok(mem1) if ctrl.is_ready() => {
                    let st = store.data_mut();
                    st.guest_va = Some(mem1);
                    st.hw_mmu = Some(Arc::clone(ctrl));
                }
                _ => {
                    // Graceful fallback to software D-TLB if 4 GiB aperture allocation fails.
                    caps &= !CAP_HW_MMU;
                    store.data_mut().jit_cfg.caps = caps;
                }
            }
        }
    }

    // Warm Super-Module AOT path: deserialize ONCE (`mmap`) and instantiate ONCE against
    // the harness's `memory`, optional `guest_va` (mem 1), and `table`.
    let mut active_pgo_harvest: Option<(PathBuf, SuperAotManifest)> = None;
    if let Some((super_cwasm_path, manifest)) = validated_super {
        let guest_va = store.data().guest_va;
        if !manifest.has_guest_va || guest_va.is_some() {
            let t_load = Instant::now();
            let cwasm_len = std::fs::metadata(&super_cwasm_path)
                .map(|m| m.len())
                .unwrap_or(0);
            let loaded_mod = if effective_opts.mmap_cache {
                // SAFETY: Engine-fingerprinted Super-Module `.cwasm` written atomically by this host.
                unsafe { Module::deserialize_file(&engine, &super_cwasm_path) }.ok()
            } else {
                std::fs::read(&super_cwasm_path)
                    .ok()
                    .and_then(|b| unsafe { Module::deserialize(&engine, &b) }.ok())
            };
            let load_ns = t_load.elapsed().as_nanos() as u64;
            if let Some(super_mod) = loaded_mod {
                let t_inst = Instant::now();
                if let Ok(rt) = SuperModuleRuntime::instantiate(
                    &mut store, &super_mod, &manifest, memory, guest_va, table,
                ) {
                    let inst_ns = t_inst.elapsed().as_nanos() as u64;
                    let st = store.data_mut();
                    st.timing.super_aot_load_ns = load_ns;
                    st.timing.super_aot_instantiate_ns = inst_ns;
                    st.jit_stats.super_aot_loaded = true;
                    st.jit_stats.super_aot_members = manifest.hashes.len() as u64;
                    st.jit_stats.super_aot_cwasm_bytes = cwasm_len;
                    st.super_rt = Some(rt);
                    if manifest.pgo_instrumented
                        && let Some(parent) = super_cwasm_path.parent()
                    {
                        active_pgo_harvest = Some((parent.to_path_buf(), manifest));
                    }
                }
            }
        }
    }

    // Load guest ELF and NUL-separated argv into `kwh_buf`.
    let elf_bytes = std::fs::read(guest_elf)
        .with_context(|| format!("failed to read guest ELF {}", guest_elf.display()))?;
    let mut arg_buf = Vec::new();
    let guest_str = guest_elf.to_string_lossy().to_string();
    arg_buf.extend_from_slice(guest_str.as_bytes());
    arg_buf.push(0);
    for a in guest_args {
        arg_buf.extend_from_slice(a.as_bytes());
        arg_buf.push(0);
    }

    let total = elf_bytes.len() + arg_buf.len();
    let kwh_buf = instance
        .get_typed_func::<i64, i64>(&mut store, "kwh_buf")
        .context("harness module missing export 'kwh_buf'")?;
    let kwh_run = instance
        .get_typed_func::<(i64, i64, i32), i32>(&mut store, "kwh_run")
        .context("harness module missing export 'kwh_run'")?;

    let buf_ptr = kwh_buf.call(&mut store, total as i64)?;
    if buf_ptr == 0 {
        bail!("guest ELF + args too large for harness scratch buffer ({total} bytes)");
    }
    {
        let start = buf_ptr as usize;
        let data = memory.data_mut(&mut store);
        data[start..start + elf_bytes.len()].copy_from_slice(&elf_bytes);
        data[start + elf_bytes.len()..start + total].copy_from_slice(&arg_buf);
    }

    let epoch_watchdog = if opts.epoch_timeout_ms > 0 {
                    let eng_wd = engine.clone();
                    let timeout = std::time::Duration::from_millis(opts.epoch_timeout_ms);
                    let pair = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
                    let pair_bg = Arc::clone(&pair);
                    let handle = std::thread::spawn(move || {
                        let (lock, cvar) = &*pair_bg;
                        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        let (done, _) = cvar
                            .wait_timeout_while(guard, timeout, |d| !*d)
                            .unwrap_or_else(|e| e.into_inner());
                        if !*done {
                            eng_wd.increment_epoch();
                        }
                    });
                    Some((pair, handle))
                } else {
                    None
                };

                let t_run = Instant::now();
                // flags = 1 enables `[kwemu] instret=... MIPS=...` stats output on fd 2.
                let run_res = kwh_run.call(&mut store, (elf_bytes.len() as i64, arg_buf.len() as i64, 1));
                if let Some((pair, handle)) = epoch_watchdog {
                    let (lock, cvar) = &*pair;
                    if let Ok(mut done) = lock.lock() {
                        *done = true;
                        cvar.notify_all();
                    }
                    let _ = handle.join();
                }
                let exit_status = run_res?;
                let guest_run_ns = t_run.elapsed().as_nanos() as u64;

    // Pass-2 exact Runtime PGO harvest & zero-overhead recompilation:
    // If the executed Super-Module was PGO-instrumented (`pgo_instrumented == true`), read
    // all observed `pgo_m*` / `pgo_e*` transition counters from the live Store, persist
    // `<stem>.pgo.json`, and atomically recompile the final 0-counter Super-Module!
    if let Some((pgo_dir, pgo_manifest)) = active_pgo_harvest {
        let harvested = {
            let rt_opt = store.data().super_rt.as_ref().map(|rt| {
                // Clone only lightweight Handle maps needed to read Global values from `store`.
                (rt.aot_globals.clone(),)
            });
            if let Some((aot_globals,)) = rt_opt {
                let mut prof = SuperPgoProfile {
                    exact_counters: true,
                    ..Default::default()
                };
                for (g_name, sha, entry_pc) in &pgo_manifest.pgo_module_map {
                    if let Some(g) = aot_globals.get(g_name)
                        && let wasmtime::Val::I64(v) = g.get(&mut store)
                        && v > 0
                    {
                        let cnt = v as u64;
                        *prof.module_hits.entry(sha.clone()).or_insert(0) += cnt;
                        if *entry_pc != 0 {
                            *prof.frag_hits.entry(*entry_pc).or_insert(0) += cnt;
                        }
                    }
                }
                for (g_name, src_pc, dst_pc) in &pgo_manifest.pgo_edge_map {
                    if let Some(g) = aot_globals.get(g_name)
                        && let wasmtime::Val::I64(v) = g.get(&mut store)
                        && v > 0
                    {
                        let cnt = v as u64;
                        *prof
                            .edge_counts
                            .entry(SuperPgoProfile::edge_key(*src_pc, *dst_pc))
                            .or_insert(0) += cnt;
                    }
                }
                Some(prof)
            } else {
                None
            }
        };
        if let Some(exact_prof) = harvested {
            let pgo_json_path = pgo_dir.join(format!("{super_cache_stem}.pgo.json"));
            if let Ok(pgo_bytes) = serde_json::to_vec_pretty(&exact_prof) {
                let _ = atomic_write(&pgo_json_path, &pgo_bytes);
            }
            let inputs_bin_path = pgo_dir.join(format!("{super_cache_stem}.pgo-inputs.bin"));
            if let Ok(saved_inputs) = read_pgo_inputs_file(&inputs_bin_path)
                && !saved_inputs.is_empty()
            {
                let t_recomp = Instant::now();
                let re_opts = SuperLinkOptions {
                    max_direct_targets: effective_opts.super_aot_max_targets,
                    pgo_layout: effective_opts.super_aot_pgo,
                    direct_calls: effective_opts.super_aot_direct_calls,
                    adaptive_reg_abi: get_reg_abi_adaptive(),
                    synthesize_branch_hints: !effective_opts.no_branch_hint,
                    pgo_profile: Some(exact_prof),
                    instrument_pgo_counters: false,
                };
                if let Ok(linked) = link_super_module(&saved_inputs, &re_opts)
                    && let Ok(cwasm) = engine.precompile_module(&linked.super_wasm)
                {
                    let cwasm_path = pgo_dir.join(format!("{super_cache_stem}.cwasm"));
                    let manifest_path = pgo_dir.join(format!("{super_cache_stem}.json"));
                    let new_manifest = SuperAotManifest {
                        version: SUPER_MANIFEST_VERSION,
                        caps,
                        is_mem32: linked.is_mem32,
                        has_guest_va: linked.has_guest_va,
                        has_table: linked.has_table,
                        engine_fingerprint: fp.clone(),
                        hashes: linked.ordered_hashes,
                        pgo_instrumented: false,
                        pgo_edge_map: Vec::new(),
                        pgo_module_map: Vec::new(),
                        stats: linked.stats,
                    };
                    if let Ok(mj) = serde_json::to_vec_pretty(&new_manifest)
                        && atomic_write(&cwasm_path, &cwasm).is_ok()
                        && atomic_write(&manifest_path, &mj).is_ok()
                    {
                        let st = store.data_mut();
                        st.jit_stats.super_aot_build_ms =
                            t_recomp.elapsed().as_secs_f64() * 1000.0;
                        st.jit_stats.super_aot_cwasm_bytes = cwasm.len() as u64;
                        let _ = std::fs::remove_file(&inputs_bin_path);
                    }
                }
            }
        }
    }

    let state = store.data_mut();
    state.timing.guest_run_ns = guest_run_ns;
    state.drain_bg_pool();
    state.jit_stats.installed_end = state.saved_slots.len() as u64;

    // Cold `--super-aot` build: link optional Whole-ELF AOT pack (`KWEMU_AOT_PACK`) plus all
    // unique collected micro-modules into 1 unified Super-Module `.wasm`, compile ONCE across
    // cores (`parallel_compilation: true`), and atomically persist `<stem>.{cwasm,json}` for
    // future warm runs.
    if let Some(build_dir) = super_build_dir {
        if !state.super_collected.is_empty() || aot_pack_seed.is_some() {
            let t_build = Instant::now();
            let mut seeded_inputs: Vec<InputModule> = Vec::new();
            let link_inputs: &[InputModule] = if let Some((ref aot_path, _)) = aot_pack_seed {
                let aot_bytes = std::fs::read(aot_path).with_context(|| {
                    format!("failed to read KWEMU_AOT_PACK {}", aot_path.display())
                })?;
                let aot_name = aot_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("aot_pack");
                seeded_inputs.reserve(1 + state.super_collected.len());
                seeded_inputs.push(InputModule::from_aot_wasm(aot_name, aot_bytes));
                seeded_inputs.extend(state.super_collected.iter().cloned());
                &seeded_inputs
            } else {
                &state.super_collected
            };

            // Load explicit / cached exact PGO profile if available; otherwise construct a
            // live collection-epoch runtime trace PGO profile from `state.super_collected`!
            let cached_pgo_path = build_dir.join(format!("{super_cache_stem}.pgo.json"));
            let explicit_or_cached_pgo: Option<SuperPgoProfile> = effective_opts
                .super_aot_pgo_profile
                .as_ref()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .or_else(|| std::fs::read_to_string(&cached_pgo_path).ok())
                .and_then(|s| serde_json::from_str::<SuperPgoProfile>(&s).ok());
            let want_instrument = pgo_recompile_enabled
                && explicit_or_cached_pgo.as_ref().is_none_or(|p| !p.exact_counters);
            let active_pgo = explicit_or_cached_pgo.or_else(|| {
                Some(SuperPgoProfile::from_collection_trace(
                    link_inputs,
                    &state.recorded_set,
                    state.jit_stats.compiles,
                ))
            });

            let link_opts = SuperLinkOptions {
                max_direct_targets: effective_opts.super_aot_max_targets,
                pgo_layout: effective_opts.super_aot_pgo,
                direct_calls: effective_opts.super_aot_direct_calls,
                adaptive_reg_abi: get_reg_abi_adaptive(),
                synthesize_branch_hints: !effective_opts.no_branch_hint,
                pgo_profile: active_pgo,
                instrument_pgo_counters: want_instrument,
            };
            if let Ok(linked) = link_super_module(link_inputs, &link_opts) {
                let (compile_eng, target_fp) = if effective_opts.winch_to_aot.is_some() {
                    let cl_tuning = EngineTuning {
                        opt_level: effective_opts.opt_level,
                        regalloc: effective_opts.regalloc,
                        inlining: effective_opts.inlining,
                        enable_branch_hinting: !effective_opts.no_branch_hint,
                        unwind_info: effective_opts.unwind_info,
                        address_map: effective_opts.address_map,
                        table_lazy_init: effective_opts.table_lazy_init,
                        guard_before_memory: effective_opts.guard_before_memory,
                        memory_init_cow: effective_opts.memory_init_cow,
                        alias_analysis: effective_opts.alias_analysis,
                        licm: effective_opts.licm,
                        func_align_log2: effective_opts.func_align_log2,
                        spectre_mitigations: effective_opts.spectre_mitigations,
                        pauth: effective_opts.pauth,
                        parallel_compilation: true,
                        pooling: false,
                    };
                    match build_engine(CompilerKind::Cranelift, cl_tuning) {
                        Ok(eng) => {
                            let cfp = engine_fingerprint(
                                &eng,
                                CompilerKind::Cranelift,
                                cl_tuning,
                                wopt_lvl,
                            );
                            (eng, cfp)
                        }
                        Err(_) => (engine.clone(), fp.clone()),
                    }
                } else {
                    (engine.clone(), fp.clone())
                };

                if let Ok(cwasm) = compile_eng.precompile_module(&linked.super_wasm) {
                    let cwasm_path = build_dir.join(format!("{super_cache_stem}.cwasm"));
                    let manifest_path = build_dir.join(format!("{super_cache_stem}.json"));
                    let manifest = SuperAotManifest {
                        version: SUPER_MANIFEST_VERSION,
                        caps,
                        is_mem32: linked.is_mem32,
                        has_guest_va: linked.has_guest_va,
                        has_table: linked.has_table,
                        engine_fingerprint: target_fp,
                        hashes: linked.ordered_hashes,
                        pgo_instrumented: linked.pgo_instrumented,
                        pgo_edge_map: linked.pgo_edge_map,
                        pgo_module_map: linked.pgo_module_map,
                        stats: linked.stats,
                    };
                    if let Ok(manifest_json) = serde_json::to_vec_pretty(&manifest) {
                        if want_instrument {
                            let inputs_bin_path =
                                build_dir.join(format!("{super_cache_stem}.pgo-inputs.bin"));
                            let _ = write_pgo_inputs_file(&inputs_bin_path, link_inputs);
                        }
                        if atomic_write(&cwasm_path, &cwasm).is_ok()
                            && atomic_write(&manifest_path, &manifest_json).is_ok()
                        {
                            state.jit_stats.super_aot_build_ms =
                                t_build.elapsed().as_secs_f64() * 1000.0;
                            state.jit_stats.super_aot_cwasm_bytes = cwasm.len() as u64;
                            state.jit_stats.super_aot_members = manifest.hashes.len() as u64;
                        }
                    }
                }
            }
        }
    }

    let stderr_str = String::from_utf8_lossy(&state.guest_stderr);
    let (instret, parsed_mips) = parse_kwemu_stats(&stderr_str);
    let mips = parsed_mips.unwrap_or_else(|| {
        if guest_run_ns > 0 {
            (instret as f64) / (guest_run_ns as f64) * 1000.0
        } else {
            0.0
        }
    });

    let stdout_sha256 = hex::encode(Sha256::digest(&state.guest_stdout));
    let stdout_bytes = state.guest_stdout.len();
    let spec_hwperm_traps = state
        .hw_mmu
        .as_ref()
        .map_or(0, |ctrl| ctrl.spec_traps());

    Ok(RunReport {
        backend: opts.backend.as_str().to_string(),
        opt_level: opts.opt_level.as_str().to_string(),
        mem32: actual_mem32,
        hw_mmu: (caps & CAP_HW_MMU) != 0,
        spec_zero_hwperm: (caps & CAP_SPEC_ZERO_HWPERM) != 0,
        spec_hwperm_traps,
        caps,
        guest: guest_str,
        exit_status,
        instret,
        mips,
        stdout_sha256,
        stdout_bytes,
        timing_ns: state.timing.clone(),
        jit: state.jit_stats.clone(),
    })
}

/// Run a kwemu Wasm unit-test module (`a64-unit-jit.wasm`, exporting `run_tests`).
pub fn run_unit(opts: &RunOptions) -> Result<UnitReport> {
    let compiler = effective_compiler(opts.backend, opts.aot_compiler);
    let enable_bh = compiler == CompilerKind::Cranelift && !opts.no_branch_hint;
    let tuning = EngineTuning {
        opt_level: opts.opt_level,
        regalloc: opts.regalloc,
        inlining: opts.inlining,
        enable_branch_hinting: enable_bh,
        unwind_info: opts.unwind_info,
        address_map: opts.address_map,
        table_lazy_init: opts.table_lazy_init,
        guard_before_memory: opts.guard_before_memory,
        memory_init_cow: opts.memory_init_cow,
        alias_analysis: opts.alias_analysis,
        licm: opts.licm,
        func_align_log2: opts.func_align_log2,
        spectre_mitigations: opts.spectre_mitigations,
        pauth: opts.pauth,
        parallel_compilation: true,
        pooling: opts.pooling,
    };
    let hw_ctrl = if opts.hw_mmu
        && !opts.pooling
        && !opts.jit_off
        && opts.jit_mode != Some(JitModePreset::Off)
    {
        HwMmuController::new()
            .ok()
            .filter(|c| c.granularity() > 0)
            .map(Arc::new)
    } else {
        None
    };
    let mem_creator = hw_ctrl.as_ref().map(|ctrl| {
        Arc::new(HwMmuMemoryCreator::new(
            Arc::clone(ctrl),
            opts.guard_before_memory,
        )) as Arc<dyn wasmtime::MemoryCreator>
    });
    let engine = build_engine_with_options(
        compiler,
        tuning,
        mem_creator,
        opts.epoch_timeout_ms > 0,
    )?;
    let wopt_lvl = if opts.aot_wasm_opt {
        Some(opts.aot_wasm_opt_level.as_str())
    } else {
        None
    };
    let fp = engine_fingerprint(&engine, compiler, tuning, wopt_lvl);
    let cache_subdir = opts.aot_cache.as_ref().map(|d| d.join(&fp));
    if let Some(ref dir) = cache_subdir {
        std::fs::create_dir_all(dir)?;
    }

    let probed = if opts.aot_profile == AotProfileArg::WinchCompat
        && compiler != CompilerKind::Winch
    {
        // Probe an actual Winch engine (cached by fingerprint) so `winch-compat`
        // matches Winch's exact capabilities on this Wasmtime version.
        let winch_engine = build_engine(CompilerKind::Winch, tuning)?;
        let winch_fp = engine_fingerprint(&winch_engine, CompilerKind::Winch, tuning, None);
        ProbedCaps::probe_cached(&winch_engine, &winch_fp, true)
    } else {
        ProbedCaps::probe_cached(&engine, &fp, compiler == CompilerKind::Winch)
    };
    let mut effective_opts = opts.clone();
    if !effective_opts.mem32 && (!probed.memory64.supported || !probed.table64.supported) {
        effective_opts.mem32 = true;
    }

    let (module, actual_mem32, harness_load_ns, _) =
        load_harness_module(&engine, &effective_opts, &fp, cache_subdir.as_deref())?;

    let has_unkernel = module.imports().any(|i| i.module() == "unkernel");
    let has_spec_tramp = module
        .imports()
        .any(|i| i.module() == "env" && i.name() == "kw_spec_jit_tramp");
    if !has_spec_tramp {
        effective_opts.spec_zero_hwperm = false;
    }
    let mut caps = if has_unkernel {
        compute_caps(&effective_opts, &probed, actual_mem32, hw_ctrl.is_some())
    } else {
        0
    };

    let bg_pool = if cache_subdir.is_some() && effective_opts.bg_serialize {
        Some(BgAotPool::spawn(1, None, None, None, effective_opts.bg_qos))
    } else {
        None
    };

    let jit_cfg = JitConfig {
        caps,
        strict: effective_opts.strict,
        is_mem32: actual_mem32,
        aot_cache_dir: cache_subdir,
        winch_to_aot_dir: None,
        guest_idx_path: None,
        aot_wasm_opt: false,
        mmap_cache: effective_opts.mmap_cache,
        adaptive_cost: effective_opts.adaptive_cost,
        dump_jit_dir: effective_opts.dump_jit.clone(),
        super_aot_collect: false,
        native_tuning: tuning.to_native_jit_tuning(),
    };

    let mut store = Store::new(
        &engine,
        HostState::new(jit_cfg, bg_pool, None, effective_opts.quiet_guest),
    );
    store.limiter(|s| &mut s.limits);
    if opts.epoch_timeout_ms > 0 {
        store.set_epoch_deadline(1);
        store.epoch_deadline_trap();
    }
    store.data_mut().timing.harness_load_ns = harness_load_ns;

    let mut linker = Linker::new(&engine);
    if has_spec_tramp {
        register_spec_jit_tramp(&mut linker)?;
    }
    register_host_imports(&mut linker, has_unkernel)?;

    let want_hw_mmu = (caps & CAP_HW_MMU) != 0 && hw_ctrl.is_some();
    if want_hw_mmu {
        if let Some(ref ctrl) = hw_ctrl {
            ctrl.arm_mem0();
        }
    }
    let t_inst = Instant::now();
    let inst_res = linker.instantiate(&mut store, &module);
    if let Some(ref ctrl) = hw_ctrl {
        ctrl.disarm();
    }
    let instance = inst_res.context("failed to instantiate unit-test module")?;
    store.data_mut().timing.harness_instantiate_ns = t_inst.elapsed().as_nanos() as u64;

    let memory = instance
        .get_memory(&mut store, "memory")
        .context("unit-test module does not export 'memory'")?;
    let table = instance.get_table(&mut store, "__indirect_function_table");
    let compile_hook = instance
        .get_typed_func::<(), ()>(&mut store, "kwemu_test_compile_hook")
        .ok();
    let compile_refuse = instance
        .get_typed_func::<(), i32>(&mut store, "kwemu_test_compile_refuse")
        .ok();

    {
        let st = store.data_mut();
        st.memory = Some(memory);
        st.table = table;
        st.compile_hook = compile_hook;
        st.compile_refuse = compile_refuse;
    }

    if want_hw_mmu {
        if let Some(ref ctrl) = hw_ctrl {
            ctrl.arm_mem1();
            let mem1_res = MemoryType::new(APERTURE_PAGES, Some(APERTURE_PAGES))
                .and_then(|ty| Memory::new(&mut store, ty));
            ctrl.disarm();
            match mem1_res {
                Ok(mem1) if ctrl.is_ready() => {
                    let st = store.data_mut();
                    st.guest_va = Some(mem1);
                    st.hw_mmu = Some(Arc::clone(ctrl));
                }
                _ => {
                    caps &= !CAP_HW_MMU;
                    store.data_mut().jit_cfg.caps = caps;
                }
            }
        }
    }

    let run_tests = instance
        .get_typed_func::<(), u32>(&mut store, "run_tests")
        .context("unit-test module missing export 'run_tests'")?;

    let t_run = Instant::now();
    let failed = match run_tests.call(&mut store, ()) {
        Ok(n) => n,
        Err(e) => {
            let errs = &store.data().jit_stats.errors;
            if !errs.is_empty() {
                eprintln!("JIT host errors before trap ({}):", errs.len());
                for err in errs {
                    eprintln!("  - {err}");
                }
            }
            return Err(e);
        }
    };
    let run_ns = t_run.elapsed().as_nanos() as u64;

    let state = store.data_mut();
    state.timing.guest_run_ns = run_ns;
    state.drain_bg_pool();
    state.jit_stats.installed_end = state.saved_slots.len() as u64;

    let stdout_str = String::from_utf8_lossy(&state.guest_stdout);
    let mut passed = 0u64;
    let mut skipped = 0u64;
    for line in stdout_str.lines() {
        if let Some((_, status)) = line.split_once('\t') {
            if status.starts_with("ok") {
                passed += 1;
            } else if status.starts_with("skip") {
                skipped += 1;
            }
        }
    }

    Ok(UnitReport {
        backend: opts.backend.as_str().to_string(),
        opt_level: opts.opt_level.as_str().to_string(),
        mem32: actual_mem32,
        caps,
        unit_wasm: opts.wasm_path.to_string_lossy().to_string(),
        passed,
        skipped,
        failed,
        branch_hints: state.total_branch_hints,
        timing_ns: state.timing.clone(),
        jit: state.jit_stats.clone(),
    })
}

/// Serialize raw `InputModule` entries for 2-pass exact PGO recompilation.
fn write_pgo_inputs_file(path: &Path, inputs: &[InputModule]) -> Result<()> {
    let mut buf = Vec::with_capacity(inputs.len() * 1024);
    buf.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    for inp in inputs {
        let sha = inp.sha256.as_bytes();
        buf.extend_from_slice(&(inp.compile_idx as u64).to_le_bytes());
        buf.extend_from_slice(&(sha.len() as u32).to_le_bytes());
        buf.extend_from_slice(sha);
        buf.extend_from_slice(&(inp.wasm_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&inp.wasm_bytes);
    }
    atomic_write(path, &buf)
}

/// Deserialize raw `InputModule` entries saved during Pass 1 PGO instrumentation.
fn read_pgo_inputs_file(path: &Path) -> Result<Vec<InputModule>> {
    let data = std::fs::read(path)?;
    if data.len() < 4 {
        bail!("truncated pgo inputs file");
    }
    let count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let mut cursor = 4usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if cursor + 12 > data.len() {
            bail!("truncated pgo input header");
        }
        let compile_idx = u64::from_le_bytes(data[cursor..cursor + 8].try_into().unwrap()) as usize;
        cursor += 8;
        let sha_len = u32::from_le_bytes(data[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        if cursor + sha_len + 4 > data.len() {
            bail!("truncated pgo input sha");
        }
        let sha256 = String::from_utf8(data[cursor..cursor + sha_len].to_vec())?;
        cursor += sha_len;
        let wasm_len = u32::from_le_bytes(data[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        if cursor + wasm_len > data.len() {
            bail!("truncated pgo input wasm");
        }
        let wasm_bytes = data[cursor..cursor + wasm_len].to_vec();
        cursor += wasm_len;
        out.push(InputModule {
            sha256,
            wasm_bytes,
            compile_idx,
        });
    }
    Ok(out)
}

/// Parse `instret=<N>` and `MIPS=<F>` from harness stderr `[kwemu] ...`.
fn parse_kwemu_stats(stderr: &str) -> (u64, Option<f64>) {
    let mut instret = 0u64;
    let mut mips = None;
    for line in stderr.lines() {
        if let Some(pos) = line.find("instret=") {
            let rest = &line[pos + "instret=".len()..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(v) = digits.parse::<u64>() {
                instret = v;
            }
        }
        if let Some(pos) = line.find("MIPS=") {
            let rest = &line[pos + "MIPS=".len()..];
            let num: String = rest
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            if let Ok(v) = num.parse::<f64>() {
                mips = Some(v);
            }
        }
    }
    (instret, mips)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw_mmu::{MMU_OP_SPEC_REGISTER, MMU_PROT_RW};
    use wasm_encoder::{
        CodeSection, ConstExpr, ElementSection, Elements, ExportKind, ExportSection, Function,
        FunctionSection, ImportSection, MemArg, MemArgTarget, MemorySection,
        MemoryType as EncMemTy, RefType, TableSection, TableType as EncTableTy,
    };

    /// Build a synthetic mini-harness Wasm module simulating `kwh_run` -> `enter()` ->
    /// `call_indirect (type 0) (table 0)` with an outer loop that survives traps cleanly!
    fn build_mini_harness_wasm() -> Vec<u8> {
        let mut types = TypeSection::new();
        // 0: JitFn (i64, i64, i64, i64) -> i64
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        // 1: enter_slot(slot: i32, x: i64, cpu: i64, budget: i64) -> i64
        types.ty().function(
            [ValType::I32, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        // 2: host_write(i32, i64, i64) -> () (existing import to test index remapping!)
        types
            .ty()
            .function([ValType::I32, ValType::I64, ValType::I64], []);

        let mut imports = ImportSection::new();
        imports.import("env", "host_write", EntityType::Function(2));

        let mut funcs = FunctionSection::new();
        funcs.function(0); // func 1: stub(x, cpu, irqp, jl) -> jl << 8
        funcs.function(1); // func 2: enter_slot(slot, x, cpu, budget) -> call_indirect type 0

        let mut tables = TableSection::new();
        tables.table(EncTableTy {
            element_type: RefType::FUNCREF,
            minimum: 4,
            maximum: Some(4),
            table64: false,
            shared: false,
        });

        let mut mems = MemorySection::new();
        mems.memory(EncMemTy {
            minimum: 32,
            maximum: Some(64),
            memory64: false,
            shared: false,
            page_size_log2: None,
        });

        let mut exports = ExportSection::new();
        exports.export("memory", ExportKind::Memory, 0);
        exports.export("__indirect_function_table", ExportKind::Table, 0);
        exports.export("enter_slot", ExportKind::Func, 2);

        let mut elems = ElementSection::new();
        elems.active(
            Some(0),
            &ConstExpr::i32_const(0),
            Elements::Functions(std::borrow::Cow::Borrowed(&[1, 1, 1, 1])),
        );

        let mut codes = CodeSection::new();
        // func 1: stub -> (jl << 8) | 0
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::I64Const(8));
            f.instruction(&Instruction::I64Shl);
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // func 2: enter_slot(slot, x, cpu, budget) -> call_indirect (type 0) table 0
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::I64Const(0));
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::CallIndirect {
                type_index: 0,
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
        m.section(&elems);
        m.section(&codes);
        m.finish()
    }

    /// Build a synthetic zero-`hw_perm` JIT module performing unguarded `i64.load 1` or `i64.store 1`.
    fn build_unguarded_mem1_jit_wasm(is_store: bool) -> Vec<u8> {
        let mut types = TypeSection::new();
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );

        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(EncMemTy {
                minimum: 1,
                maximum: None,
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "guest_va",
            EntityType::Memory(EncMemTy {
                minimum: APERTURE_PAGES as u64,
                maximum: Some(APERTURE_PAGES as u64),
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );

        let mut funcs = FunctionSection::new();
        funcs.function(0);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);

        let mem0 = MemArg {
            offset: 0,
            align: 3,
            target: MemArgTarget::Memory(0),
            ordering: None,
        };
        let mem1 = MemArg {
            offset: 0,
            align: 3,
            target: MemArgTarget::Memory(1),
            ordering: None,
        };

        let mut codes = CodeSection::new();
        {
            // x[0] = guest VA to access; x[1] = value (store) or output (load).
            // Returns ((jl - 1) << 8) | 64 (CODE_DONE) on success!
            let mut f = Function::new([]);
            if is_store {
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::I32WrapI64);
                f.instruction(&Instruction::I64Load(mem0)); // va = x[0]
                f.instruction(&Instruction::I32WrapI64);
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::I32WrapI64);
                f.instruction(&Instruction::I64Load(MemArg { offset: 8, ..mem0 })); // val = x[1]
                f.instruction(&Instruction::I64Store(mem1));
            } else {
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::I32WrapI64);
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::I32WrapI64);
                f.instruction(&Instruction::I64Load(mem0)); // va = x[0]
                f.instruction(&Instruction::I32WrapI64);
                f.instruction(&Instruction::I64Load(mem1));
                f.instruction(&Instruction::I64Store(MemArg { offset: 8, ..mem0 })); // x[1] = *va
            }
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::I64Const(1));
            f.instruction(&Instruction::I64Sub);
            f.instruction(&Instruction::I64Const(8));
            f.instruction(&Instruction::I64Shl);
            f.instruction(&Instruction::I64Const(64)); // CODE_DONE
            f.instruction(&Instruction::I64Or);
            f.instruction(&Instruction::End);
            codes.function(&f);
        }

        let mut m = EncModule::new();
        m.section(&types);
        m.section(&imports);
        m.section(&funcs);
        m.section(&exports);
        m.section(&codes);
        m.finish()
    }

    #[test]
    fn spec_zero_hwperm_catches_trap_memory_out_of_bounds_and_resumes_without_unwinding() {
        let ctrl = Arc::new(HwMmuController::new().unwrap());
        let gran = ctrl.granularity() as u64;
        if gran == 0 {
            return;
        }
        let creator: Arc<dyn wasmtime::MemoryCreator> =
            Arc::new(HwMmuMemoryCreator::new(Arc::clone(&ctrl), true));
        let tuning = EngineTuning {
            opt_level: OptLevelArg::Speed,
            regalloc: RegallocArg::Backtracking,
            inlining: InliningArg::No,
            enable_branch_hinting: true,
            unwind_info: false,
            address_map: false,
            table_lazy_init: false,
            guard_before_memory: true,
            memory_init_cow: true,
            alias_analysis: true,
            licm: true,
            func_align_log2: 0,
            spectre_mitigations: false,
            pauth: false,
            parallel_compilation: false,
            pooling: false,
        };
        let engine = build_engine_with_options(
            CompilerKind::Cranelift,
            tuning,
            Some(creator),
            false,
        )
        .unwrap();

        let raw_harness = build_mini_harness_wasm();
        let (inst_harness, replaced) = instrument_harness_spec_tramp(&raw_harness).unwrap();
        assert_eq!(replaced, 1, "must rewrite exactly 1 JitFn call_indirect site");
        wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
            .validate_all(&inst_harness)
            .expect("instrumented harness must validate cleanly");

        let harness_mod = Module::new(&engine, &inst_harness).unwrap();
        let jit_cfg = JitConfig {
            caps: CAP_HW_MMU | CAP_SPEC_ZERO_HWPERM,
            strict: false,
            is_mem32: true,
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
        let mut store = Store::new(&engine, HostState::new(jit_cfg, None, None, true));
        store.limiter(|s| &mut s.limits);

        let mut linker = Linker::new(&engine);
        register_spec_jit_tramp(&mut linker).unwrap();
        register_host_imports(&mut linker, false).unwrap();

        ctrl.arm_mem0();
        let inst = linker.instantiate(&mut store, &harness_mod).unwrap();
        ctrl.disarm();
        let memory = inst.get_memory(&mut store, "memory").unwrap();
        let table = inst.get_table(&mut store, "__indirect_function_table").unwrap();
        ctrl.arm_mem1();
        let mem1 = Memory::new(
            &mut store,
            MemoryType::new(APERTURE_PAGES, Some(APERTURE_PAGES)).unwrap(),
        )
        .unwrap();
        ctrl.disarm();
        {
            let st = store.data_mut();
            st.memory = Some(memory);
            st.table = Some(table);
            st.guest_va = Some(mem1);
            st.hw_mmu = Some(Arc::clone(&ctrl));
        }

        // Install unguarded load (slot 1) and unguarded store (slot 2) JIT modules.
        let load_mod = Module::new(&engine, build_unguarded_mem1_jit_wasm(false)).unwrap();
        let store_mod = Module::new(&engine, build_unguarded_mem1_jit_wasm(true)).unwrap();
        let load_inst =
            wasmtime::Instance::new(&mut store, &load_mod, &[memory.into(), mem1.into()]).unwrap();
        let store_inst =
            wasmtime::Instance::new(&mut store, &store_mod, &[memory.into(), mem1.into()]).unwrap();
        let f_load = load_inst.get_func(&mut store, "f").unwrap();
        let f_store = store_inst.get_func(&mut store, "f").unwrap();
        table
            .set(&mut store, 1, wasmtime::Ref::Func(Some(f_load)))
            .unwrap();
        table
            .set(&mut store, 2, wasmtime::Ref::Func(Some(f_store)))
            .unwrap();

        let enter_slot = inst
            .get_typed_func::<(i32, i64, i64, i64), i64>(&mut store, "enter_slot")
            .unwrap();

        // Register `hw_perm` at offset 65536 in mem0.
        let perm_base: usize = 65536;
        assert_eq!(ctrl.handle_op(MMU_OP_SPEC_REGISTER, perm_base as u64, 0, 0), 1);

        let x_ptr: usize = 0x1000;
        let va: u64 = 0x0020_0000;
        let vpn0 = (va >> 12) as usize;
        let n_sub = (gran / 4096) as usize;
        {
            let m = memory.data_mut(&mut store);
            m[x_ptr..x_ptr + 8].copy_from_slice(&va.to_le_bytes());
            m[x_ptr + 8..x_ptr + 16].copy_from_slice(&0xCAFE_BABEu64.to_le_bytes());
            m[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        }

        // 1. Unmapped page: unguarded `i64.load 1` hits `PROT_NONE` -> `Trap::MemoryOutOfBounds`
        //    is CAUGHT by `kw_spec_jit_tramp`, returning clean op-0 hand-back `(1000 << 8) | 0`
        //    WITHOUT unwinding `enter_slot`! `x[1]` stays completely untouched!
        let r1 = enter_slot.call(&mut store, (1, x_ptr as i64, 0, 1000)).unwrap();
        assert_eq!(r1, 1000 << 8, "unmapped load must return clean op-0 hand-back");
        assert_eq!(ctrl.spec_traps(), 1);
        assert_eq!(
            u64::from_le_bytes(memory.data(&store)[x_ptr + 8..x_ptr + 16].try_into().unwrap()),
            0xCAFE_BABE,
            "trapping load must not corrupt x[1]"
        );

        // 2. Resolve demand fault: map page RW + populate `hw_perm = 3` -> resume cleanly!
        assert_eq!(ctrl.alias_map(va, 0, gran, MMU_PROT_RW), 1);
        for k in 0..n_sub {
            memory.data_mut(&mut store)[perm_base + vpn0 + k] = 3;
        }
        let r2 = enter_slot.call(&mut store, (1, x_ptr as i64, 0, 1000)).unwrap();
        assert_eq!(r2, (999 << 8) | 64, "mapped load must complete with CODE_DONE");
        assert_eq!(ctrl.spec_traps(), 1);
        assert_eq!(
            u64::from_le_bytes(memory.data(&store)[x_ptr + 8..x_ptr + 16].try_into().unwrap()),
            0x1122_3344_5566_7788
        );

        // 3. Simulate SMC/RO code superpage (`hw_perm` bit 1 cleared across host page):
        //    `sync_from_hw_perm` downgrades hardware protection to `PROT_READ`, so unguarded
        //    `i64.store 1` traps cleanly -> op-0 hand-back with ZERO memory corruption!
        for k in 0..n_sub {
            memory.data_mut(&mut store)[perm_base + vpn0 + k] = 1;
        }
        ctrl.mark_sync_dirty();
        memory.data_mut(&mut store)[x_ptr + 8..x_ptr + 16]
            .copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
        let r3 = enter_slot.call(&mut store, (2, x_ptr as i64, 0, 500)).unwrap();
        assert_eq!(r3, 500 << 8, "SMC/RO store must trap cleanly to op-0 hand-back");
        assert_eq!(ctrl.spec_traps(), 2);
        assert_eq!(
            u64::from_le_bytes(memory.data(&store)[0..8].try_into().unwrap()),
            0x1122_3344_5566_7788,
            "trapped store must not mutate guest memory"
        );
    }

    #[test]
    fn harness_cwasm_cache_roundtrip_and_corrupt_heal() {
        let tuning = EngineTuning {
            opt_level: OptLevelArg::Speed,
            regalloc: RegallocArg::Backtracking,
            inlining: InliningArg::No,
            enable_branch_hinting: true,
            unwind_info: false,
            address_map: false,
            table_lazy_init: false,
            guard_before_memory: true,
            memory_init_cow: true,
            alias_analysis: true,
            licm: true,
            func_align_log2: 0,
            spectre_mitigations: false,
            pauth: false,
            parallel_compilation: false,
            pooling: false,
        };
        let engine = build_engine(CompilerKind::Cranelift, tuning).unwrap();
        let fp = engine_fingerprint(&engine, CompilerKind::Cranelift, tuning, None);

        // Minimal standalone Wasm module exporting `add(i64, i64) -> i64`.
        let wasm_bytes = {
            let mut types = TypeSection::new();
            types
                .ty()
                .function([ValType::I64, ValType::I64], [ValType::I64]);
            let mut funcs = FunctionSection::new();
            funcs.function(0);
            let mut exports = ExportSection::new();
            exports.export("add", ExportKind::Func, 0);
            let mut codes = CodeSection::new();
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::End);
            codes.function(&f);
            let mut m = EncModule::new();
            m.section(&types);
            m.section(&funcs);
            m.section(&exports);
            m.section(&codes);
            m.finish()
        };

        let eval_add = |module: &Module| -> i64 {
            let mut store = Store::new(&engine, ());
            let inst = wasmtime::Instance::new(&mut store, module, &[]).unwrap();
            let add = inst
                .get_typed_func::<(i64, i64), i64>(&mut store, "add")
                .unwrap();
            add.call(&mut store, (17, 25)).unwrap()
        };

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let cache_dir = std::env::temp_dir().join(format!(
            "kwemu-harness-cache-test-{}-{unique}",
            std::process::id()
        ));
        let key = harness_cache_key(&wasm_bytes, &fp);
        assert_eq!(key.len(), 32);
        let expected_path = cache_dir.join(format!("harness-{key}.cwasm"));

        // 1. Cold miss: compiles and atomically persists `.cwasm` with no leftover `.tmp-*`.
        let (mod_miss, hit1) = load_or_compile_harness_module_in_dir(
            &engine,
            &wasm_bytes,
            &fp,
            true,
            Some(&cache_dir),
        )
        .unwrap();
        assert!(!hit1, "first load must be a cache miss");
        assert_eq!(eval_add(&mod_miss), 42);
        assert!(expected_path.is_file(), "cache file must be persisted");
        let leftovers: Vec<_> = std::fs::read_dir(&cache_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "no temp files should remain");

        // 2. Warm hit via zero-copy mmap (`use_mmap = true`).
        let (mod_hit_mmap, hit2) = load_or_compile_harness_module_in_dir(
            &engine,
            &wasm_bytes,
            &fp,
            true,
            Some(&cache_dir),
        )
        .unwrap();
        assert!(hit2, "second load (mmap) must be a cache hit");
        assert_eq!(eval_add(&mod_hit_mmap), 42);

        // 3. Warm hit via read + deserialize (`use_mmap = false`).
        let (mod_hit_read, hit3) = load_or_compile_harness_module_in_dir(
            &engine,
            &wasm_bytes,
            &fp,
            false,
            Some(&cache_dir),
        )
        .unwrap();
        assert!(hit3, "third load (read) must be a cache hit");
        assert_eq!(eval_add(&mod_hit_read), 42);

        // 4. Corrupt `.cwasm` cleanly falls back to fresh compile and heals the cache file.
        std::fs::write(&expected_path, b"corrupted-not-a-cwasm-payload").unwrap();
        let (mod_healed, hit4) = load_or_compile_harness_module_in_dir(
            &engine,
            &wasm_bytes,
            &fp,
            true,
            Some(&cache_dir),
        )
        .unwrap();
        assert!(!hit4, "corrupted cache entry must trigger fallback compile");
        assert_eq!(eval_add(&mod_healed), 42);

        // 5. After healing, next load hits cleanly again!
        let (mod_after_heal, hit5) = load_or_compile_harness_module_in_dir(
            &engine,
            &wasm_bytes,
            &fp,
            true,
            Some(&cache_dir),
        )
        .unwrap();
        assert!(hit5, "healed cache entry must hit on subsequent load");
        assert_eq!(eval_add(&mod_after_heal), 42);

        // 6. Symlink at cache path must not be followed (falls back and replaces with regular file).
        #[cfg(unix)]
        {
            let target = cache_dir.join("symlink-target.cwasm");
            std::fs::rename(&expected_path, &target).unwrap();
            std::os::unix::fs::symlink(&target, &expected_path).unwrap();
            let (mod_sym, hit_sym) = load_or_compile_harness_module_in_dir(
                &engine,
                &wasm_bytes,
                &fp,
                true,
                Some(&cache_dir),
            )
            .unwrap();
            assert!(!hit_sym, "symlink must not be treated as a cache hit");
            assert_eq!(eval_add(&mod_sym), 42);
            let meta = std::fs::symlink_metadata(&expected_path).unwrap();
            assert!(meta.file_type().is_file() && !meta.file_type().is_symlink());
        }

        // 7. Disabled cache (`None`) compiles without error; env resolver honors `0`/`none`/override.
        let (mod_nocache, hit_none) =
            load_or_compile_harness_module_in_dir(&engine, &wasm_bytes, &fp, true, None).unwrap();
        assert!(!hit_none);
        assert_eq!(eval_add(&mod_nocache), 42);
        assert_eq!(resolve_harness_cache_dir_from_val(Some("0")), None);
        assert_eq!(resolve_harness_cache_dir_from_val(Some("none")), None);
        assert_eq!(resolve_harness_cache_dir_from_val(Some(" NONE ")), None);
        assert_eq!(
            resolve_harness_cache_dir_from_val(Some("/tmp/custom-harness-cache")),
            Some(PathBuf::from("/tmp/custom-harness-cache"))
        );
        assert_eq!(
            resolve_harness_cache_dir_from_val(None),
            Some(std::env::temp_dir().join("kwemu-harness-cache"))
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
