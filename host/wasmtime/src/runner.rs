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
    link_super_module,
};
use clap::ValueEnum;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use wasmtime::error::Context;
use wasmtime::{Engine, Linker, Memory, MemoryType, Module, Result, Store, bail};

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
    pub no_budget: bool,
    pub fast_fp: bool,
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
    pub quiet_guest: bool,
    pub strict: bool,
}

#[derive(Debug, Serialize)]
pub struct RunReport {
    pub backend: String,
    pub opt_level: String,
    pub mem32: bool,
    pub hw_mmu: bool,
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
    if opts.ro_zero_smc {
        caps |= CAP_RO_ZERO_SMC;
    }
    if opts.no_ro_zero_smc {
        caps &= !CAP_RO_ZERO_SMC;
    }

    caps
}

/// Load (compile or deserialize) the harness or unit-test module for the chosen backend.
/// Also returns the harness Wasm bytes when loaded from disk (for optional
/// background Cranelift precompilation during `--winch-to-aot`).
fn load_harness_module(
    engine: &Engine,
    opts: &RunOptions,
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

    // Fast AOT warm path: check precompiled harness `.cwasm` by file metadata key
    // before reading or lowering the `.wasm` bytes.
    if opts.backend == BackendKind::Aot {
        if let Some(dir) = cache_subdir {
            let mode = if opts.mem32 { "m32" } else { "m64" };
            let key = file_stat_key(&opts.wasm_path)?;
            let cwasm_path = dir.join(format!("harness-{mode}-{key}.cwasm"));
            // SAFETY: Produced by this exact engine fingerprint via precompile_module + atomic_write.
            if let Ok(m) = unsafe { Module::deserialize_file(engine, &cwasm_path) } {
                let is_mem32 = module_is_mem32(&m);
                return Ok((m, is_mem32, t0.elapsed().as_nanos() as u64, None));
            }

            let wasm_bytes = if opts.mem32 {
                lower_to_mem32(&opts.wasm_path, opts.wasm_opt.as_deref())?
            } else {
                std::fs::read(&opts.wasm_path)
                    .with_context(|| format!("failed to read {}", opts.wasm_path.display()))?
            };
            let cwasm = engine.precompile_module(&wasm_bytes)?;
            atomic_write(&cwasm_path, &cwasm)?;
            // SAFETY: Just produced by `engine.precompile_module`.
            let module = unsafe { Module::deserialize(engine, &cwasm) }?;
            let is_mem32 = module_is_mem32(&module);
            return Ok((module, is_mem32, t0.elapsed().as_nanos() as u64, None));
        }
    }

    // Obtain Wasm bytes (lowered to memory32 if requested).
    let wasm_bytes = if opts.mem32 {
        lower_to_mem32(&opts.wasm_path, opts.wasm_opt.as_deref())?
    } else {
        std::fs::read(&opts.wasm_path)
            .with_context(|| format!("failed to read {}", opts.wasm_path.display()))?
    };

    let module = if opts.backend == BackendKind::Aot {
        let cwasm = engine.precompile_module(&wasm_bytes)?;
        // SAFETY: Just produced by `engine.precompile_module`.
        unsafe { Module::deserialize(engine, &cwasm) }?
    } else {
        Module::new(engine, &wasm_bytes)
            .with_context(|| format!("failed to compile {}", opts.wasm_path.display()))?
    };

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
        load_harness_module(&engine, &effective_opts, cache_subdir.as_deref())?;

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
    let super_cache_stem = {
        let key = guest_key.as_deref().unwrap_or("guest");
        if let Some((_, ref aot_key)) = aot_pack_seed {
            format!("super-{key}-{caps}-aot-{aot_key}")
        } else {
            format!("super-{key}-{caps}")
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
            let link_opts = SuperLinkOptions {
                max_direct_targets: effective_opts.super_aot_max_targets,
                pgo_layout: effective_opts.super_aot_pgo,
                direct_calls: effective_opts.super_aot_direct_calls,
            };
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
                        stats: linked.stats,
                    };
                    if let Ok(manifest_json) = serde_json::to_vec_pretty(&manifest) {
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

    Ok(RunReport {
        backend: opts.backend.as_str().to_string(),
        opt_level: opts.opt_level.as_str().to_string(),
        mem32: actual_mem32,
        hw_mmu: (caps & CAP_HW_MMU) != 0,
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
        load_harness_module(&engine, &effective_opts, cache_subdir.as_deref())?;

    let has_unkernel = module.imports().any(|i| i.module() == "unkernel");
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
