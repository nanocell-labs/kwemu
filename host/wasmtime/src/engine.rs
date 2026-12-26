// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Wasmtime `Engine` construction, fingerprinting, and optional `wasm-opt`
//! memory32/table32 lowering.

use clap::ValueEnum;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use wasmtime::error::Context;
use wasmtime::{
    Config, Engine, Inlining, InstanceAllocationStrategy, MemoryCreator, OptLevel,
    PoolingAllocationConfig, RegallocAlgorithm, Result, Strategy, WasmBacktraceDetails, bail,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendKind {
    Winch,
    Cranelift,
    Aot,
}

impl BackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            BackendKind::Winch => "winch",
            BackendKind::Cranelift => "cranelift",
            BackendKind::Aot => "aot",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CompilerKind {
    Cranelift,
    Winch,
}

impl CompilerKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            CompilerKind::Cranelift => "cranelift",
            CompilerKind::Winch => "winch",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OptLevelArg {
    None,
    Speed,
    SpeedAndSize,
}

impl OptLevelArg {
    pub fn as_str(&self) -> &'static str {
        match self {
            OptLevelArg::None => "none",
            OptLevelArg::Speed => "speed",
            OptLevelArg::SpeedAndSize => "speed_and_size",
        }
    }

    pub fn to_wasmtime(self) -> OptLevel {
        match self {
            OptLevelArg::None => OptLevel::None,
            OptLevelArg::Speed => OptLevel::Speed,
            OptLevelArg::SpeedAndSize => OptLevel::SpeedAndSize,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegallocArg {
    Backtracking,
    SinglePass,
}

impl RegallocArg {
    pub fn as_str(&self) -> &'static str {
        match self {
            RegallocArg::Backtracking => "backtracking",
            RegallocArg::SinglePass => "single-pass",
        }
    }

    pub fn to_wasmtime(self) -> RegallocAlgorithm {
        match self {
            RegallocArg::Backtracking => RegallocAlgorithm::Backtracking,
            RegallocArg::SinglePass => RegallocAlgorithm::SinglePass,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum InliningArg {
    No,
    Intrinsics,
    Yes,
}

impl InliningArg {
    pub fn as_str(&self) -> &'static str {
        match self {
            InliningArg::No => "no",
            InliningArg::Intrinsics => "intrinsics",
            InliningArg::Yes => "yes",
        }
    }

    pub fn to_wasmtime(self) -> Inlining {
        match self {
            InliningArg::No => Inlining::No,
            InliningArg::Intrinsics => Inlining::Intrinsics,
            InliningArg::Yes => Inlining::Yes,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AotProfileArg {
    Full,
    WinchCompat,
}

#[derive(Debug, Clone, Copy)]
pub struct EngineTuning {
    pub opt_level: OptLevelArg,
    pub regalloc: RegallocArg,
    pub inlining: InliningArg,
    pub enable_branch_hinting: bool,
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
    pub parallel_compilation: bool,
    pub pooling: bool,
}

pub fn effective_compiler(backend: BackendKind, aot_compiler: CompilerKind) -> CompilerKind {
    match backend {
        BackendKind::Winch => CompilerKind::Winch,
        BackendKind::Cranelift => CompilerKind::Cranelift,
        BackendKind::Aot => aot_compiler,
    }
}

/// Build a Wasmtime `Engine` configured for the chosen compiler backend and tuning.
pub fn build_engine(compiler: CompilerKind, tuning: EngineTuning) -> Result<Engine> {
    build_engine_with_memory_creator(compiler, tuning, None)
}

/// Build a Wasmtime `Engine` with an optional custom [`MemoryCreator`] (used by
/// `CAP_HW_MMU` to back `memory 0` and the 4 GiB `memory 1` guest VA aperture).
pub fn build_engine_with_memory_creator(
    compiler: CompilerKind,
    tuning: EngineTuning,
    mem_creator: Option<Arc<dyn MemoryCreator>>,
) -> Result<Engine> {
    build_engine_with_options(compiler, tuning, mem_creator, false)
}

/// Build a Wasmtime `Engine` with an optional custom [`MemoryCreator`] and
/// optional Wasmtime `epoch_interruption` for hard wall-clock sandbox timeouts.
pub fn build_engine_with_options(
    compiler: CompilerKind,
    tuning: EngineTuning,
    mem_creator: Option<Arc<dyn MemoryCreator>>,
    epoch_interruption: bool,
) -> Result<Engine> {
    let mut config = Config::new();
    // Enable Wasm Multi-Memory on both Cranelift and Winch for `memory 1` (`env.guest_va`).
    config.wasm_multi_memory(true);
    // Disable native `.eh_frame` registration & Wasm backtrace tables unless
    // explicitly requested: avoids per-module macOS libunwind registration
    // overhead across hundreds of JIT-compiled modules. Wasmtime 52.0.1 bails
    // if `native_unwind_info(false)` is set on Windows, so keep it enabled there.
    if !cfg!(windows) || tuning.unwind_info {
        config.native_unwind_info(tuning.unwind_info);
    }
    if !tuning.unwind_info {
        config.wasm_backtrace_max_frames(None);
        config.wasm_backtrace_details(WasmBacktraceDetails::Disable);
    }
    config.generate_address_map(tuning.address_map);
    config.guard_before_linear_memory(tuning.guard_before_memory);
    config.memory_init_cow(tuning.memory_init_cow);
    config.parallel_compilation(tuning.parallel_compilation);
    if epoch_interruption {
        config.epoch_interruption(true);
    }
    if tuning.pooling {
        let mut pool = PoolingAllocationConfig::new();
        pool.total_core_instances(8192)
            .max_core_instance_size(1024 * 1024)
            .total_memories(4)
            .max_memories_per_module(2)
            .max_memory_size(1 << 30)
            .total_tables(4)
            .max_tables_per_module(1)
            .table_elements(16384);
        config.allocation_strategy(InstanceAllocationStrategy::Pooling(pool));
    } else if let Some(creator) = mem_creator {
        config.with_host_memory(creator);
    }
    match compiler {
        CompilerKind::Winch => {
            config.strategy(Strategy::Winch);
            // Winch on aarch64 does not support threads or relaxed-simd; keep
            // memory64 and fixed-width SIMD enabled so live probes report exact
            // compiler support without config-time panics.
            config.wasm_memory64(true);
            config.wasm_simd(true);
            config.wasm_relaxed_simd(false);
            config.wasm_tail_call(false);
            config.wasm_wide_arithmetic(false);
            config.wasm_branch_hinting(false);
        }
        CompilerKind::Cranelift => {
            config.strategy(Strategy::Cranelift);
            config.table_lazy_init(tuning.table_lazy_init);
            config.cranelift_opt_level(tuning.opt_level.to_wasmtime());
            config.cranelift_regalloc_algorithm(tuning.regalloc.to_wasmtime());
            config.compiler_inlining(tuning.inlining.to_wasmtime());
            config.wasm_memory64(true);
            config.wasm_simd(true);
            config.wasm_relaxed_simd(true);
            config.wasm_tail_call(true);
            config.wasm_wide_arithmetic(true);
            config.wasm_branch_hinting(tuning.enable_branch_hinting);
            if !tuning.alias_analysis {
                // SAFETY: Valid Cranelift boolean setting.
                unsafe {
                    config.cranelift_flag_set("enable_alias_analysis", "false");
                }
            }
            if !tuning.licm {
                // SAFETY: Valid Cranelift boolean setting.
                unsafe {
                    config.cranelift_flag_set("enable_licm", "false");
                }
            }
            if tuning.func_align_log2 > 0 {
                // SAFETY: Valid Cranelift numeric setting (`log2_min_function_alignment`).
                unsafe {
                    config.cranelift_flag_set(
                        "log2_min_function_alignment",
                        &tuning.func_align_log2.to_string(),
                    );
                }
            }
            if !tuning.spectre_mitigations {
                // SAFETY: Valid Cranelift boolean settings that omit speculative
                // `csel` barriers on bounds-checked table/heap accesses.
                unsafe {
                    config.cranelift_flag_set("enable_heap_access_spectre_mitigation", "false");
                    config.cranelift_flag_set("enable_table_access_spectre_mitigation", "false");
                }
            }
            if !tuning.pauth {
                // SAFETY: Valid Cranelift aarch64 setting omitting return-address signing.
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    config.cranelift_flag_set("sign_return_address", "false");
                }
            }
        }
    }
    Engine::new(&config).context("failed to initialize Wasmtime engine")
}

/// Deterministic SHA-256 `std::hash::Hasher` wrapper for computing a stable
/// AOT cache fingerprint from `Engine::precompile_compatibility_hash()`.
struct Sha256Hasher(Sha256);

impl Sha256Hasher {
    fn new() -> Self {
        Self(Sha256::new())
    }
    fn finish_hex(self) -> String {
        hex::encode(self.0.finalize())
    }
}

impl Hasher for Sha256Hasher {
    fn finish(&self) -> u64 {
        0
    }
    fn write(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }
}

/// Stable directory-safe fingerprint for AOT `.cwasm` cache isolation.
pub fn engine_fingerprint(
    engine: &Engine,
    compiler: CompilerKind,
    tuning: EngineTuning,
    wasm_opt_level: Option<&str>,
) -> String {
    let mut h = Sha256Hasher::new();
    engine.precompile_compatibility_hash().hash(&mut h);
    if let Some(lvl) = wasm_opt_level {
        h.write(b"wasm-opt:");
        h.write(lvl.as_bytes());
    }
    let digest = h.finish_hex();
    let suffix = match wasm_opt_level {
        Some(lvl) => format!("-wopt{}", lvl.trim_start_matches('-')),
        None => String::new(),
    };
    format!(
        "{}-{}-{}-{}-{}-{}{}-{}",
        compiler.as_str(),
        tuning.opt_level.as_str(),
        tuning.regalloc.as_str(),
        tuning.inlining.as_str(),
        std::env::consts::ARCH,
        std::env::consts::OS,
        suffix,
        &digest[..16]
    )
}

/// Locate `wasm-opt` binary.
pub fn find_wasm_opt(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    if let Ok(env_path) = std::env::var("WASM_OPT") {
        let p = PathBuf::from(env_path);
        if p.exists() {
            return Some(p);
        }
    }
    for candidate in ["/opt/homebrew/bin/wasm-opt", "/usr/local/bin/wasm-opt"] {
        let p = PathBuf::from(candidate);
        if p.exists() {
            return Some(p);
        }
    }
    // Scan PATH directly (cross-platform: works on Windows without `which`).
    if let Some(path_os) = std::env::var_os("PATH") {
        let names: &[&str] = if cfg!(windows) {
            &["wasm-opt.exe", "wasm-opt"]
        } else {
            &["wasm-opt"]
        };
        for dir in std::env::split_paths(&path_os) {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Compute a fast metadata key `(canonical_path_hash, len, mtime_ns)` for a
/// harness file so warm runs avoid re-reading and SHA-256-hashing multi-MiB
/// `.wasm` files on every invocation.
pub fn file_stat_key(path: &Path) -> Result<String> {
    let meta =
        std::fs::metadata(path).with_context(|| format!("failed to stat {}", path.display()))?;
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0u128, |d| d.as_nanos());
    let mut h = Sha256::new();
    h.update(canon.to_string_lossy().as_bytes());
    h.update(meta.len().to_le_bytes());
    h.update(mtime_ns.to_le_bytes());
    Ok(hex::encode(h.finalize())[..24].to_string())
}

/// Lower a memory64/table64 `.wasm` module to memory32/table32 via `wasm-opt`.
/// Caches the lowered file in a temp directory keyed by fast file metadata so
/// repeated invocations avoid re-running `wasm-opt` or hashing the input.
pub fn lower_to_mem32(wasm_path: &Path, wasm_opt_override: Option<&Path>) -> Result<Vec<u8>> {
    let key = file_stat_key(wasm_path)?;
    let cache_dir = std::env::temp_dir().join("kwemu-wasmtime-mem32");
    std::fs::create_dir_all(&cache_dir)?;
    let cached_path = cache_dir.join(format!("{key}.wasm"));
    if let Ok(bytes) = std::fs::read(&cached_path) {
        return Ok(bytes);
    }

    let wasm_opt = find_wasm_opt(wasm_opt_override)
        .context("wasm-opt not found (required for --mem32; install binaryen or pass --wasm-opt)")?;

    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_out = cache_dir.join(format!("{key}.{}.{seq}.tmp.wasm", std::process::id()));
    let output = Command::new(&wasm_opt)
        .args([
            "-g",
            "--enable-memory64",
            "--enable-bulk-memory",
            "--enable-sign-ext",
            "--enable-nontrapping-float-to-int",
            "--enable-mutable-globals",
            "--enable-threads",
            "--memory64-lowering",
            "--table64-lowering",
        ])
        .arg(wasm_path)
        .arg("-o")
        .arg(&tmp_out)
        .output()
        .with_context(|| format!("failed to execute {}", wasm_opt.display()))?;

    if !output.status.success() {
        let _ = std::fs::remove_file(&tmp_out);
        bail!(
            "wasm-opt memory64 lowering failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let lowered = std::fs::read(&tmp_out)?;
    let _ = std::fs::rename(&tmp_out, &cached_path);
    Ok(lowered)
}

/// Atomically write bytes to `dest` via a sibling temp file + rename.
pub fn atomic_write(dest: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dest.with_extension(format!("cwasm.tmp.{}.{}", std::process::id(), seq));
    std::fs::write(&tmp, bytes)?;
    if let Err(e) = std::fs::rename(&tmp, dest) {
        let _ = std::fs::remove_file(&tmp);
        // On Windows, renaming over an already-mmapped immutable `.cwasm` returns
        // PermissionDenied/AlreadyExists; treat as success if `dest` is already in place.
        if cfg!(windows)
            && matches!(
                e.kind(),
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::AlreadyExists
            )
            && dest.exists()
        {
            return Ok(());
        }
        return Err(e.into());
    }
    Ok(())
}
