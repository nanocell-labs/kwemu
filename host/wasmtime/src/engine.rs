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

impl EngineTuning {
    pub fn to_native_jit_tuning(self) -> kwemu_clif::NativeJitTuning {
        kwemu_clif::NativeJitTuning {
            // Keep the Wasm harness at `self.opt_level` (`speed`), while defaulting
            // direct KWIR Cranelift codegen to `none` + `backtracking` (Zig `opt.zig`
            // already optimizes the SSA IR; skipping egraph eliminates redundant
            // compile latency and LICM register pressure across multi-block regions).
            opt_level: match self.opt_level {
                OptLevelArg::SpeedAndSize => "speed_and_size",
                OptLevelArg::Speed | OptLevelArg::None => "none",
            },
            regalloc: match self.regalloc {
                RegallocArg::Backtracking => "backtracking",
                RegallocArg::SinglePass => "single_pass",
            },
            alias_analysis: self.alias_analysis,
            licm: self.licm,
            enable_verifier: cfg!(debug_assertions),
            unwind_info: self.unwind_info,
            preserve_frame_pointers: false,
            enable_probestack: false,
            spectre_mitigations: self.spectre_mitigations,
            pauth: false,
            func_align_log2: if self.func_align_log2 > 0 {
                self.func_align_log2
            } else {
                4
            },
            bb_padding_log2_minus_one: 0,
            full_hw_perm: true,
            va_limit_is_4gib: true,
            v1_tail_links: true,
            hw_mmu_guard_page: false,
        }
    }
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

/// Guaranteed static virtual-memory reservation (4 GiB) on 64-bit hosts so
/// Cranelift elides 100% of software bounds checks on 32-bit `memory 1`
/// (`env.guest_va`, fixed 4 GiB `min = max = 65536`) accesses for all static
/// offsets `< MEM1_POST_GUARD_BYTES` while retaining full hardware-guard-page
/// sandbox safety.
#[cfg(target_pointer_width = "64")]
pub const MEM1_STATIC_RESERVATION_BYTES: u64 = 1u64 << 32;

/// Guaranteed post-memory `PROT_NONE` hardware guard region (32 MiB) on 64-bit
/// hosts, matching Wasmtime's 64-bit default so `memory_reservation +
/// memory_guard_size >= 4 GiB + offset + access_size` holds for every guest
/// JIT `memory 1` load/store immediate offset (`< 32 MiB`).
#[cfg(target_pointer_width = "64")]
pub const MEM1_POST_GUARD_BYTES: u64 = 32u64 << 20;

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
    // Explicitly pin 64-bit virtual-memory trap & static-reservation tunables so
    // `memory 1` (`env.guest_va`, 4 GiB memory32 with `min = max = 65536`) is
    // guaranteed to hit Cranelift's zero-bounds-check elision path regardless of
    // upstream Wasmtime default changes (`MmapMemory::new` automatically zeroes
    // `memory_reservation_for_growth` whenever `max <= memory_reservation`).
    #[cfg(target_pointer_width = "64")]
    {
        config.signals_based_traps(true);
        config.memory_reservation(MEM1_STATIC_RESERVATION_BYTES);
        config.memory_guard_size(MEM1_POST_GUARD_BYTES);
        // Pin fixed base pointers on 64-bit: `memory 0` grows strictly in-place
        // within its 4 GiB reservation and `memory 1` is fixed 4 GiB, so Cranelift
        // can cache both base pointers in registers across function calls!
        config.memory_may_move(false);
    }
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
            config.wasm_function_references(false);
            config.wasm_exceptions(false);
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
            // Explicitly pin hardware-native non-deterministic Relaxed-SIMD
            // lowering (`fmla`/`fmls`, `sdot`, `tbl`, `fmin`/`fmax`, `bsl`);
            // strict IEEE mode only emits live-probed bit-exact ops.
            config.relaxed_simd_deterministic(false);
            config.wasm_tail_call(true);
            config.wasm_wide_arithmetic(true);
            config.wasm_function_references(true);
            config.wasm_exceptions(true);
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
                // `csel`/`csdb` barriers on bounds-checked table/heap accesses.
                unsafe {
                    config.cranelift_flag_set("enable_heap_access_spectre_mitigation", "false");
                    config.cranelift_flag_set("enable_table_access_spectre_mitigation", "false");
                    #[cfg(target_arch = "aarch64")]
                    config.cranelift_flag_set("use_csdb", "false");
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

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_encoder::{
        BlockType, CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
        ImportSection, Instruction, MemArg, MemArgTarget, MemoryType as EncMemoryType,
        Module as EncModule, TypeSection, ValType,
    };

    fn mem1_arg(offset: u64) -> MemArg {
        MemArg {
            offset,
            align: 3,
            target: MemArgTarget::Memory(1),
            ordering: None,
        }
    }

    fn default_cranelift_tuning(spectre_mitigations: bool) -> EngineTuning {
        EngineTuning {
            opt_level: OptLevelArg::Speed,
            regalloc: RegallocArg::Backtracking,
            inlining: InliningArg::No,
            enable_branch_hinting: true,
            unwind_info: false,
            address_map: false,
            table_lazy_init: false,
            guard_before_memory: false,
            memory_init_cow: true,
            alias_analysis: true,
            licm: true,
            func_align_log2: 0,
            spectre_mitigations,
            pauth: false,
            parallel_compilation: false,
            pooling: false,
        }
    }

    /// Build a multi-memory Wasm module matching kwemu's `CAP_HW_MMU` layout:
    /// - `memory 0` (`env.memory`): 32-bit guest RAM (`min = 16`, unshared)
    /// - `memory 1` (`env.guest_va`): fixed 4 GiB 32-bit aperture (`min = 65536, max = 65536`)
    fn build_mem1_bounds_probe_wasm() -> Vec<u8> {
        let mut types = TypeSection::new();
        // type 0: (i32) -> i64
        types.ty().function([ValType::I32], [ValType::I64]);
        // type 1: (i32, i64) -> ()
        types.ty().function([ValType::I32, ValType::I64], []);
        // type 2: (i32, i32) -> i64
        types
            .ty()
            .function([ValType::I32, ValType::I32], [ValType::I64]);

        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(EncMemoryType {
                minimum: 16,
                maximum: Some(4096),
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "guest_va",
            EntityType::Memory(EncMemoryType {
                minimum: 65_536,
                maximum: Some(65_536),
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );

        let mut funcs = FunctionSection::new();
        funcs.function(0); // 0: load_mem1_off0
        funcs.function(0); // 1: load_mem1_off8
        funcs.function(0); // 2: load_mem1_off4096
        funcs.function(1); // 3: store_mem1_off16
        funcs.function(2); // 4: loop_sum_mem1
        funcs.function(0); // 5: load_mem1_off_32m (positive control: offset == 32 MiB > guard - 8)

        let mut exports = ExportSection::new();
        exports.export("load_mem1_off0", ExportKind::Func, 0);
        exports.export("load_mem1_off8", ExportKind::Func, 1);
        exports.export("load_mem1_off4096", ExportKind::Func, 2);
        exports.export("store_mem1_off16", ExportKind::Func, 3);
        exports.export("loop_sum_mem1", ExportKind::Func, 4);
        exports.export("load_mem1_off_32m", ExportKind::Func, 5);

        let mut codes = CodeSection::new();

        // 0: load_mem1_off0(addr: i32) -> i64
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Load(mem1_arg(0)));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }

        // 1: load_mem1_off8(addr: i32) -> i64
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Load(mem1_arg(8)));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }

        // 2: load_mem1_off4096(addr: i32) -> i64
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Load(mem1_arg(4096)));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }

        // 3: store_mem1_off16(addr: i32, val: i64)
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64Store(mem1_arg(16)));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }

        // 4: loop_sum_mem1(base: i32, count: i32) -> i64
        {
            let mut f = Function::new([(1, ValType::I64)]);
            f.instruction(&Instruction::Block(BlockType::Empty));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I32Eqz);
            f.instruction(&Instruction::BrIf(0));
            f.instruction(&Instruction::Loop(BlockType::Empty));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Load(mem1_arg(0)));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::LocalSet(2));
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I32Const(8));
            f.instruction(&Instruction::I32Add);
            f.instruction(&Instruction::LocalSet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalTee(1));
            f.instruction(&Instruction::BrIf(0));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }

        // 5: load_mem1_off_32m(addr: i32) -> i64 (positive control: 32 MiB + 8 > 32 MiB guard)
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Load(mem1_arg(32 * 1024 * 1024)));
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

    /// Minimal ELF64 `.symtab`/`.strtab`/`.text` extractor for Wasmtime `.cwasm` artifacts
    /// (works on macOS, Linux, and Windows without invoking external tools).
    #[cfg(target_arch = "aarch64")]
    fn extract_cwasm_func_code<'a>(cwasm: &'a [u8], name_substring: &str) -> Option<&'a [u8]> {
        if cwasm.len() < 64 || &cwasm[..4] != b"\x7fELF" || cwasm[4] != 2 || cwasm[5] != 1 {
            return None;
        }
        let u16_le = |off: usize| -> Option<u16> {
            Some(u16::from_le_bytes(cwasm.get(off..off + 2)?.try_into().ok()?))
        };
        let u32_le = |off: usize| -> Option<u32> {
            Some(u32::from_le_bytes(cwasm.get(off..off + 4)?.try_into().ok()?))
        };
        let u64_le = |off: usize| -> Option<u64> {
            Some(u64::from_le_bytes(cwasm.get(off..off + 8)?.try_into().ok()?))
        };

        let shoff = u64_le(40)? as usize;
        let shentsize = u16_le(58)? as usize;
        let shnum = u16_le(60)? as usize;
        if shentsize < 64 {
            return None;
        }

        // Locate SHT_SYMTAB (sh_type == 2) and its linked SHT_STRTAB.
        let mut symtab_hdr = None;
        for i in 0..shnum {
            let off = shoff + i * shentsize;
            if u32_le(off + 4)? == 2 {
                symtab_hdr = Some((
                    u64_le(off + 24)? as usize, // sh_offset
                    u64_le(off + 32)? as usize, // sh_size
                    u32_le(off + 40)? as usize, // sh_link (strtab index)
                    u64_le(off + 56)? as usize, // sh_entsize
                ));
                break;
            }
        }
        let (sym_off, sym_size, str_idx, sym_entsize) = symtab_hdr?;
        if sym_entsize < 24 || str_idx >= shnum {
            return None;
        }
        let str_hdr = shoff + str_idx * shentsize;
        let str_off = u64_le(str_hdr + 24)? as usize;
        let str_size = u64_le(str_hdr + 32)? as usize;
        let strtab = cwasm.get(str_off..str_off + str_size)?;

        let count = sym_size / sym_entsize;
        for i in 0..count {
            let e = sym_off + i * sym_entsize;
            let st_name = u32_le(e)? as usize;
            let st_shndx = u16_le(e + 6)? as usize;
            let st_value = u64_le(e + 8)? as usize;
            let st_size = u64_le(e + 16)? as usize;
            if st_name >= strtab.len() || st_shndx == 0 || st_shndx >= shnum || st_size == 0 {
                continue;
            }
            let nul = strtab[st_name..].iter().position(|&b| b == 0)?;
            let sym_name = std::str::from_utf8(&strtab[st_name..st_name + nul]).ok()?;
            if sym_name.contains(name_substring) {
                let sec_hdr = shoff + st_shndx * shentsize;
                let sec_off = u64_le(sec_hdr + 24)? as usize;
                let sec_addr = u64_le(sec_hdr + 16)? as usize;
                let rel = st_value.checked_sub(sec_addr)?;
                return cwasm.get(sec_off + rel..sec_off + rel + st_size);
            }
        }
        None
    }

    /// Count AArch64 bounds-check / trap instructions (`subs`/`cmp`, `b.cond`, `csel`, `udf`).
    #[cfg(target_arch = "aarch64")]
    fn count_aarch64_bounds_check_insns(code: &[u8]) -> (usize, usize, usize, usize) {
        let mut cmp_subs = 0usize;
        let mut b_cond = 0usize;
        let mut csel = 0usize;
        let mut udf = 0usize;
        for chunk in code.chunks_exact(4) {
            let insn = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            // UDF #imm16: 0000_0000_0000_0000_xxxx_xxxx_xxxx_xxxx
            if (insn & 0xFFFF_0000) == 0x0000_0000 {
                udf += 1;
            }
            // B.cond: 0101_0100_xxxx_xxxx_xxxx_xxxx_xxx0_xxxx
            if (insn & 0xFF00_0010) == 0x5400_0000 {
                b_cond += 1;
            }
            // SUBS (immediate): x11_10001_...  | SUBS (shifted/extended reg): x11_01011_...
            if (insn & 0x7F80_0000) == 0x7100_0000 || (insn & 0x7F20_0000) == 0x6B00_0000 {
                cmp_subs += 1;
            }
            // CSEL: x00_11010100_xxxxx_xxxx_00_xxxxx_xxxxx
            if (insn & 0x7FE0_0C00) == 0x1A80_0000 {
                csel += 1;
            }
        }
        (cmp_subs, b_cond, csel, udf)
    }

    #[test]
    fn mem1_4gib_fixed_elides_all_bounds_checks_with_hardware_guard_safety() {
        let wasm = build_mem1_bounds_probe_wasm();
        for spectre in [false, true] {
            let engine =
                build_engine(CompilerKind::Cranelift, default_cranelift_tuning(spectre)).unwrap();
            let cwasm = engine.precompile_module(&wasm).unwrap();
            assert!(!cwasm.is_empty());

            #[cfg(target_arch = "aarch64")]
            {
                for name in [
                    "wasm[0]::function[0]", // load_mem1_off0
                    "wasm[0]::function[1]", // load_mem1_off8
                    "wasm[0]::function[2]", // load_mem1_off4096
                    "wasm[0]::function[3]", // store_mem1_off16
                ] {
                    let code = extract_cwasm_func_code(&cwasm, name)
                        .unwrap_or_else(|| panic!("missing symbol {name} in .cwasm"));
                    let (cmp_subs, b_cond, csel, udf) = count_aarch64_bounds_check_insns(code);
                    assert_eq!(
                        (cmp_subs, b_cond, csel, udf),
                        (0, 0, 0, 0),
                        "expected ZERO bounds-check instructions in {name} (spectre={spectre}), got cmp/subs={cmp_subs}, b.cond={b_cond}, csel={csel}, udf={udf}"
                    );
                }

                // Positive control: `offset = 32 MiB` (+ 8 bytes > 32 MiB post-guard) MUST emit
                // an explicit bounds check / trap so we know the scanner catches real checks!
                let ctrl = extract_cwasm_func_code(&cwasm, "wasm[0]::function[5]")
                    .expect("missing positive control symbol wasm[0]::function[5]");
                let (cmp_subs, b_cond, csel, udf) = count_aarch64_bounds_check_insns(ctrl);
                assert!(
                    cmp_subs > 0 && (b_cond > 0 || csel > 0 || udf > 0),
                    "positive control (offset=32MiB) should emit explicit bounds check, got cmp={cmp_subs}, b.cond={b_cond}, csel={csel}, udf={udf}"
                );

                // Loop body (`loop_sum_mem1`): zero `csel` and zero `udf` traps, and `memory 1`
                // base pointer is hoisted outside the loop because `min == max == 65536`.
                let loop_code = extract_cwasm_func_code(&cwasm, "wasm[0]::function[4]")
                    .expect("missing symbol wasm[0]::function[4]");
                let (_l_cmp, _l_bcond, l_csel, l_udf) = count_aarch64_bounds_check_insns(loop_code);
                assert_eq!(
                    (l_csel, l_udf),
                    (0, 0),
                    "loop_sum_mem1 must emit zero bounds-check csel/udf traps"
                );

                if !spectre && std::env::var_os("KWEMU_DUMP_OBJDUMP").is_some() {
                    let tmp = std::env::temp_dir().join("kwemu_mem1_audit.cwasm");
                    std::fs::write(&tmp, &cwasm).unwrap();
                    if let Ok(out) = Command::new("objdump").args(["-d", tmp.to_str().unwrap()]).output() {
                        eprintln!("=== objdump -d (unshared memory 1, spectre=false) ===\n{}", String::from_utf8_lossy(&out.stdout));
                    }
                    let _ = std::fs::remove_file(&tmp);
                }
            }
        }
    }

    #[test]
    fn mem1_zero_bounds_check_preserves_hardware_guard_page_trap_safety() {
        use crate::hw_mmu::{APERTURE_PAGES, HwMmuController, HwMmuMemoryCreator, MMU_PROT_RW};
        use wasmtime::{Memory, MemoryType, Module, Store, Trap};

        let controller = Arc::new(HwMmuController::new().unwrap());
        if controller.granularity() == 0 {
            return;
        }
        let creator: Arc<dyn MemoryCreator> = Arc::new(HwMmuMemoryCreator::new(
            Arc::clone(&controller),
            false,
        ));
        let engine = build_engine_with_memory_creator(
            CompilerKind::Cranelift,
            default_cranelift_tuning(false),
            Some(creator),
        )
        .unwrap();
        let module = Module::new(&engine, build_mem1_bounds_probe_wasm()).unwrap();
        let mut store = Store::new(&engine, ());

        controller.arm_mem0();
        let mem0 = Memory::new(&mut store, MemoryType::new(16, Some(4096)).unwrap()).unwrap();
        controller.arm_mem1();
        let mem1 = Memory::new(
            &mut store,
            MemoryType::new(APERTURE_PAGES, Some(APERTURE_PAGES)).unwrap(),
        )
        .unwrap();
        controller.disarm();

        let inst = wasmtime::Instance::new(&mut store, &module, &[mem0.into(), mem1.into()]).unwrap();
        let load0 = inst
            .get_typed_func::<i32, i64>(&mut store, "load_mem1_off0")
            .unwrap();
        let load8 = inst
            .get_typed_func::<i32, i64>(&mut store, "load_mem1_off8")
            .unwrap();
        let store16 = inst
            .get_typed_func::<(i32, i64), ()>(&mut store, "store_mem1_off16")
            .unwrap();

        let gran = controller.granularity() as u64;
        let va = 0x0010_0000u64;
        assert_eq!(controller.alias_map(va, 0, gran, MMU_PROT_RW), 1);

        // Mapped page: zero-bounds-check store + load succeeds with zero-copy alias into mem0.
        store16.call(&mut store, (va as i32, 0x1122_3344_5566_7788u64 as i64)).unwrap();
        assert_eq!(
            load8.call(&mut store, (va + 8) as i32).unwrap(),
            0x1122_3344_5566_7788u64 as i64
        );
        assert_eq!(
            u64::from_le_bytes(mem0.data(&store)[16..24].try_into().unwrap()),
            0x1122_3344_5566_7788
        );

        // Unmapped PROT_NONE guest VA: hardware signal handler catches SIGSEGV/Mach fault
        // cleanly as a Wasm `MemoryOutOfBounds` trap!
        let err = load0.call(&mut store, 0x0020_0000i32).unwrap_err();
        assert_eq!(
            err.downcast_ref::<Trap>(),
            Some(&Trap::MemoryOutOfBounds),
            "unmapped memory 1 access must trap cleanly via hardware guard page, got {err:?}"
        );

        // Wrap-past-4GiB into the 32 MiB post-memory hardware guard region (`0xFFFF_FFF8 + 8`):
        // caught purely by hardware guard pages with 0 software bounds checks!
        let guard_err = load8.call(&mut store, -8i32).unwrap_err();
        assert_eq!(
            guard_err.downcast_ref::<Trap>(),
            Some(&Trap::MemoryOutOfBounds),
            "post-4GiB guard region access must trap cleanly via hardware guard page, got {guard_err:?}"
        );
    }

    #[test]
    fn wasm3_wide_mul_and_relaxed_simd_compile_to_native_aarch64_insns() {
        use wasm_encoder::ValType;
        use wasmparser::{Validator, WasmFeatures};

        let mut types = TypeSection::new();
        // 0: (i64, i64) -> i64
        types
            .ty()
            .function([ValType::I64, ValType::I64], [ValType::I64]);
        // 1: (i64, i64) -> (i64, i64)
        types
            .ty()
            .function([ValType::I64, ValType::I64], [ValType::I64, ValType::I64]);
        // 2: (f32, f32, f32) -> f32
        types
            .ty()
            .function([ValType::F32, ValType::F32, ValType::F32], [ValType::F32]);
        // 3: (f64, f64, f64) -> f64
        types
            .ty()
            .function([ValType::F64, ValType::F64, ValType::F64], [ValType::F64]);
        // 4: (i64, i64, i32) -> i32
        types
            .ty()
            .function([ValType::I64, ValType::I64, ValType::I32], [ValType::I32]);
        // 5: (i64, i64) -> i64 (v128 swizzle/laneselect probe)
        types
            .ty()
            .function([ValType::F32, ValType::F32], [ValType::F32]);
        // 6: (f64, f64) -> f64
        types
            .ty()
            .function([ValType::F64, ValType::F64], [ValType::F64]);

        // 7: (i64, i64, i64) -> i64 (v128 relaxed_laneselect probe)
        types
            .ty()
            .function([ValType::I64, ValType::I64, ValType::I64], [ValType::I64]);

        let mut funcs = FunctionSection::new();
        funcs.function(0); // 0: umulh
        funcs.function(0); // 1: smulh
        funcs.function(1); // 2: mul_umulh_pair
        funcs.function(2); // 3: fmla_f32
        funcs.function(2); // 4: fmls_f32
        funcs.function(3); // 5: fmla_f64
        funcs.function(3); // 6: fmls_f64
        funcs.function(4); // 7: sdot_i32
        funcs.function(0); // 8: rswizzle
        funcs.function(5); // 9: rmin_f32
        funcs.function(5); // 10: rmax_f32
        funcs.function(6); // 11: rmin_f64
        funcs.function(6); // 12: rmax_f64
        funcs.function(7); // 13: rlaneselect

        let mut exports = ExportSection::new();
        for (i, name) in [
            "umulh",
            "smulh",
            "mul_umulh_pair",
            "fmla_f32",
            "fmls_f32",
            "fmla_f64",
            "fmls_f64",
            "sdot_i32",
            "rswizzle",
            "rmin_f32",
            "rmax_f32",
            "rmin_f64",
            "rmax_f64",
            "rlaneselect",
        ]
        .iter()
        .enumerate()
        {
            exports.export(name, ExportKind::Func, i as u32);
        }

        let mut codes = CodeSection::new();
        // 0: umulh (i64.mul_wide_u + drop low)
        {
            let mut f = Function::new([(1, ValType::I64)]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64MulWideU);
            f.instruction(&Instruction::LocalSet(2));
            f.instruction(&Instruction::Drop);
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // 1: smulh (i64.mul_wide_s + drop low)
        {
            let mut f = Function::new([(1, ValType::I64)]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64MulWideS);
            f.instruction(&Instruction::LocalSet(2));
            f.instruction(&Instruction::Drop);
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // 2: mul_umulh_pair (keeps both lo & hi)
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64MulWideU);
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // 3..4: f32x4.relaxed_madd / relaxed_nmadd
        for op in [Instruction::F32x4RelaxedMadd, Instruction::F32x4RelaxedNmadd] {
            let mut f = Function::new([]);
            for idx in 0..3 {
                f.instruction(&Instruction::LocalGet(idx));
                f.instruction(&Instruction::F32x4Splat);
            }
            f.instruction(&op);
            f.instruction(&Instruction::F32x4ExtractLane(0));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // 5..6: f64x2.relaxed_madd / relaxed_nmadd
        for op in [Instruction::F64x2RelaxedMadd, Instruction::F64x2RelaxedNmadd] {
            let mut f = Function::new([]);
            for idx in 0..3 {
                f.instruction(&Instruction::LocalGet(idx));
                f.instruction(&Instruction::F64x2Splat);
            }
            f.instruction(&op);
            f.instruction(&Instruction::F64x2ExtractLane(0));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // 7: i32x4.relaxed_dot_i8x16_i7x16_add_s
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64x2Splat);
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64x2Splat);
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::I32x4Splat);
            f.instruction(&Instruction::I32x4RelaxedDotI8x16I7x16AddS);
            f.instruction(&Instruction::I32x4ExtractLane(0));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // 8: i8x16.relaxed_swizzle
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64x2Splat);
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64x2Splat);
            f.instruction(&Instruction::I8x16RelaxedSwizzle);
            f.instruction(&Instruction::I64x2ExtractLane(0));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // 9..10: f32x4.relaxed_min / relaxed_max
        for op in [Instruction::F32x4RelaxedMin, Instruction::F32x4RelaxedMax] {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::F32x4Splat);
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::F32x4Splat);
            f.instruction(&op);
            f.instruction(&Instruction::F32x4ExtractLane(0));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // 11..12: f64x2.relaxed_min / relaxed_max
        for op in [Instruction::F64x2RelaxedMin, Instruction::F64x2RelaxedMax] {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::F64x2Splat);
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::F64x2Splat);
            f.instruction(&op);
            f.instruction(&Instruction::F64x2ExtractLane(0));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // 13: i8x16.relaxed_laneselect(a, b, cmp_mask)
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64x2Splat);
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64x2Splat);
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::I64x2Splat);
            f.instruction(&Instruction::I8x16RelaxedLaneselect);
            f.instruction(&Instruction::I64x2ExtractLane(0));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }

        let mut m = EncModule::new();
        m.section(&types);
        m.section(&funcs);
        m.section(&exports);
        m.section(&codes);
        let wasm = m.finish();

        // Validate against full Wasm3 feature set (`wasm-tools validate --features all`).
        Validator::new_with_features(WasmFeatures::all())
            .validate_all(&wasm)
            .expect("Wasm3 wide-mul + relaxed-SIMD probe must validate");

        let engine = build_engine(CompilerKind::Cranelift, default_cranelift_tuning(false)).unwrap();
        let cwasm = engine.precompile_module(&wasm).unwrap();
        let module = wasmtime::Module::new(&engine, &wasm).unwrap();
        let mut store = wasmtime::Store::new(&engine, ());
        let inst = wasmtime::Instance::new(&mut store, &module, &[]).unwrap();

        let umulh = inst.get_typed_func::<(i64, i64), i64>(&mut store, "umulh").unwrap();
        let smulh = inst.get_typed_func::<(i64, i64), i64>(&mut store, "smulh").unwrap();
        let pair = inst
            .get_typed_func::<(i64, i64), (i64, i64)>(&mut store, "mul_umulh_pair")
            .unwrap();
        assert_eq!(umulh.call(&mut store, (-1, -1)).unwrap() as u64, u64::MAX - 1);
        assert_eq!(
            smulh.call(&mut store, (i64::MIN, i64::MIN)).unwrap(),
            1i64 << 62
        );
        let (lo, hi) = pair.call(&mut store, (-1, -1)).unwrap();
        assert_eq!((lo as u64, hi as u64), (1, u64::MAX - 1));

        let rmin32 = inst.get_typed_func::<(f32, f32), f32>(&mut store, "rmin_f32").unwrap();
        let rmax32 = inst.get_typed_func::<(f32, f32), f32>(&mut store, "rmax_f32").unwrap();
        assert_eq!(rmin32.call(&mut store, (3.5, -2.0)).unwrap(), -2.0);
        assert_eq!(rmax32.call(&mut store, (3.5, -2.0)).unwrap(), 3.5);

        let rswiz = inst.get_typed_func::<(i64, i64), i64>(&mut store, "rswizzle").unwrap();
        assert_eq!(
            rswiz
                .call(&mut store, (0x0706_0504_0302_0100, 0x0001_0203_0405_0607))
                .unwrap(),
            0x0001_0203_0405_0607
        );

        #[cfg(target_arch = "aarch64")]
        {
            let has_insn = |fn_idx: usize, mask: u32, pat: u32| -> bool {
                let sym = format!("wasm[0]::function[{fn_idx}]");
                let code = extract_cwasm_func_code(&cwasm, &sym)
                    .unwrap_or_else(|| panic!("missing {sym} in .cwasm"));
                code.chunks_exact(4).any(|ch| {
                    let insn = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    (insn & mask) == pat
                })
            };
            // `umulh`: 1001_1011_110x_xxxx_0111_11xx_xxxx_xxxx
            assert!(has_insn(0, 0xFFE0_FC00, 0x9BC0_7C00), "umulh must emit native aarch64 UMULH");
            // `smulh`: 1001_1011_010x_xxxx_0111_11xx_xxxx_xxxx
            assert!(has_insn(1, 0xFFE0_FC00, 0x9B40_7C00), "smulh must emit native aarch64 SMULH");
            // `mul_umulh_pair`: emits both `mul` (madd Rd, Rn, Rm, XZR) and `umulh`
            assert!(has_insn(2, 0xFFE0_FC00, 0x9B00_7C00), "mul_umulh_pair must emit native MUL");
            assert!(has_insn(2, 0xFFE0_FC00, 0x9BC0_7C00), "mul_umulh_pair must emit native UMULH");
            // `fmla` (4S/2D): 3-same (0x4e20_cc00/0x4e60_cc00) OR by-element (0x4f80_1000/0x4fc0_1000)
            let is_fmla = |fn_idx: usize| -> bool {
                has_insn(fn_idx, 0xFF80_FC00, 0x4E20_CC00)
                    || has_insn(fn_idx, 0xFF80_F400, 0x4F80_1000)
            };
            // `fmls` (4S/2D): 3-same (0x4ea0_cc00/0x4ee0_cc00) OR by-element (0x4f80_5000/0x4fc0_5000)
            let is_fmls = |fn_idx: usize| -> bool {
                has_insn(fn_idx, 0xFF80_FC00, 0x4EA0_CC00)
                    || has_insn(fn_idx, 0xFF80_F400, 0x4F80_5000)
            };
            assert!(is_fmla(3), "f32x4.relaxed_madd must emit native FMLA");
            assert!(is_fmla(5), "f64x2.relaxed_madd must emit native FMLA");
            assert!(is_fmls(4), "f32x4.relaxed_nmadd must emit native FMLS");
            assert!(is_fmls(6), "f64x2.relaxed_nmadd must emit native FMLS");
            // `tbl` (1-reg): 0100_1110_000x_xxxx_0000_00xx_xxxx_xxxx
            assert!(has_insn(8, 0xFFE0_FC00, 0x4E00_0000), "i8x16.relaxed_swizzle must emit native TBL");
            // `fmin` / `fmax` (4S/2D): bit 22 = sz (0=S, 1=D), bit 23 = 1 (FMIN) / 0 (FMAX), bit 21 = 1
            assert!(has_insn(9, 0xFFB0_FC00, 0x4EA0_F400), "f32x4.relaxed_min must emit native FMIN");
            assert!(has_insn(10, 0xFFB0_FC00, 0x4E20_F400), "f32x4.relaxed_max must emit native FMAX");
            assert!(has_insn(11, 0xFFB0_FC00, 0x4EA0_F400), "f64x2.relaxed_min must emit native FMIN");
            assert!(has_insn(12, 0xFFB0_FC00, 0x4E20_F400), "f64x2.relaxed_max must emit native FMAX");
            // `bsl`/`bit`/`bif`: 0110_1110_xx1x_xxxx_0001_11xx_xxxx_xxxx
            assert!(has_insn(13, 0xFF20_FC00, 0x6E20_1C00), "i8x16.relaxed_laneselect must emit native BSL/BIT/BIF");
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                // `sdot` (4S): 0100_1110_100x_xxxx_1001_01xx_xxxx_xxxx
                assert!(has_insn(7, 0xFFE0_FC00, 0x4E80_9400), "relaxed_dot must emit native SDOT");
            }
        }
    }

    #[test]
    fn mem1_base_pointer_cached_across_calls_with_memory_may_move_false() {
        // Build a multi-memory module with:
        //   - import env.memory (mem0, min=16, max=4096)
        //   - import env.guest_va (mem1, fixed 4 GiB min=max=65536)
        //   - import env.barrier: () -> () (opaque call that could grow memory if memory_may_move=true)
        //   - export load_call_load(a: i32, b: i32) -> i64:
        //       mem1.load(a) + (call barrier) + mem1.load(b)
        let mut types = TypeSection::new();
        types.ty().function([], []); // type 0: barrier
        types
            .ty()
            .function([ValType::I32, ValType::I32], [ValType::I64]); // type 1: load_call_load

        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(EncMemoryType {
                minimum: 16,
                maximum: Some(4096),
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "guest_va",
            EntityType::Memory(EncMemoryType {
                minimum: 65_536,
                maximum: Some(65_536),
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        imports.import("env", "barrier", EntityType::Function(0));

        let mut funcs = FunctionSection::new();
        funcs.function(1); // 1: load_call_load_mem1
        funcs.function(1); // 2: load_call_load_mem0

        let mut exports = ExportSection::new();
        exports.export("load_call_load_mem1", ExportKind::Func, 1);
        exports.export("load_call_load_mem0", ExportKind::Func, 2);

        let mut codes = CodeSection::new();
        // func 1: load_call_load_mem1 (memory 1, fixed 4 GiB)
        {
            let mut f = Function::new([(1, ValType::I64)]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Load(mem1_arg(0)));
            f.instruction(&Instruction::LocalSet(2));
            f.instruction(&Instruction::Call(0));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64Load(mem1_arg(0)));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        // func 2: load_call_load_mem0 (memory 0, growable min=16 max=4096)
        {
            let mem0_arg = MemArg {
                offset: 0,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            };
            let mut f = Function::new([(1, ValType::I64)]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Load(mem0_arg));
            f.instruction(&Instruction::LocalSet(2));
            f.instruction(&Instruction::Call(0));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64Load(mem0_arg));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::End);
            codes.function(&f);
        }

        let mut m = EncModule::new();
        m.section(&types);
        m.section(&imports);
        m.section(&funcs);
        m.section(&exports);
        m.section(&codes);
        let wasm = m.finish();

        // 1. Our production Cranelift engine (`memory_may_move(false)`):
        let engine_fixed =
            build_engine(CompilerKind::Cranelift, default_cranelift_tuning(false)).unwrap();
        let cwasm_fixed = engine_fixed.precompile_module(&wasm).unwrap();

        // 2. Control engine with `memory_may_move(true)` + `memory_reservation(0)` (dynamic
        //    movable memory positive control: Cranelift MUST reload memory base after every call).
        let mut cfg_movable = Config::new();
        cfg_movable.strategy(Strategy::Cranelift);
        cfg_movable.wasm_multi_memory(true);
        cfg_movable.cranelift_opt_level(OptLevel::Speed);
        #[cfg(target_pointer_width = "64")]
        {
            cfg_movable.signals_based_traps(true);
            cfg_movable.memory_reservation(0);
            cfg_movable.memory_guard_size(MEM1_POST_GUARD_BYTES);
            cfg_movable.memory_may_move(true);
        }
        let engine_movable = Engine::new(&cfg_movable).unwrap();
        let cwasm_movable = engine_movable.precompile_module(&wasm).unwrap();

        #[cfg(target_arch = "aarch64")]
        {
            if std::env::var_os("KWEMU_DUMP_OBJDUMP").is_some() {
                for (label, bytes) in [("fixed", &cwasm_fixed), ("movable", &cwasm_movable)] {
                    let tmp = std::env::temp_dir().join(format!("kwemu_maymove_{label}.cwasm"));
                    std::fs::write(&tmp, bytes).unwrap();
                    if let Ok(out) = Command::new("objdump")
                        .args(["-d", tmp.to_str().unwrap()])
                        .output()
                    {
                        eprintln!(
                            "=== objdump -d ({label}) ===\n{}",
                            String::from_utf8_lossy(&out.stdout)
                        );
                    }
                    let _ = std::fs::remove_file(&tmp);
                }
            }

            let code_m1_fixed = extract_cwasm_func_code(&cwasm_fixed, "wasm[0]::function[1]")
                .expect("missing function[1] in fixed .cwasm");
            let code_m0_fixed = extract_cwasm_func_code(&cwasm_fixed, "wasm[0]::function[2]")
                .expect("missing function[2] in fixed .cwasm");
            let code_m0_movable = extract_cwasm_func_code(&cwasm_movable, "wasm[0]::function[2]")
                .expect("missing function[2] in movable .cwasm");

            // Count 64-bit unsigned-offset loads (`LDR Xt, [Xn, #uimm]`: `1111_1001_01xx_...`)
            // AFTER the call (`BLR` or `BL`) excluding stack restores (`Rn == 31/sp`, `Rn == 29/fp`).
            // Also note: the second guest `i64.load` uses `LDR Xt, [base, idx, uxtw]` (register-offset
            // encoding `1111_1000_011x`), NOT unsigned-offset, so any post-call non-stack `LDR Xt, [Xn, #uimm]`
            // is a `vmctx` base/length reload!
            let count_post_call_vmctx_reloads = |code: &[u8]| -> usize {
                let mut seen_call = false;
                let mut loads = 0usize;
                for ch in code.chunks_exact(4) {
                    let insn = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    if (insn & 0xFC00_0000) == 0x9400_0000
                        || (insn & 0xFFFF_FC1F) == 0xD63F_0000
                    {
                        seen_call = true;
                        continue;
                    }
                    if !seen_call {
                        continue;
                    }
                    if (insn & 0xFFC0_0000) == 0xF940_0000 {
                        let rn = (insn >> 5) & 31;
                        if rn != 31 && rn != 29 {
                            loads += 1;
                        }
                    }
                }
                loads
            };

            // Fixed 4 GiB `memory 1`: 0 post-call vmctx base reloads (cached in callee-saved reg!).
            assert_eq!(
                count_post_call_vmctx_reloads(code_m1_fixed),
                0,
                "memory_may_move(false) must emit 0 post-call vmctx base reloads for memory 1"
            );
            // Growable `memory 0`: `memory_may_move(false)` ALSO eliminates vmctx base reload
            // across calls compared to `memory_may_move(true)` (positive control)!
            let m0_fixed_reloads = count_post_call_vmctx_reloads(code_m0_fixed);
            let m0_movable_reloads = count_post_call_vmctx_reloads(code_m0_movable);
            assert!(
                m0_fixed_reloads < m0_movable_reloads,
                "memory_may_move(false) must cache memory 0 base across calls (fixed={m0_fixed_reloads}, movable={m0_movable_reloads})"
            );
        }

        // Verify Winch engine still initializes cleanly alongside Cranelift knobs.
        let _winch = build_engine(CompilerKind::Winch, default_cranelift_tuning(false)).unwrap();
    }

    #[test]
    fn wasm_function_references_and_exceptions_enabled_on_cranelift() {
        use wasm_encoder::{ConstExpr, HeapType, RefType, TableSection, TableType};

        // Module using non-null typed table `(table 2 2 (ref 0) (ref.func 0))` + `table.get` + `return_call_ref 0`
        let mut types = TypeSection::new();
        types.ty().function([ValType::I64], [ValType::I64]); // type 0

        let mut funcs = FunctionSection::new();
        funcs.function(0); // 0: add10
        funcs.function(0); // 1: dispatch(x) -> return_call_ref table[0](x)

        let mut tables = TableSection::new();
        tables.table_with_init(
            TableType {
                element_type: RefType {
                    nullable: false,
                    heap_type: HeapType::Concrete(0),
                },
                minimum: 2,
                maximum: Some(2),
                table64: false,
                shared: false,
            },
            &ConstExpr::ref_func(0),
        );

        let mut exports = ExportSection::new();
        exports.export("dispatch", ExportKind::Func, 1);

        let mut codes = CodeSection::new();
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Const(10));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::End);
            codes.function(&f);
        }
        {
            let mut f = Function::new([]);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::TableGet(0));
            f.instruction(&Instruction::ReturnCallRef(0));
            f.instruction(&Instruction::End);
            codes.function(&f);
        }

        let mut m = EncModule::new();
        m.section(&types);
        m.section(&funcs);
        m.section(&tables);
        m.section(&exports);
        m.section(&codes);
        let wasm = m.finish();

        let engine = build_engine(CompilerKind::Cranelift, default_cranelift_tuning(false)).unwrap();
        let module = wasmtime::Module::new(&engine, &wasm).unwrap();
        let mut store = wasmtime::Store::new(&engine, ());
        let inst = wasmtime::Instance::new(&mut store, &module, &[]).unwrap();
        let f = inst
            .get_typed_func::<i64, i64>(&mut store, "dispatch")
            .unwrap();
        assert_eq!(f.call(&mut store, 32).unwrap(), 42);
    }
}
