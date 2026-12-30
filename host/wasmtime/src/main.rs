// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! `kwemu-wasmtime`: Wasmtime FastJIT (Winch), JIT (Cranelift), and AOT
//! (`.cwasm`) host runner for kwemu.

mod bg_aot;
mod caps;
mod engine;
mod hw_mmu;
mod jit_host;
mod runner;
mod super_aot;

use bg_aot::BgQos;
use caps::{ProbedCaps, cap_names};
use clap::{Args, Parser, Subcommand};
use engine::{
    AotProfileArg, BackendKind, CompilerKind, EngineTuning, InliningArg, OptLevelArg, RegallocArg,
    atomic_write, build_engine, effective_compiler, engine_fingerprint,
};
use runner::{JitModePreset, RunOptions, run_guest, run_unit};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;
use wasmtime::error::Context;
use wasmtime::{Result, bail};

#[derive(Parser, Debug)]
#[command(
    name = "kwemu-wasmtime",
    version,
    about = "Wasmtime FastJIT (Winch), JIT (Cranelift), and AOT (.cwasm) host runner for kwemu"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run an AArch64 guest ELF under kwemu-harness*.wasm
    Run(RunArgs),
    /// Run a kwemu Wasm unit-test module (e.g. a64-unit-jit.wasm)
    Unit(UnitArgs),
    /// Probe Wasmtime backend capabilities on this host
    Probe(ProbeArgs),
    /// Precompile a .wasm module to a .cwasm AOT artifact
    Precompile(PrecompileArgs),
    /// Link a directory of relocatable JIT .wasm modules into 1 unified Super-Module (.wasm + .cwasm + manifest)
    SuperLink(SuperLinkArgs),
}

#[derive(Args, Debug)]
struct CommonJitArgs {
    /// Wasmtime execution backend
    #[arg(long, value_enum, default_value_t = BackendKind::Cranelift)]
    backend: BackendKind,

    /// Compiler used by `--backend aot` for precompilation and cache misses
    #[arg(long, value_enum, default_value_t = CompilerKind::Cranelift)]
    aot_compiler: CompilerKind,

    /// Capability profile for `--backend aot` (`winch-compat` reuses `.cwasm` files built by `--winch-to-aot`)
    #[arg(long, value_enum, default_value_t = AotProfileArg::Full)]
    aot_profile: AotProfileArg,

    /// Cranelift optimization level
    #[arg(long, value_enum, default_value_t = OptLevelArg::Speed)]
    opt_level: OptLevelArg,

    /// Cranelift register allocator algorithm
    #[arg(long, value_enum, default_value_t = RegallocArg::Backtracking)]
    regalloc: RegallocArg,

    /// Cranelift Wasm function inlining mode
    #[arg(long, value_enum, default_value_t = InliningArg::No)]
    inlining: InliningArg,

    /// Enable native unwind info and Wasm backtraces (off by default to avoid per-module registration overhead)
    #[arg(long)]
    unwind_info: bool,

    /// Disable Wasmtime native-PC-to-wasm-PC address map tables (`generate_address_map=false`)
    #[arg(long)]
    no_address_map: bool,

    /// Keep Wasmtime address map tables enabled
    #[arg(long)]
    address_map: bool,

    /// Keep Wasmtime lazy table initialization (`table_lazy_init=true`; eager by default on Cranelift/AOT)
    #[arg(long)]
    table_lazy_init: bool,

    /// Disable guard region before linear memory (`guard_before_linear_memory=false`)
    #[arg(long)]
    no_guard_before: bool,

    /// Disable copy-on-write memory initialization (`memory_init_cow=false`)
    #[arg(long)]
    no_cow: bool,

    /// Disable Cranelift alias analysis (`enable_alias_analysis=false`)
    #[arg(long)]
    no_alias_analysis: bool,

    /// Disable Cranelift LICM (`enable_licm=false`)
    #[arg(long)]
    no_licm: bool,

    /// Minimum Cranelift function alignment log2 (`log2_min_function_alignment`, 0=default)
    #[arg(long, default_value_t = 0)]
    func_align: u8,

    /// Keep Cranelift heap/table Spectre mitigations enabled (off by default for throughput)
    #[arg(long)]
    spectre: bool,

    /// Disable aarch64 return-address pointer authentication (`sign_return_address=false`)
    #[arg(long)]
    no_pauth: bool,

    /// Use Wasmtime's PoolingAllocationConfig for module instances
    #[arg(long)]
    pooling: bool,

    /// Serialize AOT .cwasm cache misses synchronously instead of on a background thread
    #[arg(long)]
    sync_serialize: bool,

    /// Number of background worker threads for `--winch-to-aot` and `--aot-wasm-opt` (default: clamp(cpus-2, 1..=4))
    #[arg(long)]
    bg_threads: Option<usize>,

    /// Override parallel rayon thread count for harness precompilation in `--winch-to-aot` (default: clamp(cpus-2, 2..=3))
    #[arg(long)]
    harness_threads: Option<usize>,

    /// macOS QoS class for background guest-module AOT threads (`background` keeps them on E-cores)
    #[arg(long, value_enum, default_value_t = BgQos::Background)]
    bg_qos: BgQos,

    /// macOS QoS class for background harness precompile rayon pool (`utility` finishes ~150ms)
    #[arg(long, value_enum, default_value_t = BgQos::Utility)]
    harness_qos: BgQos,

    /// Background super-optimizer: run `wasm-opt -O3` on JIT modules before Cranelift AOT caching
    #[arg(long)]
    aot_wasm_opt: bool,

    /// Optimization flag passed to `wasm-opt` when `--aot-wasm-opt` is set
    #[arg(long, default_value = "-O3")]
    aot_wasm_opt_level: String,

    /// Winch->AOT background precompilation: execute fast on Winch while compiling Cranelift `.cwasm` in parallel to `<dir>`
    #[arg(long)]
    winch_to_aot: Option<PathBuf>,

    /// Read cached `.cwasm` via `fs::read` + `Module::deserialize` instead of zero-copy `Module::deserialize_file` (`mmap`)
    #[arg(long)]
    no_mmap_cache: bool,

    /// Disable parallel background `.cwasm` prefetching on warm AOT runs
    #[arg(long)]
    no_prefetch: bool,

    /// Return adaptive costShift=2 from kw_host_jit_compile when compiles are slow (>180 us/KiB)
    #[arg(long)]
    adaptive_cost: bool,

    /// Lower memory64/table64 harness to memory32/table32 via wasm-opt
    #[arg(long)]
    mem32: bool,

    /// Force 64-bit memory64/table64 (overrides any mem32 default)
    #[arg(long, alias = "mem64")]
    no_mem32: bool,

    /// Enable safe hardware MMU (`CAP_HW_MMU`, 4 GiB `env.guest_va` aperture; default ON for `run` with `mem32`)
    #[arg(long)]
    hw_mmu: bool,

    /// Disable safe hardware MMU (force software D-TLB fallback)
    #[arg(long)]
    no_hw_mmu: bool,

    /// Speculative zero-`hw_perm` fast-path with host `Trap::MemoryOutOfBounds` catch & resume (opt-in; also `KWEMU_SPEC_ZERO_HWPERM=1`)
    #[arg(long)]
    spec_zero_hwperm: bool,

    /// Drop software `l_jl` instruction counting in compiled loops (`CAP_NO_BUDGET`)
    #[arg(long)]
    no_budget: bool,

    /// Enable relaxed IEEE-754 fast-FP mode (`CAP_FAST_FP`, opt-in; default is ARMv8 bit-exact)
    #[arg(long)]
    fast_fp: bool,

    /// Enable Phase 2 direct `KWIR` v1 SSA IR -> Cranelift native JIT (bypasses Wasm stackification & FuncTranslator)
    #[arg(long)]
    ir_wire: bool,

    /// Enable immutable RO `.text` zero-SMC sealing (`CAP_RO_ZERO_SMC`; default ON when `--hw-mmu` is active)
    #[arg(long)]
    ro_zero_smc: bool,

    /// Disable RO `.text` zero-SMC sealing
    #[arg(long)]
    no_ro_zero_smc: bool,

    /// Fast-profile preset: enables `--no-budget --fast-fp --ro-zero-smc`
    #[arg(long)]
    fast_profile: bool,

    /// Optional hard wall-clock sandbox timeout in ms via Wasmtime `epoch_interruption` (0 = disabled)
    #[arg(long, default_value_t = 0)]
    epoch_timeout_ms: u64,

    /// Explicit path to wasm-opt binary (for --mem32)
    #[arg(long)]
    wasm_opt: Option<PathBuf>,

    /// Directory for AOT .cwasm cache (enables cap_relocatable automatically)
    #[arg(long)]
    aot_cache: Option<PathBuf>,

    /// Preset JIT mode
    #[arg(long, value_enum)]
    jit_mode: Option<JitModePreset>,

    /// Disable kwemu JIT tier (kw_host_jit_caps returns 0)
    #[arg(long)]
    jit_off: bool,

    /// Compile every block on first entry (cap_eager)
    #[arg(long)]
    eager: bool,

    /// Use JIT region format v2 (cap_v2)
    #[arg(long)]
    v2: bool,

    /// Disable JIT region format v2
    #[arg(long)]
    no_v2: bool,

    /// Enable inter-module chaining (cap_chain)
    #[arg(long)]
    chain: bool,

    /// Disable inter-module chaining
    #[arg(long)]
    no_chain: bool,

    /// Emit CPU-address-independent relocatable Wasm modules (cap_relocatable)
    #[arg(long)]
    relocatable: bool,

    /// Enable FastJIT tuning (cap_fast_jit; on by default for winch)
    #[arg(long)]
    fast_jit: bool,

    /// Disable FastJIT tuning even on winch
    #[arg(long)]
    no_fast_jit: bool,

    /// Disable SIMD v128 emission (clears cap_simd and cap_fma)
    #[arg(long)]
    no_simd: bool,

    /// Disable fused FMA emission (clears cap_fma)
    #[arg(long)]
    no_fma: bool,

    /// Disable hardware SDOT relaxed-dot emission (clears cap_sdot)
    #[arg(long)]
    no_sdot: bool,

    /// Disable tail calls (clears cap_tail)
    #[arg(long)]
    no_tail: bool,

    /// Disable wide multiply (clears cap_wide_mul)
    #[arg(long)]
    no_wide_mul: bool,

    /// Skip metadata.code.branch_hint section (sets cap_no_branch_hint)
    #[arg(long)]
    no_branch_hint: bool,

    /// Force branch hint emission even on winch
    #[arg(long)]
    branch_hint: bool,

    /// Dump every JIT-emitted .wasm module into this directory as NNNN.wasm
    #[arg(long)]
    dump_jit: Option<PathBuf>,

    /// Enable Super-Module AOT linking, caching, and single-instance loading (compatible with --hw-mmu and --no-hw-mmu)
    #[arg(long)]
    super_aot: bool,

    /// Load a pre-linked Super-Module directory (`super.cwasm` + `super.manifest.json` from `super-link`)
    #[arg(long)]
    super_aot_dir: Option<PathBuf>,

    /// Disable Tarjan SCC + Pettis-Hansen PGO layout when building a Super-Module
    #[arg(long)]
    super_aot_no_pgo: bool,

    /// Disable direct `return_call` rewiring when building a Super-Module
    #[arg(long)]
    super_aot_no_direct: bool,

    /// Maximum direct `return_call` guards per `chainOut` site in a Super-Module
    #[arg(long, default_value_t = 4)]
    super_aot_max_targets: usize,

    /// Disable Register-Passing ABI promotion in Super-Modules (equivalent to --super-aot-k 0)
    #[arg(long)]
    no_super_reg_abi: bool,

    /// Number of hot AArch64 GPRs promoted to Wasm register parameters in Super-Modules (`0..=8` or `auto` for adaptive profitability-gated K; overrides `KWEMU_SUPER_AOT_K`)
    #[arg(long, alias = "super-aot-k", value_name = "0..8|auto")]
    super_reg_k: Option<String>,

    /// Enable 2-pass exact runtime counter PGO harvesting and automatic Super-Module recompilation (also enabled via `KWEMU_SUPER_AOT_PGO=1`)
    #[arg(long)]
    super_aot_pgo_recompile: bool,

    /// Explicit JSON PGO profile path (`SuperPgoProfile`) to feed into Super-Module linking
    #[arg(long)]
    super_aot_pgo_profile: Option<PathBuf>,

    /// Emit a single JSON object to stdout (suppresses guest output on stdout)
    #[arg(long)]
    json: bool,

    /// Write JSON report to a file
    #[arg(long)]
    json_out: Option<PathBuf>,

    /// Suppress guest stdout/stderr on host console
    #[arg(long)]
    quiet_guest: bool,
}

#[derive(Args, Debug)]
struct RunArgs {
    #[command(flatten)]
    common: CommonJitArgs,

    /// Path to kwemu-harness*.wasm (or precompiled .cwasm). Defaults to zig-out/bin/kwemu-harness-jit.wasm
    #[arg(long)]
    wasm: Option<PathBuf>,

    /// Guest AArch64 ELF binary followed by optional guest arguments
    #[arg(required = true, trailing_var_arg = true)]
    guest_and_args: Vec<String>,
}

#[derive(Args, Debug)]
struct UnitArgs {
    #[command(flatten)]
    common: CommonJitArgs,

    /// Disable strict slot bookkeeping assertions
    #[arg(long)]
    no_strict: bool,

    /// Path to unit-test Wasm module (e.g. a64-unit-jit.wasm)
    #[arg(required = true)]
    unit_wasm: PathBuf,
}

#[derive(Args, Debug)]
struct ProbeArgs {
    /// Wasmtime execution backend to probe
    #[arg(long, value_enum, default_value_t = BackendKind::Cranelift)]
    backend: BackendKind,

    /// Compiler used when probing `--backend aot`
    #[arg(long, value_enum, default_value_t = CompilerKind::Cranelift)]
    aot_compiler: CompilerKind,

    /// Cranelift optimization level
    #[arg(long, value_enum, default_value_t = OptLevelArg::Speed)]
    opt_level: OptLevelArg,

    /// Print JSON output
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct PrecompileArgs {
    /// Compiler backend for precompilation
    #[arg(long, value_enum, default_value_t = CompilerKind::Cranelift)]
    backend: CompilerKind,

    /// Cranelift optimization level
    #[arg(long, value_enum, default_value_t = OptLevelArg::Speed)]
    opt_level: OptLevelArg,

    /// Disable Cranelift branch hinting during precompilation
    #[arg(long)]
    no_branch_hint: bool,

    /// Input .wasm file
    #[arg(long)]
    wasm: PathBuf,

    /// Output .cwasm file
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args, Debug)]
struct SuperLinkArgs {
    /// Directory containing dumped relocatable JIT `.wasm` modules
    #[arg(long)]
    in_dir: PathBuf,

    /// Output directory for `super.wasm`, `super.cwasm`, and `super.manifest.json`
    #[arg(long)]
    out_dir: PathBuf,

    /// Base filename prefix for output artifacts (default: `super`)
    #[arg(long, default_value = "super")]
    name: String,

    /// Compiler backend for `.cwasm` precompilation
    #[arg(long, value_enum, default_value_t = CompilerKind::Cranelift)]
    backend: CompilerKind,

    /// Cranelift optimization level
    #[arg(long, value_enum, default_value_t = OptLevelArg::Speed)]
    opt_level: OptLevelArg,

    /// Cranelift register allocator algorithm
    #[arg(long, value_enum, default_value_t = RegallocArg::Backtracking)]
    regalloc: RegallocArg,

    /// Cranelift Wasm function inlining mode
    #[arg(long, value_enum, default_value_t = InliningArg::No)]
    inlining: InliningArg,

    /// Disable Cranelift branch hinting during precompilation
    #[arg(long)]
    no_branch_hint: bool,

    /// Disable Tarjan SCC + Pettis-Hansen PGO module ordering
    #[arg(long)]
    no_pgo: bool,

    /// Disable direct `return_call` rewiring
    #[arg(long)]
    no_direct_calls: bool,

    /// Maximum direct `return_call` guards per `chainOut` site
    #[arg(long, default_value_t = 4)]
    max_direct_targets: usize,

    /// Disable Register-Passing ABI promotion in Super-Modules (equivalent to --super-aot-k 0)
    #[arg(long)]
    no_super_reg_abi: bool,

    /// Number of hot AArch64 GPRs promoted to Wasm register parameters in Super-Modules (`0..=8` or `auto` for adaptive profitability-gated K; overrides `KWEMU_SUPER_AOT_K`)
    #[arg(long, alias = "super-aot-k", value_name = "0..8|auto")]
    super_reg_k: Option<String>,

    /// Optional JSON PGO profile (`SuperPgoProfile`) to guide layout, target ordering, Reg-ABI, and branch hints
    #[arg(long)]
    pgo_profile: Option<PathBuf>,

    /// Recorded capability mask stored in the manifest (0 = wildcard for `--super-aot-dir`)
    #[arg(long, default_value_t = 0)]
    caps: u32,

    /// Skip `.cwasm` compilation (emit only `.wasm` + `.manifest.json`)
    #[arg(long)]
    wasm_only: bool,

    /// Emit JSON summary report to stdout
    #[arg(long)]
    json: bool,
}

#[derive(Serialize)]
struct ProbeReport {
    tool: &'static str,
    tool_version: &'static str,
    wasmtime_version: &'static str,
    arch: &'static str,
    os: &'static str,
    backend: String,
    compiler: String,
    opt_level: String,
    engine_fingerprint: String,
    default_mem32: bool,
    hw_mmu_granularity: u32,
    default_caps: u32,
    default_cap_names: Vec<&'static str>,
    probes: ProbedCaps,
}

fn default_harness_wasm(jit_off: bool) -> Result<PathBuf> {
    let preferred = if jit_off {
        "zig-out/bin/kwemu-harness.wasm"
    } else {
        "zig-out/bin/kwemu-harness-jit.wasm"
    };
    let fallback = "zig-out/bin/kwemu-harness-jit.wasm";

    // Search relative to cwd and relative to executable (e.g. host/wasmtime/target/release/kwemu-wasmtime).
    let mut bases = vec![std::env::current_dir()?];
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(p) = cur {
                bases.push(p.to_path_buf());
                cur = p.parent();
            }
        }
    }

    for base in &bases {
        let p = base.join(preferred);
        if p.exists() {
            return Ok(p);
        }
    }
    for base in &bases {
        let p = base.join(fallback);
        if p.exists() {
            return Ok(p);
        }
    }
    bail!("could not locate {preferred}; pass --wasm <path/to/kwemu-harness-jit.wasm>")
}

fn write_json_out<T: Serialize>(value: &T, json_stdout: bool, json_out: Option<&Path>) -> Result<()> {
    let text = serde_json::to_string(value)?;
    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, format!("{text}\n"))?;
    }
    if json_stdout {
        println!("{text}");
    }
    Ok(())
}

fn common_to_run_options(
    c: &CommonJitArgs,
    wasm_path: PathBuf,
    is_unit: bool,
    strict: bool,
) -> RunOptions {
    let compiler = effective_compiler(c.backend, c.aot_compiler);
    let is_cranelift = compiler == CompilerKind::Cranelift;
    // Phase 2 empirically proven defaults for `run` (all overridable via `--no-*`):
    // - `mem32`: Wasmtime 4GiB+guard virtual memory eliminates per-load/store bounds checks (+20-50%).
    // - `chain`: tail-call (Cranelift/AOT) or v1 loop (Winch) chaining cuts inter-module exits by 89-99.9%.
    // - `v2` (Cranelift/AOT): per-member functions slash regalloc2 compile time (-26% to -60%) & boost E2E MIPS.
    // For `unit` tests, keep mem64 + v1 defaults unless explicitly requested so strict unit assertions stay intact.
    let default_mem32 = !is_unit;
    let default_hw_mmu = !is_unit;
    let default_chain = !is_unit;
    let default_v2 = !is_unit && is_cranelift && c.aot_profile == AotProfileArg::Full;
    let default_bg_threads = std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).clamp(1, 4))
        .unwrap_or(4);

    RunOptions {
        backend: c.backend,
        aot_compiler: c.aot_compiler,
        aot_profile: c.aot_profile,
        opt_level: c.opt_level,
        regalloc: c.regalloc,
        inlining: c.inlining,
        unwind_info: c.unwind_info,
        address_map: (c.address_map || !c.no_address_map),
        // Eager table init eliminates per-call_indirect lazy-init mask + branch on Cranelift/AOT
        // (+2.5% AOT-warm & +2.8% Cranelift JIT geomean, -3.8% compile time). Winch always stays lazy.
        table_lazy_init: c.table_lazy_init,
        guard_before_memory: !c.no_guard_before,
        memory_init_cow: !c.no_cow,
        alias_analysis: !c.no_alias_analysis,
        licm: !c.no_licm,
        func_align_log2: c.func_align,
        spectre_mitigations: c.spectre,
        pauth: !c.no_pauth,
        pooling: c.pooling,
        bg_serialize: !c.sync_serialize,
        bg_threads: c.bg_threads.unwrap_or(default_bg_threads).max(1),
        harness_threads: c.harness_threads,
        bg_qos: c.bg_qos,
        harness_qos: c.harness_qos,
        aot_wasm_opt: c.aot_wasm_opt,
        aot_wasm_opt_level: c.aot_wasm_opt_level.clone(),
        winch_to_aot: c.winch_to_aot.clone(),
        mmap_cache: !c.no_mmap_cache,
        prefetch_cache: !c.no_prefetch,
        adaptive_cost: c.adaptive_cost,
        wasm_path,
        mem32: (c.mem32 || default_mem32) && !c.no_mem32,
        hw_mmu: (c.hw_mmu || default_hw_mmu) && !c.no_hw_mmu,
        spec_zero_hwperm: !is_unit
            && (c.spec_zero_hwperm || runner::spec_zero_hwperm_env_enabled()),
        no_budget: c.no_budget || c.fast_profile,
        fast_fp: c.fast_fp || c.fast_profile,
        ir_wire: c.ir_wire,
        ro_zero_smc: (c.ro_zero_smc || c.fast_profile) && !c.no_ro_zero_smc,
        no_ro_zero_smc: c.no_ro_zero_smc,
        epoch_timeout_ms: c.epoch_timeout_ms,
        wasm_opt: c.wasm_opt.clone(),
        aot_cache: c.aot_cache.clone(),
        jit_mode: c.jit_mode,
        jit_off: c.jit_off,
        eager: c.eager || is_unit,
        v2: (c.v2 || default_v2) && !c.no_v2,
        no_v2: c.no_v2,
        chain: (c.chain || default_chain) && !c.no_chain,
        no_chain: c.no_chain,
        relocatable: c.relocatable,
        fast_jit: c.fast_jit,
        no_fast_jit: c.no_fast_jit,
        no_simd: c.no_simd,
        no_fma: c.no_fma,
        no_sdot: c.no_sdot,
        no_tail: c.no_tail,
        no_wide_mul: c.no_wide_mul,
        no_branch_hint: c.no_branch_hint,
        branch_hint: c.branch_hint,
        dump_jit: c.dump_jit.clone(),
        super_aot: c.super_aot,
        super_aot_dir: c.super_aot_dir.clone(),
        super_aot_pgo: !c.super_aot_no_pgo,
        super_aot_direct_calls: !c.super_aot_no_direct,
        super_aot_max_targets: c.super_aot_max_targets,
        super_aot_pgo_recompile: c.super_aot_pgo_recompile,
        super_aot_pgo_profile: c.super_aot_pgo_profile.clone(),
        quiet_guest: c.quiet_guest || c.json,
        strict,
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Probe(args) => cmd_probe(args),
        Commands::Precompile(args) => cmd_precompile(args),
        Commands::SuperLink(args) => cmd_super_link(args),
        Commands::Run(args) => cmd_run(args),
        Commands::Unit(args) => cmd_unit(args),
    }
}

fn cmd_probe(args: ProbeArgs) -> Result<()> {
    let compiler = effective_compiler(args.backend, args.aot_compiler);
    let tuning = EngineTuning {
        opt_level: args.opt_level,
        regalloc: RegallocArg::Backtracking,
        inlining: InliningArg::No,
        enable_branch_hinting: compiler == CompilerKind::Cranelift,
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
    let engine = build_engine(compiler, tuning)?;
    let fp = engine_fingerprint(&engine, compiler, tuning, None);
    let is_winch = compiler == CompilerKind::Winch;
    let probes = ProbedCaps::probe(&engine, is_winch);
    let hw_mmu_granularity = hw_mmu::HwMmuController::new()
        .map(|c| c.granularity())
        .unwrap_or(0);
    let default_mem32 = !probes.memory64.supported || !probes.table64.supported;
    let default_caps = probes.base_caps(
        default_mem32,
        is_winch,
        args.backend == BackendKind::Aot,
        hw_mmu_granularity > 0,
    );
    let report = ProbeReport {
        tool: "kwemu-wasmtime",
        tool_version: env!("CARGO_PKG_VERSION"),
        wasmtime_version: env!("KWEMU_WASMTIME_DEP_VERSION"),
        arch: std::env::consts::ARCH,
        os: std::env::consts::OS,
        backend: args.backend.as_str().to_string(),
        compiler: compiler.as_str().to_string(),
        opt_level: args.opt_level.as_str().to_string(),
        engine_fingerprint: fp,
        default_mem32,
        hw_mmu_granularity,
        default_caps,
        default_cap_names: cap_names(default_caps),
        probes,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "kwemu-wasmtime {} (wasmtime {}, {}/{})",
            report.tool_version, report.wasmtime_version, report.arch, report.os
        );
        println!(
            "  backend={} compiler={} opt_level={} fingerprint={}",
            report.backend, report.compiler, report.opt_level, report.engine_fingerprint
        );
        println!(
            "  default_mem32={} default_caps={} [{}]",
            report.default_mem32,
            report.default_caps,
            report.default_cap_names.join(", ")
        );
        let fmt_probe = |name: &str, p: &caps::FeatureProbe| {
            if p.supported {
                println!("  {name:<22}: ok");
            } else {
                println!(
                    "  {name:<22}: NO ({})",
                    p.error.as_deref().unwrap_or("unsupported")
                );
            }
        };
        fmt_probe("memory64", &report.probes.memory64);
        fmt_probe("table64", &report.probes.table64);
        fmt_probe("multi_memory", &report.probes.multi_memory);
        println!("  {:<22}: {} bytes", "hw_mmu_granularity", report.hw_mmu_granularity);
        fmt_probe("simd (v128)", &report.probes.simd);
        fmt_probe("fma (relaxed_madd)", &report.probes.fma);
        fmt_probe("sdot (relaxed_dot)", &report.probes.sdot);
        fmt_probe("tail_call", &report.probes.tail);
        fmt_probe("wide_mul", &report.probes.wide_mul);
        fmt_probe("branch_hint_accepted", &report.probes.branch_hint_accepted);
        println!("  {:<22}: {}", "branch_hint_used", report.probes.branch_hint_used);
    }
    Ok(())
}

fn cmd_precompile(args: PrecompileArgs) -> Result<()> {
    let t0 = Instant::now();
    let engine = build_engine(
        args.backend,
        EngineTuning {
            opt_level: args.opt_level,
            regalloc: RegallocArg::Backtracking,
            inlining: InliningArg::No,
            enable_branch_hinting: args.backend == CompilerKind::Cranelift && !args.no_branch_hint,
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
        },
    )?;
    let wasm_bytes = std::fs::read(&args.wasm)
        .with_context(|| format!("failed to read {}", args.wasm.display()))?;
    let cwasm = engine
        .precompile_module(&wasm_bytes)
        .with_context(|| format!("precompile_module failed for {}", args.wasm.display()))?;
    atomic_write(&args.out, &cwasm)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "precompiled {} ({} bytes) -> {} ({} bytes) in {:.1} ms [backend={}, opt={}]",
        args.wasm.display(),
        wasm_bytes.len(),
        args.out.display(),
        cwasm.len(),
        ms,
        args.backend.as_str(),
        args.opt_level.as_str()
    );
    Ok(())
}

#[derive(Serialize)]
struct SuperLinkReport {
    in_dir: String,
    out_dir: String,
    super_wasm: String,
    super_cwasm: Option<String>,
    manifest: String,
    engine_fingerprint: String,
    compile_ms: f64,
    cwasm_bytes: usize,
    stats: super_aot::SuperLinkStats,
}

/// Resolve `(reg_abi_k, adaptive)` from `--no-super-reg-abi`, `--super-reg-k`/`--super-aot-k`,
/// or env `KWEMU_SUPER_AOT_K` (`0..=8` or `auto`/`adaptive`). Defaults to Adaptive (`8`, `true`).
fn resolve_super_reg_k(no_super_reg_abi: bool, cli_val: Option<&str>) -> Result<(usize, bool)> {
    if no_super_reg_abi {
        return Ok((0, false));
    }
    let raw_owned: Option<String> = match cli_val {
        Some(s) => Some(s.to_string()),
        None => std::env::var("KWEMU_SUPER_AOT_K").ok().filter(|s| !s.trim().is_empty()),
    };
    let Some(raw) = raw_owned else {
        return Ok((super_aot::MAX_SUPER_REG_ABI_K, true));
    };
    let s = raw.trim();
    if s.eq_ignore_ascii_case("auto") || s.eq_ignore_ascii_case("adaptive") {
        return Ok((super_aot::MAX_SUPER_REG_ABI_K, true));
    }
    let parsed: usize = s.parse().map_err(|_| {
        wasmtime::format_err!(
            "invalid --super-aot-k / KWEMU_SUPER_AOT_K value '{s}' (expected 0..={} or 'auto')",
            super_aot::MAX_SUPER_REG_ABI_K
        )
    })?;
    if parsed > super_aot::MAX_SUPER_REG_ABI_K {
        bail!(
            "invalid --super-aot-k / KWEMU_SUPER_AOT_K value {parsed} (must be in 0..={})",
            super_aot::MAX_SUPER_REG_ABI_K
        );
    }
    Ok((parsed, false))
}

fn cmd_super_link(args: SuperLinkArgs) -> Result<()> {
    let inputs = super_aot::load_wasm_dir(&args.in_dir)?;
    if inputs.is_empty() {
        bail!("no .wasm modules found in {}", args.in_dir.display());
    }

    let (reg_k, adaptive) = resolve_super_reg_k(args.no_super_reg_abi, args.super_reg_k.as_deref())?;
    let pgo_profile = if let Some(ref p) = args.pgo_profile {
        let text = std::fs::read_to_string(p)
            .with_context(|| format!("failed to read PGO profile {}", p.display()))?;
        let prof: super_aot::SuperPgoProfile = serde_json::from_str(&text)
            .with_context(|| format!("invalid PGO profile JSON {}", p.display()))?;
        Some(prof)
    } else {
        None
    };

    let link_opts = super_aot::SuperLinkOptions {
        max_direct_targets: args.max_direct_targets,
        pgo_layout: !args.no_pgo,
        direct_calls: !args.no_direct_calls,
        adaptive_reg_abi: adaptive,
        synthesize_branch_hints: !args.no_branch_hint,
        pgo_profile,
        instrument_pgo_counters: false,
    };
    let linked = super_aot::link_super_module_with_reg_abi(&inputs, &link_opts, reg_k)?;

    std::fs::create_dir_all(&args.out_dir)?;
    let wasm_path = args.out_dir.join(format!("{}.wasm", args.name));
    let cwasm_path = args.out_dir.join(format!("{}.cwasm", args.name));
    let manifest_path = args.out_dir.join(format!("{}.manifest.json", args.name));

    atomic_write(&wasm_path, &linked.super_wasm)?;

    let tuning = EngineTuning {
        opt_level: args.opt_level,
        regalloc: args.regalloc,
        inlining: args.inlining,
        enable_branch_hinting: args.backend == CompilerKind::Cranelift && !args.no_branch_hint,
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
    let engine = build_engine(args.backend, tuning)?;
    let fp = engine_fingerprint(&engine, args.backend, tuning, None);

    let (compile_ms, cwasm_bytes, cwasm_str) = if args.wasm_only {
        (0.0, 0usize, None)
    } else {
        let t_comp = Instant::now();
        let cwasm = engine
            .precompile_module(&linked.super_wasm)
            .context("precompile_module failed for linked super-module")?;
        let ms = t_comp.elapsed().as_secs_f64() * 1000.0;
        let len = cwasm.len();
        atomic_write(&cwasm_path, &cwasm)?;
        (ms, len, Some(cwasm_path.to_string_lossy().to_string()))
    };

    let manifest = super_aot::SuperAotManifest {
        version: super_aot::SUPER_MANIFEST_VERSION,
        caps: args.caps,
        is_mem32: linked.is_mem32,
        has_guest_va: linked.has_guest_va,
        has_table: linked.has_table,
        engine_fingerprint: fp.clone(),
        hashes: linked.ordered_hashes,
        pgo_instrumented: linked.pgo_instrumented,
        pgo_edge_map: linked.pgo_edge_map,
        pgo_module_map: linked.pgo_module_map,
        stats: linked.stats.clone(),
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    atomic_write(&manifest_path, &manifest_bytes)?;

    let report = SuperLinkReport {
        in_dir: args.in_dir.to_string_lossy().to_string(),
        out_dir: args.out_dir.to_string_lossy().to_string(),
        super_wasm: wasm_path.to_string_lossy().to_string(),
        super_cwasm: cwasm_str,
        manifest: manifest_path.to_string_lossy().to_string(),
        engine_fingerprint: fp,
        compile_ms,
        cwasm_bytes,
        stats: linked.stats,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let s = &report.stats;
        eprintln!(
            "super-link: {} -> {} merged mods ({} funcs, types {}->{}, hints {}->{}, sccs={} [{} cyclic], edges={}, rewritten={}, guards={})",
            s.input_modules,
            s.merged_modules,
            s.total_functions,
            s.types_raw,
            s.types_dedup,
            s.branch_hints_in,
            s.branch_hints_out,
            s.scc_count,
            s.multi_node_sccs,
            s.resolved_edges,
            s.rewritten_chain_sites,
            s.direct_call_guards,
        );
        eprintln!(
            "  layout: mean_span {:.0}->{:.0} B, <=64KiB {:.1}%->{:.1}%, adj {}->{}",
            s.naive_mean_span_bytes,
            s.pgo_mean_span_bytes,
            s.naive_within_64k_pct,
            s.pgo_within_64k_pct,
            s.naive_adjacent_edges,
            s.pgo_adjacent_edges,
        );
        if s.reg_abi_k > 0 {
            let names: Vec<String> = s
                .reg_abi_slots
                .iter()
                .map(|&r| if r == 31 { "sp".to_string() } else { format!("x{r}") })
                .collect();
            eprintln!(
                "  reg-abi: K={} [{}], pro_ld_elim={}, epi_st_elim={}, direct_rc={}, bl_calls={}, ind_tramps={}, call_refs={}",
                s.reg_abi_k,
                names.join(","),
                s.reg_abi_pro_loads_elim,
                s.reg_abi_epi_stores_elim,
                s.reg_abi_direct_calls_promoted,
                s.reg_abi_bl_calls_promoted,
                s.reg_abi_indirect_tramps,
                s.reg_abi_call_refs,
            );
        }
        eprintln!(
            "  artifacts: raw {:.1} KiB -> super.wasm {:.1} KiB (link {:.1} ms) -> super.cwasm {:.1} KiB (compile {:.1} ms)",
            s.raw_wasm_bytes as f64 / 1024.0,
            s.super_wasm_bytes as f64 / 1024.0,
            s.link_ms,
            report.cwasm_bytes as f64 / 1024.0,
            report.compile_ms,
        );
    }
    Ok(())
}

fn cmd_run(args: RunArgs) -> Result<()> {
    let (reg_k, adaptive) = resolve_super_reg_k(
        args.common.no_super_reg_abi,
        args.common.super_reg_k.as_deref(),
    )?;
    super_aot::set_reg_abi_k(reg_k);
    super_aot::set_reg_abi_adaptive(adaptive);
    let wasm_path = match args.common.wasm_or_default(args.wasm) {
        Ok(p) => p,
        Err(e) => return Err(e),
    };
    let opts = common_to_run_options(&args.common, wasm_path, false, false);
    let guest_elf = PathBuf::from(&args.guest_and_args[0]);
    let guest_args = &args.guest_and_args[1..];

    let report = run_guest(&opts, &guest_elf, guest_args)?;
    write_json_out(&report, args.common.json, args.common.json_out.as_deref())?;

    if !args.common.json {
        if !report.jit.errors.is_empty() {
            for e in &report.jit.errors {
                eprintln!("jit host error: {e}");
            }
            std::process::exit(1);
        }
        if report.exit_status != 0 {
            std::process::exit(report.exit_status);
        }
    }
    Ok(())
}

impl CommonJitArgs {
    fn wasm_or_default(&self, explicit: Option<PathBuf>) -> Result<PathBuf> {
        match explicit {
            Some(p) => Ok(p),
            None => default_harness_wasm(self.jit_off),
        }
    }
}

fn cmd_unit(args: UnitArgs) -> Result<()> {
    let (reg_k, adaptive) = resolve_super_reg_k(
        args.common.no_super_reg_abi,
        args.common.super_reg_k.as_deref(),
    )?;
    super_aot::set_reg_abi_k(reg_k);
    super_aot::set_reg_abi_adaptive(adaptive);
    let opts = common_to_run_options(
        &args.common,
        args.unit_wasm,
        true,
        !args.no_strict,
    );
    let report = run_unit(&opts)?;
    write_json_out(&report, args.common.json, args.common.json_out.as_deref())?;

    if !args.common.json {
        eprintln!(
            "unit ({}/{}, mem32={}, caps={}): {} passed, {} skipped, {} failed; jit: {} compiles, {} frees, {} failures, {} left installed, {:.1} ms compile ({:.0} KiB), {} branch hints",
            report.backend,
            report.opt_level,
            report.mem32,
            report.caps,
            report.passed,
            report.skipped,
            report.failed,
            report.jit.compiles,
            report.jit.frees,
            report.jit.failures,
            report.jit.installed_end,
            report.timing_ns.jit_compile_ns as f64 / 1e6,
            report.jit.bytes as f64 / 1024.0,
            report.branch_hints
        );
        for e in &report.jit.errors {
            eprintln!("FAIL jit host: {e}");
        }
    }

    let ok = report.failed == 0
        && report.jit.errors.is_empty()
        && report.jit.installed_end == 0
        && report.jit.failures == 0;
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
