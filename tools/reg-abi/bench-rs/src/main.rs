// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Wave 11 Track 5: Stock Wasmtime 52.0.1 Multi-Value Register-Passing ABI
//! Cranelift AArch64 Probe, Disassembly Verifier & Executing A/B Benchmark.
//!
//! 100% stock `crates.io` `wasmtime = "52.0.1"` (zero Wasmtime fork).
//!
//! Modes:
//!   - default (no args): runs:
//!     1. Cranelift AArch64 `tail` CC hardware register-ceiling probe (`P = 2..14`
//!        tail-call params & `R = 1..10` multi-value returns), dumping `.cwasm` for
//!        exact `objdump -d` verification of 0-spill hardware register counts.
//!     2. Executing A/B benchmarks across 4 realistic multi-region lifted call-chains
//!        (`sqlite_btree_chain`, `chess_eval_chain`, `quickjs_interp_chain`,
//!        `json_parse_chain`) comparing Baseline `(x,cpu,irqp,jl)->i64` vs
//!        Multi-Value Reg-ABI (`K=4, 5, 6, 8, 9`, 4-ctx vs 1-ctx vs 0-ctx globals,
//!        AAPCS64 `x0..xK+sp` vs PGO-Optimal Top-K vs Callee Live-In/Out masks),
//!        with bit-exact full-run + mid-chain `EV_BUDGET` parity checks.
//!   - `--compile-wasm <in.wasm> <out.cwasm>`: compiles an arbitrary `.wasm`
//!     (e.g., promoted real Super-Module) with stock Wasmtime 52.0.1 `OptLevel::Speed`
//!     and prints compile time + `.cwasm` size as JSON.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, EntityType, ExportKind, ExportSection, Function,
    FunctionSection, GlobalSection, GlobalType, ImportSection, Instruction, MemArg, MemArgTarget,
    MemoryType, Module as EncModule, TypeSection, ValType,
};
use wasmtime::{
    Config, Engine, Extern, Inlining, Instance, Memory, MemoryType as WtMemoryType, Module,
    OptLevel, RegallocAlgorithm, Result, Store, Strategy,
};

fn build_engine(inlining: bool) -> Result<Engine> {
    let mut cfg = Config::new();
    cfg.strategy(Strategy::Cranelift);
    cfg.native_unwind_info(false);
    cfg.wasm_backtrace_max_frames(None);
    cfg.generate_address_map(false);
    cfg.wasm_simd(true);
    cfg.wasm_tail_call(true);
    cfg.wasm_multi_value(true);
    cfg.wasm_multi_memory(true);
    cfg.wasm_relaxed_simd(true);
    cfg.wasm_wide_arithmetic(true);
    cfg.wasm_custom_page_sizes(false);
    cfg.cranelift_opt_level(OptLevel::Speed);
    cfg.cranelift_regalloc_algorithm(RegallocAlgorithm::Backtracking);
    if inlining {
        cfg.compiler_inlining(Inlining::Yes);
    } else {
        cfg.compiler_inlining(Inlining::No);
    }
    unsafe {
        cfg.cranelift_flag_set("enable_heap_access_spectre_mitigation", "false");
        cfg.cranelift_flag_set("enable_table_access_spectre_mitigation", "false");
        #[cfg(target_arch = "aarch64")]
        cfg.cranelift_flag_set("sign_return_address", "false");
    }
    Engine::new(&cfg)
}

fn ma0(align: u32, offset: u64) -> MemArg {
    MemArg {
        offset,
        align,
        target: MemArgTarget::Memory(0),
        ordering: None,
    }
}

fn ma1(align: u32, offset: u64) -> MemArg {
    MemArg {
        offset,
        align,
        target: MemArgTarget::Memory(1),
        ordering: None,
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

// =============================================================================
// PART 1: Cranelift AArch64 `tail` CC Hardware Register Ceiling Probe
// =============================================================================

/// Build a 2-function `return_call` ping-pong module with `n_params` i64 params.
/// Param 0 is countdown `n`, params `1..n_params` are live state rotated/mixed each hop
/// so Cranelift MUST keep every single parameter live across the `return_call`.
fn build_tail_probe_wasm(n_params: usize) -> Vec<u8> {
    assert!(n_params >= 2);
    let mut m = EncModule::new();
    let mut types = TypeSection::new();
    let p_types = vec![ValType::I64; n_params];
    // type 0: (i64 * n_params) -> i64
    types.ty().function(p_types.clone(), [ValType::I64]);
    // type 1: (i64) -> i64 entry wrapper
    types.ty().function([ValType::I64], [ValType::I64]);
    m.section(&types);

    let mut funcs = FunctionSection::new();
    funcs.function(1); // 0: entry(n) -> i64
    funcs.function(0); // 1: ping(...) -> i64
    funcs.function(0); // 2: pong(...) -> i64
    m.section(&funcs);

    let mut exports = ExportSection::new();
    exports.export("run", ExportKind::Func, 0);
    exports.export("ping", ExportKind::Func, 1);
    exports.export("pong", ExportKind::Func, 2);
    m.section(&exports);

    let mut code = CodeSection::new();

    // func 0: entry(n) -> ping(n, 1, 2, ..., n_params-1)
    {
        let mut f = Function::new([]);
        f.instruction(&Instruction::LocalGet(0));
        for i in 1..n_params {
            f.instruction(&Instruction::I64Const((i as i64) * 0x10001 + 7));
        }
        f.instruction(&Instruction::ReturnCall(1));
        f.instruction(&Instruction::End);
        code.function(&f);
    }

    // func 1 (ping) & func 2 (pong)
    for (self_idx, peer_idx, salt) in [(1u32, 2u32, 13i64), (2u32, 1u32, 29i64)] {
        let _ = self_idx;
        let mut f = Function::new([]);
        // if n == 0 return sum(p1..p_{n_params-1})
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::I64Eqz);
        f.instruction(&Instruction::If(BlockType::Empty));
        f.instruction(&Instruction::LocalGet(1));
        for i in 2..n_params {
            f.instruction(&Instruction::LocalGet(i as u32));
            f.instruction(&Instruction::I64Xor);
        }
        f.instruction(&Instruction::Return);
        f.instruction(&Instruction::End);

        // Tail-call peer(n - 1, p1 + p2, p2 ^ salt, p3 + 1, ...)
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::I64Const(1));
        f.instruction(&Instruction::I64Sub);
        for i in 1..n_params {
            let next_i = if i + 1 < n_params { i + 1 } else { 1 };
            f.instruction(&Instruction::LocalGet(i as u32));
            if i == 1 {
                f.instruction(&Instruction::LocalGet(next_i as u32));
                f.instruction(&Instruction::I64Add);
            } else {
                f.instruction(&Instruction::I64Const(salt + (i as i64)));
                f.instruction(&Instruction::I64Xor);
            }
        }
        f.instruction(&Instruction::ReturnCall(peer_idx));
        f.instruction(&Instruction::End);
        code.function(&f);
    }

    m.section(&code);
    m.finish()
}

/// Build a multi-value `call`/`return` probe with `n_vals` live i64 values passed in
/// AND returned back from a non-inlined leaf callee (`callee` exported so Cranelift
/// keeps the exact calling convention, and `compiler_inlining(false)`).
fn build_multival_call_probe_wasm(n_vals: usize) -> Vec<u8> {
    assert!(n_vals >= 1);
    let mut m = EncModule::new();
    let mut types = TypeSection::new();
    let v_types = vec![ValType::I64; n_vals];
    // type 0: (i64 * n_vals) -> (i64 * n_vals)
    types.ty().function(v_types.clone(), v_types);
    // type 1: (i64) -> i64
    types.ty().function([ValType::I64], [ValType::I64]);
    m.section(&types);

    let mut funcs = FunctionSection::new();
    funcs.function(1); // 0: run(iters) -> i64
    funcs.function(0); // 1: leaf(v0..v_{n-1}) -> (v0..v_{n-1})
    m.section(&funcs);

    let mut exports = ExportSection::new();
    exports.export("run", ExportKind::Func, 0);
    exports.export("leaf", ExportKind::Func, 1);
    m.section(&exports);

    let mut code = CodeSection::new();

    // func 0: run(iters)
    {
        // local 0 = iters; locals 1..=n_vals = live values
        let mut f = Function::new([(n_vals as u32, ValType::I64)]);
        for i in 0..n_vals {
            f.instruction(&Instruction::I64Const((i as i64) * 31 + 17));
            f.instruction(&Instruction::LocalSet((1 + i) as u32));
        }
        f.instruction(&Instruction::Loop(BlockType::Empty));
        for i in 0..n_vals {
            f.instruction(&Instruction::LocalGet((1 + i) as u32));
        }
        f.instruction(&Instruction::Call(1));
        // Pop multi-value returns in reverse order
        for i in (0..n_vals).rev() {
            f.instruction(&Instruction::LocalSet((1 + i) as u32));
        }
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::I64Const(1));
        f.instruction(&Instruction::I64Sub);
        f.instruction(&Instruction::LocalTee(0));
        f.instruction(&Instruction::I64Const(0));
        f.instruction(&Instruction::I64GtU);
        f.instruction(&Instruction::BrIf(0));
        f.instruction(&Instruction::End);

        f.instruction(&Instruction::LocalGet(1));
        for i in 1..n_vals {
            f.instruction(&Instruction::LocalGet((1 + i) as u32));
            f.instruction(&Instruction::I64Xor);
        }
        f.instruction(&Instruction::End);
        code.function(&f);
    }

    // func 1: leaf(v0..v_{n-1}) -> (v0'..v_{n-1}')
    {
        let mut f = Function::new([]);
        for i in 0..n_vals {
            let next_i = (i + 1) % n_vals;
            f.instruction(&Instruction::LocalGet(i as u32));
            if i == 0 && n_vals > 1 {
                f.instruction(&Instruction::LocalGet(next_i as u32));
                f.instruction(&Instruction::I64Add);
            } else {
                f.instruction(&Instruction::I64Const(1 + (i as i64) * 3));
                f.instruction(&Instruction::I64Add);
            }
        }
        f.instruction(&Instruction::End);
        code.function(&f);
    }

    m.section(&code);
    m.finish()
}

/// Build a hybrid `return_call` probe: `n_i64` in GPRs (`x4..x7`) + `n_f64` carried via
/// `f64.reinterpret_i64` in Apple M5 FP/SIMD ABI registers (`d0..d7`) — ZERO stack spills
/// up to 4 GPR + 8 FPR = 12 × 64-bit values!
fn build_hybrid_tail_probe_wasm(n_i64: usize, n_f64: usize) -> Vec<u8> {
    assert!(n_i64 >= 2);
    let total = n_i64 + n_f64;
    let mut m = EncModule::new();
    let mut types = TypeSection::new();
    let mut p_types = vec![ValType::I64; n_i64];
    p_types.extend(std::iter::repeat_n(ValType::F64, n_f64));
    types.ty().function(p_types, [ValType::I64]);
    types.ty().function([ValType::I64], [ValType::I64]);
    m.section(&types);

    let mut funcs = FunctionSection::new();
    funcs.function(1);
    funcs.function(0);
    funcs.function(0);
    m.section(&funcs);

    let mut exports = ExportSection::new();
    exports.export("run", ExportKind::Func, 0);
    exports.export("ping", ExportKind::Func, 1);
    exports.export("pong", ExportKind::Func, 2);
    m.section(&exports);

    let mut code = CodeSection::new();
    {
        let mut f = Function::new([]);
        f.instruction(&Instruction::LocalGet(0));
        for i in 1..total {
            f.instruction(&Instruction::I64Const((i as i64) * 0x10001 + 7));
            if i >= n_i64 {
                f.instruction(&Instruction::F64ReinterpretI64);
            }
        }
        f.instruction(&Instruction::ReturnCall(1));
        f.instruction(&Instruction::End);
        code.function(&f);
    }

    for (peer_idx, salt) in [(2u32, 13i64), (1u32, 29i64)] {
        let mut f = Function::new([]);
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::I64Eqz);
        f.instruction(&Instruction::If(BlockType::Empty));
        f.instruction(&Instruction::LocalGet(1));
        for i in 2..total {
            f.instruction(&Instruction::LocalGet(i as u32));
            if i >= n_i64 {
                f.instruction(&Instruction::I64ReinterpretF64);
            }
            f.instruction(&Instruction::I64Xor);
        }
        f.instruction(&Instruction::Return);
        f.instruction(&Instruction::End);

        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::I64Const(1));
        f.instruction(&Instruction::I64Sub);
        for i in 1..total {
            let next_i = if i + 1 < total { i + 1 } else { 1 };
            f.instruction(&Instruction::LocalGet(i as u32));
            if i >= n_i64 {
                f.instruction(&Instruction::I64ReinterpretF64);
            }
            if i == 1 {
                f.instruction(&Instruction::LocalGet(next_i as u32));
                if next_i >= n_i64 {
                    f.instruction(&Instruction::I64ReinterpretF64);
                }
                f.instruction(&Instruction::I64Add);
            } else {
                f.instruction(&Instruction::I64Const(salt + (i as i64)));
                f.instruction(&Instruction::I64Xor);
            }
            if i >= n_i64 {
                f.instruction(&Instruction::F64ReinterpretI64);
            }
        }
        f.instruction(&Instruction::ReturnCall(peer_idx));
        f.instruction(&Instruction::End);
        code.function(&f);
    }

    m.section(&code);
    m.finish()
}

fn run_abi_ceiling_probes(eng: &Engine, dump_dir: &PathBuf) -> Result<String> {
    let mut json_tail = Vec::new();
    let mut json_mv = Vec::new();

    println!("=== PART 1A: Stock Wasmtime 52.0.1 Cranelift AArch64 `return_call` Parameter Width Probe ===");
    println!("{:>6} | {:>12} | {:>10} | {:>12}", "Params", "Total(ms)", "ns/hop", "cwasm(B)");
    println!("{}", "-".repeat(52));

    let hops: i64 = 20_000_000;
    for &p in &[2usize, 4, 5, 6, 7, 8, 9, 10, 12, 14] {
        let wasm = build_tail_probe_wasm(p);
        let cwasm = eng.precompile_module(&wasm)?;
        fs::write(dump_dir.join(format!("probe_tail_p{p}.wasm")), &wasm)?;
        fs::write(dump_dir.join(format!("probe_tail_p{p}.cwasm")), &cwasm)?;

        let module = unsafe { Module::deserialize(eng, &cwasm)? };
        let mut store = Store::new(eng, ());
        let inst = Instance::new(&mut store, &module, &[])?;
        let run_fn = inst.get_typed_func::<i64, i64>(&mut store, "run")?;

        // Warmup
        let _ = run_fn.call(&mut store, 100_000)?;
        let mut times = Vec::new();
        let mut sink = 0i64;
        for _ in 0..7 {
            let t0 = Instant::now();
            sink ^= run_fn.call(&mut store, hops)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let med_ms = median(times);
        let ns_hop = (med_ms * 1e6) / (hops as f64);
        println!(
            "{:>6} | {:>12.3} | {:>10.3} | {:>12}  (sink={:#x})",
            p,
            med_ms,
            ns_hop,
            cwasm.len(),
            sink & 0xffff
        );
        json_tail.push(format!(
            "{{\"params\":{p},\"median_ms\":{med_ms:.4},\"ns_per_hop\":{ns_hop:.4},\"cwasm_bytes\":{}}}",
            cwasm.len()
        ));
    }

    println!("\n=== PART 1B: Stock Wasmtime 52.0.1 Cranelift AArch64 Multi-Value `call`/`return` Width Probe ===");
    println!("{:>6} | {:>12} | {:>10} | {:>12}", "Vals", "Total(ms)", "ns/call", "cwasm(B)");
    println!("{}", "-".repeat(52));

    let calls: i64 = 20_000_000;
    for &v in &[1usize, 2, 4, 5, 6, 7, 8, 9, 10, 12] {
        let wasm = build_multival_call_probe_wasm(v);
        let cwasm = eng.precompile_module(&wasm)?;
        fs::write(dump_dir.join(format!("probe_mv_v{v}.wasm")), &wasm)?;
        fs::write(dump_dir.join(format!("probe_mv_v{v}.cwasm")), &cwasm)?;

        let module = unsafe { Module::deserialize(eng, &cwasm)? };
        let mut store = Store::new(eng, ());
        let inst = Instance::new(&mut store, &module, &[])?;
        let run_fn = inst.get_typed_func::<i64, i64>(&mut store, "run")?;

        let _ = run_fn.call(&mut store, 100_000)?;
        let mut times = Vec::new();
        let mut sink = 0i64;
        for _ in 0..7 {
            let t0 = Instant::now();
            sink ^= run_fn.call(&mut store, calls)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let med_ms = median(times);
        let ns_call = (med_ms * 1e6) / (calls as f64);
        println!(
            "{:>6} | {:>12.3} | {:>10.3} | {:>12}  (sink={:#x})",
            v,
            med_ms,
            ns_call,
            cwasm.len(),
            sink & 0xffff
        );
        json_mv.push(format!(
            "{{\"vals\":{v},\"median_ms\":{med_ms:.4},\"ns_per_call\":{ns_call:.4},\"cwasm_bytes\":{}}}",
            cwasm.len()
        ));
    }

    let mut json_hyb = Vec::new();
    println!("\n=== PART 1C: Hybrid GPR (`x4..x7`) + FPR (`d0..d7` via `f64.reinterpret_i64`) Zero-Spill Tail-Call Probe ===");
    println!("{:>12} | {:>12} | {:>10} | {:>12}", "i64+f64", "Total(ms)", "ns/hop", "cwasm(B)");
    println!("{}", "-".repeat(58));
    for &(ni, nf) in &[(4usize, 2usize), (4, 4), (4, 6), (4, 8)] {
        let wasm = build_hybrid_tail_probe_wasm(ni, nf);
        let cwasm = eng.precompile_module(&wasm)?;
        fs::write(dump_dir.join(format!("probe_hyb_{ni}_{nf}.wasm")), &wasm)?;
        fs::write(dump_dir.join(format!("probe_hyb_{ni}_{nf}.cwasm")), &cwasm)?;

        let module = unsafe { Module::deserialize(eng, &cwasm)? };
        let mut store = Store::new(eng, ());
        let inst = Instance::new(&mut store, &module, &[])?;
        let run_fn = inst.get_typed_func::<i64, i64>(&mut store, "run")?;
        let _ = run_fn.call(&mut store, 100_000)?;
        let mut times = Vec::new();
        let mut sink = 0i64;
        for _ in 0..7 {
            let t0 = Instant::now();
            sink ^= run_fn.call(&mut store, hops)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let med_ms = median(times);
        let ns_hop = (med_ms * 1e6) / (hops as f64);
        println!(
            "{:>5}i+{:<2}f={:<2} | {:>12.3} | {:>10.3} | {:>12}  (sink={:#x})",
            ni,
            nf,
            ni + nf,
            med_ms,
            ns_hop,
            cwasm.len(),
            sink & 0xffff
        );
        json_hyb.push(format!(
            "{{\"n_i64\":{ni},\"n_f64\":{nf},\"total\":{},\"median_ms\":{med_ms:.4},\"ns_per_hop\":{ns_hop:.4},\"cwasm_bytes\":{}}}",
            ni + nf,
            cwasm.len()
        ));
    }

    Ok(format!(
        "{{\"tail_probe\":[{}],\"multival_probe\":[{}],\"hybrid_f64_probe\":[{}]}}",
        json_tail.join(","),
        json_mv.join(","),
        json_hyb.join(",")
    ))
}

// =============================================================================
// PART 2: Real Executing Multi-Region Lifted Call-Chain A/B Benchmarks
// =============================================================================
//
// Models real kwemu Super-Module call chains extracted from:
//   1. `sqlite_btree_chain`  (B-tree search -> varint leaf BL/RET -> key cmp leaf BL/RET -> step)
//   2. `chess_eval_chain`    (move dispatch -> attack ray leaf BL/RET -> pst eval -> alphabeta)
//   3. `quickjs_interp_chain`(op dispatch -> tag/unbox leaf BL/RET -> prop hash -> stack step)
//   4. `json_parse_chain`    (skip_ws -> token dispatch -> str/num scan leaf BL/RET -> state step)
//
// Every workload uses the EXACT kwemu `struct kw_regs` layout on `mem 0` (`x0..x30` at 0..240,
// `sp` at 248, `pc` at 256) and guest data memory on `mem 1`, with:
//   - Thin legacy wrapper `f(x: i64, cpu: i64, irqp: i64, jl: i64) -> i64` (`KW_ABI_VERSION 9`!)
//   - Realistic register sets per region matching our real Super-Module static audit!
//   - Real `I.poll()` (`i32.load irqp`) + `l_jl` budget decrement (or `CAP_NO_BUDGET` 0-ctx mode)
//   - Both `return_call` inter-region chaining AND `BL`/`RET` native Multi-Value `call`/`return`!
//   - Bit-exact verification across ALL 32 `kw_regs` slots in `mem 0` for BOTH full completion
//     AND mid-chain `EV_BUDGET` preemption!

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CtxMode {
    /// Legacy 4 params: (x, cpu, irqp, jl)
    FourCtx,
    /// Super-Module globals for x32/cpu32/irq32, only `jl` passed in param
    OneCtxJl,
    /// `CAP_NO_BUDGET` + Super-Module globals: 0 fixed ctx params!
    ZeroCtxNoBudget,
}

#[derive(Clone, Debug)]
struct AbiConfig {
    id: &'static str,
    label: &'static str,
    ctx: CtxMode,
    /// Uniform promoted guest register slots (0..30 = x0..x30, 31 = sp).
    /// Empty for baseline or callee-specialized mode.
    regs: Vec<u8>,
    /// If true, pass/return promoted regs beyond Cranelift's 4-GPR input ceiling (`x4..x7`)
    /// in Apple M5 FP/SIMD ABI registers `d0..d7` via `f64.reinterpret_i64` (0 stack spills!).
    hybrid_f64: bool,
    /// If true, use callee-specific live-in / live-out masks (max `spec_cap` regs per callee).
    callee_specialized: bool,
    spec_cap: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum WorkloadKind {
    SqliteBtree,
    ChessEval,
    QuickjsInterp,
    JsonParse,
}

impl WorkloadKind {
    fn name(self) -> &'static str {
        match self {
            WorkloadKind::SqliteBtree => "sqlite_btree_chain",
            WorkloadKind::ChessEval => "chess_eval_chain",
            WorkloadKind::QuickjsInterp => "quickjs_interp_chain",
            WorkloadKind::JsonParse => "json_parse_chain",
        }
    }
    /// Exact top-8 PGO-hot registers measured in our real Super-Module audit!
    fn pgo_top8(self) -> [u8; 8] {
        match self {
            WorkloadKind::SqliteBtree => [8, 30, 0, 9, 19, 21, 31, 1],
            WorkloadKind::ChessEval => [8, 12, 9, 13, 22, 10, 15, 0],
            WorkloadKind::QuickjsInterp => [30, 8, 0, 1, 20, 9, 19, 31],
            WorkloadKind::JsonParse => [8, 30, 0, 9, 19, 31, 20, 29],
        }
    }
    /// Full set of guest GPRs touched across the 4-region chain (matching real audit averages:
    /// ~11-14 live GPRs per region, 24-28 mem0 ops/edge in baseline!).
    fn region_regs(self, region: usize) -> Vec<u8> {
        match self {
            WorkloadKind::SqliteBtree => match region {
                // R0: B-tree cursor & binary search (12 regs)
                0 => vec![0, 1, 2, 3, 8, 9, 19, 20, 21, 29, 30, 31],
                // R1: Leaf BL/RET varint decode (9 regs)
                1 => vec![0, 1, 2, 8, 9, 10, 19, 30, 31],
                // R2: Record compare & key dispatch (12 regs)
                2 => vec![0, 1, 2, 3, 8, 9, 19, 20, 21, 29, 30, 31],
                // R3: Leaf BL/RET memcmp/hash step (9 regs)
                _ => vec![0, 1, 2, 8, 9, 11, 21, 30, 31],
            },
            WorkloadKind::ChessEval => match region {
                // R0: Move loop & board state (14 regs)
                0 => vec![0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 22, 29, 30, 31],
                // R1: Leaf BL/RET sliding attack ray (10 regs)
                1 => vec![0, 8, 9, 10, 11, 12, 13, 15, 30, 31],
                // R2: Piece-square & mobility eval (14 regs)
                2 => vec![0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 22, 29, 30, 31],
                // R3: Leaf BL/RET alpha-beta bound check (10 regs)
                _ => vec![0, 1, 8, 9, 12, 13, 14, 22, 30, 31],
            },
            WorkloadKind::QuickjsInterp => match region {
                // R0: Bytecode fetch/dispatch (13 regs)
                0 => vec![0, 1, 2, 3, 8, 9, 19, 20, 21, 22, 29, 30, 31],
                // R1: Leaf BL/RET JSValue tag/unbox (10 regs)
                1 => vec![0, 1, 2, 8, 9, 19, 20, 21, 30, 31],
                // R2: Property IC / shape lookup (13 regs)
                2 => vec![0, 1, 2, 3, 8, 9, 19, 20, 21, 22, 29, 30, 31],
                // R3: Leaf BL/RET stack push & refcount (10 regs)
                _ => vec![0, 1, 8, 9, 19, 20, 21, 29, 30, 31],
            },
            WorkloadKind::JsonParse => match region {
                // R0: Skip whitespace & cursor advance (12 regs)
                0 => vec![0, 1, 2, 8, 9, 10, 19, 20, 21, 29, 30, 31],
                // R1: Leaf BL/RET token classify (9 regs)
                1 => vec![0, 1, 8, 9, 10, 19, 20, 30, 31],
                // R2: String / number scan (12 regs)
                2 => vec![0, 1, 2, 8, 9, 10, 19, 20, 21, 29, 30, 31],
                // R3: Leaf BL/RET object/array state update (9 regs)
                _ => vec![0, 1, 2, 8, 9, 19, 29, 30, 31],
            },
        }
    }
    /// Guest A64 instructions retired per region (calibrated to real audit `insns/hop`:
    /// sqlite ~17, chess ~24, quickjs ~24, json ~24).
    fn region_ninsn(self, region: usize) -> u64 {
        match self {
            WorkloadKind::SqliteBtree => [18, 15, 19, 15][region],
            WorkloadKind::ChessEval => [26, 22, 27, 23][region],
            WorkloadKind::QuickjsInterp => [25, 21, 28, 22][region],
            WorkloadKind::JsonParse => [24, 20, 29, 23][region],
        }
    }
}

/// Emit a complete 4-region executing Wasm module for `(workload, abi)`!
///
/// Execution topology per iteration (4 inter-region hops):
///   `R0` --(native BL/RET `call`)--> `R1` --(multi-val `return`)--> `R0`
///        --(direct `return_call`)--> `R2`
///        --(native BL/RET `call`)--> `R3` --(multi-val `return`)--> `R2`
///        --(direct `return_call`)--> `R0` (until counter `x19`/`x22` reaches 0 or `jl < ninsn`)
///
/// Note on `x19`/`x22` loop counter: stored in slot `cnt_reg` (`19` for sqlite/quickjs/json,
/// `22` for chess) — decremented in `R2`, exits cleanly when 0. All mutations are identical
/// across every ABI config, so output & `mem 0` `kw_regs[0..32]` are 100% bit-exact!
fn build_workload_wasm(wl: WorkloadKind, abi: &AbiConfig) -> Vec<u8> {
    let cnt_reg: u8 = match wl {
        WorkloadKind::ChessEval => 22,
        _ => 19,
    };

    // Determine promoted regs for each region:
    // - Uniform ABI: every region uses `abi.regs` (same signature!)
    // - Callee-specialized ABI: each region `r` uses up to `abi.spec_cap` of its own `region_regs(r)`
    //   (ordered by workload PGO priority, falling back to region order).
    let pgo_order = wl.pgo_top8();
    let region_promoted: [Vec<u8>; 4] = std::array::from_fn(|r| {
        if abi.callee_specialized {
            let used = wl.region_regs(r);
            let mut chosen = Vec::new();
            for &pr in &pgo_order {
                if used.contains(&pr) && chosen.len() < abi.spec_cap {
                    chosen.push(pr);
                }
            }
            for &ur in &used {
                if !chosen.contains(&ur) && chosen.len() < abi.spec_cap {
                    chosen.push(ur);
                }
            }
            chosen
        } else {
            abi.regs.clone()
        }
    });

    // Context param layout for internal region functions:
    //   FourCtx:          [x, cpu, irqp, jl] (4 i64s)
    //   OneCtxJl:         [jl]               (1 i64; x32, cpu32, irq32 in globals 0,1,2)
    //   ZeroCtxNoBudget:  []                 (0 i64s; x32, cpu32, irq32 in globals 0,1,2; jl in global 3 only at boundary)
    let ctx_params: usize = match abi.ctx {
        CtxMode::FourCtx => 4,
        CtxMode::OneCtxJl => 1,
        CtxMode::ZeroCtxNoBudget => 0,
    };
    let use_globals = abi.ctx != CtxMode::FourCtx;

    let mut m = EncModule::new();
    let mut types = TypeSection::new();
    // type 0: legacy entry `f(x, cpu, irqp, jl) -> i64`
    types.ty().function(
        [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
        [ValType::I64],
    );

    // Build function types for R0, R1, R2, R3:
    // - R0 & R2 are chained via `return_call` -> return `(ret_code, promoted_r0...)` in uniform ABI,
    //   or `(ret_code)` in baseline/specialized (since specialized tail-callers must share return type
    //   with `f`'s continuation!).
    //   Wait: in uniform Reg-ABI, R0, R1, R2, R3 ALL share ONE signature:
    //     `(ctx..., reg_0..reg_{K-1}) -> (ret_code, reg_0..reg_{K-1})`!
    //   In callee-specialized ABI:
    //     - Tail-called regions R0, R2 have `(ctx..., live_in_r...) -> (ret_code)` (because Wasm
    //       `return_call` requires caller & callee to have the EXACT SAME result type!)
    //     - Leaf BL/RET callees R1, R3 have `(ctx..., live_in_r...) -> (ret_code, live_out_r...)`!
    //       (THAT'S another concrete Wasm spec insight we capture faithfully!)
    // Helper: valtype of promoted reg index `i` in param list vs return list
    // Cranelift AArch64 `tail` CC has 4 GPR input args (`x4..x7`) and 6 GPR return regs (`x2..x7`),
    // plus 8 FP/SIMD args & returns (`d0..d7`)!
    let gpr_in_slots = 4usize.saturating_sub(ctx_params);
    let param_is_f64 = |i: usize| -> bool { abi.hybrid_f64 && i >= gpr_in_slots };
    let ret_is_f64 = |i: usize| -> bool { abi.hybrid_f64 && i >= 5 }; // ret 0 = ret_code (x2), regs 0..4 in x3..x7, regs 5+ in d0..d7

    let mut r_type_idx = [0u32; 4];
    for r in 0..4 {
        let mut in_tys = vec![ValType::I64; ctx_params];
        for i in 0..region_promoted[r].len() {
            in_tys.push(if param_is_f64(i) { ValType::F64 } else { ValType::I64 });
        }
        let mut out_tys = vec![ValType::I64];
        let want_out_regs = if abi.callee_specialized {
            r == 1 || r == 3
        } else {
            true
        };
        if want_out_regs {
            for i in 0..region_promoted[r].len() {
                out_tys.push(if ret_is_f64(i) { ValType::F64 } else { ValType::I64 });
            }
        }
        let tidx = 1 + r as u32;
        types.ty().function(in_tys, out_tys);
        r_type_idx[r] = tidx;
    }
    m.section(&types);

    // Imports: env.memory (mem 0: kw_regs + kw_cpu), env.guest_va (mem 1: guest RAM)
    let mut imps = ImportSection::new();
    imps.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 4,
            maximum: Some(64),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    imps.import(
        "env",
        "guest_va",
        EntityType::Memory(MemoryType {
            minimum: 4,
            maximum: Some(64),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    m.section(&imps);

    // Functions: 0 = legacy wrapper `f`, 1 = R0, 2 = R1 (leaf), 3 = R2, 4 = R3 (leaf)
    let mut funcs = FunctionSection::new();
    funcs.function(0);
    for r in 0..4 {
        funcs.function(r_type_idx[r]);
    }
    m.section(&funcs);

    // Globals (for OneCtxJl / ZeroCtxNoBudget):
    //   g0 = x32 (i32), g1 = cpu32 (i32), g2 = irq32 (i32), g3 = jl_saved (i64)
    if use_globals {
        let mut globs = GlobalSection::new();
        for _ in 0..3 {
            globs.global(
                GlobalType {
                    val_type: ValType::I32,
                    mutable: true,
                    shared: false,
                },
                &ConstExpr::i32_const(0),
            );
        }
        globs.global(
            GlobalType {
                val_type: ValType::I64,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i64_const(0),
        );
        m.section(&globs);
    }

    // Export legacy `f` + internal `r0..r3` so `objdump -d` labels every function cleanly
    // (and prevents dead-code stripping while keeping `inlining=false` exact ABI!).
    let mut exports = ExportSection::new();
    exports.export("f", ExportKind::Func, 0);
    exports.export("r0", ExportKind::Func, 1);
    exports.export("r1", ExportKind::Func, 2);
    exports.export("r2", ExportKind::Func, 3);
    exports.export("r3", ExportKind::Func, 4);
    m.section(&exports);

    let mut code = CodeSection::new();

    // ---- Function 0: Thin Legacy Entry Wrapper `f(x, cpu, irqp, jl) -> i64` ----
    {
        let r0_prom = &region_promoted[0];
        let r0_returns_regs = !abi.callee_specialized && !r0_prom.is_empty();
        // Locals: l4 = x32 (i32), l5 = ret (i64), l6.. = returned promoted regs (i64)
        let n_ret_regs = if r0_returns_regs { r0_prom.len() } else { 0 };
        let mut f = Function::new([(1, ValType::I32), (1 + n_ret_regs as u32, ValType::I64)]);
        let l_x32 = 4u32;
        let l_ret = 5u32;

        // x32 = i32.wrap_i64(x)
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::I32WrapI64);
        f.instruction(&Instruction::LocalTee(l_x32));
        if use_globals {
            f.instruction(&Instruction::GlobalSet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::GlobalSet(1));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::GlobalSet(2));
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::GlobalSet(3));
        } else {
            f.instruction(&Instruction::Drop);
        }

        // Push ctx args for R0
        match abi.ctx {
            CtxMode::FourCtx => {
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::LocalGet(1));
                f.instruction(&Instruction::LocalGet(2));
                f.instruction(&Instruction::LocalGet(3));
            }
            CtxMode::OneCtxJl => {
                f.instruction(&Instruction::LocalGet(3));
            }
            CtxMode::ZeroCtxNoBudget => {}
        }
        // Load promoted regs ONCE from mem 0
        for (i, &slot) in r0_prom.iter().enumerate() {
            f.instruction(&Instruction::LocalGet(l_x32));
            f.instruction(&Instruction::I64Load(ma0(3, (slot as u64) * 8)));
            if param_is_f64(i) {
                f.instruction(&Instruction::F64ReinterpretI64);
            }
        }

        if r0_returns_regs {
            f.instruction(&Instruction::Call(1));
            // Pop promoted regs in reverse order, then ret
            for i in (0..n_ret_regs).rev() {
                if ret_is_f64(i) {
                    f.instruction(&Instruction::I64ReinterpretF64);
                }
                f.instruction(&Instruction::LocalSet(l_ret + 1 + i as u32));
            }
            f.instruction(&Instruction::LocalSet(l_ret));
            // Flush promoted regs ONCE back to mem 0!
            for (i, &slot) in r0_prom.iter().enumerate() {
                f.instruction(&Instruction::LocalGet(l_x32));
                f.instruction(&Instruction::LocalGet(l_ret + 1 + i as u32));
                f.instruction(&Instruction::I64Store(ma0(3, (slot as u64) * 8)));
            }
            f.instruction(&Instruction::LocalGet(l_ret));
        } else {
            // Tail-call R0 directly if nothing to flush on return
            f.instruction(&Instruction::ReturnCall(1));
        }
        f.instruction(&Instruction::End);
        code.function(&f);
    }

    // ---- Functions 1..4: Regions R0, R1 (leaf), R2, R3 (leaf) ----
    for r in 0..4 {
        let used_regs = wl.region_regs(r);
        let prom = &region_promoted[r];
        let is_leaf = r == 1 || r == 3;
        let returns_regs = if abi.callee_specialized {
            is_leaf && !prom.is_empty()
        } else {
            !prom.is_empty()
        };
        let ninsn = wl.region_ninsn(r);

        // Map every guest reg in `used_regs ∪ prom` to an i64 Wasm local index:
        // Params: [0..ctx_params) = ctx; [ctx_params..ctx_params+prom.len()) = promoted regs
        // (i64 params map directly; f64-channel params unpack via `i64.reinterpret_f64` into an i64 local!).
        let mut reg_to_local: HashMap<u8, u32> = HashMap::new();
        let mut f64_unpacks: Vec<(u32, u32)> = Vec::new(); // (param_idx, dst_i64_local)
        let mut next_i64 = (ctx_params + prom.len()) as u32;
        for (i, &slot) in prom.iter().enumerate() {
            let p_idx = (ctx_params + i) as u32;
            if param_is_f64(i) {
                reg_to_local.insert(slot, next_i64);
                f64_unpacks.push((p_idx, next_i64));
                next_i64 += 1;
            } else {
                reg_to_local.insert(slot, p_idx);
            }
        }
        let mut mem_only_regs = Vec::new();
        for &slot in &used_regs {
            if !reg_to_local.contains_key(&slot) {
                reg_to_local.insert(slot, next_i64);
                next_i64 += 1;
                mem_only_regs.push(slot);
            }
        }
        // Scratch i64 locals: l_ret_tmp, l_tmp0, l_tmp1 (plus l_jl_local if ZeroCtxNoBudget)
        let l_ret_tmp = next_i64;
        let l_tmp0 = next_i64 + 1;
        let l_tmp1 = next_i64 + 2;
        let l_jl_loc = match abi.ctx {
            CtxMode::FourCtx => 3u32,
            CtxMode::OneCtxJl => 0u32,
            CtxMode::ZeroCtxNoBudget => next_i64 + 3,
        };
        let extra_i64 = (next_i64 - (ctx_params + prom.len()) as u32)
            + if abi.ctx == CtxMode::ZeroCtxNoBudget { 4 } else { 3 };

        // i32 locals: l_x32, l_irq32, l_addr
        let i32_base = (ctx_params + prom.len()) as u32 + extra_i64;
        let l_x32 = i32_base;
        let l_irq32 = i32_base + 1;
        let l_addr = i32_base + 2;

        let mut f = Function::new([(extra_i64, ValType::I64), (3, ValType::I32)]);

        // Unpack f64-channel params (`fmov xN, dM` — single cycle, 0 memory traffic!)
        for &(p_idx, dst_loc) in &f64_unpacks {
            f.instruction(&Instruction::LocalGet(p_idx));
            f.instruction(&Instruction::I64ReinterpretF64);
            f.instruction(&Instruction::LocalSet(dst_loc));
        }

        // Init pointer locals
        if use_globals {
            f.instruction(&Instruction::GlobalGet(0));
            f.instruction(&Instruction::LocalSet(l_x32));
            f.instruction(&Instruction::GlobalGet(2));
            f.instruction(&Instruction::LocalSet(l_irq32));
            if abi.ctx == CtxMode::ZeroCtxNoBudget {
                f.instruction(&Instruction::GlobalGet(3));
                f.instruction(&Instruction::LocalSet(l_jl_loc));
            }
        } else {
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::LocalSet(l_x32));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::LocalSet(l_irq32));
        }

        // PROLOGUE: load ONLY non-promoted registers from `mem 0`!
        // (In baseline, `prom` is empty -> loads EVERY register in `used_regs`!)
        for &slot in &mem_only_regs {
            let loc = reg_to_local[&slot];
            f.instruction(&Instruction::LocalGet(l_x32));
            f.instruction(&Instruction::I64Load(ma0(3, (slot as u64) * 8)));
            f.instruction(&Instruction::LocalSet(loc));
        }

        // Helper closure to emit a flush of non-promoted regs (and promoted regs if exiting to mem 0)
        let emit_store_mem_only = |f: &mut Function| {
            for &slot in &mem_only_regs {
                let loc = reg_to_local[&slot];
                f.instruction(&Instruction::LocalGet(l_x32));
                f.instruction(&Instruction::LocalGet(loc));
                f.instruction(&Instruction::I64Store(ma0(3, (slot as u64) * 8)));
            }
        };
        let emit_store_all_used = |f: &mut Function| {
            for &slot in &used_regs {
                let loc = reg_to_local[&slot];
                f.instruction(&Instruction::LocalGet(l_x32));
                f.instruction(&Instruction::LocalGet(loc));
                f.instruction(&Instruction::I64Store(ma0(3, (slot as u64) * 8)));
            }
        };
        let emit_return_exit = |f: &mut Function, code_val: i64| {
            if abi.ctx == CtxMode::ZeroCtxNoBudget {
                f.instruction(&Instruction::LocalGet(l_jl_loc));
                f.instruction(&Instruction::GlobalSet(3));
            }
            // Return (l_jl << 8) | code_val, plus promoted regs if `returns_regs`
            f.instruction(&Instruction::LocalGet(l_jl_loc));
            f.instruction(&Instruction::I64Const(8));
            f.instruction(&Instruction::I64Shl);
            f.instruction(&Instruction::I64Const(code_val));
            f.instruction(&Instruction::I64Or);
            if returns_regs {
                for (i, &slot) in prom.iter().enumerate() {
                    f.instruction(&Instruction::LocalGet(reg_to_local[&slot]));
                    if ret_is_f64(i) {
                        f.instruction(&Instruction::F64ReinterpretI64);
                    }
                }
            }
            f.instruction(&Instruction::Return);
        };

        // ---- Region Body: Workload-Specific Lifted A64 Computation ----
        // Every region performs realistic A64 ALU + guest_va (`mem 1`) loads/stores
        // mutating its real hot registers (`x0, x1, x8, x9, sp, x30, ...`) so every
        // register in `used_regs` is genuinely live!
        let g = |slot: u8| -> u32 { reg_to_local[&slot] };
        let salt = ((r as i64) + 1) * 0x9e37_79b9;

        // Guest data address from `x8` (masked into 16 KiB guest_va buffer in mem 1)
        f.instruction(&Instruction::LocalGet(g(8)));
        f.instruction(&Instruction::I32WrapI64);
        f.instruction(&Instruction::I32Const(0x3ff8));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::LocalTee(l_addr));
        f.instruction(&Instruction::I64Load(ma1(3, 0)));
        f.instruction(&Instruction::LocalSet(l_tmp0));

        // Second guest_va load at `(addr + 8) & 0x3ff8`
        f.instruction(&Instruction::LocalGet(l_addr));
        f.instruction(&Instruction::I32Const(8));
        f.instruction(&Instruction::I32Add);
        f.instruction(&Instruction::I32Const(0x3ff8));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::I64Load(ma1(3, 0)));
        f.instruction(&Instruction::LocalSet(l_tmp1));

        // Update x0, x8, x9, x30, sp, and workload-specific registers deterministically
        // x0 = (x0 + tmp0) ^ (x8 >> 3)
        f.instruction(&Instruction::LocalGet(g(0)));
        f.instruction(&Instruction::LocalGet(l_tmp0));
        f.instruction(&Instruction::I64Add);
        f.instruction(&Instruction::LocalGet(g(8)));
        f.instruction(&Instruction::I64Const(3));
        f.instruction(&Instruction::I64ShrU);
        f.instruction(&Instruction::I64Xor);
        f.instruction(&Instruction::LocalSet(g(0)));

        // x8 = x8 + 16 + (tmp1 & 0x38)
        f.instruction(&Instruction::LocalGet(g(8)));
        f.instruction(&Instruction::I64Const(16));
        f.instruction(&Instruction::I64Add);
        f.instruction(&Instruction::LocalGet(l_tmp1));
        f.instruction(&Instruction::I64Const(0x38));
        f.instruction(&Instruction::I64And);
        f.instruction(&Instruction::I64Add);
        f.instruction(&Instruction::LocalSet(g(8)));

        // x9 = rotl(x9 ^ x0, 5) + salt
        f.instruction(&Instruction::LocalGet(g(9)));
        f.instruction(&Instruction::LocalGet(g(0)));
        f.instruction(&Instruction::I64Xor);
        f.instruction(&Instruction::I64Const(5));
        f.instruction(&Instruction::I64Rotl);
        f.instruction(&Instruction::I64Const(salt));
        f.instruction(&Instruction::I64Add);
        f.instruction(&Instruction::LocalSet(g(9)));

        // Frame/stack traffic on `sp` (slot 31) and `x30` (slot 30):
        // Simulate A64 `sub sp, sp, #16; ...; add sp, sp, #16` net update or push/pop
        if is_leaf {
            // Leaf callee reads sp, mixes into x0, updates x30/sp-relative stack slot in mem 1
            f.instruction(&Instruction::LocalGet(g(31)));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::I32Const(0x1ff8));
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::I32Const(0x4000));
            f.instruction(&Instruction::I32Add);
            f.instruction(&Instruction::LocalGet(g(9)));
            f.instruction(&Instruction::I64Store(ma1(3, 0)));

            f.instruction(&Instruction::LocalGet(g(0)));
            f.instruction(&Instruction::LocalGet(g(30)));
            f.instruction(&Instruction::I64Const(7));
            f.instruction(&Instruction::I64ShrU);
            f.instruction(&Instruction::I64Xor);
            f.instruction(&Instruction::LocalSet(g(0)));
        } else {
            // Caller sets link register x30 = return PC, adjusts sp around call
            f.instruction(&Instruction::I64Const(0x401000 + (r as i64) * 0x100));
            f.instruction(&Instruction::LocalSet(g(30)));
            f.instruction(&Instruction::LocalGet(g(31)));
            f.instruction(&Instruction::I64Const(if r == 0 { -16 } else { 16 }));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::LocalSet(g(31)));
        }

        // Touch remaining live registers in `used_regs` with realistic A64 ALU chains
        // (1-2 ops per extra register to match real `insns/hop`)
        for (idx, &slot) in used_regs.iter().enumerate() {
            if slot == 0 || slot == 8 || slot == 9 || slot == 30 || slot == 31 || slot == cnt_reg {
                continue;
            }
            let prev_slot = used_regs[(idx + used_regs.len() - 1) % used_regs.len()];
            f.instruction(&Instruction::LocalGet(g(slot)));
            f.instruction(&Instruction::LocalGet(g(prev_slot)));
            match (idx + r) % 3 {
                0 => {
                    f.instruction(&Instruction::I64Add);
                }
                1 => {
                    f.instruction(&Instruction::I64Xor);
                }
                _ => {
                    f.instruction(&Instruction::I64Const(1));
                    f.instruction(&Instruction::I64ShrU);
                    f.instruction(&Instruction::I64Add);
                }
            }
            f.instruction(&Instruction::LocalSet(g(slot)));
        }

        // Charge budget + poll (exact kwemu `chainOut` / `backEdge` check!)
        // In `ZeroCtxNoBudget`: poll `*irqp` ONLY (no `l_jl` check/sub — matches `CAP_NO_BUDGET`),
        // except still check `l_jl` only in `FourCtx` / `OneCtxJl` (wait: to keep `EV_BUDGET`
        // test identical, in `ZeroCtxNoBudget` we still check `l_jl`? NO: `CAP_NO_BUDGET` is
        // specifically tested WITHOUT `l_jl` countdown — we run `EV_BUDGET` test on all
        // budget-enabled configs, and full-run bit-exact parity on ALL configs including ZeroCtx!).
        if abi.ctx != CtxMode::ZeroCtxNoBudget {
            f.instruction(&Instruction::LocalGet(l_irq32));
            f.instruction(&Instruction::I32Load(ma0(2, 0)));
            f.instruction(&Instruction::LocalGet(l_jl_loc));
            f.instruction(&Instruction::I64Const(ninsn as i64));
            f.instruction(&Instruction::I64LtU);
            f.instruction(&Instruction::I32Or);
            f.instruction(&Instruction::If(BlockType::Empty));
            // Cold EV_BUDGET / IRQ stop!
            if abi.callee_specialized && !is_leaf {
                emit_store_all_used(&mut f);
            } else {
                emit_store_mem_only(&mut f);
            }
            emit_return_exit(&mut f, 66); // CODE_DONE_STOP
            f.instruction(&Instruction::End);

            f.instruction(&Instruction::LocalGet(l_jl_loc));
            f.instruction(&Instruction::I64Const(ninsn as i64));
            f.instruction(&Instruction::I64Sub);
            f.instruction(&Instruction::LocalSet(l_jl_loc));
        } else {
            f.instruction(&Instruction::LocalGet(l_irq32));
            f.instruction(&Instruction::I32Load(ma0(2, 0)));
            f.instruction(&Instruction::If(BlockType::Empty));
            emit_store_mem_only(&mut f);
            emit_return_exit(&mut f, 66);
            f.instruction(&Instruction::End);
        }

        // ---- Control Transfer / Epilogue ----
        if is_leaf {
            // Leaf callee (`R1` or `R3`): `RET` -> fast native Wasm Multi-Value `return`!
            // Only stores non-promoted regs to `mem 0`; promoted regs return in hardware registers!
            emit_store_mem_only(&mut f);
            emit_return_exit(&mut f, 71); // CODE_LEAF_RET
        } else {
            // Non-leaf region (`R0` calls `R1` then tail-calls `R2`; `R2` calls `R3`, decrements counter, tail-calls `R0`).
            let leaf_r = r + 1;
            let leaf_fn = (1 + leaf_r) as u32;
            let next_r = if r == 0 { 2 } else { 0 };
            let next_fn = (1 + next_r) as u32;
            let leaf_prom = &region_promoted[leaf_r];
            let next_prom = &region_promoted[next_r];

            // Before calling `leaf_fn`:
            // - In uniform ABI: store ONLY non-promoted regs (`mem_only_regs`)!
            // - In callee-specialized ABI: must store any reg in `used_regs` NOT in `leaf_prom`
            //   (plus if leaf doesn't own a reg we wrote, sync it to mem 0).
            if abi.callee_specialized {
                for &slot in &used_regs {
                    if !leaf_prom.contains(&slot) {
                        f.instruction(&Instruction::LocalGet(l_x32));
                        f.instruction(&Instruction::LocalGet(g(slot)));
                        f.instruction(&Instruction::I64Store(ma0(3, (slot as u64) * 8)));
                    }
                }
            } else {
                emit_store_mem_only(&mut f);
            }

            // Push ctx + promoted regs for `call leaf_fn`
            match abi.ctx {
                CtxMode::FourCtx => {
                    f.instruction(&Instruction::LocalGet(0));
                    f.instruction(&Instruction::LocalGet(1));
                    f.instruction(&Instruction::LocalGet(2));
                    f.instruction(&Instruction::LocalGet(l_jl_loc));
                }
                CtxMode::OneCtxJl => {
                    f.instruction(&Instruction::LocalGet(l_jl_loc));
                }
                CtxMode::ZeroCtxNoBudget => {}
            }
            for (i, &slot) in leaf_prom.iter().enumerate() {
                if let Some(&loc) = reg_to_local.get(&slot) {
                    f.instruction(&Instruction::LocalGet(loc));
                } else {
                    f.instruction(&Instruction::LocalGet(l_x32));
                    f.instruction(&Instruction::I64Load(ma0(3, (slot as u64) * 8)));
                }
                if param_is_f64(i) {
                    f.instruction(&Instruction::F64ReinterpretI64);
                }
            }
            f.instruction(&Instruction::Call(leaf_fn));

            // Unpack multi-value returns from `leaf_fn`: `(ret_code_jl, leaf_prom...)`
            if !leaf_prom.is_empty() {
                for (i, &slot) in leaf_prom.iter().enumerate().rev() {
                    if ret_is_f64(i) {
                        f.instruction(&Instruction::I64ReinterpretF64);
                    }
                    if let Some(&loc) = reg_to_local.get(&slot) {
                        f.instruction(&Instruction::LocalSet(loc));
                    } else {
                        // Store returned reg if caller doesn't hold a local for it
                        f.instruction(&Instruction::LocalSet(l_tmp0));
                        f.instruction(&Instruction::LocalGet(l_x32));
                        f.instruction(&Instruction::LocalGet(l_tmp0));
                        f.instruction(&Instruction::I64Store(ma0(3, (slot as u64) * 8)));
                    }
                }
            }
            f.instruction(&Instruction::LocalTee(l_ret_tmp));
            f.instruction(&Instruction::I64Const(0xff));
            f.instruction(&Instruction::I64And);
            f.instruction(&Instruction::I64Const(71));
            f.instruction(&Instruction::I64Ne);
            f.instruction(&Instruction::If(BlockType::Empty));
            // Abnormal leaf exit (EV_BUDGET): unwind cleanly!
            if abi.callee_specialized {
                for &slot in &used_regs {
                    if prom.contains(&slot) || leaf_prom.contains(&slot) {
                        f.instruction(&Instruction::LocalGet(l_x32));
                        f.instruction(&Instruction::LocalGet(g(slot)));
                        f.instruction(&Instruction::I64Store(ma0(3, (slot as u64) * 8)));
                    }
                }
            }
            f.instruction(&Instruction::LocalGet(l_ret_tmp));
            if returns_regs {
                for (i, &slot) in prom.iter().enumerate() {
                    f.instruction(&Instruction::LocalGet(g(slot)));
                    if ret_is_f64(i) {
                        f.instruction(&Instruction::F64ReinterpretI64);
                    }
                }
            }
            f.instruction(&Instruction::Return);
            f.instruction(&Instruction::End);

            // Restore updated `l_jl` from leaf return
            if abi.ctx != CtxMode::ZeroCtxNoBudget {
                f.instruction(&Instruction::LocalGet(l_ret_tmp));
                f.instruction(&Instruction::I64Const(8));
                f.instruction(&Instruction::I64ShrU);
                f.instruction(&Instruction::LocalSet(l_jl_loc));
            }

            // Reload any `mem_only_regs` that `leaf_r` also modifies AND were NOT returned via `leaf_prom`
            let leaf_used = wl.region_regs(leaf_r);
            for &slot in &mem_only_regs {
                if leaf_used.contains(&slot) && !leaf_prom.contains(&slot) {
                    f.instruction(&Instruction::LocalGet(l_x32));
                    f.instruction(&Instruction::I64Load(ma0(3, (slot as u64) * 8)));
                    f.instruction(&Instruction::LocalSet(g(slot)));
                }
            }
            if abi.callee_specialized {
                for &slot in &used_regs {
                    if leaf_used.contains(&slot) && !leaf_prom.contains(&slot) && prom.contains(&slot)
                    {
                        f.instruction(&Instruction::LocalGet(l_x32));
                        f.instruction(&Instruction::I64Load(ma0(3, (slot as u64) * 8)));
                        f.instruction(&Instruction::LocalSet(g(slot)));
                    }
                }
            }

            // In R2: decrement loop counter `cnt_reg -= 1; if 0 -> done!`
            if r == 2 {
                f.instruction(&Instruction::LocalGet(g(cnt_reg)));
                f.instruction(&Instruction::I64Const(1));
                f.instruction(&Instruction::I64Sub);
                f.instruction(&Instruction::LocalTee(g(cnt_reg)));
                f.instruction(&Instruction::I64Eqz);
                f.instruction(&Instruction::If(BlockType::Empty));
                if abi.callee_specialized {
                    emit_store_all_used(&mut f);
                } else {
                    emit_store_mem_only(&mut f);
                }
                emit_return_exit(&mut f, 64); // CODE_DONE
                f.instruction(&Instruction::End);
                // If `cnt_reg` is not promoted, store decremented counter to mem 0 before chaining
                if !next_prom.contains(&cnt_reg) {
                    f.instruction(&Instruction::LocalGet(l_x32));
                    f.instruction(&Instruction::LocalGet(g(cnt_reg)));
                    f.instruction(&Instruction::I64Store(ma0(3, (cnt_reg as u64) * 8)));
                }
            }

            // In callee-specialized ABI, flush any modified reg in `prom` not taken by `next_prom`
            if abi.callee_specialized {
                for &slot in &used_regs {
                    if !next_prom.contains(&slot) && (prom.contains(&slot) || leaf_prom.contains(&slot))
                    {
                        f.instruction(&Instruction::LocalGet(l_x32));
                        f.instruction(&Instruction::LocalGet(g(slot)));
                        f.instruction(&Instruction::I64Store(ma0(3, (slot as u64) * 8)));
                    }
                }
            }

            // Direct `return_call next_fn(ctx..., next_prom...)`!
            match abi.ctx {
                CtxMode::FourCtx => {
                    f.instruction(&Instruction::LocalGet(0));
                    f.instruction(&Instruction::LocalGet(1));
                    f.instruction(&Instruction::LocalGet(2));
                    f.instruction(&Instruction::LocalGet(l_jl_loc));
                }
                CtxMode::OneCtxJl => {
                    f.instruction(&Instruction::LocalGet(l_jl_loc));
                }
                CtxMode::ZeroCtxNoBudget => {}
            }
            for (i, &slot) in next_prom.iter().enumerate() {
                if let Some(&loc) = reg_to_local.get(&slot) {
                    f.instruction(&Instruction::LocalGet(loc));
                } else {
                    f.instruction(&Instruction::LocalGet(l_x32));
                    f.instruction(&Instruction::I64Load(ma0(3, (slot as u64) * 8)));
                }
                if param_is_f64(i) {
                    f.instruction(&Instruction::F64ReinterpretI64);
                }
            }
            f.instruction(&Instruction::ReturnCall(next_fn));
        }

        f.instruction(&Instruction::End);
        code.function(&f);
    }

    m.section(&code);
    m.finish()
}

fn init_guest_memories(store: &mut Store<()>, mem0: &Memory, mem1: &Memory, iters: u64, wl: WorkloadKind) {
    // mem 0: kw_regs at offset 0 (32 * 8 = 256 bytes), irqp at offset 1024 (zero)
    let m0 = mem0.data_mut(&mut *store);
    m0[..2048].fill(0);
    for slot in 0..32u64 {
        let init_val: u64 = if (wl == WorkloadKind::ChessEval && slot == 22)
            || (wl != WorkloadKind::ChessEval && slot == 19)
        {
            iters
        } else if slot == 31 {
            0x0000_0000_0000_1000 // initial SP
        } else {
            0x1234_5678_0000_0000u64.wrapping_add(slot.wrapping_mul(0x0101_0101_0000_0011))
        };
        let off = (slot * 8) as usize;
        m0[off..off + 8].copy_from_slice(&init_val.to_le_bytes());
    }
    // mem 1: deterministic pseudo-random 16 KiB guest dataset + 16 KiB stack
    let m1 = mem1.data_mut(&mut *store);
    let mut s = 0xdead_beef_cafe_babeu64;
    for chunk in m1[..0x4000].chunks_exact_mut(8) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        chunk.copy_from_slice(&s.to_le_bytes());
    }
    m1[0x4000..0x8000].fill(0);
}

fn read_regs(store: &Store<()>, mem0: &Memory) -> [u64; 32] {
    let m0 = mem0.data(store);
    let mut out = [0u64; 32];
    for i in 0..32 {
        let off = i * 8;
        out[i] = u64::from_le_bytes(m0[off..off + 8].try_into().unwrap());
    }
    out
}

fn run_workload_benchmarks(eng: &Engine, dump_dir: &PathBuf) -> Result<String> {
    let workloads = [
        WorkloadKind::SqliteBtree,
        WorkloadKind::ChessEval,
        WorkloadKind::QuickjsInterp,
        WorkloadKind::JsonParse,
    ];
    let iters: u64 = 3_000_000; // 3M outer iters = 12M inter-region hops (6M return_call + 6M BL/RET call)!
    let total_hops = iters * 4;
    let rounds: usize = 9;
    let mut wl_json = Vec::new();

    for &wl in &workloads {
        let top8 = wl.pgo_top8();
        let configs = vec![
            AbiConfig {
                id: "baseline",
                label: "Baseline (4-ctx, K=0)",
                ctx: CtxMode::FourCtx,
                regs: vec![],
                hybrid_f64: false,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k4_4ctx",
                label: "RegABI K=4 (4-ctx, x0..x3)",
                ctx: CtxMode::FourCtx,
                regs: vec![0, 1, 2, 3],
                hybrid_f64: false,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k5_4ctx",
                label: "RegABI K=5 (4-ctx, x0..x3,sp)",
                ctx: CtxMode::FourCtx,
                regs: vec![0, 1, 2, 3, 31],
                hybrid_f64: false,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k5_1ctx",
                label: "RegABI K=5 (1-ctx, x0..x3,sp)",
                ctx: CtxMode::OneCtxJl,
                regs: vec![0, 1, 2, 3, 31],
                hybrid_f64: false,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k3_opt_1ctx_0sp",
                label: "RegABI K=3 PGO-Opt (1ctx,0spill)",
                ctx: CtxMode::OneCtxJl,
                regs: top8[..3].to_vec(),
                hybrid_f64: false,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k4_opt_0ctx_0sp",
                label: "RegABI K=4 PGO-Opt (0ctx,0spill)",
                ctx: CtxMode::ZeroCtxNoBudget,
                regs: top8[..4].to_vec(),
                hybrid_f64: false,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k5_opt_1ctx",
                label: "RegABI K=5 PGO-Opt (1-ctx)",
                ctx: CtxMode::OneCtxJl,
                regs: top8[..5].to_vec(),
                hybrid_f64: false,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k6_opt_0ctx",
                label: "RegABI K=6 PGO-Opt (0-ctx)",
                ctx: CtxMode::ZeroCtxNoBudget,
                regs: top8[..6].to_vec(),
                hybrid_f64: false,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k8_1ctx",
                label: "RegABI K=8 (1-ctx, x0..x7)",
                ctx: CtxMode::OneCtxJl,
                regs: vec![0, 1, 2, 3, 4, 5, 6, 7],
                hybrid_f64: false,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k9_1ctx",
                label: "RegABI K=9 (1-ctx, x0..x7,sp)",
                ctx: CtxMode::OneCtxJl,
                regs: vec![0, 1, 2, 3, 4, 5, 6, 7, 31],
                hybrid_f64: false,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k8_opt_1ctx",
                label: "RegABI K=8 PGO-Opt (1-ctx,i64)",
                ctx: CtxMode::OneCtxJl,
                regs: top8.to_vec(),
                hybrid_f64: false,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k8_opt_hyb_1ctx",
                label: "RegABI K=8 PGO-Hyb (3i+5f,0sp!)",
                ctx: CtxMode::OneCtxJl,
                regs: top8.to_vec(),
                hybrid_f64: true,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "k8_opt_hyb_0ctx",
                label: "RegABI K=8 PGO-Hyb (4i+4f,0sp!)",
                ctx: CtxMode::ZeroCtxNoBudget,
                regs: top8.to_vec(),
                hybrid_f64: true,
                callee_specialized: false,
                spec_cap: 0,
            },
            AbiConfig {
                id: "aapcs_spec_6",
                label: "Callee Live-Mask (max 6, 1-ctx)",
                ctx: CtxMode::OneCtxJl,
                regs: vec![],
                hybrid_f64: false,
                callee_specialized: true,
                spec_cap: 6,
            },
        ];

        // Compile all variants first
        struct Compiled {
            cfg: AbiConfig,
            wasm_bytes: usize,
            cwasm_bytes: usize,
            module: Module,
            times: Vec<f64>,
        }
        let mut compiled = Vec::new();
        for cfg in configs {
            let wasm = build_workload_wasm(wl, &cfg);
            let cwasm = eng.precompile_module(&wasm)?;
            // Dump representative artifacts for sqlite_btree_chain for objdump inspection & wasm-tools validation
            if wl == WorkloadKind::SqliteBtree {
                fs::write(dump_dir.join(format!("wl_sqlite_{}.wasm", cfg.id)), &wasm)?;
                fs::write(dump_dir.join(format!("wl_sqlite_{}.cwasm", cfg.id)), &cwasm)?;
            }
            let module = unsafe { Module::deserialize(eng, &cwasm)? };
            compiled.push(Compiled {
                cfg,
                wasm_bytes: wasm.len(),
                cwasm_bytes: cwasm.len(),
                module,
                times: Vec::with_capacity(rounds),
            });
        }

        // Strict Bit-Exact Parity Check (full run + mid-chain EV_BUDGET preemption!)
        let mut ref_full_ret = 0i64;
        let mut ref_full_regs = [0u64; 32];
        let mut ref_budget_ret = 0i64;
        let mut ref_budget_regs = [0u64; 32];

        for (ci, comp) in compiled.iter().enumerate() {
            let mut store = Store::new(eng, ());
            let mem0 = Memory::new(&mut store, WtMemoryType::new(4, Some(64))?)?;
            let mem1 = Memory::new(&mut store, WtMemoryType::new(4, Some(64))?)?;
            let inst = Instance::new(&mut store, &comp.module, &[Extern::Memory(mem0), Extern::Memory(mem1)])?;
            let f = inst.get_typed_func::<(i64, i64, i64, i64), i64>(&mut store, "f")?;

            // 1. Full completion parity (2000 iters)
            init_guest_memories(&mut store, &mem0, &mem1, 2000, wl);
            let ret = f.call(&mut store, (0, 2048, 1024, 1_000_000_000))?;
            let regs = read_regs(&store, &mem0);
            if ci == 0 {
                ref_full_ret = ret;
                ref_full_regs = regs;
            } else {
                if comp.cfg.ctx != CtxMode::ZeroCtxNoBudget {
                    assert_eq!(
                        ret, ref_full_ret,
                        "{} {} full ret mismatch: {:#x} vs {:#x}",
                        wl.name(),
                        comp.cfg.id,
                        ret,
                        ref_full_ret
                    );
                } else {
                    assert_eq!(ret & 0xff, 64, "{} {} zero-ctx exit code mismatch", wl.name(), comp.cfg.id);
                }
                assert_eq!(
                    regs, ref_full_regs,
                    "{} {} full kw_regs[0..32] mismatch!",
                    wl.name(),
                    comp.cfg.id
                );
            }

            // 2. Mid-chain EV_BUDGET preemption parity (budget = 1000 insns, stops inside R1/R2/R3!)
            if comp.cfg.ctx != CtxMode::ZeroCtxNoBudget {
                init_guest_memories(&mut store, &mem0, &mem1, 2000, wl);
                let bret = f.call(&mut store, (0, 2048, 1024, 1000))?;
                let bregs = read_regs(&store, &mem0);
                if ci == 0 {
                    ref_budget_ret = bret;
                    ref_budget_regs = bregs;
                    assert_eq!(bret & 0xff, 66, "expected CODE_DONE_STOP (66)");
                } else {
                    assert_eq!(
                        bret, ref_budget_ret,
                        "{} {} EV_BUDGET ret mismatch: {:#x} vs {:#x}",
                        wl.name(),
                        comp.cfg.id,
                        bret,
                        ref_budget_ret
                    );
                    assert_eq!(
                        bregs, ref_budget_regs,
                        "{} {} EV_BUDGET kw_regs[0..32] mismatch!",
                        wl.name(),
                        comp.cfg.id
                    );
                }
            }
        }

        // Interleaved timed rounds (eliminates thermal/frequency drift bias!)
        let mut stores = Vec::new();
        for comp in &compiled {
            let mut store = Store::new(eng, ());
            let mem0 = Memory::new(&mut store, WtMemoryType::new(4, Some(64))?)?;
            let mem1 = Memory::new(&mut store, WtMemoryType::new(4, Some(64))?)?;
            let inst = Instance::new(&mut store, &comp.module, &[Extern::Memory(mem0), Extern::Memory(mem1)])?;
            let f = inst.get_typed_func::<(i64, i64, i64, i64), i64>(&mut store, "f")?;
            // Warmup
            init_guest_memories(&mut store, &mem0, &mem1, 200_000, wl);
            let _ = f.call(&mut store, (0, 2048, 1024, 1_000_000_000_000))?;
            stores.push((store, mem0, mem1, f));
        }

        for r in 0..rounds {
            let order: Vec<usize> = if r % 2 == 0 {
                (0..compiled.len()).collect()
            } else {
                (0..compiled.len()).rev().collect()
            };
            for ci in order {
                let (store, mem0, mem1, f) = &mut stores[ci];
                init_guest_memories(store, mem0, mem1, iters, wl);
                let t0 = Instant::now();
                let ret = f.call(&mut *store, (0, 2048, 1024, 1_000_000_000_000))?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(ret & 0xff, 64);
                compiled[ci].times.push(ms);
            }
        }

        let base_ms = median(compiled[0].times.clone());
        let base_wasm = compiled[0].wasm_bytes as f64;
        println!(
            "\n=== PART 2: {} ({}M hops, 100% Bit-Exact Full + EV_BUDGET Parity PASS) ===",
            wl.name(),
            total_hops / 1_000_000
        );
        println!(
            "{:<32} | {:>9} | {:>8} | {:>8} | {:>9} | {:>10}",
            "ABI Variant", "Med(ms)", "ns/hop", "Speedup", "Wasm(B)", "cwasm(B)"
        );
        println!("{}", "-".repeat(92));

        let mut cfg_json = Vec::new();
        for comp in &compiled {
            let med_ms = median(comp.times.clone());
            let ns_hop = (med_ms * 1e6) / (total_hops as f64);
            let speedup = base_ms / med_ms;
            let wasm_delta_pct = 100.0 * ((comp.wasm_bytes as f64) - base_wasm) / base_wasm;
            println!(
                "{:<32} | {:>9.3} | {:>8.3} | {:>7.3}x | {:>5} ({:+5.1}%) | {:>10}",
                comp.cfg.label,
                med_ms,
                ns_hop,
                speedup,
                comp.wasm_bytes,
                wasm_delta_pct,
                comp.cwasm_bytes
            );
            cfg_json.push(format!(
                "{{\"id\":\"{}\",\"label\":\"{}\",\"median_ms\":{med_ms:.4},\"ns_per_hop\":{ns_hop:.4},\"speedup\":{speedup:.4},\"wasm_bytes\":{},\"wasm_delta_pct\":{wasm_delta_pct:.2},\"cwasm_bytes\":{}}}",
                comp.cfg.id, comp.cfg.label, comp.wasm_bytes, comp.cwasm_bytes
            ));
        }

        wl_json.push(format!(
            "{{\"workload\":\"{}\",\"total_hops\":{total_hops},\"parity_full\":true,\"parity_ev_budget\":true,\"variants\":[{}]}}",
            wl.name(),
            cfg_json.join(",")
        ));
    }

    Ok(format!("[{}]", wl_json.join(",")))
}

// =============================================================================
// PART 3: Arbitrary `.wasm` Compiler Helper (Real Promoted Super-Modules!)
// =============================================================================

fn compile_wasm_cli(in_path: &str, out_path: &str) -> Result<()> {
    let wasm = fs::read(in_path)?;
    let eng = build_engine(false)?;
    let t0 = Instant::now();
    let cwasm = eng.precompile_module(&wasm)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    fs::write(out_path, &cwasm)?;
    println!(
        "{{\"in\":\"{}\",\"out\":\"{}\",\"wasm_bytes\":{},\"cwasm_bytes\":{},\"compile_ms\":{:.3}}}",
        in_path,
        out_path,
        wasm.len(),
        cwasm.len(),
        ms
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 4 && args[1] == "--compile-wasm" {
        return compile_wasm_cli(&args[2], &args[3]);
    }

    let dump_dir = PathBuf::from(
        args.iter()
            .position(|a| a == "--dump-dir")
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
            .unwrap_or("/tmp/reg-abi-asm"),
    );
    fs::create_dir_all(&dump_dir)?;

    let json_out = args
        .iter()
        .position(|a| a == "--json-out")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| {
            "/Users/bigorangeqwq/projects/nanocell-labs/kwemu/tools/reg-abi/bench-report.json"
                .to_string()
        });

    let eng = build_engine(false)?;
    let probe_json = run_abi_ceiling_probes(&eng, &dump_dir)?;
    let wl_json = run_workload_benchmarks(&eng, &dump_dir)?;

    let full_json = format!(
        "{{\"wasmtime_version\":\"52.0.1\",\"opt_level\":\"Speed\",\"inlining\":false,\"probes\":{probe_json},\"workloads\":{wl_json}}}\n"
    );
    fs::write(&json_out, full_json)?;
    println!("\nWrote benchmark JSON to {json_out}");
    Ok(())
}
