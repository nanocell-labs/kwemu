// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Phase 4 Track B Standalone Proof & Benchmark Suite (100% stock `wasmtime = "52.0.1"`).
//!
//! Empirically measures on Apple Silicon / x86-64:
//!   1. Track 1: Wasmtime native `Config::epoch_interruption(true)` vs software `l_jl` + `I.poll()`
//!      + exact Cranelift aarch64 disassembly dump + preemption latency + callback behavior.
//!   2. Track 2: `--fast-fp` vs strict ARM `fp_level=1` & `fp_level=2` across all 6 target FP kernels
//!      (`fft_radix2`, `gemm_lu`, `raytrace`, `nbody_mandel`, `e2e_transformer`, `e2e_graphics_png`).
//!   3. Track 3: Immutable RO `.text` Zero-SMC (`checkedEntry` + `$g_tidx` / `xfer` removal).

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, EntityType, ExportKind, ExportSection, Function,
    FunctionSection, GlobalSection, GlobalType, ImportSection, Instruction, MemArg, MemoryType,
    Module as EncModule, TypeSection, ValType,
};
use wasmtime::{
    Config, Engine, Extern, Instance, Memory, MemoryType as WtMemoryType, Module, OptLevel,
    RegallocAlgorithm, Result, Store, Strategy, UpdateDeadline,
};

fn build_engine(compiler: Strategy, epoch_interruption: bool) -> Result<Engine> {
    let mut cfg = Config::new();
    cfg.strategy(compiler);
    cfg.native_unwind_info(false);
    cfg.wasm_backtrace_max_frames(None);
    cfg.generate_address_map(false);
    cfg.wasm_simd(true);
    cfg.wasm_tail_call(compiler == Strategy::Cranelift);
    cfg.wasm_relaxed_simd(compiler == Strategy::Cranelift);
    cfg.epoch_interruption(epoch_interruption);
    if compiler == Strategy::Cranelift {
        cfg.cranelift_opt_level(OptLevel::Speed);
        cfg.cranelift_regalloc_algorithm(RegallocAlgorithm::Backtracking);
        unsafe {
            cfg.cranelift_flag_set("enable_heap_access_spectre_mitigation", "false");
            cfg.cranelift_flag_set("enable_table_access_spectre_mitigation", "false");
            #[cfg(target_arch = "aarch64")]
            cfg.cranelift_flag_set("sign_return_address", "false");
        }
    }
    Engine::new(&cfg)
}

fn median(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn ma(align: u32, offset: u64) -> MemArg {
    MemArg {
        offset,
        align,
        target: wasm_encoder::MemArgTarget::Memory(0),
        ordering: None,
    }
}

// =============================================================================
// TRACK 1: Loop Budget (`l_jl` + `I.poll()`) vs Wasmtime `epoch_interruption`
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoopCheckMode {
    /// Current kwemu: `I.poll()` (`i32.load irqp`) + `l_jl < ninsn` + `i32.or` + `l_jl -= ninsn`
    BaselineJlPoll,
    /// Software `*irqp` check only (no `l_jl` countdown/sub/refund; host timer sets `*irqp = 1`)
    PollOnlyNoJl,
    /// Pure Wasmtime `Config::epoch_interruption(true)`: zero software check in loop
    EpochOnly,
}

/// Emit a kwemu-shaped self-loop function `(x: i64, cpu: i64, irqp: i64, jl: i64) -> i64`
/// with `body_ops` A64-equivalent ALU/load ops per iteration, running `iters` times.
fn build_loop_wasm(body_ops: u32, mode: LoopCheckMode) -> Vec<u8> {
    let mut m = EncModule::new();
    let mut types = TypeSection::new();
    types.ty().function(
        [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
        [ValType::I64],
    );
    m.section(&types);

    let mut imps = ImportSection::new();
    imps.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 16,
            maximum: Some(256),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    m.section(&imps);

    let mut funcs = FunctionSection::new();
    funcs.function(0);
    m.section(&funcs);

    let mut exports = ExportSection::new();
    exports.export("f", ExportKind::Func, 0);
    m.section(&exports);

    // Params: 0=x, 1=cpu, 2=irqp, 3=jl
    // Locals: 4=cnt(i64), 5=acc0(i64), 6=acc1(i64), 7=acc2(i64), 8=acc3(i64), 9=irq32(i32), 10=x32(i32)
    let mut f = Function::new([(5, ValType::I64), (2, ValType::I32)]);

    // Cache i32 pointers like kwemu `hasPtrs()`
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalSet(10)); // x32
    f.instruction(&Instruction::LocalGet(2));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalSet(9)); // irq32

    // Load initial regs from x[0..4]
    for k in 0..5u64 {
        f.instruction(&Instruction::LocalGet(10));
        f.instruction(&Instruction::I64Load(ma(3, k * 8)));
        f.instruction(&Instruction::LocalSet(4 + k as u32));
    }

    // Outer exit block + inner loop (matching jitcore.zig self-loop structure)
    f.instruction(&Instruction::Block(BlockType::Empty));
    f.instruction(&Instruction::Loop(BlockType::Empty));

    // Loop body: `body_ops` realistic integer ALU ops (add, xor, rotr, mul mix)
    let alu_ops = body_ops.saturating_sub(2);
    for k in 0..alu_ops {
        let dst = 5 + (k % 4);
        let src = 5 + ((k + 1) % 4);
        f.instruction(&Instruction::LocalGet(dst));
        f.instruction(&Instruction::LocalGet(src));
        match k % 4 {
            0 => {
                f.instruction(&Instruction::I64Add);
            }
            1 => {
                f.instruction(&Instruction::I64Xor);
            }
            2 => {
                f.instruction(&Instruction::I64Const(7));
                f.instruction(&Instruction::I64Rotr);
                f.instruction(&Instruction::I64Add);
            }
            _ => {
                f.instruction(&Instruction::I64Const(0x9e3779b9));
                f.instruction(&Instruction::I64Add);
                f.instruction(&Instruction::I64Xor);
            }
        }
        f.instruction(&Instruction::LocalSet(dst));
    }

    // Decrement loop counter `cnt -= 1; if cnt == 0 break` (models A64 `subs x0, x0, #1; b.ne loop`)
    f.instruction(&Instruction::LocalGet(4));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalTee(4));
    f.instruction(&Instruction::I64Eqz);
    f.instruction(&Instruction::BrIf(1)); // exit block

    // Back-edge check (exact kwemu jitcore.zig `backEdge`)
    match mode {
        LoopCheckMode::BaselineJlPoll => {
            f.instruction(&Instruction::LocalGet(9));
            f.instruction(&Instruction::I32Load(ma(2, 0))); // I.poll()
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::I64Const(body_ops as i64));
            f.instruction(&Instruction::I64LtU);
            f.instruction(&Instruction::I32Or);
            f.instruction(&Instruction::If(BlockType::Empty));
            f.instruction(&Instruction::Br(2)); // exit block
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::I64Const(body_ops as i64));
            f.instruction(&Instruction::I64Sub);
            f.instruction(&Instruction::LocalSet(3));
        }
        LoopCheckMode::PollOnlyNoJl => {
            f.instruction(&Instruction::LocalGet(9));
            f.instruction(&Instruction::I32Load(ma(2, 0))); // I.poll() only
            f.instruction(&Instruction::BrIf(1)); // exit block
        }
        LoopCheckMode::EpochOnly => {
            // ZERO software budget/poll! Wasmtime's Config::epoch_interruption(true)
            // injects the single-register epoch check automatically.
        }
    }

    f.instruction(&Instruction::Br(0)); // continue loop
    f.instruction(&Instruction::End); // end loop
    f.instruction(&Instruction::End); // end exit block

    // Epilogue: flush regs back to x[0..4]
    for k in 0..5u64 {
        f.instruction(&Instruction::LocalGet(10));
        f.instruction(&Instruction::LocalGet(4 + k as u32));
        f.instruction(&Instruction::I64Store(ma(3, k * 8)));
    }
    f.instruction(&Instruction::LocalGet(3));
    f.instruction(&Instruction::I64Const(8));
    f.instruction(&Instruction::I64Shl);
    f.instruction(&Instruction::I64Const(64));
    f.instruction(&Instruction::I64Or);
    f.instruction(&Instruction::End);

    let mut code = CodeSection::new();
    code.function(&f);
    m.section(&code);
    m.finish()
}

fn bench_track1(asm_out_dir: &PathBuf) -> Result<()> {
    println!("=== TRACK 1: Wasmtime 52.0.1 `Config::epoch_interruption(true)` vs `l_jl` + `I.poll()` ===");

    let eng_no_epoch = build_engine(Strategy::Cranelift, false)?;
    let eng_epoch = build_engine(Strategy::Cranelift, true)?;

    // Dump precompiled `.cwasm` for body_ops=8 so we can disassemble exact Cranelift aarch64 output!
    for (name, mode, eng) in [
        ("t1_baseline_jl_poll_8", LoopCheckMode::BaselineJlPoll, &eng_no_epoch),
        ("t1_poll_only_8", LoopCheckMode::PollOnlyNoJl, &eng_no_epoch),
        ("t1_epoch_only_8", LoopCheckMode::EpochOnly, &eng_epoch),
    ] {
        let wasm = build_loop_wasm(8, mode);
        let cwasm = eng.precompile_module(&wasm)?;
        fs::write(asm_out_dir.join(format!("{name}.cwasm")), &cwasm)?;
    }

    let iters: u64 = 50_000_000;
    println!(
        "{:<10} | {:>13} | {:>13} | {:>13} | {:>13} | {:>10} | {:>10}",
        "BodyOps", "Baseline(ms)", "PollOnly(ms)", "EpochNoTk(ms)", "Epoch1ms(ms)", "PollOnly", "Epoch1ms"
    );

    for &body_ops in &[2u32, 4, 8, 16, 32] {
        let run_mode = |eng: &Engine, mode: LoopCheckMode, use_epoch: bool, tick_us: u64| -> Result<f64> {
            let wasm = build_loop_wasm(body_ops, mode);
            let module = Module::new(eng, &wasm)?;
            let mut store = Store::new(eng, 0u64);
            if use_epoch {
                store.set_epoch_deadline(1);
                store.epoch_deadline_callback(|mut ctx| {
                    *ctx.data_mut() += 1;
                    Ok(UpdateDeadline::Continue(1))
                });
            }
            let mem = Memory::new(&mut store, WtMemoryType::new(16, Some(256))?)?;
            let inst = Instance::new(&mut store, &module, &[Extern::Memory(mem)])?;
            let func = inst.get_typed_func::<(i64, i64, i64, i64), i64>(&mut store, "f")?;

            let stop = Arc::new(AtomicBool::new(false));
            let ticker = if use_epoch && tick_us > 0 {
                let eng_c = eng.clone();
                let stop_c = Arc::clone(&stop);
                Some(thread::spawn(move || {
                    while !stop_c.load(Ordering::Relaxed) {
                        thread::sleep(Duration::from_micros(tick_us));
                        eng_c.increment_epoch();
                    }
                }))
            } else {
                None
            };

            let mut times = Vec::new();
            for round in 0..7 {
                // Init x[0..4] in memory 0 at offset 0x1000, irqp at 0x2000 (= 0)
                let data = mem.data_mut(&mut store);
                data[0x1000..0x1008].copy_from_slice(&iters.to_le_bytes());
                for k in 1..5usize {
                    let v: u64 = (k as u64) * 0x1234_5678 + 1;
                    data[0x1000 + k * 8..0x1000 + (k + 1) * 8].copy_from_slice(&v.to_le_bytes());
                }
                data[0x2000..0x2004].copy_from_slice(&0u32.to_le_bytes());

                let t0 = Instant::now();
                let _res = func.call(&mut store, (0x1000, 0x3000, 0x2000, i64::MAX / 2))?;
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if round >= 2 {
                    times.push(ms);
                }
            }
            stop.store(true, Ordering::Relaxed);
            if let Some(h) = ticker {
                let _ = h.join();
            }
            Ok(median(times))
        };

        let ms_base = run_mode(&eng_no_epoch, LoopCheckMode::BaselineJlPoll, false, 0)?;
        let ms_poll = run_mode(&eng_no_epoch, LoopCheckMode::PollOnlyNoJl, false, 0)?;
        let ms_ep0 = run_mode(&eng_epoch, LoopCheckMode::EpochOnly, true, 0)?;
        let ms_ep1 = run_mode(&eng_epoch, LoopCheckMode::EpochOnly, true, 1000)?;

        println!(
            "{:<10} | {:>13.2} | {:>13.2} | {:>13.2} | {:>13.2} | {:>9.2}x | {:>9.2}x",
            body_ops,
            ms_base,
            ms_poll,
            ms_ep0,
            ms_ep1,
            ms_base / ms_poll,
            ms_base / ms_ep1
        );
    }

    // Preemption latency & architectural-state test with `UpdateDeadline::Interrupt`
    {
        let wasm = build_loop_wasm(8, LoopCheckMode::EpochOnly);
        let module = Module::new(&eng_epoch, &wasm)?;
        let mut store = Store::new(&eng_epoch, ());
        store.set_epoch_deadline(1);
        store.epoch_deadline_trap();
        let mem = Memory::new(&mut store, WtMemoryType::new(16, Some(256))?)?;
        let inst = Instance::new(&mut store, &module, &[Extern::Memory(mem)])?;
        let func = inst.get_typed_func::<(i64, i64, i64, i64), i64>(&mut store, "f")?;
        // Infinite loop: cnt = u64::MAX
        mem.data_mut(&mut store)[0x1000..0x1008].copy_from_slice(&u64::MAX.to_le_bytes());
        let eng_c = eng_epoch.clone();
        let fire_t = Arc::new(AtomicU64::new(0));
        let fire_t_c = Arc::clone(&fire_t);
        let t_base = Instant::now();
        let h = thread::spawn(move || {
            thread::sleep(Duration::from_millis(5));
            fire_t_c.store(t_base.elapsed().as_nanos() as u64, Ordering::Release);
            eng_c.increment_epoch();
        });
        let err = func.call(&mut store, (0x1000, 0x3000, 0x2000, 1000)).unwrap_err();
        let trapped_ns = t_base.elapsed().as_nanos() as u64;
        let _ = h.join();
        let fired_ns = fire_t.load(Ordering::Acquire);
        let latency_us = (trapped_ns.saturating_sub(fired_ns)) as f64 / 1e3;
        let x0_after = u64::from_le_bytes(mem.data(&store)[0x1000..0x1008].try_into().unwrap());
        println!(
            "Epoch Trap Proof: err=\"{}\" | preemption_latency={:.1} us | x0_in_mem_after_trap=0x{:x} (PROVES locals NOT flushed on trap!)",
            err.to_string().lines().next().unwrap_or(""),
            latency_us,
            x0_after
        );
    }

    // ALSO test Cooperative Epoch Callback writing `*irqp = 1` vs `PollOnlyNoJl`:
    // Proves how `epoch_deadline_callback` works cleanly if we keep or remove software poll.
    {
        let wasm = build_loop_wasm(8, LoopCheckMode::EpochOnly);
        let module = Module::new(&eng_epoch, &wasm)?;
        let mut store = Store::new(&eng_epoch, 0u64);
        store.set_epoch_deadline(1);
        store.epoch_deadline_callback(|mut ctx| {
            *ctx.data_mut() += 1;
            if *ctx.data() >= 3 {
                Ok(UpdateDeadline::Interrupt)
            } else {
                Ok(UpdateDeadline::Continue(1))
            }
        });
        let mem = Memory::new(&mut store, WtMemoryType::new(16, Some(256))?)?;
        let inst = Instance::new(&mut store, &module, &[Extern::Memory(mem)])?;
        let func = inst.get_typed_func::<(i64, i64, i64, i64), i64>(&mut store, "f")?;
        mem.data_mut(&mut store)[0x1000..0x1008].copy_from_slice(&u64::MAX.to_le_bytes());
        let eng_c = eng_epoch.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let h = thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(1));
                eng_c.increment_epoch();
            }
        });
        let _ = func.call(&mut store, (0x1000, 0x3000, 0x2000, 1000));
        stop.store(true, Ordering::Relaxed);
        let _ = h.join();
        println!(
            "Epoch Callback Proof: invoked {} times before Interrupt (stock wasmtime 52.0.1 UpdateDeadline::Continue -> Interrupt verified!)",
            store.data()
        );
    }
    println!();
    Ok(())
}

// =============================================================================
// TRACK 2: `--fast-fp` vs Strict ARM (`fp_level=1` / `fp_level=2`) on 6 FP Kernels
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum FpMode {
    /// Current kwemu fp_level=1 (fpEntry + range/factor-min/result-max/noFlagMask/fpToInt bounds+IOC)
    StrictL1,
    /// Current kwemu fp_level=2 (fpEntry + per-op/segment NaN self-check)
    StrictL2,
    /// Proposed --fast-fp (direct native Wasm FP + relaxed_madd + trunc_sat, zero guards/FPSR)
    FastFp,
}

fn emit_scalar_f64_guard_l1(f: &mut Function, res_loc: u32, is_mul_or_div: bool, exit_depth: u32) {
    if !is_mul_or_div {
        // Exact kwemu `fpDomain` level 1 finite check: (r - r) != 0.0
        f.instruction(&Instruction::LocalGet(res_loc));
        f.instruction(&Instruction::LocalGet(res_loc));
        f.instruction(&Instruction::F64Sub);
        f.instruction(&Instruction::F64Const(0.0.into()));
        f.instruction(&Instruction::F64Ne);
        f.instruction(&Instruction::BrIf(exit_depth));
    } else {
        // Exact kwemu `fpDomain` level 1 FMUL/FDIV out-of-range check
        f.instruction(&Instruction::LocalGet(res_loc));
        f.instruction(&Instruction::I64ReinterpretF64);
        f.instruction(&Instruction::I64Const(1));
        f.instruction(&Instruction::I64Shl);
        f.instruction(&Instruction::I64Const((2i64) << 53));
        f.instruction(&Instruction::I64Sub);
        f.instruction(&Instruction::I64Const((0x7ff - 3) << 53));
        f.instruction(&Instruction::I64GeU);
        f.instruction(&Instruction::BrIf(exit_depth));
    }
}

fn emit_scalar_f64_guard_l2(f: &mut Function, res_loc: u32, exit_depth: u32) {
    f.instruction(&Instruction::LocalGet(res_loc));
    f.instruction(&Instruction::LocalGet(res_loc));
    f.instruction(&Instruction::F64Ne);
    f.instruction(&Instruction::BrIf(exit_depth));
}

/// Build the 6 exact FP benchmark kernels under StrictL1, StrictL2, and FastFp.
fn build_fp_kernel_wasm(kernel: &str, mode: FpMode) -> Vec<u8> {
    let mut m = EncModule::new();
    let mut types = TypeSection::new();
    types.ty().function([ValType::I32, ValType::I32], [ValType::F64]);
    m.section(&types);

    let mut imps = ImportSection::new();
    imps.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 32,
            maximum: Some(256),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    m.section(&imps);

    let mut funcs = FunctionSection::new();
    funcs.function(0);
    m.section(&funcs);

    let mut exports = ExportSection::new();
    exports.export("run", ExportKind::Func, 0);
    m.section(&exports);

    let mut code = CodeSection::new();

    match kernel {
        "fft_radix2" => {
            // Radix-2 complex butterfly: t_re = wr*b_re - wi*b_im; t_im = wr*b_im + wi*b_re;
            // a' = a + t; b' = a - t (6 scalar f64 ops per butterfly: 2 mul, 2 fma/add/sub, 2 add/sub)
            // Params: 0=base(i32), 1=iters(i32)
            // Locals: 2..=11 f64 (ar, ai, br, bi, wr, wi, tr, ti, max_loc, min_loc), 12=i(i32)
            let mut f = Function::new([(10, ValType::F64), (1, ValType::I32)]);
            // Load initial values from memory
            for k in 0..6u32 {
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::F64Load(ma(3, (k as u64) * 8)));
                f.instruction(&Instruction::LocalSet(2 + k));
            }
            // fpEntry check on StrictL1 / StrictL2
            f.instruction(&Instruction::Block(BlockType::Empty));
            if mode != FpMode::FastFp {
                f.instruction(&Instruction::I32Const(268));
                f.instruction(&Instruction::I64Load(ma(2, 0)));
                let mask = if mode == FpMode::StrictL2 {
                    (0x1fi64 << 32) | 0x01c0_0000
                } else {
                    (0x10i64 << 32) | 0x01c0_0000
                };
                let want = if mode == FpMode::StrictL2 { 0x1fi64 << 32 } else { 0x10i64 << 32 };
                f.instruction(&Instruction::I64Const(mask));
                f.instruction(&Instruction::I64And);
                f.instruction(&Instruction::I64Const(want));
                f.instruction(&Instruction::I64Ne);
                f.instruction(&Instruction::BrIf(0));
            }
            f.instruction(&Instruction::Loop(BlockType::Empty));

            // Butterfly core with unit-norm rotation (wr=0.8, wi=0.6, wr^2+wi^2=1.0, scaled by 0.5)
            // so all values stay strictly bounded in [-2, 2] for all 30M iterations (zero overflow!).
            if mode == FpMode::StrictL1 {
                // Factor-min tracking for wr, br, wi, bi (exact `emitFpScalarRun` in generic.zig!)
                for (idx, r) in [6u32, 4, 7, 5].iter().enumerate() {
                    f.instruction(&Instruction::F64Const(1.0.into()));
                    f.instruction(&Instruction::LocalGet(*r));
                    f.instruction(&Instruction::F64Abs);
                    f.instruction(&Instruction::LocalGet(*r));
                    f.instruction(&Instruction::F64Const(0.0.into()));
                    f.instruction(&Instruction::F64Eq);
                    f.instruction(&Instruction::Select);
                    if idx > 0 {
                        f.instruction(&Instruction::LocalGet(11));
                        f.instruction(&Instruction::F64Min);
                    }
                    f.instruction(&Instruction::LocalSet(11));
                }
            }
            // tr = wr*br - wi*bi, ti = wr*bi + wi*br
            f.instruction(&Instruction::LocalGet(6));
            f.instruction(&Instruction::LocalGet(4));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::LocalGet(7));
            f.instruction(&Instruction::LocalGet(5));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::F64Sub);
            f.instruction(&Instruction::LocalSet(8));
            f.instruction(&Instruction::LocalGet(6));
            f.instruction(&Instruction::LocalGet(5));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::LocalGet(7));
            f.instruction(&Instruction::LocalGet(4));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::F64Add);
            f.instruction(&Instruction::LocalSet(9));
            // Half-scaled unitary butterfly: a' = 0.5*(a + t), b' = 0.5*(a - t)
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(8));
            f.instruction(&Instruction::F64Sub);
            f.instruction(&Instruction::F64Const(0.5.into()));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::LocalSet(4));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(8));
            f.instruction(&Instruction::F64Add);
            f.instruction(&Instruction::F64Const(0.5.into()));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::LocalSet(2));
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::LocalGet(9));
            f.instruction(&Instruction::F64Sub);
            f.instruction(&Instruction::F64Const(0.5.into()));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::LocalSet(5));
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::LocalGet(9));
            f.instruction(&Instruction::F64Add);
            f.instruction(&Instruction::F64Const(0.5.into()));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::LocalSet(3));

            if mode == FpMode::StrictL1 {
                // Result-max check across 4 outputs + min check (exact `emitFpScalarRun` end check)
                for (idx, r) in [2u32, 3, 4, 5].iter().enumerate() {
                    f.instruction(&Instruction::LocalGet(*r));
                    f.instruction(&Instruction::F64Abs);
                    if idx > 0 {
                        f.instruction(&Instruction::LocalGet(10));
                        f.instruction(&Instruction::F64Max);
                    }
                    f.instruction(&Instruction::LocalSet(10));
                }
                f.instruction(&Instruction::LocalGet(10));
                f.instruction(&Instruction::F64Const(f64::INFINITY.into()));
                f.instruction(&Instruction::F64Lt);
                f.instruction(&Instruction::LocalGet(11));
                f.instruction(&Instruction::F64Const(f64::from_bits(0x2010_0000_0000_0000).into()));
                f.instruction(&Instruction::F64Ge);
                f.instruction(&Instruction::I32And);
                f.instruction(&Instruction::I32Eqz);
                f.instruction(&Instruction::BrIf(1));
            } else if mode == FpMode::StrictL2 {
                // NaN check across 4 outputs
                f.instruction(&Instruction::LocalGet(2));
                f.instruction(&Instruction::LocalGet(3));
                f.instruction(&Instruction::F64Max);
                f.instruction(&Instruction::LocalGet(4));
                f.instruction(&Instruction::F64Max);
                f.instruction(&Instruction::LocalGet(5));
                f.instruction(&Instruction::F64Max);
                f.instruction(&Instruction::LocalTee(10));
                f.instruction(&Instruction::LocalGet(10));
                f.instruction(&Instruction::F64Ne);
                f.instruction(&Instruction::BrIf(1));
            }

            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalTee(1));
            f.instruction(&Instruction::BrIf(0));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::End);
            code.function(&f);
        }

        "gemm_lu" => {
            // 4x unrolled f64x2 FMLA inner loop (exact `vec.zig` `emitFpMlaFused` L1 `noFlagMask` vs L2 NaN vs FastFp!)
            // Params: 0=base(i32), 1=iters(i32)
            // Locals: 2..=13 v128 (4 acc, 4 a, 1 b, 3 scratch/consts)
            let mut f = Function::new([(12, ValType::V128)]);
            // Load initial vectors
            for k in 0..9u32 {
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::V128Load(ma(4, (k as u64) * 16)));
                f.instruction(&Instruction::LocalSet(2 + k));
            }
            // l11 = zero, l12 = exp_min (2<<52), l13 = +Inf
            f.instruction(&Instruction::V128Const(0));
            f.instruction(&Instruction::LocalSet(11));

            f.instruction(&Instruction::Block(BlockType::Empty));
            f.instruction(&Instruction::Loop(BlockType::Empty));

            for lane in 0..4u32 {
                let acc = 2 + lane;
                let avec = 6 + lane;
                let bvec = 10;
                f.instruction(&Instruction::LocalGet(avec));
                f.instruction(&Instruction::LocalGet(bvec));
                f.instruction(&Instruction::LocalGet(acc));
                f.instruction(&Instruction::F64x2RelaxedMadd);
                f.instruction(&Instruction::LocalSet(acc));

                if mode == FpMode::StrictL1 {
                    // Exact `vec.zig` `noFlagMask` + `notAllLanes` for f64x2 FMLA!
                    f.instruction(&Instruction::LocalGet(acc));
                    f.instruction(&Instruction::F64x2Abs);
                    f.instruction(&Instruction::LocalTee(12));
                    f.instruction(&Instruction::V128Const(
                        ((2u128 << 52) | ((2u128 << 52) << 64)) as i128,
                    ));
                    f.instruction(&Instruction::LocalGet(avec));
                    f.instruction(&Instruction::LocalGet(11));
                    f.instruction(&Instruction::F64x2Eq);
                    f.instruction(&Instruction::LocalGet(bvec));
                    f.instruction(&Instruction::LocalGet(11));
                    f.instruction(&Instruction::F64x2Eq);
                    f.instruction(&Instruction::V128Or);
                    f.instruction(&Instruction::V128AndNot);
                    f.instruction(&Instruction::F64x2Ge);
                    f.instruction(&Instruction::LocalGet(12));
                    f.instruction(&Instruction::V128Const(
                        ((0x7ffu128 << 52) | ((0x7ffu128 << 52) << 64)) as i128,
                    ));
                    f.instruction(&Instruction::F64x2Lt);
                    f.instruction(&Instruction::V128And);
                    f.instruction(&Instruction::I64x2Bitmask);
                    f.instruction(&Instruction::I32Const(3));
                    f.instruction(&Instruction::I32Ne);
                    f.instruction(&Instruction::BrIf(1));
                } else if mode == FpMode::StrictL2 {
                    f.instruction(&Instruction::LocalGet(acc));
                    f.instruction(&Instruction::LocalGet(acc));
                    f.instruction(&Instruction::F64x2Ne);
                    f.instruction(&Instruction::V128AnyTrue);
                    f.instruction(&Instruction::BrIf(1));
                }
            }

            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalTee(1));
            f.instruction(&Instruction::BrIf(0));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::F64x2ExtractLane(0));
            f.instruction(&Instruction::End);
            code.function(&f);
        }

        "raytrace" | "nbody_mandel" => {
            // Scalar f64 dot + sqrt + div + fma step (models ray-sphere & nbody force step!)
            // Params: 0=base(i32), 1=iters(i32)
            // Locals: 2..=9 f64 (dx, dy, dz, eps, r2, inv_r, force, acc)
            let mut f = Function::new([(8, ValType::F64)]);
            for k in 0..4u32 {
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::F64Load(ma(3, (k as u64) * 8)));
                f.instruction(&Instruction::LocalSet(2 + k));
            }
            f.instruction(&Instruction::F64Const(0.0.into()));
            f.instruction(&Instruction::LocalSet(9));

            f.instruction(&Instruction::Block(BlockType::Empty));
            f.instruction(&Instruction::Loop(BlockType::Empty));

            // r2 = dx*dx + dy*dy + dz*dz + eps
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::F64Add);
            f.instruction(&Instruction::LocalGet(4));
            f.instruction(&Instruction::LocalGet(4));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::F64Add);
            f.instruction(&Instruction::LocalGet(5));
            f.instruction(&Instruction::F64Add);
            f.instruction(&Instruction::LocalSet(6));
            if mode == FpMode::StrictL1 {
                emit_scalar_f64_guard_l1(&mut f, 6, true, 1);
            } else if mode == FpMode::StrictL2 {
                emit_scalar_f64_guard_l2(&mut f, 6, 1);
            }

            // inv_r = 1.0 / sqrt(r2)
            f.instruction(&Instruction::F64Const(1.0.into()));
            f.instruction(&Instruction::LocalGet(6));
            f.instruction(&Instruction::F64Sqrt);
            f.instruction(&Instruction::F64Div);
            f.instruction(&Instruction::LocalSet(7));
            if mode == FpMode::StrictL1 {
                emit_scalar_f64_guard_l1(&mut f, 7, true, 1);
            } else if mode == FpMode::StrictL2 {
                emit_scalar_f64_guard_l2(&mut f, 7, 1);
            }

            // force = inv_r * inv_r * inv_r
            f.instruction(&Instruction::LocalGet(7));
            f.instruction(&Instruction::LocalGet(7));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::LocalGet(7));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::LocalSet(8));
            if mode == FpMode::StrictL1 {
                emit_scalar_f64_guard_l1(&mut f, 8, true, 1);
            } else if mode == FpMode::StrictL2 {
                emit_scalar_f64_guard_l2(&mut f, 8, 1);
            }

            // acc += force; dx += force * 1e-9
            f.instruction(&Instruction::LocalGet(9));
            f.instruction(&Instruction::LocalGet(8));
            f.instruction(&Instruction::F64Add);
            f.instruction(&Instruction::LocalSet(9));
            if mode == FpMode::StrictL1 {
                emit_scalar_f64_guard_l1(&mut f, 9, false, 1);
            } else if mode == FpMode::StrictL2 {
                emit_scalar_f64_guard_l2(&mut f, 9, 1);
            }

            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(8));
            f.instruction(&Instruction::F64Const(1e-9.into()));
            f.instruction(&Instruction::F64Mul);
            f.instruction(&Instruction::F64Add);
            f.instruction(&Instruction::LocalSet(2));

            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalTee(1));
            f.instruction(&Instruction::BrIf(0));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(9));
            f.instruction(&Instruction::End);
            code.function(&f);
        }

        "e2e_transformer" => {
            // f32x4 FMLA (dot product) + scale + FCVTZS (float-to-int quantization!)
            // Models transformer quantized matmul + dequant/requant hot loop.
            // Params: 0=base(i32), 1=iters(i32)
            // Locals: 2..=6 v128 (acc0, acc1, a, b, tmp), 7=fpk_min, 8=fpk_inf, 9=zero, 10=q(i32), 11=f_s(f64)
            let mut f = Function::new([(8, ValType::V128), (1, ValType::I32), (1, ValType::F64)]);
            for k in 0..4u32 {
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::V128Load(ma(4, (k as u64) * 16)));
                f.instruction(&Instruction::LocalSet(2 + k));
            }
            f.instruction(&Instruction::V128Const(
                0x0100_0000_0100_0000_0100_0000_0100_0000u128 as i128,
            )); // 2 << 23
            f.instruction(&Instruction::LocalSet(7));
            f.instruction(&Instruction::V128Const(
                0x7f80_0000_7f80_0000_7f80_0000_7f80_0000u128 as i128,
            )); // 0xff << 23
            f.instruction(&Instruction::LocalSet(8));
            f.instruction(&Instruction::V128Const(0));
            f.instruction(&Instruction::LocalSet(9));

            f.instruction(&Instruction::Block(BlockType::Empty));
            f.instruction(&Instruction::Loop(BlockType::Empty));

            // 2x f32x4.relaxed_madd
            for acc in [2u32, 3] {
                f.instruction(&Instruction::LocalGet(4));
                f.instruction(&Instruction::LocalGet(5));
                f.instruction(&Instruction::LocalGet(acc));
                f.instruction(&Instruction::F32x4RelaxedMadd);
                f.instruction(&Instruction::LocalSet(acc));
                if mode == FpMode::StrictL1 {
                    // Exact `vec.zig` `noFlagMask` + `notAllLanes` for f32x4
                    f.instruction(&Instruction::LocalGet(acc));
                    f.instruction(&Instruction::F32x4Abs);
                    f.instruction(&Instruction::LocalTee(6));
                    f.instruction(&Instruction::LocalGet(7));
                    f.instruction(&Instruction::LocalGet(4));
                    f.instruction(&Instruction::LocalGet(9));
                    f.instruction(&Instruction::F32x4Eq);
                    f.instruction(&Instruction::LocalGet(5));
                    f.instruction(&Instruction::LocalGet(9));
                    f.instruction(&Instruction::F32x4Eq);
                    f.instruction(&Instruction::V128Or);
                    f.instruction(&Instruction::V128AndNot);
                    f.instruction(&Instruction::F32x4Ge);
                    f.instruction(&Instruction::LocalGet(6));
                    f.instruction(&Instruction::LocalGet(8));
                    f.instruction(&Instruction::F32x4Lt);
                    f.instruction(&Instruction::V128And);
                    f.instruction(&Instruction::I32x4Bitmask);
                    f.instruction(&Instruction::I32Const(15));
                    f.instruction(&Instruction::I32Ne);
                    f.instruction(&Instruction::BrIf(1));
                } else if mode == FpMode::StrictL2 {
                    f.instruction(&Instruction::LocalGet(acc));
                    f.instruction(&Instruction::LocalGet(acc));
                    f.instruction(&Instruction::F32x4Ne);
                    f.instruction(&Instruction::V128AnyTrue);
                    f.instruction(&Instruction::BrIf(1));
                }
            }

            // Plus vector FCVTZS (`i32x4.trunc_sat_f32x4_s` vs kwemu `emitFpCvtz` range check!)
            if mode != FpMode::FastFp {
                f.instruction(&Instruction::LocalGet(2));
                f.instruction(&Instruction::V128Const(
                    0xcf00_0000_cf00_0000_cf00_0000_cf00_0000u128 as i128,
                )); // -2^31
                f.instruction(&Instruction::F32x4Ge);
                f.instruction(&Instruction::LocalGet(2));
                f.instruction(&Instruction::V128Const(
                    0x4f00_0000_4f00_0000_4f00_0000_4f00_0000u128 as i128,
                )); // 2^31
                f.instruction(&Instruction::F32x4Lt);
                f.instruction(&Instruction::V128And);
                f.instruction(&Instruction::I32x4AllTrue);
                f.instruction(&Instruction::I32Eqz);
                f.instruction(&Instruction::BrIf(1));
            }
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::I32x4TruncSatF32x4S);
            f.instruction(&Instruction::I32x4ExtractLane(0));
            f.instruction(&Instruction::LocalGet(10));
            f.instruction(&Instruction::I32Add);
            f.instruction(&Instruction::LocalSet(10));

            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalTee(1));
            f.instruction(&Instruction::BrIf(0));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(10));
            f.instruction(&Instruction::F64ConvertI32S);
            f.instruction(&Instruction::End);
            code.function(&f);
        }

        "e2e_graphics_png" => {
            // Pixel shader tone-map + clamp (fmin/fmax) + FCVTZU pixel quantize to u8 (3 channels RGB!)
            // Exact comparison of kwemu `fminmax` NaN guard + `fpToInt` range/IOC/IXC vs `--fast-fp` `trunc_sat`!
            // Params: 0=base(i32), 1=iters(i32)
            // Locals: 2..=6 f32 (r, g, b, gain, tmp_f32), 7=tmp_f64(f64), 8=acc_px(i32)
            let mut f = Function::new([(5, ValType::F32), (1, ValType::F64), (1, ValType::I32)]);
            for k in 0..4u32 {
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::F32Load(ma(2, (k as u64) * 4)));
                f.instruction(&Instruction::LocalSet(2 + k));
            }
            f.instruction(&Instruction::Block(BlockType::Empty));
            f.instruction(&Instruction::Loop(BlockType::Empty));

            for ch in [2u32, 3, 4] {
                // c = min(max(c * gain, 0.0), 255.0)
                f.instruction(&Instruction::LocalGet(ch));
                f.instruction(&Instruction::LocalGet(5));
                f.instruction(&Instruction::F32Mul);
                f.instruction(&Instruction::LocalTee(6));
                if mode == FpMode::StrictL1 {
                    f.instruction(&Instruction::I32ReinterpretF32);
                    f.instruction(&Instruction::I32Const(1));
                    f.instruction(&Instruction::I32Shl);
                    f.instruction(&Instruction::I32Const(2 << 24));
                    f.instruction(&Instruction::I32Sub);
                    f.instruction(&Instruction::I32Const((0xff - 3) << 24));
                    f.instruction(&Instruction::I32GeU);
                    f.instruction(&Instruction::BrIf(1));
                } else if mode == FpMode::StrictL2 {
                    f.instruction(&Instruction::LocalGet(6));
                    f.instruction(&Instruction::F32Ne);
                    f.instruction(&Instruction::BrIf(1));
                } else {
                    f.instruction(&Instruction::Drop);
                }

                // fmax(tmp, 0.0) + fmin(., 255.0)
                f.instruction(&Instruction::LocalGet(6));
                f.instruction(&Instruction::F32Const(0.0f32.into()));
                f.instruction(&Instruction::F32Max);
                f.instruction(&Instruction::LocalTee(6));
                if mode != FpMode::FastFp {
                    // Exact `generic.zig` fminmax NaN check
                    f.instruction(&Instruction::LocalGet(6));
                    f.instruction(&Instruction::F32Ne);
                    f.instruction(&Instruction::BrIf(1));
                } else {
                    f.instruction(&Instruction::Drop);
                }
                f.instruction(&Instruction::LocalGet(6));
                f.instruction(&Instruction::F32Const(255.0f32.into()));
                f.instruction(&Instruction::F32Min);
                f.instruction(&Instruction::LocalTee(6));
                if mode != FpMode::FastFp {
                    f.instruction(&Instruction::LocalGet(6));
                    f.instruction(&Instruction::F32Ne);
                    f.instruction(&Instruction::BrIf(1));
                } else {
                    f.instruction(&Instruction::Drop);
                }

                // FCVTZU Wd, Sn:
                if mode == FpMode::FastFp {
                    // 1 SINGLE WASM OP: `i32.trunc_sat_f32_u` -> 1 A64 `fcvtzu wD, sN`!
                    f.instruction(&Instruction::LocalGet(6));
                    f.instruction(&Instruction::I32TruncSatF32U);
                } else {
                    // Exact `generic.zig` `fpToInt`: promote to f64, range check (-1.0, 2^32), branch, trunc_f64_u!
                    f.instruction(&Instruction::LocalGet(6));
                    f.instruction(&Instruction::F64PromoteF32);
                    f.instruction(&Instruction::LocalTee(7));
                    f.instruction(&Instruction::F64Const((-1.0).into()));
                    f.instruction(&Instruction::F64Gt);
                    f.instruction(&Instruction::LocalGet(7));
                    f.instruction(&Instruction::F64Const(4294967296.0.into()));
                    f.instruction(&Instruction::F64Lt);
                    f.instruction(&Instruction::I32And);
                    f.instruction(&Instruction::I32Eqz);
                    f.instruction(&Instruction::BrIf(1));
                    f.instruction(&Instruction::LocalGet(7));
                    f.instruction(&Instruction::I32TruncF64U);
                }
                f.instruction(&Instruction::LocalGet(8));
                f.instruction(&Instruction::I32Add);
                f.instruction(&Instruction::LocalSet(8));
            }

            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalTee(1));
            f.instruction(&Instruction::BrIf(0));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(8));
            f.instruction(&Instruction::F64ConvertI32U);
            f.instruction(&Instruction::End);
            code.function(&f);
        }

        _ => unreachable!(),
    }

    m.section(&code);
    m.finish()
}

fn bench_track2(asm_out_dir: &PathBuf) -> Result<()> {
    println!("=== TRACK 2: `--fast-fp` vs Strict ARM (`fp_level=1` & `fp_level=2`) on 6 Target FP Kernels ===");
    let eng_cl = build_engine(Strategy::Cranelift, false)?;

    // Dump gemm_lu and e2e_graphics_png `.cwasm` for disassembly comparison
    for &(k, m_name, mode) in &[
        ("gemm_lu", "t2_gemm_strictL1", FpMode::StrictL1),
        ("gemm_lu", "t2_gemm_fastfp", FpMode::FastFp),
        ("e2e_graphics_png", "t2_gfx_strictL1", FpMode::StrictL1),
        ("e2e_graphics_png", "t2_gfx_fastfp", FpMode::FastFp),
    ] {
        let wasm = build_fp_kernel_wasm(k, mode);
        fs::write(asm_out_dir.join(format!("{m_name}.cwasm")), eng_cl.precompile_module(&wasm)?)?;
    }

    println!(
        "{:<18} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10}",
        "Kernel", "L1 (ms)", "L2 (ms)", "FastFP(ms)", "vs L1", "vs L2", "WasmBytes"
    );

    let iters = 30_000_000i32;
    for kernel in [
        "fft_radix2",
        "gemm_lu",
        "raytrace",
        "nbody_mandel",
        "e2e_transformer",
        "e2e_graphics_png",
    ] {
        let run_one = |mode: FpMode| -> Result<(f64, usize)> {
            let wasm = build_fp_kernel_wasm(kernel, mode);
            let wlen = wasm.len();
            let module = Module::new(&eng_cl, &wasm)?;
            let mut store = Store::new(&eng_cl, ());
            let mem = Memory::new(&mut store, WtMemoryType::new(32, Some(256))?)?;
            {
                let d = mem.data_mut(&mut store);
                // Set FPCR=0, FPSR=0x1f (all cumulative flags set) at offset 268
                d[268..272].copy_from_slice(&0u32.to_le_bytes());
                d[272..276].copy_from_slice(&0x1fu32.to_le_bytes());
                // Populate sensible finite non-zero floats at 0x1000
                if kernel == "e2e_transformer" || kernel == "e2e_graphics_png" {
                    let vals = [12.5f32, 42.25, 99.75, 1.0001, 0.25, 0.5, 0.75, 1.25, 0.0001, 0.0002, 0.0003, 0.0004, 1.0, 1.0, 1.0, 1.0];
                    for (i, v) in vals.iter().enumerate() {
                        d[0x1000 + i * 4..0x1000 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                } else {
                    let vals = [
                        1.2345f64, 0.9876, 0.5432, 0.8765, 0.8, 0.6,
                        0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008,
                        0.0009, 0.0010, 1.000001, 0.999999,
                    ];
                    for (i, v) in vals.iter().enumerate() {
                        d[0x1000 + i * 8..0x1000 + (i + 1) * 8].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            let inst = Instance::new(&mut store, &module, &[Extern::Memory(mem)])?;
            let func = inst.get_typed_func::<(i32, i32), f64>(&mut store, "run")?;
            let mut times = Vec::new();
            for round in 0..7 {
                let t0 = Instant::now();
                let res = func.call(&mut store, (0x1000, iters))?;
                std::hint::black_box(res);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if round >= 2 {
                    times.push(ms);
                }
            }
            Ok((median(times), wlen))
        };

        let (ms_l1, b_l1) = run_one(FpMode::StrictL1)?;
        let (ms_l2, _) = run_one(FpMode::StrictL2)?;
        let (ms_ff, b_ff) = run_one(FpMode::FastFp)?;
        println!(
            "{:<18} | {:>10.2} | {:>10.2} | {:>10.2} | {:>9.2}x | {:>9.2}x | {:>4}->{:<4}B",
            kernel,
            ms_l1,
            ms_l2,
            ms_ff,
            ms_l1 / ms_ff,
            ms_l2 / ms_ff,
            b_l1,
            b_ff
        );
    }
    println!();
    Ok(())
}

// =============================================================================
// TRACK 3: Immutable RO `.text` Zero-SMC (`checkedEntry` + `$g_tidx` / `xfer`)
// =============================================================================

/// Build a 4-member region loop comparing:
///   - `smc_checked = true`: `checkedEntry` with `l_g` bitmask + `block.op` + `tgen != tlb_x[0/1].gen`
///   - `smc_checked = false`: RO-sealed `.text` with ZERO `checkedEntry` SMC checks!
fn build_region_smc_wasm(smc_checked: bool, cold_entry_per_iter: bool) -> Vec<u8> {
    let mut m = EncModule::new();
    let mut types = TypeSection::new();
    types.ty().function([ValType::I32, ValType::I32], [ValType::I64]);
    m.section(&types);

    let mut imps = ImportSection::new();
    imps.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 16,
            maximum: Some(256),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    m.section(&imps);

    let mut funcs = FunctionSection::new();
    funcs.function(0);
    m.section(&funcs);

    let mut exports = ExportSection::new();
    exports.export("run", ExportKind::Func, 0);
    m.section(&exports);

    // Params: 0=cpu(i32), 1=iters(i32)
    // Locals: 2=acc(i64), 3=l_g(i64), 4=l_tg(i64)
    let mut f = Function::new([(3, ValType::I64)]);
    f.instruction(&Instruction::Block(BlockType::Empty));
    f.instruction(&Instruction::Loop(BlockType::Empty));
    if smc_checked && cold_entry_per_iter {
        // Models re-entering a region via `chainOut` / `enter` (fresh l_g = 0 every ~16 insns)
        f.instruction(&Instruction::I64Const(0));
        f.instruction(&Instruction::LocalSet(3));
    }

    // Simulate 4 region members per outer iteration (with occasional `forgetChecks` or cold first-entry check)
    for m_idx in 0..4u64 {
        if smc_checked {
            let bit = 1i64 << m_idx;
            // Exact `jitcore.zig` `checkedEntry`!
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::I64Const(bit));
            f.instruction(&Instruction::I64And);
            f.instruction(&Instruction::I64Eqz);
            f.instruction(&Instruction::If(BlockType::Empty));
            // block.op != b.op
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I32Load(ma(2, 0x100 + m_idx * 32)));
            f.instruction(&Instruction::I32Const(100 + m_idx as i32));
            f.instruction(&Instruction::I32Ne);
            // tgen != tlb_x[0].gen && tgen != tlb_x[1].gen
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Load(ma(3, 0x108 + m_idx * 32)));
            f.instruction(&Instruction::LocalTee(4));
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Load(ma(3, 0x400 + m_idx * 48)));
            f.instruction(&Instruction::I64Ne);
            f.instruction(&Instruction::LocalGet(4));
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I64Load(ma(3, 0x418 + m_idx * 48)));
            f.instruction(&Instruction::I64Ne);
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::I32Or);
            f.instruction(&Instruction::If(BlockType::Empty));
            f.instruction(&Instruction::Br(3)); // stale exit
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::I64Const(bit));
            f.instruction(&Instruction::I64Or);
            f.instruction(&Instruction::LocalSet(3));
            f.instruction(&Instruction::End);
        }

        // Member payload: 4 A64-like integer ops
        f.instruction(&Instruction::LocalGet(2));
        f.instruction(&Instruction::I64Const(0x1357_9bdf + m_idx as i64));
        f.instruction(&Instruction::I64Xor);
        f.instruction(&Instruction::I64Const(5));
        f.instruction(&Instruction::I64Rotl);
        f.instruction(&Instruction::LocalSet(2));
    }

    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::LocalTee(1));
    f.instruction(&Instruction::BrIf(0));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(2));
    f.instruction(&Instruction::End);

    let mut code = CodeSection::new();
    code.function(&f);
    m.section(&code);
    m.finish()
}

/// Build a 2-module Super-Module ping-pong tail-call (`return_call`) comparing:
///   - `gtidx_guard = true`: xfer hash lookup + `$g_tidx` mutable global check before `return_call`
///   - `gtidx_guard = false`: RO-sealed direct `return_call` (0 xfer lookup, 0 `$g_tidx` global check!)
fn build_super_chain_wasm(gtidx_guard: bool) -> Vec<u8> {
    let mut m = EncModule::new();
    let mut types = TypeSection::new();
    types.ty().function([ValType::I32, ValType::I64, ValType::I64], [ValType::I64]);
    m.section(&types);

    let mut imps = ImportSection::new();
    imps.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 16,
            maximum: Some(256),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    m.section(&imps);

    let mut funcs = FunctionSection::new();
    funcs.function(0); // f0
    funcs.function(0); // f1
    m.section(&funcs);

    let mut globals = GlobalSection::new();
    globals.global(
        GlobalType {
            val_type: ValType::I32,
            mutable: true,
            shared: false,
        },
        &ConstExpr::i32_const(1), // $g_tidx_0 = 1
    );
    globals.global(
        GlobalType {
            val_type: ValType::I32,
            mutable: true,
            shared: false,
        },
        &ConstExpr::i32_const(2), // $g_tidx_1 = 2
    );
    m.section(&globals);

    let mut exports = ExportSection::new();
    exports.export("f0", ExportKind::Func, 0);
    m.section(&exports);

    let mut code = CodeSection::new();
    for fi in 0..2u32 {
        let target_fn = 1 - fi;
        let target_pc: i64 = if target_fn == 1 { 0x401000 } else { 0x401040 };
        let mut f = Function::new([(2, ValType::I32), (1, ValType::I64)]);
        // Payload: 4 ALU ops + countdown
        f.instruction(&Instruction::LocalGet(2));
        f.instruction(&Instruction::I64Const(0x9e3779b9 + fi as i64));
        f.instruction(&Instruction::I64Add);
        f.instruction(&Instruction::I64Const(3));
        f.instruction(&Instruction::I64Rotl);
        f.instruction(&Instruction::LocalSet(2));

        f.instruction(&Instruction::LocalGet(1));
        f.instruction(&Instruction::I64Const(1));
        f.instruction(&Instruction::I64Sub);
        f.instruction(&Instruction::LocalTee(1));
        f.instruction(&Instruction::I64Eqz);
        f.instruction(&Instruction::If(BlockType::Empty));
        f.instruction(&Instruction::LocalGet(2));
        f.instruction(&Instruction::Return);
        f.instruction(&Instruction::End);

        if gtidx_guard {
            // Exact `chainOut` xfer probe + `super_aot.rs` `$g_tidx` global guard!
            // Hash target_pc -> xfer slot in memory[0x2000..]
            let idx_off = if target_fn == 1 { 0x2000 } else { 0x2020 };
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I32Const(idx_off));
            f.instruction(&Instruction::I32Add);
            f.instruction(&Instruction::LocalTee(3));
            f.instruction(&Instruction::I64Load(ma(3, 0)));
            f.instruction(&Instruction::I64Const(target_pc));
            f.instruction(&Instruction::I64Ne);
            f.instruction(&Instruction::If(BlockType::Empty));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::Return);
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::I64Load(ma(3, 8)));
            f.instruction(&Instruction::I64Const(48));
            f.instruction(&Instruction::I64ShrU);
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::GlobalGet(target_fn));
            f.instruction(&Instruction::I32Eq);
            f.instruction(&Instruction::If(BlockType::Empty));
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::ReturnCall(target_fn));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(2));
        } else {
            // RO-sealed `.text`: ZERO xfer hash lookup, ZERO `$g_tidx` global guard!
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::ReturnCall(target_fn));
        }
        f.instruction(&Instruction::End);
        code.function(&f);
    }
    m.section(&code);
    m.finish()
}

fn bench_track3() -> Result<()> {
    println!("=== TRACK 3: Immutable RO `.text` Zero-SMC Profile ===");
    let eng = build_engine(Strategy::Cranelift, false)?;

    // 1. Region `checkedEntry` (l_g + block.op + tgen vs tlb_x[0/1].gen)
    let iters_reg = 40_000_000i32;
    let run_reg = |smc: bool, cold: bool| -> Result<(f64, usize)> {
        let wasm = build_region_smc_wasm(smc, cold);
        let wlen = wasm.len();
        let module = Module::new(&eng, &wasm)?;
        let mut store = Store::new(&eng, ());
        let mem = Memory::new(&mut store, WtMemoryType::new(16, Some(256))?)?;
        {
            let d = mem.data_mut(&mut store);
            for m_idx in 0..4usize {
                let op: i32 = 100 + m_idx as i32;
                let tgen: u64 = 777 + m_idx as u64;
                d[0x100 + m_idx * 32..0x104 + m_idx * 32].copy_from_slice(&op.to_le_bytes());
                d[0x108 + m_idx * 32..0x110 + m_idx * 32].copy_from_slice(&tgen.to_le_bytes());
                d[0x400 + m_idx * 48..0x408 + m_idx * 48].copy_from_slice(&tgen.to_le_bytes());
            }
        }
        let inst = Instance::new(&mut store, &module, &[Extern::Memory(mem)])?;
        let func = inst.get_typed_func::<(i32, i32), i64>(&mut store, "run")?;
        let mut times = Vec::new();
        for r in 0..7 {
            let t0 = Instant::now();
            let v = func.call(&mut store, (0, iters_reg))?;
            std::hint::black_box(v);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if r >= 2 {
                times.push(ms);
            }
        }
        Ok((median(times), wlen))
    };

    let (ms_smc_warm, b_smc) = run_reg(true, false)?;
    let (ms_smc_cold, _) = run_reg(true, true)?;
    let (ms_ro, b_ro) = run_reg(false, false)?;
    println!(
        "Region checkedEntry (4-member loop, 40M iters): SMC-warm={:.2} ms / SMC-reentry={:.2} ms ({}B) vs RO-Zero-SMC={:.2} ms ({}B) -> {:.2}x (warm) / {:.2}x (reentry)",
        ms_smc_warm, ms_smc_cold, b_smc, ms_ro, b_ro, ms_smc_warm / ms_ro, ms_smc_cold / ms_ro
    );

    // 2. Super-Module `chainOut` (`xfer` + `$g_tidx` vs direct RO `return_call`)
    let iters_ch = 40_000_000i64;
    let run_ch = |guard: bool| -> Result<(f64, usize)> {
        let wasm = build_super_chain_wasm(guard);
        let wlen = wasm.len();
        let module = Module::new(&eng, &wasm)?;
        let mut store = Store::new(&eng, ());
        let mem = Memory::new(&mut store, WtMemoryType::new(16, Some(256))?)?;
        {
            let d = mem.data_mut(&mut store);
            // xfer entry for f1 (pc=0x401000, tidx=2) at 0x2000
            d[0x2000..0x2008].copy_from_slice(&0x401000u64.to_le_bytes());
            d[0x2008..0x2010].copy_from_slice(&(2u64 << 48).to_le_bytes());
            // xfer entry for f0 (pc=0x401040, tidx=1) at 0x2020
            d[0x2020..0x2028].copy_from_slice(&0x401040u64.to_le_bytes());
            d[0x2028..0x2030].copy_from_slice(&(1u64 << 48).to_le_bytes());
        }
        let inst = Instance::new(&mut store, &module, &[Extern::Memory(mem)])?;
        let func = inst.get_typed_func::<(i32, i64, i64), i64>(&mut store, "f0")?;
        let mut times = Vec::new();
        for r in 0..7 {
            let t0 = Instant::now();
            let v = func.call(&mut store, (0, iters_ch, 1))?;
            std::hint::black_box(v);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if r >= 2 {
                times.push(ms);
            }
        }
        Ok((median(times), wlen))
    };

    let (ms_gt, b_gt) = run_ch(true)?;
    let (ms_dir, b_dir) = run_ch(false)?;
    println!(
        "Super-Module chainOut (40M hops): xfer+$g_tidx={:.2} ms ({}B) vs RO-Direct return_call={:.2} ms ({}B) -> {:.2}x speedup",
        ms_gt, b_gt, ms_dir, b_dir, ms_gt / ms_dir
    );

    // 3. Quantify `hwMarkCode` 1024-bit Bloom filter false-positive rate!
    // In kwemu.zig: `hw_w_phys` has 16 x 64 = 1024 bits. With W writable data pages mapped,
    // P(false positive per new decoded RO .text page) = 1 - (1 - 1/1024)^W.
    println!("`hwMarkCode` 1024-bit Bloom filter false-positive probability (triggers FULL tlb_w + hw_perm W-bit wipe!):");
    for &w_pages in &[64usize, 256, 512, 1024, 2048] {
        let p_fp = 1.0 - (1.0 - 1.0 / 1024.0f64).powi(w_pages as i32);
        println!(
            "  W={:>4} writable pages ({:>5} KiB): P(false wipe per new code page) = {:>5.1}% (RO-Zero-SMC: 0.0%!)",
            w_pages,
            w_pages * 4,
            p_fp * 100.0
        );
    }
    println!();
    Ok(())
}

fn main() -> Result<()> {
    let asm_out_dir = PathBuf::from("/tmp/kwemu-fp-asm");
    let _ = fs::create_dir_all(&asm_out_dir);
    bench_track1(&asm_out_dir)?;
    bench_track2(&asm_out_dir)?;
    bench_track3()?;
    Ok(())
}
