// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs

use super::*;
use crate::abi::*;
use crate::arena::*;
use crate::builder::*;
use crate::wire::*;
use cranelift_codegen::isa::CallConv;

#[test]
fn builds_and_executes_native_alu_flags_and_branch() {
    let imms = [1u64, 10u64, 0x4000_1000u64];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::FlagsSub, IrTy::Flags, 0, 2, 4, NO_VAL, 0),
        wi(IrOp::TestCond, IrTy::I32, 0, 5, NO_VAL, NO_VAL, 0xf0f0), // EQ
        wi(IrOp::TermCond, IrTy::Void, 0, 6, 5, NO_VAL, 2),
    ];
    let bytes = encode_test_wire(&insts, &imms, 0x4000_0000, 0x10c, 3, 0);
    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile native");
    assert!(blk.code_len > 0);

    let mut regs = [0u64; 40];
    regs[0] = 9;
    let mut ctx = make_ctx(&mut regs);
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    assert_eq!(ret, (100 << 8) | CODE_DONE);
    assert_eq!(regs[0], 10);
    assert_eq!(regs[32], 0x4000_1000);
    assert_eq!(regs[33] as u32, 0x6000_0000);

    regs[0] = 4;
    let mut ctx2 = make_ctx(&mut regs);
    let ret2 = unsafe { compiler.call_block(blk.func, &mut ctx2, 77) };
    assert_eq!(ret2, (77 << 8) | CODE_DONE);
    assert_eq!(regs[0], 5);
    assert_eq!(regs[32], 0x4000_010c);
    assert_eq!(regs[33] as u32, 0x8000_0000);
}

#[test]
fn executes_side_exit_with_deferred_cold_setx_and_refund_jl() {
    let imms = [99u64, 0x5000u64, 42u64, 0x6000u64];
    let mut set_cold = wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0);
    set_cold.fl = FL_SUB;
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Eqz64, IrTy::I32, 0, 0, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        set_cold,
        wi(IrOp::SideExit, IrTy::Void, 1, 1, NO_VAL, NO_VAL, 1),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),
        wi(IrOp::SetX, IrTy::Void, 1, 5, NO_VAL, NO_VAL, 0),
        wi(IrOp::K32, IrTy::I32, 0, 1, 0, NO_VAL, 0),
        wi(IrOp::RefundJl, IrTy::Void, 2, 7, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 3),
    ];
    let bytes = encode_test_wire(&insts, &imms, 0x4000, 0, 4, 0);
    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile native");

    let mut regs = [0u64; 40];
    regs[0] = 0;
    let mut ctx = make_ctx(&mut regs);
    let ret_side = unsafe { compiler.call_block(blk.func, &mut ctx, 10) };
    assert_eq!(ret_side, (10 << 8) | (CODE_SIDE + 1));
    assert_eq!(regs[1], 99);
    assert_eq!(regs[32], 0x5000);

    regs[0] = 7;
    regs[1] = 0;
    let mut ctx2 = make_ctx(&mut regs);
    let ret_fall = unsafe { compiler.call_block(blk.func, &mut ctx2, 10) };
    assert_eq!(ret_fall, (12 << 8) | CODE_DONE);
    assert_eq!(regs[1], 42);
    assert_eq!(regs[32], 0x6000);
}

#[test]
fn executes_safe_aarch64_sdiv_and_rev1() {
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Sdiv64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::Rev1, IrTy::I64, 3, 0, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 3, 4, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 4, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermIndirect, IrTy::Void, 0, 6, NO_VAL, NO_VAL, 0),
    ];
    let bytes = encode_test_wire(&insts, &[], 0, 0, 3, 0);
    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile native");

    let mut regs = [0u64; 40];
    regs[0] = 0x0102_0304_0506_0708;
    regs[1] = 0;
    regs[4] = 0xab00_0000_0040_1234;
    let mut ctx = make_ctx(&mut regs);
    let _ = unsafe { compiler.call_block(blk.func, &mut ctx, 5) };
    assert_eq!(regs[2], 0);
    assert_eq!(regs[3], 0x0807_0605_0403_0201);
    assert_eq!(regs[32], 0x0000_0000_0040_1234);

    regs[0] = i64::MIN as u64;
    regs[1] = (-1i64) as u64;
    let mut ctx2 = make_ctx(&mut regs);
    let _ = unsafe { compiler.call_block(blk.func, &mut ctx2, 5) };
    assert_eq!(regs[2], i64::MIN as u64);
}


#[test]
fn executes_self_loop_with_budget_and_irq_stop() {
    // Loop: X0 = X0 - 1; CMP X0, 0; B.NE loop_start (0x4000_0020); fallthrough 0x4000_002c
    let imms = [1u64, 0u64, 0x4000_0020u64];
    let mut term = wi(IrOp::TermCond, IrTy::Void, 2, 6, 5, NO_VAL, 2);
    term.fl = FL_SUB; // self-loop back-edge!
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::FlagsSub, IrTy::Flags, 0, 2, 4, NO_VAL, 0),
        wi(IrOp::TestCond, IrTy::I32, 0, 5, NO_VAL, NO_VAL, 0x0f0f), // NE
        term,
    ];
    let bytes = encode_test_wire_full(
        &insts,
        &imms,
        0x4000_0000,
        0x20, // start_pc_offset
        0x2c, // end_pc_offset
        0,
        3, // n_insn = 3
        FLAG_SELF_LOOP,
    );
    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile self-loop");

    // Case 1: X0 = 5, budget = 100 -> runs 5 iterations (4 back-edges * 3 = 12 budget used) -> jl_left = 88
    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    regs[0] = 5;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    assert_eq!(ret, (88 << 8) | CODE_DONE);
    assert_eq!(regs[0], 0);
    assert_eq!(regs[32], 0x4000_002c);

    // Case 2: X0 = 100, budget = 7 -> runs 3 iterations (2 back-edges = 6 budget used -> jl=1 < 3) -> CODE_DONE_STOP!
    regs[0] = 100;
    let ret2 = unsafe { compiler.call_block(blk.func, &mut ctx, 7) };
    assert_eq!(ret2, (1 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 97);
    assert_eq!(regs[32], 0x4000_0020);

    // Case 3: IRQ pending at entry -> prologue check stops immediately before loop with CODE_DONE_STOP!
    regs[0] = 100;
    irq.store(1, std::sync::atomic::Ordering::Relaxed);
    let ret3 = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    assert_eq!(ret3, (100 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 100);
    assert_eq!(regs[32], 0x4000_0020);
}

#[test]
fn self_loop_ssa_promotes_gprs_with_zero_loop_head_xptr_memops_and_flushes_on_handback() {
    // Part A: Pure ALU self-loop (X1 += X0; X0 -= 1; loop while X0 != 0)
    // Uses Cmp64 + TermCond(wi.b = NO_VAL) so loop_head must have ZERO loads/stores to x_ptr.
    let imms = [1u64, 0u64, 0x4000_0010u64];
    let mut alu_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: X0
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0), // 1: X1
        wi(IrOp::Add64, IrTy::I64, 0, 1, 0, NO_VAL, 0),          // 2: X1 + X0
        wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),     // 3: X1 = X1 + X0
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 4: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 4, NO_VAL, 0),          // 5: X0 - 1
        wi(IrOp::SetX, IrTy::Void, 0, 5, NO_VAL, NO_VAL, 0),     // 6: X0 = X0 - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),  // 7: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 5, 7, NO_VAL, 0), // 8: X0 != 0
        wi(IrOp::TermCond, IrTy::Void, 0, 8, NO_VAL, NO_VAL, 2), // 9: back-edge
    ];
    alu_insts[9].fl = FL_SUB;

    let alu_bytes = encode_test_wire_full(
        &alu_insts,
        &imms,
        0x4000_0000,
        0x10,
        0x20,
        0,
        4, // n_insn = 4
        FLAG_SELF_LOOP,
    );

    // Verify CLIF structure: entry passes `(x0, x1, fp, sp)` directly from
    // `CallConv::Tail` args (zero `x_ptr` loads!), loop_head has 5 params
    // `(jl, X0, X1, X29/FP, X31/SP)`, and ZERO load/store instructions to x_ptr
    // or irqp_ptr inside loop_head!
    let (func, _hdr) =
        build_clif_function(&alu_bytes, 0, CallConv::SystemV).expect("build clif");
    let blocks: Vec<_> = func.layout.blocks().collect();
    assert!(blocks.len() >= 2);
    let entry_blk = blocks[0];
    let loop_head_blk = blocks[1];

    // loop_head should have 5 block params: (jl, X0, X1, X29/FP, X31/SP).
    assert_eq!(func.dfg.block_params(loop_head_blk).len(), 5);

    // Find x_ptr (first instruction in entry loads x_ptr from ctx_ptr + 0).
    let first_inst = func.layout.first_inst(entry_blk).expect("entry inst");
    let x_ptr_val = func.dfg.first_result(first_inst);

    // Verify loop_head has ZERO loads or stores touching x_ptr (and ZERO irqp loads!).
    for inst in func.layout.block_insts(loop_head_blk) {
        let op = func.dfg.insts[inst].opcode();
        if op.can_load() || op.can_store() {
            let args = func.dfg.inst_args(inst);
            assert!(
                !args.contains(&x_ptr_val),
                "loop_head must not load/store x_ptr, found: {}",
                func.dfg.display_inst(inst)
            );
        }
    }
    // Budgeted self_loop checks `*irqp` ONCE in entry prologue; back-edge has 0 irqp loads.
    let irqp_val = func
        .layout
        .block_insts(entry_blk)
        .find_map(|inst| {
            if func.dfg.insts[inst].opcode() == cranelift_codegen::ir::Opcode::Select {
                Some(func.dfg.first_result(inst))
            } else {
                None
            }
        })
        .expect("irqp_ptr select in entry");
    let mut irqp_loads_non_entry = 0usize;
    for &blk_id in &blocks[1..] {
        for inst in func.layout.block_insts(blk_id) {
            let op = func.dfg.insts[inst].opcode();
            if op.can_load() && func.dfg.inst_args(inst).contains(&irqp_val) {
                irqp_loads_non_entry += 1;
            }
        }
    }
    assert_eq!(
        irqp_loads_non_entry, 0,
        "budgeted self_loop must check *irqp only in entry prologue (0 loads in loop/back-edge)"
    );

    // Execute Part A: normal completion, budget stop, and IRQ stop.
    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let alu_blk = compiler.compile_kwir(&alu_bytes).expect("compile alu loop");

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    regs[0] = 10;
    regs[1] = 0;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        ..Default::default()
    };
    // Normal completion: 10 iterations (9 back-edges * 4 = 36 budget used -> 100 - 36 = 64).
    let ret_done = unsafe { compiler.call_block(alu_blk.func, &mut ctx, 100) };
    assert_eq!(ret_done, (64 << 8) | CODE_DONE);
    assert_eq!(regs[0], 0);
    assert_eq!(regs[1], 55); // 10+9+...+1
    assert_eq!(regs[32], 0x4000_0020);

    // Budget stop: budget = 9 -> 3 iterations (2 back-edges = 8 used -> jl_left = 1 < 4).
    regs[0] = 10;
    regs[1] = 0;
    let ret_stop = unsafe { compiler.call_block(alu_blk.func, &mut ctx, 9) };
    assert_eq!(ret_stop, (1 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 7);
    assert_eq!(regs[1], 27); // 10+9+8
    assert_eq!(regs[32], 0x4000_0010);

    // IRQ stop at entry: prologue check stops immediately before loop body.
    regs[0] = 10;
    regs[1] = 0;
    irq.store(1, std::sync::atomic::Ordering::Relaxed);
    let ret_irq = unsafe { compiler.call_block(alu_blk.func, &mut ctx, 100) };
    assert_eq!(ret_irq, (100 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 10);
    assert_eq!(regs[1], 0);
    assert_eq!(regs[32], 0x4000_0010);

    // Part B: self_loop containing a MemLoad that hands back on iteration 3!
    // Loop:
    //   v  = *(u64*)X0        (op 0 -> hand-back on unmapped page 1 at iter 3!)
    //   X1 = X1 + v
    //   X0 = X0 + 8
    //   X2 = X2 - 1
    //   if X2 != 0 goto loop_head
    let mem_imms = [8u64, 1u64, 0u64, 0x4000_0040u64];
    let mut mem_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 0: X0 (ptr)
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),    // 1: 8B load at op 0
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),  // 2: X1 (sum)
        wi(IrOp::Add64, IrTy::I64, 0, 2, 1, NO_VAL, 0),           // 3: X1 + loaded
        wi(IrOp::SetX, IrTy::Void, 1, 3, NO_VAL, NO_VAL, 0),      // 4: X1 = sum
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),   // 5: 8
        wi(IrOp::Add64, IrTy::I64, 0, 0, 5, NO_VAL, 0),           // 6: X0 + 8
        wi(IrOp::SetX, IrTy::Void, 0, 6, NO_VAL, NO_VAL, 0),      // 7: X0 = ptr + 8
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),  // 8: X2 (cnt)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),   // 9: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 8, 9, NO_VAL, 0),           // 10: X2 - 1
        wi(IrOp::SetX, IrTy::Void, 2, 10, NO_VAL, NO_VAL, 0),     // 11: X2 = cnt - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),   // 12: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 10, 12, NO_VAL, 0), // 13: X2 != 0
        wi(IrOp::TermCond, IrTy::Void, 0, 13, NO_VAL, NO_VAL, 3), // 14: back-edge
    ];
    mem_insts[14].fl = FL_SUB;

    let mem_bytes = encode_test_wire_full(
        &mem_insts,
        &mem_imms,
        0x4000_0000,
        0x40,
        0x54,
        0,
        5, // n_insn = 5
        FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let mem_blk = compiler
        .compile_kwir(&mem_bytes)
        .expect("compile mem self-loop");

    let mut gva = vec![0u8; 8192];
    // Place two u64s at the very end of page 0 (0xff0 and 0xff8).
    gva[0xff0..0xff8].copy_from_slice(&100u64.to_le_bytes());
    gva[0xff8..0x1000].copy_from_slice(&250u64.to_le_bytes());
    let mut hw_perm = [0u8; 4];
    hw_perm[0] = 0x01; // page 0: R
    hw_perm[1] = 0x00; // page 1: unmapped -> triggers hand-back on iteration 3!

    let mut mregs = [0u64; 40];
    let mut mirq: u32 = 0;
    mregs[0] = 0xff0; // starts 16B before unmapped page 1
    mregs[1] = 7;     // initial sum
    mregs[2] = 5;     // 5 iterations requested
    let mut mctx = NativeCtx {
        x_ptr: mregs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        irqp_ptr: (&mut mirq as *mut u32) as *const u8,
        ..Default::default()
    };
    // Iter 1 (0xff0): ok, back-edge (-5 jl => 95)
    // Iter 2 (0xff8): ok, back-edge (-5 jl => 90)
    // Iter 3 (0x1000): page 1 unmapped -> hand-back at op 0 with jl_left = 90!
    let ret_hb = unsafe { compiler.call_block(mem_blk.func, &mut mctx, 100) };
    assert_eq!(ret_hb, (90 << 8) | 0);
    // Promoted registers modified in iterations 1 & 2 MUST be flushed!
    assert_eq!(mregs[0], 0x1000);
    assert_eq!(mregs[1], 7 + 100 + 250);
    assert_eq!(mregs[2], 3);
}

#[test]
fn rejects_legacy_op_and_oob_and_use_before_def() {
    let bad_legacy = encode_test_wire(
        &[wi(IrOp::LegacyOp, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0)],
        &[],
        0,
        0,
        1,
        0,
    );
    assert_eq!(
        decode_and_verify(&bad_legacy).err(),
        Some(WireError::UnsupportedOp(IrOp::LegacyOp as u8))
    );

    let bad_ssa = encode_test_wire(
        &[wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0)],
        &[],
        0,
        0,
        1,
        0,
    );
    assert_eq!(
        decode_and_verify(&bad_ssa).err(),
        Some(WireError::OperandOutOfOrder { inst: 0, val: 0 })
    );

    let bad_imm = encode_test_wire(
        &[wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 5)],
        &[42],
        0,
        0,
        1,
        0,
    );
    assert_eq!(
        decode_and_verify(&bad_imm).err(),
        Some(WireError::ImmOutOfBounds { inst: 0, idx: 5 })
    );
}


#[test]
fn native_code_arena_alloc_free_reuse_and_large_unmap() {
    let mut arena = NativeCodeArena::new();

    // Dedicated sealed trampoline cannot be freed or recycled into chunks.
    let tramp = arena
        .emit_sealed_trampoline(&[0u8; 32])
        .expect("emit trampoline");
    assert!(!tramp.is_null());
    assert_eq!(arena.chunk_count(), 0);
    assert_eq!(arena.live_block_count(), 0);
    assert!(!arena.free_raw(tramp, 32));

    // 500 alloc+free cycles across multiple size classes must stay inside 1 chunk
    // and reuse freed slots immediately.
    let sizes = [32usize, 100, 300, 1500, 12_000, 40_000];
    let mut first_ptrs = Vec::new();
    for &sz in &sizes {
        let buf = vec![0x90u8; sz];
        let p = arena.emit_raw_aligned(&buf, 4).expect("alloc initial");
        assert_eq!((p as usize) & 15, 0);
        first_ptrs.push((p, sz));
    }
    assert_eq!(arena.chunk_count(), 1);
    assert_eq!(arena.live_block_count(), sizes.len());
    for &(p, sz) in &first_ptrs {
        assert!(arena.free_raw(p, sz));
        // Double-free is a safe no-op.
        assert!(!arena.free_raw(p, sz));
    }
    assert_eq!(arena.live_block_count(), 0);
    assert_eq!(arena.free_list_len(), sizes.len());

    for _ in 0..500 {
        for (idx, &sz) in sizes.iter().enumerate() {
            let buf = vec![0x90u8; sz];
            let p = arena.emit_raw_aligned(&buf, 4).expect("alloc recycled");
            assert_eq!(
                p, first_ptrs[idx].0,
                "size class {sz} should reuse freed slot"
            );
            assert!(arena.free_raw(p, sz));
        }
    }
    assert_eq!(arena.chunk_count(), 1);
    assert_eq!(arena.live_block_count(), 0);

    // Alignment up to 128 bytes is preserved across recycling.
    let small = [0x90u8; 24];
    let p128 = arena.emit_raw_aligned(&small, 7).expect("alloc align 128");
    assert_eq!((p128 as usize) & 127, 0);
    assert!(arena.free_raw(p128, small.len()));
    let p128_reused = arena.emit_raw_aligned(&small, 7).expect("reuse align 128");
    assert_eq!(p128_reused, p128);
    assert_eq!((p128_reused as usize) & 127, 0);
    assert!(arena.free_raw(p128_reused, small.len()));

    // Large allocations (> 64 KiB) use dedicated mappings returned straight to OS on free.
    let large_buf = vec![0x90u8; 96 * 1024];
    for _ in 0..32 {
        let lp = arena.emit_raw_aligned(&large_buf, 4).expect("alloc large");
        assert_eq!(arena.large_alloc_count(), 1);
        assert!(arena.free_raw(lp, large_buf.len()));
        assert_eq!(arena.large_alloc_count(), 0);
    }
    assert_eq!(arena.chunk_count(), 1);

    // End-to-end compile + execute + free + recompile on recycled executable pages.
    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    for iter in 0..200u64 {
        let imms = [iter + 1];
        let insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        ];
        let wire = encode_test_wire(&insts, &imms, 0x4000_0000, 4, 1, 0);
        let blk = compiler.compile_kwir(&wire).expect("compile");
        let mut regs = [0u64; 40];
        regs[0] = 100;
        let mut ctx = make_ctx(&mut regs);
        let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 10) };
        assert_eq!(ret, (10 << 8) | CODE_DONE);
        assert_eq!(regs[0], 100 + iter + 1);
        assert!(compiler.free_block(blk.func, blk.code_len));
    }
    assert_eq!(compiler.arena().chunk_count(), 1);
    assert_eq!(compiler.arena().live_block_count(), 0);
}

