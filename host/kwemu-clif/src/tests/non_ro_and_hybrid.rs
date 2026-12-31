// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs

use super::*;
use crate::abi::*;
use crate::arena::*;
use crate::builder::*;
use crate::plan::{GuardPlan, plan_hw_perm_guards};
use crate::wire::*;
use cranelift_codegen::isa::CallConv;

#[test]
fn v2_non_ro_sealed_checked_mask_and_stale_op_or_tgen() {
    // 3-member `!FLAG_RO_SEALED` region:
    //   M0 (0x4000_0000): X0 += 1; goto M1 (0x4000_1000)
    //   M1 (0x4000_1000): X0 += 10; goto M2 (0x4000_2000)
    //   M2 (0x4000_2000): X0 += 100; if X0 < 150 goto M1 else goto 0x4000_9000
    let m0_imms = [1u64, 0x4000_1000u64];
    let m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let m1_imms = [10u64, 0x4000_2000u64];
    let m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let m2_imms = [100u64, 150u64, 0x4000_1000u64];
    let m2_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::LtU as u8, 2, 4, NO_VAL, 0),
        wi(IrOp::TermCond, IrTy::Void, 0, 5, NO_VAL, NO_VAL, 2),
    ];

    // Custom v2 encoder with explicit `expected_op` & `block_off` per member!
    let members: &[(&[u64], &[WireInst], u64, u16, u16, u32, u32)] = &[
        (&m0_imms, &m0_insts, 0x4000_0000, 0x10, 2, 1001, 0x40),
        (&m1_imms, &m1_insts, 0x4000_1000, 0x10, 3, 2002, 0x80),
        (&m2_imms, &m2_insts, 0x4000_2000, 0x10, 4, 3003, 0xc0),
    ];
    let mut wire = Vec::new();
    wire.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
    wire.extend_from_slice(&KWIR_VERSION_V2.to_le_bytes());
    wire.extend_from_slice(&0u16.to_le_bytes()); // flags = 0 (!FLAG_RO_SEALED!)
    wire.extend_from_slice(&(members.len() as u16).to_le_bytes());
    wire.extend_from_slice(&0u16.to_le_bytes());
    wire.extend_from_slice(&0u32.to_le_bytes());
    wire.extend_from_slice(&0x4000_0000u64.to_le_bytes());
    wire.extend_from_slice(&0x10u32.to_le_bytes());
    wire.extend_from_slice(&0x18u32.to_le_bytes());
    let mut payload_off = KWIR_V2_HEADER_SIZE + members.len() * KWIR_V2_MEMBER_SIZE;
    for &(imms, insts, spc, ep_off, n_insn, exp_op, boff) in members {
        wire.extend_from_slice(&0u16.to_le_bytes());
        wire.extend_from_slice(&(insts.len() as u16).to_le_bytes());
        wire.extend_from_slice(&(imms.len() as u16).to_le_bytes());
        wire.extend_from_slice(&n_insn.to_le_bytes());
        wire.extend_from_slice(&ep_off.to_le_bytes());
        wire.extend_from_slice(&0u16.to_le_bytes());
        wire.extend_from_slice(&exp_op.to_le_bytes());
        wire.extend_from_slice(&spc.to_le_bytes());
        wire.extend_from_slice(&boff.to_le_bytes());
        wire.extend_from_slice(&(payload_off as u32).to_le_bytes());
        payload_off += imms.len() * 8 + insts.len() * KWIR_INST_SIZE;
    }
    for &(imms, insts, ..) in members {
        for &imm in imms {
            wire.extend_from_slice(&imm.to_le_bytes());
        }
        for w in insts {
            wire.push(w.op as u8);
            wire.push(w.ty as u8);
            wire.push(w.fl);
            wire.push(w.aux);
            wire.extend_from_slice(&w.a.to_le_bytes());
            wire.extend_from_slice(&w.b.to_le_bytes());
            wire.extend_from_slice(&w.c.to_le_bytes());
            wire.extend_from_slice(&w.aux16.to_le_bytes());
        }
    }

    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    let blk = compiler.compile_kwir(&wire).expect("compile !ro_sealed v2");
    assert!(!blk.ro_sealed);
    assert_eq!(blk.max_block_off, 0xc0);

    // Synthetic Cpu memory layout:
    //   Block size = 0x40, Block.op at +4 (u32), Block.tgen at +8 (u64)
    //   tlb_x at +0x200, xtlb_sets = 16 (2 ways each), sizeof(XTlb) = 24, XTlb.gen at +8 (u64)
    let mut cpu_buf = vec![0u8; 0x1000];
    let block_op_off: usize = 4;
    let block_tgen_off: usize = 8;
    let tlb_x_off: usize = 0x200;
    let xtlb_sets: usize = 16;
    let sizeof_xtlb: usize = 24;
    let xtlb_gen_off: usize = 8;

    let write_blk = |buf: &mut [u8], boff: usize, op: u32, tgen: u64| {
        buf[boff + block_op_off..boff + block_op_off + 4].copy_from_slice(&op.to_le_bytes());
        buf[boff + block_tgen_off..boff + block_tgen_off + 8]
            .copy_from_slice(&tgen.to_le_bytes());
    };
    let write_xtlb = |buf: &mut [u8], pc: u64, way: usize, xgen: u64| {
        let xset = ((pc >> 12) as usize) & (xtlb_sets - 1);
        let off = tlb_x_off + (2 * xset + way) * sizeof_xtlb + xtlb_gen_off;
        buf[off..off + 8].copy_from_slice(&xgen.to_le_bytes());
    };

    // Populate valid Blocks + tlb_x (M1 in way 0, M2 in way 1!).
    write_blk(&mut cpu_buf, 0x40, 1001, 11);
    write_blk(&mut cpu_buf, 0x80, 2002, 22);
    write_blk(&mut cpu_buf, 0xc0, 3003, 33);
    write_xtlb(&mut cpu_buf, 0x4000_0000, 0, 11);
    write_xtlb(&mut cpu_buf, 0x4000_1000, 0, 22);
    write_xtlb(&mut cpu_buf, 0x4000_2000, 1, 33);

    let mut regs = [0u64; 40];
    let mut cur_val: i64 = 0;
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut ctx = NativeCtx::new_fast(
        regs.as_mut_ptr() as *mut u8,
        std::ptr::null_mut(),
        std::ptr::null(),
        0,
        irq.as_ptr() as *const u8,
        0,
        0,
        &mut cur_val as *mut i64,
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
        0,
        std::ptr::null(),
        std::ptr::null(),
        blk.func as usize,
    );
    ctx.cpu_ptr = cpu_buf.as_ptr();
    ctx.tlb_x_ptr = unsafe { cpu_buf.as_ptr().add(tlb_x_off) };
    ctx.xtlb_set_mask = (xtlb_sets - 1) as u64;
    ctx.block_op_tgen_off = (block_op_off as u64) | ((block_tgen_off as u64) << 32);
    ctx.xtlb_stride_gen = (sizeof_xtlb as u64) | ((xtlb_gen_off as u64) << 32);

    // 1. All valid: M0 (+1=1) -> M1 (+10=11, jl-3) -> M2 (+100=111 < 150, jl-4)
    //    -> M1 (+10=121, checked_mask hit!, jl-3) -> M2 (+100=221 >= 150, jl-4) -> exit!
    regs[0] = 0;
    let r_ok = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    assert_eq!(r_ok, ((100 - 3 - 4 - 3 - 4) << 8) | CODE_DONE);
    assert_eq!(regs[0], 221);
    assert_eq!(regs[32], 0x4000_2010);

    // 2. Stale `Block.op` on M1 -> stops before M1 with `CODE_DONE_STOP == 66`,
    //    `*cur_ptr == -1`, `PC == M1.start_pc`, zero budget charged for M1!
    write_blk(&mut cpu_buf, 0x80, 9999, 22);
    regs[0] = 0;
    cur_val = 0;
    let r_op_stale = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    assert_eq!(r_op_stale, (100 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 1);
    assert_eq!(regs[32], 0x4000_1000);
    assert_eq!(cur_val, -1);

    // 3. Restore M1, invalidate M2 via SMC (`Block.tgen = u64::MAX`):
    //    executes M0 -> M1 (jl - 3 = 97), then stops before M2 (`CODE_DONE_STOP == 66`)!
    write_blk(&mut cpu_buf, 0x80, 2002, 22);
    write_blk(&mut cpu_buf, 0xc0, 3003, u64::MAX);
    regs[0] = 0;
    cur_val = 0;
    let r_tgen_stale = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    assert_eq!(r_tgen_stale, (97 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 11);
    assert_eq!(regs[32], 0x4000_2000);
    assert_eq!(cur_val, -2);
}

#[test]
fn ro_sealed_v2_to_non_ro_sealed_v2_tail_link_and_entry_stale_stop66() {
    // 1. `ro_sealed` v2 caller A (0x4000_0000):
    //    X0 += 5; X1 += 7; goto 0x4000_1000 (or 0x4000_2000 via TailLink)
    let a_imms = [5u64, 7u64, 0x4000_1000u64];
    let a_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Add64, IrTy::I64, 0, 4, 5, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 6, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 2),
    ];
    let a_wire = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&a_imms, &a_insts, 0x4000_0000, 0x10, 4)],
    );

    // 2. `!ro_sealed` v2 target B (2 members):
    //    M0 (0x4000_1000, n_insn=3, expected_op=1111, block_off=0x40): X0 += 100; goto M1
    //    M1 (0x4000_2000, n_insn=5, expected_op=2222, block_off=0x80): X0 += 1000; goto 0x4000_9000
    let b0_imms = [100u64, 0x4000_2000u64];
    let b0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let b1_imms = [1000u64, 0x4000_9000u64];
    let b1_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let b_members: &[(&[u64], &[WireInst], u64, u16, u16, u32, u32)] = &[
        (&b0_imms, &b0_insts, 0x4000_1000, 0x10, 3, 1111, 0x40),
        (&b1_imms, &b1_insts, 0x4000_2000, 0x10, 5, 2222, 0x80),
    ];
    let mut b_wire = Vec::new();
    b_wire.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
    b_wire.extend_from_slice(&KWIR_VERSION_V2.to_le_bytes());
    b_wire.extend_from_slice(&0u16.to_le_bytes()); // !FLAG_RO_SEALED
    b_wire.extend_from_slice(&(b_members.len() as u16).to_le_bytes());
    b_wire.extend_from_slice(&0u16.to_le_bytes());
    b_wire.extend_from_slice(&0u32.to_le_bytes());
    b_wire.extend_from_slice(&0x4000_1000u64.to_le_bytes());
    b_wire.extend_from_slice(&0x10u32.to_le_bytes());
    b_wire.extend_from_slice(&0x18u32.to_le_bytes());
    let mut payload_off = KWIR_V2_HEADER_SIZE + b_members.len() * KWIR_V2_MEMBER_SIZE;
    for &(imms, insts, spc, ep_off, n_insn, exp_op, boff) in b_members {
        b_wire.extend_from_slice(&0u16.to_le_bytes());
        b_wire.extend_from_slice(&(insts.len() as u16).to_le_bytes());
        b_wire.extend_from_slice(&(imms.len() as u16).to_le_bytes());
        b_wire.extend_from_slice(&n_insn.to_le_bytes());
        b_wire.extend_from_slice(&ep_off.to_le_bytes());
        b_wire.extend_from_slice(&0u16.to_le_bytes());
        b_wire.extend_from_slice(&exp_op.to_le_bytes());
        b_wire.extend_from_slice(&spc.to_le_bytes());
        b_wire.extend_from_slice(&boff.to_le_bytes());
        b_wire.extend_from_slice(&(payload_off as u32).to_le_bytes());
        payload_off += imms.len() * 8 + insts.len() * KWIR_INST_SIZE;
    }
    for &(imms, insts, ..) in b_members {
        for &imm in imms {
            b_wire.extend_from_slice(&imm.to_le_bytes());
        }
        for w in insts {
            b_wire.push(w.op as u8);
            b_wire.push(w.ty as u8);
            b_wire.push(w.fl);
            b_wire.push(w.aux);
            b_wire.extend_from_slice(&w.a.to_le_bytes());
            b_wire.extend_from_slice(&w.b.to_le_bytes());
            b_wire.extend_from_slice(&w.c.to_le_bytes());
            b_wire.extend_from_slice(&w.aux16.to_le_bytes());
        }
    }

    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    let blk_a = compiler.compile_kwir(&a_wire).expect("compile ro_sealed A");
    let blk_b = compiler
        .compile_kwir(&b_wire)
        .expect("compile !ro_sealed B");
    assert!(blk_a.ro_sealed);
    assert!(!blk_b.ro_sealed);

    // Prelink A (0x4000_1000) -> B member 0 (n_insn = 3, slot_word = 0x8002).
    assert_eq!(
        compiler
            .prelink_range(blk_a.link_start, blk_a.link_end, |pc| {
                if pc == 0x4000_1000 {
                    Some((2, blk_b.func as usize, 0, 3, 0x8002))
                } else {
                    None
                }
            })
            .len(),
        1
    );

    let mut cpu_buf = vec![0u8; 0x1000];
    let block_op_off: usize = 4;
    let block_tgen_off: usize = 8;
    let tlb_x_off: usize = 0x200;
    let xtlb_sets: usize = 16;
    let sizeof_xtlb: usize = 24;
    let xtlb_gen_off: usize = 8;
    let write_blk = |buf: &mut [u8], boff: usize, op: u32, tgen: u64| {
        buf[boff + block_op_off..boff + block_op_off + 4].copy_from_slice(&op.to_le_bytes());
        buf[boff + block_tgen_off..boff + block_tgen_off + 8]
            .copy_from_slice(&tgen.to_le_bytes());
    };
    let write_xtlb = |buf: &mut [u8], pc: u64, way: usize, xgen: u64| {
        let xset = ((pc >> 12) as usize) & (xtlb_sets - 1);
        let off = tlb_x_off + (2 * xset + way) * sizeof_xtlb + xtlb_gen_off;
        buf[off..off + 8].copy_from_slice(&xgen.to_le_bytes());
    };
    write_blk(&mut cpu_buf, 0x40, 1111, 11);
    write_blk(&mut cpu_buf, 0x80, 2222, 22);
    write_xtlb(&mut cpu_buf, 0x4000_1000, 0, 11);
    write_xtlb(&mut cpu_buf, 0x4000_2000, 1, 22);

    let mut regs = [0u64; 40];
    let mut cur_val: i64 = 0;
    let mut cur_slot_val: u32 = 0x8001;
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut ctx = NativeCtx::new_fast(
        regs.as_mut_ptr() as *mut u8,
        std::ptr::null_mut(),
        std::ptr::null(),
        0,
        irq.as_ptr() as *const u8,
        0,
        0,
        &mut cur_val as *mut i64,
        std::ptr::null_mut(),
        &mut cur_slot_val as *mut u32,
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
        0,
        std::ptr::null(),
        std::ptr::null(),
        blk_a.func as usize,
    );
    ctx.cpu_ptr = cpu_buf.as_ptr();
    ctx.tlb_x_ptr = unsafe { cpu_buf.as_ptr().add(tlb_x_off) };
    ctx.xtlb_set_mask = (xtlb_sets - 1) as u64;
    ctx.block_op_tgen_off = (block_op_off as u64) | ((block_tgen_off as u64) << 32);
    ctx.xtlb_stride_gen = (sizeof_xtlb as u64) | ((xtlb_gen_off as u64) << 32);

    // 1. Valid M0 & M1: `ro_sealed A` -> TailLink -> `!ro_sealed B (M0 -> M1)` executes cleanly!
    regs[0] = 1;
    regs[1] = 2;
    regs[29] = 0xaaaa;
    regs[31] = 0xbbbb;
    cur_val = 0;
    cur_slot_val = 0x8001;
    let r_ok = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    assert_eq!(r_ok, ((100 - 3 - 5) << 8) | CODE_DONE);
    assert_eq!(regs[0], 1 + 5 + 100 + 1000);
    assert_eq!(regs[1], 2 + 7);
    assert_eq!(regs[32], 0x4000_9000);
    assert_eq!(cur_slot_val, 0x8002);
    assert_eq!(cur_val, -2);

    // 2. Stale `Block.op` on entry member M0: A tail-calls B -> B's entry stale check bails
    //    with `CODE_DONE_STOP (66)`, refunds `M0.n_insn (3)` back to `100`, flushes
    //    passthrough regs `(sp, fp, x0, x1)` updated by A, sets `PC = M0.start_pc`,
    //    `*cur_slot_ptr = 0x8002`, and `*cur_ptr = -1`!
    write_blk(&mut cpu_buf, 0x40, 9999, 11);
    regs[0] = 1;
    regs[1] = 2;
    regs[29] = 0xaaaa;
    regs[31] = 0xbbbb;
    cur_val = 0;
    cur_slot_val = 0x8001;
    let r_stale_m0 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    assert_eq!(r_stale_m0, (100 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 6, "A's X0 update must be flushed on B entry stale bail");
    assert_eq!(regs[1], 9, "A's X1 update must be flushed on B entry stale bail");
    assert_eq!(regs[29], 0xaaaa);
    assert_eq!(regs[31], 0xbbbb);
    assert_eq!(regs[32], 0x4000_1000);
    assert_eq!(cur_slot_val, 0x8002);
    assert_eq!(cur_val, -1);

    // 3. Stale `Block.tgen` on non-zero entry member M1 (`entry_m = 1`):
    //    Repatch A's link to enter B at `entry_m = 1` (`n_insn = 5`), invalidate M1's tgen,
    //    and verify `br_table` -> `check_blks[1]` bails cleanly with `CODE_DONE_STOP (66)`,
    //    refunding `M1.n_insn (5)` back to `100`, `PC = 0x4000_2000`, `*cur_ptr = -2`!
    write_blk(&mut cpu_buf, 0x40, 1111, 11);
    write_blk(&mut cpu_buf, 0x80, 2222, u64::MAX);
    compiler.clear_link_range(blk_a.link_start, blk_a.link_end);
    assert_eq!(
        compiler
            .prelink_range(blk_a.link_start, blk_a.link_end, |pc| {
                if pc == 0x4000_1000 {
                    Some((2, blk_b.func as usize, 1, 5, 0x8002))
                } else {
                    None
                }
            })
            .len(),
        1
    );
    regs[0] = 10;
    regs[1] = 20;
    cur_val = 0;
    cur_slot_val = 0x8001;
    let r_stale_m1 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    assert_eq!(r_stale_m1, (100 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 15);
    assert_eq!(regs[1], 27);
    assert_eq!(regs[32], 0x4000_2000);
    assert_eq!(cur_slot_val, 0x8002);
    assert_eq!(cur_val, -2);
}

#[test]
fn term_svc_fast_path_intra_region_tail_link_and_fallback() {
    unsafe extern "C" fn test_fast_svc(ctx: *mut NativeCtx) -> i32 {
        let regs = unsafe { (*ctx).x_ptr as *mut u64 };
        let nr = unsafe { *regs.add(8) };
        if nr == 172 {
            let tag = unsafe { (*ctx).syscall_host_data as usize as u64 };
            unsafe {
                *regs.add(0) = tag;
            }
            return 1;
        }
        0
    }

    // 1. v2 region with intra-region TermSvc (M0 end_pc == M1 start_pc):
    //    M0 (0x4000_0000, end_pc = 0x4000_0010): X0 = 0; TermSvc
    //    M1 (0x4000_0010, end_pc = 0x4000_0020): X0 = X0 + 5; goto 0x4000_9000
    let m0_imms = [0u64];
    let m0_insts = [
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermSvc, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0),
    ];
    let m1_imms = [5u64, 0x4000_9000u64];
    let m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let intra_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[
            (&m0_imms, &m0_insts, 0x4000_0000, 0x10, 2),
            (&m1_imms, &m1_insts, 0x4000_0010, 0x10, 3),
        ],
    );

    // 2. v2 region with external TermSvc (`end_pc = 0x4000_2000` -> TailLink to Region B!):
    let ext_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&m0_imms, &m0_insts, 0x4000_1ff0, 0x10, 2)],
    );
    let rb_imms = [7u64, 0x4000_9999u64];
    let rb_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let rb_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&rb_imms, &rb_insts, 0x4000_2000, 0x10, 4)],
    );

    // 3. v1 block with TermSvc:
    let v1_bytes = encode_test_wire(&m0_insts, &m0_imms, 0x4000_3000, 0x10, 2, FLAG_RO_SEALED);

    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    let blk_intra = compiler.compile_kwir(&intra_bytes).expect("compile intra svc");
    let blk_ext = compiler.compile_kwir(&ext_bytes).expect("compile ext svc");
    let blk_rb = compiler.compile_kwir(&rb_bytes).expect("compile rb");
    let blk_v1 = compiler.compile_kwir(&v1_bytes).expect("compile v1 svc");

    // Prelink `blk_ext` TermSvc static TailLink -> `blk_rb`!
    let patched = compiler.prelink_range(blk_ext.link_start, blk_ext.link_end, |pc| {
        if pc == 0x4000_2000 {
            Some((9, blk_rb.func as usize, 0, 4, 0x8009))
        } else {
            None
        }
    });
    assert_eq!(patched.len(), 1);

    let mut regs = [0u64; 40];
    let mut cur_val: i64 = 0;
    let mut cur_slot_val: u32 = 0x8001;
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut ctx = NativeCtx::new_fast(
        regs.as_mut_ptr() as *mut u8,
        std::ptr::null_mut(),
        std::ptr::null(),
        0,
        irq.as_ptr() as *const u8,
        0,
        0,
        &mut cur_val as *mut i64,
        std::ptr::null_mut(),
        &mut cur_slot_val as *mut u32,
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
        0,
        std::ptr::null(),
        std::ptr::null(),
        blk_intra.func as usize,
    );

    // A. `syscall_fast_fn == 0`: returns `CODE_SYSCALL == 67`.
    regs[8] = 172;
    assert_eq!(
        unsafe { compiler.call_block(blk_intra.func, &mut ctx, 100) },
        (100 << 8) | CODE_SYSCALL
    );
    assert_eq!(regs[32], 0x4000_0010);

    // B. `syscall_fast_fn` returns 0 (unhandled nr=999): returns `CODE_SYSCALL == 67`.
    ctx.syscall_fast_fn = test_fast_svc as *const () as usize;
    ctx.syscall_host_data = 42usize as *mut std::ffi::c_void;
    regs[8] = 999;
    assert_eq!(
        unsafe { compiler.call_block(blk_intra.func, &mut ctx, 100) },
        (100 << 8) | CODE_SYSCALL
    );

    // C. Intra-region handled (`nr = 172` -> `x0 = 42`): jumps straight to M1 (`x0 = 42 + 5 = 47`)!
    regs[8] = 172;
    let r_intra = unsafe { compiler.call_block(blk_intra.func, &mut ctx, 100) };
    assert_eq!(r_intra, ((100 - 3) << 8) | CODE_DONE);
    assert_eq!(regs[0], 47);
    assert_eq!(regs[32], 0x4000_9000);

    // D. External v2 `TermSvc` handled (`nr = 172` -> `x0 = 42`): direct TailLink to `blk_rb` (`x0 = 42 + 7 = 49`)!
    regs[8] = 172;
    ctx.cur_fn = blk_ext.func as usize;
    let r_ext = unsafe { compiler.call_block(blk_ext.func, &mut ctx, 100) };
    assert_eq!(r_ext, ((100 - 4) << 8) | CODE_DONE);
    assert_eq!(regs[0], 49);
    assert_eq!(regs[32], 0x4000_9999);
    assert_eq!(cur_slot_val, 0x8009);

    // E. v1 `TermSvc` handled -> returns `CODE_DONE == 64` with `x0 = 42`, `pc = 0x4000_3010`!
    regs[8] = 172;
    let r_v1 = unsafe { compiler.call_block(blk_v1.func, &mut ctx, 100) };
    assert_eq!(r_v1, (100 << 8) | CODE_DONE);
    assert_eq!(regs[0], 42);
    assert_eq!(regs[32], 0x4000_3010);
}


#[test]
fn v2_to_v1_self_loop_side_exit_to_v2_bidirectional_tail_link_and_cur_ptr() {
    // Region A (`v2`, `FLAG_RO_SEALED`, start 0x4000_0000, n_insn = 4):
    //   SP += 16; FP += 32; X0 += 1; X1 += 10; X5 = 777; goto 0x4000_1000 (v1 self_loop B!)
    let ra_imms = [16u64, 32u64, 1u64, 10u64, 777u64, 0x4000_1000u64];
    let ra_insts = [
        wi(IrOp::GetX, IrTy::I64, 31, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 31, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 29, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Add64, IrTy::I64, 0, 4, 5, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 29, 6, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),
        wi(IrOp::Add64, IrTy::I64, 0, 8, 9, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 10, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3),
        wi(IrOp::Add64, IrTy::I64, 0, 12, 13, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 14, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 4),
        wi(IrOp::SetX, IrTy::Void, 5, 16, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 5),
    ];
    let ra_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&ra_imms, &ra_insts, 0x4000_0000, 0x20, 4)],
    );

    // v1 self_loop B (`FLAG_RO_SEALED | FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_HW_MMU`,
    //   start 0x4000_1000, end 0x4000_1020, n_insn = 6):
    //   b = *(u8*)[X0] (op 0)
    //   if b == 0xFF: deferred SetX(X1, X1 + 1000); SideExit(k=1 -> refund 6-(1+1)=4, target=0x4000_2000)
    //   X1 += b; X0 += 1; X2 -= 1; while X2 != 0 loop to 0x4000_1000 else fallthrough 0x4000_1020
    let b_imms = [
        0xffu64,        // 0
        1000u64,        // 1
        0x4000_2000u64, // 2: SideExit target (Region C)
        1u64,           // 3
        0u64,           // 4
        0x4000_1000u64, // 5: self_loop back-edge target
    ];
    let mut deferred_set_x1 = wi(IrOp::SetX, IrTy::Void, 1, 6, NO_VAL, NO_VAL, 0);
    deferred_set_x1.fl = FL_SUB;
    let mut term_loop = wi(IrOp::TermCond, IrTy::Void, 0, 17, NO_VAL, NO_VAL, 5);
    term_loop.fl = FL_SUB;
    let b_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: X0 (src)
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 0),         // 1: b = *(u8*)X0 (op 0)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 2: 0xff
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Eq as u8, 1, 2, NO_VAL, 0),  // 3: b == 0xff
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),       // 4: X1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),        // 5: 1000
        wi(IrOp::Add64, IrTy::I64, 0, 4, 5, NO_VAL, 0),                // 6: X1 + 1000
        deferred_set_x1,                                                // 7: cold deferred X1 = X1 + 1000
        wi(IrOp::SideExit, IrTy::Void, 1, 3, NO_VAL, NO_VAL, 2),       // 8: SideExit k=1 -> 0x4000_2000
        wi(IrOp::Add64, IrTy::I64, 0, 4, 1, NO_VAL, 0),                // 9: X1 + b
        wi(IrOp::SetX, IrTy::Void, 1, 9, NO_VAL, NO_VAL, 0),           // 10: X1 = X1 + b
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3),        // 11: 1
        wi(IrOp::Add64, IrTy::I64, 0, 0, 11, NO_VAL, 0),               // 12: X0 + 1
        wi(IrOp::SetX, IrTy::Void, 0, 12, NO_VAL, NO_VAL, 0),          // 13: X0 = X0 + 1
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),       // 14: X2
        wi(IrOp::Sub64, IrTy::I64, 0, 14, 11, NO_VAL, 0),              // 15: X2 - 1
        wi(IrOp::SetX, IrTy::Void, 2, 15, NO_VAL, NO_VAL, 0),          // 16: X2 = X2 - 1
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 15, 11, NO_VAL, 0), // placeholder replaced below
        term_loop,                                                      // 18: back-edge if X2 != 0
    ];
    // Fix inst 17 to compare X2 - 1 != 0 (using imm 4 = 0).
    let mut b_insts = b_insts.to_vec();
    b_insts[17] = wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 4); // 17: 0
    b_insts[18] = wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 15, 17, NO_VAL, 0); // 18: X2 - 1 != 0
    let mut term_loop2 = wi(IrOp::TermCond, IrTy::Void, 0, 18, NO_VAL, NO_VAL, 5);
    term_loop2.fl = FL_SUB;
    b_insts.push(term_loop2); // 19: back-edge
    let b_bytes = encode_test_wire_full(
        &b_insts,
        &b_imms,
        0x4000_1000,
        0,
        0x20,
        0,
        6,
        FLAG_RO_SEALED | FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_HW_MMU,
    );

    // Verify zero regression on `v1 self_loop` loop body codegen:
    // 1. Neither `entry` nor `loop_head` loads `cur_ptr` (`CTX_CUR_PTR_OFF`).
    // 2. Unused passthrough regs (`SP=X31`, `FP=X29`) are NOT promoted across `loop_head`.
    // 3. NO `in_pt` entry param (`sp, fp, x0, x1`) is used anywhere in `loop_head` or
    //    any block reachable from `loop_head` (zero extra live regs across the inner loop!).
    let mut check_pool = TailLinkPool::new();
    let (clif_b, _hdr_b) = build_clif_function_with_opts(
        &b_bytes,
        0,
        CallConv::Tail,
        BuildOpts::default(),
        Some(&mut check_pool),
    )
    .expect("build v1 self_loop CLIF");
    let blocks: Vec<_> = clif_b.layout.blocks().collect();
    let entry_blk = blocks[0];
    let loop_head_blk = blocks[1];
    let entry_params = clif_b.dfg.block_params(entry_blk);
    let ctx_param = entry_params[0];
    let in_pt_vals = [
        entry_params[2],
        entry_params[3],
        entry_params[4],
        entry_params[5],
    ];
    // `b_insts` only references X0, X1, X2 (+ 1 `loop_window` for the byte load):
    // `loop_head` MUST have 1 (jl) + 3 (X0, X1, X2) + 1 (window) = 5 params (NO unused SP/FP!).
    assert_eq!(
        clif_b.dfg.block_params(loop_head_blk).len(),
        5,
        "loop_head must not promote unused SP/FP passthrough regs"
    );
    // Identify the direct pre-loop `v1_prologue_irq_stop_blk` (if any) from `entry`'s terminator.
    let entry_term = clif_b.layout.last_inst(entry_blk).unwrap();
    let mut pre_loop_stop_blk = None;
    for bcall in clif_b.dfg.insts[entry_term].branch_destination(
        &clif_b.dfg.jump_tables,
        &clif_b.dfg.exception_tables,
    ) {
        let dst = bcall.block(&clif_b.dfg.value_lists);
        if dst != loop_head_blk {
            pre_loop_stop_blk = Some(dst);
        }
    }
    for &blk in &blocks {
        if blk == entry_blk || Some(blk) == pre_loop_stop_blk {
            continue;
        }
        for inst in clif_b.layout.block_insts(blk) {
            for v in clif_b.dfg.inst_values(inst) {
                assert!(
                    !in_pt_vals.contains(&v),
                    "in_pt param {v:?} must NEVER be live after entry (found in {blk:?})"
                );
            }
        }
    }
    for blk in [entry_blk, loop_head_blk] {
        for inst in clif_b.layout.block_insts(blk) {
            if let cranelift_codegen::ir::InstructionData::Load {
                arg, offset, ..
            } = clif_b.dfg.insts[inst]
            {
                assert!(
                    !(arg == ctx_param && i32::from(offset) == CTX_CUR_PTR_OFF),
                    "cur_ptr must NOT be loaded in hot entry/loop_head of v1 self_loop"
                );
            }
        }
    }

    // Region C (`v2`, `FLAG_RO_SEALED`, start 0x4000_2000, n_insn = 3):
    //   X3 = X1 + X5; SP += 8; FP += 16; goto 0x4000_9999
    let rc_imms = [8u64, 16u64, 0x4000_9999u64];
    let rc_insts = [
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 5, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 3, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 31, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 4, 5, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 31, 6, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 29, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Add64, IrTy::I64, 0, 8, 9, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 29, 10, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 2),
    ];
    let rc_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&rc_imms, &rc_insts, 0x4000_2000, 0x18, 3)],
    );

    let tuning = NativeJitTuning {
        opt_level: "speed",
        v1_tail_links: true,
        ..NativeJitTuning::default()
    };
    let mut compiler = NativeJitCompiler::with_tuning(tuning).expect("init compiler");
    let blk_a = compiler.compile_kwir(&ra_bytes).expect("compile A");
    let blk_b = compiler.compile_kwir(&b_bytes).expect("compile B");
    let blk_c = compiler.compile_kwir(&rc_bytes).expect("compile C");
    assert!(blk_b.ro_sealed && blk_b.is_self_loop && !blk_b.is_region);
    // `v1 self_loop` B allocates 2 TailLinks ONLY for its cold exit edges
    // (1 for `SideExit` -> 0x4000_2000, 1 for `TermCond` fallthrough -> 0x4000_1020),
    // and ZERO for its hot back-edge!
    assert_eq!(blk_b.link_end - blk_b.link_start, 2);

    // Prelink A -> B (v2 -> v1 self_loop) AND B's SideExit -> C (v1 self_loop -> v2)!
    assert_eq!(
        compiler
            .prelink_range(blk_a.link_start, blk_a.link_end, |pc| {
                if pc == 0x4000_1000 {
                    Some((2, blk_b.func as usize, 0, 6, 0x8002))
                } else {
                    None
                }
            })
            .len(),
        1
    );
    assert_eq!(
        compiler
            .prelink_range(blk_b.link_start, blk_b.link_end, |pc| {
                if pc == 0x4000_2000 {
                    Some((3, blk_c.func as usize, 0, 3, 0x8003))
                } else {
                    None
                }
            })
            .len(),
        1
    );

    let mut gva = vec![0u8; 8192];
    let mut hw_perm = vec![0u8; 4];
    hw_perm[0] = 0x03; // page 0 RW
    hw_perm[1] = 0x00; // page 1 unmapped (for handback test)

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut cur_val: i64 = 0x1234_5678;
    let mut cur_slot_val: u32 = 0x8001;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_ptr: &mut cur_val as *mut i64,
        cur_slot_ptr: &mut cur_slot_val as *mut u32,
        ..Default::default()
    };

    // 1. `v2 A -> v1 self_loop B (3 iters + 4th iter SideExit) -> v2 C` end-to-end
    //    purely in native machine code via `TailLink` without returning to host!
    //    B self-refunds `n_insn - (k + 1) = 6 - 2 = 4` onto `jl`, reloads unpromoted
    //    `(SP, FP)` in the cold exit block, and tail-calls `C` (charging 3)!
    assert!(!blk_b.has_side_exit);
    gva[1] = 10;
    gva[2] = 20;
    gva[3] = 30;
    gva[4] = 0xff;
    regs.fill(0);
    regs[0] = 0;      // A increments to 1
    regs[1] = 5;      // A adds 10 -> 15; B adds 10+20+30 -> 75; SideExit deferred +1000 -> 1075
    regs[2] = 10;     // 3 iters completed -> 7
    regs[29] = 0x2000;
    regs[31] = 0x8000;
    cur_val = 0x1234_5678;
    cur_slot_val = 0x8001;
    let r1 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    // Budget: 100 - 6 (enter B) - 6*3 (3 back-edges) + 4 (SideExit refund) - 3 (enter C) = 77!
    assert_eq!(r1, (77 << 8) | CODE_DONE);
    assert_eq!(regs[0], 4);
    assert_eq!(regs[1], 1075);
    assert_eq!(regs[2], 7);
    assert_eq!(regs[3], 1075 + 777);
    assert_eq!(regs[5], 777);
    assert_eq!(regs[29], 0x2000 + 32 + 16);
    assert_eq!(regs[31], 0x8000 + 16 + 8);
    assert_eq!(regs[32], 0x4000_9999);
    assert_eq!(cur_slot_val, 0x8003);
    assert_eq!(cur_val, -1);

    // 2. `v2 A -> v1 B -> SharedHandback` on unmapped page 1:
    //    MUST set `*cur_ptr = -1` (resolving B, NOT A!) and flush all regs!
    gva[0x0ffe] = 1;
    gva[0x0fff] = 2;
    regs.fill(0);
    regs[0] = 0x0ffd; // A increments to 0x0ffe
    regs[1] = 5;      // A -> 15; B processes 0x0ffe (+1=16), 0x0fff (+2=18), faults on 0x1000
    regs[2] = 10;
    regs[29] = 0x2000;
    regs[31] = 0x8000;
    cur_val = 0x1234_5678;
    cur_slot_val = 0x8001;
    let r2 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    assert_eq!(r2, ((100 - 6 - 6 - 6) << 8) | 0); // hand-back at op 0 on 3rd iter
    assert_eq!(cur_slot_val, 0x8002);
    assert_eq!(cur_val, -1, "v1 SharedHandback must store -1 to *cur_ptr");
    assert_eq!(regs[0], 0x1000);
    assert_eq!(regs[1], 18);
    assert_eq!(regs[2], 8);
    assert_eq!(regs[5], 777);
    assert_eq!(regs[29], 0x2020);
    assert_eq!(regs[31], 0x8010);

    // 3. `v2 A -> v1 B -> unlinked TermCond fallthrough (0x4000_1020)`:
    //    MUST set `*cur_ptr = -1` and report a non-null `ctx.pending_link` for `0x4000_1020`!
    gva[1] = 4;
    gva[2] = 5;
    regs.fill(0);
    regs[0] = 0;
    regs[1] = 5;
    regs[2] = 2;
    regs[29] = 0x2000;
    regs[31] = 0x8000;
    cur_val = 0x1234_5678;
    cur_slot_val = 0x8001;
    ctx.pending_link = std::ptr::null_mut();
    let r3 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    assert_eq!(r3, ((100 - 6 - 6) << 8) | CODE_DONE);
    assert_eq!(cur_slot_val, 0x8002);
    assert_eq!(cur_val, -1, "v1 exit must store -1 to *cur_ptr");
    assert!(
        !ctx.pending_link.is_null(),
        "v1 self_loop TermCond fallthrough must expose TailLink for runtime patching"
    );
    assert_eq!(unsafe { (*ctx.pending_link).target_pc }, 0x4000_1020);
    assert_eq!(regs[0], 3);
    assert_eq!(regs[1], 15 + 4 + 5);
    assert_eq!(regs[2], 0);
    assert_eq!(regs[29], 0x2020);
    assert_eq!(regs[31], 0x8010);
    assert_eq!(regs[32], 0x4000_1020);

    // 4. `v2 A -> v1 B -> stop_blk` on back-edge budget exhaustion:
    //    MUST set `*cur_ptr = -1` and `PC = B.start_pc`!
    regs.fill(0);
    regs[0] = 0;
    regs[1] = 5;
    regs[2] = 10;
    regs[29] = 0x2000;
    regs[31] = 0x8000;
    cur_val = 0x1234_5678;
    cur_slot_val = 0x8001;
    let r4 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 10) }; // 10 - 6 = 4 < 6 -> stop_blk
    assert_eq!(r4, (4 << 8) | CODE_DONE_STOP);
    assert_eq!(cur_slot_val, 0x8002);
    assert_eq!(cur_val, -1, "v1 stop_blk must store -1 to *cur_ptr");
    assert_eq!(regs[32], 0x4000_1000);
    assert_eq!(regs[0], 2);
    assert_eq!(regs[1], 15 + 4);
    assert_eq!(regs[2], 9);
    assert_eq!(regs[29], 0x2020);
    assert_eq!(regs[31], 0x8010);

    // 5. `SpeedRecompiler::recompile_with_existing_links` on `v1 self_loop` B:
    //    MUST bind the exact same 2-link range (already prelinked `SideExit -> C`!)
    //    and execute `B_t1 -> C` cleanly in native machine code!
    let mut recomp = SpeedRecompiler::new(tuning).expect("init SpeedRecompiler");
    let (b_base, b_len) = compiler
        .link_range_base_ptr(blk_b.link_start, blk_b.link_end)
        .expect("B link range");
    assert_eq!(b_len, 2);
    let b_t1_code = recomp
        .recompile_with_existing_links(&b_bytes, b_base, b_len)
        .expect("Tier-1 recompile v1 self_loop B");
    let blk_b1 = compiler
        .install_precompiled_code(&b_t1_code, blk_b)
        .expect("install Tier-1 B");
    gva[1] = 10;
    gva[2] = 20;
    gva[3] = 30;
    gva[4] = 0xff;
    regs.fill(0);
    regs[0] = 1;
    regs[1] = 15;
    regs[2] = 10;
    regs[5] = 777;
    regs[29] = 0x2020;
    regs[31] = 0x8010;
    cur_val = 0x1234_5678;
    cur_slot_val = 0x8002;
    let r5 = unsafe { compiler.call_block(blk_b1.func, &mut ctx, 94) };
    // 94 - 6*3 (3 back-edges) + 4 (SideExit refund) - 3 (enter C) = 77!
    assert_eq!(r5, (77 << 8) | CODE_DONE);
    assert_eq!(regs[3], 1075 + 777);
    assert_eq!(regs[29], 0x2020 + 16);
    assert_eq!(regs[31], 0x8010 + 8);
    assert_eq!(regs[32], 0x4000_9999);
    assert_eq!(cur_slot_val, 0x8003);
    assert_eq!(cur_val, -1);

    // 6. `RelocatableKwirArtifact` (`KWRA` v3) round-trip on `v1 self_loop` with
    //    `SideExit` + `TermCond` fallthrough `TailLink`s (including ASLR rebase!).
    let b_pic_bytes = encode_test_wire_full(
        &b_insts,
        &b_imms,
        0x4000_1000,
        0,
        0x20,
        0,
        6,
        FLAG_RO_SEALED | FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_HW_MMU | FLAG_PIC_PC,
    );
    let (_blk_b_pic, art_b) = compiler
        .compile_kwir_relocatable(&b_pic_bytes)
        .expect("compile relocatable v1 self_loop B");
    assert!(art_b.is_self_loop && art_b.ro_sealed && art_b.is_pc_relocatable());
    assert_eq!(art_b.link_count(), 2);
    let art_bin = art_b.to_bytes();
    assert_eq!(u32::from_le_bytes(art_bin[4..8].try_into().unwrap()), KWRA_VERSION);
    let art_dec = RelocatableKwirArtifact::from_bytes(&art_bin).expect("decode KWRA v3");
    assert_eq!(art_dec, art_b);

    let rebased_pc_b = 0x7000_1000u64;
    let rebased_side_pc = 0x7000_2000u64;
    let rebased_fall_pc = 0x7000_1020u64;
    let blk_b_rebased = compiler
        .install_relocatable_artifact_at(&art_dec, rebased_pc_b)
        .expect("install rebased v1 self_loop B");
    assert_eq!(blk_b_rebased.link_end - blk_b_rebased.link_start, 2);
    // Prelink rebased SideExit (`0x7000_2000`) -> `blk_c`!
    assert_eq!(
        compiler
            .prelink_range(blk_b_rebased.link_start, blk_b_rebased.link_end, |pc| {
                if pc == rebased_side_pc {
                    Some((3, blk_c.func as usize, 0, 3, 0x8003))
                } else {
                    None
                }
            })
            .len(),
        1
    );
    regs.fill(0);
    regs[0] = 1;
    regs[1] = 15;
    regs[2] = 10;
    regs[5] = 777;
    regs[29] = 0x2020;
    regs[31] = 0x8010;
    cur_val = 0x1234_5678;
    cur_slot_val = 0x8004;
    let r6_side = unsafe { compiler.call_block(blk_b_rebased.func, &mut ctx, 94) };
    assert_eq!(r6_side, (77 << 8) | CODE_DONE);
    assert_eq!(regs[3], 1075 + 777);
    assert_eq!(cur_slot_val, 0x8003);
    assert_eq!(cur_val, -1);

    // Also verify rebased fallthrough reports `rebased_fall_pc` + non-null `pending_link`.
    gva[1] = 4;
    gva[2] = 5;
    regs.fill(0);
    regs[0] = 1;
    regs[1] = 15;
    regs[2] = 2;
    regs[29] = 0x2020;
    regs[31] = 0x8010;
    ctx.pending_link = std::ptr::null_mut();
    let r6_fall = unsafe { compiler.call_block(blk_b_rebased.func, &mut ctx, 94) };
    assert_eq!(r6_fall, ((94 - 6) << 8) | CODE_DONE);
    assert_eq!(regs[32], rebased_fall_pc);
    assert!(!ctx.pending_link.is_null());
    assert_eq!(unsafe { (*ctx.pending_link).target_pc }, rebased_fall_pc);
}

#[test]
fn v1_self_loop_zero_passthrough_used_flushes_in_prologue_and_reloads_on_cold_exit() {
    // Tight `v1 self_loop` that uses ONLY X2, X3, X4 (NONE of sp, fp, x0, x1 —
    // modeling DGEMM / SHA-256 inner kernels):
    //   X3 += X4; X2 -= 1; while X2 != 0 loop else fallthrough 0x4000_2000 (v2 C)
    let l_imms = [1u64, 0u64, 0x4000_1000u64];
    let mut l_term = wi(IrOp::TermCond, IrTy::Void, 0, 9, NO_VAL, NO_VAL, 2);
    l_term.fl = FL_SUB;
    let l_insts = [
        wi(IrOp::GetX, IrTy::I64, 3, NO_VAL, NO_VAL, NO_VAL, 0),      // 0: X3
        wi(IrOp::GetX, IrTy::I64, 4, NO_VAL, NO_VAL, NO_VAL, 0),      // 1: X4
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),               // 2: X3 + X4
        wi(IrOp::SetX, IrTy::Void, 3, 2, NO_VAL, NO_VAL, 0),          // 3: X3 = X3 + X4
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),      // 4: X2
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),       // 5: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 4, 5, NO_VAL, 0),               // 6: X2 - 1
        wi(IrOp::SetX, IrTy::Void, 2, 6, NO_VAL, NO_VAL, 0),          // 7: X2 = X2 - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),       // 8: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 6, 8, NO_VAL, 0), // 9: (X2-1) != 0
        l_term,                                                        // 10: back-edge / fallthrough
    ];
    let l_bytes = encode_test_wire_full(
        &l_insts,
        &l_imms,
        0x4000_1000,
        0,
        0x1000, // end_pc = 0x4000_2000
        0,
        4,
        FLAG_RO_SEALED | FLAG_SELF_LOOP,
    );

    // Verify CLIF zero-spill invariant:
    // - `loop_head` has ONLY 1 (jl) + 2 mutable regs (X2, X3) = 3 block params
    //   (read-only loop-invariant X4 is loaded once in `entry`, ZERO passthrough regs!).
    // - ALL 4 `in_pt` values die inside `entry` (ZERO uses in ANY other block, even `irq_stop_blk`!).
    let mut check_pool = TailLinkPool::new();
    let (clif_l, _) = build_clif_function_with_opts(
        &l_bytes,
        0,
        CallConv::Tail,
        BuildOpts::default(),
        Some(&mut check_pool),
    )
    .expect("build CLIF");
    let blocks: Vec<_> = clif_l.layout.blocks().collect();
    let entry_blk = blocks[0];
    let loop_head_blk = blocks[1];
    let entry_params = clif_l.dfg.block_params(entry_blk);
    let in_pt_vals = [
        entry_params[2],
        entry_params[3],
        entry_params[4],
        entry_params[5],
    ];
    assert_eq!(clif_l.dfg.block_params(loop_head_blk).len(), 3);
    for &blk in &blocks[1..] {
        for inst in clif_l.layout.block_insts(blk) {
            for v in clif_l.dfg.inst_values(inst) {
                assert!(
                    !in_pt_vals.contains(&v),
                    "unpromoted in_pt param {v:?} must die in entry (found in {blk:?})"
                );
            }
        }
    }

    // Region A (`v2`, 0x4000_0000): updates all 4 passthrough regs (SP, FP, X0, X1)
    // in registers and tail-calls `L` (0x4000_1000).
    let a_imms = [1u64, 2u64, 3u64, 4u64, 0x4000_1000u64];
    let a_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Add64, IrTy::I64, 0, 4, 5, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 6, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 29, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),
        wi(IrOp::Add64, IrTy::I64, 0, 8, 9, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 29, 10, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 31, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3),
        wi(IrOp::Add64, IrTy::I64, 0, 12, 13, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 31, 14, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 4),
    ];
    let a_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&a_imms, &a_insts, 0x4000_0000, 0x10, 2)],
    );

    // Region C (`v2`, 0x4000_2000): sums X0 + X1 + FP + SP + X3 into X5!
    let c_imms = [0x4000_9000u64];
    let c_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 29, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 2, 3, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 31, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 4, 5, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 3, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 6, 7, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 5, 8, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0),
    ];
    let c_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&c_imms, &c_insts, 0x4000_2000, 0x10, 3)],
    );

    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        opt_level: "speed",
        v1_tail_links: true,
        ..NativeJitTuning::default()
    })
    .expect("init compiler");
    let blk_a = compiler.compile_kwir(&a_bytes).expect("compile A");
    let blk_l = compiler.compile_kwir(&l_bytes).expect("compile L");
    let blk_c = compiler.compile_kwir(&c_bytes).expect("compile C");
    assert_eq!(blk_l.link_end - blk_l.link_start, 1);

    assert_eq!(
        compiler
            .prelink_range(blk_a.link_start, blk_a.link_end, |pc| {
                (pc == 0x4000_1000).then_some((2, blk_l.func as usize, 0, 4, 0x8002))
            })
            .len(),
        1
    );
    assert_eq!(
        compiler
            .prelink_range(blk_l.link_start, blk_l.link_end, |pc| {
                (pc == 0x4000_2000).then_some((3, blk_c.func as usize, 0, 3, 0x8003))
            })
            .len(),
        1
    );

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut cur_val: i64 = 0;
    let mut cur_slot_val: u32 = 0x8001;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_ptr: &mut cur_val as *mut i64,
        cur_slot_ptr: &mut cur_slot_val as *mut u32,
        ..Default::default()
    };

    // 1. Full native chain `A -> L (5 iters) -> C`:
    //    All 4 unpromoted passthrough regs updated in A survive L's prologue flush
    //    and cold-exit reload into C!
    regs[0] = 10;   // A -> 11
    regs[1] = 20;   // A -> 22
    regs[29] = 30;  // A -> 33
    regs[31] = 40;  // A -> 44
    regs[2] = 5;    // 5 iters
    regs[3] = 100;  // + 5 * 7 = 135
    regs[4] = 7;
    let r = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    // Budget: 100 - 4 (enter L) - 4*4 (4 back-edges) - 3 (enter C) = 77
    assert_eq!(r, (77 << 8) | CODE_DONE);
    assert_eq!(regs[0], 11);
    assert_eq!(regs[1], 22);
    assert_eq!(regs[29], 33);
    assert_eq!(regs[31], 44);
    assert_eq!(regs[2], 0);
    assert_eq!(regs[3], 135);
    assert_eq!(regs[5], 11 + 22 + 33 + 44 + 135);
    assert_eq!(regs[32], 0x4000_9000);
    assert_eq!(cur_slot_val, 0x8003);

    // 2. Prologue IRQ stop (`*irqp = 1`) before entering `L`'s loop body:
    //    All 4 passthrough regs updated in A MUST still be flushed to `regs[]`!
    irq.store(1, std::sync::atomic::Ordering::Relaxed);
    regs.fill(0);
    regs[0] = 100;
    regs[1] = 200;
    regs[29] = 300;
    regs[31] = 400;
    regs[2] = 5;
    cur_slot_val = 0x8001;
    let r_irq = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    assert_eq!(r_irq, ((100 - 4) << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 101);
    assert_eq!(regs[1], 202);
    assert_eq!(regs[29], 303);
    assert_eq!(regs[31], 404);
    assert_eq!(regs[2], 5);
    assert_eq!(regs[32], 0x4000_1000);
    assert_eq!(cur_val, -1);
    assert_eq!(cur_slot_val, 0x8002);
}

#[test]
fn v1_ro_sealed_indirect_pic_ras_term_svc_and_speed_recompiler() {
    extern "C" fn test_v1_svc(ctx: *mut NativeCtx) -> u32 {
        unsafe {
            let regs = (*ctx).x_ptr as *mut u64;
            if *regs.add(8) == 172 {
                *regs.add(0) = 50;
                1
            } else {
                0
            }
        }
    }

    // 1. v1 caller (`FLAG_RO_SEALED`, 0x4000_0000..0x4000_0010, n_insn=2):
    //    BLR X2 (`TermIndirect` with FL_W32 -> pushes 0x4000_0010 onto RAS + 2-way PIC!)
    let mut blr = wi(IrOp::TermIndirect, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0);
    blr.fl = FL_W32;
    let caller_insts = [
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
        blr,
    ];
    let caller_bytes = encode_test_wire_full(
        &caller_insts,
        &[],
        0x4000_0000,
        0,
        0x10,
        0,
        2,
        FLAG_RO_SEALED,
    );

    // 2. v1 callee (`FLAG_RO_SEALED`, 0x4000_1000..0x4000_1010, n_insn=3):
    //    X0 += 7; RET X30 (`TermIndirect` with FL_SIGNED -> pops RAS!)
    let callee_imms = [7u64];
    let mut ret_op = wi(IrOp::TermIndirect, IrTy::Void, 0, 4, NO_VAL, NO_VAL, 0);
    ret_op.fl = FL_SIGNED;
    let callee_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 30, NO_VAL, NO_VAL, NO_VAL, 0),
        ret_op,
    ];
    let callee_bytes = encode_test_wire_full(
        &callee_insts,
        &callee_imms,
        0x4000_1000,
        0,
        0x10,
        0,
        3,
        FLAG_RO_SEALED,
    );

    // 3. v1 continuation at 0x4000_0010 (`TermSvc` -> handled -> TailLink to 0x4000_2000!)
    let cont_insts = [wi(IrOp::TermSvc, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0)];
    let cont_bytes = encode_test_wire_full(
        &cont_insts,
        &[],
        0x4000_0010,
        0,
        0x1ff0, // end_pc = 0x4000_2000
        0,
        2,
        FLAG_RO_SEALED,
    );

    // 4. v2 final target at 0x4000_2000: X0 += 9; goto 0x4000_9999
    let fin_imms = [9u64, 0x4000_9999u64];
    let fin_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let fin_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&fin_imms, &fin_insts, 0x4000_2000, 0x10, 4)],
    );

    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        opt_level: "none",
        v1_tail_links: true,
        ..NativeJitTuning::default()
    })
    .expect("init compiler");
    let blk_caller = compiler.compile_kwir(&caller_bytes).expect("compile caller");
    let blk_callee = compiler.compile_kwir(&callee_bytes).expect("compile callee");
    let blk_cont = compiler.compile_kwir(&cont_bytes).expect("compile cont");
    let blk_fin = compiler.compile_kwir(&fin_bytes).expect("compile fin");

    // caller has 1 RAS ret_link + 2 PIC links = 3; callee has 2 PIC links; cont has 1 TermSvc link.
    assert_eq!(blk_caller.link_end - blk_caller.link_start, 3);
    assert_eq!(blk_callee.link_end - blk_callee.link_start, 2);
    assert_eq!(blk_cont.link_end - blk_cont.link_start, 1);

    // Verify Tier-1 SpeedRecompiler matches exact existing TailLink count on all 3 v1 blocks
    // (and rejects mismatched v1_tail_links tuning instead of silently dropping links!).
    let mut recomp_mismatch = SpeedRecompiler::new(NativeJitTuning {
        v1_tail_links: false,
        ..NativeJitTuning::default()
    })
    .expect("recomp off");
    let (base0, len0) = compiler
        .tail_links()
        .range_base_ptr(blk_caller.link_start, blk_caller.link_end)
        .expect("link range");
    assert!(
        recomp_mismatch
            .recompile_with_existing_links(&caller_bytes, base0, len0)
            .is_err(),
        "SpeedRecompiler with v1_tail_links=false must reject non-empty v1 link range"
    );
    let mut recomp = SpeedRecompiler::new(NativeJitTuning {
        v1_tail_links: true,
        ..NativeJitTuning::default()
    })
    .expect("recomp");
    for (wire, blk) in [
        (&caller_bytes, blk_caller),
        (&callee_bytes, blk_callee),
        (&cont_bytes, blk_cont),
    ] {
        let (base, len) = compiler
            .tail_links()
            .range_base_ptr(blk.link_start, blk.link_end)
            .expect("link range");
        let code = recomp
            .recompile_with_existing_links(wire, base, len)
            .expect("Tier-1 recompile v1");
        assert!(!code.is_empty());
    }

    // Prelink:
    // - caller's RAS ret_link (0x4000_0010) -> blk_cont
    // - cont's TermSvc link (0x4000_2000) -> blk_fin
    assert_eq!(
        compiler
            .prelink_range(blk_caller.link_start, blk_caller.link_end, |pc| {
                if pc == 0x4000_0010 {
                    Some((3, blk_cont.func as usize, 0, 2, 0x8003))
                } else {
                    None
                }
            })
            .len(),
        1
    );
    assert_eq!(
        compiler
            .prelink_range(blk_cont.link_start, blk_cont.link_end, |pc| {
                if pc == 0x4000_2000 {
                    Some((4, blk_fin.func as usize, 0, 4, 0x8004))
                } else {
                    None
                }
            })
            .len(),
        1
    );

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut cur_val: i64 = 0x1234;
    let mut cur_slot_val: u32 = 0x8001;
    let mut ctx = NativeCtx::new_fast(
        regs.as_mut_ptr() as *mut u8,
        std::ptr::null_mut(),
        std::ptr::null(),
        0,
        irq.as_ptr() as *const u8,
        0,
        0,
        &mut cur_val as *mut i64,
        std::ptr::null_mut(),
        &mut cur_slot_val as *mut u32,
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
        0,
        std::ptr::null(),
        std::ptr::null(),
        blk_caller.func as usize,
    );
    ctx.syscall_fast_fn = test_v1_svc as *const () as usize;

    // First call to caller: PIC slot 0 misses -> returns pending_link, cur_val = -1.
    regs[0] = 10;
    regs[2] = 0x4000_1000; // BLR target = callee
    regs[30] = 0x4000_0010; // LR = cont
    regs[8] = 172;
    ctx.pending_link = std::ptr::null_mut();
    let r_miss = unsafe { compiler.call_block(blk_caller.func, &mut ctx, 100) };
    assert_eq!(r_miss, (100 << 8) | CODE_DONE);
    assert_eq!(cur_val, -1);
    assert!(!ctx.pending_link.is_null());

    // Patch caller PIC slot 0 -> blk_callee!
    unsafe {
        *ctx.pending_link = TailLink {
            target_fn: blk_callee.func as usize,
            target_pc: 0x4000_1000,
            entry_and_ninsn: 3u64 << 32,
            slot_word: 0x8002,
        };
    }

    // Second call: ZERO host returns through 4 native blocks!
    //   v1 caller (BLR + RAS push) -> v1 callee (+7, RET + RAS pop) -> v1 cont (TermSvc x0=50) -> v2 fin (+9)!
    ctx.ras_top = 0;
    ctx.ras_depth = 0;
    regs[0] = 10;
    regs[2] = 0x4000_1000;
    regs[30] = 0x4000_0010;
    regs[8] = 172;
    cur_slot_val = 0x8001;
    let r_chain = unsafe { compiler.call_block(blk_caller.func, &mut ctx, 100) };
    assert_eq!(r_chain, ((100 - 3 - 2 - 4) << 8) | CODE_DONE);
    assert_eq!(regs[0], 59); // 50 (from svc) + 9 (from fin)
    assert_eq!(regs[32], 0x4000_9999);
    assert_eq!(cur_slot_val, 0x8004);
    assert_eq!(ctx.ras_depth, 0);

    // Unhandled TermSvc in v1 cont after tail-call MUST write `*cur_ptr = -1`!
    ctx.ras_top = 0;
    ctx.ras_depth = 0;
    regs[0] = 10;
    regs[2] = 0x4000_1000;
    regs[30] = 0x4000_0010;
    regs[8] = 999; // unhandled!
    cur_val = 0x1234_5678;
    cur_slot_val = 0x8001;
    let r_svc = unsafe { compiler.call_block(blk_caller.func, &mut ctx, 100) };
    assert_eq!(r_svc, ((100 - 3 - 2) << 8) | CODE_SYSCALL);
    assert_eq!(cur_slot_val, 0x8003);
    assert_eq!(cur_val, -1, "v1 unhandled TermSvc must store -1 to *cur_ptr");
    assert_eq!(regs[0], 17); // 10 + 7 from callee
    assert_eq!(regs[32], 0x4000_2000);
}


#[test]
fn hw_mmu_cold_sw_dtlb_fallback_handles_unmapped_hw_perm_and_preserves_smc_and_faults() {
    // ---- Part 1: Single HwMmu load/store + IR zero-overhead hot-path check ----
    // op 0: X1 = *(u64*)[X0]
    // op 1: *(u64*)[X2] = X1 + 1
    let single_imms = [1u64, 0x4000_9000u64];
    let single_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 1, 2, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemStore, IrTy::Void, 1, 4, 3, NO_VAL, 3),
        wi(IrOp::SetX, IrTy::Void, 1, 3, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 1),
    ];

    // Verify strict zero-overhead hot path in CLIF IR:
    // ZERO loads of mem0_ptr (+96), mem0_safe_limit (+104), tlb_r_ptr (+112),
    // or tlb_w_ptr (+120) in any non-cold block!
    let single_bytes_64 = encode_test_wire(
        &single_insts,
        &single_imms,
        0x4000_0000,
        12,
        3,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let (clif_func, _) = build_clif_function_with_opts(
        &single_bytes_64,
        0,
        CallConv::Tail,
        BuildOpts {
            full_hw_perm: true,
            va_limit_is_4gib: true,
            ..BuildOpts::default()
        },
        None,
    )
    .expect("build HwMmu CLIF");
    let ir_text = clif_func.display().to_string();
    let mut in_cold = false;
    let mut cold_sw_helper_loads = 0usize;
    let mut cold_sw_helper_calls = 0usize;
    for line in ir_text.lines() {
        let t = line.trim();
        if t.starts_with("block") && t.ends_with(':') {
            in_cold = t.contains(" cold:");
            continue;
        }
        let is_sw_ctx_load = t.contains("v0+96")
            || t.contains("v0+104")
            || t.contains("v0+112")
            || t.contains("v0+120");
        assert!(
            !is_sw_ctx_load,
            "outlined cold SW D-TLB fallback must NOT inline v0+96/104/112/120 loads: {t}\n{ir_text}"
        );
        if t.contains("v0+336") {
            assert!(
                in_cold,
                "cold_sw_probe_fn load MUST stay strictly inside cold blocks: {t}\n{ir_text}"
            );
            cold_sw_helper_loads += 1;
        }
        if t.contains("call_indirect") {
            assert!(
                in_cold,
                "cold_sw_probe_fn call MUST stay strictly inside cold blocks: {t}\n{ir_text}"
            );
            cold_sw_helper_calls += 1;
        }
    }
    assert!(
        cold_sw_helper_loads >= 2 && cold_sw_helper_calls >= 2,
        "expected outlined cold_sw_probe_fn loads/calls for both load and store:\n{ir_text}"
    );
    assert!(
        ir_text.contains("preserve_all"),
        "expected CallConv::PreserveAll signature for cold_sw_probe_fn:\n{ir_text}"
    );

    // Execute Part 1 across full_hw_perm={false, true} and mem32={false, true}.
    for full_hw_perm in [false, true] {
        for is_mem32 in [false, true] {
            let flags = FLAG_HAS_MEM | FLAG_HW_MMU | if is_mem32 { FLAG_MEM32 } else { 0 };
            let bytes = encode_test_wire(
                &single_insts,
                &single_imms,
                0x4000_0000,
                12,
                3,
                flags,
            );
            let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
                full_hw_perm,
                va_limit_is_4gib: full_hw_perm,
                ..NativeJitTuning::default()
            })
            .expect("init compiler");
            let blk = compiler.compile_kwir(&bytes).expect("compile single HwMmu");

            let mut gva = vec![0u8; 0x8000];
            let mut mem0 = vec![0u8; 0x8000];
            let mut hw_perm = vec![0u8; (1 << 20) + 2];
            let mut tlb_r = make_empty_tlb();
            let mut tlb_w = make_empty_tlb();

            // Page A (0x0000): hw_perm = RW (0x03) -> executes via gva fast path.
            hw_perm[0] = 0x03;
            // Page B (0x1000): hw_perm = 0x00 (unmapped in hw_perm!), mapped in tlb_r & tlb_w -> mem0[0x2000].
            hw_perm[1] = 0x00;
            map_tlb_page(&mut tlb_r, 0x1000, 0x2000, false);
            map_tlb_page(&mut tlb_w, 0x1000, 0x2000, false);
            // Page C (0x2000): hw_perm = 0x00, tlb_w has code_flag (bit 63) -> SMC store MUST hand back!
            hw_perm[2] = 0x00;
            map_tlb_page(&mut tlb_r, 0x2000, 0x3000, false);
            map_tlb_page(&mut tlb_w, 0x2000, 0x3000, true);
            // Page D (0x3000): hw_perm = 0x00, NOT in tlb_r/tlb_w -> MUST hand back!
            hw_perm[3] = 0x00;
            // Page E (0x4000): hw_perm = 0x00, mapped in tlb_r & tlb_w -> mem0[0x4000], tested for straddle at 0x4ffc!
            hw_perm[4] = 0x00;
            map_tlb_page(&mut tlb_r, 0x4000, 0x4000, false);
            map_tlb_page(&mut tlb_w, 0x4000, 0x4000, false);
            // Page F (0x5000): hw_perm = 0x00, mapped in tlb_r -> OOB host_off (0x9000 > mem0_safe_limit)!
            hw_perm[5] = 0x00;
            map_tlb_page(&mut tlb_r, 0x5000, 0x9000, false);

            let mut regs = [0u64; 100];
            let mut ctx = NativeCtx {
                x_ptr: regs.as_mut_ptr() as *mut u8,
                guest_va_ptr: gva.as_mut_ptr(),
                hw_perm_ptr: hw_perm.as_ptr(),
                hw_va_limit: if full_hw_perm { 1u64 << 32 } else { gva.len() as u64 },
                mem0_ptr: mem0.as_mut_ptr(),
                mem0_safe_limit: (mem0.len() - 16) as u64,
                tlb_r_ptr: tlb_r.as_ptr() as *const u8,
                tlb_w_ptr: tlb_w.as_ptr() as *const u8,
                ..Default::default()
            };

            // Case 1 (Page A): hw_perm fast path reads/writes `gva` (not `mem0`).
            gva[0x100..0x108].copy_from_slice(&0x1111_0000u64.to_le_bytes());
            mem0[0x100..0x108].copy_from_slice(&0xDEAD_DEADu64.to_le_bytes());
            regs[0] = 0x100;
            regs[2] = 0x108;
            let r_a = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
            assert_eq!(r_a, (50 << 8) | CODE_DONE);
            assert_eq!(regs[1], 0x1111_0001);
            assert_eq!(u64::from_le_bytes(gva[0x108..0x110].try_into().unwrap()), 0x1111_0001);

            // Case 2 (Page B): hw_perm == 0x00 -> cold SwDtlb fallback reads/writes `mem0` with 0 handbacks!
            gva[0x1080..0x1088].copy_from_slice(&0xBAD0_BAD0u64.to_le_bytes());
            gva[0x1088..0x1090].copy_from_slice(&0xBAD1_BAD1u64.to_le_bytes());
            mem0[0x2080..0x2088].copy_from_slice(&0x2222_3333_4444_5555u64.to_le_bytes());
            regs[0] = 0x1080;
            regs[2] = 0x1088;
            let r_b = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
            assert_eq!(r_b, (50 << 8) | CODE_DONE);
            assert_eq!(regs[1], 0x2222_3333_4444_5556);
            assert_eq!(
                u64::from_le_bytes(mem0[0x2088..0x2090].try_into().unwrap()),
                0x2222_3333_4444_5556
            );
            // `gva` sentinel untouched!
            assert_eq!(
                u64::from_le_bytes(gva[0x1088..0x1090].try_into().unwrap()),
                0xBAD1_BAD1
            );

            // Case 3 (Page C): code_flag (bit 63) in tlb_w.tag -> store MUST hand back at op 1!
            mem0[0x3040..0x3048].copy_from_slice(&0xAAAA_BBBBu64.to_le_bytes());
            regs[0] = 0x1080; // valid read from Page B
            regs[2] = 0x2040; // SMC write to Page C
            let r_c = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
            assert_eq!(r_c, (50 << 8) | 1, "SMC code_flag store must hand back at op 1");
            assert_eq!(
                u64::from_le_bytes(mem0[0x3040..0x3048].try_into().unwrap()),
                0xAAAA_BBBB,
                "SMC page memory must remain unmodified"
            );

            // Case 4 (Page D): unmapped in BOTH hw_perm and tlb_r -> load MUST hand back at op 0!
            regs[0] = 0x3010;
            regs[2] = 0x1088;
            let r_d = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
            assert_eq!(r_d, (50 << 8) | 0, "unmapped page load must hand back at op 0");

            // Case 5 (Page E): hw_perm == 0x00 and 8B access straddles 4 KiB boundary at 0x4ffc -> MUST hand back!
            regs[0] = 0x4ffc;
            regs[2] = 0x1088;
            let r_e = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
            assert_eq!(r_e, (50 << 8) | 0, "SwDtlb fallback 4 KiB straddle must hand back at op 0");

            // Case 6 (Page F): mem0 OOB in SwDtlb fallback -> MUST hand back!
            regs[0] = 0x5010;
            regs[2] = 0x1088;
            let r_f = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
            assert_eq!(r_f, (50 << 8) | 0, "SwDtlb fallback mem0 OOB must hand back at op 0");

            // Case 7: null tlb_r_ptr / tlb_w_ptr (standalone HwMmu compat) -> MUST hand back cleanly!
            ctx.tlb_r_ptr = std::ptr::null();
            ctx.tlb_w_ptr = std::ptr::null();
            regs[0] = 0x1080;
            let r_null = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
            assert_eq!(r_null, (50 << 8) | 0, "null tlb_ptr must hand back cleanly at op 0");
            assert_eq!(regs[0], 0x1080);
        }
    }

    // ---- Part 2: Coalesced multi-op HwMmu group ([x0+0], [x0+8], [x0+16]) ----
    // op 0: X1 = *(u64*)[X0 + 0]
    // op 1: X2 = *(u64*)[X0 + 8]
    // op 2: *(u64*)[X0 + 16] = X1 + X2
    // Span = 24 bytes (> 16 bytes, exercising `check_size > 16` mem0 bounds check!) and req_mask = 3 (R|W -> tlb_w!).
    let coal_imms = [8u64, 16u64, 0x4000_9000u64];
    let coal_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 0: X0
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),    // 1: [X0+0] (coalesced leader!)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),   // 2: 8
        wi(IrOp::Add64, IrTy::I64, 0, 0, 2, NO_VAL, 0),           // 3: X0+8
        wi(IrOp::MemLoad, IrTy::I64, 1, 3, NO_VAL, NO_VAL, 3),    // 4: [X0+8] (Skip follower!)
        wi(IrOp::Add64, IrTy::I64, 0, 1, 4, NO_VAL, 0),           // 5: sum
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),   // 6: 16
        wi(IrOp::Add64, IrTy::I64, 0, 0, 6, NO_VAL, 0),           // 7: X0+16
        wi(IrOp::MemStore, IrTy::Void, 2, 7, 5, NO_VAL, 3),       // 8: [X0+16] = sum (Skip follower!)
        wi(IrOp::SetX, IrTy::Void, 1, 5, NO_VAL, NO_VAL, 0),      // 9: X1 = sum
        wi(IrOp::TermGoto, IrTy::Void, 3, NO_VAL, NO_VAL, NO_VAL, 2),
    ];
    // Confirm `plan_hw_perm_guards` actually coalesced ops 1, 4, 8 into one span-24 R|W group.
    let (_, coal_plans) = plan_hw_perm_guards(&coal_imms, &coal_insts);
    assert!(matches!(
        coal_plans[1],
        GuardPlan::Coalesced {
            span: 24,
            req_mask: 3,
            ..
        }
    ));
    assert!(matches!(coal_plans[4], GuardPlan::Skip { leader: 1 }));
    assert!(matches!(coal_plans[8], GuardPlan::Skip { leader: 1 }));

    let coal_bytes = encode_test_wire(
        &coal_insts,
        &coal_imms,
        0x4000_0000,
        16,
        4,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        full_hw_perm: true,
        va_limit_is_4gib: true,
        ..NativeJitTuning::default()
    })
    .expect("init coal compiler");
    let coal_blk = compiler.compile_kwir(&coal_bytes).expect("compile coalesced");

    let mut gva = vec![0u8; 0x8000];
    let mut mem0 = vec![0u8; 0x8000];
    let mut hw_perm = vec![0u8; (1 << 20) + 2];
    let mut tlb_r = make_empty_tlb();
    let mut tlb_w = make_empty_tlb();

    // Page 0: hw_perm = RW (fast path)
    hw_perm[0] = 0x03;
    // Page 1: hw_perm = 0x00, mapped in tlb_w -> mem0[0x3000] (NOTE: only tlb_w populated for R|W group!)
    hw_perm[1] = 0x00;
    map_tlb_page(&mut tlb_w, 0x1000, 0x3000, false);
    // Page 2: hw_perm = 0x00, mapped in tlb_w WITH code_flag (SMC must reject the whole coalesced R|W group!)
    hw_perm[2] = 0x00;
    map_tlb_page(&mut tlb_r, 0x2000, 0x4000, false);
    map_tlb_page(&mut tlb_w, 0x2000, 0x4000, true);
    // Page 3: hw_perm = 0x00, mapped at tail of mem0 (0x7000) to test >16-byte span boundary at 0x7ff0!
    hw_perm[3] = 0x00;
    map_tlb_page(&mut tlb_w, 0x3000, 0x7000, false);

    let mut regs = [0u64; 100];
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: 1u64 << 32,
        mem0_ptr: mem0.as_mut_ptr(),
        mem0_safe_limit: (mem0.len() - 16) as u64,
        tlb_r_ptr: tlb_r.as_ptr() as *const u8,
        tlb_w_ptr: tlb_w.as_ptr() as *const u8,
        ..Default::default()
    };

    // Coalesced Page A (hw_perm hit):
    gva[0x40..0x48].copy_from_slice(&100u64.to_le_bytes());
    gva[0x48..0x50].copy_from_slice(&250u64.to_le_bytes());
    regs[0] = 0x40;
    assert_eq!(unsafe { compiler.call_block(coal_blk.func, &mut ctx, 50) }, (50 << 8) | CODE_DONE);
    assert_eq!(regs[1], 350);
    assert_eq!(u64::from_le_bytes(gva[0x50..0x58].try_into().unwrap()), 350);

    // Coalesced Page B (hw_perm == 0x00 -> cold SwDtlb hit for ALL 3 ops via shared eff_base!):
    gva[0x1040..0x1058].fill(0xCC);
    mem0[0x3040..0x3048].copy_from_slice(&0x1000_0000u64.to_le_bytes());
    mem0[0x3048..0x3050].copy_from_slice(&0x0000_2345u64.to_le_bytes());
    regs[0] = 0x1040;
    assert_eq!(unsafe { compiler.call_block(coal_blk.func, &mut ctx, 50) }, (50 << 8) | CODE_DONE);
    assert_eq!(regs[1], 0x1000_2345);
    assert_eq!(u64::from_le_bytes(mem0[0x3050..0x3058].try_into().unwrap()), 0x1000_2345);
    assert!(gva[0x1040..0x1058].iter().all(|&b| b == 0xCC));

    // Coalesced Page C (SMC code_flag set on tlb_w -> rejects at op 0 before ANY op runs!):
    mem0[0x4050..0x4058].copy_from_slice(&0x9999u64.to_le_bytes());
    regs[0] = 0x2040;
    assert_eq!(unsafe { compiler.call_block(coal_blk.func, &mut ctx, 50) }, (50 << 8) | 0);
    assert_eq!(u64::from_le_bytes(mem0[0x4050..0x4058].try_into().unwrap()), 0x9999);

    // Coalesced Page B straddling 4 KiB boundary (0x1ff0..0x2008 spans 24B across page 1->2):
    regs[0] = 0x1ff0;
    assert_eq!(unsafe { compiler.call_block(coal_blk.func, &mut ctx, 50) }, (50 << 8) | 0);

    // Coalesced Page 3 exact mem0 tail fit (0x3fe8 -> mem0[0x7fe8..0x8000], exactly 24 bytes in bounds!):
    mem0[0x7fe8..0x7ff0].copy_from_slice(&7u64.to_le_bytes());
    mem0[0x7ff0..0x7ff8].copy_from_slice(&9u64.to_le_bytes());
    regs[0] = 0x3fe8;
    assert_eq!(unsafe { compiler.call_block(coal_blk.func, &mut ctx, 50) }, (50 << 8) | CODE_DONE);
    assert_eq!(regs[1], 16);
    assert_eq!(u64::from_le_bytes(mem0[0x7ff8..0x8000].try_into().unwrap()), 16);

    // ---- Part 3: Atomics (AtomicRmw + AtomicLoad) on hw_perm == 0x00 ----
    // op 0: X1 = atomic_add64([X0], X2)
    // op 1: X3 = atomic_load64([X0])
    let atomic_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::AtomicRmw, IrTy::I64, 0, 0, 1, NO_VAL, 3), // Add64
        wi(IrOp::AtomicLoad, IrTy::I64, 1, 0, NO_VAL, NO_VAL, 3),
        wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 3, 3, NO_VAL, NO_VAL, 0),
    ];
    let atomic_bytes = encode_test_wire(
        &atomic_insts,
        &[],
        0x4000_0000,
        8,
        2,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let atomic_blk = compiler.compile_kwir(&atomic_bytes).expect("compile atomic HwMmu");
    map_tlb_page(&mut tlb_r, 0x1000, 0x3000, false);
    mem0[0x3100..0x3108].copy_from_slice(&40u64.to_le_bytes());
    regs[0] = 0x1100;
    regs[2] = 2;
    assert_eq!(
        unsafe { compiler.call_block(atomic_blk.func, &mut ctx, 50) },
        (50 << 8) | CODE_DONE
    );
    assert_eq!(regs[1], 40);
    assert_eq!(regs[3], 42);
    assert_eq!(u64::from_le_bytes(mem0[0x3100..0x3108].try_into().unwrap()), 42);

    // Misaligned atomic on hw_perm == 0x00 MUST still hand back!
    regs[0] = 0x1104;
    assert_eq!(
        unsafe { compiler.call_block(atomic_blk.func, &mut ctx, 50) },
        (50 << 8) | 0
    );

    // SMC code_flag atomic RMW MUST hand back!
    regs[0] = 0x2100;
    assert_eq!(
        unsafe { compiler.call_block(atomic_blk.func, &mut ctx, 50) },
        (50 << 8) | 0
    );

    // ---- Part 4: v2 region with `SP` cache (`use_sp_cache = true`) ----
    // Verify a SwDtlb-fallback access on `SP` does NOT poison `sp_cache` with `gva_ptr`!
    //   M0 (0x4000_0000): X0 = *(u64*)[SP + 0]; goto M1 (0x4000_0010)
    //   M1 (0x4000_0010): X1 = *(u64*)[SP + 8]; *(u64*)[SP + 16] = X0 + X1; fallthrough exit
    // On a SwDtlb-only stack page (hw_perm == 0x00), M0 refills `sp_cache`.
    // If M0 mistakenly cached `SP`'s page in `sp_cache`, M1 would hit `sp_cache`
    // and read/write `gva` (which holds a poisoned sentinel!) instead of `mem0`!
    let m0_imms = [0x4000_0010u64];
    let m0_insts = [
        wi(IrOp::GetX, IrTy::I64, SLOT_SP, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
        wi(IrOp::SetX, IrTy::Void, 0, 1, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 0),
    ];
    let m1_imms = [8u64, 16u64];
    let m1_insts = [
        wi(IrOp::GetX, IrTy::I64, SLOT_SP, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 2, NO_VAL, NO_VAL, 3),
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 4, 3, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 6, NO_VAL, 0),
        wi(IrOp::MemStore, IrTy::Void, 1, 7, 5, NO_VAL, 3),
        wi(IrOp::SetX, IrTy::Void, 1, 5, NO_VAL, NO_VAL, 0),
    ];
    let mut v2_bytes = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM | FLAG_HW_MMU,
        &[
            (&m0_imms, &m0_insts, 0x4000_0000, 0x10, 2),
            (&m1_imms, &m1_insts, 0x4000_0010, 0x10, 2),
        ],
    );
    v2_bytes[12..16].copy_from_slice(&128u32.to_le_bytes()); // non-zero hw_perm_off
    TEST_FORCE_V2_SP_CACHE.with(|c| c.set(true));
    let v2_compile_res = compiler.compile_kwir(&v2_bytes);
    TEST_FORCE_V2_SP_CACHE.with(|c| c.set(false));
    let v2_blk = v2_compile_res.expect("compile v2 region with sp_cache");

    // Stack on Page 1 (hw_perm == 0x00, tlb_w -> mem0[0x3000], gva poisoned with 0xEE!):
    let mut cur_val: i64 = 0;
    let mut cur_entry_val: u32 = 0;
    let irq = std::sync::atomic::AtomicU32::new(0);
    ctx.cur_ptr = &mut cur_val as *mut i64;
    ctx.cur_entry_ptr = &mut cur_entry_val as *mut u32;
    ctx.irqp_ptr = irq.as_ptr() as *const u8;
    gva[0x1200..0x1220].fill(0xEE);
    mem0[0x3200..0x3208].copy_from_slice(&0x100u64.to_le_bytes());
    mem0[0x3208..0x3210].copy_from_slice(&0x200u64.to_le_bytes());
    mem0[0x3210..0x3218].copy_from_slice(&0u64.to_le_bytes());
    regs[SLOT_SP as usize] = 0x1200;
    regs[0] = 0;
    regs[1] = 0;
    let r_v2_sw = unsafe { compiler.call_block(v2_blk.func, &mut ctx, 50) };
    assert_eq!(r_v2_sw, (48 << 8) | CODE_DONE);
    assert_eq!(regs[0], 0x100, "M0 must read mem0 via cold SwDtlb fallback");
    assert_eq!(
        regs[1], 0x300,
        "M1 must NOT hit poisoned sp_cache; must read mem0 (0x200), not gva (0xEEEE...)"
    );
    assert_eq!(
        u64::from_le_bytes(mem0[0x3210..0x3218].try_into().unwrap()),
        0x300
    );
    assert!(
        gva[0x1200..0x1220].iter().all(|&b| b == 0xEE),
        "poisoned gva page must never be touched when hw_perm == 0x00"
    );

    // Stack on Page 0 (hw_perm == 0x03 -> M0 populates sp_cache, M1 hits sp_cache fast path on gva!):
    gva[0x200..0x208].copy_from_slice(&0x50u64.to_le_bytes());
    gva[0x208..0x210].copy_from_slice(&0x70u64.to_le_bytes());
    gva[0x210..0x218].copy_from_slice(&0u64.to_le_bytes());
    regs[SLOT_SP as usize] = 0x200;
    regs[0] = 0;
    regs[1] = 0;
    let r_v2_hw = unsafe { compiler.call_block(v2_blk.func, &mut ctx, 50) };
    assert_eq!(r_v2_hw, (48 << 8) | CODE_DONE);
    assert_eq!(regs[0], 0x50);
    assert_eq!(regs[1], 0xc0);
    assert_eq!(
        u64::from_le_bytes(gva[0x210..0x218].try_into().unwrap()),
        0xc0
    );
}

#[test]
fn hw_mmu_self_loop_iv_plan_cold_sw_dtlb_fallback_and_safety() {
    // 2-stream `v1 self_loop` (`FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_HW_MMU`):
    //   v = *(u64*)[X10]; X10 += 8; *(u64*)[X9] = v + 1; X9 += 8; X8 -= 1; while X8 != 0
    let imms = [8u64, 1u64, 0u64, 0x4000_0040u64];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 10, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: src
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),          // 1: *(u64*)src
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),         // 2: 1
        wi(IrOp::Add64, IrTy::I64, 0, 1, 2, NO_VAL, 0),                 // 3: v + 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),         // 4: 8
        wi(IrOp::Add64, IrTy::I64, 0, 0, 4, NO_VAL, 0),                 // 5: src + 8
        wi(IrOp::SetX, IrTy::Void, 10, 5, NO_VAL, NO_VAL, 0),           // 6: X10 = src + 8
        wi(IrOp::GetX, IrTy::I64, 9, NO_VAL, NO_VAL, NO_VAL, 0),        // 7: dst
        wi(IrOp::MemStore, IrTy::Void, 2, 7, 3, NO_VAL, 3),             // 8: *(u64*)dst = v + 1
        wi(IrOp::Add64, IrTy::I64, 0, 7, 4, NO_VAL, 0),                 // 9: dst + 8
        wi(IrOp::SetX, IrTy::Void, 9, 9, NO_VAL, NO_VAL, 0),            // 10: X9 = dst + 8
        wi(IrOp::GetX, IrTy::I64, 8, NO_VAL, NO_VAL, NO_VAL, 0),        // 11: cnt
        wi(IrOp::Sub64, IrTy::I64, 0, 11, 2, NO_VAL, 0),                // 12: cnt - 1
        wi(IrOp::SetX, IrTy::Void, 8, 12, NO_VAL, NO_VAL, 0),           // 13: X8 = cnt - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),         // 14: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 12, 14, NO_VAL, 0), // 15: cnt - 1 != 0
        {
            let mut t = wi(IrOp::TermCond, IrTy::Void, 0, 15, NO_VAL, NO_VAL, 3);
            t.fl = FL_SUB;
            t
        },
    ];

    // Confirm `analyze_self_loop_iv_plan` activates 2-site `ivPlan`, and verify CLIF IR
    // keeps ALL MMU metadata loads (`gva_ptr +8`, `perm_ptr +16`, `va_limit +24`,
    // `mem0_ptr +96`, `mem0_safe_limit +104`, `tlb_r_ptr +112`, `tlb_w_ptr +120`)
    // strictly inside `cold` blocks (0 extra hot-loop loads / registers!).
    let ir_bytes = encode_test_wire_full(
        &insts,
        &imms,
        0x4000_0000,
        0x40,
        0x58,
        0,
        4,
        FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let (clif_func, _) = build_clif_function_with_opts(
        &ir_bytes,
        0,
        CallConv::Tail,
        BuildOpts {
            full_hw_perm: true,
            va_limit_is_4gib: true,
            ..BuildOpts::default()
        },
        None,
    )
    .expect("build HwMmu ivPlan CLIF");
    let ir_text = clif_func.display().to_string();
    let mut in_cold = false;
    let mut cold_sw_helper_calls = 0usize;
    let mut cold_hw_loads = 0usize;
    for line in ir_text.lines() {
        let t = line.trim();
        if t.starts_with("block") && t.ends_with(':') {
            in_cold = t.contains(" cold:");
            continue;
        }
        let is_hw_ctx_load = t.contains("v0+8") || t.contains("v0+16") || t.contains("v0+24");
        let is_sw_ctx_load = t.contains("v0+96")
            || t.contains("v0+104")
            || t.contains("v0+112")
            || t.contains("v0+120");
        if is_hw_ctx_load {
            assert!(
                in_cold,
                "HwMmu ivPlan metadata load MUST stay strictly inside cold probe_blk: {t}\n{ir_text}"
            );
            cold_hw_loads += 1;
        }
        assert!(
            !is_sw_ctx_load,
            "outlined SwDtlb fallback must NOT inline v0+96/104/112/120 loads: {t}\n{ir_text}"
        );
        if t.contains("v0+336") || t.contains("call_indirect") {
            assert!(
                in_cold,
                "outlined SwDtlb fallback MUST stay strictly inside cold blocks: {t}\n{ir_text}"
            );
            if t.contains("call_indirect") {
                cold_sw_helper_calls += 1;
            }
        }
    }
    assert_eq!(cold_hw_loads, 3, "expected 3 cold HW MMU loads in probe_blk:\n{ir_text}");
    assert!(
        cold_sw_helper_calls >= 2,
        "expected outlined cold_sw_probe_fn calls for both ivPlan sites:\n{ir_text}"
    );

    // Execute across full_hw_perm={false, true} and is_mem32={false, true}.
    for full_hw_perm in [false, true] {
        for is_mem32 in [false, true] {
            let flags = FLAG_SELF_LOOP
                | FLAG_HAS_MEM
                | FLAG_HW_MMU
                | if is_mem32 { FLAG_MEM32 } else { 0 };
            let bytes = encode_test_wire_full(
                &insts,
                &imms,
                0x4000_0000,
                0x40,
                0x58,
                0,
                4,
                flags,
            );
            let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
                opt_level: "speed",
                full_hw_perm,
                va_limit_is_4gib: full_hw_perm,
                ..NativeJitTuning::default()
            })
            .expect("init compiler");
            let blk = compiler
                .compile_kwir(&bytes)
                .expect("compile HwMmu ivPlan self_loop");

            let mut gva = vec![0u8; 0x8000];
            let mut mem0 = vec![0u8; 0x8000];
            let mut hw_perm = vec![0u8; (1 << 20) + 2];
            let mut tlb_r = make_empty_tlb();
            let mut tlb_w = make_empty_tlb();

            // Page A (0x0000): hw_perm = RW (0x03) -> runs via gva_ptr fast path!
            hw_perm[0] = 0x03;
            // Page B_r (0x1000): hw_perm = 0x00, valid SwDtlb read page -> mem0[0x2000] (e.g. .rodata K[0..64]!)
            hw_perm[1] = 0x00;
            map_tlb_page(&mut tlb_r, 0x1000, 0x2000, false);
            // Page B_w (0x2000): hw_perm = 0x00, valid SwDtlb write page -> mem0[0x3000]
            hw_perm[2] = 0x00;
            map_tlb_page(&mut tlb_r, 0x2000, 0x3000, false);
            map_tlb_page(&mut tlb_w, 0x2000, 0x3000, false);
            // Page C (0x3000): hw_perm = 0x00, tlb_w has code_flag (bit 63) -> SMC write MUST hand back!
            hw_perm[3] = 0x00;
            map_tlb_page(&mut tlb_r, 0x3000, 0x4000, false);
            map_tlb_page(&mut tlb_w, 0x3000, 0x4000, true);
            // Page D (0x4000): hw_perm = 0x00, mapped in mem0 last 4 KiB tail (host_off = 0x7800,
            // where single access 0x7800 <= mem0_safe_limit 0x7ff0, YET page 0x7800+4096 > 0x8000!) -> MUST hand back!
            hw_perm[4] = 0x00;
            map_tlb_page(&mut tlb_r, 0x4000, 0x7800, false);
            map_tlb_page(&mut tlb_w, 0x4000, 0x7800, false);
            // Page E (0x5000): hw_perm = 0x00, mapped to EXACT last full 4 KiB page of mem0 (0x7000..0x8000) -> MUST succeed!
            hw_perm[5] = 0x00;
            map_tlb_page(&mut tlb_r, 0x5000, 0x7000, false);
            map_tlb_page(&mut tlb_w, 0x5000, 0x7000, false);

            let mut regs = [0u64; 100];
            let irq = std::sync::atomic::AtomicU32::new(0);
            let mut ctx = NativeCtx {
                x_ptr: regs.as_mut_ptr() as *mut u8,
                guest_va_ptr: gva.as_mut_ptr(),
                hw_perm_ptr: hw_perm.as_ptr(),
                hw_va_limit: if full_hw_perm {
                    1u64 << 32
                } else {
                    gva.len() as u64
                },
                irqp_ptr: irq.as_ptr() as *const u8,
                mem0_ptr: mem0.as_mut_ptr(),
                mem0_safe_limit: (mem0.len() - 16) as u64,
                tlb_r_ptr: tlb_r.as_ptr() as *const u8,
                tlb_w_ptr: tlb_w.as_ptr() as *const u8,
                ..Default::default()
            };

            // 1. Page A (`hw_perm` mapped): 16 iterations via `gva_ptr` fast path.
            for k in 0..16u64 {
                let off = 0x100 + (k as usize) * 8;
                gva[off..off + 8].copy_from_slice(&(100 + k).to_le_bytes());
                mem0[off..off + 8].copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
            }
            regs[10] = 0x100;
            regs[9] = 0x400;
            regs[8] = 16;
            let r_a = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
            assert_eq!(r_a, ((1000 - 15 * 4) << 8) | CODE_DONE);
            assert_eq!(regs[8], 0);
            for k in 0..16u64 {
                let off = 0x400 + (k as usize) * 8;
                assert_eq!(
                    u64::from_le_bytes(gva[off..off + 8].try_into().unwrap()),
                    101 + k
                );
            }

            // 2. Page B (`hw_perm == 0` AND valid `SwDtlb` in `mem0`):
            //    ALL 64 iterations run natively via cold `SwDtlb` with 0 handbacks (`CODE_DONE`, NOT 0!).
            gva[0x1000..0x1200].fill(0xAA);
            gva[0x2000..0x2200].fill(0xBB);
            for k in 0..64u64 {
                let off = 0x2000 + (k as usize) * 8;
                mem0[off..off + 8].copy_from_slice(&(0x1000 + k).to_le_bytes());
            }
            mem0[0x3000..0x3200].fill(0);
            regs[10] = 0x1000;
            regs[9] = 0x2000;
            regs[8] = 64;
            let r_b = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
            assert_eq!(
                r_b,
                ((1000 - 63 * 4) << 8) | CODE_DONE,
                "Page B (hw_perm==0, SwDtlb valid) must run all 64 iters with 0 handbacks"
            );
            assert_eq!(regs[10], 0x1200);
            assert_eq!(regs[9], 0x2200);
            assert_eq!(regs[8], 0);
            for k in 0..64u64 {
                let off = 0x3000 + (k as usize) * 8;
                assert_eq!(
                    u64::from_le_bytes(mem0[off..off + 8].try_into().unwrap()),
                    0x1001 + k
                );
            }
            assert!(
                gva[0x2000..0x2200].iter().all(|&b| b == 0xBB),
                "gva sentinel must remain untouched when hw_perm == 0"
            );

            // 3. Mixed + cross-page transition:
            //    src crosses Page A (0x0fe8..0x1000, hw_perm gva!) -> Page B_r (0x1000..0x1028, cold SwDtlb mem0!),
            //    while dst stays on Page A (0x0800.., hw_perm gva!)!
            for k in 0..3u64 {
                let off = 0x0fe8 + (k as usize) * 8;
                gva[off..off + 8].copy_from_slice(&(0x500 + k).to_le_bytes());
            }
            for k in 0..5u64 {
                let off = 0x2000 + (k as usize) * 8;
                mem0[off..off + 8].copy_from_slice(&(0x600 + k).to_le_bytes());
            }
            regs[10] = 0x0fe8; // 3 qwords on hw_perm Page A, then 5 qwords on SwDtlb Page B_r
            regs[9] = 0x0800;  // all 8 qwords on hw_perm Page A
            regs[8] = 8;
            let r_mix = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
            assert_eq!(r_mix, ((1000 - 7 * 4) << 8) | CODE_DONE);
            for k in 0..3u64 {
                let off = 0x0800 + (k as usize) * 8;
                assert_eq!(
                    u64::from_le_bytes(gva[off..off + 8].try_into().unwrap()),
                    0x501 + k
                );
            }
            for k in 0..5u64 {
                let off = 0x0818 + (k as usize) * 8;
                assert_eq!(
                    u64::from_le_bytes(gva[off..off + 8].try_into().unwrap()),
                    0x601 + k
                );
            }

            // 4. Page C (`hw_perm == 0` AND `code_flag` bit 63 set on write site):
            //    Crossing from valid Page B_w (2 qwords at 0x2ff0..0x3000) into SMC Page C (0x3000)
            //    completes the 2 Page B_w iterations and cleanly hands back at op 0 on iter 3!
            mem0[0x4000..0x4010].copy_from_slice(&[0x77u8; 16]);
            regs[10] = 0x1000;
            regs[9] = 0x2ff0; // 2 qwords before SMC Page C at 0x3000
            regs[8] = 6;
            let r_c = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
            assert_eq!(
                r_c,
                ((1000 - 2 * 4) << 8) | 0,
                "SMC Page C write must cleanly hand back at op 0 on exact boundary"
            );
            assert_eq!(regs[10], 0x1010);
            assert_eq!(regs[9], 0x3000);
            assert_eq!(regs[8], 4);
            assert!(
                mem0[0x4000..0x4010].iter().all(|&b| b == 0x77),
                "SMC page memory must remain untouched"
            );

            // 5. Page D (`hw_perm == 0` AND `mem0` OOB within last 4 KiB tail):
            //    `page_host_off = 0x7800` has `0x7800 <= mem0_safe_limit (0x7ff0)` for a single
            //    access, YET `0x7800 + 4096 > 0x8000` -> full-page check MUST reject at op 0!
            regs[10] = 0x4000;
            regs[9] = 0x2000;
            regs[8] = 4;
            let r_d_read = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
            assert_eq!(
                r_d_read,
                (1000 << 8) | 0,
                "Page D mem0 4 KiB tail OOB on read site must hand back at op 0"
            );
            assert_eq!(regs[8], 4);

            regs[10] = 0x1000;
            regs[9] = 0x4000;
            regs[8] = 4;
            let r_d_write = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
            assert_eq!(
                r_d_write,
                (1000 << 8) | 0,
                "Page D mem0 4 KiB tail OOB on write site must hand back at op 0"
            );
            assert_eq!(regs[8], 4);

            // 6. Page E (exact last full 4 KiB page of mem0: 0x7000..0x8000) succeeds cleanly!
            mem0[0x7ff0..0x7ff8].copy_from_slice(&0x9000u64.to_le_bytes());
            mem0[0x7ff8..0x8000].copy_from_slice(&0x9001u64.to_le_bytes());
            regs[10] = 0x5ff0; // reads mem0[0x7ff0..0x8000]
            regs[9] = 0x2000;  // writes mem0[0x3000..0x3010]
            regs[8] = 2;
            let r_e = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
            assert_eq!(r_e, ((1000 - 4) << 8) | CODE_DONE);
            assert_eq!(
                u64::from_le_bytes(mem0[0x3000..0x3008].try_into().unwrap()),
                0x9001
            );
            assert_eq!(
                u64::from_le_bytes(mem0[0x3008..0x3010].try_into().unwrap()),
                0x9002
            );

            // 7. High 64-bit VA above `va_limit` mapped in SwDtlb (non-mem32):
            //    verifies `is_hw_hit == 0` enables full-page `safe_rem` even when `va >= va_limit`.
            if !is_mem32 {
                let hi_va = 0x0000_0001_0000_2000u64;
                map_tlb_page(&mut tlb_r, hi_va, 0x2000, false);
                regs[10] = hi_va;
                regs[9] = 0x2000;
                regs[8] = 16;
                let r_hi = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
                assert_eq!(r_hi, ((1000 - 15 * 4) << 8) | CODE_DONE);
                assert_eq!(regs[8], 0);
            }

            // 8. Null `tlb_r_ptr`/`tlb_w_ptr` on `hw_perm == 0` hands back cleanly at op 0.
            ctx.tlb_r_ptr = std::ptr::null();
            ctx.tlb_w_ptr = std::ptr::null();
            regs[10] = 0x1000;
            regs[9] = 0x2000;
            regs[8] = 4;
            let r_null = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
            assert_eq!(r_null, (1000 << 8) | 0);
            assert_eq!(regs[8], 4);
        }
    }
}

#[test]
fn wave6_preserve_all_null_fallback_and_reg_preservation() {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TestTlb {
        tag: u64,
        add: u64,
    }
    let test_dtlb_idx = |vpn: u64| -> usize {
        ((((vpn << 4) ^ ((vpn >> 3) & 0x3f000)) & 0x3fff0) >> 4) as usize
    };
    let map_tlb_page = |tlb: &mut [TestTlb], va_page: u64, host_page_off: u64| {
        let vpn = va_page >> 12;
        let idx = test_dtlb_idx(vpn);
        tlb[idx] = TestTlb {
            tag: vpn,
            add: host_page_off.wrapping_sub(va_page),
        };
    };

    // 1. HwMmu block holding live X and V values across a cold PreserveAll SW D-TLB fallback hit:
    //    verifies ZERO caller register clobbering AND safe handback when `cold_sw_probe_fn == 0`.
    let hw_imms = [0x4000_0020u64];
    let hw_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),   // 0: VA
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),   // 1: live X2
        wi(IrOp::GetX, IrTy::I64, 3, NO_VAL, NO_VAL, NO_VAL, 0),   // 2: live X3
        wi(IrOp::GetX, IrTy::I64, 4, NO_VAL, NO_VAL, NO_VAL, 0),   // 3: live X4
        wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 4: live V0
        wi(IrOp::GetV, IrTy::V128, 1, NO_VAL, NO_VAL, NO_VAL, 0),  // 5: live V1
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),     // 6: op 0: [X0] (hits cold PreserveAll!)
        wi(IrOp::Add64, IrTy::I64, 0, 6, 1, NO_VAL, 0),            // 7: loaded + X2
        wi(IrOp::Add64, IrTy::I64, 0, 7, 2, NO_VAL, 0),            // 8: + X3
        wi(IrOp::Add64, IrTy::I64, 0, 8, 3, NO_VAL, 0),            // 9: + X4
        wi(IrOp::SetX, IrTy::Void, 5, 9, NO_VAL, NO_VAL, 0),       // 10: X5 = sum
        wi(IrOp::SetV, IrTy::Void, 2, 4, NO_VAL, NO_VAL, 0),       // 11: V2 = V0 (preserved across call!)
        wi(IrOp::SetV, IrTy::Void, 3, 5, NO_VAL, NO_VAL, 0),       // 12: V3 = V1 (preserved across call!)
        wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 0),
    ];
    let hw_bytes = encode_test_wire(
        &hw_insts,
        &hw_imms,
        0x4000_0000,
        0x20,
        2,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        full_hw_perm: true,
        va_limit_is_4gib: true,
        ..NativeJitTuning::default()
    })
    .expect("init compiler");
    assert_ne!(compiler.cold_sw_probe_fn(), 0);
    assert_ne!(compiler.cold_sw_straddle_fn(), 0);
    let hw_blk = compiler.compile_kwir(&hw_bytes).expect("compile hw block");

    let mut gva = vec![0u8; 8192];
    let hw_perm = vec![0u8; (1 << 20) + 2]; // page 0 unmapped -> forces cold SW D-TLB probe!
    let mut mem0 = vec![0u8; 16384];
    mem0[0x1000..0x1008].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
    let mut tlb_r = vec![TestTlb { tag: u64::MAX, add: 0 }; 16384];
    let tlb_w = vec![TestTlb { tag: u64::MAX, add: 0 }; 16384];
    map_tlb_page(&mut tlb_r, 0x0000, 0x1000);

    let mut regs = [0u64; 100];
    regs[0] = 0x0000;
    regs[2] = 0x100;
    regs[3] = 0x200;
    regs[4] = 0x300;
    // V0 is at byte offset 288 = u64 index 36; V1 at 38; V2 at 40; V3 at 42.
    regs[36] = 0xdead_beef_cafe_0001;
    regs[37] = 0xdead_beef_cafe_0002;
    regs[38] = 0x1234_5678_9abc_def0;
    regs[39] = 0xfedc_ba98_7654_3210;

    let mut ctx = NativeCtx::default();
    ctx.x_ptr = regs.as_mut_ptr() as *mut u8;
    ctx.guest_va_ptr = gva.as_mut_ptr();
    ctx.hw_perm_ptr = hw_perm.as_ptr();
    ctx.hw_va_limit = 1u64 << 32;
    ctx.mem0_ptr = mem0.as_mut_ptr();
    ctx.mem0_safe_limit = (mem0.len() - 16) as u64;
    ctx.tlb_r_ptr = tlb_r.as_ptr() as *const u8;
    ctx.tlb_w_ptr = tlb_w.as_ptr() as *const u8;

    // 1a. Null helper pointer via raw `tail_entry` hands back safely at op 0 (no crash!).
    assert_eq!(ctx.cold_sw_probe_fn, 0);
    let tail_entry = compiler.entry_trampoline();
    let r_null = unsafe { tail_entry(hw_blk.func, &mut ctx, 50, 0) };
    assert_eq!(r_null, (50 << 8) | 0, "null cold_sw_probe_fn must hand back safely at op 0");

    // 1b. With `set_cold_helpers`, PreserveAll helper succeeds AND preserves live X2..X4 + V0..V1!
    ctx.set_cold_helpers(compiler.cold_sw_probe_fn(), compiler.cold_sw_straddle_fn());
    let r_hit = unsafe { tail_entry(hw_blk.func, &mut ctx, 50, 0) };
    assert_eq!(r_hit, (50 << 8) | CODE_DONE);
    assert_eq!(regs[5], 0x1111_2222_3333_4444u64 + 0x100 + 0x200 + 0x300);
    assert_eq!(regs[40], 0xdead_beef_cafe_0001);
    assert_eq!(regs[41], 0xdead_beef_cafe_0002);
    assert_eq!(regs[42], 0x1234_5678_9abc_def0);
    assert_eq!(regs[43], 0xfedc_ba98_7654_3210);

    // 2. SwDtlb coalesced 2-page straddle: null `cold_sw_straddle_fn` hands back safely at op 0,
    //    and populated helper executes natively across non-contiguous mem0 pages!
    let sw_imms = [8u64, 0x4000_0020u64];
    let sw_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),   // 0: VA
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),    // 1: 8
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),     // 2: [X0, #0]
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),            // 3: X0 + 8
        wi(IrOp::MemLoad, IrTy::I64, 1, 3, NO_VAL, NO_VAL, 3),     // 4: [X0, #8]
        wi(IrOp::Add64, IrTy::I64, 0, 2, 4, NO_VAL, 0),            // 5: sum
        wi(IrOp::SetX, IrTy::Void, 5, 5, NO_VAL, NO_VAL, 0),       // 6: X5 = sum
        wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let sw_bytes = encode_test_wire(&sw_insts, &sw_imms, 0x4000_0000, 0x20, 3, FLAG_HAS_MEM);
    let sw_blk = compiler.compile_kwir(&sw_bytes).expect("compile sw coalesced");
    map_tlb_page(&mut tlb_r, 0x1000, 0x3000); // non-contiguous second page!
    mem0[0x1ff8..0x2000].copy_from_slice(&0xaaaau64.to_le_bytes());
    mem0[0x3000..0x3008].copy_from_slice(&0xbbbbu64.to_le_bytes());
    regs[0] = 0x0ff8; // straddles page 0 (0x1ff8) -> page 1 (0x3000)!
    regs[5] = 0;

    ctx.cold_sw_straddle_fn = 0;
    let r_strad_null = unsafe { tail_entry(sw_blk.func, &mut ctx, 50, 0) };
    assert_eq!(
        r_strad_null,
        (50 << 8) | 0,
        "null cold_sw_straddle_fn must hand back safely at op 0"
    );

    ctx.cold_sw_straddle_fn = compiler.cold_sw_straddle_fn();
    let r_strad_hit = unsafe { tail_entry(sw_blk.func, &mut ctx, 50, 0) };
    assert_eq!(r_strad_hit, (50 << 8) | CODE_DONE);
    assert_eq!(regs[5], 0xaaaa + 0xbbbb);
}

#[test]
fn wave6_promoted_plan_cross_member_loop_aware_and_has_intra_loop_and_dead_va_limit() {
    use crate::plan::PromotedPlan;

    // 1. Unit-test PromotedPlan::from_streams directly:
    //    - Member 0 (non-loop): touches X10 8x (single-member only!), V10 8x (single-member only!),
    //      and X2..X9 2x each.
    //    - Member 1 (non-loop): touches X2..X9 2x each (cross-member!), V2 2x (cross-member),
    //      and X11 6x (single-member only!).
    //    - Member 2 (optional loop member): touches X12 2x and V12 2x (single-member, inside loop!).
    let mut m0 = Vec::new();
    for _ in 0..8 {
        m0.push(wi(IrOp::GetX, IrTy::I64, 10, NO_VAL, NO_VAL, NO_VAL, 0));
        m0.push(wi(IrOp::GetV, IrTy::V128, 10, NO_VAL, NO_VAL, NO_VAL, 0));
    }
    for r in 2..=9u8 {
        m0.push(wi(IrOp::GetX, IrTy::I64, r, NO_VAL, NO_VAL, NO_VAL, 0));
        m0.push(wi(IrOp::GetX, IrTy::I64, r, NO_VAL, NO_VAL, NO_VAL, 0));
    }
    m0.push(wi(IrOp::GetV, IrTy::V128, 2, NO_VAL, NO_VAL, NO_VAL, 0));

    let mut m1 = Vec::new();
    for _ in 0..6 {
        m1.push(wi(IrOp::GetX, IrTy::I64, 11, NO_VAL, NO_VAL, NO_VAL, 0));
    }
    for r in 2..=9u8 {
        m1.push(wi(IrOp::GetX, IrTy::I64, r, NO_VAL, NO_VAL, NO_VAL, 0));
    }
    m1.push(wi(IrOp::GetV, IrTy::V128, 2, NO_VAL, NO_VAL, NO_VAL, 0));

    let m2 = vec![
        wi(IrOp::GetX, IrTy::I64, 12, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 12, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetV, IrTy::V128, 12, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetV, IrTy::V128, 12, NO_VAL, NO_VAL, NO_VAL, 0),
    ];

    // 1a. Non-looping multi-member (`in_loop_mask == 0`, `max_x = 10`):
    //     X10, X11, X12, V10, V12 are single-member-only -> MUST NOT be promoted!
    //     X2..X9 are cross-member (8 candidates) -> capped to 10 total (4 passthrough + 6 extra)!
    //     V2 is cross-member -> promoted!
    let plan_acyclic = PromotedPlan::from_streams(
        [m0.as_slice(), m1.as_slice(), m2.as_slice()].into_iter(),
        10,
        8,
        2,
        true,
        0,
    );
    assert_eq!(plan_acyclic.x_slots.len(), 10);
    assert!(!plan_acyclic.has_x(10), "single-member non-loop X10 must not be promoted");
    assert!(!plan_acyclic.has_x(11), "single-member non-loop X11 must not be promoted");
    assert!(!plan_acyclic.has_x(12), "single-member non-loop X12 must not be promoted");
    assert_eq!(plan_acyclic.v_slots, vec![2], "only cross-member V2 promoted");

    // 1b. Looping multi-member (`in_loop_mask = 1 << 2`, `max_x = 14`):
    //     X12 & V12 are in loop member 2 -> MUST be promoted (and ranked ahead of non-loop regs)!
    //     X10, X11, V10 are still single-member non-loop -> MUST NOT be promoted!
    let plan_loop = PromotedPlan::from_streams(
        [m0.as_slice(), m1.as_slice(), m2.as_slice()].into_iter(),
        14,
        8,
        2,
        true,
        1 << 2,
    );
    assert!(plan_loop.has_x(12), "loop-member X12 must be promoted");
    assert!(!plan_loop.has_x(10), "non-loop single-member X10 must not be promoted");
    assert!(!plan_loop.has_x(11), "non-loop single-member X11 must not be promoted");
    assert_eq!(plan_loop.v_slots, vec![2, 12], "cross-member V2 and loop V12 promoted");

    // 1c. Ranking: with tight `max_x = 5` (4 passthrough + 1 extra), loop X12 (2 uses)
    //     MUST beat cross-member X2 (3 uses outside loop)!
    let plan_rank = PromotedPlan::from_streams(
        [m0.as_slice(), m1.as_slice(), m2.as_slice()].into_iter(),
        5,
        8,
        2,
        true,
        1 << 2,
    );
    assert_eq!(plan_rank.x_slots.len(), 5);
    assert!(plan_rank.has_x(12), "loop-hot X12 must outrank non-loop cross-member GPRs");

    // 2. `has_intra_loop` on `CompiledNativeBlock` + `RelocatableKwirArtifact` KWRA round-trip:
    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        full_hw_perm: true,
        va_limit_is_4gib: true,
        ..NativeJitTuning::default()
    })
    .expect("init compiler");

    // 2a. v1 non-loop vs v1 self_loop
    let v1_imms = [1u64, 0x4000_0020u64];
    let v1_nonloop_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let v1_nonloop = encode_test_wire(&v1_nonloop_insts, &v1_imms, 0x4000_0000, 0x20, 2, FLAG_RO_SEALED);
    let (blk_v1n, art_v1n) = compiler.compile_kwir_relocatable(&v1_nonloop).expect("v1 nonloop");
    assert!(!blk_v1n.has_intra_loop && !art_v1n.has_intra_loop);
    assert_eq!(RelocatableKwirArtifact::from_bytes(&art_v1n.to_bytes()).unwrap(), art_v1n);

    let v1_loop_imms = [1u64, 0x4000_0000u64];
    let v1_loop_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        {
            let mut t = wi(IrOp::TermCond, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 1);
            t.fl = FL_SUB;
            t
        },
    ];
    let v1_loop = encode_test_wire(
        &v1_loop_insts,
        &v1_loop_imms,
        0x4000_0000,
        0x20,
        2,
        FLAG_SELF_LOOP | FLAG_RO_SEALED,
    );
    let (blk_v1l, art_v1l) = compiler.compile_kwir_relocatable(&v1_loop).expect("v1 self_loop");
    assert!(blk_v1l.has_intra_loop && art_v1l.has_intra_loop);
    let art_v1l_dec = RelocatableKwirArtifact::from_bytes(&art_v1l.to_bytes()).unwrap();
    assert!(art_v1l_dec.has_intra_loop);
    assert_eq!(art_v1l_dec, art_v1l);

    // 2b. v2 HwMmu acyclic vs v2 HwMmu with intra-region loop:
    let m_imms_fwd = [0x4000_0020u64];
    let m_imms_back = [0x4000_0000u64];
    let m_imms_exit = [0x4000_0100u64];
    let m_insts_mem = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
        wi(IrOp::SetX, IrTy::Void, 1, 1, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 0),
    ];
    let mut v2_acyclic = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM | FLAG_HW_MMU,
        &[
            (&m_imms_fwd, &m_insts_mem, 0x4000_0000, 0x20, 2),
            (&m_imms_exit, &m_insts_mem, 0x4000_0020, 0x20, 2),
        ],
    );
    v2_acyclic[12..16].copy_from_slice(&0x100u32.to_le_bytes());
    let mut v2_cyclic = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM | FLAG_HW_MMU,
        &[
            (&m_imms_fwd, &m_insts_mem, 0x4000_0000, 0x20, 2),
            (&m_imms_back, &m_insts_mem, 0x4000_0020, 0x20, 2),
        ],
    );
    v2_cyclic[12..16].copy_from_slice(&0x100u32.to_le_bytes());
    let (blk_v2a, art_v2a) = compiler.compile_kwir_relocatable(&v2_acyclic).expect("v2 acyclic");
    assert!(!blk_v2a.has_intra_loop && !art_v2a.has_intra_loop);
    assert_eq!(RelocatableKwirArtifact::from_bytes(&art_v2a.to_bytes()).unwrap(), art_v2a);

    let (blk_v2c, art_v2c) = compiler.compile_kwir_relocatable(&v2_cyclic).expect("v2 cyclic");
    assert!(blk_v2c.has_intra_loop && art_v2c.has_intra_loop);
    let art_v2c_dec = RelocatableKwirArtifact::from_bytes(&art_v2c.to_bytes()).unwrap();
    assert!(art_v2c_dec.has_intra_loop);
    assert_eq!(art_v2c_dec, art_v2c);

    // 3. Dead `CTX_HW_VA_LIMIT_OFF` (+24) load elided from `entry` when `full_hw_perm && va_limit_is_4gib`:
    let opts_4g = BuildOpts {
        full_hw_perm: true,
        va_limit_is_4gib: true,
        ..BuildOpts::default()
    };
    let opts_lim = BuildOpts {
        full_hw_perm: true,
        va_limit_is_4gib: false,
        ..BuildOpts::default()
    };
    let (f_v2_4g, _) =
        build_clif_region_v2_with_opts(&v2_acyclic, 0, CallConv::Tail, opts_4g, None).unwrap();
    let entry_v2_4g = f_v2_4g.display().to_string();
    let entry_v2_4g_blk = entry_v2_4g.split("\nblock1").next().unwrap();
    assert!(
        !entry_v2_4g_blk.contains("v0+24"),
        "v2 HwMmu entry MUST drop dead va_limit (+24) load under full_hw_perm && va_limit_is_4gib:\n{entry_v2_4g_blk}"
    );

    let (f_v2_lim, _) =
        build_clif_region_v2_with_opts(&v2_acyclic, 1, CallConv::Tail, opts_lim, None).unwrap();
    let entry_v2_lim = f_v2_lim.display().to_string();
    let entry_v2_lim_blk = entry_v2_lim.split("\nblock1").next().unwrap();
    assert!(
        entry_v2_lim_blk.contains("v0+24"),
        "v2 HwMmu entry MUST still load va_limit (+24) when va_limit_is_4gib == false:\n{entry_v2_lim_blk}"
    );

    let v1_mem = encode_test_wire(
        &m_insts_mem,
        &m_imms_exit,
        0x4000_0000,
        0x20,
        2,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let (f_v1_4g, _) =
        build_clif_function_with_opts(&v1_mem, 2, CallConv::Tail, opts_4g, None).unwrap();
    let entry_v1_4g = f_v1_4g.display().to_string();
    let entry_v1_4g_blk = entry_v1_4g.split("\nblock1").next().unwrap();
    assert!(
        !entry_v1_4g_blk.contains("v0+24"),
        "v1 HwMmu entry MUST drop dead va_limit (+24) load under full_hw_perm && va_limit_is_4gib:\n{entry_v1_4g_blk}"
    );
}

#[test]
fn wave6_native_xfer_1024_sets_full_bit_hash_and_16member_clif_metrics() {
    assert_eq!(NATIVE_XFER_SETS, 1024);
    assert_eq!(NATIVE_XFER_WAYS, 4);
    assert_eq!(NATIVE_XFER_LEN, 4096);
    assert_eq!(NATIVE_XFER_SET_MASK, 1023);

    // Every PC bit from bit 2 through bit 29 (including bits 11 and 12!) must affect set index.
    let base_pc = 0x4000_0000u64;
    let base_set = native_xfer_set_idx(base_pc);
    for bit in 2..=29u32 {
        assert_ne!(
            native_xfer_set_idx(base_pc ^ (1u64 << bit)),
            base_set,
            "bit {bit} must affect native_xfer_set_idx"
        );
    }

    // Build realistic 16-member HwMmu and SwDtlb regions (each member has 2 coalesced loads,
    // 2 coalesced stores, 2 single-member temp regs, and shared cross-member X2/X3) and
    // verify compact CLIF block/insn/param counts.
    let mut mem_imms = Vec::new();
    let mut mem_insts = Vec::new();
    for m in 0..16usize {
        let next_pc = if m + 1 < 16 {
            0x4000_0000u64 + ((m + 1) as u64) * 0x40
        } else {
            0x4000_1000u64
        };
        let tmp_reg = 8 + (m as u8 % 16); // single-member temp in several members
        let imms = vec![8u64, 16u64, 24u64, next_pc];
        let insts = vec![
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: X0 (base)
            wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),       // 1: X2 (cross-member)
            wi(IrOp::GetX, IrTy::I64, 3, NO_VAL, NO_VAL, NO_VAL, 0),       // 2: X3 (cross-member)
            wi(IrOp::GetX, IrTy::I64, tmp_reg, NO_VAL, NO_VAL, NO_VAL, 0), // 3: local reg
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 4: 8
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),        // 5: 16
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),        // 6: 24
            wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),         // 7: [X0, #0]
            wi(IrOp::Add64, IrTy::I64, 0, 0, 4, NO_VAL, 0),                // 8: X0 + 8
            wi(IrOp::MemLoad, IrTy::I64, 1, 8, NO_VAL, NO_VAL, 3),         // 9: [X0, #8]
            wi(IrOp::Add64, IrTy::I64, 0, 7, 9, NO_VAL, 0),                // 10: sum
            wi(IrOp::Add64, IrTy::I64, 0, 10, 1, NO_VAL, 0),               // 11: + X2
            wi(IrOp::Add64, IrTy::I64, 0, 11, 2, NO_VAL, 0),               // 12: + X3
            wi(IrOp::Add64, IrTy::I64, 0, 12, 3, NO_VAL, 0),               // 13: + tmp
            wi(IrOp::SetX, IrTy::Void, tmp_reg, 13, NO_VAL, NO_VAL, 0),    // 14: tmp = ...
            wi(IrOp::Add64, IrTy::I64, 0, 0, 5, NO_VAL, 0),                // 15: X0 + 16
            wi(IrOp::MemStore, IrTy::Void, 2, 15, 13, NO_VAL, 3),          // 16: [X0, #16]
            wi(IrOp::Add64, IrTy::I64, 0, 0, 6, NO_VAL, 0),                // 17: X0 + 24
            wi(IrOp::MemStore, IrTy::Void, 3, 17, 10, NO_VAL, 3),          // 18: [X0, #24]
            wi(IrOp::SetX, IrTy::Void, 2, 13, NO_VAL, NO_VAL, 0),          // 19: X2 = ...
            wi(IrOp::TermGoto, IrTy::Void, 4, NO_VAL, NO_VAL, NO_VAL, 3),
        ];
        mem_imms.push(imms);
        mem_insts.push(insts);
    }
    let members: Vec<(&[u64], &[WireInst], u64, u16, u16)> = (0..16)
        .map(|m| {
            (
                mem_imms[m].as_slice(),
                mem_insts[m].as_slice(),
                0x4000_0000u64 + (m as u64) * 0x40,
                0x40u16,
                6u16,
            )
        })
        .collect();

    let mut hw_v2 = encode_test_region_v2(FLAG_RO_SEALED | FLAG_HAS_MEM | FLAG_HW_MMU, &members);
    hw_v2[12..16].copy_from_slice(&0x100u32.to_le_bytes());
    let sw_v2 = encode_test_region_v2(FLAG_RO_SEALED | FLAG_HAS_MEM, &members);

    let count_clif = |f: &cranelift_codegen::ir::Function| -> (usize, usize, usize) {
        let blocks = f.layout.blocks().count();
        let insts: usize = f.layout.blocks().map(|b| f.layout.block_insts(b).count()).sum();
        let params: usize = f.layout.blocks().map(|b| f.dfg.block_params(b).len()).sum();
        (blocks, insts, params)
    };

    let mut pool_hw = TailLinkPool::new();
    let (f_hw, _) = build_clif_region_v2_with_opts(
        &hw_v2,
        0,
        CallConv::Tail,
        BuildOpts {
            full_hw_perm: true,
            va_limit_is_4gib: true,
            ..BuildOpts::default()
        },
        Some(&mut pool_hw),
    )
    .expect("build 16m HwMmu");
    let (hw_blks, hw_insts, hw_params) = count_clif(&f_hw);

    let mut pool_sw = TailLinkPool::new();
    let (f_sw, _) = build_clif_region_v2_with_opts(
        &sw_v2,
        1,
        CallConv::Tail,
        BuildOpts::default(),
        Some(&mut pool_sw),
    )
    .expect("build 16m SwDtlb");
    let (sw_blks, sw_insts, sw_params) = count_clif(&f_sw);

    // Wave-7 (SharedTailExit pc_param elision + lazy K64/affine + HwMmu coalesced
    // host_base offset folding) keeps 16-member CLIF sizes even more compact.
    assert!(
        hw_insts < 1000 && hw_params < 120,
        "16-member HwMmu CLIF should be compact (got blocks={hw_blks}, insts={hw_insts}, params={hw_params})"
    );
    assert!(
        sw_insts < 1650 && sw_params < 200,
        "16-member SwDtlb CLIF should be compact (got blocks={sw_blks}, insts={sw_insts}, params={sw_params})"
    );
}

#[test]
fn wave7_shared_tail_exit_pc_elision_and_short_circuit_pic_ras() {
    // 7.1.1 + 7.1.2: SharedTailExit must elide `pc_param` completely (6 params for v1,
    // 7 params for v2 with cur_tag), never materialize `target_pc` at static exit sites,
    // load `target_pc` from `[link + 8]` inside cold `miss_blk`, and use 2-step short-circuit
    // branching (`brif target_fn` -> `icmp uge cur_jl, target_ninsn; brif`) with ZERO `band`.
    let v1_imms = [0x4000_beefu64];
    let v1_insts = [wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0)];
    let v1_bytes = encode_test_wire_full(
        &v1_insts,
        &v1_imms,
        0x4000_0000,
        0,
        0x10,
        0,
        2,
        FLAG_RO_SEALED,
    );
    let mut pool = TailLinkPool::new();
    let (f_v1, _) =
        build_clif_function_with_opts(&v1_bytes, 0, CallConv::Tail, BuildOpts::default(), Some(&mut pool))
            .expect("build v1 tail");
    let ir = f_v1.display().to_string();
    // Static target_pc (0x4000_beef = 1073790703) must NOT appear as an iconst anywhere in IR!
    assert!(
        !ir.contains("0x4000_beef") && !ir.contains("1073790703"),
        "SharedTailExit must not materialize static target_pc in CLIF:\n{ir}"
    );
    // SharedTailExit block (block1) has 6 params: (link, jl, sp, fp, x0, x1) — NO pc_param!
    let b1_hdr = ir
        .lines()
        .find(|l| l.starts_with("block1("))
        .expect("block1 header");
    assert_eq!(
        b1_hdr.matches("i64").count(),
        6,
        "v1 SharedTailExit must have 6 i64 params (no pc_param): {b1_hdr}"
    );
    // Hot path checks `brif target_fn` directly with zero `band` inside SharedTailExit (block1+).
    let ste_ir = ir.split("\nblock1(").nth(1).expect("block1 body");
    assert!(
        !ste_ir.contains("band "),
        "SharedTailExit must use short-circuit branching with zero `band`:\n{ste_ir}"
    );
    // Cold miss block loads target_pc from [link + 8].
    assert!(
        ir.contains("+8"),
        "SharedTailExit cold miss_blk must load target_pc from TL_TARGET_PC_OFF (+8):\n{ir}"
    );

    // 7.1.3: SharedPicExit + SharedRasExit check `tpc == npc` before loading `tfn`
    // and never emit `band(fn_nz, pc_ok)`!
    let m0_imms = [0x4000_2000u64];
    let mut ret_wi = wi(IrOp::TermIndirect, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0);
    ret_wi.fl |= FL_SIGNED; // RET -> SharedRasExit -> SharedPicExit
    let m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 30, NO_VAL, NO_VAL, NO_VAL, 0),
        ret_wi,
    ];
    let v2_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&m0_imms, &m0_insts, 0x4000_0000, 0x10, 2)],
    );
    let mut pool2 = TailLinkPool::new();
    let (f_v2, _) = build_clif_region_v2_with_opts(
        &v2_bytes,
        1,
        CallConv::Tail,
        BuildOpts::default(),
        Some(&mut pool2),
    )
    .expect("build v2 ras/pic");
    let ir2 = f_v2.display().to_string();
    // In RAS/PIC/native_xfer probes, `band` must only appear for bitmasks (`band v, iconst`),
    // never `band.i8` combining two boolean predicates!
    assert!(
        !ir2.contains("band.i8"),
        "SharedRasExit/SharedPicExit must not combine predicates with band.i8:\n{ir2}"
    );

    // Live execution check: unlinked static tail exit populates regs.pc from TL_TARGET_PC_OFF!
    let mut compiler = NativeJitCompiler::new("none").expect("compiler");
    let blk = compiler.compile_kwir(&v1_bytes).expect("compile v1");
    let mut regs = [0u64; 36];
    let mut cur_val = 0i64;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        cur_ptr: &mut cur_val as *mut i64,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    assert_eq!(regs[32], 0x4000_beef);
    assert!(!ctx.pending_link.is_null());
}

#[test]
fn wave7_lazy_k64_direct_imm_and_coalesced_const_base() {
    // 7.2: Lazy K64/K32 materialization + identity/const folding + zero dead iconst!
    // Block exercises:
    // - Dead K64 (never used) -> 0 iconst
    // - Identity Add64(x0, 0), Or64(x0, 0), Xor64(x0, 0), Shl64(x0, 0) -> 0 iconst
    // - Add64(x0, 16) -> deferred affine -> materialized once at consumer
    // - And64(x, 0xff), Shl64(x, 3), ShrU64(x, 1), ShrS64(x, 1), Cmp64(LtS, 100, x) (const LHS!)
    // - Sub64(0, x) -> ineg (0 iconst!)
    // - 32-bit K32 + Add32/Sub32/And32/Or32/Xor32/Shl32/Cmp32
    let imms = [
        0xdead_beef_cafe_0001u64, // 0: dead K64 (must emit ZERO iconst!)
        0u64,                     // 1: 0 (identity + ineg)
        16u64,                    // 2: 16
        0xffu64,                  // 3: 0xff
        3u64,                     // 4: 3
        100u64,                   // 5: 100
        1u64,                     // 6: 1
        0x4000_1000u64,           // 7: exit pc
    ];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 0: X0
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),         // 1: dead K64
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),         // 2: K64(0)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),         // 3: K64(16)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3),         // 4: K64(0xff)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 4),         // 5: K64(3)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 5),         // 6: K64(100)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 6),         // 7: K64(1)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 2, NO_VAL, 0),                 // 8: X0 + 0 (identity!)
        wi(IrOp::Or64, IrTy::I64, 0, 8, 2, NO_VAL, 0),                  // 9: | 0 (identity!)
        wi(IrOp::Xor64, IrTy::I64, 0, 9, 2, NO_VAL, 0),                 // 10: ^ 0 (identity!)
        wi(IrOp::Shl64, IrTy::I64, 0, 10, 2, NO_VAL, 0),                // 11: << 0 (identity!)
        wi(IrOp::Add64, IrTy::I64, 0, 11, 3, NO_VAL, 0),                // 12: X0 + 16
        wi(IrOp::And64, IrTy::I64, 0, 12, 4, NO_VAL, 0),                // 13: & 0xff
        wi(IrOp::Shl64, IrTy::I64, 0, 13, 5, NO_VAL, 0),                // 14: << 3
        wi(IrOp::ShrU64, IrTy::I64, 0, 14, 7, NO_VAL, 0),               // 15: >>u 1
        wi(IrOp::SetX, IrTy::Void, 1, 15, NO_VAL, NO_VAL, 0),           // 16: X1 = (((X0+16)&0xff)<<3)>>1
        wi(IrOp::Sub64, IrTy::I64, 0, 2, 0, NO_VAL, 0),                 // 17: 0 - X0 -> ineg!
        wi(IrOp::SetX, IrTy::Void, 2, 17, NO_VAL, NO_VAL, 0),           // 18: X2 = -X0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::LtS as u8, 6, 0, NO_VAL, 0),  // 19: 100 <s X0 (const LHS!)
        wi(IrOp::Zext32, IrTy::I64, 0, 19, NO_VAL, NO_VAL, 0),          // 20: zext bool directly I8->I64!
        wi(IrOp::SetX, IrTy::Void, 3, 20, NO_VAL, NO_VAL, 0),           // 21: X3 = (100 <s X0)
        // 32-bit immediate ops
        wi(IrOp::Wrap32, IrTy::I32, 0, 0, NO_VAL, NO_VAL, 0),           // 22: w0
        wi(IrOp::K32, IrTy::I32, 0, 10, 0, NO_VAL, 0),                  // 23: K32(10)
        wi(IrOp::K32, IrTy::I32, 0, 2, 0, NO_VAL, 0),                   // 24: K32(2)
        wi(IrOp::Add32, IrTy::I32, 0, 22, 23, NO_VAL, 0),               // 25: w0 + 10
        wi(IrOp::Shl32, IrTy::I32, 0, 25, 24, NO_VAL, 0),               // 26: (w0 + 10) << 2
        wi(IrOp::Zext32, IrTy::I64, 0, 26, NO_VAL, NO_VAL, 0),          // 27: zext
        wi(IrOp::SetX, IrTy::Void, 4, 27, NO_VAL, NO_VAL, 0),           // 28: X4 = ((w0+10)<<2) as u64
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 7),   // 29
    ];
    let bytes = encode_test_wire(&insts, &imms, 0x4000_0000, 0x20, 6, 0);
    let (func, _) = build_clif_function(&bytes, 0, CallConv::Tail).expect("build lazy k64");
    let ir = func.display().to_string();
    assert!(
        !ir.contains("0xdead_beef_cafe_0001") && !ir.contains("-2401053088876232703"),
        "dead K64 must emit ZERO iconst:\n{ir}"
    );
    assert!(
        ir.contains("ineg "),
        "Sub64(0, x) must emit ineg:\n{ir}"
    );
    // `Zext32` on `Cmp64` must directly `uextend.i64` the raw `i8` with no intermediate `uextend.i32`!
    assert!(
        !ir.contains("uextend.i32"),
        "Cmp64 -> Zext32 must not emit redundant uextend.i32:\n{ir}"
    );

    let mut compiler = NativeJitCompiler::new("none").expect("compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile lazy k64");
    for x0 in [0u64, 50, 100, 101, 250, u64::MAX, i64::MIN as u64, i64::MAX as u64] {
        let mut regs = [0u64; 36];
        regs[0] = x0;
        let mut ctx = NativeCtx {
            x_ptr: regs.as_mut_ptr() as *mut u8,
            ..Default::default()
        };
        let _ = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
        assert_eq!(regs[1], ((x0.wrapping_add(16) & 0xff) << 3) >> 1);
        assert_eq!(regs[2], x0.wrapping_neg());
        assert_eq!(regs[3], u64::from(100i64 < (x0 as i64)));
        assert_eq!(regs[4], (((x0 as u32).wrapping_add(10)) << 2) as u64);
    }

    // Also test HwMmu coalesced access with a constant `K64` base address (`[#0x100]`, `[#0x108]`)
    // to verify lazy K64 materialization inside `mmu.rs`!
    let cm_imms = [0x100u64, 8u64, 0x4000_0020u64];
    let cm_insts = [
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: 0x100
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),       // 1: 8
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),        // 2: [0x100]
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),               // 3: 0x108
        wi(IrOp::MemLoad, IrTy::I64, 1, 3, NO_VAL, NO_VAL, 3),        // 4: [0x108]
        wi(IrOp::Add64, IrTy::I64, 0, 2, 4, NO_VAL, 0),               // 5: sum
        wi(IrOp::SetX, IrTy::Void, 0, 5, NO_VAL, NO_VAL, 0),          // 6: X0 = sum
        wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 2), // 7
    ];
    let cm_bytes = encode_test_wire(
        &cm_insts,
        &cm_imms,
        0x4000_0000,
        0x20,
        4,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let blk_cm = compiler.compile_kwir(&cm_bytes).expect("compile const-base mem");
    let mut gva = vec![0u8; 8192];
    gva[0x100..0x108].copy_from_slice(&111u64.to_le_bytes());
    gva[0x108..0x110].copy_from_slice(&222u64.to_le_bytes());
    let mut perm = vec![3u8; 4];
    let mut regs = [0u64; 36];
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: perm.as_mut_ptr(),
        hw_va_limit: 8192,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk_cm.func, &mut ctx, 100) };
    assert_eq!(ret, (100 << 8) | CODE_DONE);
    assert_eq!(regs[0], 333);
}

#[test]
fn wave7_hw_mmu_coalesced_host_base_offset_folding_and_3slot_loop_page() {
    // 7.3.2: HwMmu coalesced `[sp, #0]`, `[sp, #8]`, `[sp, #16]` + negative `[-16]`, `[-8]`
    // + `MEM_PAIR_LO`/`MEM_PAIR_HI` must compute ONE `host_base = iadd(eff_base, sp)`
    // and fold offsets directly into `load`/`store`!
    let imms = [8u64, 16u64, (-16i64) as u64, (-8i64) as u64, 0x4000_1000u64];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, SLOT_SP, NO_VAL, NO_VAL, NO_VAL, 0), // 0: SP
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 1: 8
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),        // 2: 16
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),         // 3: [SP+0] (leader)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),                // 4: SP+8 (folded, 0 inst!)
        wi(IrOp::MemLoad, IrTy::I64, 1, 4, NO_VAL, NO_VAL, 3),         // 5: [SP+8] (skip)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 2, NO_VAL, 0),                // 6: SP+16 (folded, 0 inst!)
        wi(IrOp::MemStore, IrTy::Void, 2, 6, 3, NO_VAL, 3),            // 7: [SP+16] = [SP+0]
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),        // 8: -16
        wi(IrOp::Add64, IrTy::I64, 0, 0, 8, NO_VAL, 0),                // 9: SP-16
        wi(IrOp::MemStore, IrTy::Void, 3, 9, 5, NO_VAL, 3 | MEM_PAIR_LO), // 10: STP lo [SP-16]
        wi(IrOp::MemStore, IrTy::Void, 3, NO_VAL, 3, NO_VAL, 3 | MEM_PAIR_HI), // 11: STP hi [SP-8]
        wi(IrOp::Add64, IrTy::I64, 0, 3, 5, NO_VAL, 0),                // 12: sum
        wi(IrOp::SetX, IrTy::Void, 0, 12, NO_VAL, NO_VAL, 0),          // 13: X0 = sum
        wi(IrOp::TermGoto, IrTy::Void, 4, NO_VAL, NO_VAL, NO_VAL, 4),  // 14
    ];
    let bytes = encode_test_wire(
        &insts,
        &imms,
        0x4000_0000,
        0x20,
        5,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let opts = BuildOpts {
        full_hw_perm: true,
        va_limit_is_4gib: true,
        ..BuildOpts::default()
    };
    let (func, _) = build_clif_function_with_opts(&bytes, 0, CallConv::Tail, opts, None)
        .expect("build HwMmu coalesced");
    let ir = func.display().to_string();
    // Verify folded constant offsets `+8`, `+16`, `-16`, `-8` on guest loads/stores!
    assert!(
        ir.contains("load.i64 notrap ")
            && ir.contains("+8")
            && ir.contains("+16")
            && ir.contains("-16")
            && ir.contains("-8"),
        "HwMmu coalesced accesses must fold constant offsets onto shared host_base:\n{ir}"
    );
    // Execute on BOTH hw_perm hit AND cold SW D-TLB fallback!
    for use_cold_sw in [false, true] {
        let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
            full_hw_perm: true,
            va_limit_is_4gib: false,
            ..NativeJitTuning::default()
        })
        .expect("compiler");
        let blk = compiler.compile_kwir(&bytes).expect("compile HwMmu coalesced");
        let mut gva = vec![0u8; 8192];
        let mut mem0 = vec![0u8; 8192];
        let mut perm = vec![if use_cold_sw { 0u8 } else { 3u8 }; (1 << 20) + 2];
        let mut tlb_r = make_empty_tlb();
        let mut tlb_w = make_empty_tlb();
        let sp = 0x100u64;
        if use_cold_sw {
            mem0[0x100..0x108].copy_from_slice(&0x1111_2222u64.to_le_bytes());
            mem0[0x108..0x110].copy_from_slice(&0x3333_4444u64.to_le_bytes());
            map_tlb_page(&mut tlb_r, 0x0, 0x0, false);
            map_tlb_page(&mut tlb_w, 0x0, 0x0, false);
        } else {
            gva[0x100..0x108].copy_from_slice(&0x1111_2222u64.to_le_bytes());
            gva[0x108..0x110].copy_from_slice(&0x3333_4444u64.to_le_bytes());
        }
        let mut regs = [0u64; 36];
        regs[SLOT_SP as usize] = sp;
        let mut ctx = NativeCtx {
            x_ptr: regs.as_mut_ptr() as *mut u8,
            guest_va_ptr: gva.as_mut_ptr(),
            hw_perm_ptr: perm.as_mut_ptr(),
            hw_va_limit: 8192,
            mem0_ptr: mem0.as_mut_ptr(),
            mem0_safe_limit: (mem0.len() - 16) as u64,
            tlb_r_ptr: tlb_r.as_ptr() as *const u8,
            tlb_w_ptr: tlb_w.as_ptr() as *const u8,
            ..Default::default()
        };
        let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
        assert_eq!(ret, (100 << 8) | CODE_DONE, "use_cold_sw={use_cold_sw}");
        assert_eq!(regs[0], 0x4444_6666, "use_cold_sw={use_cold_sw}");
        let mem = if use_cold_sw { &mem0 } else { &gva };
        assert_eq!(
            u64::from_le_bytes(mem[0x110..0x118].try_into().unwrap()),
            0x1111_2222
        );
        assert_eq!(
            u64::from_le_bytes(mem[0x0f0..0x0f8].try_into().unwrap()),
            0x3333_4444
        );
        assert_eq!(
            u64::from_le_bytes(mem[0x0f8..0x100].try_into().unwrap()),
            0x1111_2222
        );
    }

    // 7.3.1: 3-Slot LoopPage for v2 SW D-TLB loop with 3 distinct buckets:
    // (R, heap [X0]) + (W, heap [X1]) + (R, SP [SP+0])!
    // All 3 buckets are covered by 3 LoopPage slots -> entry emits ZERO mem0/tlb loads!
    let m0_imms = [8u64, 0x4000_0020u64];
    let m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: X0 (src heap)
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),       // 1: X1 (dst heap)
        wi(IrOp::GetX, IrTy::I64, SLOT_SP, NO_VAL, NO_VAL, NO_VAL, 0), // 2: SP
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 3: 8
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),         // 4: [X0] (R, heap)
        wi(IrOp::MemLoad, IrTy::I64, 1, 2, NO_VAL, NO_VAL, 3),         // 5: [SP] (R, sp)
        wi(IrOp::Add64, IrTy::I64, 0, 4, 5, NO_VAL, 0),                // 6: v_src + v_sp
        wi(IrOp::MemStore, IrTy::Void, 2, 1, 6, NO_VAL, 3),            // 7: [X1] = sum (W, heap)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),                // 8: X0 + 8
        wi(IrOp::SetX, IrTy::Void, 0, 8, NO_VAL, NO_VAL, 0),           // 9: X0 += 8
        wi(IrOp::Add64, IrTy::I64, 0, 1, 3, NO_VAL, 0),                // 10: X1 + 8
        wi(IrOp::SetX, IrTy::Void, 1, 10, NO_VAL, NO_VAL, 0),          // 11: X1 += 8
        wi(IrOp::TermGoto, IrTy::Void, 3, NO_VAL, NO_VAL, NO_VAL, 1),  // 12: goto M1
    ];
    let m1_imms = [1u64, 0u64, 0x4000_0000u64];
    let m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: X2 (cnt)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 1: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),                // 2: cnt - 1
        wi(IrOp::SetX, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),           // 3: X2 = cnt - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),        // 4: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 2, 4, NO_VAL, 0),  // 5: cnt - 1 != 0
        wi(IrOp::TermCond, IrTy::Void, 2, 5, NO_VAL, NO_VAL, 2),       // 6: loop
    ];
    let sw3_bytes = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM,
        &[
            (&m0_imms, &m0_insts, 0x4000_0000, 0x20, 4),
            (&m1_imms, &m1_insts, 0x4000_0020, 0x20, 3),
        ],
    );
    let (clif_sw3, _) = build_clif_region_v2(&sw3_bytes, 0, CallConv::Tail).expect("build 3-slot");
    let sw3_ir = clif_sw3.display().to_string();
    let sw3_entry = sw3_ir.split("block1").next().unwrap();
    for off in ["+96", "+104", "+112", "+120"] {
        assert!(
            !sw3_entry.contains(off),
            "3-slot LoopPage must eliminate entry load ctx{off} when all 3 buckets are covered:\n{sw3_entry}"
        );
    }

    // Live execution across 4 KiB page boundaries on all 3 streams!
    let mut compiler = NativeJitCompiler::new("none").expect("compiler");
    let blk3 = compiler.compile_kwir(&sw3_bytes).expect("compile 3-slot");
    let mut mem0 = vec![0u8; 6 * 4096];
    let mut tlb_r = make_empty_tlb();
    let mut tlb_w = make_empty_tlb();
    let src_p0 = 0x10_0000u64;
    let src_p1 = 0x10_1000u64;
    let dst_p0 = 0x20_0000u64;
    let dst_p1 = 0x20_1000u64;
    let sp_p0 = 0x30_0000u64;
    map_tlb_page(&mut tlb_r, src_p0, 0x0000, false);
    map_tlb_page(&mut tlb_r, src_p1, 0x1000, false);
    map_tlb_page(&mut tlb_w, dst_p0, 0x2000, false);
    map_tlb_page(&mut tlb_w, dst_p1, 0x3000, false);
    map_tlb_page(&mut tlb_r, sp_p0, 0x4000, false);

    // Seed SP constant = 1000, and 16 u64 elements straddling the 4 KiB boundary!
    mem0[0x4000..0x4008].copy_from_slice(&1000u64.to_le_bytes());
    let start_off = 4096 - 8 * 8; // 8 elems on p0, 8 elems on p1
    for k in 0..16usize {
        let val = (k as u64 + 1) * 10;
        let mem_off = if k < 8 {
            start_off + k * 8
        } else {
            0x1000 + (k - 8) * 8
        };
        mem0[mem_off..mem_off + 8].copy_from_slice(&val.to_le_bytes());
    }
    let mut regs = [0u64; 36];
    regs[0] = src_p0 + start_off as u64;
    regs[1] = dst_p0 + start_off as u64;
    regs[2] = 16;
    regs[SLOT_SP as usize] = sp_p0;
    let mut cur_val = 0i64;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        cur_ptr: &mut cur_val as *mut i64,
        mem0_ptr: mem0.as_mut_ptr(),
        mem0_safe_limit: (mem0.len() - 16) as u64,
        tlb_r_ptr: tlb_r.as_ptr() as *const u8,
        tlb_w_ptr: tlb_w.as_ptr() as *const u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk3.func, &mut ctx, 1000) };
    assert_eq!(ret & 0xff, CODE_DONE);
    assert_eq!(regs[2], 0);
    for k in 0..16usize {
        let mem_off = if k < 8 {
            0x2000 + start_off + k * 8
        } else {
            0x3000 + (k - 8) * 8
        };
        let got = u64::from_le_bytes(mem0[mem_off..mem_off + 8].try_into().unwrap());
        assert_eq!(got, (k as u64 + 1) * 10 + 1000, "element {k}");
    }
}

#[test]
fn wave7_raw_i8_tbz_tbnz_fusion_and_exhaustive_test_cond_fast_paths() {
    // 7.4.1: Raw I8 bool fusion + ARM64 single-instruction `tbz` / `tbnz`!
    let mut compiler = NativeJitCompiler::new("none").expect("compiler");

    for (bit, is_tbnz) in [(0u32, false), (5, false), (31, false), (63, false), (0, true), (5, true), (63, true)] {
        let mask = 1u64 << bit;
        let imms = [mask, 0u64, 0x4000_2000u64];
        let insts = if is_tbnz {
            // Test `And64(x0, 1<<bit)` -> `Cmp64(Ne, m, 0)` -> `TermCond` (unwrapped to `tbnz`!)
            vec![
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::And64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
                wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 2, 3, NO_VAL, 0),
                wi(IrOp::TermCond, IrTy::Void, 0, 4, NO_VAL, NO_VAL, 2),
            ]
        } else {
            // Test `And64(x0, 1<<bit)` -> `Eqz64` -> `TermCond` (raw I8 -> `tbz`!)
            vec![
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::And64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
                wi(IrOp::Eqz64, IrTy::I32, 0, 2, NO_VAL, NO_VAL, 0),
                wi(IrOp::TermCond, IrTy::Void, 0, 3, NO_VAL, NO_VAL, 2),
            ]
        };
        let bytes = encode_test_wire(&insts, &imms, 0x4000_0000, 0x10, 2, FLAG_RO_SEALED);
        let mut pool = TailLinkPool::new();
        let (f, _) = build_clif_function_with_opts(
            &bytes,
            0,
            CallConv::Tail,
            BuildOpts::default(),
            Some(&mut pool),
        )
        .expect("build tbz/tbnz");
        let ir = f.display().to_string();
        assert!(
            !ir.contains("uextend.i32"),
            "raw I8 bool fusion must omit uextend.i32:\n{ir}"
        );

        let blk = compiler.compile_kwir(&bytes).expect("compile tbz/tbnz");
        #[cfg(target_arch = "aarch64")]
        {
            let code_slice =
                unsafe { std::slice::from_raw_parts(blk.func as *const u8, blk.code_len) };
            let want_op = if is_tbnz { 0x3700_0000u32 } else { 0x3600_0000u32 };
            let found = code_slice.chunks_exact(4).any(|ch| {
                let w = u32::from_le_bytes(ch.try_into().unwrap());
                (w & 0x7f00_0000) == want_op
            });
            assert!(
                found,
                "expected AArch64 {} instruction for bit {bit}",
                if is_tbnz { "tbnz" } else { "tbz" }
            );
        }

        // Execute with bit clear and bit set.
        for bit_set in [false, true] {
            let mut regs = [0u64; 36];
            regs[0] = if bit_set { mask } else { !mask };
            let mut ctx = NativeCtx {
                x_ptr: regs.as_mut_ptr() as *mut u8,
                ..Default::default()
            };
            let _ = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
            let expect_taken = if is_tbnz { bit_set } else { !bit_set };
            assert_eq!(
                regs[32],
                if expect_taken { 0x4000_2000 } else { 0x4000_0010 },
                "bit={bit} is_tbnz={is_tbnz} bit_set={bit_set}"
            );
        }
    }

    // 7.4.2: Exhaustive verification of ALL 14 AArch64 condition codes on:
    // - LazyFlag::Sub (64-bit & 32-bit, reg & const RHS)
    // - LazyFlag::Add (64-bit & 32-bit, reg & const RHS)
    // - LazyFlag::Fcmp (F64 & F32, including +0.0, -0.0, NaN, +/-inf)
    const ALL_CC_MASKS: [u16; 14] = [
        0xf0f0, // EQ
        0x0f0f, // NE
        0xcccc, // CS/HS
        0x3333, // CC/LO
        0xff00, // MI
        0x00ff, // PL
        0xaaaa, // VS
        0x5555, // VC
        0x0c0c, // HI
        0xf3f3, // LS
        0xaa55, // GE
        0x55aa, // LT
        0x0a05, // GT
        0xf5fa, // LE
    ];

    // Helper: compile a single block testing ALL 14 CCs via `TestCond` (fast paths) AND
    // `PackNzcv` (ground truth) into X2..X15 and X16 respectively, verifying 0 `ishl ... 31`
    // in the TestCond-only build!
    for &(is_add, is_w32) in &[(false, false), (false, true), (true, false), (true, true)] {
        let mut insts = vec![
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: X0
            wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0), // 1: X1
        ];
        let (op_a, op_b) = if is_w32 {
            insts.push(wi(IrOp::Wrap32, IrTy::I32, 0, 0, NO_VAL, NO_VAL, 0)); // 2
            insts.push(wi(IrOp::Wrap32, IrTy::I32, 0, 1, NO_VAL, NO_VAL, 0)); // 3
            (2u16, 3u16)
        } else {
            (0u16, 1u16)
        };
        let fl_idx = insts.len() as u16;
        let mut fwi = wi(
            if is_add { IrOp::FlagsAdd } else { IrOp::FlagsSub },
            IrTy::Flags,
            0,
            op_a,
            op_b,
            NO_VAL,
            0,
        );
        if is_w32 {
            fwi.fl |= FL_W32;
        }
        insts.push(fwi);
        for (cc_i, &mask) in ALL_CC_MASKS.iter().enumerate() {
            let tc_idx = insts.len() as u16;
            insts.push(wi(IrOp::TestCond, IrTy::I32, 0, fl_idx, NO_VAL, NO_VAL, mask));
            let zx_idx = insts.len() as u16;
            insts.push(wi(IrOp::Zext32, IrTy::I64, 0, tc_idx, NO_VAL, NO_VAL, 0));
            insts.push(wi(IrOp::SetX, IrTy::Void, (2 + cc_i) as u8, zx_idx, NO_VAL, NO_VAL, 0));
        }
        // Check fast-path CLIF before adding PackNzcv: ZERO `emit_pack_nzcv` (no shift by 31)!
        let mut fast_insts = insts.clone();
        fast_insts.push(wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0));
        let fast_bytes = encode_test_wire(&fast_insts, &[0x4000_0020], 0x4000_0000, 0x20, 2, 0);
        let (f_fast, _) = build_clif_function(&fast_bytes, 0, CallConv::Tail).expect("build fast flags");
        let ir_fast = f_fast.display().to_string();
        assert!(
            !ir_fast.contains("iconst.i32 31"),
            "all 14 CCs for add={is_add} w32={is_w32} must use fast paths without emit_pack_nzcv:\n{ir_fast}"
        );

        let pk_idx = insts.len() as u16;
        insts.push(wi(IrOp::PackNzcv, IrTy::I64, 0, fl_idx, NO_VAL, NO_VAL, 0));
        insts.push(wi(IrOp::SetX, IrTy::Void, 16, pk_idx, NO_VAL, NO_VAL, 0));
        insts.push(wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0));

        let bytes = encode_test_wire(&insts, &[0x4000_0020], 0x4000_0000, 0x20, 2, 0);
        let blk = compiler.compile_kwir(&bytes).expect("compile flags test");

        let edge_vals: &[u64] = if is_w32 {
            &[
                0,
                1,
                2,
                0x7fff_fffe,
                0x7fff_ffff,
                0x8000_0000,
                0x8000_0001,
                0xffff_fffe,
                0xffff_ffff,
            ]
        } else {
            &[
                0,
                1,
                2,
                (i64::MAX - 1) as u64,
                i64::MAX as u64,
                i64::MIN as u64,
                (i64::MIN + 1) as u64,
                u64::MAX - 1,
                u64::MAX,
            ]
        };
        for &a in edge_vals {
            for &b in edge_vals {
                let mut regs = [0u64; 36];
                regs[0] = a;
                regs[1] = b;
                let mut ctx = NativeCtx {
                    x_ptr: regs.as_mut_ptr() as *mut u8,
                    ..Default::default()
                };
                let _ = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
                let idx4 = ((regs[16] >> 28) & 15) as u32;
                for (cc_i, &mask) in ALL_CC_MASKS.iter().enumerate() {
                    let expected = ((mask >> idx4) & 1) as u64;
                    assert_eq!(
                        regs[2 + cc_i],
                        expected,
                        "mismatch add={is_add} w32={is_w32} cc_mask={mask:#06x} a={a:#x} b={b:#x} nzcv_idx={idx4:#x}"
                    );
                }
            }
        }
    }

    // Exhaustive `LazyFlag::Fcmp` verification across ALL 14 condition codes for BOTH F64 and F32!
    for is_f32 in [false, true] {
        let mut insts = vec![
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: raw a bits
            wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0), // 1: raw b bits
        ];
        let (fa, fb) = if is_f32 {
            insts.push(wi(IrOp::Wrap32, IrTy::I32, 0, 0, NO_VAL, NO_VAL, 0)); // 2
            insts.push(wi(IrOp::Wrap32, IrTy::I32, 0, 1, NO_VAL, NO_VAL, 0)); // 3
            let mut ba = wi(IrOp::BitcastIF, IrTy::F32, 0, 2, NO_VAL, NO_VAL, 0);
            ba.fl |= FL_W32;
            let mut bb = wi(IrOp::BitcastIF, IrTy::F32, 0, 3, NO_VAL, NO_VAL, 0);
            bb.fl |= FL_W32;
            insts.push(ba); // 4
            insts.push(bb); // 5
            (4u16, 5u16)
        } else {
            insts.push(wi(IrOp::BitcastIF, IrTy::F64, 0, 0, NO_VAL, NO_VAL, 0)); // 2
            insts.push(wi(IrOp::BitcastIF, IrTy::F64, 0, 1, NO_VAL, NO_VAL, 0)); // 3
            (2u16, 3u16)
        };
        let fl_idx = insts.len() as u16;
        let mut fc_wi = wi(IrOp::FlagsFcmp, IrTy::Flags, 0, fa, fb, NO_VAL, 0);
        if is_f32 {
            fc_wi.fl |= FL_W32;
        }
        insts.push(fc_wi);
        for (cc_i, &mask) in ALL_CC_MASKS.iter().enumerate() {
            let tc_idx = insts.len() as u16;
            insts.push(wi(IrOp::TestCond, IrTy::I32, 0, fl_idx, NO_VAL, NO_VAL, mask));
            let zx_idx = insts.len() as u16;
            insts.push(wi(IrOp::Zext32, IrTy::I64, 0, tc_idx, NO_VAL, NO_VAL, 0));
            insts.push(wi(IrOp::SetX, IrTy::Void, (2 + cc_i) as u8, zx_idx, NO_VAL, NO_VAL, 0));
        }
        let mut fast_insts = insts.clone();
        fast_insts.push(wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0));
        let fast_bytes = encode_test_wire(&fast_insts, &[0x4000_0020], 0x4000_0000, 0x20, 2, 0);
        let (f_fast, _) = build_clif_function(&fast_bytes, 0, CallConv::Tail).expect("build fast fcmp");
        let ir_fast = f_fast.display().to_string();
        assert!(
            !ir_fast.contains("iconst.i32 31"),
            "all 14 CCs for Fcmp f32={is_f32} must use direct fcmp without emit_pack_nzcv:\n{ir_fast}"
        );

        let pk_idx = insts.len() as u16;
        insts.push(wi(IrOp::PackNzcv, IrTy::I64, 0, fl_idx, NO_VAL, NO_VAL, 0));
        insts.push(wi(IrOp::SetX, IrTy::Void, 16, pk_idx, NO_VAL, NO_VAL, 0));
        insts.push(wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0));
        let bytes = encode_test_wire(&insts, &[0x4000_0020], 0x4000_0000, 0x20, 2, 0);
        let blk = compiler.compile_kwir(&bytes).expect("compile fcmp test");

        let f_vals: &[f64] = &[
            0.0,
            -0.0,
            1.0,
            2.0,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &a in f_vals {
            for &b in f_vals {
                let mut regs = [0u64; 36];
                if is_f32 {
                    regs[0] = (a as f32).to_bits() as u64;
                    regs[1] = (b as f32).to_bits() as u64;
                } else {
                    regs[0] = a.to_bits();
                    regs[1] = b.to_bits();
                }
                let mut ctx = NativeCtx {
                    x_ptr: regs.as_mut_ptr() as *mut u8,
                    ..Default::default()
                };
                let _ = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
                let idx4 = ((regs[16] >> 28) & 15) as u32;
                for (cc_i, &mask) in ALL_CC_MASKS.iter().enumerate() {
                    let expected = ((mask >> idx4) & 1) as u64;
                    assert_eq!(
                        regs[2 + cc_i],
                        expected,
                        "Fcmp mismatch f32={is_f32} cc_mask={mask:#06x} a={a} b={b} nzcv_idx={idx4:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn wave8_hw_mmu_v2_loop_page_hw_4k_straddle_smc_and_svc() {
    // 2-member `HwMmu` `v2` loop region:
    //   M0 (0x4000_0000): v = *(u64*)[X0]; X0 += X3; *(u64*)[X1] = v + 1; X1 += X3; goto M1
    //   M1 (0x4000_0020): X2 -= 1; if X2 != 0 goto M0 else exit 0x4000_1000
    // All memory accesses live inside the 2-member loop (`(R, heap)` and `(W, heap)`),
    // so BOTH buckets get `HwMmu` `LoopPage` slots and ALL 3 entry loads
    // (`gva_ptr`, `perm_ptr`, `va_limit`) are elided from `entry`!
    let m0_imms = [1u64, 0x4000_0020u64];
    let m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),    // 0: src
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),      // 1: *(u64*)src (op 0)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),     // 2: 1
        wi(IrOp::Add64, IrTy::I64, 0, 1, 2, NO_VAL, 0),             // 3: v + 1
        wi(IrOp::GetX, IrTy::I64, 3, NO_VAL, NO_VAL, NO_VAL, 0),    // 4: stride (X3)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 4, NO_VAL, 0),             // 5: src + stride
        wi(IrOp::SetX, IrTy::Void, 0, 5, NO_VAL, NO_VAL, 0),        // 6: X0 = src + stride
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),    // 7: dst
        wi(IrOp::MemStore, IrTy::Void, 1, 7, 3, NO_VAL, 3),         // 8: *(u64*)dst = v + 1 (op 1)
        wi(IrOp::Add64, IrTy::I64, 0, 7, 4, NO_VAL, 0),             // 9: dst + stride
        wi(IrOp::SetX, IrTy::Void, 1, 9, NO_VAL, NO_VAL, 0),        // 10: X1 = dst + stride
        wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let m1_imms = [1u64, 0u64, 0x4000_0000u64];
    let m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 2, 4, NO_VAL, 0),
        wi(IrOp::TermCond, IrTy::Void, 0, 5, NO_VAL, NO_VAL, 2),
    ];
    let mut bytes = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM | FLAG_HW_MMU,
        &[
            (&m0_imms, &m0_insts, 0x4000_0000, 0x20, 4),
            (&m1_imms, &m1_insts, 0x4000_0020, 0x20, 2),
        ],
    );
    bytes[12..16].copy_from_slice(&0x100u32.to_le_bytes());

    // (a) Verify CLIF IR: 0 `hw_perm`/`gva_ptr`/`va_limit` entry loads AND 0 `uload16` in hot M0 body!
    let mut pool = TailLinkPool::new();
    let (clif_fn, _) = build_clif_region_v2_with_opts(
        &bytes,
        0,
        CallConv::Tail,
        BuildOpts {
            full_hw_perm: true,
            va_limit_is_4gib: true,
            ..BuildOpts::default()
        },
        Some(&mut pool),
    )
    .expect("build HwMmu LoopPage CLIF");
    let ir = clif_fn.display().to_string();
    let entry_blk = ir.split("\nblock1").next().unwrap();
    for off in ["v0+8", "v0+16", "v0+24"] {
        assert!(
            !entry_blk.contains(off),
            "fully LoopPage-covered HwMmu v2 loop must elide ctx{off} from entry:\n{entry_blk}"
        );
    }
    // Hot M0 body (`\nblock1(`) must use the 3-insn `band_imm(-4089)` fast path with ZERO `uload16`!
    let m0_hdr_and_hot = ir
        .split("\nblock1(")
        .nth(1)
        .and_then(|s| s.split("cold").next())
        .unwrap();
    assert!(
        m0_hdr_and_hot.contains("-4089"),
        "expected 3-insn pow2 LoopPage band (-4089 == !0xfff | 7) in hot HwMmu loop:\n{m0_hdr_and_hot}"
    );
    assert!(
        !m0_hdr_and_hot.contains("uload16"),
        "hot HwMmu LoopPage body must have ZERO hw_perm uload16 loads:\n{m0_hdr_and_hot}"
    );

    let dtlb_idx = |va: u64| -> usize {
        ((((va >> 8) ^ ((va >> 15) & 0x3f000)) & 0x3fff0) >> 4) as usize
    };
    let map_tlb_page = |tlb: &mut [(u64, u64)], gva_page: u64, host_off: u64, code: bool| {
        let vpn = gva_page >> 12;
        let tag = if code { vpn | (1u64 << 63) } else { vpn };
        tlb[dtlb_idx(gva_page)] = (tag, host_off.wrapping_sub(gva_page));
    };

    // Execute across BOTH Tier-0 ("none") and Tier-1 ("speed", inline_cold_sw_probe = true),
    // and across BOTH full_hw_perm={true, false}!
    for &(opt_level, full_hw_perm) in &[
        ("none", true),
        ("speed", true),
        ("none", false),
        ("speed", false),
    ] {
        let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
            opt_level,
            full_hw_perm,
            va_limit_is_4gib: full_hw_perm,
            ..NativeJitTuning::default()
        })
        .expect("init compiler");
        let blk = compiler.compile_kwir(&bytes).expect("compile HwMmu LoopPage");

        let mut gva = vec![0u8; 8 * 4096];
        let mut mem0 = vec![0u8; 8 * 4096];
        let mut hw_perm = vec![0u8; (1 << 20) + 2];
        let mut tlb_r = vec![(u64::MAX, 0u64); 16384];
        let mut tlb_w = vec![(u64::MAX, 0u64); 16384];

        // Pages 0 & 1 (0x0000..0x2000): hw_perm = RW (16 KiB-mapped fast pages)
        hw_perm[0] = 0x03;
        hw_perm[1] = 0x03;
        // Pages 2 & 3 (0x2000..0x4000): hw_perm = RW (dst for hw_perm test)
        hw_perm[2] = 0x03;
        hw_perm[3] = 0x03;
        // Page 4 (0x4000): 4 KiB-only hw_perm == 0x00, tlb_r -> mem0[0x1000]
        hw_perm[4] = 0x00;
        map_tlb_page(&mut tlb_r, 0x4000, 0x1000, false);
        // Page 5 (0x5000): 4 KiB-only hw_perm == 0x00, tlb_w -> mem0[0x2000]
        hw_perm[5] = 0x00;
        map_tlb_page(&mut tlb_w, 0x5000, 0x2000, false);
        // Page 6 (0x6000): 4 KiB-only hw_perm == 0x00, tlb_w has SMC code_flag (bit 63)!
        hw_perm[6] = 0x00;
        map_tlb_page(&mut tlb_w, 0x6000, 0x3000, true);
        // Poison gva pages 4..=6 so any mistaken gva access is caught immediately!
        gva[0x4000..0x7000].fill(0xee);

        let mut regs = [0u64; 36];
        let mut cur_val = 0i64;
        let mut ctx = NativeCtx {
            x_ptr: regs.as_mut_ptr() as *mut u8,
            guest_va_ptr: gva.as_mut_ptr(),
            hw_perm_ptr: hw_perm.as_ptr(),
            hw_va_limit: if full_hw_perm {
                1u64 << 32
            } else {
                gva.len() as u64
            },
            cur_ptr: &mut cur_val as *mut i64,
            mem0_ptr: mem0.as_mut_ptr(),
            mem0_safe_limit: (mem0.len() - 16) as u64,
            tlb_r_ptr: tlb_r.as_ptr() as *const u8,
            tlb_w_ptr: tlb_w.as_ptr() as *const u8,
            ..Default::default()
        };

        // (a) 16 KiB hw_perm-mapped pages crossing page 0 -> page 1 and page 2 -> page 3!
        let start = 0x0fc0usize; // 8 elems on page 0, 8 elems on page 1
        for k in 0..16usize {
            let v = (k as u64 + 1) * 100;
            gva[start + k * 8..start + k * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        regs.fill(0);
        regs[0] = start as u64;
        regs[1] = (0x2000 + start) as u64;
        regs[2] = 16;
        regs[3] = 8;
        let r_a = unsafe { compiler.call_block(blk.func, &mut ctx, 500) };
        assert_eq!(r_a & 0xff, CODE_DONE, "case (a) opt={opt_level} full={full_hw_perm}");
        assert_eq!(regs[2], 0);
        for k in 0..16usize {
            let off = 0x2000 + start + k * 8;
            let got = u64::from_le_bytes(gva[off..off + 8].try_into().unwrap());
            assert_eq!(got, (k as u64 + 1) * 100 + 1, "case (a) elem {k}");
        }

        // (b) 4 KiB-only hw_perm == 0 pages backed by tlb_r/tlb_w -> cached in LoopPage, 0 handbacks!
        for k in 0..32usize {
            let v = 0x1000_0000u64 + (k as u64) * 7;
            mem0[0x1000 + k * 8..0x1000 + k * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        regs.fill(0);
        regs[0] = 0x4000;
        regs[1] = 0x5000;
        regs[2] = 32;
        regs[3] = 8;
        let r_b = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
        assert_eq!(r_b & 0xff, CODE_DONE, "case (b) opt={opt_level} full={full_hw_perm}");
        assert_eq!(regs[2], 0);
        for k in 0..32usize {
            let got = u64::from_le_bytes(mem0[0x2000 + k * 8..0x2000 + k * 8 + 8].try_into().unwrap());
            assert_eq!(got, 0x1000_0000u64 + (k as u64) * 7 + 1, "case (b) elem {k}");
        }
        assert!(
            gva[0x4000..0x6000].iter().all(|&b| b == 0xee),
            "case (b) must NEVER touch poisoned gva on hw_perm == 0 pages"
        );

        // (c) 4 KiB page-straddling unaligned load/store inside a LoopPage loop!
        // Start at 0x0ff4 (aligned-4, straddles at 0x0ffc -> 0x1004 on iter 1, then continues on page 1!).
        // Under full_hw_perm=true, the mapped adjacent-page straddle succeeds natively WITHOUT
        // poisoning the cache! Under full_hw_perm=false, straddle cleanly hands back at op 0 on iter 1!
        gva[0x0ff0..0x1040].fill(0);
        gva[0x2ff0..0x3040].fill(0);
        for k in 0..4usize {
            let v = 0xaaaa_0000_0000_0000u64 | (k as u64 + 1);
            let off = 0x0ff4 + k * 8;
            gva[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        regs.fill(0);
        regs[0] = 0x0ff4; // iter 0: 0x0ff4..0x0ffc (in-page 0), iter 1: 0x0ffc..0x1004 (STRADDLE!), iter 2: 0x1004..0x100c (page 1)
        regs[1] = 0x2ff4; // same straddle on dst (page 2 -> page 3)!
        regs[2] = 4;
        regs[3] = 8;
        let r_c = unsafe { compiler.call_block(blk.func, &mut ctx, 500) };
        if full_hw_perm {
            assert_eq!(r_c & 0xff, CODE_DONE, "case (c) full_hw_perm straddle must succeed");
            assert_eq!(regs[2], 0);
            for k in 0..4usize {
                let off = 0x2ff4 + k * 8;
                let got = u64::from_le_bytes(gva[off..off + 8].try_into().unwrap());
                assert_eq!(
                    got,
                    (0xaaaa_0000_0000_0000u64 | (k as u64 + 1)) + 1,
                    "case (c) elem {k}"
                );
            }
        } else {
            // Iter 0 completes (X0=0x0ffc, X1=0x2ffc, X2=3); iter 1 straddles at load op 0 -> handback 0!
            assert_eq!(r_c & 0xff, 0, "case (c) !full_hw_perm straddle must hand back at op 0");
            assert_eq!(regs[0], 0x0ffc);
            assert_eq!(regs[2], 3);
        }

        // (d) SMC code_flag bit 63 in tlb_w: writing to page 6 (0x6000) MUST hand back immediately at op 1!
        mem0[0x3000..0x3008].copy_from_slice(&0x5555_5555_5555_5555u64.to_le_bytes());
        regs.fill(0);
        regs[0] = 0x4000; // valid 4 KiB-only read page
        regs[1] = 0x6000; // SMC code page!
        regs[2] = 4;
        regs[3] = 8;
        let r_d = unsafe { compiler.call_block(blk.func, &mut ctx, 500) };
        assert_eq!(r_d & 0xff, 1, "case (d) SMC write must hand back at store op 1");
        assert_eq!(regs[3], 8, "case (d) stride reg preserved");
        assert_eq!(
            u64::from_le_bytes(mem0[0x3000..0x3008].try_into().unwrap()),
            0x5555_5555_5555_5555,
            "case (d) SMC code page must remain untouched"
        );
    }

    // (e) `TermSvc` inside a `HwMmu` `LoopPage` loop: verify syscall resets LoopPage cache!
    //   M0 (0x4000_0000): v = *(u64*)[X0]; X1 += v; X2 -= 1; if X2 != 0 goto M1 else exit 0x4000_1000
    //   M1 (0x4000_0020): TermSvc (remaps page 0x4000 in tlb_r from mem0[0x1000] to mem0[0x2000]!) -> fallthrough M0
    let svc_m0_imms = [1u64, 0u64, 0x4000_0020u64];
    let svc_m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),    // 0: X0
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),      // 1: *(u64*)X0
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),    // 2: X1
        wi(IrOp::Add64, IrTy::I64, 0, 2, 1, NO_VAL, 0),             // 3: X1 + v
        wi(IrOp::SetX, IrTy::Void, 1, 3, NO_VAL, NO_VAL, 0),        // 4: X1 = ...
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),    // 5: X2
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),     // 6: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 5, 6, NO_VAL, 0),             // 7: X2 - 1
        wi(IrOp::SetX, IrTy::Void, 2, 7, NO_VAL, NO_VAL, 0),        // 8: X2 = ...
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),     // 9: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 7, 9, NO_VAL, 0),
        wi(IrOp::TermCond, IrTy::Void, 0, 10, NO_VAL, NO_VAL, 2),
    ];
    let svc_m1_imms: [u64; 0] = [];
    let svc_m1_insts = [wi(IrOp::TermSvc, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0)];
    // M1 end_pc = 0x4000_0020 + (-0x20 as i16) = 0x4000_0000 (loops right back to M0!)
    let mut svc_bytes = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM | FLAG_HW_MMU,
        &[
            (&svc_m0_imms, &svc_m0_insts, 0x4000_0000, 0x1000, 4),
            (&svc_m1_imms, &svc_m1_insts, 0x4000_0020, (-0x20i16) as u16, 1),
        ],
    );
    svc_bytes[12..16].copy_from_slice(&0x100u32.to_le_bytes());

    extern "C" fn remap_page_syscall(ctx: *mut NativeCtx) -> u64 {
        unsafe {
            let tlb_r = (*ctx).tlb_r_ptr as *mut (u64, u64);
            let va = 0x4000u64;
            let idx = ((((va >> 8) ^ ((va >> 15) & 0x3f000)) & 0x3fff0) >> 4) as usize;
            // Remap guest VA 0x4000 from mem0[0x1000] to mem0[0x2000]!
            *tlb_r.add(idx) = (va >> 12, 0x2000u64.wrapping_sub(va));
            1
        }
    }

    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        full_hw_perm: true,
        va_limit_is_4gib: true,
        ..NativeJitTuning::default()
    })
    .expect("init svc compiler");
    let svc_blk = compiler.compile_kwir(&svc_bytes).expect("compile svc loop");
    let mut gva = vec![0u8; 8 * 4096];
    let mut mem0 = vec![0u8; 8 * 4096];
    let hw_perm = vec![0u8; (1 << 20) + 2];
    let mut tlb_r = vec![(u64::MAX, 0u64); 16384];
    map_tlb_page(&mut tlb_r, 0x4000, 0x1000, false);
    mem0[0x1000..0x1008].copy_from_slice(&111u64.to_le_bytes());
    mem0[0x2000..0x2008].copy_from_slice(&900u64.to_le_bytes());
    let mut regs = [0u64; 36];
    regs[0] = 0x4000;
    regs[1] = 0;
    regs[2] = 2;
    let mut cur_val = 0i64;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: 1u64 << 32,
        cur_ptr: &mut cur_val as *mut i64,
        mem0_ptr: mem0.as_mut_ptr(),
        mem0_safe_limit: (mem0.len() - 16) as u64,
        tlb_r_ptr: tlb_r.as_ptr() as *const u8,
        syscall_fast_fn: remap_page_syscall as *const () as usize,
        ..Default::default()
    };
    let r_svc = unsafe { compiler.call_block(svc_blk.func, &mut ctx, 500) };
    assert_eq!(r_svc & 0xff, CODE_DONE);
    // Iter 0 reads 111 (from mem0[0x1000]); TermSvc remaps 0x4000 -> mem0[0x2000] and resets
    // LoopPage to PAGE_BASE_SENTINEL; Iter 1 MUST refill and read 900 -> total 1011!
    assert_eq!(
        regs[1], 1011,
        "TermSvc MUST invalidate HwMmu LoopPage cache (expected 111 + 900 = 1011)"
    );

    // (f) 16-member cyclic HwMmu LoopPage region with coalesced reads + writes on the same base X0:
    // verifies `split_rw = true` keeps R and W LoopPage slots strictly separated AND checks compact CLIF metrics!
    let mut cyc_imms = Vec::new();
    let mut cyc_insts = Vec::new();
    for m in 0..16usize {
        let next_pc = if m + 1 < 16 {
            0x4000_0000u64 + ((m + 1) as u64) * 0x40
        } else {
            0x4000_0000u64 // loop back to M0!
        };
        cyc_imms.push(vec![8u64, 16u64, 24u64, next_pc]);
        cyc_insts.push(vec![
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),
            wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::MemLoad, IrTy::I64, 1, 5, NO_VAL, NO_VAL, 3),
            wi(IrOp::Add64, IrTy::I64, 0, 4, 6, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 2, NO_VAL, 0),
            wi(IrOp::MemStore, IrTy::Void, 2, 8, 7, NO_VAL, 3),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),
            wi(IrOp::MemStore, IrTy::Void, 3, 10, 4, NO_VAL, 3),
            wi(IrOp::TermGoto, IrTy::Void, 4, NO_VAL, NO_VAL, NO_VAL, 3),
        ]);
    }
    let cyc_members: Vec<(&[u64], &[WireInst], u64, u16, u16)> = (0..16)
        .map(|m| {
            (
                cyc_imms[m].as_slice(),
                cyc_insts[m].as_slice(),
                0x4000_0000u64 + (m as u64) * 0x40,
                0x40u16,
                4u16,
            )
        })
        .collect();
    let mut cyc_hw = encode_test_region_v2(FLAG_RO_SEALED | FLAG_HAS_MEM | FLAG_HW_MMU, &cyc_members);
    cyc_hw[12..16].copy_from_slice(&0x100u32.to_le_bytes());
    let mut pool_cyc = TailLinkPool::new();
    let (f_cyc, _) = build_clif_region_v2_with_opts(
        &cyc_hw,
        0,
        CallConv::Tail,
        BuildOpts {
            full_hw_perm: true,
            va_limit_is_4gib: true,
            ..BuildOpts::default()
        },
        Some(&mut pool_cyc),
    )
    .expect("build 16m cyclic HwMmu");
    let cyc_blks = f_cyc.layout.blocks().count();
    let cyc_insts_n: usize = f_cyc
        .layout
        .blocks()
        .map(|b| f_cyc.layout.block_insts(b).count())
        .sum();
    let cyc_params: usize = f_cyc
        .layout
        .blocks()
        .map(|b| f_cyc.dfg.block_params(b).len())
        .sum();
    assert!(
        cyc_blks <= 190 && cyc_insts_n <= 1850 && cyc_params <= 300,
        "16-member cyclic HwMmu LoopPage CLIF should be compact (got blocks={cyc_blks}, insts={cyc_insts_n}, params={cyc_params})"
    );
}

#[test]
fn wave8_zero_alloc_wire_scratch_decode_roundtrip_and_reuse() {
    let v1_imms = [42u64, 0x4000_0020u64];
    let v1_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let v1_bytes = encode_test_wire(&v1_insts, &v1_imms, 0x4000_0000, 0x20, 2, FLAG_RO_SEALED);

    // Build a 16-member region and a 4-member region to test growing/shrinking member recycling.
    let mut big_imms = Vec::new();
    let mut big_insts = Vec::new();
    for m in 0..16usize {
        let next_pc = 0x4000_0000u64 + ((m as u64 + 1) * 0x20);
        big_imms.push(vec![(m as u64) + 1, next_pc]);
        big_insts.push(vec![
            wi(IrOp::GetX, IrTy::I64, (m % 8) as u8, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, (m % 8) as u8, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ]);
    }
    let big_members: Vec<(&[u64], &[WireInst], u64, u16, u16)> = (0..16)
        .map(|m| {
            (
                big_imms[m].as_slice(),
                big_insts[m].as_slice(),
                0x4000_0000u64 + (m as u64) * 0x20,
                0x20u16,
                2u16,
            )
        })
        .collect();
    let v2_big = encode_test_region_v2(FLAG_RO_SEALED, &big_members);
    let v2_small = encode_test_region_v2(FLAG_RO_SEALED, &big_members[..4]);

    let ref_v1 = decode_and_verify(&v1_bytes).expect("ref v1");
    let ref_v2_big = decode_and_verify_v2(&v2_big).expect("ref v2 big");
    let ref_v2_small = decode_and_verify_v2(&v2_small).expect("ref v2 small");

    let mut scratch = WireScratch::default();
    // Warm up with 16-member region, then shrink to 4-member, then error, then grow back to 16-member!
    for round in 0..4 {
        let got_v1 = decode_and_verify_into(&v1_bytes, &mut scratch).expect("v1 into");
        assert_eq!(*got_v1, ref_v1, "v1 round {round}");

        let got_big = decode_and_verify_v2_into(&v2_big, &mut scratch).expect("v2 big into");
        assert_eq!(*got_big, ref_v2_big, "v2 big round {round}");

        let got_small = decode_and_verify_v2_into(&v2_small, &mut scratch).expect("v2 small into");
        assert_eq!(*got_small, ref_v2_small, "v2 small round {round}");
        assert!(
            scratch.spare_members.len() >= 12,
            "shrinking from 16 to 4 members must recycle 12 spare members"
        );

        // Truncated error must not lose recycled spare_members!
        assert!(decode_and_verify_v2_into(&v2_big[..v2_big.len() - 4], &mut scratch).is_err());

        let got_big_again =
            decode_and_verify_v2_into(&v2_big, &mut scratch).expect("v2 big after err");
        assert_eq!(*got_big_again, ref_v2_big, "v2 big after err round {round}");
    }
}
