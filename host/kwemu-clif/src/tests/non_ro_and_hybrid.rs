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
    // Neither `entry` nor `loop_head` loads `cur_ptr` (`CTX_CUR_PTR_OFF`)!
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
    let ctx_param = clif_b.dfg.block_params(entry_blk)[0];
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

    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        opt_level: "speed",
        v1_tail_links: true,
        ..NativeJitTuning::default()
    })
    .expect("init compiler");
    let blk_a = compiler.compile_kwir(&ra_bytes).expect("compile A");
    let blk_b = compiler.compile_kwir(&b_bytes).expect("compile B");
    let blk_c = compiler.compile_kwir(&rc_bytes).expect("compile C");
    assert!(blk_b.ro_sealed && blk_b.is_self_loop && !blk_b.is_region);
    // `v1 self_loop`s are intentionally excluded from `v1_tail_links` to avoid
    // inner-loop register spills on tight kernels (DGEMM / SHA-256).
    assert_eq!(blk_b.link_end - blk_b.link_start, 0);

    // Prelink A -> B (v2 -> v1 self_loop!).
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
    let _ = blk_c;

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

    // 1. `v2 A -> v1 self_loop B (3 iters + 4th iter SideExit)`:
    //    B has no outgoing TailLinks (self_loop excluded), so SideExit returns
    //    `CODE_SIDE + 1` with `*cur_ptr = -1`, deferred `X1 += 1000`, and `PC = 0x4000_2000`!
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
    // Budget: 100 - 6 (enter B) - 6*3 (3 back-edges) = 76; host applies SideExit k=1 refund.
    assert_eq!(r1, (76 << 8) | (CODE_SIDE + 1));
    assert_eq!(regs[0], 4);
    assert_eq!(regs[1], 1075);
    assert_eq!(regs[2], 7);
    assert_eq!(regs[5], 777);
    assert_eq!(regs[29], 0x2000 + 32);
    assert_eq!(regs[31], 0x8000 + 16);
    assert_eq!(regs[32], 0x4000_2000);
    assert_eq!(cur_slot_val, 0x8002);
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

    // 3. `v2 A -> v1 B -> normal TermCond fallthrough (0x4000_1020)`:
    //    MUST set `*cur_ptr = -1` and `ctx.pending_link == null`!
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
    assert!(ctx.pending_link.is_null());
    assert_eq!(regs[0], 3);
    assert_eq!(regs[1], 15 + 4 + 5);
    assert_eq!(regs[2], 0);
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
    let mut recomp_mismatch = SpeedRecompiler::new(NativeJitTuning::default()).expect("recomp off");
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
    let mut cold_sw_loads = 0usize;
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
        if is_sw_ctx_load {
            assert!(
                in_cold,
                "SW D-TLB metadata load MUST stay strictly inside cold blocks, found in hot block: {t}\n{ir_text}"
            );
            cold_sw_loads += 1;
        }
    }
    assert!(
        cold_sw_loads >= 6,
        "expected cold SW D-TLB loads for both load and store:\n{ir_text}"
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
    let mut cold_sw_loads = 0usize;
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
        if is_sw_ctx_load {
            assert!(
                in_cold,
                "SwDtlb fallback load MUST stay strictly inside cold blocks: {t}\n{ir_text}"
            );
            cold_sw_loads += 1;
        }
    }
    assert_eq!(cold_hw_loads, 3, "expected 3 cold HW MMU loads in probe_blk:\n{ir_text}");
    assert!(
        cold_sw_loads >= 6,
        "expected cold SW D-TLB loads for both ivPlan sites:\n{ir_text}"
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
