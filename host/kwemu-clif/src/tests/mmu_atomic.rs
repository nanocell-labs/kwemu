// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs

use super::*;
use crate::abi::*;
use crate::arena::*;
use crate::builder::*;
use crate::wire::*;
use cranelift_codegen::isa::CallConv;

#[test]
fn executes_hw_perm_checked_mem_load_store_and_handback() {
    // op 0: X1 = *(u64*)X0; op 1: *(u64*)(X0 + 8) = X1 + 1; goto 0x5000
    let imms = [8u64, 1u64, 0x5000u64];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: va = X0
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),   // 1: 8B load at op 0
        wi(IrOp::SetX, IrTy::Void, 1, 1, NO_VAL, NO_VAL, 0),     // 2: X1 = loaded
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 3: 8
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),          // 4: va + 8
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),  // 5: 1
        wi(IrOp::Add64, IrTy::I64, 0, 1, 5, NO_VAL, 0),          // 6: loaded + 1
        wi(IrOp::MemStore, IrTy::Void, 1, 4, 6, NO_VAL, 3),      // 7: 8B store at op 1
        wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 2), // 8: goto 0x5000
    ];
    let bytes = encode_test_wire(&insts, &imms, 0x4000, 0, 3, FLAG_HAS_MEM | FLAG_HW_MMU);
    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile native mem");

    let mut gva = vec![0u8; 8192];
    gva[0x100..0x108].copy_from_slice(&0xdead_beef_cafe_0000u64.to_le_bytes());
    let mut hw_perm = [0u8; 4];
    hw_perm[0] = 0x03; // page 0: R | W
    hw_perm[1] = 0x01; // page 1: R only (store must hand back!)

    // Case 1: RW page 0 -> succeeds!
    let mut regs = [0u64; 40];
    regs[0] = 0x100;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    assert_eq!(regs[1], 0xdead_beef_cafe_0000);
    assert_eq!(
        u64::from_le_bytes(gva[0x108..0x110].try_into().unwrap()),
        0xdead_beef_cafe_0001
    );

    // Case 2: RO page 1 -> same-base R+W span coalescing hoists the combined
    // R|W guard to op 0, handing back cleanly at op 0 before modifying X1!
    gva[0x1000..0x1008].copy_from_slice(&1234u64.to_le_bytes());
    regs[0] = 0x1000;
    regs[1] = 0;
    let mut ctx2 = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        ..Default::default()
    };
    let ret2 = unsafe { compiler.call_block(blk.func, &mut ctx2, 50) };
    assert_eq!(ret2, (50 << 8) | 0); // coalesced R|W hand-back at op 0
    assert_eq!(regs[1], 0);

    // Case 3: Page straddle (0xffc for 8B) -> hands back cleanly at op 0!
    regs[0] = 0xffc;
    let mut ctx3 = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        ..Default::default()
    };
    let ret3 = unsafe { compiler.call_block(blk.func, &mut ctx3, 50) };
    assert_eq!(ret3, (50 << 8) | 0); // hand-back at op 0 (MemLoad)
}


#[test]
fn coalesces_same_base_hw_perm_guards_and_shares_member_hb_blk() {
    // 3 consecutive accesses off [X0]:
    //   op 0: X1 = *(u64*)[X0, #0]
    //   op 1: X2 = *(u64*)[X0, #8]
    //   op 2: *(u64*)[X0, #16] = X1 + X2
    //   goto 0x5000
    let imms = [8u64, 16u64, 0x5000u64];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: X0
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),   // 1: [X0, #0] (op 0)
        wi(IrOp::SetX, IrTy::Void, 1, 1, NO_VAL, NO_VAL, 0),     // 2: X1 = loaded0
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 3: 8
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),          // 4: X0 + 8
        wi(IrOp::MemLoad, IrTy::I64, 1, 4, NO_VAL, NO_VAL, 3),   // 5: [X0, #8] (op 1)
        wi(IrOp::SetX, IrTy::Void, 2, 5, NO_VAL, NO_VAL, 0),     // 6: X2 = loaded1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),  // 7: 16
        wi(IrOp::Add64, IrTy::I64, 0, 0, 7, NO_VAL, 0),          // 8: X0 + 16
        wi(IrOp::Add64, IrTy::I64, 0, 1, 5, NO_VAL, 0),          // 9: X1 + X2
        wi(IrOp::MemStore, IrTy::Void, 2, 8, 9, NO_VAL, 3),      // 10: [X0, #16] (op 2)
        wi(IrOp::TermGoto, IrTy::Void, 3, NO_VAL, NO_VAL, NO_VAL, 2),
    ];
    let bytes = encode_test_wire(&insts, &imms, 0x4000, 0, 4, FLAG_HAS_MEM | FLAG_HW_MMU);

    // Verify CLIF emits EXACTLY 1 `hw_perm` guard (`uload8` from `perm_ptr + vpn`)
    // and only 1 shared cold `hb_blk` return (2 total `return_` instructions: normal + hb).
    let (func, _hdr) =
        build_clif_function(&bytes, 0, CallConv::SystemV).expect("build clif");
    let mut uload8_count = 0usize;
    let mut return_count = 0usize;
    for blk in func.layout.blocks() {
        for inst in func.layout.block_insts(blk) {
            let op = func.dfg.insts[inst].opcode();
            if op == cranelift_codegen::ir::Opcode::Uload8 {
                uload8_count += 1;
            }
            if op == cranelift_codegen::ir::Opcode::Return {
                return_count += 1;
            }
        }
    }
    assert_eq!(
        uload8_count, 1,
        "3 same-base accesses must coalesce into 1 hw_perm guard"
    );
    assert_eq!(
        return_count, 2,
        "must have 1 normal return + 1 shared member_hb_blk return"
    );

    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile coalesced");

    let mut gva = vec![0u8; 8192];
    let mut hw_perm = [0u8; 4];
    hw_perm[0] = 0x03; // page 0: R | W
    hw_perm[1] = 0x01; // page 1: R only

    // Case 1: RW page 0 -> all 3 accesses succeed cleanly.
    gva[0x100..0x108].copy_from_slice(&1000u64.to_le_bytes());
    gva[0x108..0x110].copy_from_slice(&234u64.to_le_bytes());
    let mut regs = [0u64; 40];
    regs[0] = 0x100;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    assert_eq!(regs[1], 1000);
    assert_eq!(regs[2], 234);
    assert_eq!(
        u64::from_le_bytes(gva[0x110..0x118].try_into().unwrap()),
        1234
    );

    // Case 2: RO page 1 -> combined R|W guard `(perm_byte & 3) == 3` fails -> hands back at op 0!
    gva[0x1000..0x1008].copy_from_slice(&77u64.to_le_bytes());
    gva[0x1008..0x1010].copy_from_slice(&88u64.to_le_bytes());
    regs[0] = 0x1000;
    regs[1] = 0;
    regs[2] = 0;
    let mut ctx_ro = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        ..Default::default()
    };
    let ret_ro = unsafe { compiler.call_block(blk.func, &mut ctx_ro, 50) };
    assert_eq!(ret_ro, (50 << 8) | 0);
    assert_eq!(regs[1], 0);
    assert_eq!(regs[2], 0);

    // Case 3: Page straddle at 0xff0 (span is 24B: [0xff0, 0x1008)) -> hands back at op 0!
    gva[0xff0..0xff8].copy_from_slice(&11u64.to_le_bytes());
    gva[0xff8..0x1000].copy_from_slice(&22u64.to_le_bytes());
    regs[0] = 0xff0;
    regs[1] = 0;
    regs[2] = 0;
    let mut ctx_straddle = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        ..Default::default()
    };
    let ret_straddle = unsafe { compiler.call_block(blk.func, &mut ctx_straddle, 50) };
    assert_eq!(ret_straddle, (50 << 8) | 0);
    assert_eq!(regs[1], 0);
    assert_eq!(regs[2], 0);

    // Case 4: Exact end of page 0 at 0xfe8 ([0xfe8, 0x1000), 24B fits on page 0) -> succeeds!
    gva[0xfe8..0xff0].copy_from_slice(&300u64.to_le_bytes());
    gva[0xff0..0xff8].copy_from_slice(&400u64.to_le_bytes());
    regs[0] = 0xfe8;
    let mut ctx_edge = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        ..Default::default()
    };
    let ret_edge = unsafe { compiler.call_block(blk.func, &mut ctx_edge, 50) };
    assert_eq!(ret_edge, (50 << 8) | CODE_DONE);
    assert_eq!(
        u64::from_le_bytes(gva[0xff8..0x1000].try_into().unwrap()),
        700
    );

    // Part B: Shared `member_hb_blk` with TWO distinct bases (`X0` load op 0,
    // `X2` store op 1 with live flags) in a `self_loop` (promoted `X1` changes
    // between op 0 and op 1!). Verifies exact per-site register flush & flag pack.
    let imms_b = [10u64, 0x4000_0020u64];
    let mut term_b = wi(IrOp::TermCond, IrTy::Void, 2, 8, NO_VAL, NO_VAL, 1);
    term_b.fl = FL_SUB;
    let insts_b = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: X0
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),   // 1: [X0] (op 0, no flags)
        wi(IrOp::SetX, IrTy::Void, 1, 1, NO_VAL, NO_VAL, 0),     // 2: X1 = loaded
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 3: 10
        wi(IrOp::FlagsSub, IrTy::Flags, 0, 1, 3, NO_VAL, 0),     // 4: CMP X1, #10
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0), // 5: X2
        wi(IrOp::MemStore, IrTy::Void, 1, 5, 1, 4, 3),           // 6: [X2] = X1 (op 1, live_flags=4)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 7: 10
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Eq as u8, 1, 7, NO_VAL, 0), // 8: X1 == 10
        term_b,
    ];
    let bytes_b = encode_test_wire_full(
        &insts_b,
        &imms_b,
        0x4000_0000,
        0x20,
        0x30,
        0,
        3,
        FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let (func_b, _) =
        build_clif_function(&bytes_b, 1, CallConv::SystemV).expect("build clif b");
    let mut uload8_b = 0usize;
    let mut ret_b = 0usize;
    for blk_id in func_b.layout.blocks() {
        for inst in func_b.layout.block_insts(blk_id) {
            let op = func_b.dfg.insts[inst].opcode();
            if op == cranelift_codegen::ir::Opcode::Uload8 {
                uload8_b += 1;
            }
            if op == cranelift_codegen::ir::Opcode::Return {
                ret_b += 1;
            }
        }
    }
    assert_eq!(uload8_b, 2, "distinct bases must keep 2 hw_perm guards");
    // 4 returns total: prologue IRQ stop + back-edge budget stop + normal loop exit + 1 SHARED member_hb_blk.
    assert_eq!(ret_b, 4, "both guards must share 1 member_hb_blk");

    let blk_b = compiler.compile_kwir(&bytes_b).expect("compile shared hb");
    let mut regs_b = [0u64; 40];
    let irq_b = std::sync::atomic::AtomicU32::new(0);
    // X0 on page 0 (RW) reads 10; X2 on page 1 (RO) fails store at op 1!
    gva[0x200..0x208].copy_from_slice(&10u64.to_le_bytes());
    regs_b[0] = 0x200;
    regs_b[1] = 999; // initial promoted X1
    regs_b[2] = 0x1000; // RO page 1
    regs_b[33] = 0;
    let mut ctx_b = NativeCtx {
        x_ptr: regs_b.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        irqp_ptr: irq_b.as_ptr() as *const u8,
        ..Default::default()
    };
    let r_op1 = unsafe { compiler.call_block(blk_b.func, &mut ctx_b, 40) };
    assert_eq!(r_op1, (40 << 8) | 1); // hand-back at op 1
    assert_eq!(regs_b[1], 10); // updated promoted X1 flushed!
    assert_eq!(regs_b[33] as u32, 0x6000_0000); // Z|C set by CMP 10, 10!

    // X0 unmapped -> hands back at op 0 with initial promoted X1 = 555!
    regs_b[0] = 0x3000; // out of hw_va_limit
    regs_b[1] = 555;
    regs_b[33] = 0;
    let r_op0 = unsafe { compiler.call_block(blk_b.func, &mut ctx_b, 40) };
    assert_eq!(r_op0, (40 << 8) | 0);
    assert_eq!(regs_b[1], 555); // initial promoted X1 preserved!

    // Part C: `MEM_PAIR_LO`/`MEM_PAIR_HI` + `Sub64` descending offset coalescing:
    //   op 0: LDP X1, X2, [X0, #0]  (check_size = 16 -> [0, 16))
    //   op 1: STR X1, [X0, #-8]     (Sub64(X0, 8), check_size = 8 -> [-8, 0))
    // Combined span: [-8, 16) = 24B starting at X0 - 8, R|W!
    let imms_c = [8u64, 0x5000u64];
    let insts_c = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: X0
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3 | MEM_PAIR_LO), // 1: [X0, #0] lo
        wi(IrOp::MemLoad, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3 | MEM_PAIR_HI), // 2: [X0, #8] hi
        wi(IrOp::SetX, IrTy::Void, 1, 1, NO_VAL, NO_VAL, 0),     // 3: X1
        wi(IrOp::SetX, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),     // 4: X2
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 5: 8
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 5, NO_VAL, 0),          // 6: X0 - 8
        wi(IrOp::MemStore, IrTy::Void, 1, 6, 1, NO_VAL, 3),      // 7: [X0, #-8] = X1
        wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let bytes_c = encode_test_wire(&insts_c, &imms_c, 0x4000, 0, 3, FLAG_HAS_MEM | FLAG_HW_MMU);
    let (func_c, _) =
        build_clif_function(&bytes_c, 2, CallConv::SystemV).expect("build clif c");
    let uload8_c: usize = func_c
        .layout
        .blocks()
        .flat_map(|b| func_c.layout.block_insts(b))
        .filter(|&inst| func_c.dfg.insts[inst].opcode() == cranelift_codegen::ir::Opcode::Uload8)
        .count();
    assert_eq!(uload8_c, 1, "LDP + Sub64 STR must coalesce into 1 hw_perm guard");

    let blk_c = compiler.compile_kwir(&bytes_c).expect("compile pair+sub");
    let mut regs_c = [0u64; 40];
    gva[0x300..0x308].copy_from_slice(&0x1111u64.to_le_bytes());
    gva[0x308..0x310].copy_from_slice(&0x2222u64.to_le_bytes());
    regs_c[0] = 0x300;
    let mut ctx_c = NativeCtx {
        x_ptr: regs_c.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        ..Default::default()
    };
    let r_c_ok = unsafe { compiler.call_block(blk_c.func, &mut ctx_c, 20) };
    assert_eq!(r_c_ok, (20 << 8) | CODE_DONE);
    assert_eq!(regs_c[1], 0x1111);
    assert_eq!(regs_c[2], 0x2222);
    assert_eq!(
        u64::from_le_bytes(gva[0x2f8..0x300].try_into().unwrap()),
        0x1111
    );

    // X0 = 0x1000 -> va_min = 0xff8 (page 0), span = 24B straddles page 0 -> page 1!
    regs_c[0] = 0x1000;
    regs_c[1] = 0;
    let r_c_straddle = unsafe { compiler.call_block(blk_c.func, &mut ctx_c, 20) };
    assert_eq!(r_c_straddle, (20 << 8) | 0);
    assert_eq!(regs_c[1], 0);
}


#[test]
fn full_hw_perm_allows_mapped_straddle_and_traps_unmapped_or_ro() {
    // op 0: X1 = *(u64*)[X0] ; *(u64*)[X0] = X1 + 1 ; goto 0x5000
    let imms = [1u64, 0x5000u64];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 1, 2, NO_VAL, 0),
        wi(IrOp::MemStore, IrTy::Void, 1, 0, 3, NO_VAL, 3),
        wi(IrOp::SetX, IrTy::Void, 1, 3, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let bytes = encode_test_wire(&insts, &imms, 0x4000, 0, 3, FLAG_HAS_MEM | FLAG_HW_MMU);
    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        full_hw_perm: true,
        ..NativeJitTuning::default()
    })
    .expect("init full_hw_perm compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile full_hw_perm");

    let mut gva = vec![0u8; 16384];
    let mut hw_perm = vec![0u8; (1 << 20) + 2];
    hw_perm[0] = 0x03; // page 0 RW
    hw_perm[1] = 0x03; // page 1 RW
    hw_perm[2] = 0x01; // page 2 RO

    // Case 1: Straddle page 0 -> page 1 (0xffc..0x1004, BOTH RW) -> succeeds with 0 hand-backs!
    gva[0xffc..0x1004].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    let mut regs = [0u64; 40];
    regs[0] = 0xffc;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    assert_eq!(regs[1], 0x1122_3344_5566_7789);
    assert_eq!(
        u64::from_le_bytes(gva[0xffc..0x1004].try_into().unwrap()),
        0x1122_3344_5566_7789
    );

    // Case 2: Straddle page 1 (RW) -> page 2 (RO) at 0x1ffc -> hands back at op 0!
    regs[0] = 0x1ffc;
    regs[1] = 0;
    let ret_ro = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(ret_ro, (50 << 8) | 0);
    assert_eq!(regs[1], 0);

    // Case 3: OOB >= hw_va_limit -> hands back at op 0!
    regs[0] = 0x4000;
    let ret_oob = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(ret_oob, (50 << 8) | 0);
    assert_eq!(regs[0], 0x4000);
}

#[test]
fn self_loop_page_window_and_v2_sp_cache_preserve_exact_faults() {
    // Part A: `self_loop` reading u8 bytes across page 0 (RW) -> page 1 (RW) -> page 2 (unmapped).
    // Verify loop crosses page 0 -> page 1 cleanly via cold refill and hands back at exact byte 0x2000!
    let imms = [1u64, 0u64, 0x4000_0040u64];
    let mut term = wi(IrOp::TermCond, IrTy::Void, 0, 13, NO_VAL, NO_VAL, 2);
    term.fl = FL_SUB;
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 0: ptr X0
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 0),    // 1: 1B load at op 0
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),  // 2: sum X1
        wi(IrOp::Add64, IrTy::I64, 0, 2, 1, NO_VAL, 0),           // 3: sum + byte
        wi(IrOp::SetX, IrTy::Void, 1, 3, NO_VAL, NO_VAL, 0),      // 4: X1 = sum
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),   // 5: 1
        wi(IrOp::Add64, IrTy::I64, 0, 0, 5, NO_VAL, 0),           // 6: ptr + 1
        wi(IrOp::SetX, IrTy::Void, 0, 6, NO_VAL, NO_VAL, 0),      // 7: X0 = ptr + 1
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),  // 8: cnt X2
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),   // 9: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 8, 9, NO_VAL, 0),           // 10: cnt - 1
        wi(IrOp::SetX, IrTy::Void, 2, 10, NO_VAL, NO_VAL, 0),     // 11: X2 = cnt - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),   // 12: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 10, 12, NO_VAL, 0),
        term,
    ];
    let bytes = encode_test_wire_full(
        &insts,
        &imms,
        0x4000_0000,
        0x40,
        0x54,
        0,
        5,
        FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        full_hw_perm: true,
        ..NativeJitTuning::default()
    })
    .expect("init compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile self-loop");

    let mut gva = vec![0u8; 16384];
    for b in &mut gva[0xfe0..0x2000] {
        *b = 3;
    }
    let mut hw_perm = vec![0u8; (1 << 20) + 2];
    hw_perm[0] = 0x03;
    hw_perm[1] = 0x03;
    hw_perm[2] = 0x00; // unmapped!

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    regs[0] = 0xfe0; // 32 bytes in page 0 + 4096 bytes in page 1 = 4128 valid bytes
    regs[1] = 0;
    regs[2] = 5000;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        irqp_ptr: irq.as_ptr() as *const u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 100_000) };
    // Exactly 4128 iterations succeed (4128 * 5 = 20640 jl consumed), iter 4129 at 0x2000 hands back op 0!
    assert_eq!(ret, ((100_000 - 4128 * 5) << 8) | 0);
    assert_eq!(regs[0], 0x2000);
    assert_eq!(regs[1], 4128 * 3);
    assert_eq!(regs[2], 5000 - 4128);
}


#[test]
fn iv_plan_two_stream_memcpy_and_non_pow2_stride_exact_faults() {
    // 2-stream memcpy loop:
    //   v = *(u64*)[X10]; X10 += 8; *(u64*)[X9] = v; X9 += 8; X8 -= 1; while X8 != 0
    // Tests `ivPlan` with 2 independent constant-stride (+8, +8) streams starting at
    // DIFFERENT page offsets (`src` at 0xfd0 -> 6 iters to page 1; `dst` at 0xff0 -> 2 iters to page 2)!
    let imms = [8u64, 1u64, 0u64, 0x4000_0040u64];
    let mut term = wi(IrOp::TermCond, IrTy::Void, 0, 11, NO_VAL, NO_VAL, 3);
    term.fl = FL_SUB;
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 10, NO_VAL, NO_VAL, NO_VAL, 0), // 0: src
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),    // 1: *(u64*)src
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),   // 2: 8
        wi(IrOp::Add64, IrTy::I64, 0, 0, 2, NO_VAL, 0),           // 3: src + 8
        wi(IrOp::SetX, IrTy::Void, 10, 3, NO_VAL, NO_VAL, 0),     // 4: X10 = src + 8
        wi(IrOp::GetX, IrTy::I64, 9, NO_VAL, NO_VAL, NO_VAL, 0),  // 5: dst
        wi(IrOp::MemStore, IrTy::Void, 2, 5, 1, NO_VAL, 3),       // 6: *(u64*)dst = v
        wi(IrOp::Add64, IrTy::I64, 0, 5, 2, NO_VAL, 0),           // 7: dst + 8
        wi(IrOp::SetX, IrTy::Void, 9, 7, NO_VAL, NO_VAL, 0),      // 8: X9 = dst + 8
        wi(IrOp::GetX, IrTy::I64, 8, NO_VAL, NO_VAL, NO_VAL, 0),  // 9: cnt
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),   // 10: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 9, 10, NO_VAL, 0),          // 11: cnt - 1
        wi(IrOp::SetX, IrTy::Void, 8, 11, NO_VAL, NO_VAL, 0),     // 12: X8 = cnt - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),   // 13: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 11, 13, NO_VAL, 0), // 14: cnt-1 != 0
        {
            let mut t = wi(IrOp::TermCond, IrTy::Void, 0, 14, NO_VAL, NO_VAL, 3);
            t.fl = FL_SUB;
            t
        },
    ];
    let _ = term;
    let bytes = encode_test_wire_full(
        &insts,
        &imms,
        0x4000_0000,
        0x40,
        0x54,
        0,
        4,
        FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        full_hw_perm: true,
        ..NativeJitTuning::default()
    })
    .expect("init compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile ivPlan memcpy");

    let mut gva = vec![0u8; 20480];
    for k in 0..10u64 {
        let off = 0xfd0 + (k as usize) * 8;
        gva[off..off + 8].copy_from_slice(&(0x100 + k).to_le_bytes());
    }
    let mut hw_perm = vec![0u8; (1 << 20) + 2];
    hw_perm[0] = 0x03; // src page 0: RW
    hw_perm[1] = 0x03; // src page 1 & dst page 1: RW
    hw_perm[2] = 0x01; // dst page 2: RO (must fault on exact iter 3 when dst hits 0x2000!)

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    regs[10] = 0xfd0; // src: 6 qwords before page 1
    regs[9] = 0x1ff0; // dst: 2 qwords before RO page 2!
    regs[8] = 10;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        irqp_ptr: irq.as_ptr() as *const u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
    // Iter 1 (dst=0x1ff0) & Iter 2 (dst=0x1ff8) succeed (2 * 4 = 8 jl);
    // Iter 3 (dst=0x2000 on RO page 2) triggers ivPlan probe hand-back at op 0!
    assert_eq!(ret, ((1000 - 8) << 8) | 0);
    assert_eq!(regs[10], 0xfe0);
    assert_eq!(regs[9], 0x2000);
    assert_eq!(regs[8], 8);
    assert_eq!(u64::from_le_bytes(gva[0x1ff0..0x1ff8].try_into().unwrap()), 0x100);
    assert_eq!(u64::from_le_bytes(gva[0x1ff8..0x2000].try_into().unwrap()), 0x101);
    assert_eq!(u64::from_le_bytes(gva[0x2000..0x2008].try_into().unwrap()), 0);
}


#[test]
fn atomic_load_and_store_emit_smp_fences_and_execute_with_alignment_guards() {
    // Build KWIR v1 with AtomicStore (8B) followed by AtomicLoad (8B).
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: va (X0)
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0), // 1: val (X1)
        wi(IrOp::AtomicStore, IrTy::Void, 0, 0, 1, NO_VAL, 3),   // 2: STLR X1, [X0] (8B)
        wi(IrOp::AtomicLoad, IrTy::I64, 1, 0, NO_VAL, NO_VAL, 3), // 3: LDAR X2, [X0] (8B)
        wi(IrOp::SetX, IrTy::Void, 2, 3, NO_VAL, NO_VAL, 0),     // 4: X2 = loaded
    ];

    // 1. Default SMP mode (FLAG_UP NOT set): must emit 2 fences for AtomicStore
    //    (release before + RCsc StoreLoad after) + 1 fence for AtomicLoad (acquire after) = 3 fences.
    let smp_flags = FLAG_HAS_MEM | FLAG_HW_MMU;
    let smp_wire = encode_test_wire(&insts, &[], 0x4000_0000, 8, 2, smp_flags);
    let (smp_func, _) = build_clif_function_with_opts(
        &smp_wire,
        0,
        CallConv::Tail,
        BuildOpts {
            full_hw_perm: true,
            va_limit_is_4gib: false,
            ..BuildOpts::default()
        },
        None,
    )
    .expect("build SMP atomic CLIF");
    let smp_ir = smp_func.display().to_string();
    let smp_fence_count = smp_ir.lines().filter(|l| l.trim() == "fence").count();
    assert_eq!(
        smp_fence_count, 3,
        "SMP AtomicStore + AtomicLoad must emit 3 `fence` barriers (got {smp_fence_count}):\n{smp_ir}"
    );
    // Verify ordering in hot IR blocks around guest memory ops:
    // block1: fence -> store.i64 notrap aligned -> fence
    // block5: load.i64 notrap aligned -> fence
    // Exclude trusted ctx (`v0`) / x_ptr (`v6`) loads & cold fallback blocks.
    let mut seq = Vec::new();
    let mut in_cold = false;
    for line in smp_ir.lines() {
        let t = line.trim();
        if t.starts_with("block") && t.ends_with(':') {
            in_cold = t.contains(" cold:");
            continue;
        }
        if in_cold {
            continue;
        }
        if t == "fence" {
            seq.push("fence");
        } else if t.starts_with("store.i64 notrap aligned ")
            && !t.ends_with(", v6")
            && !t.contains(", v6+")
        {
            seq.push("atomic_store");
        } else if t.contains("= load.i64 notrap aligned ") && !t.ends_with(" v0") && !t.contains(" v0+") {
            seq.push("atomic_load");
        }
    }
    assert_eq!(
        seq,
        vec!["fence", "atomic_store", "fence", "atomic_load", "fence"],
        "expected release+RCsc store and acquire load barrier sequence, got {seq:?}\n{smp_ir}"
    );

    // 2. Explicit UP mode (FLAG_UP set): fences may be elided.
    let up_wire = encode_test_wire(&insts, &[], 0x4000_0000, 8, 2, smp_flags | FLAG_UP);
    let (up_func, _) = build_clif_function_with_opts(
        &up_wire,
        1,
        CallConv::Tail,
        BuildOpts {
            full_hw_perm: true,
            va_limit_is_4gib: false,
            ..BuildOpts::default()
        },
        None,
    )
    .expect("build UP atomic CLIF");
    let up_ir = up_func.display().to_string();
    let up_fence_count = up_ir.lines().filter(|l| l.trim() == "fence").count();
    assert_eq!(
        up_fence_count, 0,
        "UP mode should elide fences (got {up_fence_count})"
    );

    // 3. End-to-end execution across SMP (both full_hw_perm=true and false),
    //    verifying value round-trip + misaligned / page-straddling / OOB / RO hand-backs.
    for full_hw_perm in [false, true] {
        let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
            opt_level: "speed",
            full_hw_perm,
            ..NativeJitTuning::default()
        })
        .expect("init compiler");
        let blk = compiler.compile_kwir(&smp_wire).expect("compile SMP atomic");

        let mut gva = vec![0u8; 8192];
        let mut hw_perm = vec![0u8; (1 << 20) + 2];
        hw_perm[0] = 0x03; // page 0: RW
        hw_perm[1] = 0x01; // page 1: RO (AtomicStore must hand back!)

        // Aligned RW address succeeds.
        let mut regs = [0u64; 40];
        regs[0] = 0x100;
        regs[1] = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut ctx = NativeCtx {
            x_ptr: regs.as_mut_ptr() as *mut u8,
            guest_va_ptr: gva.as_mut_ptr(),
            hw_perm_ptr: hw_perm.as_ptr(),
            hw_va_limit: gva.len() as u64,
            ..Default::default()
        };
        let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
        assert_eq!(ret, (50 << 8) | CODE_DONE);
        assert_eq!(regs[2], 0xDEAD_BEEF_CAFE_BABEu64);
        assert_eq!(
            u64::from_le_bytes(gva[0x100..0x108].try_into().unwrap()),
            0xDEAD_BEEF_CAFE_BABEu64
        );

        // Misaligned 8B address (0x104) hands back at op 0 without modifying guest RAM.
        regs[0] = 0x104;
        regs[1] = 0x1111_2222_3333_4444u64;
        regs[2] = 0;
        ctx.x_ptr = regs.as_mut_ptr() as *mut u8;
        let ret_mis = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
        assert_eq!(ret_mis, (50 << 8) | 0, "misaligned 8B atomic must hand back at op 0");
        assert_eq!(u64::from_le_bytes(gva[0x104..0x10c].try_into().unwrap()), 0xDEAD_BEEF);

        // Page-straddling 8B address (0xffc) hands back at op 0.
        regs[0] = 0xffc;
        let ret_straddle = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
        assert_eq!(
            ret_straddle,
            (50 << 8) | 0,
            "page-straddling 8B atomic must hand back at op 0"
        );

        // RO page (page 1, 0x1000) hands back at op 0 on AtomicStore.
        regs[0] = 0x1000;
        let ret_ro = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
        assert_eq!(ret_ro, (50 << 8) | 0, "RO page AtomicStore must hand back at op 0");
        assert_eq!(u64::from_le_bytes(gva[0x1000..0x1008].try_into().unwrap()), 0);

        // Non-8B-aligned va_limit boundary (va=0x100, va_limit=0x104) must hand back safely.
        regs[0] = 0x100;
        ctx.x_ptr = regs.as_mut_ptr() as *mut u8;
        ctx.hw_va_limit = 0x104;
        let ret_lim = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
        assert_eq!(ret_lim, (50 << 8) | 0, "va + size > va_limit must hand back at op 0");
        assert_eq!(regs[0], 0x100);
    }
}

#[test]
fn sw_dtlb_ctx_offsets_match_abi() {
    assert_eq!(std::mem::offset_of!(NativeCtx, mem0_ptr), 96);
    assert_eq!(std::mem::offset_of!(NativeCtx, mem0_safe_limit), 104);
    assert_eq!(std::mem::offset_of!(NativeCtx, tlb_r_ptr), 112);
    assert_eq!(std::mem::offset_of!(NativeCtx, tlb_w_ptr), 120);
    assert_eq!(std::mem::offset_of!(NativeCtx, cur_fn), 128);
    assert_eq!(std::mem::offset_of!(NativeCtx, ras_top), 136);
    assert_eq!(std::mem::offset_of!(NativeCtx, ras_depth), 140);
    assert_eq!(std::mem::offset_of!(NativeCtx, ras), 144);
    assert_eq!(
        std::mem::offset_of!(NativeCtx, native_xfer_ptr),
        CTX_NATIVE_XFER_PTR_OFF as usize
    );
    assert_eq!(CTX_NATIVE_XFER_PTR_OFF, 328);
    assert_eq!(std::mem::size_of::<TailLink>(), 32);
}

#[test]
fn sw_dtlb_load_store_mem64_and_mem32_wrap_and_handbacks() {
    // Block:
    //   op 0: MemStore 64-bit [x0] <- x1
    //   op 1: MemLoad  64-bit x2 <- [x0]
    let insts = vec![
        WireInst { op: IrOp::GetX, ty: IrTy::I64, fl: 0, aux: 0, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 0 },
        WireInst { op: IrOp::GetX, ty: IrTy::I64, fl: 0, aux: 1, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 0 },
        WireInst { op: IrOp::MemStore, ty: IrTy::Void, fl: 0, aux: 0, a: 0, b: 1, c: NO_VAL, aux16: 3 },
        WireInst { op: IrOp::MemLoad, ty: IrTy::I64, fl: 0, aux: 1, a: 0, b: NO_VAL, c: NO_VAL, aux16: 3 },
        WireInst { op: IrOp::SetX, ty: IrTy::Void, fl: 0, aux: 2, a: 3, b: NO_VAL, c: NO_VAL, aux16: 0 },
    ];

    for is_mem32 in [false, true] {
        let flags = FLAG_HAS_MEM | if is_mem32 { FLAG_MEM32 } else { 0 };
        let wire = encode_test_wire(&insts, &[], 0x4000_0000, 8, 2, flags);
        let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
        let blk = compiler.compile_kwir(&wire).expect("compile SW D-TLB block");
        assert!(blk.has_mem);
        assert!(!blk.is_hw_mmu);

        let mut mem0 = vec![0u64; 2048]; // 16 KiB aligned buffer
        let mem0_bytes = mem0.len() * 8;
        let mut tlb_r = make_empty_tlb();
        let mut tlb_w = make_empty_tlb();

        // High guest VA exercising both non-trivial `dtlbIdx` high-bit fold
        // and 32-bit wrapping addend when `is_mem32 == true`.
        let guest_page: u64 = if is_mem32 {
            0x0000_003f_ffff_0000
        } else {
            0x0000_003f_8765_0000
        };
        let host_page_off: u64 = 0x1000;
        map_tlb_page(&mut tlb_r, guest_page, host_page_off, false);
        map_tlb_page(&mut tlb_w, guest_page, host_page_off, false);

        let mut regs = [0u64; 100];
        regs[0] = guest_page + 0x120;
        regs[1] = 0x1122_3344_5566_7788;
        let mut ctx = NativeCtx {
            x_ptr: regs.as_mut_ptr() as *mut u8,
            mem0_ptr: mem0.as_mut_ptr() as *mut u8,
            mem0_safe_limit: (mem0_bytes - 16) as u64,
            tlb_r_ptr: tlb_r.as_ptr() as *const u8,
            tlb_w_ptr: tlb_w.as_ptr() as *const u8,
            ..Default::default()
        };

        // 1. Hit path
        let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 40) };
        assert_eq!(ret, (40 << 8) | CODE_DONE);
        assert_eq!(regs[2], 0x1122_3344_5566_7788);
        assert_eq!(mem0[(host_page_off as usize + 0x120) / 8], 0x1122_3344_5566_7788);

        // 2. Tag miss (unmapped page) -> handback at op 0
        regs[0] = guest_page + 0x2000;
        regs[2] = 0;
        let ret_miss = unsafe { compiler.call_block(blk.func, &mut ctx, 40) };
        assert_eq!(ret_miss, (40 << 8) | 0, "TLB tag miss must hand back at op 0");

        // 3. 4 KiB page straddle (offset 0xffc, 8-byte access) -> handback at op 0
        regs[0] = guest_page + 0xffc;
        let ret_straddle = unsafe { compiler.call_block(blk.func, &mut ctx, 40) };
        assert_eq!(ret_straddle, (40 << 8) | 0, "4 KiB straddle must hand back at op 0");

        // 4. `code_flag` (1 << 63) SMC store detection -> handback at op 0 without modifying RAM
        let smc_page = guest_page + 0x4000;
        let smc_host_off = 0x2000u64;
        map_tlb_page(&mut tlb_r, smc_page, smc_host_off, false);
        map_tlb_page(&mut tlb_w, smc_page, smc_host_off, true);
        regs[0] = smc_page + 0x40;
        regs[1] = 0xAAAA_BBBB_CCCC_DDDD;
        let ret_smc = unsafe { compiler.call_block(blk.func, &mut ctx, 40) };
        assert_eq!(ret_smc, (40 << 8) | 0, "SMC code_flag store must hand back at op 0");
        assert_eq!(mem0[(smc_host_off as usize + 0x40) / 8], 0);

        // 5. `mem0_safe_limit` OOB -> handback at op 0 without touching memory
        let oob_page = guest_page + 0x8000;
        map_tlb_page(&mut tlb_r, oob_page, mem0_bytes as u64, false);
        map_tlb_page(&mut tlb_w, oob_page, mem0_bytes as u64, false);
        regs[0] = oob_page + 0x10;
        let ret_oob = unsafe { compiler.call_block(blk.func, &mut ctx, 40) };
        assert_eq!(ret_oob, (40 << 8) | 0, "mem0_safe_limit OOB must hand back at op 0");
        assert_eq!(regs[0], oob_page + 0x10);
    }
}

#[test]
fn sw_dtlb_simd_pair_and_atomics() {
    // Block:
    //   op 0: STP Q0, Q1, [x0] (32-byte paired SIMD store)
    //   op 1: LDP Q2, Q3, [x0] (32-byte paired SIMD load)
    //   op 2: AtomicStore 64-bit [x4] <- x5
    //   op 3: AtomicRmw Add 64-bit x6 <- [x4], x7
    //   op 4: AtomicCas 64-bit x8 <- cas([x4], x9, x10)
    //   op 5: AtomicLoad 64-bit x11 <- [x4]
    let insts = vec![
        WireInst { op: IrOp::GetX, ty: IrTy::I64, fl: 0, aux: 0, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 0
        WireInst { op: IrOp::GetV, ty: IrTy::V128, fl: 0, aux: 0, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 1
        WireInst { op: IrOp::GetV, ty: IrTy::V128, fl: 0, aux: 1, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 2
        WireInst { op: IrOp::MemStoreV, ty: IrTy::Void, fl: 0, aux: 0, a: 0, b: 1, c: NO_VAL, aux16: 4 | MEM_PAIR_LO }, // 3
        WireInst { op: IrOp::MemStoreV, ty: IrTy::Void, fl: 0, aux: 0, a: NO_VAL, b: 2, c: NO_VAL, aux16: 4 | MEM_PAIR_HI }, // 4
        WireInst { op: IrOp::MemLoadV, ty: IrTy::V128, fl: 0, aux: 1, a: 0, b: NO_VAL, c: NO_VAL, aux16: 4 | MEM_PAIR_LO }, // 5
        WireInst { op: IrOp::MemLoadV, ty: IrTy::V128, fl: 0, aux: 1, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 4 | MEM_PAIR_HI }, // 6
        WireInst { op: IrOp::SetV, ty: IrTy::Void, fl: 0, aux: 2, a: 5, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 7
        WireInst { op: IrOp::SetV, ty: IrTy::Void, fl: 0, aux: 3, a: 6, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 8
        WireInst { op: IrOp::GetX, ty: IrTy::I64, fl: 0, aux: 4, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 9
        WireInst { op: IrOp::GetX, ty: IrTy::I64, fl: 0, aux: 5, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 10
        WireInst { op: IrOp::AtomicStore, ty: IrTy::Void, fl: 0, aux: 2, a: 9, b: 10, c: NO_VAL, aux16: 3 }, // 11
        WireInst { op: IrOp::GetX, ty: IrTy::I64, fl: 0, aux: 7, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 12
        WireInst { op: IrOp::AtomicRmw, ty: IrTy::I64, fl: 0, aux: 3, a: 9, b: 12, c: NO_VAL, aux16: 3 }, // 13 (ADD)
        WireInst { op: IrOp::SetX, ty: IrTy::Void, fl: 0, aux: 6, a: 13, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 14
        WireInst { op: IrOp::GetX, ty: IrTy::I64, fl: 0, aux: 9, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 15
        WireInst { op: IrOp::GetX, ty: IrTy::I64, fl: 0, aux: 10, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 16
        WireInst { op: IrOp::AtomicCas, ty: IrTy::I64, fl: 0, aux: 4, a: 9, b: 15, c: 16, aux16: 3 }, // 17
        WireInst { op: IrOp::SetX, ty: IrTy::Void, fl: 0, aux: 8, a: 17, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 18
        WireInst { op: IrOp::AtomicLoad, ty: IrTy::I64, fl: 0, aux: 5, a: 9, b: NO_VAL, c: NO_VAL, aux16: 3 }, // 19
        WireInst { op: IrOp::SetX, ty: IrTy::Void, fl: 0, aux: 11, a: 19, b: NO_VAL, c: NO_VAL, aux16: 0 }, // 20
    ];
    let wire = encode_test_wire(&insts, &[], 0x4000_0000, 24, 6, FLAG_HAS_MEM | FLAG_MEM32);
    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk = compiler.compile_kwir(&wire).expect("compile SIMD+atomic SW D-TLB");
    assert!(blk.has_mem && !blk.is_hw_mmu);

    let mut mem0 = vec![0u64; 2048]; // 16 KiB
    let mem0_bytes = mem0.len() * 8;
    let mut tlb_r = make_empty_tlb();
    let mut tlb_w = make_empty_tlb();
    let page = 0x0000_0010_0000_0000u64;
    map_tlb_page(&mut tlb_r, page, 0x1000, false);
    map_tlb_page(&mut tlb_w, page, 0x1000, false);

    // Allocate full 800B `kw_regs` buffer (100 u64s).
    let mut regs = [0u64; 100];
    regs[0] = page + 0x40; // SIMD pair VA
    regs[4] = page + 0x80; // Atomic VA
    regs[5] = 100;         // AtomicStore value
    regs[7] = 23;          // AtomicRmw ADD operand -> 123
    regs[9] = 123;         // AtomicCas expected
    regs[10] = 999;        // AtomicCas new value
    // v[0] starts at byte offset 288 = u64 index 36
    regs[36] = 0x0102_0304_0506_0708;
    regs[37] = 0x1112_1314_1516_1718;
    regs[38] = 0x2122_2324_2526_2728;
    regs[39] = 0x3132_3334_3536_3738;

    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        mem0_ptr: mem0.as_mut_ptr() as *mut u8,
        mem0_safe_limit: (mem0_bytes - 16) as u64,
        tlb_r_ptr: tlb_r.as_ptr() as *const u8,
        tlb_w_ptr: tlb_w.as_ptr() as *const u8,
        ..Default::default()
    };

    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    // v[2] = u64[40..42], v[3] = u64[42..44]
    assert_eq!(regs[40], 0x0102_0304_0506_0708);
    assert_eq!(regs[41], 0x1112_1314_1516_1718);
    assert_eq!(regs[42], 0x2122_2324_2526_2728);
    assert_eq!(regs[43], 0x3132_3334_3536_3738);
    assert_eq!(regs[6], 100);  // old value from AtomicRmw
    assert_eq!(regs[8], 123);  // old value from AtomicCas
    assert_eq!(regs[11], 999); // final value from AtomicLoad

    // Misaligned atomic address -> handback at op 2 (AtomicStore)
    regs[4] = page + 0x84;
    let ret_mis = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(ret_mis, (50 << 8) | 2, "misaligned AtomicStore must hand back at op 2");

    // 32-byte SIMD pair straddling mem0 end (host_off = mem0_bytes - 16) -> handback at op 0
    let edge_page = page + 0x2000;
    let edge_host_page = (mem0_bytes - 4096) as u64;
    map_tlb_page(&mut tlb_r, edge_page, edge_host_page, false);
    map_tlb_page(&mut tlb_w, edge_page, edge_host_page, false);
    regs[0] = edge_page + 4096 - 16; // host_off == mem0_safe_limit, but hi half is OOB!
    regs[4] = page + 0x80;
    let ret_pair_oob = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(
        ret_pair_oob,
        (50 << 8) | 0,
        "32B SIMD pair exceeding mem0_len must hand back at op 0"
    );
    assert_eq!(regs[4], page + 0x80);
}

#[test]
fn sw_dtlb_v2_region_compiles_and_runs() {
    // 1-member KWIR v2 region with FLAG_HAS_MEM | FLAG_RO_SEALED | FLAG_MEM32 (NO FLAG_HW_MMU).
    let insts = vec![
        WireInst { op: IrOp::GetX, ty: IrTy::I64, fl: 0, aux: 0, a: NO_VAL, b: NO_VAL, c: NO_VAL, aux16: 0 },
        WireInst { op: IrOp::MemLoad, ty: IrTy::I64, fl: 0, aux: 0, a: 0, b: NO_VAL, c: NO_VAL, aux16: 3 },
        WireInst { op: IrOp::SetX, ty: IrTy::Void, fl: 0, aux: 1, a: 1, b: NO_VAL, c: NO_VAL, aux16: 0 },
    ];
    let stream_off = (KWIR_V2_HEADER_SIZE + KWIR_V2_MEMBER_SIZE) as u32;
    let mut out = Vec::new();
    // Region header (32 bytes)
    out.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
    out.extend_from_slice(&KWIR_VERSION_V2.to_le_bytes());
    out.extend_from_slice(&(FLAG_HAS_MEM | FLAG_RO_SEALED | FLAG_MEM32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // n_members
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    out.extend_from_slice(&0u32.to_le_bytes()); // hw_perm_off = 0 (valid in SW D-TLB!)
    out.extend_from_slice(&0x4000_0000u64.to_le_bytes()); // pc_base
    out.extend_from_slice(&16u32.to_le_bytes()); // cur_entry_off
    out.extend_from_slice(&24u32.to_le_bytes()); // cur_off
    // Member 0 descriptor (32 bytes)
    out.extend_from_slice(&FLAG_HAS_MEM.to_le_bytes()); // flags
    out.extend_from_slice(&(insts.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // n_imm
    out.extend_from_slice(&1u16.to_le_bytes()); // n_insn
    out.extend_from_slice(&4u16.to_le_bytes()); // end_pc_offset
    out.extend_from_slice(&0u16.to_le_bytes()); // handback_op
    out.extend_from_slice(&0u32.to_le_bytes()); // expected_op
    out.extend_from_slice(&0x4000_0000u64.to_le_bytes()); // start_pc
    out.extend_from_slice(&0u32.to_le_bytes()); // block_off
    out.extend_from_slice(&stream_off.to_le_bytes());
    for wi in &insts {
        out.push(wi.op as u8);
        out.push(wi.ty as u8);
        out.push(wi.fl);
        out.push(wi.aux);
        out.extend_from_slice(&wi.a.to_le_bytes());
        out.extend_from_slice(&wi.b.to_le_bytes());
        out.extend_from_slice(&wi.c.to_le_bytes());
        out.extend_from_slice(&wi.aux16.to_le_bytes());
    }

    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk = compiler.compile_kwir(&out).expect("compile v2 SW D-TLB region");
    assert!(blk.is_region && blk.has_mem && !blk.is_hw_mmu);

    let mut mem0 = vec![0u64; 2048];
    mem0[0x1080 / 8] = 0xCAFE_BABE_1234_5678;
    let mut tlb_r = make_empty_tlb();
    let tlb_w = make_empty_tlb();
    map_tlb_page(&mut tlb_r, 0x7000_0000, 0x1000, false);

    let mut regs = [0u64; 100];
    regs[0] = 0x7000_0080;
    let mut cur_val: i64 = 0;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        cur_ptr: &mut cur_val as *mut i64,
        mem0_ptr: mem0.as_mut_ptr() as *mut u8,
        mem0_safe_limit: (mem0.len() * 8 - 16) as u64,
        tlb_r_ptr: tlb_r.as_ptr() as *const u8,
        tlb_w_ptr: tlb_w.as_ptr() as *const u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 20) };
    assert_eq!(ret, (20 << 8) | CODE_DONE);
    assert_eq!(regs[1], 0xCAFE_BABE_1234_5678);
}

#[test]
fn sw_dtlb_page_cache_intra_block_and_self_loop_hits_crossing_straddle_smc_and_mem32() {
    // Part A: Straight-line block with 2 reads + 2 writes exercising
    // `SwDirCache::ColdInit` -> `SwDirCache::PageBase`:
    //   op 0: x4 = *(u64*)[x0]   (ColdInit read)
    //   op 1: x5 = *(u64*)[x1]   (PageBase read: hit when same page, miss+refill on page 2, handback on straddle)
    //   op 2: *(u64*)[x2] = x4   (ColdInit write)
    //   op 3: *(u64*)[x3] = x5   (PageBase write: hit when same page, miss+refill on page 2, handback on SMC)
    let straight_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: r0
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0), // 1: r1
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0), // 2: w0
        wi(IrOp::GetX, IrTy::I64, 3, NO_VAL, NO_VAL, NO_VAL, 0), // 3: w1
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),   // 4: op 0
        wi(IrOp::MemLoad, IrTy::I64, 1, 1, NO_VAL, NO_VAL, 3),   // 5: op 1
        wi(IrOp::MemStore, IrTy::Void, 2, 2, 4, NO_VAL, 3),      // 6: op 2
        wi(IrOp::MemStore, IrTy::Void, 3, 3, 5, NO_VAL, 3),      // 7: op 3
        wi(IrOp::SetX, IrTy::Void, 4, 4, NO_VAL, NO_VAL, 0),     // 8
        wi(IrOp::SetX, IrTy::Void, 5, 5, NO_VAL, NO_VAL, 0),     // 9
    ];

    for is_mem32 in [false, true] {
        let flags = FLAG_HAS_MEM | if is_mem32 { FLAG_MEM32 } else { 0 };
        let wire = encode_test_wire(&straight_insts, &[], 0x4000_0000, 16, 4, flags);
        let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
        let blk = compiler
            .compile_kwir(&wire)
            .expect("compile straight-line SW D-TLB cached block");

        let mut mem0 = vec![0u64; 4096]; // 32 KiB (8 pages)
        let mem0_bytes = mem0.len() * 8;
        let mut tlb_r = make_empty_tlb();
        let mut tlb_w = make_empty_tlb();

        // Use a high VA near a 32-bit wrap boundary when `is_mem32 == true`.
        let base_page: u64 = if is_mem32 {
            0x0000_003f_ffff_e000
        } else {
            0x0000_002a_1234_0000
        };
        let page0 = base_page;
        let page1 = base_page + 0x1000;
        let smc_page = base_page + 0x2000;
        // Non-contiguous host pages inside `mem0` to prove `base_diff` translates
        // each 4 KiB page independently!
        map_tlb_page(&mut tlb_r, page0, 0x3000, false);
        map_tlb_page(&mut tlb_w, page0, 0x3000, false);
        map_tlb_page(&mut tlb_r, page1, 0x1000, false);
        map_tlb_page(&mut tlb_w, page1, 0x1000, false);
        map_tlb_page(&mut tlb_r, smc_page, 0x5000, false);
        map_tlb_page(&mut tlb_w, smc_page, 0x5000, true); // SMC code_flag!

        mem0[(0x3000 + 0x10) / 8] = 0xAAAA_0001;
        mem0[(0x3000 + 0x20) / 8] = 0xBBBB_0002;
        mem0[(0x1000 + 0x40) / 8] = 0xCCCC_0003;

        let mut regs = [0u64; 100];
        let mut ctx = NativeCtx {
            x_ptr: regs.as_mut_ptr() as *mut u8,
            mem0_ptr: mem0.as_mut_ptr() as *mut u8,
            mem0_safe_limit: (mem0_bytes - 16) as u64,
            tlb_r_ptr: tlb_r.as_ptr() as *const u8,
            tlb_w_ptr: tlb_w.as_ptr() as *const u8,
            ..Default::default()
        };

        // 1. Same-page hits for both read cache and write cache.
        regs[0] = page0 + 0x10;
        regs[1] = page0 + 0x20;
        regs[2] = page0 + 0x100;
        regs[3] = page0 + 0x108;
        let ret_hit = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
        assert_eq!(ret_hit, (50 << 8) | CODE_DONE);
        assert_eq!(regs[4], 0xAAAA_0001);
        assert_eq!(regs[5], 0xBBBB_0002);
        assert_eq!(mem0[(0x3000 + 0x100) / 8], 0xAAAA_0001);
        assert_eq!(mem0[(0x3000 + 0x108) / 8], 0xBBBB_0002);

        // 2. Cross-page cache miss + refill into non-contiguous page 1.
        regs[0] = page0 + 0x10;
        regs[1] = page1 + 0x40;
        regs[2] = page0 + 0x110;
        regs[3] = page1 + 0x80;
        let ret_cross = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
        assert_eq!(ret_cross, (50 << 8) | CODE_DONE);
        assert_eq!(regs[4], 0xAAAA_0001);
        assert_eq!(regs[5], 0xCCCC_0003);
        assert_eq!(mem0[(0x3000 + 0x110) / 8], 0xAAAA_0001);
        assert_eq!(mem0[(0x1000 + 0x80) / 8], 0xCCCC_0003);

        // 3. 4 KiB straddle on 2nd (cached) read -> exact hand-back at op 1!
        regs[0] = page0 + 0x10;
        regs[1] = page0 + 0xffc; // straddles page0 -> page1
        regs[2] = page0 + 0x120;
        regs[3] = page0 + 0x128;
        let ret_straddle = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
        assert_eq!(
            ret_straddle,
            (50 << 8) | 1,
            "cached-page straddle must hand back at op 1"
        );

        // 4. SMC `code_flag` store on 2nd (cached) write -> exact hand-back at op 3 without touching RAM!
        regs[0] = page0 + 0x10;
        regs[1] = page1 + 0x40;
        regs[2] = page0 + 0x130;
        regs[3] = smc_page + 0x20;
        let ret_smc = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
        assert_eq!(
            ret_smc,
            (50 << 8) | 3,
            "SMC code_flag store on cache miss must hand back at op 3"
        );
        assert_eq!(regs[3], smc_page + 0x20);
        assert_eq!(mem0[(0x5000 + 0x20) / 8], 0);
    }

    // Part B: `v1 self_loop` WITHOUT `ivPlan` (has `SideExit`, like regex byte scan):
    //   b = *(u8*)[X0]; if b == 0xFF side_exit; *(u8*)[X1] = b; X0 += 1; X1 += 1; X2 -= 1; while X2 != 0
    // Exercises loop-carried `(r_vpn, r_base_diff)` AND `(w_vpn, w_base_diff)` across a 4 KiB
    // page boundary into non-contiguous page 1, exact hand-back on unmapped/SMC page 2, and mem32!
    let loop_imms = [0xffu64, 0x4000_0080u64, 1u64, 0u64, 0x4000_0040u64];
    let loop_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: src
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 0),         // 1: b = *(u8*)src (op 0)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 2: 0xff
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Eq as u8, 1, 2, NO_VAL, 0),  // 3: b == 0xff
        wi(IrOp::SideExit, IrTy::Void, 1, 3, NO_VAL, NO_VAL, 1),       // 4: side exit if b == 0xff
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),       // 5: dst
        wi(IrOp::MemStore, IrTy::Void, 2, 5, 1, NO_VAL, 0),            // 6: *(u8*)dst = b (op 2)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),        // 7: 1
        wi(IrOp::Add64, IrTy::I64, 0, 0, 7, NO_VAL, 0),                // 8: src + 1
        wi(IrOp::SetX, IrTy::Void, 0, 8, NO_VAL, NO_VAL, 0),           // 9: X0 = src + 1
        wi(IrOp::Add64, IrTy::I64, 0, 5, 7, NO_VAL, 0),                // 10: dst + 1
        wi(IrOp::SetX, IrTy::Void, 1, 10, NO_VAL, NO_VAL, 0),          // 11: X1 = dst + 1
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),       // 12: cnt
        wi(IrOp::Sub64, IrTy::I64, 0, 12, 7, NO_VAL, 0),               // 13: cnt - 1
        wi(IrOp::SetX, IrTy::Void, 2, 13, NO_VAL, NO_VAL, 0),          // 14: X2 = cnt - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3),        // 15: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 13, 15, NO_VAL, 0), // 16: cnt - 1 != 0
        {
            let mut t = wi(IrOp::TermCond, IrTy::Void, 0, 16, NO_VAL, NO_VAL, 4);
            t.fl = FL_SUB;
            t
        },
    ];

    for is_mem32 in [false, true] {
        let flags = FLAG_SELF_LOOP | FLAG_HAS_MEM | if is_mem32 { FLAG_MEM32 } else { 0 };
        let wire = encode_test_wire_full(
            &loop_insts,
            &loop_imms,
            0x4000_0000,
            0x40,
            0x58,
            0,
            6,
            flags,
        );
        let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
        let blk = compiler
            .compile_kwir(&wire)
            .expect("compile SW D-TLB self_loop page cache");

        let mut mem0 = vec![0u8; 32768]; // 8 pages
        let mut tlb_r = make_empty_tlb();
        let mut tlb_w = make_empty_tlb();

        let src_p0: u64 = if is_mem32 {
            0x0000_003f_ffff_0000
        } else {
            0x0000_0055_0000_0000
        };
        let src_p1 = src_p0 + 0x1000;
        let dst_p0 = src_p0 + 0x10000;
        let dst_p1 = dst_p0 + 0x1000;

        map_tlb_page(&mut tlb_r, src_p0, 0x1000, false);
        map_tlb_page(&mut tlb_r, src_p1, 0x4000, false); // non-contiguous!
        map_tlb_page(&mut tlb_w, dst_p0, 0x2000, false);
        map_tlb_page(&mut tlb_w, dst_p1, 0x6000, false); // non-contiguous!

        // Write 10 bytes straddling src_p0 (0xffc..0x1000, 4 bytes) -> src_p1 (0x0..0x6, 6 bytes).
        for k in 0..4usize {
            mem0[0x1000 + 0xffc + k] = (0x10 + k) as u8;
        }
        for k in 0..6usize {
            mem0[0x4000 + k] = (0x20 + k) as u8;
        }

        let mut regs = [0u64; 100];
        let irq = std::sync::atomic::AtomicU32::new(0);
        regs[0] = src_p0 + 0xffc;
        regs[1] = dst_p0 + 0xffd; // crosses dst_p0 -> dst_p1 after 3 bytes!
        regs[2] = 10;
        let mut ctx = NativeCtx {
            x_ptr: regs.as_mut_ptr() as *mut u8,
            irqp_ptr: irq.as_ptr() as *const u8,
            mem0_ptr: mem0.as_mut_ptr(),
            mem0_safe_limit: (mem0.len() - 16) as u64,
            tlb_r_ptr: tlb_r.as_ptr() as *const u8,
            tlb_w_ptr: tlb_w.as_ptr() as *const u8,
            ..Default::default()
        };

        let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
        assert_eq!(ret, ((1000 - 9 * 6) << 8) | CODE_DONE);
        assert_eq!(regs[0], src_p1 + 6);
        assert_eq!(regs[1], dst_p1 + 7);
        assert_eq!(regs[2], 0);
        assert_eq!(&mem0[0x2000 + 0xffd..0x2000 + 0x1000], &[0x10, 0x11, 0x12]);
        assert_eq!(
            &mem0[0x6000..0x6007],
            &[0x13, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25]
        );

        // Now mark dst_p1 with SMC `code_flag` -> must stop cleanly at byte 3 (op 2)!
        mem0[0x6000..0x6010].fill(0);
        map_tlb_page(&mut tlb_w, dst_p1, 0x6000, true);
        regs[0] = src_p0 + 0xffc;
        regs[1] = dst_p0 + 0xffd;
        regs[2] = 10;
        let ret_smc = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
        // 3 iterations finish cleanly (3 * 6 = 18 jl); 4th iter faults on write (op 2).
        assert_eq!(ret_smc, ((1000 - 18) << 8) | 2);
        assert_eq!(regs[0], src_p0 + 0xfff);
        assert_eq!(regs[1], dst_p1);
        assert_eq!(regs[2], 7);
        assert_eq!(mem0[0x6000], 0);
    }
}

#[test]
fn sw_dtlb_iv_plan_self_loop_pos_neg_stride_crossing_unmapped_and_smc() {
    // Part A: 2-stream positive-stride (+8, +8) memcpy `self_loop` under SW D-TLB (`!FLAG_HW_MMU`):
    //   v = *(u64*)[X10]; X10 += 8; *(u64*)[X9] = v; X9 += 8; X8 -= 1; while X8 != 0
    let imms = [8u64, 1u64, 0u64, 0x4000_0040u64];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 10, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: src
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),          // 1: *(u64*)src
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),         // 2: 8
        wi(IrOp::Add64, IrTy::I64, 0, 0, 2, NO_VAL, 0),                 // 3: src + 8
        wi(IrOp::SetX, IrTy::Void, 10, 3, NO_VAL, NO_VAL, 0),           // 4: X10 = src + 8
        wi(IrOp::GetX, IrTy::I64, 9, NO_VAL, NO_VAL, NO_VAL, 0),        // 5: dst
        wi(IrOp::MemStore, IrTy::Void, 2, 5, 1, NO_VAL, 3),             // 6: *(u64*)dst = v
        wi(IrOp::Add64, IrTy::I64, 0, 5, 2, NO_VAL, 0),                 // 7: dst + 8
        wi(IrOp::SetX, IrTy::Void, 9, 7, NO_VAL, NO_VAL, 0),            // 8: X9 = dst + 8
        wi(IrOp::GetX, IrTy::I64, 8, NO_VAL, NO_VAL, NO_VAL, 0),        // 9: cnt
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),         // 10: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 9, 10, NO_VAL, 0),                // 11: cnt - 1
        wi(IrOp::SetX, IrTy::Void, 8, 11, NO_VAL, NO_VAL, 0),           // 12: X8 = cnt - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),         // 13: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 11, 13, NO_VAL, 0), // 14: cnt - 1 != 0
        {
            let mut t = wi(IrOp::TermCond, IrTy::Void, 0, 14, NO_VAL, NO_VAL, 3);
            t.fl = FL_SUB;
            t
        },
    ];

    for is_mem32 in [false, true] {
        let flags = FLAG_SELF_LOOP | FLAG_HAS_MEM | if is_mem32 { FLAG_MEM32 } else { 0 };
        let bytes = encode_test_wire_full(
            &insts,
            &imms,
            0x4000_0000,
            0x40,
            0x54,
            0,
            4,
            flags,
        );

        // Verify CLIF IR actually activated SW D-TLB `ivPlan`:
        // - zero entry-block `tlb_r_ptr` (+112) / `tlb_w_ptr` (+120) loads,
        // - exactly one `tlb_r_ptr` and one `tlb_w_ptr` load inside cold `probe_blk`,
        // - zero D-TLB mask/hash ops inside hot `body_blk`.
        let (func, _) = build_clif_function(&bytes, 0, CallConv::Tail)
            .expect("build SW D-TLB ivPlan CLIF");
        let ir_text = func.display().to_string();
        assert_eq!(
            ir_text.matches("+112").count(),
            1,
            "expected single cold probe_blk tlb_r_ptr load (0 in entry/body):\n{ir_text}"
        );
        assert_eq!(
            ir_text.matches("+120").count(),
            1,
            "expected single cold probe_blk tlb_w_ptr load (0 in entry/body):\n{ir_text}"
        );
        assert_eq!(
            ir_text.matches("iconst.i64 0x0003_fff0").count(),
            2,
            "expected D-TLB hashes strictly inside probe_blk (1 per stream):\n{ir_text}"
        );

        let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
        let blk = compiler
            .compile_kwir(&bytes)
            .expect("compile SW D-TLB ivPlan memcpy");

        let mut mem0 = vec![0u64; 4096]; // 32 KiB (8 pages)
        let mem0_bytes = mem0.len() * 8;
        let mut tlb_r = make_empty_tlb();
        let mut tlb_w = make_empty_tlb();

        let src_p0: u64 = if is_mem32 {
            0x0000_003f_ffff_e000
        } else {
            0x0000_0077_0000_0000
        };
        let src_p1 = src_p0 + 0x1000;
        let dst_p0 = src_p0 + 0x10000;
        let dst_p1 = dst_p0 + 0x1000;

        // Map src_p0 -> 0x1000, src_p1 -> 0x5000 (non-contiguous!),
        // dst_p0 -> 0x3000, dst_p1 -> 0x6000 (non-contiguous!).
        map_tlb_page(&mut tlb_r, src_p0, 0x1000, false);
        map_tlb_page(&mut tlb_r, src_p1, 0x5000, false);
        map_tlb_page(&mut tlb_w, dst_p0, 0x3000, false);
        map_tlb_page(&mut tlb_w, dst_p1, 0x6000, false);

        // Seed 8 qwords spanning src_p0 (0xfe8..0x1000, 3 qwords) -> src_p1 (0x0..0x28, 5 qwords).
        for k in 0..3u64 {
            mem0[(0x1000 + 0xfe8 + (k as usize) * 8) / 8] = 0x1000 + k;
        }
        for k in 0..5u64 {
            mem0[(0x5000 + (k as usize) * 8) / 8] = 0x2000 + k;
        }

        let mut regs = [0u64; 100];
        let irq = std::sync::atomic::AtomicU32::new(0);
        let mut ctx = NativeCtx {
            x_ptr: regs.as_mut_ptr() as *mut u8,
            irqp_ptr: irq.as_ptr() as *const u8,
            mem0_ptr: mem0.as_mut_ptr() as *mut u8,
            mem0_safe_limit: (mem0_bytes - 16) as u64,
            tlb_r_ptr: tlb_r.as_ptr() as *const u8,
            tlb_w_ptr: tlb_w.as_ptr() as *const u8,
            ..Default::default()
        };

        // 1. Clean crossing of BOTH src (after 3 iters) and dst (after 2 iters) via `probe_blk`!
        regs[10] = src_p0 + 0xfe8; // 3 qwords before src_p1
        regs[9] = dst_p0 + 0xff0;  // 2 qwords before dst_p1
        regs[8] = 8;
        let ret_ok = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
        assert_eq!(ret_ok, ((1000 - 7 * 4) << 8) | CODE_DONE);
        assert_eq!(regs[10], src_p1 + 40);
        assert_eq!(regs[9], dst_p1 + 48);
        assert_eq!(regs[8], 0);
        assert_eq!(mem0[(0x3000 + 0xff0) / 8], 0x1000);
        assert_eq!(mem0[(0x3000 + 0xff8) / 8], 0x1001);
        assert_eq!(mem0[0x6000 / 8], 0x1002);
        for k in 0..5u64 {
            assert_eq!(mem0[(0x6000 + ((k as usize) + 1) * 8) / 8], 0x2000 + k);
        }

        // 2. Unmapped dst_p1 -> exact hand-back at op 0 after 2 iterations!
        mem0[0x6000 / 8..0x6040 / 8].fill(0);
        tlb_w[test_dtlb_idx(dst_p1 >> 12)] = TestTlbEntry {
            tag: u64::MAX,
            add: 0,
        };
        regs[10] = src_p0 + 0xfe8;
        regs[9] = dst_p0 + 0xff0;
        regs[8] = 8;
        let ret_unmapped = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
        assert_eq!(
            ret_unmapped,
            ((1000 - 8) << 8) | 0,
            "unmapped second dst page must hand back at op 0 on iter 3"
        );
        assert_eq!(regs[10], src_p0 + 0xff8);
        assert_eq!(regs[9], dst_p1);
        assert_eq!(regs[8], 6);
        assert_eq!(mem0[0x6000 / 8], 0);

        // 3. SMC `code_flag` on dst_p1 -> exact hand-back at op 0 without modifying RAM!
        map_tlb_page(&mut tlb_w, dst_p1, 0x6000, true);
        regs[10] = src_p0 + 0xfe8;
        regs[9] = dst_p0 + 0xff0;
        regs[8] = 8;
        let ret_smc = unsafe { compiler.call_block(blk.func, &mut ctx, 1000) };
        assert_eq!(
            ret_smc,
            ((1000 - 8) << 8) | 0,
            "SMC code_flag dst page must hand back at op 0 on iter 3"
        );
        assert_eq!(regs[9], dst_p1);
        assert_eq!(mem0[0x6000 / 8], 0);
    }

    // Part B: Negative-stride (-8) `self_loop` crossing backwards from page 1 -> page 0 -> unmapped:
    //   X1 += *(u64*)[X0]; X0 -= 8; X2 -= 1; while X2 != 0
    let neg_imms = [8u64, 1u64, 0u64, 0x4000_0040u64];
    let neg_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: ptr
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),         // 1: *(u64*)ptr
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),       // 2: acc
        wi(IrOp::Add64, IrTy::I64, 0, 2, 1, NO_VAL, 0),                // 3: acc + val
        wi(IrOp::SetX, IrTy::Void, 1, 3, NO_VAL, NO_VAL, 0),           // 4: X1 = acc + val
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 5: 8
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 5, NO_VAL, 0),                // 6: ptr - 8
        wi(IrOp::SetX, IrTy::Void, 0, 6, NO_VAL, NO_VAL, 0),           // 7: X0 = ptr - 8
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),       // 8: cnt
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),        // 9: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 8, 9, NO_VAL, 0),                // 10: cnt - 1
        wi(IrOp::SetX, IrTy::Void, 2, 10, NO_VAL, NO_VAL, 0),          // 11: X2 = cnt - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),        // 12: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 10, 12, NO_VAL, 0), // 13: cnt - 1 != 0
        {
            let mut t = wi(IrOp::TermCond, IrTy::Void, 0, 13, NO_VAL, NO_VAL, 3);
            t.fl = FL_SUB;
            t
        },
    ];
    let neg_bytes = encode_test_wire_full(
        &neg_insts,
        &neg_imms,
        0x4000_0000,
        0x40,
        0x54,
        0,
        4,
        FLAG_SELF_LOOP | FLAG_HAS_MEM,
    );
    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let neg_blk = compiler
        .compile_kwir(&neg_bytes)
        .expect("compile SW D-TLB negative-stride ivPlan");

    let mut mem0 = vec![0u64; 4096];
    let mut tlb_r = make_empty_tlb();
    let tlb_w = make_empty_tlb();
    let p0 = 0x0000_0010_0001_0000u64;
    let p1 = p0 + 0x1000;
    map_tlb_page(&mut tlb_r, p0, 0x4000, false);
    map_tlb_page(&mut tlb_r, p1, 0x1000, false);
    // Seed p1[0x10, 0x08, 0x00] = 10, 20, 30 and p0[0xff8, 0xff0] = 40, 50.
    mem0[(0x1000 + 0x10) / 8] = 10;
    mem0[(0x1000 + 0x08) / 8] = 20;
    mem0[0x1000 / 8] = 30;
    mem0[(0x4000 + 0xff8) / 8] = 40;
    mem0[(0x4000 + 0xff0) / 8] = 50;

    let mut regs = [0u64; 100];
    let irq = std::sync::atomic::AtomicU32::new(0);
    regs[0] = p1 + 0x10;
    regs[1] = 0;
    regs[2] = 5;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        mem0_ptr: mem0.as_mut_ptr() as *mut u8,
        mem0_safe_limit: (mem0.len() * 8 - 16) as u64,
        tlb_r_ptr: tlb_r.as_ptr() as *const u8,
        tlb_w_ptr: tlb_w.as_ptr() as *const u8,
        ..Default::default()
    };
    let ret_neg = unsafe { compiler.call_block(neg_blk.func, &mut ctx, 1000) };
    assert_eq!(ret_neg, ((1000 - 4 * 4) << 8) | CODE_DONE);
    assert_eq!(regs[1], 10 + 20 + 30 + 40 + 50);
    assert_eq!(regs[0], p0 + 0xfe8);
    assert_eq!(regs[2], 0);

    // Unmap p0 -> must sum p1[0x10, 0x08, 0x00] = 60 and hand back cleanly at p0 + 0xff8!
    tlb_r[test_dtlb_idx(p0 >> 12)] = TestTlbEntry {
        tag: u64::MAX,
        add: 0,
    };
    regs[0] = p1 + 0x10;
    regs[1] = 0;
    regs[2] = 5;
    let ret_neg_hb = unsafe { compiler.call_block(neg_blk.func, &mut ctx, 1000) };
    assert_eq!(ret_neg_hb, ((1000 - 3 * 4) << 8) | 0);
    assert_eq!(regs[1], 60);
    assert_eq!(regs[0], p0 + 0xff8);
    assert_eq!(regs[2], 2);

    // Part C: Coalesced R|W (`req_mask == 3`) single-site `ivPlan` (`a[i] = a[i] + 1`):
    //   v = *(u64*)[X0]; *(u64*)[X0] = v + 1; X0 += 8; X1 -= 1; while X1 != 0
    let rmw_imms = [1u64, 8u64, 0u64, 0x4000_0040u64];
    let rmw_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: ptr
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),         // 1: *(u64*)ptr
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 2: 1
        wi(IrOp::Add64, IrTy::I64, 0, 1, 2, NO_VAL, 0),                // 3: v + 1
        wi(IrOp::MemStore, IrTy::Void, 1, 0, 3, NO_VAL, 3),            // 4: *(u64*)ptr = v + 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),        // 5: 8
        wi(IrOp::Add64, IrTy::I64, 0, 0, 5, NO_VAL, 0),                // 6: ptr + 8
        wi(IrOp::SetX, IrTy::Void, 0, 6, NO_VAL, NO_VAL, 0),           // 7: X0 = ptr + 8
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),       // 8: cnt
        wi(IrOp::Sub64, IrTy::I64, 0, 8, 2, NO_VAL, 0),                // 9: cnt - 1
        wi(IrOp::SetX, IrTy::Void, 1, 9, NO_VAL, NO_VAL, 0),           // 10: X1 = cnt - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),        // 11: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 9, 11, NO_VAL, 0), // 12: cnt - 1 != 0
        {
            let mut t = wi(IrOp::TermCond, IrTy::Void, 0, 12, NO_VAL, NO_VAL, 3);
            t.fl = FL_SUB;
            t
        },
    ];
    let rmw_bytes = encode_test_wire_full(
        &rmw_insts,
        &rmw_imms,
        0x4000_0000,
        0x40,
        0x54,
        0,
        4,
        FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_MEM32,
    );
    let rmw_blk = compiler
        .compile_kwir(&rmw_bytes)
        .expect("compile SW D-TLB coalesced R|W ivPlan");

    let mut tlb_w2 = make_empty_tlb();
    map_tlb_page(&mut tlb_r, p0, 0x2000, false);
    map_tlb_page(&mut tlb_w2, p0, 0x2000, false);
    map_tlb_page(&mut tlb_r, p1, 0x3000, false);
    // p1 mapped RO (in tlb_r ONLY, NOT in tlb_w2!) -> must hand back at op 0 when crossing to p1!
    mem0[(0x2000 + 0xff0) / 8] = 100;
    mem0[(0x2000 + 0xff8) / 8] = 200;
    mem0[0x3000 / 8] = 300;
    regs[0] = p0 + 0xff0;
    regs[1] = 4;
    ctx.tlb_w_ptr = tlb_w2.as_ptr() as *const u8;
    let ret_ro = unsafe { compiler.call_block(rmw_blk.func, &mut ctx, 1000) };
    assert_eq!(ret_ro, ((1000 - 2 * 4) << 8) | 0);
    assert_eq!(regs[0], p1);
    assert_eq!(regs[1], 2);
    assert_eq!(mem0[(0x2000 + 0xff0) / 8], 101);
    assert_eq!(mem0[(0x2000 + 0xff8) / 8], 201);
    assert_eq!(mem0[0x3000 / 8], 300); // untouched!

    // Now map p1 RW -> finishes remaining 2 elements cleanly!
    map_tlb_page(&mut tlb_w2, p1, 0x3000, false);
    mem0[(0x3000 + 8) / 8] = 400;
    let ret_rw = unsafe { compiler.call_block(rmw_blk.func, &mut ctx, 1000) };
    assert_eq!(ret_rw, ((1000 - 4) << 8) | CODE_DONE);
    assert_eq!(mem0[0x3000 / 8], 301);
    assert_eq!(mem0[(0x3000 + 8) / 8], 401);
}


#[test]
fn hw_perm_3ab_4gib_guard_and_cold_straddle_refine() {
    // Test Approach 3A + 3B (`full_hw_perm = true`, `va_limit_is_4gib = true`):
    //   op 0: X1 = *(u64*)[X0]
    //   op 1: *(u64*)[X0] = X1 + 1
    //   goto 0x4000_9000
    let imms = [1u64, 0x4000_9000u64];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 1, 2, NO_VAL, 0),
        wi(IrOp::MemStore, IrTy::Void, 1, 0, 3, NO_VAL, 3),
        wi(IrOp::SetX, IrTy::Void, 1, 3, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let bytes = encode_test_wire(
        &insts,
        &imms,
        0x4000_0000,
        12,
        3,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        full_hw_perm: true,
        va_limit_is_4gib: true,
        ..NativeJitTuning::default()
    })
    .expect("init 4gib compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile 3A/3B");

    let mut gva = vec![0u8; 0x5000];
    let mut hw_perm = vec![0u8; (1 << 20) + 2];
    // Page 0 = RW (1-page VMA: page 1 is UNMAPPED = 0!)
    // Pages 2 & 3 = RW (2-page mapped straddle!)
    hw_perm[0] = 0x03;
    hw_perm[1] = 0x00;
    hw_perm[2] = 0x03;
    hw_perm[3] = 0x03;

    let mut regs = [0u64; 100];
    let mut ctx = NativeCtx::default();
    ctx.x_ptr = regs.as_mut_ptr() as *mut u8;
    ctx.guest_va_ptr = gva.as_mut_ptr();
    ctx.hw_perm_ptr = hw_perm.as_ptr();
    ctx.hw_va_limit = 1u64 << 32;

    // 1. 1-page VMA hit (page 0 mapped, page 1 unmapped, offset 0x100):
    //    takes `cold_refine_blk` and jumps STRAIGHT back to `ok_blk` (ZERO false hand-back!).
    gva[0x100..0x108].copy_from_slice(&0x1111_2222u64.to_le_bytes());
    regs[0] = 0x100;
    regs[1] = 0;
    let r1 = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(r1, (50 << 8) | CODE_DONE);
    assert_eq!(regs[1], 0x1111_2223);
    assert_eq!(
        u64::from_le_bytes(gva[0x100..0x108].try_into().unwrap()),
        0x1111_2223
    );

    // 2. 2-page mapped straddle hit (0x2ffc spans page 2 & page 3, both RW):
    //    passes the 6-insn speculative fast path directly!
    gva[0x2ffc..0x3004].copy_from_slice(&0xaaaa_bbbbu64.to_le_bytes());
    regs[0] = 0x2ffc;
    regs[1] = 0;
    let r2 = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(r2, (50 << 8) | CODE_DONE);
    assert_eq!(regs[1], 0xaaaa_bbbc);
    assert_eq!(
        u64::from_le_bytes(gva[0x2ffc..0x3004].try_into().unwrap()),
        0xaaaa_bbbc
    );

    // 3. Unmapped straddle fail (0x0ffc spans page 0 RW -> page 1 unmapped):
    //    `cold_refine_blk` rejects and hands back cleanly at op 0!
    gva[0x0ffc..0x1004].copy_from_slice(&0x5555u64.to_le_bytes());
    regs[0] = 0x0ffc;
    regs[1] = 0;
    let r3 = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(r3, (50 << 8) | 0);
    assert_eq!(u64::from_le_bytes(gva[0x0ffc..0x1004].try_into().unwrap()), 0x5555);

    // 4. 4 GiB OOB fail (`va = 0x1_0000_0100`, low 32 bits point to mapped page 0!):
    //    `(va >> 32) != 0` catches it immediately and hands back at op 0!
    regs[0] = 0x1_0000_0100;
    regs[1] = 0;
    let r4 = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(r4, (50 << 8) | 0);

    // 5. Aligned atomic guard with `va_limit_is_4gib = true`:
    let atom_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::AtomicLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
        wi(IrOp::SetX, IrTy::Void, 1, 1, NO_VAL, NO_VAL, 0),
    ];
    let atom_bytes = encode_test_wire(
        &atom_insts,
        &[],
        0x4000_1000,
        4,
        1,
        FLAG_HAS_MEM | FLAG_HW_MMU | FLAG_UP,
    );
    let atom_blk = compiler.compile_kwir(&atom_bytes).expect("compile 4gib atomic");
    regs[0] = 0x100; // aligned, page 0 mapped -> hit
    regs[1] = 0;
    assert_eq!(
        unsafe { compiler.call_block(atom_blk.func, &mut ctx, 40) },
        (40 << 8) | CODE_DONE
    );
    assert_eq!(regs[1], 0x1111_2223);
    regs[0] = 0x104; // misaligned -> handback op 0
    assert_eq!(
        unsafe { compiler.call_block(atom_blk.func, &mut ctx, 40) },
        (40 << 8) | 0
    );
    regs[0] = 0x1_0000_0100; // >= 4 GiB -> handback op 0
    regs[1] = 0;
    assert_eq!(
        unsafe { compiler.call_block(atom_blk.func, &mut ctx, 40) },
        (40 << 8) | 0
    );
    assert_eq!(regs[1], 0);
}

#[test]
fn sw_dtlb_3c_intra_member_same_base_cache_v2() {
    // Test Approach 3C in a `!is_hw_mmu` `v2` region:
    // Member 0 does:
    //   r0 = *(u64*)[X0 + 0]     (base X0 read #1 -> leader refill)
    //   r1 = *(u64*)[X0 + 8]     (base X0 read #2 -> 3-insn cache hit!)
    //   r2 = *(u64*)[X1 + 0]     (base X1 read #1 -> count 1, direct translate, no thrash!)
    //   r3 = *(u64*)[X0 + 4096]  (base X0 read #3 -> 4 KiB crossing refill, 0 false hand-backs!)
    //   *(u64*)[X2 + 0] = r0 + r1 (base X2 write #1 -> leader refill)
    //   *(u64*)[X2 + 8] = r2 + r3 (base X2 write #2 -> 3-insn cache hit!)
    //   goto 0x4000_9000
    let imms = [8u64, 4096u64, 0x4000_9000u64];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),    // 0: X0
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),    // 1: X1
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),    // 2: X2
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),     // 3: 8
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),     // 4: 4096
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),      // 5: [X0 + 0]
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),             // 6: X0 + 8
        wi(IrOp::MemLoad, IrTy::I64, 1, 6, NO_VAL, NO_VAL, 3),      // 7: [X0 + 8]
        wi(IrOp::MemLoad, IrTy::I64, 2, 1, NO_VAL, NO_VAL, 3),      // 8: [X1 + 0]
        wi(IrOp::Add64, IrTy::I64, 0, 0, 4, NO_VAL, 0),             // 9: X0 + 4096
        wi(IrOp::MemLoad, IrTy::I64, 3, 9, NO_VAL, NO_VAL, 3),      // 10: [X0 + 4096]
        wi(IrOp::Add64, IrTy::I64, 0, 5, 7, NO_VAL, 0),             // 11: r0 + r1
        wi(IrOp::Add64, IrTy::I64, 0, 8, 10, NO_VAL, 0),            // 12: r2 + r3
        wi(IrOp::MemStore, IrTy::Void, 4, 2, 11, NO_VAL, 3),        // 13: [X2 + 0] = r0+r1
        wi(IrOp::Add64, IrTy::I64, 0, 2, 3, NO_VAL, 0),             // 14: X2 + 8
        wi(IrOp::MemStore, IrTy::Void, 5, 14, 12, NO_VAL, 3),       // 15: [X2 + 8] = r2+r3
        wi(IrOp::TermGoto, IrTy::Void, 6, NO_VAL, NO_VAL, NO_VAL, 2),
    ];
    let v2_bytes = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM | FLAG_MEM32,
        &[(&imms, &insts, 0x4000_0000, 0x20, 7)],
    );

    // Verify BuildOpts::sw_same_base_cache gating:
    // - default (`false`) skips 3C same-base page cache (fewer blocks for fast Tier-0),
    // - `true` enables 3C same-base page cache (more blocks with fast same-page hit checks).
    let (f_no3c, _) = build_clif_region_v2_with_opts(
        &v2_bytes,
        0,
        CallConv::Tail,
        BuildOpts {
            sw_same_base_cache: false,
            ..BuildOpts::default()
        },
        None,
    )
    .expect("build without 3C");
    let (f_3c, _) = build_clif_region_v2_with_opts(
        &v2_bytes,
        1,
        CallConv::Tail,
        BuildOpts {
            sw_same_base_cache: true,
            ..BuildOpts::default()
        },
        None,
    )
    .expect("build with 3C");
    assert!(
        f_3c.layout.blocks().count() > f_no3c.layout.blocks().count(),
        "sw_same_base_cache=true should emit 3C cache hit/refill blocks ({} vs {})",
        f_3c.layout.blocks().count(),
        f_no3c.layout.blocks().count()
    );

    // `opt_level == "speed"` enables `sw_same_base_cache: true`!
    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk = compiler.compile_kwir(&v2_bytes).expect("compile 3C v2");

    let mut mem0 = vec![0u8; 32768];
    let mut tlb_r = make_empty_tlb();
    let mut tlb_w = make_empty_tlb();

    let p_x0_0 = 0x1000_0000u64;
    let p_x0_1 = 0x1000_1000u64;
    let p_x1 = 0x2000_0000u64;
    let p_x2 = 0x3000_0000u64;
    map_tlb_page(&mut tlb_r, p_x0_0, 0x1000, false);
    map_tlb_page(&mut tlb_r, p_x0_1, 0x4000, false); // non-contiguous 4 KiB crossing!
    map_tlb_page(&mut tlb_r, p_x1, 0x2000, false);
    map_tlb_page(&mut tlb_w, p_x2, 0x3000, false);

    mem0[0x1000..0x1008].copy_from_slice(&10u64.to_le_bytes());
    mem0[0x1008..0x1010].copy_from_slice(&20u64.to_le_bytes());
    mem0[0x2000..0x2008].copy_from_slice(&100u64.to_le_bytes());
    mem0[0x4000..0x4008].copy_from_slice(&300u64.to_le_bytes());

    let mut regs = [0u64; 100];
    regs[0] = p_x0_0;
    regs[1] = p_x1;
    regs[2] = p_x2;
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
        mem0.as_mut_ptr(),
        (mem0.len() - 16) as u64,
        tlb_r.as_ptr() as *const u8,
        tlb_w.as_ptr() as *const u8,
        blk.func as usize,
    );

    let r = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    assert_eq!(r, (100 << 8) | CODE_DONE);
    assert_eq!(u64::from_le_bytes(mem0[0x3000..0x3008].try_into().unwrap()), 30);
    assert_eq!(u64::from_le_bytes(mem0[0x3008..0x3010].try_into().unwrap()), 400);

    // Unmap p_x0_1 -> must hand back cleanly at op 3 (`[X0 + 4096]`), before stores!
    mem0[0x3000..0x3010].fill(0);
    let idx_x0_1 = test_dtlb_idx(p_x0_1 >> 12);
    tlb_r[idx_x0_1].tag = u64::MAX;
    let r_miss = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    assert_eq!(r_miss, (100 << 8) | 3);
    assert_eq!(cur_val, -1);
    assert_eq!(u64::from_le_bytes(mem0[0x3000..0x3008].try_into().unwrap()), 0);
}

