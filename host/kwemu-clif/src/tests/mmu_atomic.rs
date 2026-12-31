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
    assert_eq!(
        std::mem::offset_of!(NativeCtx, cold_sw_probe_fn),
        CTX_COLD_SW_PROBE_FN_OFF as usize
    );
    assert_eq!(CTX_COLD_SW_PROBE_FN_OFF, 336);
    assert_eq!(
        std::mem::offset_of!(NativeCtx, cold_sw_straddle_fn),
        CTX_COLD_SW_STRADDLE_FN_OFF as usize
    );
    assert_eq!(CTX_COLD_SW_STRADDLE_FN_OFF, 344);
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
    // Test Approach 3C in a `!is_hw_mmu` `v2` region alongside dual-base coalescing:
    // Member 0 does:
    //   r0 = *(u64*)[X0 + 0]     (base X0 coalesced cluster leader)
    //   r1 = *(u64*)[X0 + 8]     (base X0 coalesced skip)
    //   r2 = *(u64*)[X1 + 0]     (base X1 read #1 -> count 1, direct translate, no thrash!)
    //   r4 = *(u64*)[X0 + 256]   (base X0 uncoalesced Normal #1 -> 3C ColdInit refill)
    //   r3 = *(u64*)[X0 + 4096]  (base X0 uncoalesced Normal #2 -> 3C 4 KiB crossing refill, 0 false hand-backs!)
    //   *(u64*)[X2 + 0] = r0 + r1 + r4 (base X2 write coalesced leader)
    //   *(u64*)[X2 + 8] = r2 + r3      (base X2 write coalesced skip)
    //   goto 0x4000_9000
    let imms = [8u64, 4096u64, 0x4000_9000u64, 256u64];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),    // 0: X0
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),    // 1: X1
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),    // 2: X2
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),     // 3: 8
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),     // 4: 4096
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3),     // 5: 256
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),      // 6: [X0 + 0]
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),             // 7: X0 + 8
        wi(IrOp::MemLoad, IrTy::I64, 1, 7, NO_VAL, NO_VAL, 3),      // 8: [X0 + 8]
        wi(IrOp::MemLoad, IrTy::I64, 2, 1, NO_VAL, NO_VAL, 3),      // 9: [X1 + 0]
        wi(IrOp::Add64, IrTy::I64, 0, 0, 5, NO_VAL, 0),             // 10: X0 + 256
        wi(IrOp::MemLoad, IrTy::I64, 6, 10, NO_VAL, NO_VAL, 3),     // 11: [X0 + 256] (3C Normal #1)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 4, NO_VAL, 0),             // 12: X0 + 4096
        wi(IrOp::MemLoad, IrTy::I64, 3, 12, NO_VAL, NO_VAL, 3),     // 13: [X0 + 4096] (3C Normal #2)
        wi(IrOp::Add64, IrTy::I64, 0, 6, 8, NO_VAL, 0),             // 14: r0 + r1
        wi(IrOp::Add64, IrTy::I64, 0, 14, 11, NO_VAL, 0),           // 15: r0 + r1 + r4
        wi(IrOp::Add64, IrTy::I64, 0, 9, 13, NO_VAL, 0),            // 16: r2 + r3
        wi(IrOp::MemStore, IrTy::Void, 4, 2, 15, NO_VAL, 3),        // 17: [X2 + 0] = r0+r1+r4
        wi(IrOp::Add64, IrTy::I64, 0, 2, 3, NO_VAL, 0),             // 18: X2 + 8
        wi(IrOp::MemStore, IrTy::Void, 5, 18, 16, NO_VAL, 3),       // 19: [X2 + 8] = r2+r3
        wi(IrOp::TermGoto, IrTy::Void, 7, NO_VAL, NO_VAL, NO_VAL, 2),
    ];
    let v2_bytes = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM | FLAG_MEM32,
        &[(&imms, &insts, 0x4000_0000, 0x20, 8)],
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

#[test]
fn sw_dtlb_span_coalescing_rr_ww_and_span_caps() {
    // 1. Same-base R-R ([SP, #0/#8/#16/#24]) and W-W ([X1, #0/#8/#16]) coalescing:
    //    4 loads off SP -> 1 tlb_r lookup (span 32);
    //    3 stores off X1 -> 1 tlb_w lookup (span 24).
    //    Verify CLIF has ONLY 2 D-TLB hashes (1 per cluster, NOT 7) in BOTH Tier-0 and Tier-1,
    //    and executes with exact memory values for both v1 and v2, mem32 and mem64!
    let imms = [8u64, 16u64, 24u64, 0x4000_9000u64];
    let insts = [
        wi(IrOp::GetX, IrTy::I64, SLOT_SP, NO_VAL, NO_VAL, NO_VAL, 0), // 0: SP
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),       // 1: X1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 2: 8
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),        // 3: 16
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),        // 4: 24
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),         // 5: [SP, #0]  (op 0, R leader)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 2, NO_VAL, 0),                // 6: SP + 8
        wi(IrOp::MemLoad, IrTy::I64, 1, 6, NO_VAL, NO_VAL, 3),         // 7: [SP, #8]  (op 1, R skip)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),                // 8: SP + 16
        wi(IrOp::MemLoad, IrTy::I64, 2, 8, NO_VAL, NO_VAL, 3),         // 9: [SP, #16] (op 2, R skip)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 4, NO_VAL, 0),                // 10: SP + 24
        wi(IrOp::MemLoad, IrTy::I64, 3, 10, NO_VAL, NO_VAL, 3),        // 11: [SP, #24] (op 3, R skip)
        wi(IrOp::Add64, IrTy::I64, 0, 5, 7, NO_VAL, 0),                // 12: r0 + r1
        wi(IrOp::Add64, IrTy::I64, 0, 9, 11, NO_VAL, 0),               // 13: r2 + r3
        wi(IrOp::Add64, IrTy::I64, 0, 12, 13, NO_VAL, 0),              // 14: sum
        wi(IrOp::MemStore, IrTy::Void, 4, 1, 12, NO_VAL, 3),           // 15: [X1, #0]  (op 4, W leader)
        wi(IrOp::Add64, IrTy::I64, 0, 1, 2, NO_VAL, 0),                // 16: X1 + 8
        wi(IrOp::MemStore, IrTy::Void, 5, 16, 13, NO_VAL, 3),          // 17: [X1, #8]  (op 5, W skip)
        wi(IrOp::Add64, IrTy::I64, 0, 1, 3, NO_VAL, 0),                // 18: X1 + 16
        wi(IrOp::MemStore, IrTy::Void, 6, 18, 14, NO_VAL, 3),          // 19: [X1, #16] (op 6, W skip)
        wi(IrOp::SetX, IrTy::Void, 2, 14, NO_VAL, NO_VAL, 0),          // 20: X2 = sum
        wi(IrOp::TermGoto, IrTy::Void, 7, NO_VAL, NO_VAL, NO_VAL, 3),
    ];

    for is_mem32 in [false, true] {
        let mflags = FLAG_HAS_MEM | if is_mem32 { FLAG_MEM32 } else { 0 };
        let v1_bytes = encode_test_wire(&insts, &imms, 0x4000_0000, 0, 8, mflags);
        let v2_bytes = encode_test_region_v2(
            FLAG_RO_SEALED | mflags,
            &[(&imms, &insts, 0x4000_0000, 0x20, 8)],
        );

        for sw_same_base_cache in [false, true] {
            let opts = BuildOpts {
                sw_same_base_cache,
                ..BuildOpts::default()
            };
            let (f1, _) = build_clif_function_with_opts(&v1_bytes, 0, CallConv::Tail, opts, None)
                .expect("build v1 coalesced");
            let ir1 = f1.display().to_string();
            assert_eq!(
                ir1.matches("iconst.i64 0x0003_fff0").count(),
                2,
                "v1 (mem32={is_mem32}, 3c={sw_same_base_cache}) must emit 2 hot coalesced D-TLB hashes (cold straddles outlined), not 7:\n{ir1}"
            );
            assert_eq!(
                ir1.matches("call_indirect").count(),
                2,
                "v1 must emit 2 outlined cold_sw_straddle_fn calls:\n{ir1}"
            );

            let (f2, _) =
                build_clif_region_v2_with_opts(&v2_bytes, 1, CallConv::Tail, opts, None)
                    .expect("build v2 coalesced");
            let ir2 = f2.display().to_string();
            assert_eq!(
                ir2.matches("iconst.i64 0x0003_fff0").count(),
                2,
                "v2 (mem32={is_mem32}, 3c={sw_same_base_cache}) must emit 2 hot coalesced D-TLB hashes (cold straddles outlined), not 7:\n{ir2}"
            );
            assert_eq!(
                ir2.matches("call_indirect").count(),
                2,
                "v2 must emit 2 outlined cold_sw_straddle_fn calls:\n{ir2}"
            );
        }

        for opt_level in ["none", "speed"] {
            let mut compiler = NativeJitCompiler::new(opt_level).expect("init compiler");
            for (kind, wire_bytes) in [("v1", &v1_bytes), ("v2", &v2_bytes)] {
                let blk = compiler.compile_kwir(wire_bytes).expect("compile");
                let mut mem0 = vec![0u8; 32768];
                let mut tlb_r = make_empty_tlb();
                let mut tlb_w = make_empty_tlb();

                let sp_page = 0x1000_0000u64;
                let x1_page = 0x2000_0000u64;
                map_tlb_page(&mut tlb_r, sp_page, 0x1000, false);
                map_tlb_page(&mut tlb_w, x1_page, 0x3000, false);

                mem0[0x1020..0x1028].copy_from_slice(&11u64.to_le_bytes());
                mem0[0x1028..0x1030].copy_from_slice(&22u64.to_le_bytes());
                mem0[0x1030..0x1038].copy_from_slice(&33u64.to_le_bytes());
                mem0[0x1038..0x1040].copy_from_slice(&44u64.to_le_bytes());

                let mut regs = [0u64; 100];
                regs[SLOT_SP as usize] = sp_page + 0x20;
                regs[1] = x1_page + 0x40;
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

                let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
                assert_eq!(
                    ret,
                    (100 << 8) | CODE_DONE,
                    "{kind} opt={opt_level} mem32={is_mem32} failed"
                );
                assert_eq!(regs[2], 110);
                assert_eq!(u64::from_le_bytes(mem0[0x3040..0x3048].try_into().unwrap()), 33);
                assert_eq!(u64::from_le_bytes(mem0[0x3048..0x3050].try_into().unwrap()), 77);
                assert_eq!(u64::from_le_bytes(mem0[0x3050..0x3058].try_into().unwrap()), 110);
            }
        }
    }

    // 2. Verify SP/FP 256B cap vs general GPR 64B cap + descending-offset leader (cur_off != min_off):
    //    - [SP, #248] then [SP, #0] -> span = 256 <= 256 -> 1 coalesced cluster (2 hash consts: 1 hot + 1 cold)
    //    - [X1, #0] then [X1, #64] -> span = 72 > 64 -> 2 uncoalesced Normal lookups (2 hash consts)
    //    - [X2, #56] then [X2, #0] -> span = 64 <= 64 -> 1 coalesced cluster (2 hash consts: 1 hot + 1 cold)
    let cap_imms = [248u64, 64u64, 56u64, 0x4000_9000u64];
    let cap_insts = [
        wi(IrOp::GetX, IrTy::I64, SLOT_SP, NO_VAL, NO_VAL, NO_VAL, 0), // 0: SP
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),       // 1: X1
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),       // 2: X2
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 3: 248
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),        // 4: 64
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),        // 5: 56
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),                // 6: SP + 248
        wi(IrOp::MemLoad, IrTy::I64, 0, 6, NO_VAL, NO_VAL, 3),         // 7: [SP, #248] (leader, min_off=0, span=256)
        wi(IrOp::MemLoad, IrTy::I64, 1, 0, NO_VAL, NO_VAL, 3),         // 8: [SP, #0]  (skip)
        wi(IrOp::MemLoad, IrTy::I64, 2, 1, NO_VAL, NO_VAL, 3),         // 9: [X1, #0]  (normal, span 72 > 64)
        wi(IrOp::Add64, IrTy::I64, 0, 1, 4, NO_VAL, 0),                // 10: X1 + 64
        wi(IrOp::MemLoad, IrTy::I64, 3, 10, NO_VAL, NO_VAL, 3),        // 11: [X1, #64] (normal)
        wi(IrOp::Add64, IrTy::I64, 0, 2, 5, NO_VAL, 0),                // 12: X2 + 56
        wi(IrOp::MemLoad, IrTy::I64, 4, 12, NO_VAL, NO_VAL, 3),        // 13: [X2, #56] (leader, min_off=0, span=64)
        wi(IrOp::MemLoad, IrTy::I64, 5, 2, NO_VAL, NO_VAL, 3),         // 14: [X2, #0]  (skip)
        wi(IrOp::Add64, IrTy::I64, 0, 7, 8, NO_VAL, 0),                // 15
        wi(IrOp::Add64, IrTy::I64, 0, 9, 11, NO_VAL, 0),               // 16
        wi(IrOp::Add64, IrTy::I64, 0, 13, 14, NO_VAL, 0),              // 17
        wi(IrOp::Add64, IrTy::I64, 0, 15, 16, NO_VAL, 0),              // 18
        wi(IrOp::Add64, IrTy::I64, 0, 18, 17, NO_VAL, 0),              // 19
        wi(IrOp::SetX, IrTy::Void, 3, 19, NO_VAL, NO_VAL, 0),          // 20: X3 = total
        wi(IrOp::TermGoto, IrTy::Void, 6, NO_VAL, NO_VAL, NO_VAL, 3),
    ];
    let cap_bytes = encode_test_wire(&cap_insts, &cap_imms, 0x4000_0000, 0, 7, FLAG_HAS_MEM | FLAG_MEM32);
    let (f_cap, _) = build_clif_function(&cap_bytes, 0, CallConv::Tail).expect("build cap clif");
    let ir_cap = f_cap.display().to_string();
    assert_eq!(
        ir_cap.matches("iconst.i64 0x0003_fff0").count(),
        4,
        "expected 1 (SP 256B hot) + 2 (X1 72B uncoalesced) + 1 (X2 64B hot) = 4 hash consts (cold straddles outlined):\n{ir_cap}"
    );
    assert_eq!(
        ir_cap.matches("call_indirect").count(),
        2,
        "expected 2 outlined cold_sw_straddle_fn calls (SP + X2):\n{ir_cap}"
    );

    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    let cap_blk = compiler.compile_kwir(&cap_bytes).expect("compile cap");
    let mut mem0 = vec![0u8; 20480];
    let mut tlb_r = make_empty_tlb();
    let tlb_w = make_empty_tlb();
    let page0 = 0x1000_0000u64;
    let page1 = 0x1000_1000u64;
    map_tlb_page(&mut tlb_r, page0, 0x1000, false);
    map_tlb_page(&mut tlb_r, page1, 0x4000, false); // non-contiguous page1!
    mem0[0x1000..0x1008].copy_from_slice(&1u64.to_le_bytes());
    mem0[0x10f8..0x1100].copy_from_slice(&2u64.to_le_bytes());
    mem0[0x1200..0x1208].copy_from_slice(&4u64.to_le_bytes());
    mem0[0x1240..0x1248].copy_from_slice(&8u64.to_le_bytes());
    mem0[0x1300..0x1308].copy_from_slice(&16u64.to_le_bytes());
    mem0[0x1338..0x1340].copy_from_slice(&32u64.to_le_bytes());
    let mut regs = [0u64; 100];
    regs[SLOT_SP as usize] = page0;
    regs[1] = page0 + 0x200;
    regs[2] = page0 + 0x300;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        mem0_ptr: mem0.as_mut_ptr(),
        mem0_safe_limit: (mem0.len() - 16) as u64,
        tlb_r_ptr: tlb_r.as_ptr() as *const u8,
        tlb_w_ptr: tlb_w.as_ptr() as *const u8,
        ..Default::default()
    };
    let r = unsafe { compiler.call_block(cap_blk.func, &mut ctx, 50) };
    assert_eq!(r, (50 << 8) | CODE_DONE);
    assert_eq!(regs[3], 1 + 2 + 4 + 8 + 16 + 32);

    // Descending-offset leader across NON-CONTIGUOUS 4 KiB pages:
    // SP = page0 + 0xf80 -> [SP, #0] is on page0 (0x1f80), [SP, #248] is on page1 (0x4078)!
    mem0[0x1f80..0x1f88].copy_from_slice(&100u64.to_le_bytes());
    mem0[0x4078..0x4080].copy_from_slice(&200u64.to_le_bytes());
    regs[SLOT_SP as usize] = page0 + 0xf80;
    let r_strad = unsafe { compiler.call_block(cap_blk.func, &mut ctx, 50) };
    assert_eq!(r_strad, (50 << 8) | CODE_DONE, "descending non-contiguous 2-page straddle must execute natively");
    assert_eq!(regs[3], 100 + 200 + 4 + 8 + 16 + 32);
}

#[test]
fn sw_dtlb_span_coalescing_strict_rw_separation_and_smc_code_flag() {
    // R-vs-W strict separation:
    //   op 0: r0 = *(u64*)[X1, #0]    (R cluster leader, span 16)
    //   op 1: r1 = *(u64*)[X1, #8]    (R cluster skip)
    //   op 2: *(u64*)[X1, #16] = r0   (W cluster leader, span 16 — MUST check tlb_w!)
    //   op 3: *(u64*)[X1, #24] = r1   (W cluster skip)
    // Also test single R followed by single W ([X1, #0] R then [X1, #8] W).
    let imms = [8u64, 16u64, 24u64, 0x4000_9000u64];
    let insts_rw = [
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),  // 0: X1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),   // 1: 8
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),    // 2: [X1, #0] (op 0, R)
        wi(IrOp::SetX, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),      // 3: X2 = r0
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),           // 4: X1 + 8
        wi(IrOp::MemStore, IrTy::Void, 1, 4, 2, NO_VAL, 3),       // 5: [X1, #8] = r0 (op 1, W)
        wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 3),
    ];
    let bytes_rw = encode_test_wire(&insts_rw, &imms, 0x4000_0000, 0, 3, FLAG_HAS_MEM | FLAG_MEM32);
    let (f_rw, _) = build_clif_function(&bytes_rw, 0, CallConv::Tail).expect("build rw clif");
    let ir_rw = f_rw.display().to_string();
    assert_eq!(
        ir_rw.matches("iconst.i64 0x0003_fff0").count(),
        2,
        "R followed by W on same base MUST NOT coalesce into 1 lookup:\n{ir_rw}"
    );

    let insts_rrww = [
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),  // 0: X1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),   // 1: 8
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),   // 2: 16
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),   // 3: 24
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),    // 4: [X1, #0]  (op 0, R leader)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),           // 5: X1 + 8
        wi(IrOp::MemLoad, IrTy::I64, 1, 5, NO_VAL, NO_VAL, 3),    // 6: [X1, #8]  (op 1, R skip)
        wi(IrOp::SetX, IrTy::Void, 2, 4, NO_VAL, NO_VAL, 0),      // 7: X2 = r0
        wi(IrOp::SetX, IrTy::Void, 3, 6, NO_VAL, NO_VAL, 0),      // 8: X3 = r1
        wi(IrOp::Add64, IrTy::I64, 0, 0, 2, NO_VAL, 0),           // 9: X1 + 16
        wi(IrOp::MemStore, IrTy::Void, 2, 9, 4, NO_VAL, 3),       // 10: [X1, #16] (op 2, W leader)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),           // 11: X1 + 24
        wi(IrOp::MemStore, IrTy::Void, 3, 11, 6, NO_VAL, 3),      // 12: [X1, #24] (op 3, W skip)
        wi(IrOp::TermGoto, IrTy::Void, 4, NO_VAL, NO_VAL, NO_VAL, 3),
    ];
    let bytes_rrww =
        encode_test_wire(&insts_rrww, &imms, 0x4000_0000, 0, 5, FLAG_HAS_MEM | FLAG_MEM32);
    let (f_rrww, _) = build_clif_function(&bytes_rrww, 1, CallConv::Tail).expect("build rrww clif");
    let ir_rrww = f_rrww.display().to_string();
    assert_eq!(
        ir_rrww.matches("iconst.i64 0x0003_fff0").count(),
        2,
        "RR+WW on same base must coalesce into 2 separate clusters (2 hot hashes; cold straddles outlined):\n{ir_rrww}"
    );
    assert_eq!(
        ir_rrww.matches("call_indirect").count(),
        2,
        "RR+WW must emit 2 outlined cold_sw_straddle_fn calls:\n{ir_rrww}"
    );

    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk_rw = compiler.compile_kwir(&bytes_rw).expect("compile rw");
    let blk_rrww = compiler.compile_kwir(&bytes_rrww).expect("compile rrww");

    let mut mem0 = vec![0u8; 16384];
    let mut tlb_r = make_empty_tlb();
    let mut tlb_w = make_empty_tlb();
    let page = 0x1000_0000u64;
    // Map page cleanly in tlb_r, and with SMC code_flag (bit 63) set in tlb_w!
    map_tlb_page(&mut tlb_r, page, 0x1000, false);
    map_tlb_page(&mut tlb_w, page, 0x1000, true);
    mem0[0x1000..0x1008].copy_from_slice(&0xaaaa_1111u64.to_le_bytes());
    mem0[0x1008..0x1010].copy_from_slice(&0xbbbb_2222u64.to_le_bytes());

    let mut regs = [0u64; 100];
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        mem0_ptr: mem0.as_mut_ptr(),
        mem0_safe_limit: (mem0.len() - 16) as u64,
        tlb_r_ptr: tlb_r.as_ptr() as *const u8,
        tlb_w_ptr: tlb_w.as_ptr() as *const u8,
        ..Default::default()
    };

    // Single R + single W: R succeeds (X2 updated), W traps on SMC code_flag at op 1!
    regs[1] = page;
    regs[2] = 0;
    let r1 = unsafe { compiler.call_block(blk_rw.func, &mut ctx, 50) };
    assert_eq!(r1, (50 << 8) | 1, "write must hand back on SMC code_flag at op 1");
    assert_eq!(regs[2], 0xaaaa_1111);
    assert_eq!(
        u64::from_le_bytes(mem0[0x1008..0x1010].try_into().unwrap()),
        0xbbbb_2222,
        "SMC-protected memory must NOT be modified"
    );

    // RR + WW: R-cluster succeeds (X2/X3 updated), W-cluster traps on SMC code_flag at op 2!
    regs[1] = page;
    regs[2] = 0;
    regs[3] = 0;
    let r2 = unsafe { compiler.call_block(blk_rrww.func, &mut ctx, 50) };
    assert_eq!(r2, (50 << 8) | 2, "W-cluster must hand back on SMC code_flag at op 2");
    assert_eq!(regs[2], 0xaaaa_1111);
    assert_eq!(regs[3], 0xbbbb_2222);
    assert_eq!(u64::from_le_bytes(mem0[0x1010..0x1018].try_into().unwrap()), 0);
    assert_eq!(u64::from_le_bytes(mem0[0x1018..0x1020].try_into().unwrap()), 0);
}

#[test]
fn sw_dtlb_span_coalescing_straddle_u64_wrap_and_mem0_safe_limit() {
    // Cluster of two 8B stores ([X1, #0] and [X1, #8], span = 16) and
    // cluster of two 8B stores off SP ([SP, #0] and [SP, #56], span = 64).
    let imms16 = [8u64, 0x4000_9000u64];
    let insts16 = [
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),  // 0: X1
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),  // 1: X2 (val0)
        wi(IrOp::GetX, IrTy::I64, 3, NO_VAL, NO_VAL, NO_VAL, 0),  // 2: X3 (val1)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),   // 3: 8
        wi(IrOp::MemStore, IrTy::Void, 5, 0, 1, NO_VAL, 3),       // 4: [X1, #0] (op 5, leader)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),           // 5: X1 + 8
        wi(IrOp::MemStore, IrTy::Void, 6, 5, 2, NO_VAL, 3),       // 6: [X1, #8] (op 6, skip)
        wi(IrOp::TermGoto, IrTy::Void, 7, NO_VAL, NO_VAL, NO_VAL, 1),
    ];

    let imms64 = [56u64, 0x4000_9000u64];
    let insts64 = [
        wi(IrOp::GetX, IrTy::I64, SLOT_SP, NO_VAL, NO_VAL, NO_VAL, 0), // 0: SP
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),       // 1: X2 (val0)
        wi(IrOp::GetX, IrTy::I64, 3, NO_VAL, NO_VAL, NO_VAL, 0),       // 2: X3 (val1)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 3: 56
        wi(IrOp::MemStore, IrTy::Void, 7, 0, 1, NO_VAL, 3),            // 4: [SP, #0] (op 7, leader, span 64)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),                // 5: SP + 56
        wi(IrOp::MemStore, IrTy::Void, 8, 5, 2, NO_VAL, 3),            // 6: [SP, #56] (op 8, skip)
        wi(IrOp::TermGoto, IrTy::Void, 9, NO_VAL, NO_VAL, NO_VAL, 1),
    ];

    for is_mem32 in [false, true] {
        let mflags = FLAG_HAS_MEM | if is_mem32 { FLAG_MEM32 } else { 0 };
        let bytes16 = encode_test_wire(&insts16, &imms16, 0x4000_0000, 0, 8, mflags);
        let bytes64 = encode_test_wire(&insts64, &imms64, 0x4000_0000, 0, 10, mflags);

        let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
        let blk16 = compiler.compile_kwir(&bytes16).expect("compile span16");
        let blk64 = compiler.compile_kwir(&bytes64).expect("compile span64");

        let mut mem0 = vec![0u8; 20480];
        let mut tlb_r = make_empty_tlb();
        let mut tlb_w = make_empty_tlb();

        // Map guest pages 0x1000 -> phys 0x1000 and 0x2000 -> phys 0x4000 (NON-CONTIGUOUS in mem0!).
        map_tlb_page(&mut tlb_w, 0x1000, 0x1000, false);
        map_tlb_page(&mut tlb_w, 0x2000, 0x4000, false);
        // Map BOTH top page (0xffff_ffff_ffff_f000) and page 0 (0x0) for u64::MAX wrap test!
        map_tlb_page(&mut tlb_w, 0xffff_ffff_ffff_f000, 0x3000, false);
        map_tlb_page(&mut tlb_w, 0x0, 0x0, false);
        let _ = &mut tlb_r;

        let mut regs = [0u64; 100];
        regs[2] = 0xdead_beef_0000_0001;
        regs[3] = 0xdead_beef_0000_0002;
        let mut ctx = NativeCtx {
            x_ptr: regs.as_mut_ptr() as *mut u8,
            mem0_ptr: mem0.as_mut_ptr(),
            mem0_safe_limit: (mem0.len() - 16) as u64,
            tlb_r_ptr: tlb_r.as_ptr() as *const u8,
            tlb_w_ptr: tlb_w.as_ptr() as *const u8,
            ..Default::default()
        };

        // Case 3A: Aligned cross-4KiB straddle across NON-CONTIGUOUS mem0 frames
        // (`va_lo = 0x1ff8`, span 16 -> `[0x1ff8]` in phys 0x1ff8, `[0x2000]` in phys 0x4000)
        // MUST execute natively with ZERO handback and write to BOTH distinct frames!
        regs[1] = 0x1ff8;
        let r_straddle_ok = unsafe { compiler.call_block(blk16.func, &mut ctx, 50) };
        assert_eq!(
            r_straddle_ok,
            (50 << 8) | CODE_DONE,
            "mem32={is_mem32} aligned non-contiguous 2-page straddle must execute natively"
        );
        assert_eq!(
            u64::from_le_bytes(mem0[0x1ff8..0x2000].try_into().unwrap()),
            0xdead_beef_0000_0001
        );
        assert_eq!(
            u64::from_le_bytes(mem0[0x4000..0x4008].try_into().unwrap()),
            0xdead_beef_0000_0002
        );
        // Contiguous phys 0x2000 must remain untouched (proving dual-base used page1's phys 0x4000!)
        assert_eq!(u64::from_le_bytes(mem0[0x2000..0x2008].try_into().unwrap()), 0);

        // Case 3B: Misaligned individual 8B store straddling NON-CONTIGUOUS frames (`va_lo = 0x1ffc`)
        // MUST reject and hand back cleanly at leader op 5 with ZERO writes!
        mem0[0x1ff8..0x2000].fill(0);
        mem0[0x4000..0x4010].fill(0);
        regs[1] = 0x1ffc;
        let r_misaligned = unsafe { compiler.call_block(blk16.func, &mut ctx, 50) };
        assert_eq!(
            r_misaligned,
            (50 << 8) | 5,
            "mem32={is_mem32} misaligned non-contiguous straddle must hand back at leader op 5"
        );
        assert_eq!(u64::from_le_bytes(mem0[0x1ff8..0x2000].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(mem0[0x4000..0x4008].try_into().unwrap()), 0);

        // Case 3C: Page 1 SMC `code_flag` (bit 63) during aligned straddle
        // MUST reject and hand back cleanly at leader op 5 with ZERO writes!
        map_tlb_page(&mut tlb_w, 0x2000, 0x4000, true);
        regs[1] = 0x1ff8;
        let r_smc_p1 = unsafe { compiler.call_block(blk16.func, &mut ctx, 50) };
        assert_eq!(
            r_smc_p1,
            (50 << 8) | 5,
            "mem32={is_mem32} SMC code_flag on page 1 must hand back at leader op 5"
        );
        assert_eq!(u64::from_le_bytes(mem0[0x1ff8..0x2000].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(mem0[0x4000..0x4008].try_into().unwrap()), 0);

        // Restore clean non-contiguous page 1 for subsequent tests.
        map_tlb_page(&mut tlb_w, 0x2000, 0x4000, false);

        // Exact end of page (`va_lo = 0x1ff0`, span 16 -> `0x1ff0..0x2000`) -> succeeds on fast path!
        regs[1] = 0x1ff0;
        let r_edge = unsafe { compiler.call_block(blk16.func, &mut ctx, 50) };
        assert_eq!(r_edge, (50 << 8) | CODE_DONE);
        assert_eq!(
            u64::from_le_bytes(mem0[0x1ff0..0x1ff8].try_into().unwrap()),
            0xdead_beef_0000_0001
        );
        assert_eq!(
            u64::from_le_bytes(mem0[0x1ff8..0x2000].try_into().unwrap()),
            0xdead_beef_0000_0002
        );

        // Case 4: `u64::MAX` wrap-around (`va_lo = u64::MAX - 7`, span 16 -> wraps to page 0)
        // MUST reject and hand back cleanly at leader.op_k (5) with ZERO memory modified!
        regs[1] = u64::MAX - 7;
        let r_wrap = unsafe { compiler.call_block(blk16.func, &mut ctx, 50) };
        assert_eq!(
            r_wrap,
            (50 << 8) | 5,
            "mem32={is_mem32} u64::MAX wrap must hand back at leader op 5"
        );
        assert_eq!(u64::from_le_bytes(mem0[0x3ff8..0x4000].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(mem0[0x0000..0x0008].try_into().unwrap()), 0);

        // Case 5: `mem0_safe_limit` boundary check for span = 64 (`span - 16 = 48`):
        // Map `sp_page` (0x1000) -> host_off = 0x1000, `SP = 0x1fc0` (`host_off = 0x1fc0`).
        // - If `mem0_safe_limit = 0x1fc0 + 47` (1 byte too small for span 64): MUST hand back at leader op 7 with ZERO writes!
        // - If `mem0_safe_limit = 0x1fc0 + 48` (exact fit: `host_off + 64 == mem0_safe_limit + 16`):
        //   MUST succeed and write both `[SP, #0]` and `[SP, #56]`!
        mem0[0x1fc0..0x2000].fill(0);
        regs[SLOT_SP as usize] = 0x1fc0;
        ctx.mem0_safe_limit = 0x1fc0 + 47;
        let r_oob = unsafe { compiler.call_block(blk64.func, &mut ctx, 50) };
        assert_eq!(
            r_oob,
            (50 << 8) | 7,
            "mem32={is_mem32} host_off + (span - 16) > mem0_safe_limit must hand back at leader op 7"
        );
        assert_eq!(u64::from_le_bytes(mem0[0x1fc0..0x1fc8].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(mem0[0x1ff8..0x2000].try_into().unwrap()), 0);

        // Case 5B: 64B aligned non-contiguous straddle (`SP = 0x1fc8`, spans `0x1fc8..0x2008`
        // -> `[SP, #0]` in phys 0x1fc8, `[SP, #56]` in phys 0x4000!) MUST execute natively!
        mem0[0x1fc8..0x1fd0].fill(0);
        mem0[0x4000..0x4008].fill(0);
        ctx.mem0_safe_limit = (mem0.len() - 16) as u64;
        regs[SLOT_SP as usize] = 0x1fc8;
        let r_straddle64 = unsafe { compiler.call_block(blk64.func, &mut ctx, 50) };
        assert_eq!(
            r_straddle64,
            (50 << 8) | CODE_DONE,
            "mem32={is_mem32} 64B aligned non-contiguous straddle must execute natively"
        );
        assert_eq!(
            u64::from_le_bytes(mem0[0x1fc8..0x1fd0].try_into().unwrap()),
            0xdead_beef_0000_0001
        );
        assert_eq!(
            u64::from_le_bytes(mem0[0x4000..0x4008].try_into().unwrap()),
            0xdead_beef_0000_0002
        );

        // Case 5C: Unmapped page 1 during 64B straddle MUST hand back cleanly at leader op 7!
        mem0[0x1fc8..0x1fd0].fill(0);
        mem0[0x4000..0x4008].fill(0);
        tlb_w[test_dtlb_idx(0x2000 >> 12)].tag = u64::MAX;
        let r_unmapped64 = unsafe { compiler.call_block(blk64.func, &mut ctx, 50) };
        assert_eq!(
            r_unmapped64,
            (50 << 8) | 7,
            "mem32={is_mem32} unmapped page 1 on 64B straddle must hand back at leader op 7"
        );
        assert_eq!(u64::from_le_bytes(mem0[0x1fc8..0x1fd0].try_into().unwrap()), 0);

        // Exact `mem0_safe_limit = 0x1fc0 + 48` -> succeeds on fast path!
        regs[SLOT_SP as usize] = 0x1fc0;
        ctx.mem0_safe_limit = 0x1fc0 + 48;
        let r_ok64 = unsafe { compiler.call_block(blk64.func, &mut ctx, 50) };
        assert_eq!(
            r_ok64,
            (50 << 8) | CODE_DONE,
            "mem32={is_mem32} exact mem0_safe_limit boundary must succeed"
        );
        assert_eq!(regs[SLOT_SP as usize], 0x1fc0);
        assert_eq!(
            u64::from_le_bytes(mem0[0x1fc0..0x1fc8].try_into().unwrap()),
            0xdead_beef_0000_0001
        );
        assert_eq!(
            u64::from_le_bytes(mem0[0x1ff8..0x2000].try_into().unwrap()),
            0xdead_beef_0000_0002
        );
    }

    // Case 6: Non-`ivPlan` SW D-TLB `v1 self_loop` with 2 same-base loads (pointer-chasing
    // linked-list loop: `val = *(u64*)[X0, #8]; X0 = *(u64*)[X0, #0]; sum += val; while X0 != 0`)
    // MUST stay on `LoopVpn` (with `sw_loop_all_cold == true`!) and NEVER dereference dummy `ctx_ptr`.
    let ll_imms = [8u64, 0x4000_0000u64, 0u64];
    let ll_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 0: X0 (node ptr)
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),  // 1: X1 (sum)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),   // 2: 8
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),    // 3: next = [X0, #0]
        wi(IrOp::Add64, IrTy::I64, 0, 0, 2, NO_VAL, 0),           // 4: X0 + 8
        wi(IrOp::MemLoad, IrTy::I64, 1, 4, NO_VAL, NO_VAL, 3),    // 5: val  = [X0, #8]
        wi(IrOp::Add64, IrTy::I64, 0, 1, 5, NO_VAL, 0),           // 6: sum + val
        wi(IrOp::SetX, IrTy::Void, 0, 3, NO_VAL, NO_VAL, 0),      // 7: X0 = next
        wi(IrOp::SetX, IrTy::Void, 1, 6, NO_VAL, NO_VAL, 0),      // 8: X1 = sum
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),   // 9: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 3, 9, NO_VAL, 0), // 10: next != 0
        {
            let mut t = wi(IrOp::TermCond, IrTy::Void, 0, 10, NO_VAL, NO_VAL, 1);
            t.fl = FL_SUB;
            t
        },
    ];
    let ll_bytes = encode_test_wire_full(
        &ll_insts,
        &ll_imms,
        0x4000_0000,
        0,
        0x14,
        0,
        5,
        FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_MEM32,
    );
    let mut ll_compiler = NativeJitCompiler::new("none").expect("init ll compiler");
    let ll_blk = ll_compiler.compile_kwir(&ll_bytes).expect("compile ll self_loop");
    let mut ll_mem0 = vec![0u8; 16384];
    let mut ll_tlb_r = make_empty_tlb();
    let ll_tlb_w = make_empty_tlb();
    let ll_page = 0x1000_0000u64;
    map_tlb_page(&mut ll_tlb_r, ll_page, 0x1000, false);
    // 3-node linked list: 0x1000 -> 0x1040 -> 0x1080 -> 0, vals 10, 20, 30
    ll_mem0[0x1000..0x1008].copy_from_slice(&(ll_page + 0x40).to_le_bytes());
    ll_mem0[0x1008..0x1010].copy_from_slice(&10u64.to_le_bytes());
    ll_mem0[0x1040..0x1048].copy_from_slice(&(ll_page + 0x80).to_le_bytes());
    ll_mem0[0x1048..0x1050].copy_from_slice(&20u64.to_le_bytes());
    ll_mem0[0x1080..0x1088].copy_from_slice(&0u64.to_le_bytes());
    ll_mem0[0x1088..0x1090].copy_from_slice(&30u64.to_le_bytes());
    let mut ll_regs = [0u64; 100];
    ll_regs[0] = ll_page;
    let mut ll_ctx = NativeCtx {
        x_ptr: ll_regs.as_mut_ptr() as *mut u8,
        mem0_ptr: ll_mem0.as_mut_ptr(),
        mem0_safe_limit: (ll_mem0.len() - 16) as u64,
        tlb_r_ptr: ll_tlb_r.as_ptr() as *const u8,
        tlb_w_ptr: ll_tlb_w.as_ptr() as *const u8,
        ..Default::default()
    };
    let ll_ret = unsafe { ll_compiler.call_block(ll_blk.func, &mut ll_ctx, 50) };
    assert_eq!(ll_ret, ((50 - 10) << 8) | CODE_DONE);
    assert_eq!(ll_regs[0], 0);
    assert_eq!(ll_regs[1], 60);
}

#[test]
fn sw_dtlb_v2_loop_page_2slot_crossing_coalesced_smc_and_handback() {
    // Part A: 2-member `v2` SW D-TLB read-only loop reading heap `[X0]` (Normal,
    // bucket (R, heap)) + coalesced stack `[SP+0]`/`[SP+8]` (Coalesced span=16,
    // bucket (R, sp_fp)). All accesses are covered by the 2 `LoopPage` slots, so
    // `entry` emits ZERO `mem0_ptr`/`mem0_safe_limit`/`tlb_r_ptr`/`tlb_w_ptr` loads!
    let m0_imms = [8u64, 0x4000_0020u64];
    let m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: X0 (heap ptr)
        wi(IrOp::GetX, IrTy::I64, SLOT_SP, NO_VAL, NO_VAL, NO_VAL, 0), // 1: SP
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),       // 2: X1 (sum)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 3: 8
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),         // 4: [X0] (op 0)
        wi(IrOp::MemLoad, IrTy::I64, 1, 1, NO_VAL, NO_VAL, 3),         // 5: [SP+0] (op 1, coalesced leader)
        wi(IrOp::Add64, IrTy::I64, 0, 1, 3, NO_VAL, 0),                // 6: SP + 8
        wi(IrOp::MemLoad, IrTy::I64, 2, 6, NO_VAL, NO_VAL, 3),         // 7: [SP+8] (op 2, skip)
        wi(IrOp::Add64, IrTy::I64, 0, 2, 4, NO_VAL, 0),                // 8: sum + v_heap
        wi(IrOp::Add64, IrTy::I64, 0, 8, 5, NO_VAL, 0),                // 9: + v_sp0
        wi(IrOp::Add64, IrTy::I64, 0, 9, 7, NO_VAL, 0),                // 10: + v_sp1
        wi(IrOp::SetX, IrTy::Void, 1, 10, NO_VAL, NO_VAL, 0),          // 11: X1 = sum
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),                // 12: X0 + 8
        wi(IrOp::SetX, IrTy::Void, 0, 12, NO_VAL, NO_VAL, 0),          // 13: X0 = X0 + 8
        wi(IrOp::TermGoto, IrTy::Void, 3, NO_VAL, NO_VAL, NO_VAL, 1),  // 14: goto M1
    ];
    let m1_imms = [1u64, 0u64, 0x4000_0000u64];
    let m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),       // 0: X2 (cnt)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),        // 1: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),                // 2: cnt - 1
        wi(IrOp::SetX, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),           // 3: X2 = cnt - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),        // 4: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 2, 4, NO_VAL, 0),  // 5: cnt - 1 != 0
        wi(IrOp::TermCond, IrTy::Void, 2, 5, NO_VAL, NO_VAL, 2),       // 6: if ne goto M0 else fallthrough
    ];

    // Inspect CLIF IR: `block0` must have ZERO entry loads for `mem0_ptr` (+96),
    // `mem0_safe_limit` (+104), `tlb_r_ptr` (+112), or `tlb_w_ptr` (+120), AND
    // hot path must use 3-insn `band_imm` (`-4089` == `!0xfff | 7`) + `ishl_imm` 52!
    let ir_bytes = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM,
        &[
            (&m0_imms, &m0_insts, 0x4000_0000, 0x20, 4),
            (&m1_imms, &m1_insts, 0x4000_0020, 0x20, 3),
        ],
    );
    let (clif_fn, _) =
        build_clif_region_v2(&ir_bytes, 0, CallConv::Tail).expect("build v2 loop CLIF");
    let ir_text = clif_fn.display().to_string();
    let entry_block = ir_text
        .split("block1")
        .next()
        .expect("entry block in CLIF");
    for off in ["+96", "+104", "+112", "+120"] {
        assert!(
            !entry_block.contains(off),
            "fully LoopPage-covered v2 loop must not hoist ctx{off} in entry:\n{entry_block}"
        );
    }
    assert!(
        ir_text.contains("iconst.i64 -4089") && ir_text.contains("band "),
        "expected 3-insn power-of-2 band (!0xfff | 7 == -4089) in LoopPage fast path:\n{ir_text}"
    );
    assert!(
        ir_text.contains("iconst.i64 52") && ir_text.contains("ishl.i64 "),
        "expected sentinel-safe coalesced LoopPage fast path (ishl 52):\n{ir_text}"
    );

    for is_mem32 in [false, true] {
        for opt in ["none", "speed"] {
            let flags = FLAG_RO_SEALED | FLAG_HAS_MEM | if is_mem32 { FLAG_MEM32 } else { 0 };
            let bytes = encode_test_region_v2(
                flags,
                &[
                    (&m0_imms, &m0_insts, 0x4000_0000, 0x20, 4),
                    (&m1_imms, &m1_insts, 0x4000_0020, 0x20, 3),
                ],
            );
            let mut compiler = NativeJitCompiler::new(opt).expect("init compiler");
            let blk = compiler.compile_kwir(&bytes).expect("compile v2 loop");

            let mut mem0 = vec![0u8; 32768];
            let mut tlb_r = make_empty_tlb();
            let tlb_w = make_empty_tlb();

            let heap_p0 = if is_mem32 { 0x1010_0000u64 } else { 0x0000_0010_0010_0000u64 };
            let heap_p1 = heap_p0 + 0x1000;
            let sp_p0 = if is_mem32 { 0x2020_0000u64 } else { 0x0000_0020_0020_0000u64 };
            let sp_p1 = sp_p0 + 0x1000;
            // Non-contiguous frames in mem0!
            map_tlb_page(&mut tlb_r, heap_p0, 0x1000, false);
            map_tlb_page(&mut tlb_r, heap_p1, 0x4000, false);
            map_tlb_page(&mut tlb_r, sp_p0, 0x2000, false);
            map_tlb_page(&mut tlb_r, sp_p1, 0x5000, false);
            // Also map guest page 0 -> phys 0x6000 to verify va == PAGE_BASE_SENTINEL (0x800)!
            map_tlb_page(&mut tlb_r, 0x0, 0x6000, false);

            // Seed 4 heap qwords across heap_p0 -> heap_p1 boundary:
            mem0[0x1ff0..0x1ff8].copy_from_slice(&10u64.to_le_bytes());
            mem0[0x1ff8..0x2000].copy_from_slice(&20u64.to_le_bytes());
            mem0[0x4000..0x4008].copy_from_slice(&30u64.to_le_bytes());
            mem0[0x4008..0x4010].copy_from_slice(&40u64.to_le_bytes());
            // Seed stack qwords (both same-page at sp_p0 + 0x100 and straddling sp_p0+0xff8 / sp_p1+0):
            mem0[0x2100..0x2108].copy_from_slice(&100u64.to_le_bytes());
            mem0[0x2108..0x2110].copy_from_slice(&200u64.to_le_bytes());
            mem0[0x2ff8..0x3000].copy_from_slice(&500u64.to_le_bytes());
            mem0[0x5000..0x5008].copy_from_slice(&600u64.to_le_bytes());
            // Seed page 0 at offset 0x800 (PAGE_BASE_SENTINEL) and 0x808:
            mem0[0x6800..0x6808].copy_from_slice(&777u64.to_le_bytes());
            mem0[0x6808..0x6810].copy_from_slice(&888u64.to_le_bytes());

            let mut regs = [0u64; 100];
            let mut cur_val: i64 = 0;
            let mut cur_entry_val: u32 = 0;
            let irq = std::sync::atomic::AtomicU32::new(0);
            let mut ctx = NativeCtx {
                x_ptr: regs.as_mut_ptr() as *mut u8,
                irqp_ptr: irq.as_ptr() as *const u8,
                cur_ptr: &mut cur_val as *mut i64,
                cur_entry_ptr: &mut cur_entry_val as *mut u32,
                mem0_ptr: mem0.as_mut_ptr(),
                mem0_safe_limit: (mem0.len() - 16) as u64,
                tlb_r_ptr: tlb_r.as_ptr() as *const u8,
                tlb_w_ptr: std::ptr::null(), // read-only: tlb_w_ptr must NEVER be dereferenced!
                ..Default::default()
            };
            let _ = &tlb_w;

            // 1. Same-page stack + non-contiguous heap 4 KiB crossing (4 iterations):
            regs[0] = heap_p0 + 0xff0;
            regs[SLOT_SP as usize] = sp_p0 + 0x100;
            regs[1] = 0;
            regs[2] = 4;
            let ret1 = unsafe { compiler.call_block(blk.func, &mut ctx, 500) };
            // 4 iters: entry enters M0 (precharged), transitions: M0->M1 (3), M1->M0 (4) x3, M0->M1 (3) = 3*4 + 4*3 = 24
            assert_eq!(
                ret1,
                ((500 - 24) << 8) | CODE_DONE,
                "mem32={is_mem32} opt={opt} crossing loop failed"
            );
            assert_eq!(regs[1], (10 + 20 + 30 + 40) + 4 * (100 + 200));
            assert_eq!(regs[0], heap_p1 + 0x10);
            assert_eq!(regs[2], 0);

            // 2. Coalesced stack straddling NON-CONTIGUOUS 4 KiB frames (`sp_p0 + 0xff8` / `sp_p1 + 0`)
            //    + heap crossing simultaneously!
            regs[0] = heap_p0 + 0xff0;
            regs[SLOT_SP as usize] = sp_p0 + 0xff8;
            regs[1] = 0;
            regs[2] = 4;
            let ret2 = unsafe { compiler.call_block(blk.func, &mut ctx, 500) };
            assert_eq!(ret2, ((500 - 24) << 8) | CODE_DONE);
            assert_eq!(regs[1], (10 + 20 + 30 + 40) + 4 * (500 + 600));

            // 3. Exact `PAGE_BASE_SENTINEL` (`va == 0x800`) on BOTH `[X0]` and `[SP]`:
            //    MUST miss sentinel on iter 0, refill page 0, and read exact values!
            regs[0] = 0x800;
            regs[SLOT_SP as usize] = 0x800;
            regs[1] = 0;
            regs[2] = 2;
            let ret3 = unsafe { compiler.call_block(blk.func, &mut ctx, 500) };
            assert_eq!(ret3, ((500 - 10) << 8) | CODE_DONE);
            assert_eq!(regs[1], (777 + 888) + 2 * (777 + 888));

            // 4. Unmapped `heap_p1`: must sum 2 elements on `heap_p0`, then hand back
            //    cleanly at M0 op 0 with `cur_val == -1` and `regs[0] == heap_p1`!
            tlb_r[test_dtlb_idx(heap_p1 >> 12)].tag = u64::MAX;
            regs[0] = heap_p0 + 0xff0;
            regs[SLOT_SP as usize] = sp_p0 + 0x100;
            regs[1] = 0;
            regs[2] = 4;
            cur_val = 0;
            let ret4 = unsafe { compiler.call_block(blk.func, &mut ctx, 500) };
            // 2 full iters (M0->M1: -3, M1->M0: -4, M0->M1: -3, M1->M0: -4 = -14) then fault at M0 op 0
            assert_eq!(ret4, ((500 - 14) << 8) | 0);
            assert_eq!(cur_val, -1);
            assert_eq!(regs[0], heap_p1);
            assert_eq!(regs[1], (10 + 20) + 2 * (100 + 200));
            assert_eq!(regs[2], 2);
        }
    }

    // Part B: 2-member `v2` SW D-TLB read+write loop (`*(u64*)[X1] = *(u64*)[X0] + 1`)
    // testing separate `(R, heap)` and `(W, heap)` `LoopPage` slots, SMC `code_flag`
    // trap on write to a page already cached for read, and unaligned/straddle handling.
    let rw_m0_imms = [1u64, 8u64, 0x4000_0020u64];
    let rw_m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),      // 0: X0 (src)
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),      // 1: X1 (dst)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),       // 2: 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),       // 3: 8
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),        // 4: v = [X0] (op 0)
        wi(IrOp::Add64, IrTy::I64, 0, 4, 2, NO_VAL, 0),               // 5: v + 1
        wi(IrOp::MemStore, IrTy::Void, 1, 1, 5, NO_VAL, 3),           // 6: [X1] = v + 1 (op 1)
        wi(IrOp::Add64, IrTy::I64, 0, 0, 3, NO_VAL, 0),               // 7: X0 + 8
        wi(IrOp::SetX, IrTy::Void, 0, 7, NO_VAL, NO_VAL, 0),          // 8: X0 = X0 + 8
        wi(IrOp::Add64, IrTy::I64, 0, 1, 3, NO_VAL, 0),               // 9: X1 + 8
        wi(IrOp::SetX, IrTy::Void, 1, 9, NO_VAL, NO_VAL, 0),          // 10: X1 = X1 + 8
        wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 2), // 11: goto M1
    ];

    for is_mem32 in [false, true] {
        for opt in ["none", "speed"] {
            let flags = FLAG_RO_SEALED | FLAG_HAS_MEM | if is_mem32 { FLAG_MEM32 } else { 0 };
            let bytes = encode_test_region_v2(
                flags,
                &[
                    (&rw_m0_imms, &rw_m0_insts, 0x4000_0000, 0x20, 4),
                    (&m1_imms, &m1_insts, 0x4000_0020, 0x20, 3),
                ],
            );
            let mut compiler = NativeJitCompiler::new(opt).expect("init rw compiler");
            let blk = compiler.compile_kwir(&bytes).expect("compile rw v2 loop");

            let mut mem0 = vec![0u8; 32768];
            let mut tlb_r = make_empty_tlb();
            let mut tlb_w = make_empty_tlb();

            let src_p0 = if is_mem32 { 0x1010_0000u64 } else { 0x0000_0010_0010_0000u64 };
            let src_p1 = src_p0 + 0x1000;
            let dst_p0 = if is_mem32 { 0x3030_0000u64 } else { 0x0000_0030_0030_0000u64 };
            let dst_p1 = dst_p0 + 0x1000;
            map_tlb_page(&mut tlb_r, src_p0, 0x1000, false);
            map_tlb_page(&mut tlb_r, src_p1, 0x4000, false);
            map_tlb_page(&mut tlb_w, dst_p0, 0x2000, false);
            map_tlb_page(&mut tlb_w, dst_p1, 0x5000, false);

            mem0[0x1ff0..0x1ff8].copy_from_slice(&100u64.to_le_bytes());
            mem0[0x1ff8..0x2000].copy_from_slice(&200u64.to_le_bytes());
            mem0[0x4000..0x4008].copy_from_slice(&300u64.to_le_bytes());
            mem0[0x4008..0x4010].copy_from_slice(&400u64.to_le_bytes());

            let mut regs = [0u64; 100];
            let mut cur_val: i64 = 0;
            let mut cur_entry_val: u32 = 0;
            let irq = std::sync::atomic::AtomicU32::new(0);
            let mut ctx = NativeCtx {
                x_ptr: regs.as_mut_ptr() as *mut u8,
                irqp_ptr: irq.as_ptr() as *const u8,
                cur_ptr: &mut cur_val as *mut i64,
                cur_entry_ptr: &mut cur_entry_val as *mut u32,
                mem0_ptr: mem0.as_mut_ptr(),
                mem0_safe_limit: (mem0.len() - 16) as u64,
                tlb_r_ptr: tlb_r.as_ptr() as *const u8,
                tlb_w_ptr: tlb_w.as_ptr() as *const u8,
                ..Default::default()
            };

            // 1. Cross non-contiguous 4 KiB pages on both src and dst simultaneously:
            regs[0] = src_p0 + 0xff0;
            regs[1] = dst_p0 + 0xff0;
            regs[2] = 4;
            let r_ok = unsafe { compiler.call_block(blk.func, &mut ctx, 500) };
            assert_eq!(r_ok, ((500 - 24) << 8) | CODE_DONE);
            assert_eq!(u64::from_le_bytes(mem0[0x2ff0..0x2ff8].try_into().unwrap()), 101);
            assert_eq!(u64::from_le_bytes(mem0[0x2ff8..0x3000].try_into().unwrap()), 201);
            assert_eq!(u64::from_le_bytes(mem0[0x5000..0x5008].try_into().unwrap()), 301);
            assert_eq!(u64::from_le_bytes(mem0[0x5008..0x5010].try_into().unwrap()), 401);

            // 2. SMC `code_flag` (bit 63) on `src_p0` in `tlb_w` while `src_p0` is valid in `tlb_r`:
            //    Read `[src_p0]` populates slot 0 (R, heap); write `[src_p0]` MUST NOT reuse
            //    slot 0 and MUST trap at op 1 with ZERO bytes modified!
            map_tlb_page(&mut tlb_w, src_p0, 0x1000, true);
            regs[0] = src_p0 + 0xff0;
            regs[1] = src_p0 + 0xff0;
            regs[2] = 2;
            cur_val = 0;
            let r_smc = unsafe { compiler.call_block(blk.func, &mut ctx, 500) };
            assert_eq!(
                r_smc,
                (500 << 8) | 1,
                "mem32={is_mem32} opt={opt} SMC code_flag on write must hand back at op 1"
            );
            assert_eq!(cur_val, -1);
            assert_eq!(u64::from_le_bytes(mem0[0x1ff0..0x1ff8].try_into().unwrap()), 100);

            // 3. Unaligned non-straddling (`src_p0 + 0x104`, `dst_p0 + 0x104`) succeeds natively,
            //    and straddling (`src_p0 + 0xffc`) hands back cleanly at op 0!
            mem0[0x1104..0x110c].copy_from_slice(&0x1234_5678u64.to_le_bytes());
            mem0[0x2104..0x210c].fill(0);
            regs[0] = src_p0 + 0x104;
            regs[1] = dst_p0 + 0x104;
            regs[2] = 1;
            let r_unalign = unsafe { compiler.call_block(blk.func, &mut ctx, 500) };
            assert_eq!(r_unalign, ((500 - 3) << 8) | CODE_DONE);
            assert_eq!(
                u64::from_le_bytes(mem0[0x2104..0x210c].try_into().unwrap()),
                0x1234_5679
            );

            regs[0] = src_p0 + 0xffc;
            regs[1] = dst_p0 + 0x100;
            regs[2] = 1;
            let r_straddle = unsafe { compiler.call_block(blk.func, &mut ctx, 500) };
            assert_eq!(
                r_straddle,
                (500 << 8) | 0,
                "mem32={is_mem32} opt={opt} unaligned 4KiB straddle must hand back at op 0"
            );
            assert_eq!(regs[2], 1);
        }
    }
}

#[test]
fn v2_checked_cold_stop_stub_and_lazy_tlb_rw_loads_and_licm_disabled() {
    // 1. Verify Wave-5 Task 1: `licm: false` in `NativeJitTuning::default()` & `build_speed_isa`.
    assert!(!NativeJitTuning::default().licm);
    let speed_isa = NativeJitCompiler::build_speed_isa(NativeJitTuning::default())
        .expect("build speed isa");
    assert!(!speed_isa.flags().enable_licm());

    // 2. Verify Wave-5 Task 2a: `v2` `checked[m]` defers `start_pc` materialization
    //    into a cold `stop_stub_m` block (both budgeted stop, `no_budget` IRQ stop,
    //    and ASLR relocatable rebase!).
    let m0_imms = [1u64, 0x4000_0020u64];
    let m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let m1_imms = [1u64, 0u64, 0x4000_0000u64];
    let m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 2, 4, NO_VAL, 0),
        wi(IrOp::TermCond, IrTy::Void, 2, 5, NO_VAL, NO_VAL, 2),
    ];

    let bytes_budget = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_PIC_PC,
        &[
            (&m0_imms, &m0_insts, 0x4000_0000, 0x20, 4),
            (&m1_imms, &m1_insts, 0x4000_0020, 0x20, 3),
        ],
    );
    let (clif_fn, _) =
        build_clif_region_v2(&bytes_budget, 0, CallConv::Tail).expect("build v2 CLIF");
    let ir_text = clif_fn.display().to_string();
    // Every `iconst.i64 0x4000_0000` / `0x4000_0020` in `checked[m]` must live
    // inside a `cold` block (never in the hot `checked[m]` block before `brif`)!
    for block_chunk in ir_text.split("\nblock").skip(1) {
        if block_chunk.contains("iconst.i64 0x4000_0000")
            || block_chunk.contains("iconst.i64 0x4000_0020")
        {
            let header = block_chunk.lines().next().unwrap_or("");
            assert!(
                header.contains("cold"),
                "start_pc materialization must reside in a cold stop_stub block:\nblock{block_chunk}"
            );
        }
    }

    // Budgeted execution: jl = 10 -> M0 (entry) -> M1 (-3 => 7) -> M0 (-4 => 3) -> M1 (-3 => 0)
    // -> back-edge `checked[0]` sees `0 <u 4` -> stops with CODE_DONE_STOP, pc = 0x4000_0000, cur = -2!
    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    let (blk_b, art_b) = compiler
        .compile_kwir_relocatable(&bytes_budget)
        .expect("compile relocatable v2 budget");
    let mut regs = [0u64; 100];
    let mut cur_val: i64 = 0;
    let mut cur_entry_val: u32 = 0;
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_ptr: &mut cur_val as *mut i64,
        cur_entry_ptr: &mut cur_entry_val as *mut u32,
        ..Default::default()
    };
    regs[0] = 0;
    regs[1] = 10;
    let ret_stop = unsafe { compiler.call_block(blk_b.func, &mut ctx, 10) };
    assert_eq!(ret_stop, (0 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 2);
    assert_eq!(regs[1], 8);
    assert_eq!(regs[SLOT_PC_OFF as usize / 8], 0x4000_0000);
    assert_eq!(cur_val, -2);

    // Rebase relocatable artifact to `0x7000_0000` -> cold `stop_stub_0` must store `0x7000_0000`!
    let blk_rebased = compiler
        .install_relocatable_artifact_at(&art_b, 0x7000_0000)
        .expect("rebase v2 artifact");
    regs[0] = 0;
    regs[1] = 10;
    regs[SLOT_PC_OFF as usize / 8] = 0;
    cur_val = 0;
    let ret_rebased = unsafe { compiler.call_block(blk_rebased.func, &mut ctx, 10) };
    assert_eq!(ret_rebased, (0 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[SLOT_PC_OFF as usize / 8], 0x7000_0000);
    assert_eq!(cur_val, -2);

    // `no_budget` IRQ stop at back-edge `checked[0]`:
    let bytes_nobudget = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_NO_BUDGET,
        &[
            (&m0_imms, &m0_insts, 0x4000_0000, 0x20, 4),
            (&m1_imms, &m1_insts, 0x4000_0020, 0x20, 3),
        ],
    );
    let blk_nb = compiler
        .compile_kwir(&bytes_nobudget)
        .expect("compile no_budget v2");
    irq.store(1, std::sync::atomic::Ordering::Relaxed);
    regs[0] = 0;
    regs[1] = 10;
    regs[SLOT_PC_OFF as usize / 8] = 0;
    cur_val = 0;
    let ret_irq = unsafe { compiler.call_block(blk_nb.func, &mut ctx, 50) };
    assert_eq!(ret_irq, (50 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 1);
    assert_eq!(regs[1], 9);
    assert_eq!(regs[SLOT_PC_OFF as usize / 8], 0x4000_0000);
    assert_eq!(cur_val, -2);

    // 3. Verify Wave-5 Task 2b: Lazy `tlb_r_ptr` (+112) / `tlb_w_ptr` (+120) loads in `entry`
    //    for both `v1` and `v2` straight-line SW D-TLB blocks!
    let ro_imms = [0x4000_9000u64];
    let ro_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
        wi(IrOp::SetX, IrTy::Void, 1, 1, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 0),
    ];
    let wo_imms = [0x4000_9000u64];
    let wo_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemStore, IrTy::Void, 0, 0, 1, NO_VAL, 3),
        wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 0),
    ];

    let v1_ro = encode_test_wire(&ro_insts, &ro_imms, 0x4000_0000, 0, 2, FLAG_HAS_MEM);
    let v1_wo = encode_test_wire(&wo_insts, &wo_imms, 0x4000_0000, 0, 2, FLAG_HAS_MEM);
    let v2_ro = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM,
        &[(&ro_imms, &ro_insts, 0x4000_0000, 0x10, 2)],
    );
    let v2_wo = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM,
        &[(&wo_imms, &wo_insts, 0x4000_0000, 0x10, 2)],
    );

    let (f_v1_ro, _) = build_clif_function(&v1_ro, 0, CallConv::Tail).expect("v1 ro CLIF");
    let (f_v1_wo, _) = build_clif_function(&v1_wo, 0, CallConv::Tail).expect("v1 wo CLIF");
    let (f_v2_ro, _) = build_clif_region_v2(&v2_ro, 0, CallConv::Tail).expect("v2 ro CLIF");
    let (f_v2_wo, _) = build_clif_region_v2(&v2_wo, 0, CallConv::Tail).expect("v2 wo CLIF");

    for (label, f) in [("v1_ro", &f_v1_ro), ("v2_ro", &f_v2_ro)] {
        let s = f.display().to_string();
        assert!(s.contains("+112"), "{label} must load tlb_r_ptr (+112):\n{s}");
        assert!(!s.contains("+120"), "{label} must NOT load tlb_w_ptr (+120):\n{s}");
    }
    for (label, f) in [("v1_wo", &f_v1_wo), ("v2_wo", &f_v2_wo)] {
        let s = f.display().to_string();
        assert!(s.contains("+120"), "{label} must load tlb_w_ptr (+120):\n{s}");
        assert!(!s.contains("+112"), "{label} must NOT load tlb_r_ptr (+112):\n{s}");
    }

    // Execute with unused TLB pointer set to null -> proves it is never dereferenced!
    let mut mem0 = vec![0u8; 8192];
    mem0[0x1000..0x1008].copy_from_slice(&0xcafe_babeu64.to_le_bytes());
    let mut tlb_r = make_empty_tlb();
    let mut tlb_w = make_empty_tlb();
    map_tlb_page(&mut tlb_r, 0x1000, 0x1000, false);
    map_tlb_page(&mut tlb_w, 0x1000, 0x1000, false);

    let blk_v1_ro = compiler.compile_kwir(&v1_ro).expect("compile v1_ro");
    let blk_v1_wo = compiler.compile_kwir(&v1_wo).expect("compile v1_wo");
    let blk_v2_ro = compiler.compile_kwir(&v2_ro).expect("compile v2_ro");
    let blk_v2_wo = compiler.compile_kwir(&v2_wo).expect("compile v2_wo");

    ctx.mem0_ptr = mem0.as_mut_ptr();
    ctx.mem0_safe_limit = (mem0.len() - 16) as u64;
    ctx.tlb_r_ptr = tlb_r.as_ptr() as *const u8;
    ctx.tlb_w_ptr = std::ptr::null();
    for blk in [blk_v1_ro, blk_v2_ro] {
        regs[0] = 0x1000;
        regs[1] = 0;
        assert_eq!(unsafe { compiler.call_block(blk.func, &mut ctx, 50) }, (50 << 8) | CODE_DONE);
        assert_eq!(regs[1], 0xcafe_babe);
    }

    ctx.tlb_r_ptr = std::ptr::null();
    ctx.tlb_w_ptr = tlb_w.as_ptr() as *const u8;
    for (idx, blk) in [blk_v1_wo, blk_v2_wo].into_iter().enumerate() {
        let want = 0xdead_0000u64 + idx as u64;
        regs[0] = 0x1000;
        regs[1] = want;
        assert_eq!(unsafe { compiler.call_block(blk.func, &mut ctx, 50) }, (50 << 8) | CODE_DONE);
        assert_eq!(u64::from_le_bytes(mem0[0x1000..0x1008].try_into().unwrap()), want);
    }
}

#[test]
fn sw_dtlb_loop_vpn_3insn_pow2_and_sentinel_edge_cases() {
    // Verify `SwDirCache::LoopVpn` 3-insn fast path on `v1 self_loop` for:
    // - power-of-2 `check_size = 8`: `band_imm` with `!0xfff | 7 == -4089` (0 `ushr_imm 12` on hot path!)
    // - non-`<=16` `check_size = 32` (`MEM_PAIR_LO` 16B `MemLoadV`): sentinel-safe `ishl_imm 52`
    // - exact `va == PAGE_BASE_SENTINEL (0x800)` never false-hits on iteration 0!
    // - unaligned non-straddle followed by aligned hits cleanly; straddle hands back!
    let imms = [8u64, 0x4000_0000u64, 0u64];
    let insts_8 = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 2, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 1, 4, NO_VAL, NO_VAL, 3),
        wi(IrOp::Add64, IrTy::I64, 0, 1, 5, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 3, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 6, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 3, 9, NO_VAL, 0),
        {
            let mut t = wi(IrOp::TermCond, IrTy::Void, 0, 10, NO_VAL, NO_VAL, 1);
            t.fl = FL_SUB;
            t
        },
    ];
    let bytes_8 = encode_test_wire_full(
        &insts_8,
        &imms,
        0x4000_0000,
        0,
        0x14,
        0,
        5,
        FLAG_SELF_LOOP | FLAG_HAS_MEM,
    );
    let (clif_8, _) = build_clif_function(&bytes_8, 0, CallConv::Tail).expect("build LoopVpn CLIF");
    let ir_8 = clif_8.display().to_string();
    assert!(
        ir_8.contains("iconst.i64 -4089") && ir_8.contains("band "),
        "expected 3-insn band (-4089) in LoopVpn:\n{ir_8}"
    );

    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk_8 = compiler.compile_kwir(&bytes_8).expect("compile LoopVpn 8B");

    let mut mem0 = vec![0u8; 16384];
    let mut tlb_r = make_empty_tlb();
    let tlb_w = make_empty_tlb();
    // Map guest page 0 -> phys 0x1000 so `va = 0x800` (exact PAGE_BASE_SENTINEL!) is valid!
    map_tlb_page(&mut tlb_r, 0x0, 0x1000, false);
    // Linked list: 0x800 -> 0x824 (unaligned!) -> 0x840 (aligned!) -> 0, vals 11, 22, 33
    mem0[0x1800..0x1808].copy_from_slice(&0x824u64.to_le_bytes());
    mem0[0x1808..0x1810].copy_from_slice(&11u64.to_le_bytes());
    mem0[0x1824..0x182c].copy_from_slice(&0x840u64.to_le_bytes());
    mem0[0x182c..0x1834].copy_from_slice(&22u64.to_le_bytes());
    mem0[0x1840..0x1848].copy_from_slice(&0u64.to_le_bytes());
    mem0[0x1848..0x1850].copy_from_slice(&33u64.to_le_bytes());

    let mut regs = [0u64; 100];
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        mem0_ptr: mem0.as_mut_ptr(),
        mem0_safe_limit: (mem0.len() - 16) as u64,
        tlb_r_ptr: tlb_r.as_ptr() as *const u8,
        tlb_w_ptr: tlb_w.as_ptr() as *const u8,
        ..Default::default()
    };
    regs[0] = 0x800;
    regs[1] = 0;
    let ret = unsafe { compiler.call_block(blk_8.func, &mut ctx, 50) };
    assert_eq!(ret, ((50 - 10) << 8) | CODE_DONE);
    assert_eq!(regs[0], 0);
    assert_eq!(regs[1], 66);

    // 32B `MEM_PAIR_LO` `MemLoadV` in `v1 self_loop` (`check_size = 32` -> sentinel-safe `ishl_imm 52`)
    // starting at exact `va = 0x800` (PAGE_BASE_SENTINEL)!
    let imms_32 = [0x4000_0000u64, 0u64];
    let insts_32 = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),                       // 0: ptr
        wi(IrOp::MemLoadV, IrTy::V128, 0, 0, NO_VAL, NO_VAL, 4 | MEM_PAIR_LO),         // 1: q0 (32B check)
        wi(IrOp::MemLoadV, IrTy::V128, 1, 0, NO_VAL, NO_VAL, 4 | MEM_PAIR_HI),         // 2: q1
        wi(IrOp::Vextract64, IrTy::I64, 0, 1, NO_VAL, NO_VAL, 0),                      // 3: next = q0[0]
        wi(IrOp::Vextract64, IrTy::I64, 0, 2, NO_VAL, NO_VAL, 0),                      // 4: val = q1[0]
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),                       // 5: sum
        wi(IrOp::Add64, IrTy::I64, 0, 5, 4, NO_VAL, 0),                                // 6: sum + val
        wi(IrOp::SetX, IrTy::Void, 0, 3, NO_VAL, NO_VAL, 0),                           // 7: X0 = next
        wi(IrOp::SetX, IrTy::Void, 1, 6, NO_VAL, NO_VAL, 0),                           // 8: X1 = sum
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),                        // 9: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 3, 9, NO_VAL, 0),                  // 10: next != 0
        {
            let mut t = wi(IrOp::TermCond, IrTy::Void, 0, 10, NO_VAL, NO_VAL, 0);
            t.fl = FL_SUB;
            t
        },
    ];
    let bytes_32 = encode_test_wire_full(
        &insts_32,
        &imms_32,
        0x4000_0000,
        0,
        0x14,
        0,
        4,
        FLAG_SELF_LOOP | FLAG_HAS_MEM,
    );
    let (clif_32, _) =
        build_clif_function(&bytes_32, 0, CallConv::Tail).expect("build LoopVpn 32B CLIF");
    let ir_32 = clif_32.display().to_string();
    assert!(
        ir_32.contains("iconst.i64 52") && ir_32.contains("ishl.i64 "),
        "expected sentinel-safe ishl 52 for 32B LoopVpn:\n{ir_32}"
    );
    let blk_32 = compiler.compile_kwir(&bytes_32).expect("compile LoopVpn 32B");
    // Node at 0x800 (exact PAGE_BASE_SENTINEL!): q0[0] = 0x830 (16B-aligned, non-32B-aligned!), q1[0] = 100
    // Node at 0x830: q0[0] = 0, q1[0] = 200
    mem0[0x1800..0x1808].copy_from_slice(&0x830u64.to_le_bytes());
    mem0[0x1810..0x1818].copy_from_slice(&100u64.to_le_bytes());
    mem0[0x1830..0x1838].copy_from_slice(&0u64.to_le_bytes());
    mem0[0x1840..0x1848].copy_from_slice(&200u64.to_le_bytes());
    regs[0] = 0x800;
    regs[1] = 0;
    let ret_32 = unsafe { compiler.call_block(blk_32.func, &mut ctx, 50) };
    assert_eq!(ret_32, ((50 - 4) << 8) | CODE_DONE);
    assert_eq!(regs[0], 0);
    assert_eq!(regs[1], 300);
}

#[cfg(unix)]
#[test]
fn hw_mmu_guard_page_zero_check_prot_none_ro_spills_and_kwra_v4() {
    if !crate::trap::is_supported() {
        return;
    }
    let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let total_sz = page_sz * 3;
    // Map 3 host pages:
    // - page 0 (`0..page_sz`): RW mapped guest buffer
    // - page 1 (`page_sz..2*page_sz`): PROT_NONE unmapped guard page
    // - page 2 (`2*page_sz..3*page_sz`): PROT_READ RO/SMC page
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total_sz,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert_ne!(base, libc::MAP_FAILED);
    struct MmapGuard(*mut libc::c_void, usize);
    impl Drop for MmapGuard {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.0, self.1);
            }
        }
    }
    let _guard = MmapGuard(base, total_sz);

    unsafe {
        let p0 = base as *mut u8;
        std::ptr::copy_nonoverlapping(b"ABCDE\0".as_ptr(), p0, 6);
        let p2 = p0.add(page_sz * 2);
        std::ptr::copy_nonoverlapping(b"RO_DATA!".as_ptr(), p2, 8);
        assert_eq!(
            libc::mprotect(base.add(page_sz), page_sz, libc::PROT_NONE),
            0
        );
        assert_eq!(
            libc::mprotect(base.add(page_sz * 2), page_sz, libc::PROT_READ),
            0
        );
    }

    // Build a 2-member v2 region (`ro_sealed | hw_mmu | hw_mmu_guard_page`):
    // Member 0 (0x4000_0000):
    //   x2 = ptr, x3 = sum, x4 = dst, x5 = live_flag_lhs, v0 = vec_acc
    //   flags = FlagsSub(x5, 10)  (live across MemLoad + used after!)
    //   b = MemLoad.u8 [x2] (op_k = 2)
    //   x6 = b (overwritten every iter!)
    //   cond_nz = (b != 0)
    //   if cond_nz -> Member 1 else exit 0x4000_1000
    // Member 1 (0x4000_0020):
    //   x3 = x3 + x6
    //   MemStore.u8 [x4], x6 (op_k = 5)
    //   x2 = x2 + 1; x4 = x4 + 1; x5 = x5 + 1
    //   v0 = v0 + v1 (exercises promoted V128 flush on trap!)
    //   goto Member 0
    let m0_imms = [10u64, 0u64, 0x4000_0020u64];
    let m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),            // 0: ptr
        wi(IrOp::GetX, IrTy::I64, 5, NO_VAL, NO_VAL, NO_VAL, 0),            // 1: lhs
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),             // 2: 10
        wi(IrOp::FlagsSub, IrTy::Flags, 0, 1, 2, NO_VAL, 0),                // 3: flags = x5 - 10
        wi(IrOp::MemLoad, IrTy::I64, 2, 0, 3, NO_VAL, 0),                   // 4: byte = [x2], op_k=2, live_flags=3
        wi(IrOp::SetX, IrTy::Void, 6, 4, NO_VAL, NO_VAL, 0),                // 5: x6 = byte (overwritten!)
        wi(IrOp::TestCond, IrTy::I32, 0, 3, NO_VAL, NO_VAL, 0),             // 6: EQ (keeps flags=3 live!)
        wi(IrOp::Zext32, IrTy::I64, 0, 6, NO_VAL, NO_VAL, 0),               // 7: zext(eq)
        wi(IrOp::SetX, IrTy::Void, 7, 7, NO_VAL, NO_VAL, 0),                // 8: x7 = eq
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),             // 9: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 4, 9, NO_VAL, 0),       // 10: byte != 0
        wi(IrOp::TermCond, IrTy::Void, 0, 10, 3, NO_VAL, 2),                // 11: if !=0 -> m1, else 0x4000_0010
    ];

    let m1_imms = [1u64, 0x4000_0000u64];
    let m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 3, NO_VAL, NO_VAL, NO_VAL, 0),            // 0: sum
        wi(IrOp::GetX, IrTy::I64, 6, NO_VAL, NO_VAL, NO_VAL, 0),            // 1: byte
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),                     // 2: sum + byte
        wi(IrOp::SetX, IrTy::Void, 3, 2, NO_VAL, NO_VAL, 0),                // 3: x3 = sum
        wi(IrOp::GetX, IrTy::I64, 4, NO_VAL, NO_VAL, NO_VAL, 0),            // 4: dst
        wi(IrOp::MemStore, IrTy::Void, 5, 4, 1, NO_VAL, 0),                 // 5: [x4] = byte, op_k=5
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),            // 6: ptr
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),             // 7: 1
        wi(IrOp::Add64, IrTy::I64, 0, 6, 7, NO_VAL, 0),                     // 8: ptr + 1
        wi(IrOp::SetX, IrTy::Void, 2, 8, NO_VAL, NO_VAL, 0),                // 9: x2 = ptr + 1
        wi(IrOp::Add64, IrTy::I64, 0, 4, 7, NO_VAL, 0),                     // 10: dst + 1
        wi(IrOp::SetX, IrTy::Void, 4, 10, NO_VAL, NO_VAL, 0),               // 11: x4 = dst + 1
        wi(IrOp::GetX, IrTy::I64, 5, NO_VAL, NO_VAL, NO_VAL, 0),            // 12: x5
        wi(IrOp::Add64, IrTy::I64, 0, 12, 7, NO_VAL, 0),                    // 13: x5 + 1
        wi(IrOp::SetX, IrTy::Void, 5, 13, NO_VAL, NO_VAL, 0),               // 14: x5 = x5 + 1
        wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0),           // 15: v0
        wi(IrOp::GetV, IrTy::V128, 1, NO_VAL, NO_VAL, NO_VAL, 0),           // 16: v1
        wi(IrOp::VintBin, IrTy::V128, 3, 15, 16, NO_VAL, 0),                // 17: v0 + v1 (u64x2 add)
        wi(IrOp::SetV, IrTy::Void, 0, 17, NO_VAL, NO_VAL, 0),               // 18: v0 = v0 + v1
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),       // 19: goto m0
    ];

    let mut region_bytes = encode_test_region_v2(
        FLAG_HAS_MEM | FLAG_HW_MMU | FLAG_RO_SEALED | FLAG_PIC_PC | FLAG_HW_MMU_GUARD_PAGE,
        &[
            (&m0_imms, &m0_insts, 0x4000_0000, 0x10, 4),
            (&m1_imms, &m1_insts, 0x4000_0020, 0x18, 6),
        ],
    );
    region_bytes[12..16].copy_from_slice(&0x100u32.to_le_bytes());

    // 1. Verify CLIF emits trapping memory ops and ZERO `hw_perm` loads!
    let opts = BuildOpts {
        full_hw_perm: true,
        va_limit_is_4gib: true,
        hw_mmu_guard_page: true,
        ..BuildOpts::default()
    };
    let (clif, _) =
        build_clif_region_v2_with_opts(&region_bytes, 0, CallConv::Tail, opts, None)
            .expect("build guard-page CLIF");
    let clif_s = clif.display().to_string();
    assert!(
        clif_s.contains("user1") && clif_s.contains("user2"),
        "expected TrapCode::user(1) & user(2) in CLIF:\n{clif_s}"
    );
    assert!(
        !clif_s.contains(&format!("v0+{CTX_HW_PERM_OFF}")),
        "expected ZERO hw_perm loads in guard-page CLIF:\n{clif_s}"
    );

    // 2. Compile with `hw_mmu_guard_page = true` (both "none" and "speed") and run on real mmap!
    for opt_level in ["none", "speed"] {
        let tuning = NativeJitTuning {
            opt_level,
            full_hw_perm: true,
            va_limit_is_4gib: true,
            hw_mmu_guard_page: true,
            ..NativeJitTuning::default()
        };
        let mut compiler = NativeJitCompiler::with_tuning(tuning).expect("init compiler");
        let (blk, art) = compiler
            .compile_kwir_relocatable(&region_bytes)
            .expect("compile guard-page region");
        assert!(blk.has_traps, "opt={opt_level}: expected has_traps=true");
        assert!(
            art.trap_sites.len() >= 2,
            "opt={opt_level}: expected >=2 resolved trap sites, got {}",
            art.trap_sites.len()
        );

        // Deliberately leave `hw_perm` ALL ZEROES — proving hardware guard pages
        // NEVER read `hw_perm` on the hot path!
        let hw_perm = vec![0u8; 64];
        let mut regs = [0u64; 100];
        let mut cur_val: i64 = 0;
        let irq = std::sync::atomic::AtomicU32::new(0);
        let mut ctx = NativeCtx::new_fast(
            regs.as_mut_ptr() as *mut u8,
            base as *mut u8,
            hw_perm.as_ptr(),
            1u64 << 32,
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

        // 2a. Mapped RW hot path ("ABCDE\0" at offset 0 -> copy to offset 0x100)
        regs[2] = 0;
        regs[3] = 0;
        regs[4] = 0x100;
        regs[5] = 8; // 8,9,10,11,12,13 -> hits 10 on 'C'
        regs[6] = 0xdead;
        regs[SLOT_V0_OFF as usize / 8] = 100;
        regs[SLOT_V0_OFF as usize / 8 + 1] = 200;
        regs[SLOT_V0_OFF as usize / 8 + 2] = 1; // v1.lo = 1
        regs[SLOT_V0_OFF as usize / 8 + 3] = 2; // v1.hi = 2
        let (ret, trapped) = unsafe { compiler.call_block_trapped(blk.func, &mut ctx, 500) };
        assert!(!trapped, "opt={opt_level}: mapped RW must not trap");
        assert_eq!(ret & 0xff, CODE_DONE);
        assert_eq!(regs[3], (b'A' as u64) + (b'B' as u64) + (b'C' as u64) + (b'D' as u64) + (b'E' as u64));
        assert_eq!(regs[2], 5);
        assert_eq!(regs[4], 0x105);
        assert_eq!(regs[SLOT_V0_OFF as usize / 8], 105);
        assert_eq!(regs[SLOT_V0_OFF as usize / 8 + 1], 210);
        unsafe {
            assert_eq!(std::slice::from_raw_parts((base as *const u8).add(0x100), 5), b"ABCDE");
        }

        // 2b. Real `PROT_NONE` fault on Member 0 `MemLoad` (op_k = 2, cur_tag = -1):
        //     Start at page0 + page_sz - 2 ("XY" then crosses into PROT_NONE page 1!)
        unsafe {
            let p0 = base as *mut u8;
            *p0.add(page_sz - 2) = b'X';
            *p0.add(page_sz - 1) = b'Y';
        }
        regs[2] = (page_sz - 2) as u64;
        regs[3] = 10;
        regs[4] = 0x200;
        regs[5] = 8; // iter0: 8, iter1: 9, iter2 (fault at page_sz): x5 == 10 => FlagsSub(10,10) Z=1,C=1 (0x6000_0000)!
        regs[6] = 0x77;
        regs[SLOT_V0_OFF as usize / 8] = 50;
        regs[SLOT_V0_OFF as usize / 8 + 1] = 60;
        regs[SLOT_NZCV_OFF as usize / 8] = 0;
        cur_val = 0;
        let (ret_fault, trapped_fault) =
            unsafe { compiler.call_block_trapped(blk.func, &mut ctx, 500) };
        assert!(trapped_fault, "opt={opt_level}: expected hardware trap on PROT_NONE");
        assert_eq!(ret_fault & 0xff, 2, "opt={opt_level}: expected op_k == 2");
        // Budget consumed: m0(init 0) + m1(6) + m0(4) + m1(6) + m0(4) = 20 -> jl_left = 500 - 20 = 480
        assert_eq!(ret_fault >> 8, 480, "opt={opt_level}: exact jl on PROT_NONE trap");
        assert_eq!(cur_val, -1, "opt={opt_level}: expected *cur_ptr == -1 (member 0)");
        assert_eq!(regs[2], page_sz as u64, "opt={opt_level}: exact ptr x2");
        assert_eq!(regs[3], 10 + (b'X' as u64) + (b'Y' as u64), "opt={opt_level}: exact sum x3");
        assert_eq!(regs[4], 0x202, "opt={opt_level}: exact dst x4");
        assert_eq!(regs[5], 10, "opt={opt_level}: exact x5");
        assert_eq!(regs[6], b'Y' as u64, "opt={opt_level}: exact overwritten x6 pre-load value");
        assert_eq!(regs[SLOT_V0_OFF as usize / 8], 52, "opt={opt_level}: exact promoted v0.lo");
        assert_eq!(regs[SLOT_V0_OFF as usize / 8 + 1], 64, "opt={opt_level}: exact promoted v0.hi");
        let nzcv = (regs[SLOT_NZCV_OFF as usize / 8] & 0xffff_ffff) as u32;
        assert_eq!(
            nzcv, 0x6000_0000,
            "opt={opt_level}: expected exact FlagsSub(10,10) NZCV=0x6000_0000, got {nzcv:#x}"
        );

        // 2c. Real `PROT_READ` write fault (SMC) on Member 1 `MemStore` (op_k = 5, cur_tag = -2):
        regs[2] = 0; // 'A'
        regs[3] = 0;
        regs[4] = (page_sz * 2) as u64; // PROT_READ page 2!
        regs[5] = 0;
        cur_val = 0;
        let (ret_ro, trapped_ro) =
            unsafe { compiler.call_block_trapped(blk.func, &mut ctx, 500) };
        assert!(trapped_ro, "opt={opt_level}: expected hardware trap on PROT_READ store");
        assert_eq!(ret_ro & 0xff, 5, "opt={opt_level}: expected op_k == 5");
        assert_eq!(cur_val, -2, "opt={opt_level}: expected *cur_ptr == -2 (member 1)");
        assert_eq!(regs[3], b'A' as u64, "opt={opt_level}: sum updated before MemStore");
        unsafe {
            assert_eq!(
                std::slice::from_raw_parts((base as *const u8).add(page_sz * 2), 8),
                b"RO_DATA!",
                "RO page must remain completely unmodified"
            );
        }

        // 2d. `va >= 4 GiB` -> software `tst + b.ne` handback WITHOUT hardware trap!
        regs[2] = 1u64 << 32;
        regs[3] = 99;
        cur_val = 0;
        let (ret_oob, trapped_oob) =
            unsafe { compiler.call_block_trapped(blk.func, &mut ctx, 500) };
        assert!(!trapped_oob, "opt={opt_level}: va >= 4 GiB must hand back without hardware trap");
        assert_eq!(ret_oob & 0xff, 2, "opt={opt_level}: expected op_k == 2 on OOB");
        assert_eq!(cur_val, -1);
        assert_eq!(regs[3], 99);

        // 2e. KWRA v4 binary round-trip + fresh compiler install + real PROT_NONE trap + unregister!
        let kwra_bytes = art.to_bytes();
        let decoded = RelocatableKwirArtifact::from_bytes(&kwra_bytes).expect("decode KWRA v4");
        assert_eq!(decoded, art);
        let mut compiler2 = NativeJitCompiler::with_tuning(tuning).expect("init compiler2");
        let before_cnt = crate::trap::registered_trap_site_count();
        let blk2 = compiler2
            .install_relocatable_artifact(&decoded)
            .expect("install KWRA v4");
        assert!(blk2.has_traps);
        assert_eq!(
            crate::trap::registered_trap_site_count(),
            before_cnt + decoded.trap_sites.len()
        );
        regs[2] = page_sz as u64; // immediate PROT_NONE
        regs[3] = 1234;
        regs[5] = 10;
        cur_val = 0;
        let (ret2, trapped2) = unsafe { compiler2.call_block_trapped(blk2.func, &mut ctx, 300) };
        assert!(trapped2);
        assert_eq!(ret2 & 0xff, 2);
        assert_eq!(cur_val, -1);
        assert_eq!(regs[3], 1234);
        assert!(compiler2.free_block(blk2.func, blk2.code_len));
        assert_eq!(crate::trap::registered_trap_site_count(), before_cnt);
    }

    // 3. High register-pressure test (14 promoted GPRs + 8 promoted V128s -> forces
    //    `CFAOffset` spill slots on AArch64!) verifying exact `CFA = FP + 16` recovery.
    let mut sp_insts = Vec::new();
    let sp_imms = [1u64, 0x4000_0000u64];
    let k1_idx = 0u16;
    sp_insts.push(wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0)); // 0: 1
    // Mutate X2..X15 (14 GPRs) before MemLoad so all 14 are promoted & dirty!
    for r in 2u8..=15u8 {
        let g = sp_insts.len() as u16;
        sp_insts.push(wi(IrOp::GetX, IrTy::I64, r, NO_VAL, NO_VAL, NO_VAL, 0));
        let a = sp_insts.len() as u16;
        sp_insts.push(wi(IrOp::Add64, IrTy::I64, 0, g, k1_idx, NO_VAL, 0));
        sp_insts.push(wi(IrOp::SetX, IrTy::Void, r, a, NO_VAL, NO_VAL, 0));
    }
    // Mutate V0..V7 (8 V128s) before MemLoad so all 8 are promoted & dirty!
    let v8_idx = sp_insts.len() as u16;
    sp_insts.push(wi(IrOp::GetV, IrTy::V128, 8, NO_VAL, NO_VAL, NO_VAL, 0));
    for vr in 0u8..8u8 {
        let g = sp_insts.len() as u16;
        sp_insts.push(wi(IrOp::GetV, IrTy::V128, vr, NO_VAL, NO_VAL, NO_VAL, 0));
        let a = sp_insts.len() as u16;
        sp_insts.push(wi(IrOp::VintBin, IrTy::V128, 3, g, v8_idx, NO_VAL, 0));
        sp_insts.push(wi(IrOp::SetV, IrTy::Void, vr, a, NO_VAL, NO_VAL, 0));
    }
    // Create 24 live intermediate I64 values across `MemLoad` so AArch64's GPR
    // file overflows and regalloc2 spills promoted GPRs to `CfaOffset` slots!
    let mut live_tmps = Vec::new();
    let g2 = sp_insts.len() as u16;
    sp_insts.push(wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0));
    let g3 = sp_insts.len() as u16;
    sp_insts.push(wi(IrOp::GetX, IrTy::I64, 3, NO_VAL, NO_VAL, NO_VAL, 0));
    let mut prev_t = g2;
    for _ in 0..24 {
        let t = sp_insts.len() as u16;
        sp_insts.push(wi(IrOp::Mul64, IrTy::I64, 0, prev_t, g3, NO_VAL, 0));
        live_tmps.push(t);
        prev_t = t;
    }
    // Load from [X0] (op_k = 7) — traps when X0 points to PROT_NONE page 1!
    let g0 = sp_insts.len() as u16;
    sp_insts.push(wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0));
    let ld = sp_insts.len() as u16;
    sp_insts.push(wi(IrOp::MemLoad, IrTy::I64, 7, g0, NO_VAL, NO_VAL, 0));
    // Consume all 24 live intermediates AFTER `MemLoad` so they stay live across it.
    let mut tmp_acc = ld;
    for t in live_tmps {
        let a = sp_insts.len() as u16;
        sp_insts.push(wi(IrOp::Xor64, IrTy::I64, 0, tmp_acc, t, NO_VAL, 0));
        tmp_acc = a;
    }
    sp_insts.push(wi(IrOp::SetX, IrTy::Void, 1, tmp_acc, NO_VAL, NO_VAL, 0));
    // Re-read all 14 GPRs + 8 V128s in member 1 so none are dead across the load!
    let m1_sp_insts = {
        let mut v = Vec::new();
        let mut acc = 0u16;
        for (idx, r) in (2u8..=15u8).enumerate() {
            let g = v.len() as u16;
            v.push(wi(IrOp::GetX, IrTy::I64, r, NO_VAL, NO_VAL, NO_VAL, 0));
            if idx == 0 {
                acc = g;
            } else {
                let a = v.len() as u16;
                v.push(wi(IrOp::Add64, IrTy::I64, 0, acc, g, NO_VAL, 0));
                acc = a;
            }
        }
        v.push(wi(IrOp::SetX, IrTy::Void, 16, acc, NO_VAL, NO_VAL, 0));
        for vr in 0u8..8u8 {
            let g = v.len() as u16;
            v.push(wi(IrOp::GetV, IrTy::V128, vr, NO_VAL, NO_VAL, NO_VAL, 0));
            v.push(wi(IrOp::SetV, IrTy::Void, vr + 10, g, NO_VAL, NO_VAL, 0));
        }
        v.push(wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1));
        v
    };
    sp_insts.push(wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1));
    let m0_sp_imms = [1u64, 0x4000_0100u64];
    let mut sp_region = encode_test_region_v2(
        FLAG_HAS_MEM | FLAG_HW_MMU | FLAG_RO_SEALED | FLAG_HW_MMU_GUARD_PAGE,
        &[
            (&m0_sp_imms, &sp_insts, 0x4000_0000, 0x50, 20),
            (&sp_imms, &m1_sp_insts, 0x4000_0100, 0x50, 20),
        ],
    );
    sp_region[12..16].copy_from_slice(&0x100u32.to_le_bytes());

    let tuning = NativeJitTuning {
        opt_level: "none",
        full_hw_perm: true,
        va_limit_is_4gib: true,
        hw_mmu_guard_page: true,
        ..NativeJitTuning::default()
    };
    let mut sp_compiler = NativeJitCompiler::with_tuning(tuning).expect("init spill compiler");
    let (sp_blk, sp_art) = sp_compiler
        .compile_kwir_relocatable(&sp_region)
        .expect("compile high-pressure guard-page region");
    assert!(sp_blk.has_traps, "expected high-pressure block to keep guard pages");
    assert!(
        sp_art.trap_sites.iter().any(|s| s
            .x_regs
            .iter()
            .chain(s.v_regs.iter())
            .any(|(_, loc)| matches!(loc, crate::trap::TrapValLoc::CfaOffset(_)))),
        "expected at least one spilled register (CfaOffset) in high-pressure trap site: {:?}",
        sp_art.trap_sites
    );

    let hw_perm = vec![0u8; 64];
    let mut regs = [0u64; 100];
    regs[0] = page_sz as u64; // PROT_NONE -> traps!
    regs[1] = 0xfeed_beef;
    for r in 2usize..=15 {
        regs[r] = 1000 + (r as u64) * 10;
    }
    regs[SLOT_V0_OFF as usize / 8 + 8 * 2] = 7;
    regs[SLOT_V0_OFF as usize / 8 + 8 * 2 + 1] = 11;
    for vr in 0usize..8 {
        regs[SLOT_V0_OFF as usize / 8 + vr * 2] = 100 + vr as u64;
        regs[SLOT_V0_OFF as usize / 8 + vr * 2 + 1] = 200 + vr as u64;
    }
    let mut cur_val: i64 = 0;
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut ctx = NativeCtx::new_fast(
        regs.as_mut_ptr() as *mut u8,
        base as *mut u8,
        hw_perm.as_ptr(),
        1u64 << 32,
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
        sp_blk.func as usize,
    );
    let (ret_sp, trapped_sp) =
        unsafe { sp_compiler.call_block_trapped(sp_blk.func, &mut ctx, 400) };
    assert!(trapped_sp, "expected hardware trap in high-pressure region");
    assert_eq!(ret_sp & 0xff, 7);
    assert_eq!(cur_val, -1);
    assert_eq!(regs[1], 0xfeed_beef, "overwritten X1 must keep exact pre-load value");
    for r in 2usize..=15 {
        assert_eq!(
            regs[r],
            1001 + (r as u64) * 10,
            "promoted/spilled X{r} mismatch after CFA recovery"
        );
    }
    for vr in 0usize..8 {
        assert_eq!(
            regs[SLOT_V0_OFF as usize / 8 + vr * 2],
            107 + vr as u64,
            "promoted/spilled V{vr}.lo mismatch after CFA recovery"
        );
        assert_eq!(
            regs[SLOT_V0_OFF as usize / 8 + vr * 2 + 1],
            211 + vr as u64,
            "promoted/spilled V{vr}.hi mismatch after CFA recovery"
        );
    }
}



