// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Unit tests for P0/P1/P2 audit fixes, `!ro_sealed` `v1_tail_links`, and
//! position-independent `.kwbin` (`RelocatableKwirArtifact`) export & import.

use super::*;
use crate::abi::*;
use crate::arena::*;
use crate::plan::{analyze_self_loop_iv_plan, plan_hw_perm_guards};
use crate::wire::*;

#[test]
fn p0_1_mem_pair_lo_hi_validation_and_barrier_clearing() {
    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");

    // 1. Both MEM_PAIR_LO and MEM_PAIR_HI set simultaneously -> rejected in decode_and_verify.
    let both_flags_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(
            IrOp::MemLoad,
            IrTy::I64,
            0,
            0,
            NO_VAL,
            NO_VAL,
            3 | MEM_PAIR_LO | MEM_PAIR_HI,
        ),
    ];
    let both_wire = encode_test_wire(
        &both_flags_insts,
        &[],
        0x4000,
        4,
        1,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    assert!(matches!(
        decode_and_verify(&both_wire),
        Err(WireError::InvalidMemSize { inst: 1, .. })
    ));

    let both_v_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(
            IrOp::MemLoadV,
            IrTy::V128,
            0,
            0,
            NO_VAL,
            NO_VAL,
            4 | MEM_PAIR_LO | MEM_PAIR_HI,
        ),
    ];
    let both_v_wire = encode_test_wire(
        &both_v_insts,
        &[],
        0x4000,
        4,
        1,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    assert!(matches!(
        decode_and_verify(&both_v_wire),
        Err(WireError::InvalidMemSize { inst: 1, .. })
    ));

    // 2. Orphan MEM_PAIR_HI without preceding MEM_PAIR_LO -> MissingOperand.
    let orphan_hi = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3 | MEM_PAIR_HI),
    ];
    let orphan_wire = encode_test_wire(&orphan_hi, &[], 0x4000, 4, 1, FLAG_HAS_MEM | FLAG_HW_MMU);
    assert!(matches!(
        compiler.compile_kwir(&orphan_wire),
        Err(WireError::MissingOperand {
            inst: 1,
            slot: "pair_ptr"
        })
    ));

    // 3. Double MEM_PAIR_HI (reusing consumed pair_ptr) -> MissingOperand on 2nd hi.
    let double_hi = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3 | MEM_PAIR_LO),
        wi(IrOp::MemLoad, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3 | MEM_PAIR_HI),
        wi(IrOp::MemLoad, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3 | MEM_PAIR_HI),
    ];
    let double_wire = encode_test_wire(&double_hi, &[], 0x4000, 4, 1, FLAG_HAS_MEM | FLAG_HW_MMU);
    assert!(matches!(
        compiler.compile_kwir(&double_wire),
        Err(WireError::MissingOperand {
            inst: 3,
            slot: "pair_ptr"
        })
    ));

    // 4. Size mismatch: PAIR_LO 4B (sz=2) -> PAIR_HI 8B (sz=3) -> InvalidMemSize.
    let size_mismatch = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 2 | MEM_PAIR_LO),
        wi(IrOp::MemLoad, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3 | MEM_PAIR_HI),
    ];
    let size_wire = encode_test_wire(
        &size_mismatch,
        &[],
        0x4000,
        4,
        1,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    assert!(matches!(
        compiler.compile_kwir(&size_wire),
        Err(WireError::InvalidMemSize { inst: 2, sz_log2: 3 })
    ));

    // 5. Direction mismatch: MemLoad PAIR_LO -> MemStore PAIR_HI -> TypeMismatch.
    let dir_mismatch = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3 | MEM_PAIR_LO),
        wi(IrOp::MemStore, IrTy::Void, 0, NO_VAL, 1, NO_VAL, 3 | MEM_PAIR_HI),
    ];
    let dir_wire = encode_test_wire(
        &dir_mismatch,
        &[],
        0x4000,
        4,
        1,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    assert!(matches!(
        compiler.compile_kwir(&dir_wire),
        Err(WireError::TypeMismatch { inst: 2, .. })
    ));

    // 6. Control-flow barrier (`SideExit`) between PAIR_LO and PAIR_HI clears `last_pair`.
    let barrier_imms = [0x5000u64];
    let barrier_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3 | MEM_PAIR_LO),
        wi(IrOp::SideExit, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 3 | MEM_PAIR_HI),
    ];
    let barrier_wire = encode_test_wire(
        &barrier_insts,
        &barrier_imms,
        0x4000,
        8,
        2,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    assert!(matches!(
        compiler.compile_kwir(&barrier_wire),
        Err(WireError::MissingOperand {
            inst: 3,
            slot: "pair_ptr"
        })
    ));

    // 7. Atomic barrier between PAIR_LO and PAIR_HI clears `last_pair`.
    let atomic_barrier = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3 | MEM_PAIR_LO),
        wi(IrOp::AtomicLoad, IrTy::I64, 1, 0, NO_VAL, NO_VAL, 3),
        wi(IrOp::MemLoad, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 3 | MEM_PAIR_HI),
    ];
    let ab_wire = encode_test_wire(
        &atomic_barrier,
        &[],
        0x4000,
        8,
        2,
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    assert!(matches!(
        compiler.compile_kwir(&ab_wire),
        Err(WireError::MissingOperand {
            inst: 3,
            slot: "pair_ptr"
        })
    ));
}

#[test]
fn p0_2_self_loop_iv_plan_rejects_getx_after_setx() {
    // Self-loop that writes X0 BEFORE reading X0 for the memory load (pre-index):
    //   X0 = X0 + 8; v = *(u64*)[X0]; X1 += v; X2 -= 1; while X2 != 0
    let imms = [8u64, 1u64, 0u64, 0x4000_0040u64];
    let mut term = wi(IrOp::TermCond, IrTy::Void, 0, 14, NO_VAL, NO_VAL, 3);
    term.fl = FL_SUB;
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: old X0
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 1: 8
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),          // 2: X0 + 8
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),     // 3: SetX(0) BEFORE MemLoad!
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 4: post-SetX GetX(0)
        wi(IrOp::MemLoad, IrTy::I64, 1, 4, NO_VAL, NO_VAL, 3),   // 5: *(u64*)[new X0] (op 1)
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0), // 6: sum
        wi(IrOp::Add64, IrTy::I64, 0, 6, 5, NO_VAL, 0),          // 7: sum + v
        wi(IrOp::SetX, IrTy::Void, 1, 7, NO_VAL, NO_VAL, 0),     // 8: X1 = sum
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0), // 9: cnt
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),  // 10: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 9, 10, NO_VAL, 0),         // 11: cnt - 1
        wi(IrOp::SetX, IrTy::Void, 2, 11, NO_VAL, NO_VAL, 0),    // 12: X2 = cnt - 1
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),  // 13: 0
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 11, 13, NO_VAL, 0), // 14: cnt-1 != 0
        term,                                                    // 15: back-edge
    ];

    let (_, plans) = plan_hw_perm_guards(&imms, &insts);
    assert!(
        analyze_self_loop_iv_plan(&imms, &insts, &plans).is_none(),
        "ivPlan MUST reject GetX after SetX on the same GPR"
    );

    // Execute across page 0 -> unmapped page 1:
    // Start X0 = 0xff0 -> iter 1 reads [0xff8] (valid!), iter 2 sets X0=0x1000 and faults at op 1!
    let wire = encode_test_wire_full(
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
    let blk = compiler.compile_kwir(&wire).expect("compile pre-index loop");

    let mut gva = vec![0u8; 8192];
    gva[0xff8..0x1000].copy_from_slice(&0x1234u64.to_le_bytes());
    let mut hw_perm = vec![0u8; (1 << 20) + 2];
    hw_perm[0] = 0x03;
    hw_perm[1] = 0x00;

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    regs[0] = 0xff0;
    regs[1] = 10;
    regs[2] = 5;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        irqp_ptr: irq.as_ptr() as *const u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    // Iter 1 succeeds (back-edge -4 jl -> 96); iter 2 updates X0=0x1000 then faults at op 1!
    assert_eq!(ret, (96 << 8) | 1);
    assert_eq!(regs[0], 0x1000);
    assert_eq!(regs[1], 10 + 0x1234);
    assert_eq!(regs[2], 4);
}

#[test]
fn p0_3_malformed_operand_types_return_err_not_panic() {
    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");

    let bad_cases: Vec<(&str, Vec<WireInst>, u16)> = vec![
        (
            "Add64 consuming I32",
            vec![
                wi(IrOp::K32, IrTy::I32, 0, 1, 0, NO_VAL, 0),
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            ],
            0,
        ),
        (
            "Add32 consuming I64",
            vec![
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K32, IrTy::I32, 0, 1, 0, NO_VAL, 0),
                wi(IrOp::Add32, IrTy::I32, 0, 0, 1, NO_VAL, 0),
            ],
            0,
        ),
        (
            "Fadd(f64) consuming I64",
            vec![
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::GetF64, IrTy::F64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Fadd, IrTy::F64, 0, 0, 1, NO_VAL, 0),
            ],
            0,
        ),
        (
            "SetX consuming V128",
            vec![
                wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::SetX, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
            ],
            0,
        ),
        (
            "TestCond consuming I64 instead of Flags",
            vec![
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::TestCond, IrTy::I32, 0, 0, NO_VAL, NO_VAL, 0xf0f0),
            ],
            0,
        ),
        (
            "MemStore 8B storing I32",
            vec![
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::K32, IrTy::I32, 0, 7, 0, NO_VAL, 0),
                wi(IrOp::MemStore, IrTy::Void, 0, 0, 1, NO_VAL, 3),
            ],
            FLAG_HAS_MEM | FLAG_HW_MMU,
        ),
        (
            "MemLoad optional flags pointing to I64",
            vec![
                wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::MemLoad, IrTy::I64, 0, 0, 0, NO_VAL, 3),
            ],
            FLAG_HAS_MEM | FLAG_HW_MMU,
        ),
        (
            "Add64 consuming dead instruction",
            vec![
                WireInst {
                    op: IrOp::GetX,
                    ty: IrTy::I64,
                    fl: FL_DEAD,
                    aux: 0,
                    a: NO_VAL,
                    b: NO_VAL,
                    c: NO_VAL,
                    aux16: 0,
                },
                wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            ],
            0,
        ),
    ];

    for (label, insts, flags) in bad_cases {
        let wire = encode_test_wire(&insts, &[], 0x4000, 8, 2, flags);
        assert!(
            matches!(decode_and_verify(&wire), Err(WireError::TypeMismatch { .. })),
            "decode_and_verify should return TypeMismatch for: {label}"
        );
        assert!(
            matches!(compiler.compile_kwir(&wire), Err(WireError::TypeMismatch { .. })),
            "compile_kwir should return TypeMismatch for: {label}"
        );
    }
}

#[test]
fn p1_1_v1_tail_links_works_on_non_ro_sealed_and_self_loop_cold_exits() {
    // 1. `!FLAG_RO_SEALED` straight-line v1 block B (0x4000_1000, n_insn = 5):
    //    if X0 == 0: SideExit(k=1 -> refund 3, target = 0x4000_2000 (v2 C))
    //    else: X1 += 42; BL 0x4000_3000 (FL_W32 set, but !ro_sealed -> NO RAS ret_link!)
    let b_imms = [0x4000_2000u64, 42u64, 0x4000_3000u64];
    let mut bl_goto = wi(IrOp::TermGoto, IrTy::Void, 4, NO_VAL, NO_VAL, NO_VAL, 2);
    bl_goto.fl = FL_W32;
    let b_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Eqz64, IrTy::I32, 0, 0, NO_VAL, NO_VAL, 0),
        wi(IrOp::SideExit, IrTy::Void, 1, 1, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Add64, IrTy::I64, 0, 3, 4, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 5, NO_VAL, NO_VAL, 0),
        bl_goto,
    ];
    let b_wire = encode_test_wire_full(
        &b_insts,
        &b_imms,
        0x4000_1000,
        0,
        0x14,
        0,
        5,
        0, // !FLAG_RO_SEALED!
    );

    // 2. v2 Region C (0x4000_2000, n_insn = 2): X1 += 100; goto 0x4000_9999
    let c_imms = [100u64, 0x4000_9999u64];
    let c_insts = [
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let c_wire = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&c_imms, &c_insts, 0x4000_2000, 0x08, 2)],
    );

    // 3. `v1 self_loop` S (`TermCond(FL_SUB)`) -> allocates 1 link ONLY for its
    //    cold fallthrough exit (0 for the hot back-edge)!
    let s_imms = [1u64, 0u64, 0x4000_4000u64];
    let mut s_term = wi(IrOp::TermCond, IrTy::Void, 0, 5, NO_VAL, NO_VAL, 2);
    s_term.fl = FL_SUB;
    let s_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 2, 4, NO_VAL, 0),
        s_term,
    ];
    let s_wire = encode_test_wire_full(
        &s_insts,
        &s_imms,
        0x4000_4000,
        0,
        0x10,
        0,
        3,
        FLAG_RO_SEALED | FLAG_SELF_LOOP,
    );

    // 4. Pure back-edge `v1 self_loop` G (`TermGoto(FL_SUB)`, no SideExit) -> 0 links!
    let g_imms = [1u64, 0x4000_5000u64];
    let mut g_term = wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1);
    g_term.fl = FL_SUB;
    let g_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        g_term,
    ];
    let g_wire = encode_test_wire_full(
        &g_insts,
        &g_imms,
        0x4000_5000,
        0,
        0x10,
        0,
        2,
        FLAG_RO_SEALED | FLAG_SELF_LOOP,
    );

    let tuning = NativeJitTuning {
        v1_tail_links: true,
        ..NativeJitTuning::default()
    };
    let mut compiler = NativeJitCompiler::with_tuning(tuning).expect("init compiler");
    let blk_b = compiler.compile_kwir(&b_wire).expect("compile !ro_sealed v1 B");
    let blk_c = compiler.compile_kwir(&c_wire).expect("compile v2 C");
    let blk_s = compiler.compile_kwir(&s_wire).expect("compile v1 self_loop S");
    let blk_g = compiler.compile_kwir(&g_wire).expect("compile pure-goto v1 self_loop G");

    assert!(!blk_b.ro_sealed);
    // B has 1 SideExit link + 1 TermGoto link = 2 (NO RAS ret_link since !ro_sealed!).
    assert_eq!(blk_b.link_end - blk_b.link_start, 2);
    // S is a `TermCond(FL_SUB)` self_loop -> 1 link ONLY for its cold fallthrough exit!
    assert_eq!(blk_s.link_end - blk_s.link_start, 1);
    // G is a pure back-edge `TermGoto(FL_SUB)` self_loop -> 0 links!
    assert_eq!(blk_g.link_end - blk_g.link_start, 0);

    // Tier-1 SpeedRecompiler MUST match Tier-0 for B (2 links), S (1 link), and G (0 links)!
    let mut recomp = SpeedRecompiler::new(tuning).expect("init SpeedRecompiler");
    let (b_base, b_len) = compiler
        .link_range_base_ptr(blk_b.link_start, blk_b.link_end)
        .expect("B links");
    assert_eq!(b_len, 2);
    let b_t1_code = recomp
        .recompile_with_existing_links(&b_wire, b_base, b_len)
        .expect("Tier-1 recompile !ro_sealed v1 B");
    let blk_b1 = compiler
        .install_precompiled_code(&b_t1_code, blk_b)
        .expect("install Tier-1 B");

    let (s_base, s_len) = compiler
        .link_range_base_ptr(blk_s.link_start, blk_s.link_end)
        .expect("S links");
    assert_eq!(s_len, 1);
    let s_t1_code = recomp
        .recompile_with_existing_links(&s_wire, s_base, s_len)
        .expect("Tier-1 recompile v1 self_loop S with 1 cold-exit link");
    assert!(!s_t1_code.is_empty());

    let g_t1_code = recomp
        .recompile_with_existing_links(&g_wire, std::ptr::null_mut(), 0)
        .expect("Tier-1 recompile pure-goto v1 self_loop G with 0 links");
    assert!(!g_t1_code.is_empty());

    // Prelink B's SideExit (0x4000_2000) -> C, execute Tier-1 B with X0 = 0!
    assert_eq!(
        compiler
            .prelink_range(blk_b.link_start, blk_b.link_end, |pc| {
                if pc == 0x4000_2000 {
                    Some((3, blk_c.func as usize, 0, 2, 0x8003))
                } else {
                    None
                }
            })
            .len(),
        1
    );

    let mut regs = [0u64; 40];
    regs[0] = 0; // triggers SideExit -> tail-calls C directly!
    regs[1] = 7;
    let mut cur_val: i64 = 0;
    let mut cur_slot: u32 = 0x8001;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        cur_ptr: &mut cur_val as *mut i64,
        cur_slot_ptr: &mut cur_slot as *mut u32,
        ..Default::default()
    };
    // Budget: 50 + (5 - 2) SideExit refund - 2 (C) = 51!
    let ret = unsafe { compiler.call_block(blk_b1.func, &mut ctx, 50) };
    assert_eq!(ret, (51 << 8) | CODE_DONE);
    assert_eq!(regs[1], 107);
    assert_eq!(regs[32], 0x4000_9999);
    assert_eq!(cur_slot, 0x8003);
}

#[test]
fn p1_3_self_loop_defer_loop_nzcv_preserves_flags_on_mem_fault() {
    // Self-loop where `MemLoad` (op 0) runs BEFORE `FlagsSub` (live at TermCond):
    //   v = *(u64*)[X0]; X0 += 8; X1 = X1 - 1; FlagsSub(X1, 0); if NE loop
    // Iter 1: reads [0xff8] (valid), sets X1=1, FlagsSub(1, 0) -> NZCV = C (0x2000_0000).
    // Iter 2: reads [0x1000] (unmapped!) -> faults at op 0 BEFORE FlagsSub runs!
    // Architectural `regs.nzcv` MUST equal 0x2000_0000 from Iter 1 (NOT stale 0)!
    let imms = [8u64, 1u64, 0u64, 0x4000_0040u64];
    let mut term = wi(IrOp::TermCond, IrTy::Void, 0, 10, 9, NO_VAL, 3);
    term.fl = FL_SUB;
    let insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: ptr
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),   // 1: *(u64*)ptr (op 0)
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 2: 8
        wi(IrOp::Add64, IrTy::I64, 0, 0, 2, NO_VAL, 0),          // 3: ptr + 8
        wi(IrOp::SetX, IrTy::Void, 0, 3, NO_VAL, NO_VAL, 0),     // 4: X0 = ptr + 8
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0), // 5: cnt
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),  // 6: 1
        wi(IrOp::Sub64, IrTy::I64, 0, 5, 6, NO_VAL, 0),          // 7: cnt - 1
        wi(IrOp::SetX, IrTy::Void, 1, 7, NO_VAL, NO_VAL, 0),     // 8: X1 = cnt - 1
        wi(IrOp::FlagsSub, IrTy::Flags, 0, 5, 6, NO_VAL, 0),     // 9: SUBS X1, X1, #1 (2 - 1 -> C=1)
        wi(IrOp::TestCond, IrTy::I32, 0, 9, NO_VAL, NO_VAL, 0x0f0f), // 10: NE
        term,                                                    // 11: back-edge (wi.b = 9)
    ];
    let wire = encode_test_wire_full(
        &insts,
        &imms,
        0x4000_0000,
        0x40,
        0x50,
        0,
        4,
        FLAG_SELF_LOOP | FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    let mut compiler = NativeJitCompiler::with_tuning(NativeJitTuning {
        full_hw_perm: true,
        ..NativeJitTuning::default()
    })
    .expect("init compiler");
    let blk = compiler.compile_kwir(&wire).expect("compile loop");

    let mut gva = vec![0u8; 8192];
    let mut hw_perm = vec![0u8; (1 << 20) + 2];
    hw_perm[0] = 0x03;
    hw_perm[1] = 0x00;

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    regs[0] = 0xff8;
    regs[1] = 2;
    regs[33] = 0; // initial NZCV = 0
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        irqp_ptr: irq.as_ptr() as *const u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    assert_eq!(ret, (96 << 8) | 0); // faults at op 0 on iter 2
    assert_eq!(regs[0], 0x1000);
    assert_eq!(regs[1], 1);
    assert_eq!(
        regs[33] as u32, 0x2000_0000,
        "architectural NZCV from iteration 1 must be committed before iteration 2 memory fault"
    );
}

#[test]
fn p1_4_wire_bounds_n_insn_zero_refund_jl_packed_handback_op_and_v2_mflags() {
    // 1. v1 n_insn == 0 rejected.
    let zero_ninsn = encode_test_wire(&[], &[], 0x4000, 0, 0, 0);
    assert!(matches!(
        decode_and_verify(&zero_ninsn),
        Err(WireError::InvalidRegionHeader("v1 n_insn == 0"))
    ));

    // 2. v1 SideExit / MemLoad aux >= n_insn rejected.
    let bad_se = encode_test_wire(
        &[
            wi(IrOp::K32, IrTy::I32, 0, 1, 0, NO_VAL, 0),
            wi(IrOp::SideExit, IrTy::Void, 2, 0, NO_VAL, NO_VAL, 0),
        ],
        &[0x5000],
        0x4000,
        8,
        2, // aux=2 >= n_insn=2!
        0,
    );
    assert!(decode_and_verify(&bad_se).is_err());

    let bad_mem_aux = encode_test_wire(
        &[
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::MemLoad, IrTy::I64, 3, 0, NO_VAL, NO_VAL, 3),
        ],
        &[],
        0x4000,
        8,
        2, // aux=3 >= n_insn=2!
        FLAG_HAS_MEM | FLAG_HW_MMU,
    );
    assert!(decode_and_verify(&bad_mem_aux).is_err());

    // 3. Cumulative RefundJl >= n_insn rejected.
    let bad_refund = encode_test_wire(
        &[
            wi(IrOp::K32, IrTy::I32, 0, 1, 0, NO_VAL, 0),
            wi(IrOp::RefundJl, IrTy::Void, 2, 0, NO_VAL, NO_VAL, 0),
            wi(IrOp::RefundJl, IrTy::Void, 2, 0, NO_VAL, NO_VAL, 0),
        ],
        &[],
        0x4000,
        16,
        4, // 2 + 2 == 4 >= n_insn!
        0,
    );
    assert!(decode_and_verify(&bad_refund).is_err());

    // 4. Unknown v2 member flags rejected.
    let mut v2_bad_flags = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&[], &[], 0x4000_0000, 4, 1)],
    );
    // Member 0 m_flags is at byte offset 32..34; set unknown bit 15.
    v2_bad_flags[32..34].copy_from_slice(&(1u16 << 15).to_le_bytes());
    assert!(matches!(
        decode_and_verify_v2(&v2_bad_flags),
        Err(WireError::InvalidMemberDesc {
            member: 0,
            reason: "unknown member flags"
        })
    ));

    // 5. Packed `handback_op = (handler_id << 8) | k`:
    //    rejects k >= 64, accepts k < 64 with non-zero high byte, and masks to `k` on return!
    let bad_hb = encode_test_wire_full(&[], &[], 0x4000, 0, 8, (7 << 8) | 64, 4, FLAG_PARTIAL_HANDBACK);
    assert!(decode_and_verify(&bad_hb).is_err());

    let packed_hb_v1 = encode_test_wire_full(
        &[
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        ],
        &[77],
        0x4000,
        0,
        16,
        (0x09 << 8) | 3, // packed o.h = 9, k = 3
        4,
        FLAG_PARTIAL_HANDBACK,
    );
    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    let blk_v1 = compiler.compile_kwir(&packed_hb_v1).expect("compile packed hb v1");
    let mut regs = [0u64; 40];
    let mut ctx = make_ctx(&mut regs);
    let ret_v1 = unsafe { compiler.call_block(blk_v1.func, &mut ctx, 42) };
    assert_eq!(ret_v1, (42 << 8) | 3);
    assert_eq!(regs[0], 77);

    // Also verify packed `handback_op` in v2 region!
    let mut packed_hb_v2 = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&[88u64], &[
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        ], 0x4000_0000, 16, 4)],
    );
    packed_hb_v2[32..34].copy_from_slice(&FLAG_PARTIAL_HANDBACK.to_le_bytes()); // m_flags
    packed_hb_v2[42..44].copy_from_slice(&(((0x12u16) << 8) | 5).to_le_bytes()); // handback_op
    let blk_v2 = compiler.compile_kwir(&packed_hb_v2).expect("compile packed hb v2");
    let mut cur_val: i64 = 0;
    let mut ctx2 = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        cur_ptr: &mut cur_val as *mut i64,
        ..Default::default()
    };
    let ret_v2 = unsafe { compiler.call_block(blk_v2.func, &mut ctx2, 42) };
    assert_eq!(ret_v2, (42 << 8) | 5);
    assert_eq!(regs[0], 88);
}

#[test]
fn p2_trampoline_clamping_arena_empty_and_atomic_rmw_rw_perm() {
    // 1. Arena rejects empty code buffers.
    let mut arena = NativeCodeArena::new();
    assert!(arena.emit_raw_aligned(&[], 4).is_err());
    assert!(arena.emit_sealed_trampoline(&[]).is_err());

    // 2. Entry trampoline clamps negative `jl` to 0 and `entry_m > 255` to 255 (never wraps to 0!).
    let m0_imms = [111u64, 0x5000u64];
    let m0_insts = [
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let m1_imms = [222u64, 0x6000u64];
    let m1_insts = [
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let v2 = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[
            (&m0_imms, &m0_insts, 0x4000_0000, 8, 2),
            (&m1_imms, &m1_insts, 0x4000_0008, 8, 2),
        ],
    );
    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    let blk = compiler.compile_kwir(&v2).expect("compile 2-member v2");

    let mut regs = [0u64; 40];
    let mut cur_val: i64 = 0;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        cur_ptr: &mut cur_val as *mut i64,
        cur_entry: 0,
        ..Default::default()
    };
    // Negative `jl = -5` must clamp to 0!
    let ret_neg = unsafe { compiler.call_block(blk.func, &mut ctx, -5) };
    assert_eq!(ret_neg, (0 << 8) | CODE_DONE);
    assert_eq!(regs[0], 111);

    // `entry_m = 256` must clamp to 255 -> hits `bail_blk` (`CODE_DONE_STOP`), NOT wrap to member 0!
    regs[0] = 999;
    ctx.cur_entry = 256;
    let ret_oob_em = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(ret_oob_em, (50 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 999);

    // 3. `AtomicRmw` and `AtomicCas` require BOTH Read and Write (`req_mask = 3`).
    let rmw_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::AtomicRmw, IrTy::I64, 0, 0, 1, NO_VAL, 3),
        wi(IrOp::SetX, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),
    ];
    let cas_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::AtomicCas, IrTy::I64, 0, 0, 1, 2, 3),
        wi(IrOp::SetX, IrTy::Void, 3, 3, NO_VAL, NO_VAL, 0),
    ];
    let rmw_wire = encode_test_wire(&rmw_insts, &[], 0x4000, 8, 2, FLAG_HAS_MEM | FLAG_HW_MMU);
    let cas_wire = encode_test_wire(&cas_insts, &[], 0x4000, 8, 2, FLAG_HAS_MEM | FLAG_HW_MMU);
    let rmw_blk = compiler.compile_kwir(&rmw_wire).expect("compile rmw");
    let cas_blk = compiler.compile_kwir(&cas_wire).expect("compile cas");

    let mut gva = vec![0u8; 8192];
    let mut hw_perm = [0u8; 4];
    hw_perm[0] = 0x02; // W-only (missing R bit!)
    hw_perm[1] = 0x03; // R|W
    let mut mctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        ..Default::default()
    };

    // Page 0 (W-only = 0x02) MUST hand back at op 0 for both RMW and CAS!
    regs[0] = 0x100;
    regs[1] = 5;
    regs[2] = 10;
    assert_eq!(unsafe { compiler.call_block(rmw_blk.func, &mut mctx, 30) }, (30 << 8) | 0);
    assert_eq!(unsafe { compiler.call_block(cas_blk.func, &mut mctx, 30) }, (30 << 8) | 0);

    // Page 1 (R|W = 0x03) succeeds for both!
    regs[0] = 0x1100;
    regs[1] = 5;
    assert_eq!(
        unsafe { compiler.call_block(rmw_blk.func, &mut mctx, 30) },
        (30 << 8) | CODE_DONE
    );
    assert_eq!(regs[2], 0);
    regs[1] = 5;
    regs[2] = 99;
    assert_eq!(
        unsafe { compiler.call_block(cas_blk.func, &mut mctx, 30) },
        (30 << 8) | CODE_DONE
    );
    assert_eq!(regs[3], 5);
    assert_eq!(u64::from_le_bytes(gva[0x1100..0x1108].try_into().unwrap()), 99);
}

#[test]
fn part_b_relocatable_kwbin_round_trip_live_tail_ras_pic_xfer_and_speed_recompiler() {
    // 1. Fingerprint determinism & sensitivity to opt_level and tuning flags.
    let t0_tuning = NativeJitTuning {
        opt_level: "none",
        v1_tail_links: true,
        ..NativeJitTuning::default()
    };
    let t0_alt_tuning = NativeJitTuning {
        full_hw_perm: true,
        ..t0_tuning
    };
    let mut comp_a = NativeJitCompiler::with_tuning(t0_tuning).expect("comp_a");
    let comp_a2 = NativeJitCompiler::with_tuning(t0_tuning).expect("comp_a2");
    let comp_alt = NativeJitCompiler::with_tuning(t0_alt_tuning).expect("comp_alt");
    let mut recomp = SpeedRecompiler::new(t0_tuning).expect("recomp");

    let fp_a = comp_a.isa_abi_fingerprint();
    let fp_a2 = comp_a2.isa_abi_fingerprint();
    let fp_alt = comp_alt.isa_abi_fingerprint();
    let fp_speed = recomp.isa_abi_fingerprint();
    assert_eq!(fp_a.len(), 32);
    assert!(fp_a.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(fp_a, fp_a2);
    assert_ne!(fp_a, fp_alt);
    assert_ne!(fp_a, fp_speed);

    // 2. Build 4 diverse blocks:
    //    - Region A (v2, ro_sealed):
    //      M0 (0x4000_0000): X30 = 0x4000_0010; BL 0x4000_1000 (RAS push + static TailLink)
    //      M1 (0x4000_0010): X0 += 100; goto 0x4000_2000 (static TailLink -> v1 C!)
    //    - Region B (v2, ro_sealed):
    //      M0 (0x4000_1000): X0 += 7; RET X30 (RAS pop + 2-way PIC + native_xfer!)
    //    - Straight-line !ro_sealed v1 block C (0x4000_2000):
    //      X0 += 1000; goto 0x4000_9999 (static TailLink!)
    //    - `v1 self_loop` D (0x4000_3000) tested with `irqp_ptr == null` (0 relocs, ASLR-free!)
    let mut bl_goto = wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1);
    bl_goto.fl = FL_W32;
    let ra_m0_imms = [0x4000_0010u64, 0x4000_1000u64];
    let ra_m0_insts = [
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 30, 0, NO_VAL, NO_VAL, 0),
        bl_goto,
    ];
    let ra_m1_imms = [100u64, 0x4000_2000u64];
    let ra_m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let ra_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[
            (&ra_m0_imms, &ra_m0_insts, 0x4000_0000, 0x10, 2),
            (&ra_m1_imms, &ra_m1_insts, 0x4000_0010, 0x10, 3),
        ],
    );

    let mut ret_ind = wi(IrOp::TermIndirect, IrTy::Void, 0, 4, NO_VAL, NO_VAL, 0);
    ret_ind.fl = FL_SIGNED;
    let rb_imms = [7u64];
    let rb_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 30, NO_VAL, NO_VAL, NO_VAL, 0),
        ret_ind,
    ];
    let rb_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&rb_imms, &rb_insts, 0x4000_1000, 0x08, 2)],
    );

    let c_imms = [1000u64, 0x4000_9999u64];
    let c_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let c_bytes = encode_test_wire_full(&c_insts, &c_imms, 0x4000_2000, 0, 0x10, 0, 4, 0);

    let d_imms = [1u64, 0u64, 0x4000_3000u64];
    let mut d_term = wi(IrOp::TermCond, IrTy::Void, 0, 5, NO_VAL, NO_VAL, 2);
    d_term.fl = FL_SUB;
    let d_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 2, 4, NO_VAL, 0),
        d_term,
    ];
    let d_bytes = encode_test_wire_full(
        &d_insts,
        &d_imms,
        0x4000_3000,
        0,
        0x10,
        0,
        2,
        FLAG_SELF_LOOP,
    );

    // Compile relocatable artifacts in `comp_a` (single compilation pass each!).
    let (a_orig, art_a) = comp_a.compile_kwir_relocatable(&ra_bytes).expect("reloc A");
    let (_b_orig, art_b) = comp_a.compile_kwir_relocatable(&rb_bytes).expect("reloc B");
    let (_c_orig, art_c) = comp_a.compile_kwir_relocatable(&c_bytes).expect("reloc C");
    let (_d_orig, art_d) = comp_a.compile_kwir_relocatable(&d_bytes).expect("reloc D");

    assert_eq!(art_a.link_count(), 2);
    assert_eq!(art_a.relocs.len(), 2);
    assert_eq!(art_b.link_count(), 2); // 2-way PIC pair referenced by link0
    assert_eq!(art_b.relocs.len(), 1);
    assert_eq!(art_c.link_count(), 1);
    assert_eq!(art_c.relocs.len(), 1);
    assert_eq!(art_d.link_count(), 1); // 1 cold fallthrough link (0 for back-edge!)
    assert_eq!(art_d.relocs.len(), 1);

    // Verify binary round-trip + corruption rejection.
    let bin_a = art_a.to_bytes();
    let bin_b = art_b.to_bytes();
    let bin_c = art_c.to_bytes();
    let bin_d = art_d.to_bytes();
    assert_eq!(&bin_a[0..4], &KWRA_MAGIC);
    assert_eq!(RelocatableKwirArtifact::from_bytes(&bin_a).unwrap(), art_a);
    assert_eq!(RelocatableKwirArtifact::from_bytes(&bin_b).unwrap(), art_b);
    assert_eq!(RelocatableKwirArtifact::from_bytes(&bin_c).unwrap(), art_c);
    assert_eq!(RelocatableKwirArtifact::from_bytes(&bin_d).unwrap(), art_d);

    // Truncated / bad magic / trailing garbage / OOB reloc must all fail cleanly.
    assert!(RelocatableKwirArtifact::from_bytes(&bin_a[..10]).is_err());
    let mut bad_magic = bin_a.clone();
    bad_magic[0] = b'X';
    assert!(RelocatableKwirArtifact::from_bytes(&bad_magic).is_err());
    let mut trailing = bin_a.clone();
    trailing.push(0);
    assert!(RelocatableKwirArtifact::from_bytes(&trailing).is_err());

    // 3. Install deserialized `.kwbin` artifacts into a BRAND-NEW `NativeJitCompiler`
    //    allocated BEFORE dropping `comp_a` (guaranteeing distinct `mmap` arena and
    //    `TailLinkPool` heap addresses!), then drop `comp_a` before executing!
    let a_orig_addr = a_orig.func as usize;
    let (a_orig_link_base, _) = comp_a
        .link_range_base_ptr(a_orig.link_start, a_orig.link_end)
        .expect("orig A links");
    let a_orig_link_addr = a_orig_link_base as usize;

    let mut comp_fresh = NativeJitCompiler::with_tuning(t0_tuning).expect("comp_fresh");
    // Advance fresh TailLinkPool by 17 slots so slot indices differ from `comp_a`.
    let _ = comp_fresh.tail_links.alloc_contiguous(17);

    let art_a_loaded = RelocatableKwirArtifact::from_bytes(&bin_a).unwrap();
    let art_b_loaded = RelocatableKwirArtifact::from_bytes(&bin_b).unwrap();
    let art_c_loaded = RelocatableKwirArtifact::from_bytes(&bin_c).unwrap();
    let art_d_loaded = RelocatableKwirArtifact::from_bytes(&bin_d).unwrap();

    let blk_a = comp_fresh
        .install_relocatable_artifact(&art_a_loaded)
        .expect("install A");
    let blk_b = comp_fresh
        .install_relocatable_artifact(&art_b_loaded)
        .expect("install B");
    let blk_c = comp_fresh
        .install_relocatable_artifact(&art_c_loaded)
        .expect("install C");
    let blk_d = comp_fresh
        .install_relocatable_artifact(&art_d_loaded)
        .expect("install D");

    let (a_fresh_link_base, _) = comp_fresh
        .link_range_base_ptr(blk_a.link_start, blk_a.link_end)
        .expect("fresh A links");
    assert_ne!(blk_a.func as usize, a_orig_addr);
    assert_ne!(a_fresh_link_base as usize, a_orig_link_addr);
    assert_eq!(blk_a.link_start, 17);
    assert_eq!(blk_a.link_end, 19);

    // Drop `comp_a` completely BEFORE executing anything in `comp_fresh`!
    drop(comp_a);

    // Prelink A.M0 -> B (0x4000_1000) and A.M1 -> C (0x4000_2000).
    assert_eq!(
        comp_fresh
            .prelink_range(blk_a.link_start, blk_a.link_end, |pc| {
                match pc {
                    0x4000_1000 => Some((2, blk_b.func as usize, 0, 2, 0x8002)),
                    0x4000_2000 => Some((3, blk_c.func as usize, 0, 4, 0x8003)),
                    _ => None,
                }
            })
            .len(),
        2
    );

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut cur_val: i64 = 0;
    let mut cur_slot: u32 = 0x8001;
    let mut native_xfer = vec![TailLink::default(); NATIVE_XFER_LEN];
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_ptr: &mut cur_val as *mut i64,
        cur_slot_ptr: &mut cur_slot as *mut u32,
        native_xfer_ptr: native_xfer.as_ptr(),
        ..Default::default()
    };

    // Execute full chain: A.M0 (BL + RAS push) -> B (RET + RAS pop) -> A.M1 -> C -> exit!
    // Budget: 100 - 2 (B) - 3 (A.M1) - 4 (C) = 91!
    regs[0] = 5;
    let ret = unsafe { comp_fresh.call_block(blk_a.func, &mut ctx, 100) };
    assert_eq!(ret, (91 << 8) | CODE_DONE);
    assert_eq!(regs[0], 5 + 7 + 100 + 1000);
    assert_eq!(regs[32], 0x4000_9999);
    assert_eq!(cur_slot, 0x8003);
    assert_eq!(cur_val, -1);

    // Execute B directly with `ras_depth == 0` -> exercises relocated 2-way PIC + `native_xfer`!
    regs[0] = 1;
    regs[30] = 0x4000_2000; // C
    ctx.ras_depth = 0;
    ctx.pending_link = std::ptr::null_mut();
    let r_pic_miss = unsafe { comp_fresh.call_block(blk_b.func, &mut ctx, 50) };
    assert_eq!(r_pic_miss, (50 << 8) | CODE_DONE);
    assert!(!ctx.pending_link.is_null());
    // Fill PIC slot 0 & slot 1, then hit a 3rd target via `native_xfer`!
    let slot0 = ctx.pending_link;
    let slot1 = unsafe { slot0.add(1) };
    unsafe {
        *slot0 = TailLink {
            target_fn: blk_c.func as usize,
            target_pc: 0x4000_2000,
            entry_and_ninsn: 4u64 << 32,
            slot_word: 0x8003,
        };
        *slot1 = TailLink {
            target_fn: blk_a.func as usize,
            target_pc: 0x4000_0010,
            entry_and_ninsn: 1u64 | (3u64 << 32),
            slot_word: 0x8001,
        };
    }
    // Hit PIC slot 0 -> C!
    regs[0] = 10;
    regs[30] = 0x4000_2000;
    let r_pic0 = unsafe { comp_fresh.call_block(blk_b.func, &mut ctx, 50) };
    assert_eq!(r_pic0, ((50 - 4) << 8) | CODE_DONE);
    assert_eq!(regs[0], 10 + 7 + 1000);
    // Hit `native_xfer` for 3rd target (0x4000_0000 -> A.M0 -> B -> A.M1 -> C)!
    let nx_i = native_xfer_idx(0x4000_0000);
    native_xfer[nx_i] = TailLink {
        target_fn: blk_a.func as usize,
        target_pc: 0x4000_0000,
        entry_and_ninsn: 2u64 << 32,
        slot_word: 0x8001,
    };
    regs[0] = 2;
    regs[30] = 0x4000_0000;
    ctx.ras_depth = 0;
    let r_nx = unsafe { comp_fresh.call_block(blk_b.func, &mut ctx, 100) };
    assert_eq!(r_nx, ((100 - 2 - 2 - 3 - 4) << 8) | CODE_DONE);
    assert_eq!(regs[0], 2 + 7 + 7 + 100 + 1000);

    // Execute relocated `v1 self_loop` D with `irqp_ptr == null` (position-independent)!
    regs[0] = 5;
    let mut ctx_null_irq = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: std::ptr::null(),
        ..Default::default()
    };
    let r_d = unsafe { comp_fresh.call_block(blk_d.func, &mut ctx_null_irq, 50) };
    assert_eq!(r_d, ((50 - 4 * 2) << 8) | CODE_DONE);
    assert_eq!(regs[0], 0);

    // 4. `SpeedRecompiler::recompile_relocatable` -> serialize -> deserialize -> live hot-swap
    //    onto existing prelinked `blk_a`'s TailLinks, free Tier-0 `blk_a`, execute Tier-1!
    let art_a_t1 = recomp
        .recompile_relocatable(&ra_bytes)
        .expect("SpeedRecompiler::recompile_relocatable A");
    let bin_a_t1 = art_a_t1.to_bytes();
    let art_a_t1_loaded = RelocatableKwirArtifact::from_bytes(&bin_a_t1).unwrap();
    let blk_a_t1 = comp_fresh
        .install_relocatable_artifact_with_existing_links(&art_a_t1_loaded, blk_a)
        .expect("hot-swap Tier-1 relocatable A onto Tier-0 links");
    assert!(comp_fresh.free_block(blk_a.func, blk_a.code_len));

    regs[0] = 20;
    ctx.ras_top = 0;
    ctx.ras_depth = 0;
    cur_slot = 0x8001;
    let r_t1 = unsafe { comp_fresh.call_block(blk_a_t1.func, &mut ctx, 100) };
    assert_eq!(r_t1, (91 << 8) | CODE_DONE);
    assert_eq!(regs[0], 20 + 7 + 100 + 1000);
    assert_eq!(regs[32], 0x4000_9999);
    assert_eq!(cur_slot, 0x8003);
}

#[allow(clippy::type_complexity)]
fn encode_test_region_v2_full(
    flags: u16,
    pc_base: u64,
    members_data: &[(&[u64], &[WireInst], u64, u16, u16, u32, u32)],
) -> Vec<u8> {
    let n_members = members_data.len();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&KWIR_VERSION_V2.to_le_bytes());
    bytes.extend_from_slice(&flags.to_le_bytes());
    bytes.extend_from_slice(&(n_members as u16).to_le_bytes());
    bytes.extend_from_slice(&0u16.to_le_bytes()); // reserved
    bytes.extend_from_slice(&0u32.to_le_bytes()); // hw_perm_off
    bytes.extend_from_slice(&pc_base.to_le_bytes());
    bytes.extend_from_slice(&64u32.to_le_bytes()); // cur_entry_off
    bytes.extend_from_slice(&72u32.to_le_bytes()); // cur_off

    let mut cur_off = KWIR_V2_HEADER_SIZE + n_members * KWIR_V2_MEMBER_SIZE;
    for &(imms, insts, spc, end_off, n_insn, expected_op, block_off) in members_data {
        bytes.extend_from_slice(&0u16.to_le_bytes()); // m_flags
        bytes.extend_from_slice(&(insts.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&(imms.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&n_insn.to_le_bytes());
        bytes.extend_from_slice(&end_off.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes()); // handback_op
        bytes.extend_from_slice(&expected_op.to_le_bytes());
        bytes.extend_from_slice(&spc.to_le_bytes());
        bytes.extend_from_slice(&block_off.to_le_bytes());
        bytes.extend_from_slice(&(cur_off as u32).to_le_bytes());
        cur_off += imms.len() * 8 + insts.len() * KWIR_INST_SIZE;
    }
    for &(imms, insts, _, _, _, _, _) in members_data {
        for &imm in imms {
            bytes.extend_from_slice(&imm.to_le_bytes());
        }
        for wi in insts {
            bytes.push(wi.op as u8);
            bytes.push(wi.ty as u8);
            bytes.push(wi.fl);
            bytes.push(wi.aux);
            bytes.extend_from_slice(&wi.a.to_le_bytes());
            bytes.extend_from_slice(&wi.b.to_le_bytes());
            bytes.extend_from_slice(&wi.c.to_le_bytes());
            bytes.extend_from_slice(&wi.aux16.to_le_bytes());
        }
    }
    bytes
}

fn canonical_bytes_of(wire: &[u8]) -> Result<(Vec<u8>, CanonicalKwirMeta), WireError> {
    let mut out = Vec::new();
    let meta = feed_canonical_kwir_bytes(wire, |chunk| out.extend_from_slice(chunk))?;
    Ok((out, meta))
}

#[test]
fn aslr_pc_relocatable_v1_v2_canonical_hash_and_rebase_execution() {
    const BASE_A: u64 = 0x0000_7f10_1234_0000;
    const BASE_B: u64 = 0x0000_7f99_abcd_0000;
    // Data constant intentionally equal to `BASE_A + 0x10`: MUST NEVER rebase!
    const DATA_CONST: u64 = 0x0000_7f10_1234_0010;

    // -------------------------------------------------------------------------
    // Part 1: PIE v1 blocks (straight-line with PcRel/K64/SideExit/TermCond,
    //         TermSvc, and self_loop with IRQ & budget stop).
    // -------------------------------------------------------------------------
    let build_v1_main = |base: u64, with_junk: bool| -> Vec<u8> {
        let mut imms = vec![
            0x1234u64,           // [0] PcRel delta
            DATA_CONST,          // [1] K64 data constant (NOT PC!)
            1u64,                // [2] cmp 1
            base + 0x400,        // [3] SideExit target
            2u64,                // [4] cmp 2
            base + 0x500,        // [5] TermCond taken target
        ];
        if with_junk {
            imms.push(0xdead_beef_cafe_babe); // extra orphan dead imm!
            imms.push(base + 0x7777);
        }
        let mut insts = vec![
            wi(IrOp::PcRel, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: pc_base + 0x1234
            wi(IrOp::SetX, IrTy::Void, 1, 0, NO_VAL, NO_VAL, 0),      // 1: X1 = PcRel
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),   // 2: K64(DATA_CONST)
            wi(IrOp::SetX, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),      // 3: X2 = DATA_CONST
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 4: X0
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),   // 5: 1
            wi(IrOp::Cmp64, IrTy::I32, IrCmp::Eq as u8, 4, 5, NO_VAL, 0), // 6: X0 == 1
            wi(IrOp::SideExit, IrTy::Void, 1, 6, NO_VAL, NO_VAL, 3),  // 7: SideExit -> base + 0x400
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 4),   // 8: 2
            wi(IrOp::Cmp64, IrTy::I32, IrCmp::Eq as u8, 4, 8, NO_VAL, 0), // 9: X0 == 2
            wi(IrOp::TermCond, IrTy::Void, 2, 9, NO_VAL, NO_VAL, 5),  // 10: taken base+0x500 / fall base+0x60
        ];
        if with_junk {
            insts.push(wi(IrOp::Nop, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0));
            insts.push(WireInst {
                op: IrOp::K64,
                ty: IrTy::I64,
                fl: FL_DEAD,
                aux: 0,
                a: NO_VAL,
                b: NO_VAL,
                c: NO_VAL,
                aux16: 6,
            });
        }
        encode_test_wire_full(&insts, &imms, base, 0, 0x60, 0, 4, FLAG_PIC_PC)
    };

    let v1_a = build_v1_main(BASE_A, false);
    let v1_b = build_v1_main(BASE_B, true);
    let (v1_canon_a, v1_meta_a) = canonical_bytes_of(&v1_a).expect("canon v1_a");
    let (v1_canon_b, v1_meta_b) = canonical_bytes_of(&v1_b).expect("canon v1_b");
    assert_eq!(
        v1_canon_a, v1_canon_b,
        "PIE v1 canonical wire stream must be byte-identical across ASLR bases & orphan dead imms"
    );
    assert!(v1_meta_a.pc_relocatable);
    assert_eq!(v1_meta_a.pc_base, BASE_A);
    assert!(!v1_meta_a.is_region);
    assert!(v1_meta_b.pc_relocatable);
    assert_eq!(v1_meta_b.pc_base, BASE_B);

    // PIE v1 self_loop (tests v1_prologue_irq_stop_blk & emit_back_edge stop_blk SLOT_PC_OFF).
    let build_v1_loop = |base: u64| -> Vec<u8> {
        let imms = [1u64, 0u64, base + 0x20];
        let mut back = wi(IrOp::TermCond, IrTy::Void, 0, 5, NO_VAL, NO_VAL, 2);
        back.fl = FL_SUB;
        let insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 2, 4, NO_VAL, 0),
            back,
        ];
        encode_test_wire_full(
            &insts,
            &imms,
            base,
            0x20,
            0x40,
            0,
            3,
            FLAG_PIC_PC | FLAG_SELF_LOOP,
        )
    };
    let v1_loop_a = build_v1_loop(BASE_A);
    let v1_loop_b = build_v1_loop(BASE_B);
    assert_eq!(
        canonical_bytes_of(&v1_loop_a).unwrap().0,
        canonical_bytes_of(&v1_loop_b).unwrap().0
    );

    // PIE v1 TermSvc block.
    let v1_svc_a = encode_test_wire_full(
        &[wi(IrOp::TermSvc, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0)],
        &[],
        BASE_A,
        0,
        0x1c,
        0,
        2,
        FLAG_PIC_PC,
    );

    // Compile all PIE v1 artifacts at BASE_A (without v1_tail_links so cold SideExit /
    // TermCond select paths are covered!).
    let mut comp_v1 = NativeJitCompiler::with_tuning(NativeJitTuning {
        opt_level: "none",
        v1_tail_links: false,
        ..NativeJitTuning::default()
    })
    .expect("comp_v1");
    let (_, art_v1_main) = comp_v1.compile_kwir_relocatable(&v1_a).expect("compile v1_a");
    let (_, art_v1_loop) = comp_v1
        .compile_kwir_relocatable(&v1_loop_a)
        .expect("compile v1_loop_a");
    let (_, art_v1_svc) = comp_v1
        .compile_kwir_relocatable(&v1_svc_a)
        .expect("compile v1_svc_a");
    assert!(art_v1_main.is_pc_relocatable());
    assert_eq!(art_v1_main.pc_base(), 0);
    assert!(!art_v1_main.pc_relocs.is_empty());
    assert!(art_v1_loop.is_pc_relocatable());
    assert!(!art_v1_loop.pc_relocs.is_empty());
    assert!(art_v1_svc.is_pc_relocatable());
    assert!(!art_v1_svc.pc_relocs.is_empty());

    let v1_main_bytes = art_v1_main.to_bytes();
    let v1_loop_bytes = art_v1_loop.to_bytes();
    let v1_svc_bytes = art_v1_svc.to_bytes();
    drop(comp_v1);

    let mut comp_v1_fresh = NativeJitCompiler::with_tuning(NativeJitTuning {
        opt_level: "none",
        v1_tail_links: false,
        ..NativeJitTuning::default()
    })
    .expect("comp_v1_fresh");
    let art_v1_main_re = RelocatableKwirArtifact::from_bytes(&v1_main_bytes).unwrap();
    let art_v1_loop_re = RelocatableKwirArtifact::from_bytes(&v1_loop_bytes).unwrap();
    let art_v1_svc_re = RelocatableKwirArtifact::from_bytes(&v1_svc_bytes).unwrap();
    assert_eq!(art_v1_main_re, art_v1_main);

    // Page-offset mismatch MUST fail!
    assert!(
        comp_v1_fresh
            .install_relocatable_artifact_at(&art_v1_main_re, 0x0000_7f99_abcd_0004)
            .is_err(),
        "page-offset mismatch must return Err"
    );

    let blk_v1_main = comp_v1_fresh
        .install_relocatable_artifact_at(&art_v1_main_re, BASE_B)
        .expect("install v1_main at BASE_B");
    let blk_v1_loop = comp_v1_fresh
        .install_relocatable_artifact_at(&art_v1_loop_re, BASE_B)
        .expect("install v1_loop at BASE_B");
    let blk_v1_svc = comp_v1_fresh
        .install_relocatable_artifact_at(&art_v1_svc_re, BASE_B)
        .expect("install v1_svc at BASE_B");

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        ..Default::default()
    };

    // SideExit arm (X0 = 1, n_insn = 4, k = 1 -> self-refunds 4 - 2 = 2 -> jl = 52)
    regs[0] = 1;
    let r = unsafe { comp_v1_fresh.call_block(blk_v1_main.func, &mut ctx, 50) };
    assert_eq!(r, ((50 + 2) << 8) | CODE_DONE_SIDE);
    assert_eq!(regs[1], BASE_B + 0x1234, "v1 PcRel must rebase");
    assert_eq!(regs[2], DATA_CONST, "v1 K64 data constant must NOT rebase");
    assert_eq!(regs[32], BASE_B + 0x400, "v1 SideExit SLOT_PC_OFF must rebase");

    // TermCond taken arm (X0 = 2)
    regs[0] = 2;
    let r = unsafe { comp_v1_fresh.call_block(blk_v1_main.func, &mut ctx, 50) };
    assert_eq!(r, (50 << 8) | CODE_DONE);
    assert_eq!(regs[1], BASE_B + 0x1234);
    assert_eq!(regs[2], DATA_CONST);
    assert_eq!(regs[32], BASE_B + 0x500, "v1 TermCond taken PC must rebase");

    // TermCond fallthrough arm (X0 = 3)
    regs[0] = 3;
    let r = unsafe { comp_v1_fresh.call_block(blk_v1_main.func, &mut ctx, 50) };
    assert_eq!(r, (50 << 8) | CODE_DONE);
    assert_eq!(regs[32], BASE_B + 0x60, "v1 TermCond fallthrough PC must rebase");

    // v1 self_loop prologue IRQ stop (`irq = 1`)
    irq.store(1, std::sync::atomic::Ordering::Relaxed);
    regs[0] = 10;
    let r = unsafe { comp_v1_fresh.call_block(blk_v1_loop.func, &mut ctx, 50) };
    assert_eq!(r, (50 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[32], BASE_B + 0x20, "v1 prologue IRQ stop PC must rebase");

    // v1 self_loop back-edge budget stop (`irq = 0`, `jl = 4`, `n_insn = 3`)
    irq.store(0, std::sync::atomic::Ordering::Relaxed);
    regs[0] = 10;
    let r = unsafe { comp_v1_fresh.call_block(blk_v1_loop.func, &mut ctx, 4) };
    assert_eq!(r, (1 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[32], BASE_B + 0x20, "v1 back-edge stop PC must rebase");

    // v1 self_loop normal completion (`X0 = 2`, `jl = 50`)
    regs[0] = 2;
    let r = unsafe { comp_v1_fresh.call_block(blk_v1_loop.func, &mut ctx, 50) };
    assert_eq!(r, ((50 - 3) << 8) | CODE_DONE);
    assert_eq!(regs[32], BASE_B + 0x40, "v1 self_loop exit PC must rebase");

    // v1 TermSvc
    let r = unsafe { comp_v1_fresh.call_block(blk_v1_svc.func, &mut ctx, 50) };
    assert_eq!(r, (50 << 8) | CODE_SYSCALL);
    assert_eq!(regs[32], BASE_B + 0x1c, "v1 TermSvc SLOT_PC_OFF must rebase");

    // -------------------------------------------------------------------------
    // Part 2: PIE v2 multi-block region (`FLAG_PIC_PC | FLAG_RO_SEALED`) with:
    //   - M0 (base + 0x100): PcRel(0x2040), K64(DATA_CONST), SideExit(base+0x3000),
    //     TermCond(X0==2 -> M1 at NEGATIVE delta base-0x40, fall -> M2 at base+0x120)
    //   - M1 (base - 0x40, NEGATIVE delta!): X3 = 0xBEEF, X30 = PcRel(0x120),
    //     BL external Region B (base + 0x1000) -> Case A intra-region RAS push (ret_pc = M2)!
    //   - M2 (base + 0x120): X4 += 100, TermCond(X0==3 -> external base + 0x0 [delta==0!],
    //     fall -> M3 at base + 0x140)
    //   - M3 (base + 0x140): X5 += 1, BLR X6 -> shared_indirect_blk + emit_indirect_bsearch
    //     (dispatching to negative-delta M1 / M4 / external 2-way PIC!)
    //   - M4 (base + 0x160): X7 += 77, TermSvc (end_pc = base + 0x180)
    // Plus Region B (base + 0x1000): X8 += 9, RET X30 (RAS pop + 2-way PIC)
    // Plus Region Z (base + 0x0, delta == 0!): X9 += 555, goto base + 0x9990
    // -------------------------------------------------------------------------
    let build_region_a = |base: u64, boff_seed: u32, eop_seed: u32, with_orphan_imms: bool| -> Vec<u8> {
        // M0: base + 0x100, end_pc = base + 0x120 (end_off = 0x20), n_insn = 4
        let mut m0_imms = vec![
            0x2040u64,                  // [0] PcRel delta
            DATA_CONST,                 // [1] K64 data constant (MUST NOT rebase!)
            1u64,                       // [2] cmp 1
            base + 0x3000,              // [3] cold SideExit target
            2u64,                       // [4] cmp 2
            base.wrapping_sub(0x40),    // [5] M1 target (NEGATIVE delta -0x40!)
        ];
        if with_orphan_imms {
            m0_imms.push(0x1122_3344_5566_7788);
            m0_imms.push(base + 0x8888);
        }
        let mut m0_insts = vec![
            wi(IrOp::PcRel, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: pc_base + 0x2040
            wi(IrOp::SetX, IrTy::Void, 1, 0, NO_VAL, NO_VAL, 0),      // 1: X1 = PcRel
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),   // 2: K64(DATA_CONST)
            wi(IrOp::SetX, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),      // 3: X2 = DATA_CONST
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),  // 4: X0
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),   // 5: 1
            wi(IrOp::Cmp64, IrTy::I32, IrCmp::Eq as u8, 4, 5, NO_VAL, 0), // 6: X0 == 1
            wi(IrOp::SideExit, IrTy::Void, 1, 6, NO_VAL, NO_VAL, 3),  // 7: cold SideExit -> base+0x3000
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 4),   // 8: 2
            wi(IrOp::Cmp64, IrTy::I32, IrCmp::Eq as u8, 4, 8, NO_VAL, 0), // 9: X0 == 2
            wi(IrOp::TermCond, IrTy::Void, 2, 9, NO_VAL, NO_VAL, 5),  // 10: taken M1 (-0x40), fall M2 (+0x120)
        ];
        if with_orphan_imms {
            m0_insts.push(wi(IrOp::Nop, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0));
        }

        // M1: base - 0x40 (negative delta!), end_pc = base + 0x120 (end_off = 0x160), n_insn = 3
        let mut bl_goto = wi(IrOp::TermGoto, IrTy::Void, 2, NO_VAL, NO_VAL, NO_VAL, 2);
        bl_goto.fl = FL_W32; // BL -> Case A intra-region RAS push for M2 (base + 0x120)!
        let m1_imms = [
            0xBEEFu64,     // [0] K64 marker
            0x120u64,      // [1] PcRel delta for X30 (= base + 0x120 = M2)
            base + 0x1000, // [2] BL target (Region B)
        ];
        let m1_insts = [
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 3, 0, NO_VAL, NO_VAL, 0),
            wi(IrOp::PcRel, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            wi(IrOp::SetX, IrTy::Void, 30, 2, NO_VAL, NO_VAL, 0),
            bl_goto,
        ];

        // M2: base + 0x120, end_pc = base + 0x140 (end_off = 0x20), n_insn = 5
        let m2_imms = [
            100u64, // [0] += 100
            3u64,   // [1] cmp 3
            base,   // [2] external target == pc_base + 0 (delta == 0!)
        ];
        let m2_insts = [
            wi(IrOp::GetX, IrTy::I64, 4, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 4, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetX, IrTy::I64, 10, NO_VAL, NO_VAL, NO_VAL, 0), // X10 selects delta==0 exit
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            wi(IrOp::Cmp64, IrTy::I32, IrCmp::Eq as u8, 4, 5, NO_VAL, 0),
            wi(IrOp::TermCond, IrTy::Void, 4, 6, NO_VAL, NO_VAL, 2),
        ];

        // M3: base + 0x140, end_pc = base + 0x160 (end_off = 0x20), n_insn = 2
        // BR (switch-table indirect -> shared_indirect_blk bsearch + 2-way PIC miss)
        let br_ind = wi(IrOp::TermIndirect, IrTy::Void, 1, 4, NO_VAL, NO_VAL, 0);
        let m3_imms = [1u64];
        let m3_insts = [
            wi(IrOp::GetX, IrTy::I64, 5, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 5, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetX, IrTy::I64, 6, NO_VAL, NO_VAL, NO_VAL, 0), // X6 indirect target
            br_ind,
        ];

        // M4: base + 0x160, end_pc = base + 0x180 (end_off = 0x20), n_insn = 2
        let m4_imms = [77u64];
        let m4_insts = [
            wi(IrOp::GetX, IrTy::I64, 7, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 7, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermSvc, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        ];

        encode_test_region_v2_full(
            FLAG_PIC_PC | FLAG_RO_SEALED,
            base,
            &[
                (&m0_imms, &m0_insts, base + 0x100, 0x20, 4, eop_seed, boff_seed),
                (&m1_imms, &m1_insts, base.wrapping_sub(0x40), 0x160, 3, eop_seed + 1, boff_seed + 64),
                (&m2_imms, &m2_insts, base + 0x120, 0x20, 5, eop_seed + 2, boff_seed + 128),
                (&m3_imms, &m3_insts, base + 0x140, 0x20, 2, eop_seed + 3, boff_seed + 192),
                (&m4_imms, &m4_insts, base + 0x160, 0x20, 2, eop_seed + 4, boff_seed + 256),
            ],
        )
    };

    let ra_a = build_region_a(BASE_A, 0x100, 0xaaaa_0001, false);
    let ra_b = build_region_a(BASE_B, 0x980, 0xbbbb_0099, true);

    let (ra_canon_a, ra_meta_a) = canonical_bytes_of(&ra_a).expect("canon ra_a");
    let (ra_canon_b, ra_meta_b) = canonical_bytes_of(&ra_b).expect("canon ra_b");
    assert_eq!(
        ra_canon_a, ra_canon_b,
        "PIE ro_sealed v2 canonical stream must be identical across ASLR bases, block_off, expected_op & dead imms"
    );
    assert!(ra_meta_a.pc_relocatable);
    assert!(ra_meta_a.is_region);
    assert!(ra_meta_a.ro_sealed);
    assert_eq!(ra_meta_a.pc_base, BASE_A);
    assert_eq!(ra_meta_b.pc_base, BASE_B);

    // Non-ro_sealed v2 region with FLAG_PIC_PC MUST NOT be normalized!
    let mut ra_non_ro_a = ra_a.clone();
    ra_non_ro_a[6..8].copy_from_slice(&FLAG_PIC_PC.to_le_bytes());
    let mut ra_non_ro_b = ra_b.clone();
    ra_non_ro_b[6..8].copy_from_slice(&FLAG_PIC_PC.to_le_bytes());
    let (nr_canon_a, nr_meta_a) = canonical_bytes_of(&ra_non_ro_a).expect("canon non-ro A");
    let (nr_canon_b, nr_meta_b) = canonical_bytes_of(&ra_non_ro_b).expect("canon non-ro B");
    assert!(!nr_meta_a.pc_relocatable);
    assert!(!nr_meta_a.ro_sealed);
    assert!(!nr_meta_b.pc_relocatable);
    assert_ne!(
        nr_canon_a, nr_canon_b,
        "!ro_sealed v2 regions must NOT normalize pc_base/block_off/expected_op"
    );

    // Region B (callee at base + 0x1000): X8 += 9; RET X30 (RAS pop + 2-way PIC)
    let build_region_b = |base: u64| -> Vec<u8> {
        let mut ret_ind = wi(IrOp::TermIndirect, IrTy::Void, 1, 4, NO_VAL, NO_VAL, 0);
        ret_ind.fl = FL_SIGNED;
        let imms = [9u64];
        let insts = [
            wi(IrOp::GetX, IrTy::I64, 8, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 8, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetX, IrTy::I64, 30, NO_VAL, NO_VAL, NO_VAL, 0),
            ret_ind,
        ];
        encode_test_region_v2_full(
            FLAG_PIC_PC | FLAG_RO_SEALED,
            base,
            &[(&imms, &insts, base + 0x1000, 0x10, 2, 0, 0)],
        )
    };
    let rb_a = build_region_b(BASE_A);

    // Region Z (at base + 0x0 — delta == 0!): X9 += 555; goto base + 0x9990
    let build_region_z = |base: u64| -> Vec<u8> {
        let imms = [555u64, base + 0x9990];
        let insts = [
            wi(IrOp::GetX, IrTy::I64, 9, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 9, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        encode_test_region_v2_full(
            FLAG_PIC_PC | FLAG_RO_SEALED,
            base,
            &[(&imms, &insts, base, 0x10, 2, 0, 0)],
        )
    };
    let rz_a = build_region_z(BASE_A);

    // Compile all 3 regions at BASE_A in `comp_orig`.
    let mut comp_orig = NativeJitCompiler::new("none").expect("comp_orig");
    let (_, art_ra) = comp_orig.compile_kwir_relocatable(&ra_a).expect("compile ra_a");
    let (_, art_rb) = comp_orig.compile_kwir_relocatable(&rb_a).expect("compile rb_a");
    let (_, art_rz) = comp_orig.compile_kwir_relocatable(&rz_a).expect("compile rz_a");
    let (_, art_nr) = comp_orig
        .compile_kwir_relocatable(&ra_non_ro_a)
        .expect("compile !ro_sealed ra");

    assert!(art_ra.is_pc_relocatable());
    assert!(art_ra.is_ro_sealed());
    assert!(art_ra.is_region());
    assert_eq!(art_ra.pc_base(), 0);
    assert_eq!(art_ra.code_len(), art_ra.code.len());
    assert_eq!(art_ra.max_block_off, 0, "ro_sealed v2 must zero max_block_off");
    assert!(
        art_ra.link_targets.contains(&RelocLinkTarget::PcRel(0)),
        "static TailLink targeting pc_base + 0 must be encoded as RelocLinkTarget::PcRel(0)"
    );
    assert!(
        art_ra.link_targets.contains(&RelocLinkTarget::Dynamic),
        "2-way PIC slots must be encoded as RelocLinkTarget::Dynamic"
    );
    assert!(!art_ra.pc_relocs.is_empty());

    // Non-ro_sealed artifact must NOT be pc_relocatable and must reject shifted base!
    assert!(!art_nr.is_pc_relocatable());
    assert_eq!(art_nr.pc_base(), BASE_A);
    assert!(art_nr.pc_relocs.is_empty());

    // Serialize KWRA v4 bytes, verify header version == 4, round-trip, and error checks.
    let bin_ra = art_ra.to_bytes();
    let bin_rb = art_rb.to_bytes();
    let bin_rz = art_rz.to_bytes();
    assert_eq!(&bin_ra[0..4], &KWRA_MAGIC);
    assert_eq!(u32::from_le_bytes(bin_ra[4..8].try_into().unwrap()), KWRA_VERSION);
    assert_eq!(KWRA_VERSION, 4);
    assert_eq!(RelocatableKwirArtifact::from_bytes(&bin_ra).unwrap(), art_ra);
    assert_eq!(RelocatableKwirArtifact::from_bytes(&bin_rb).unwrap(), art_rb);
    assert_eq!(RelocatableKwirArtifact::from_bytes(&bin_rz).unwrap(), art_rz);

    // Reject v1/v2 KWRA versions & corrupted link target kind / non-zero Dynamic payload.
    let mut bad_ver = bin_ra.clone();
    bad_ver[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert!(matches!(
        RelocatableKwirArtifact::from_bytes(&bad_ver),
        Err(WireError::BadVersion(1))
    ));
    let mut bad_ver2 = bin_ra.clone();
    bad_ver2[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        RelocatableKwirArtifact::from_bytes(&bad_ver2),
        Err(WireError::BadVersion(2))
    ));
    let mut bad_kind = bin_ra.clone();
    bad_kind[60] = 2u8; // invalid RelocLinkTarget kind (after 60-byte KWRA v4 header)
    assert!(RelocatableKwirArtifact::from_bytes(&bad_kind).is_err());

    // Drop original compiler before loading into brand-new compiler at BASE_B!
    drop(comp_orig);

    let mut comp_fresh = NativeJitCompiler::new("none").expect("comp_fresh");
    let art_ra_loaded = RelocatableKwirArtifact::from_bytes(&bin_ra).unwrap();
    let art_rb_loaded = RelocatableKwirArtifact::from_bytes(&bin_rb).unwrap();
    let art_rz_loaded = RelocatableKwirArtifact::from_bytes(&bin_rz).unwrap();

    // Page-offset mismatch (`0x0000_7f99_abcd_0004`) MUST return Err!
    assert!(
        comp_fresh
            .install_relocatable_artifact_at(&art_ra_loaded, 0x0000_7f99_abcd_0004)
            .is_err()
    );
    // Non-pc_relocatable artifact MUST reject shifted base!
    assert!(
        comp_fresh
            .install_relocatable_artifact_at(&art_nr, BASE_B)
            .is_err()
    );

    let blk_ra = comp_fresh
        .install_relocatable_artifact_at(&art_ra_loaded, BASE_B)
        .expect("install ra at BASE_B");
    let blk_rb = comp_fresh
        .install_relocatable_artifact_at(&art_rb_loaded, BASE_B)
        .expect("install rb at BASE_B");
    let blk_rz = comp_fresh
        .install_relocatable_artifact_at(&art_rz_loaded, BASE_B)
        .expect("install rz at BASE_B");

    // Prelink Region A at BASE_B:
    //   - BASE_B + 0x1000 -> Region B
    //   - BASE_B + 0x0    -> Region Z (verifies delta == 0 TailLink was initialized to BASE_B, NOT 0!)
    let mut resolved_pcs = Vec::new();
    let patched = comp_fresh.prelink_range(blk_ra.link_start, blk_ra.link_end, |pc| {
        resolved_pcs.push(pc);
        if pc == BASE_B + 0x1000 {
            Some((2, blk_rb.func as usize, 0, 2, 0x8002))
        } else if pc == BASE_B {
            Some((3, blk_rz.func as usize, 0, 2, 0x8003))
        } else {
            None
        }
    });
    assert!(
        resolved_pcs.contains(&BASE_B),
        "static TailLink with delta == 0 must resolve to BASE_B (got {resolved_pcs:#x?})"
    );
    assert!(resolved_pcs.contains(&(BASE_B + 0x1000)));
    assert_eq!(patched.len(), 2);

    let mut cur_val: i64 = 0;
    let mut cur_slot: u32 = 0x8001;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_ptr: &mut cur_val as *mut i64,
        cur_slot_ptr: &mut cur_slot as *mut u32,
        ..Default::default()
    };

    // Case 1: Full chain from M0 -> M1 (negative delta!) -> BL Region B -> RET RAS pop -> M2
    //         -> delta==0 static TailLink -> Region Z -> exit at BASE_B + 0x9990!
    regs = [0u64; 40];
    regs[0] = 2;  // M0 takes TermCond to M1 (base - 0x40)
    regs[10] = 3; // M2 takes TermCond to delta == 0 static TailLink (Region Z at BASE_B)
    ctx.cur_entry = 0;
    ctx.ras_top = 0;
    ctx.ras_depth = 0;
    cur_slot = 0x8001;
    let ret = unsafe { comp_fresh.call_block(blk_ra.func, &mut ctx, 100) };
    // Budget: 100 - 3 (M1) - 2 (RB) - 5 (M2) - 2 (RZ) = 88!
    assert_eq!(ret, (88 << 8) | CODE_DONE);
    assert_eq!(regs[1], BASE_B + 0x2040, "v2 PcRel ADRP+ADD must rebase by +Delta");
    assert_eq!(regs[2], DATA_CONST, "v2 K64 data constant MUST NOT rebase!");
    assert_eq!(regs[3], 0xBEEF, "negative-delta M1 must execute");
    assert_eq!(regs[30], BASE_B + 0x120, "BL X30 PcRel must rebase by +Delta");
    assert_eq!(regs[8], 9, "Region B callee must execute via rebased static TailLink");
    assert_eq!(regs[4], 100, "RET RAS pop must return to rebased M2 (BASE_B + 0x120)");
    assert_eq!(regs[9], 555, "delta==0 static TailLink must jump to Region Z at BASE_B");
    assert_eq!(regs[32], BASE_B + 0x9990, "Region Z exit PC must rebase by +Delta");
    assert_eq!(cur_slot, 0x8003);

    // Case 2: External `SideExit` from M0 (`X0 = 1`) -> routes through rebased
    // `SharedTailExit`, returning `CODE_DONE` with `pending_link != null` and
    // `regs.pc == BASE_B + 0x3000`.
    regs = [0u64; 40];
    regs[0] = 1;
    ctx.cur_entry = 0;
    ctx.pending_link = std::ptr::null_mut();
    let ret = unsafe { comp_fresh.call_block(blk_ra.func, &mut ctx, 50) };
    assert_eq!(ret, ((50 + 2) << 8) | CODE_DONE);
    assert!(!ctx.pending_link.is_null());
    assert_eq!(regs[1], BASE_B + 0x2040);
    assert_eq!(regs[2], DATA_CONST);
    assert_eq!(regs[32], BASE_B + 0x3000);

    // Case 3: `fwd` trampoline budget stop (`X0 = 0` -> M0 falls to M2 with `jl = 2 < M2.n_insn (5)`).
    regs = [0u64; 40];
    regs[0] = 0;
    ctx.cur_entry = 0;
    let ret = unsafe { comp_fresh.call_block(blk_ra.func, &mut ctx, 2) };
    assert_eq!(ret, (2 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[32], BASE_B + 0x120, "v2 fwd trampoline stop PC must rebase");

    // Case 4: `emit_indirect_bsearch` hitting NEGATIVE-delta M1 (`BASE_B - 0x40`)!
    // Enter at M3 (`cur_entry = 3`) with `X6 = BASE_B - 0x40`, `X10 = 3`!
    // M3 -> bsearch hits M1 (negative delta!) -> BL Region B -> RET RAS -> M2 -> Region Z!
    regs = [0u64; 40];
    regs[6] = BASE_B.wrapping_sub(0x40);
    regs[10] = 3;
    ctx.cur_entry = 3;
    ctx.ras_top = 0;
    ctx.ras_depth = 0;
    cur_slot = 0x8001;
    let ret = unsafe { comp_fresh.call_block(blk_ra.func, &mut ctx, 100) };
    assert_eq!(ret, ((100 - 3 - 2 - 5 - 2) << 8) | CODE_DONE);
    assert_eq!(regs[5], 1);
    assert_eq!(regs[3], 0xBEEF);
    assert_eq!(regs[8], 9);
    assert_eq!(regs[4], 100);
    assert_eq!(regs[9], 555);
    assert_eq!(regs[32], BASE_B + 0x9990);
    assert_eq!(cur_slot, 0x8003);

    // Case 5: `checked_entry` stop_blk via `emit_indirect_bsearch` hitting M1 with `jl = 1 < 3`.
    regs = [0u64; 40];
    regs[6] = BASE_B.wrapping_sub(0x40);
    ctx.cur_entry = 3;
    let ret = unsafe { comp_fresh.call_block(blk_ra.func, &mut ctx, 1) };
    assert_eq!(ret, (1 << 8) | CODE_DONE_STOP);
    assert_eq!(
        regs[32],
        BASE_B.wrapping_sub(0x40),
        "v2 checked_entry stop PC (negative delta) must rebase"
    );

    // Case 6: `emit_indirect_bsearch` hitting M4 (`BASE_B + 0x160`) -> `TermSvc` (`BASE_B + 0x180`).
    regs = [0u64; 40];
    regs[6] = BASE_B + 0x160;
    ctx.cur_entry = 3;
    let ret = unsafe { comp_fresh.call_block(blk_ra.func, &mut ctx, 50) };
    assert_eq!(ret, ((50 - 2) << 8) | CODE_SYSCALL);
    assert_eq!(regs[7], 77);
    assert_eq!(regs[32], BASE_B + 0x180, "v2 TermSvc SLOT_PC_OFF must rebase");

    // Case 7: `BLR` PIC miss -> fill PIC slot 0 with Region Z -> hit PIC slot 0 directly!
    regs = [0u64; 40];
    regs[6] = BASE_B; // external to M0..M4 -> misses bsearch -> SharedPicExit!
    ctx.cur_entry = 3;
    ctx.pending_link = std::ptr::null_mut();
    let ret_miss = unsafe { comp_fresh.call_block(blk_ra.func, &mut ctx, 50) };
    assert_eq!(ret_miss, (50 << 8) | CODE_DONE);
    assert_eq!(regs[32], BASE_B);
    assert!(!ctx.pending_link.is_null());
    unsafe {
        *ctx.pending_link = TailLink {
            target_fn: blk_rz.func as usize,
            target_pc: BASE_B,
            entry_and_ninsn: 2u64 << 32,
            slot_word: 0x8003,
        };
    }
    regs = [0u64; 40];
    regs[6] = BASE_B;
    ctx.cur_entry = 3;
    let ret_hit = unsafe { comp_fresh.call_block(blk_ra.func, &mut ctx, 50) };
    assert_eq!(ret_hit, ((50 - 2) << 8) | CODE_DONE);
    assert_eq!(regs[5], 1);
    assert_eq!(regs[9], 555);
    assert_eq!(regs[32], BASE_B + 0x9990);
    assert_eq!(cur_slot, 0x8003);
}

#[test]
fn aslr_speed_recompiler_relocatable_hot_swap_at_shifted_pc_base() {
    const BASE_A: u64 = 0x0000_7f10_1234_0200; // non-zero page offset 0x200!
    const BASE_B: u64 = 0x0000_7f99_abcd_0200; // matching page offset 0x200!
    const BAD_PAGE_OFF: u64 = 0x0000_7f99_abcd_0204;
    const DATA_CONST: u64 = 0x0000_7f10_1234_0210;

    // Region A (FLAG_PIC_PC | FLAG_RO_SEALED) at BASE_A:
    //   M0 (base + 0x00): X1 = PcRel(0x3080); X2 = K64(DATA_CONST);
    //                     X30 = PcRel(0x20); BL (base + 0x1000) [Region B]
    //   M1 (base + 0x20): X0 += 100; goto (base + 0x2000) [Region C]
    //   M2 (base - 0x20): X4 = 42; BR X6 [indirect bsearch -> M1 or external]
    let mut bl_goto = wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 3);
    bl_goto.fl = FL_W32;
    let m0_imms = [0x3080u64, DATA_CONST, 0x20u64, BASE_A + 0x1000];
    let m0_insts = [
        wi(IrOp::PcRel, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 0, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::SetX, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::PcRel, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),
        wi(IrOp::SetX, IrTy::Void, 30, 4, NO_VAL, NO_VAL, 0),
        bl_goto,
    ];
    let m1_imms = [100u64, BASE_A + 0x2000];
    let m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let m2_imms = [42u64];
    let m2_insts = [
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 4, 0, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 6, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermIndirect, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),
    ];
    let ra_bytes = encode_test_region_v2_full(
        FLAG_PIC_PC | FLAG_RO_SEALED,
        BASE_A,
        &[
            (&m0_imms, &m0_insts, BASE_A, 0x20, 2, 0, 0),
            (&m1_imms, &m1_insts, BASE_A + 0x20, 0x20, 3, 0, 0),
            (&m2_imms, &m2_insts, BASE_A.wrapping_sub(0x20), 0x20, 2, 0, 0),
        ],
    );

    // Region B (callee at BASE_A + 0x1000): X0 += 7; RET X30
    let mut ret_ind = wi(IrOp::TermIndirect, IrTy::Void, 1, 4, NO_VAL, NO_VAL, 0);
    ret_ind.fl = FL_SIGNED;
    let rb_imms = [7u64];
    let rb_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 30, NO_VAL, NO_VAL, NO_VAL, 0),
        ret_ind,
    ];
    let rb_bytes = encode_test_region_v2_full(
        FLAG_PIC_PC | FLAG_RO_SEALED,
        BASE_A,
        &[(&rb_imms, &rb_insts, BASE_A + 0x1000, 0x10, 2, 0, 0)],
    );

    // Region C (at BASE_A + 0x2000): X0 += 1000; goto BASE_A + 0x9000
    let rc_imms = [1000u64, BASE_A + 0x9000];
    let rc_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 1, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let rc_bytes = encode_test_region_v2_full(
        FLAG_PIC_PC | FLAG_RO_SEALED,
        BASE_A,
        &[(&rc_imms, &rc_insts, BASE_A + 0x2000, 0x10, 4, 0, 0)],
    );

    let tuning = NativeJitTuning::default();
    let mut comp_t0 = NativeJitCompiler::with_tuning(tuning).expect("comp_t0");
    let (_, art_ra_t0) = comp_t0.compile_kwir_relocatable(&ra_bytes).expect("t0 A");
    let (_, art_rb_t0) = comp_t0.compile_kwir_relocatable(&rb_bytes).expect("t0 B");
    let (_, art_rc_t0) = comp_t0.compile_kwir_relocatable(&rc_bytes).expect("t0 C");
    assert_eq!(art_ra_t0.pc_base(), 0x200);
    let bin_ra_t0 = art_ra_t0.to_bytes();
    let bin_rb_t0 = art_rb_t0.to_bytes();
    let bin_rc_t0 = art_rc_t0.to_bytes();
    drop(comp_t0);

    // Install Tier-0 artifacts into a fresh compiler at shifted ASLR base `BASE_B`.
    let mut comp_live = NativeJitCompiler::with_tuning(tuning).expect("comp_live");
    let blk_a_t0 = comp_live
        .install_relocatable_artifact_at(
            &RelocatableKwirArtifact::from_bytes(&bin_ra_t0).unwrap(),
            BASE_B,
        )
        .expect("install t0 A at BASE_B");
    let blk_b = comp_live
        .install_relocatable_artifact_at(
            &RelocatableKwirArtifact::from_bytes(&bin_rb_t0).unwrap(),
            BASE_B,
        )
        .expect("install t0 B at BASE_B");
    let blk_c = comp_live
        .install_relocatable_artifact_at(
            &RelocatableKwirArtifact::from_bytes(&bin_rc_t0).unwrap(),
            BASE_B,
        )
        .expect("install t0 C at BASE_B");

    assert_eq!(
        comp_live
            .prelink_range(blk_a_t0.link_start, blk_a_t0.link_end, |pc| {
                if pc == BASE_B + 0x1000 {
                    Some((2, blk_b.func as usize, 0, 2, 0x8002))
                } else if pc == BASE_B + 0x2000 {
                    Some((3, blk_c.func as usize, 0, 4, 0x8003))
                } else {
                    None
                }
            })
            .len(),
        2
    );

    // Background Tier-1 `SpeedRecompiler::recompile_relocatable` on the BASE_A wire!
    let mut recomp = SpeedRecompiler::new(tuning).expect("SpeedRecompiler");
    let art_ra_t1 = recomp
        .recompile_relocatable(&ra_bytes)
        .expect("Tier-1 recompile_relocatable A");
    assert!(art_ra_t1.is_pc_relocatable());
    assert_eq!(art_ra_t1.pc_base(), 0x200);
    assert!(!art_ra_t1.pc_relocs.is_empty());

    let bin_ra_t1 = art_ra_t1.to_bytes();
    let art_ra_t1_loaded = RelocatableKwirArtifact::from_bytes(&bin_ra_t1).unwrap();
    assert_eq!(art_ra_t1_loaded, art_ra_t1);

    // Page-offset mismatch on existing-links hot-swap MUST fail!
    assert!(
        comp_live
            .install_relocatable_artifact_with_existing_links_at(
                &art_ra_t1_loaded,
                blk_a_t0,
                BAD_PAGE_OFF,
            )
            .is_err()
    );

    // Hot-swap Tier-1 artifact onto Tier-0's live prelinked TailLink range at BASE_B!
    let blk_a_t1 = comp_live
        .install_relocatable_artifact_with_existing_links_at(&art_ra_t1_loaded, blk_a_t0, BASE_B)
        .expect("hot-swap Tier-1 at shifted BASE_B");
    assert!(comp_live.free_block(blk_a_t0.func, blk_a_t0.code_len));

    // Execute Tier-1 Region A at BASE_B (M0 -> BL B -> RET RAS -> M1 -> C -> exit)!
    let mut regs = [0u64; 40];
    let mut cur_val: i64 = 0;
    let mut cur_slot: u32 = 0x8001;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        cur_ptr: &mut cur_val as *mut i64,
        cur_slot_ptr: &mut cur_slot as *mut u32,
        ..Default::default()
    };
    regs[0] = 5;
    let r = unsafe { comp_live.call_block(blk_a_t1.func, &mut ctx, 100) };
    // Budget: 100 - 2 (B) - 3 (M1) - 4 (C) = 91!
    assert_eq!(r, (91 << 8) | CODE_DONE);
    assert_eq!(regs[0], 5 + 7 + 100 + 1000);
    assert_eq!(regs[1], BASE_B + 0x3080, "Tier-1 PcRel must rebase");
    assert_eq!(regs[2], DATA_CONST, "Tier-1 K64 data constant must NOT rebase");
    assert_eq!(regs[30], BASE_B + 0x20, "Tier-1 BL X30 PcRel must rebase");
    assert_eq!(regs[32], BASE_B + 0x9000, "Tier-1 Region C exit PC must rebase");
    assert_eq!(cur_slot, 0x8003);

    // Also exercise Tier-1 indirect bsearch from negative-delta M2 -> M1 -> C!
    regs = [0u64; 40];
    regs[0] = 10;
    regs[6] = BASE_B + 0x20;
    ctx.cur_entry = 2;
    cur_slot = 0x8001;
    let r2 = unsafe { comp_live.call_block(blk_a_t1.func, &mut ctx, 100) };
    assert_eq!(r2, ((100 - 3 - 4) << 8) | CODE_DONE);
    assert_eq!(regs[4], 42);
    assert_eq!(regs[0], 10 + 100 + 1000);
    assert_eq!(regs[32], BASE_B + 0x9000);
    assert_eq!(cur_slot, 0x8003);
}

#[test]
fn zero_alloc_feed_canonical_kwir_bytes_matches_decoded_reference_v1_and_v2() {
    // Reference decoder-based canonical serializer (exact pre-optimization behavior)
    fn ref_feed_inst_stream(
        imms: &[u64],
        insts: &[WireInst],
        pc_base: u64,
        pc_relocatable: bool,
        out: &mut Vec<u8>,
    ) {
        let live_count = insts
            .iter()
            .filter(|wi| !wi.fl_dead() && wi.op != IrOp::Nop)
            .count() as u16;
        out.extend_from_slice(&live_count.to_le_bytes());
        for wi in insts {
            if wi.fl_dead() || wi.op == IrOp::Nop {
                continue;
            }
            out.push(wi.op as u8);
            out.push(wi.ty as u8);
            out.push(wi.fl);
            out.push(wi.aux);
            out.extend_from_slice(&wi.a.to_le_bytes());
            out.extend_from_slice(&wi.b.to_le_bytes());
            out.extend_from_slice(&wi.c.to_le_bytes());
            match wi.op {
                IrOp::K64 | IrOp::VconstSplat64 | IrOp::PcRel => {
                    out.extend_from_slice(&imms[wi.aux16 as usize].to_le_bytes());
                }
                IrOp::Vconst128 | IrOp::Vshuffle => {
                    out.extend_from_slice(&imms[wi.aux16 as usize].to_le_bytes());
                    out.extend_from_slice(&imms[wi.aux16 as usize + 1].to_le_bytes());
                }
                IrOp::SideExit | IrOp::TermGoto | IrOp::TermCond => {
                    let raw = imms[wi.aux16 as usize];
                    let val = if pc_relocatable {
                        raw.wrapping_sub(pc_base)
                    } else {
                        raw
                    };
                    out.extend_from_slice(&val.to_le_bytes());
                }
                _ => out.extend_from_slice(&wi.aux16.to_le_bytes()),
            }
        }
    }

    fn ref_canonical(bytes: &[u8]) -> Result<(Vec<u8>, CanonicalKwirMeta), WireError> {
        if bytes.len() < 6 {
            return Err(WireError::Truncated);
        }
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        if magic != KWIR_MAGIC {
            return Err(WireError::BadMagic(magic));
        }
        let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
        let mut out = Vec::new();
        match version {
            KWIR_VERSION => {
                let wire = decode_and_verify(bytes)?;
                let h = wire.header;
                let pc_relocatable = h.pic_pc();
                let pc_key = if pc_relocatable {
                    h.pc_base & 0xfff
                } else {
                    h.pc_base
                };
                out.extend_from_slice(b"kwir-canon-v1");
                out.extend_from_slice(&KWIR_VERSION.to_le_bytes());
                out.extend_from_slice(&h.flags.to_le_bytes());
                out.extend_from_slice(&h.n_insn.to_le_bytes());
                out.extend_from_slice(&h.end_pc_offset.to_le_bytes());
                out.extend_from_slice(&h.start_pc_offset.to_le_bytes());
                out.extend_from_slice(&h.handback_op.to_le_bytes());
                out.extend_from_slice(&h.hw_perm_off.to_le_bytes());
                out.extend_from_slice(&pc_key.to_le_bytes());
                out.extend_from_slice(&h.read_mask.to_le_bytes());
                out.extend_from_slice(&h.write_mask.to_le_bytes());
                ref_feed_inst_stream(&wire.imms, &wire.insts, h.pc_base, pc_relocatable, &mut out);
                Ok((
                    out,
                    CanonicalKwirMeta {
                        pc_relocatable,
                        pc_base: h.pc_base,
                        is_region: false,
                        ro_sealed: h.ro_sealed(),
                    },
                ))
            }
            KWIR_VERSION_V2 => {
                let region = decode_and_verify_v2(bytes)?;
                let h = region.header;
                let ro_sealed = h.ro_sealed();
                let pc_relocatable = h.pic_pc() && ro_sealed;
                let pc_key = if pc_relocatable {
                    h.pc_base & 0xfff
                } else {
                    h.pc_base
                };
                out.extend_from_slice(b"kwir-canon-v1");
                out.extend_from_slice(&KWIR_VERSION_V2.to_le_bytes());
                out.extend_from_slice(&h.flags.to_le_bytes());
                out.extend_from_slice(&h.n_members.to_le_bytes());
                out.extend_from_slice(&h.hw_perm_off.to_le_bytes());
                out.extend_from_slice(&pc_key.to_le_bytes());
                out.extend_from_slice(&h.cur_entry_off.to_le_bytes());
                out.extend_from_slice(&h.cur_off.to_le_bytes());
                for m in &region.members {
                    let expected_op = if ro_sealed { 0 } else { m.expected_op };
                    let block_off = if ro_sealed { 0 } else { m.block_off };
                    let start_pc_key = if pc_relocatable {
                        m.start_pc.wrapping_sub(h.pc_base)
                    } else {
                        m.start_pc
                    };
                    out.extend_from_slice(&m.flags.to_le_bytes());
                    out.extend_from_slice(&m.n_insn.to_le_bytes());
                    out.extend_from_slice(&m.end_pc_offset.to_le_bytes());
                    out.extend_from_slice(&m.handback_op.to_le_bytes());
                    out.extend_from_slice(&expected_op.to_le_bytes());
                    out.extend_from_slice(&start_pc_key.to_le_bytes());
                    out.extend_from_slice(&block_off.to_le_bytes());
                    ref_feed_inst_stream(&m.imms, &m.insts, h.pc_base, pc_relocatable, &mut out);
                }
                Ok((
                    out,
                    CanonicalKwirMeta {
                        pc_relocatable,
                        pc_base: h.pc_base,
                        is_region: true,
                        ro_sealed,
                    },
                ))
            }
            other => Err(WireError::BadVersion(other)),
        }
    }

    // 1. v1 wire covering K64, PcRel, VconstSplat64, Vconst128, Vshuffle, SideExit,
    //    TermCond, dead insts, Nop, and >2048 bytes to exercise multi-chunk StackSink flushing.
    const V1_BASE: u64 = 0x0000_5555_1234_0120;
    let v1_imms = [
        0x1122_3344_5566_7788u64, // 0: K64
        0x0000_0000_0000_0300u64, // 1: PcRel delta
        0xdead_beef_cafe_babeu64, // 2: VconstSplat64
        0x0706_0504_0302_0100u64, // 3: Vconst128 / Vshuffle lo
        0x0f0e_0d0c_0b0a_0908u64, // 4: Vconst128 / Vshuffle hi
        V1_BASE + 0x400,          // 5: SideExit target
        V1_BASE + 0x800,          // 6: TermCond target
    ];
    let mut dead_inst = wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 999);
    dead_inst.fl = FL_DEAD;
    let mut v1_insts = vec![
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::PcRel, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::VconstSplat64, IrTy::V128, 1, NO_VAL, NO_VAL, NO_VAL, 2),
        wi(IrOp::Vconst128, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 3),
        wi(IrOp::Vshuffle, IrTy::V128, 0, 2, 3, NO_VAL, 3),
        dead_inst,
        wi(IrOp::Nop, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Eq as u8, 0, 1, NO_VAL, 0),
        wi(IrOp::SideExit, IrTy::Void, 1, 7, NO_VAL, NO_VAL, 5),
    ];
    // Pad with ~220 live Add64 ops so canonical stream exceeds 2048 bytes (multi-chunk flush!).
    for _ in 0..220 {
        let prev = (v1_insts.len() - 1) as u16;
        let a = if prev == 8 { 0 } else { prev };
        v1_insts.push(wi(IrOp::Add64, IrTy::I64, 0, a, 1, NO_VAL, 0));
    }
    let last_add = (v1_insts.len() - 1) as u16;
    v1_insts.push(wi(IrOp::SetX, IrTy::Void, 0, last_add, NO_VAL, NO_VAL, 0));
    v1_insts.push(wi(IrOp::TermCond, IrTy::Void, 0, 7, NO_VAL, NO_VAL, 6));

    for flags in [0u16, FLAG_PIC_PC, FLAG_PIC_PC | FLAG_RO_SEALED] {
        let wire = encode_test_wire_full(&v1_insts, &v1_imms, V1_BASE, 0, 0x40, 0, 10, flags);
        let (ref_bytes, ref_meta) = ref_canonical(&wire).expect("ref v1");
        let (got_bytes, got_meta) = canonical_bytes_of(&wire).expect("streaming v1");
        assert!(got_bytes.len() > 2048, "v1 test must span multiple 2048B StackSink chunks");
        assert_eq!(got_bytes, ref_bytes, "v1 streaming canonical bytes mismatch (flags={flags:#x})");
        assert_eq!(got_meta, ref_meta, "v1 streaming meta mismatch (flags={flags:#x})");
    }

    // 2. Large 32-member v2 region covering both `ro_sealed` PIE and `!ro_sealed` modes (>2048B).
    const V2_BASE: u64 = 0x0000_7f20_0000_0300;
    let mut all_imms: Vec<Vec<u64>> = Vec::new();
    let mut all_insts: Vec<Vec<WireInst>> = Vec::new();
    for m in 0..32usize {
        let next_pc = V2_BASE + ((m + 1) as u64) * 0x20;
        let imms = vec![
            0xaaaa_0000 + m as u64,
            0x0706_0504_0302_0100u64,
            0x0f0e_0d0c_0b0a_0908u64,
            next_pc,
        ];
        let mut dead = wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 123);
        dead.fl = FL_DEAD;
        let insts = vec![
            wi(IrOp::GetX, IrTy::I64, (m % 8) as u8, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, (m % 8) as u8, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::Vconst128, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            wi(IrOp::SetV, IrTy::Void, (m % 4) as u8, 4, NO_VAL, NO_VAL, 0),
            dead,
            wi(IrOp::Nop, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 3),
        ];
        all_imms.push(imms);
        all_insts.push(insts);
    }
    let members: Vec<(&[u64], &[WireInst], u64, u16, u16, u32, u32)> = (0..32usize)
        .map(|m| {
            (
                all_imms[m].as_slice(),
                all_insts[m].as_slice(),
                V2_BASE + (m as u64) * 0x20,
                0x20u16,
                4u16,
                0xdead_0000 + m as u32,
                (m as u32) * 64,
            )
        })
        .collect();

    for flags in [
        0u16,
        FLAG_RO_SEALED,
        FLAG_PIC_PC,
        FLAG_PIC_PC | FLAG_RO_SEALED,
    ] {
        let wire = encode_test_region_v2_full(flags, V2_BASE, &members);
        let (ref_bytes, ref_meta) = ref_canonical(&wire).expect("ref v2");
        let (got_bytes, got_meta) = canonical_bytes_of(&wire).expect("streaming v2");
        assert!(got_bytes.len() > 2048, "v2 test must span multiple 2048B StackSink chunks");
        assert_eq!(got_bytes, ref_bytes, "v2 streaming canonical bytes mismatch (flags={flags:#x})");
        assert_eq!(got_meta, ref_meta, "v2 streaming meta mismatch (flags={flags:#x})");
    }

    // 3. Invalid v1 & v2 wires must return Err and never invoke `sink`!
    let valid_v1 = encode_test_wire_full(&v1_insts[..4], &v1_imms, V1_BASE, 0, 0x10, 0, 2, 0);
    let valid_v2 = encode_test_region_v2_full(FLAG_RO_SEALED, V2_BASE, &members[..2]);
    let mut bad_magic = valid_v1.clone();
    bad_magic[0] ^= 0xff;
    let mut bad_ver = valid_v1.clone();
    bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
    let mut bad_op = valid_v1.clone();
    let first_inst_off = KWIR_HEADER_SIZE + v1_imms.len() * 8;
    bad_op[first_inst_off] = 250; // invalid IrOp
    let mut bad_imm = valid_v1.clone();
    bad_imm[first_inst_off + 10..first_inst_off + 12].copy_from_slice(&99u16.to_le_bytes());
    let mut dup_pc_v2 = valid_v2.clone();
    let m0_spc: [u8; 8] = dup_pc_v2[KWIR_V2_HEADER_SIZE + 16..KWIR_V2_HEADER_SIZE + 24]
        .try_into()
        .unwrap();
    dup_pc_v2[KWIR_V2_HEADER_SIZE + KWIR_V2_MEMBER_SIZE + 16
        ..KWIR_V2_HEADER_SIZE + KWIR_V2_MEMBER_SIZE + 24]
        .copy_from_slice(&m0_spc);

    for bad in [
        &valid_v1[..4],
        &valid_v1[..valid_v1.len() - 1],
        &bad_magic,
        &bad_ver,
        &bad_op,
        &bad_imm,
        &valid_v2[..KWIR_V2_HEADER_SIZE],
        &valid_v2[..valid_v2.len() - 1],
        &dup_pc_v2,
    ] {
        let mut sink_called = false;
        let res = feed_canonical_kwir_bytes(bad, |_| {
            sink_called = true;
        });
        assert!(res.is_err(), "expected Err for malformed wire");
        assert!(!sink_called, "sink must not be invoked on invalid wire");
    }
}
