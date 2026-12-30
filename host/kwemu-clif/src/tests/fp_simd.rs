// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs

use super::*;
use crate::abi::*;
use crate::wire::*;

#[test]
fn fp_exact_fadd_fma_fcmp_fcvt_flags_and_handback() {
    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");

    let make_fp_ctx = |regs: &mut [u64; 100]| NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        ..Default::default()
    };
    let set_fpcr = |regs: &mut [u64; 100], fpcr: u32| {
        regs[33] = (regs[33] & 0xffff_ffff) | ((fpcr as u64) << 32);
    };
    let set_fpsr = |regs: &mut [u64; 100], fpsr: u32| {
        regs[34] = (regs[34] & !0xffff_ffffu64) | (fpsr as u64);
    };
    let get_fpsr = |regs: &[u64; 100]| -> u32 { regs[34] as u32 };
    let get_nzcv = |regs: &[u64; 100]| -> u32 { regs[33] as u32 };
    let set_d = |regs: &mut [u64; 100], n: usize, v: f64| {
        regs[36 + n * 2] = v.to_bits();
        regs[36 + n * 2 + 1] = 0;
    };
    let get_d = |regs: &[u64; 100], n: usize| -> f64 { f64::from_bits(regs[36 + n * 2]) };

    // 1. FADD f64 exact int-in-f64 with FPSR==0, inexact sets FPSR_IXC, FPCR_FZ!=0 hands back
    let mut fadd_op = wi(IrOp::Fadd, IrTy::F64, 0, 0, 1, NO_VAL, 3);
    fadd_op.fl = FL_SIDE_FX;
    let fadd_insts = [
        wi(IrOp::GetF64, IrTy::F64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetF64, IrTy::F64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        fadd_op,
        wi(IrOp::SetF64, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),
    ];
    let fadd_bytes = encode_test_wire(&fadd_insts, &[], 0x4000_0000, 16, 4, FLAG_FP_EXACT);
    let fadd_blk = compiler.compile_kwir(&fadd_bytes).expect("compile exact fadd");

    // 1a. Exact integer-in-f64 addition (3.0 + 4.0 = 7.0) with FPSR==0: no handback, FPSR stays 0!
    let mut regs = [0u64; 100];
    set_d(&mut regs, 0, 3.0);
    set_d(&mut regs, 1, 4.0);
    let mut ctx = make_fp_ctx(&mut regs);
    let ret = unsafe { compiler.call_block(fadd_blk.func, &mut ctx, 100) };
    assert_eq!(ret, (100 << 8) | CODE_DONE);
    assert_eq!(get_d(&regs, 2), 7.0);
    assert_eq!(get_fpsr(&regs), 0);

    // 1b. Inexact addition (1.0 + 2^-53) with FPSR==0: inline sets FPSR_IXC, no handback!
    set_d(&mut regs, 0, 1.0);
    set_d(&mut regs, 1, f64::from_bits(0x3ca0_0000_0000_0000)); // 2^-53
    set_fpsr(&mut regs, 0);
    let mut ctx = make_fp_ctx(&mut regs);
    let ret = unsafe { compiler.call_block(fadd_blk.func, &mut ctx, 100) };
    assert_eq!(ret, (100 << 8) | CODE_DONE);
    assert_eq!(get_d(&regs, 2), 1.0);
    assert_eq!(get_fpsr(&regs), FPSR_IXC);

    // 1c. FPCR.FZ != 0 -> hands back at op_k == 3 without clobbering D2!
    set_d(&mut regs, 0, 3.0);
    set_d(&mut regs, 1, 4.0);
    set_d(&mut regs, 2, 99.0);
    set_fpcr(&mut regs, FPCR_FZ);
    set_fpsr(&mut regs, FPSR_IXC);
    let mut ctx = make_fp_ctx(&mut regs);
    let ret = unsafe { compiler.call_block(fadd_blk.func, &mut ctx, 100) };
    assert_eq!(ret, (100 << 8) | 3);
    assert_eq!(get_d(&regs, 2), 99.0);

    // 2. FMA f64: hot path with FPSR_IXC set, exact with FPSR==0, inexact with FPSR==0 hands back
    let mut fma_op = wi(IrOp::Fma, IrTy::F64, 0, 0, 1, 2, 5);
    fma_op.fl = FL_SIDE_FX;
    let fma_insts = [
        wi(IrOp::GetF64, IrTy::F64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetF64, IrTy::F64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetF64, IrTy::F64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
        fma_op,
        wi(IrOp::SetF64, IrTy::Void, 3, 3, NO_VAL, NO_VAL, 0),
    ];
    let fma_bytes = encode_test_wire(&fma_insts, &[], 0x4000_0000, 24, 6, FLAG_FP_EXACT);
    let fma_blk = compiler.compile_kwir(&fma_bytes).expect("compile exact fma");

    // 2a. Hot path (FPSR_IXC set): 1.3 * 2.7 + 0.5 -> completes inline!
    let mut regs = [0u64; 100];
    set_fpsr(&mut regs, FPSR_IXC);
    set_d(&mut regs, 0, 1.3);
    set_d(&mut regs, 1, 2.7);
    set_d(&mut regs, 2, 0.5);
    let mut ctx = make_fp_ctx(&mut regs);
    let ret = unsafe { compiler.call_block(fma_blk.func, &mut ctx, 100) };
    assert_eq!(ret, (100 << 8) | CODE_DONE);
    assert_eq!(get_d(&regs, 3).to_bits(), 1.3f64.mul_add(2.7, 0.5).to_bits());

    // 2b. Exact FMA with FPSR==0 (3.0 * 4.0 + 5.0 = 17.0): completes inline, FPSR stays 0!
    set_fpsr(&mut regs, 0);
    set_d(&mut regs, 0, 3.0);
    set_d(&mut regs, 1, 4.0);
    set_d(&mut regs, 2, 5.0);
    let mut ctx = make_fp_ctx(&mut regs);
    let ret = unsafe { compiler.call_block(fma_blk.func, &mut ctx, 100) };
    assert_eq!(ret, (100 << 8) | CODE_DONE);
    assert_eq!(get_d(&regs, 3), 17.0);
    assert_eq!(get_fpsr(&regs), 0);

    // 2c. Inexact FMA with FPSR==0 (1.3 * 2.7 + 0.5): hands back at op_k == 5!
    set_fpsr(&mut regs, 0);
    set_d(&mut regs, 0, 1.3);
    set_d(&mut regs, 1, 2.7);
    set_d(&mut regs, 2, 0.5);
    let mut ctx = make_fp_ctx(&mut regs);
    let ret = unsafe { compiler.call_block(fma_blk.func, &mut ctx, 100) };
    assert_eq!(ret, (100 << 8) | 5);

    // 3. FlagsFcmp: FCMP vs FCMPE with qNaN vs sNaN -> FPSR_IOC
    let qnan = f64::from_bits(0x7ff8_0000_0000_0001);
    let snan = f64::from_bits(0x7ff0_0000_0000_0001);

    for (is_fcmpe, a, b, expect_ioc) in [
        (false, qnan, 1.0, false),
        (false, snan, 1.0, true),
        (false, 1.0, snan, true),
        (true, qnan, 1.0, true),
        (true, snan, 1.0, true),
        (true, 1.0, 2.0, false),
    ] {
        let mut fcmp_op = wi(IrOp::FlagsFcmp, IrTy::Flags, 0, 0, 1, NO_VAL, 2);
        fcmp_op.fl = FL_SIDE_FX | if is_fcmpe { FL_SIGNED } else { 0 };
        let insts = [
            wi(IrOp::GetF64, IrTy::F64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetF64, IrTy::F64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
            fcmp_op,
            wi(IrOp::PackNzcv, IrTy::I64, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::SetNzcv, IrTy::Void, 0, 3, NO_VAL, NO_VAL, 0),
        ];
        let bytes = encode_test_wire(&insts, &[], 0x4000_0000, 12, 3, FLAG_FP_EXACT);
        let blk = compiler.compile_kwir(&bytes).expect("compile exact fcmp");
        let mut regs = [0u64; 100];
        set_d(&mut regs, 0, a);
        set_d(&mut regs, 1, b);
        let mut ctx = make_fp_ctx(&mut regs);
        let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
        assert_eq!(ret, (50 << 8) | CODE_DONE);
        let expected_fpsr = if expect_ioc { FPSR_IOC } else { 0 };
        assert_eq!(get_fpsr(&regs), expected_fpsr);
        if a.is_nan() || b.is_nan() {
            assert_eq!(get_nzcv(&regs), 0x3000_0000); // C | V
        } else {
            assert_eq!(get_nzcv(&regs), 0x8000_0000); // N (1.0 < 2.0)
        }
    }

    // 4. FcvtToInt (f64 -> i32): exact -> 0, fractional -> FPSR_IXC, OOR/NaN -> FPSR_IOC
    let mut cvtz_op = wi(IrOp::FcvtToInt, IrTy::I64, 1, 0, NO_VAL, NO_VAL, 4); // aux=1 (w32), signed
    cvtz_op.fl = FL_SIDE_FX | FL_SIGNED;
    let cvtz_insts = [
        wi(IrOp::GetF64, IrTy::F64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        cvtz_op,
        wi(IrOp::SetX, IrTy::Void, 0, 1, NO_VAL, NO_VAL, 0),
    ];
    let cvtz_bytes = encode_test_wire(&cvtz_insts, &[], 0x4000_0000, 20, 5, FLAG_FP_EXACT);
    let cvtz_blk = compiler.compile_kwir(&cvtz_bytes).expect("compile exact cvtz");

    for (input, expect_x0, expect_fpsr) in [
        (42.0f64, 42u64, 0u32),
        (-42.5f64, (-42i32) as u32 as u64, FPSR_IXC),
        (2147483648.0f64, i32::MAX as u32 as u64, FPSR_IOC),
        (-2147483649.0f64, i32::MIN as u32 as u64, FPSR_IOC),
        (qnan, 0u64, FPSR_IOC),
    ] {
        let mut regs = [0u64; 100];
        set_d(&mut regs, 0, input);
        let mut ctx = make_fp_ctx(&mut regs);
        let ret = unsafe { compiler.call_block(cvtz_blk.func, &mut ctx, 50) };
        assert_eq!(ret, (50 << 8) | CODE_DONE);
        assert_eq!(regs[0], expect_x0);
        assert_eq!(get_fpsr(&regs), expect_fpsr);
    }

    // 5. FcvtFromInt (i64 -> f32): exact -> 0, inexact -> FPSR_IXC, RMode!=0 -> handback
    let mut cvtf_op = wi(IrOp::FcvtFromInt, IrTy::F32, 0, 0, NO_VAL, NO_VAL, 1);
    cvtf_op.fl = FL_SIDE_FX | FL_W32 | FL_SIGNED;
    let cvtf_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        cvtf_op,
        wi(IrOp::SetF32, IrTy::Void, 0, 1, NO_VAL, NO_VAL, 0),
    ];
    let cvtf_bytes = encode_test_wire(&cvtf_insts, &[], 0x4000_0000, 12, 3, FLAG_FP_EXACT);
    let cvtf_blk = compiler.compile_kwir(&cvtf_bytes).expect("compile exact cvtf");

    // Exact: 0x00ff_ffff (24 bits)
    let mut regs = [0u64; 100];
    regs[0] = 0x00ff_ffff;
    let mut ctx = make_fp_ctx(&mut regs);
    let ret = unsafe { compiler.call_block(cvtf_blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    assert_eq!(get_fpsr(&regs), 0);

    // Inexact: 0x0100_0001 (25-bit span)
    let mut regs = [0u64; 100];
    regs[0] = 0x0100_0001;
    let mut ctx = make_fp_ctx(&mut regs);
    let ret = unsafe { compiler.call_block(cvtf_blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    assert_eq!(get_fpsr(&regs), FPSR_IXC);

    // RMode != 0 -> handback at op_k == 1
    let mut regs = [0u64; 100];
    regs[0] = 42;
    set_fpcr(&mut regs, 1 << 22);
    let mut ctx = make_fp_ctx(&mut regs);
    let ret = unsafe { compiler.call_block(cvtf_blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | 1);

    // 6. v2 region with FLAG_FP_EXACT accepted by decode_and_verify_v2 & compiled
    let mut v2 = Vec::new();
    v2.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
    v2.extend_from_slice(&KWIR_VERSION_V2.to_le_bytes());
    v2.extend_from_slice(&(FLAG_RO_SEALED | FLAG_FP_EXACT).to_le_bytes());
    v2.extend_from_slice(&1u16.to_le_bytes()); // n_members
    v2.extend_from_slice(&0u16.to_le_bytes()); // reserved
    v2.extend_from_slice(&0u32.to_le_bytes()); // hw_perm_off
    v2.extend_from_slice(&0x4000_0000u64.to_le_bytes()); // pc_base
    v2.extend_from_slice(&0u32.to_le_bytes()); // cur_entry_off
    v2.extend_from_slice(&0u32.to_le_bytes()); // cur_off
    let stream_off = (KWIR_V2_HEADER_SIZE + KWIR_V2_MEMBER_SIZE) as u32;
    v2.extend_from_slice(&FLAG_FP_EXACT.to_le_bytes()); // m_flags
    v2.extend_from_slice(&(fadd_insts.len() as u16).to_le_bytes());
    v2.extend_from_slice(&0u16.to_le_bytes()); // n_imm
    v2.extend_from_slice(&4u16.to_le_bytes()); // n_insn
    v2.extend_from_slice(&16u16.to_le_bytes()); // end_pc_offset
    v2.extend_from_slice(&0u16.to_le_bytes()); // handback_op
    v2.extend_from_slice(&0u32.to_le_bytes()); // expected_op
    v2.extend_from_slice(&0x4000_0000u64.to_le_bytes()); // start_pc
    v2.extend_from_slice(&0u32.to_le_bytes()); // block_off
    v2.extend_from_slice(&stream_off.to_le_bytes());
    for wi in &fadd_insts {
        v2.push(wi.op as u8);
        v2.push(wi.ty as u8);
        v2.push(wi.fl);
        v2.push(wi.aux);
        v2.extend_from_slice(&wi.a.to_le_bytes());
        v2.extend_from_slice(&wi.b.to_le_bytes());
        v2.extend_from_slice(&wi.c.to_le_bytes());
        v2.extend_from_slice(&wi.aux16.to_le_bytes());
    }
    let v2_blk = compiler.compile_kwir(&v2).expect("compile v2 FLAG_FP_EXACT");
    let mut regs = [0u64; 100];
    let mut cur_slot: i64 = 0;
    set_d(&mut regs, 0, 1.0);
    set_d(&mut regs, 1, f64::from_bits(0x3ca0_0000_0000_0000));
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        cur_ptr: &mut cur_slot as *mut i64,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(v2_blk.func, &mut ctx, 100) };
    assert_eq!(ret, (100 << 8) | CODE_DONE);
    assert_eq!(get_fpsr(&regs), FPSR_IXC);
}

#[test]
fn wave2b_advsimd_ops_qc_exact_fp_and_validation() {
    let mut compiler = NativeJitCompiler::new("none").expect("init native compiler");

    let set_v = |regs: &mut [u64; 100], slot: usize, lo: u64, hi: u64| {
        let base = (SLOT_V0_OFF as usize) / 8 + slot * 2;
        regs[base] = lo;
        regs[base + 1] = hi;
    };
    let get_v = |regs: &[u64; 100], slot: usize| -> (u64, u64) {
        let base = (SLOT_V0_OFF as usize) / 8 + slot * 2;
        (regs[base], regs[base + 1])
    };
    let get_fpsr = |regs: &[u64; 100]| -> u32 {
        (regs[(SLOT_FPSR_OFF as usize) / 8] & 0xffff_ffff) as u32
    };
    let set_fpsr = |regs: &mut [u64; 100], v: u32| {
        regs[(SLOT_FPSR_OFF as usize) / 8] = v as u64;
    };
    let set_fpcr = |regs: &mut [u64; 100], v: u32| {
        let idx = (SLOT_NZCV_OFF as usize) / 8;
        regs[idx] = (regs[idx] & 0xffff_ffff) | ((v as u64) << 32);
    };

    // 1. Validation rejects OOB Vshuffle mask (>= 32) and OOB VextractLane
    let bad_shuf = [
        wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Vshuffle, IrTy::V128, 0, 0, 0, NO_VAL, 0),
    ];
    let bad_shuf_bytes = encode_test_wire(
        &bad_shuf,
        &[0x0706_0504_0302_0100, 0x200e_0d0c_0b0a_0908], // byte 15 = 0x20 (32)
        0x4000_0000,
        8,
        2,
        0,
    );
    assert!(decode_and_verify(&bad_shuf_bytes).is_err());

    let bad_lane = [
        wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::VextractLane, IrTy::I64, 2 | (4 << 2), 0, NO_VAL, NO_VAL, 0), // S lane 4 OOB
    ];
    let bad_lane_bytes = encode_test_wire(&bad_lane, &[], 0x4000_0000, 8, 2, 0);
    assert!(decode_and_verify(&bad_lane_bytes).is_err());

    // 2. Vconst128 + VintBin(pmul8) + VintUn(rbit, clz, cls) + Vdot + Vacross(uaddlv)
    let mut rbit_op = wi(IrOp::VintUn, IrTy::V128, 0 | (3 << 2), 0, NO_VAL, NO_VAL, 0);
    rbit_op.fl = FL_W32; // Q=0
    let insts = [
        wi(IrOp::Vconst128, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: a
        wi(IrOp::Vconst128, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 2), // 1: b
        wi(IrOp::VintBin, IrTy::V128, 0 | (17 << 2), 0, 1, NO_VAL, 0), // 2: pmul8(a, b)
        rbit_op,                                                        // 3: rbit(a) Q=0
        wi(IrOp::VintUn, IrTy::V128, 0 | (4 << 2), 0, NO_VAL, NO_VAL, 0), // 4: clz.16b(a)
        wi(IrOp::VintUn, IrTy::V128, 0 | (5 << 2), 0, NO_VAL, NO_VAL, 0), // 5: cls.16b(a)
        wi(IrOp::Vacross, IrTy::V128, 0 | (6 << 2), 1, NO_VAL, NO_VAL, 0), // 6: uaddlv.16b(b)
        wi(IrOp::SetV, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetV, IrTy::Void, 1, 3, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetV, IrTy::Void, 2, 4, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetV, IrTy::Void, 3, 5, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetV, IrTy::Void, 4, 6, NO_VAL, NO_VAL, 0),
    ];
    // a bytes: [0x57, 0x12, 0x00, 0xff, 0x80, 0x7f, 0x01, 0x40, ...]
    let a_lo = u64::from_le_bytes([0x57, 0x12, 0x00, 0xff, 0x80, 0x7f, 0x01, 0x40]);
    let b_lo = u64::from_le_bytes([0x83, 1, 2, 3, 4, 5, 6, 7]);
    let bytes = encode_test_wire(&insts, &[a_lo, 0, b_lo, 0], 0x4000_0000, 24, 6, 0);
    let blk = compiler.compile_kwir(&bytes).expect("compile wave2b int");
    let mut regs = [0u64; 100];
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    // pmul8(0x57, 0x83) == 0x79
    assert_eq!(get_v(&regs, 0).0 & 0xff, 0x79);
    // rbit(0x12) == 0x48, Q=0 zeroes high 64 bits
    assert_eq!((get_v(&regs, 1).0 >> 8) & 0xff, 0x48);
    assert_eq!(get_v(&regs, 1).1, 0);
    // clz: 0x00->8, 0xff->0, 0x80->0, 0x7f->1, 0x01->7
    let clz_bytes = get_v(&regs, 2).0.to_le_bytes();
    assert_eq!([clz_bytes[2], clz_bytes[3], clz_bytes[4], clz_bytes[5], clz_bytes[6]], [8, 0, 0, 1, 7]);
    // cls: 0x00->7, 0xff->7, 0x80->0, 0x7f->0, 0x40->0
    let cls_bytes = get_v(&regs, 3).0.to_le_bytes();
    assert_eq!([cls_bytes[2], cls_bytes[3], cls_bytes[4], cls_bytes[5], cls_bytes[7]], [7, 7, 0, 0, 0]);
    // uaddlv(b) = 0x83 + 1+2+3+4+5+6+7 = 131 + 28 = 159
    assert_eq!(get_v(&regs, 4), (159, 0));

    // 3. VqBin (sqadd.s scalar): active lane saturation sets FPSR.QC, inactive does not
    let mut sqadd = wi(IrOp::VqBin, IrTy::V128, 2 | (0 << 2), 0, 1, NO_VAL, 0);
    sqadd.fl = FL_SIDE_FX | FL_W32 | FL_SUB; // scalar S lane 0
    let q_insts = [
        wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetV, IrTy::V128, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        sqadd,
        wi(IrOp::SetV, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),
    ];
    let q_bytes = encode_test_wire(&q_insts, &[], 0x4000_0000, 12, 3, 0);
    let q_blk = compiler.compile_kwir(&q_bytes).expect("compile vq_bin");

    // Inactive lane 1 saturates, active lane 0 does not -> QC stays 0!
    let mut regs = [0u64; 100];
    set_v(&mut regs, 0, (10u64) | ((i32::MAX as u32 as u64) << 32), 0);
    set_v(&mut regs, 1, (20u64) | ((1u64) << 32), 0);
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(q_blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    assert_eq!(get_v(&regs, 2), (30, 0));
    assert_eq!(get_fpsr(&regs), 0);

    // Active lane 0 saturates -> i32::MAX and FPSR.QC set!
    let mut regs = [0u64; 100];
    set_v(&mut regs, 0, i32::MAX as u32 as u64, 0);
    set_v(&mut regs, 1, 5, 0);
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(q_blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    assert_eq!(get_v(&regs, 2), (i32::MAX as u32 as u64, 0));
    assert_eq!(get_fpsr(&regs), FPSR_QC);

    // 4. VfpBin exact (fadd.2s): normal with IXC=1 succeeds, NaN or IXC=0 hands back at op_k
    let mut vfadd = wi(IrOp::VfpBin, IrTy::V128, 0, 0, 1, NO_VAL, 7); // f32 fadd, op_k=7
    vfadd.fl = FL_SIDE_FX | FL_W32; // 2S
    let fp_insts = [
        wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetV, IrTy::V128, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        vfadd,
        wi(IrOp::SetV, IrTy::Void, 2, 2, NO_VAL, NO_VAL, 0),
    ];
    let fp_bytes = encode_test_wire(&fp_insts, &[], 0x4000_0000, 12, 8, FLAG_FP_EXACT);
    let fp_blk = compiler.compile_kwir(&fp_bytes).expect("compile exact vfp_bin");

    let pack_2f32 = |x: f32, y: f32| -> u64 {
        (x.to_bits() as u64) | ((y.to_bits() as u64) << 32)
    };
    // Normal active lanes (upper inactive lanes hold NaN!) with IXC=1 -> succeeds & zeroes hi!
    let mut regs = [0u64; 100];
    set_fpsr(&mut regs, FPSR_IXC);
    set_v(&mut regs, 0, pack_2f32(1.5, -2.0), u64::MAX);
    set_v(&mut regs, 1, pack_2f32(2.25, 5.0), u64::MAX);
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(fp_blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    assert_eq!(get_v(&regs, 2), (pack_2f32(3.75, 3.0), 0));

    // Active lane NaN -> handback at op_k=7
    let mut regs = [0u64; 100];
    set_fpsr(&mut regs, FPSR_IXC);
    set_v(&mut regs, 0, pack_2f32(f32::NAN, 1.0), 0);
    set_v(&mut regs, 1, pack_2f32(1.0, 1.0), 0);
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(fp_blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | 7);

    // FPCR.FZ=1 -> handback at op_k=7
    let mut regs = [0u64; 100];
    set_fpsr(&mut regs, FPSR_IXC);
    set_fpcr(&mut regs, FPCR_FZ);
    set_v(&mut regs, 0, pack_2f32(1.5, 2.0), 0);
    set_v(&mut regs, 1, pack_2f32(2.25, 3.0), 0);
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(fp_blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | 7);
}

