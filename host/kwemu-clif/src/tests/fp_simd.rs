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

#[test]
fn vsha256_validation_all_four_ops_and_fips180_4_compression() {
    let set_v = |regs: &mut [u64; 100], reg: usize, lo: u64, hi: u64| {
        let off = (SLOT_V0_OFF as usize) / 8 + reg * 2;
        regs[off] = lo;
        regs[off + 1] = hi;
    };
    let get_v = |regs: &[u64; 100], reg: usize| -> (u64, u64) {
        let off = (SLOT_V0_OFF as usize) / 8 + reg * 2;
        (regs[off], regs[off + 1])
    };
    fn lanes_to_u64x2(l: [u32; 4]) -> (u64, u64) {
        (
            (l[0] as u64) | ((l[1] as u64) << 32),
            (l[2] as u64) | ((l[3] as u64) << 32),
        )
    }
    fn u64x2_to_lanes((lo, hi): (u64, u64)) -> [u32; 4] {
        [
            lo as u32,
            (lo >> 32) as u32,
            hi as u32,
            (hi >> 32) as u32,
        ]
    }
    fn ref_sha256_hash(mut x: [u32; 4], mut y: [u32; 4], w: [u32; 4], part1: bool) -> [u32; 4] {
        for &wi in &w {
            let [a, b, c, d] = x;
            let [e, f, g, h] = y;
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            let ne = d.wrapping_add(t1);
            let na = t1.wrapping_add(t2);
            x = [na, a, b, c];
            y = [ne, e, f, g];
        }
        if part1 { x } else { y }
    }
    fn ref_sha256_su0(d: [u32; 4], n: [u32; 4]) -> [u32; 4] {
        let t = [d[1], d[2], d[3], n[0]];
        let mut out = [0u32; 4];
        for i in 0..4 {
            let s0 = t[i].rotate_right(7) ^ t[i].rotate_right(18) ^ (t[i] >> 3);
            out[i] = d[i].wrapping_add(s0);
        }
        out
    }
    fn ref_sha256_su1(d: [u32; 4], n: [u32; 4], m: [u32; 4]) -> [u32; 4] {
        let sig1 = |x: u32| x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10);
        let r0 = sig1(m[2]).wrapping_add(d[0]).wrapping_add(n[1]);
        let r1 = sig1(m[3]).wrapping_add(d[1]).wrapping_add(n[2]);
        let r2 = sig1(r0).wrapping_add(d[2]).wrapping_add(n[3]);
        let r3 = sig1(r1).wrapping_add(d[3]).wrapping_add(m[0]);
        [r0, r1, r2, r3]
    }

    // 1. Wire validation checks for `IrOp::Vsha256`.
    {
        // Bad ty (I64 instead of V128)
        let bad_ty = [
            wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetV, IrTy::V128, 1, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Vsha256, IrTy::I64, 2, 0, 1, NO_VAL, 0),
        ];
        assert!(matches!(
            decode_and_verify(&encode_test_wire(&bad_ty, &[], 0x1000, 4, 1, 0)),
            Err(WireError::TypeMismatch { inst: 2, .. })
        ));

        // Bad aux (> 3)
        let bad_aux = [
            wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetV, IrTy::V128, 1, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetV, IrTy::V128, 2, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Vsha256, IrTy::V128, 4, 0, 1, 2, 0),
        ];
        assert!(matches!(
            decode_and_verify(&encode_test_wire(&bad_aux, &[], 0x1000, 4, 1, 0)),
            Err(WireError::UnsupportedInSlice(122))
        ));

        // aux == 2 (SHA256SU0) with c != NO_VAL
        let bad_su0_c = [
            wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetV, IrTy::V128, 1, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetV, IrTy::V128, 2, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Vsha256, IrTy::V128, 2, 0, 1, 2, 0),
        ];
        assert!(matches!(
            decode_and_verify(&encode_test_wire(&bad_su0_c, &[], 0x1000, 4, 1, 0)),
            Err(WireError::InvalidRegionHeader(_))
        ));

        // aux in {0, 1, 3} with c == NO_VAL
        for aux in [0u8, 1, 3] {
            let missing_c = [
                wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::GetV, IrTy::V128, 1, NO_VAL, NO_VAL, NO_VAL, 0),
                wi(IrOp::Vsha256, IrTy::V128, aux, 0, 1, NO_VAL, 0),
            ];
            assert!(matches!(
                decode_and_verify(&encode_test_wire(&missing_c, &[], 0x1000, 4, 1, 0)),
                Err(WireError::MissingOperand { inst: 2, .. })
            ));
        }

        // Non-V128 operand
        let bad_op_ty = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::GetV, IrTy::V128, 1, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Vsha256, IrTy::V128, 2, 0, 1, NO_VAL, 0),
        ];
        assert!(matches!(
            decode_and_verify(&encode_test_wire(&bad_op_ty, &[], 0x1000, 4, 1, 0)),
            Err(WireError::TypeMismatch { inst: 2, .. })
        ));
    }

    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");

    // 2. Unit-test all 4 `Vsha256` aux variants individually.
    let unit_insts = [
        wi(IrOp::GetV, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, 0), // 0: v0
        wi(IrOp::GetV, IrTy::V128, 1, NO_VAL, NO_VAL, NO_VAL, 0), // 1: v1
        wi(IrOp::GetV, IrTy::V128, 2, NO_VAL, NO_VAL, NO_VAL, 0), // 2: v2
        wi(IrOp::Vsha256, IrTy::V128, 0, 0, 1, 2, 0),             // 3: sha256h(v0, v1, v2)
        wi(IrOp::Vsha256, IrTy::V128, 1, 1, 0, 2, 0),             // 4: sha256h2(v1, v0, v2)
        wi(IrOp::Vsha256, IrTy::V128, 2, 0, 1, NO_VAL, 0),        // 5: sha256su0(v0, v1)
        wi(IrOp::Vsha256, IrTy::V128, 3, 0, 1, 2, 0),             // 6: sha256su1(v0, v1, v2)
        wi(IrOp::SetV, IrTy::Void, 3, 3, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetV, IrTy::Void, 4, 4, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetV, IrTy::Void, 5, 5, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetV, IrTy::Void, 6, 6, NO_VAL, NO_VAL, 0),
    ];
    let unit_wire = encode_test_wire(&unit_insts, &[], 0x4000_0000, 16, 4, FLAG_RO_SEALED | FLAG_PIC_PC);
    let mut canon_bytes = Vec::new();
    let canon_meta =
        feed_canonical_kwir_bytes(&unit_wire, |chunk| canon_bytes.extend_from_slice(chunk))
            .expect("canonicalize vsha256 wire");
    assert!(canon_meta.pc_relocatable && canon_meta.ro_sealed && !canon_bytes.is_empty());

    let unit_blk = compiler.compile_kwir(&unit_wire).expect("compile vsha256 unit");
    let v0_in = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a];
    let v1_in = [0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let v2_in = [0x80000000, 0x12345678, 0xdeadbeef, 0xcafebabe];

    let mut regs = [0u64; 100];
    let (l0, h0) = lanes_to_u64x2(v0_in);
    let (l1, h1) = lanes_to_u64x2(v1_in);
    let (l2, h2) = lanes_to_u64x2(v2_in);
    set_v(&mut regs, 0, l0, h0);
    set_v(&mut regs, 1, l1, h1);
    set_v(&mut regs, 2, l2, h2);
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(unit_blk.func, &mut ctx, 50) };
    assert_eq!(ret, (50 << 8) | CODE_DONE);
    assert_eq!(u64x2_to_lanes(get_v(&regs, 3)), ref_sha256_hash(v0_in, v1_in, v2_in, true));
    assert_eq!(u64x2_to_lanes(get_v(&regs, 4)), ref_sha256_hash(v0_in, v1_in, v2_in, false));
    assert_eq!(u64x2_to_lanes(get_v(&regs, 5)), ref_sha256_su0(v0_in, v1_in));
    assert_eq!(u64x2_to_lanes(get_v(&regs, 6)), ref_sha256_su1(v0_in, v1_in, v2_in));

    // 3. Full 64-round SHA-256 compression block JIT-compiled via `Vsha256` (aux 0..=3)
    //    and verified bit-exact against NIST FIPS 180-4 for `""` and `"abc"`.
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut imms = Vec::with_capacity(32);
    let mut insts = Vec::with_capacity(100);
    // Load initial state: V0=(a,b,c,d), V1=(e,f,g,h), V2..V5=W[0..3]
    for r in 0..6u8 {
        insts.push(wi(IrOp::GetV, IrTy::V128, r, NO_VAL, NO_VAL, NO_VAL, 0));
    }
    let abcd0: u16 = 0;
    let efgh0: u16 = 1;
    let mut abcd: u16 = 0;
    let mut efgh: u16 = 1;
    let mut w: [u16; 4] = [2, 3, 4, 5];

    for q in 0..16usize {
        let imm_idx = imms.len() as u16;
        let (klo, khi) = lanes_to_u64x2([K[4 * q], K[4 * q + 1], K[4 * q + 2], K[4 * q + 3]]);
        imms.push(klo);
        imms.push(khi);

        let k_val = insts.len() as u16;
        insts.push(wi(IrOp::Vconst128, IrTy::V128, 0, NO_VAL, NO_VAL, NO_VAL, imm_idx));

        // wk = w[q % 4] + K_q (elem=2 [32-bit], subop=0 [add])
        let wk_val = insts.len() as u16;
        insts.push(wi(IrOp::VintBin, IrTy::V128, 2 | (0 << 2), w[q % 4], k_val, NO_VAL, 0));

        let next_abcd = insts.len() as u16;
        insts.push(wi(IrOp::Vsha256, IrTy::V128, 0, abcd, efgh, wk_val, 0));

        let next_efgh = insts.len() as u16;
        insts.push(wi(IrOp::Vsha256, IrTy::V128, 1, efgh, abcd, wk_val, 0));

        abcd = next_abcd;
        efgh = next_efgh;

        if q < 12 {
            let su0 = insts.len() as u16;
            insts.push(wi(IrOp::Vsha256, IrTy::V128, 2, w[q % 4], w[(q + 1) % 4], NO_VAL, 0));
            let su1 = insts.len() as u16;
            insts.push(wi(
                IrOp::Vsha256,
                IrTy::V128,
                3,
                su0,
                w[(q + 2) % 4],
                w[(q + 3) % 4],
                0,
            ));
            w[q % 4] = su1;
        }
    }

    let final_abcd = insts.len() as u16;
    insts.push(wi(IrOp::VintBin, IrTy::V128, 2 | (0 << 2), abcd, abcd0, NO_VAL, 0));
    let final_efgh = insts.len() as u16;
    insts.push(wi(IrOp::VintBin, IrTy::V128, 2 | (0 << 2), efgh, efgh0, NO_VAL, 0));
    insts.push(wi(IrOp::SetV, IrTy::Void, 0, final_abcd, NO_VAL, NO_VAL, 0));
    insts.push(wi(IrOp::SetV, IrTy::Void, 1, final_efgh, NO_VAL, NO_VAL, 0));

    let comp_wire = encode_test_wire(&insts, &imms, 0x4000_1000, 256, 64, FLAG_RO_SEALED);
    let comp_blk = compiler
        .compile_kwir(&comp_wire)
        .expect("compile 64-round sha256 block");

    let run_sha256_one_block = |msg: &[u8]| -> [u32; 8] {
        let mut block = [0u8; 64];
        block[..msg.len()].copy_from_slice(msg);
        block[msg.len()] = 0x80;
        let bit_len = (msg.len() as u64) * 8;
        block[56..64].copy_from_slice(&bit_len.to_be_bytes());

        let mut regs = [0u64; 100];
        let iv0 = [0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a];
        let iv1 = [0x510e527fu32, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
        let (l0, h0) = lanes_to_u64x2(iv0);
        let (l1, h1) = lanes_to_u64x2(iv1);
        set_v(&mut regs, 0, l0, h0);
        set_v(&mut regs, 1, l1, h1);
        for i in 0..4usize {
            let mut wl = [0u32; 4];
            for j in 0..4usize {
                let off = 16 * i + 4 * j;
                wl[j] = u32::from_be_bytes(block[off..off + 4].try_into().unwrap());
            }
            let (wl_lo, wl_hi) = lanes_to_u64x2(wl);
            set_v(&mut regs, 2 + i, wl_lo, wl_hi);
        }

        let mut ctx = NativeCtx {
            x_ptr: regs.as_mut_ptr() as *mut u8,
            ..Default::default()
        };
        let ret = unsafe { compiler.call_block(comp_blk.func, &mut ctx, 100) };
        assert_eq!(ret, (100 << 8) | CODE_DONE);
        let out0 = u64x2_to_lanes(get_v(&regs, 0));
        let out1 = u64x2_to_lanes(get_v(&regs, 1));
        [out0[0], out0[1], out0[2], out0[3], out1[0], out1[1], out1[2], out1[3]]
    };

    // NIST FIPS 180-4 SHA-256("")
    assert_eq!(
        run_sha256_one_block(b""),
        [
            0xe3b0c442, 0x98fc1c14, 0x9afbf4c8, 0x996fb924,
            0x27ae41e4, 0x649b934c, 0xa495991b, 0x7852b855,
        ]
    );
    // NIST FIPS 180-4 SHA-256("abc")
    assert_eq!(
        run_sha256_one_block(b"abc"),
        [
            0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223,
            0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad,
        ]
    );
}

