// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! ARMv8 AdvSIMD / V128 vector lowering helpers (integer, saturating, narrowing,
//! horizontal/across, polynomial, and FP32/FP64 vector ops).

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{ConstantData, Endianness, InstBuilder, MemFlagsData, Type, Value, types};

use crate::abi::{
    FPCR_FAST_MASK, FPCR_FZ, FPCR_RMODE_AND_IXC_MASK, FPSR_IXC, FPSR_IXC_HI64, FPSR_QC,
    SLOT_FPCR_OFF,
};
use crate::exit::{SharedHandback, emit_single_branch_handback};
use crate::lower_fp::{
    emit_or_fpsr, get_or_load_fp_fast_ixc_ok, make_cold_block, prepare_fp_handback,
};
use crate::plan::PromotedState;
use crate::wire::{IrOp, NO_VAL, WireError};

pub(crate) fn emit_vzero_hi(pos: &mut FuncCursor<'_>, v: Value) -> Value {
    let v64x2 = pos.ins().bitcast(types::I64X2, MemFlagsData::new().with_endianness(Endianness::Little), v);
    let zero = pos.ins().iconst(types::I64, 0);
    let cleared = pos.ins().insertlane(v64x2, zero, 1);
    pos.ins().bitcast(types::I8X16, MemFlagsData::new().with_endianness(Endianness::Little), cleared)
}

#[inline]
pub(crate) fn v_elem_ty(elem: u8) -> Type {
    match elem {
        0 => types::I8X16,
        1 => types::I16X8,
        2 => types::I32X4,
        _ => types::I64X2,
    }
}

#[inline]
pub(crate) fn bitcast_v(pos: &mut FuncCursor<'_>, dst_ty: Type, v: Value) -> Value {
    if pos.func.dfg.value_type(v) == dst_ty {
        v
    } else {
        pos.ins().bitcast(
            dst_ty,
            MemFlagsData::new().with_endianness(Endianness::Little),
            v,
        )
    }
}

#[inline]
pub(crate) fn vconst_bytes(pos: &mut FuncCursor<'_>, bytes: [u8; 16]) -> Value {
    let handle = pos
        .func
        .dfg
        .constants
        .insert(ConstantData::from(&bytes[..]));
    pos.ins().vconst(types::I8X16, handle)
}

#[inline]
pub(crate) fn vconst_u64x2(pos: &mut FuncCursor<'_>, lo: u64, hi: u64) -> Value {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&lo.to_le_bytes());
    bytes[8..].copy_from_slice(&hi.to_le_bytes());
    vconst_bytes(pos, bytes)
}

pub(crate) fn vconst_splat_elem(pos: &mut FuncCursor<'_>, val: u64, elem: u8) -> Value {
    let mut bytes = [0u8; 16];
    match elem {
        0 => bytes.fill(val as u8),
        1 => {
            let b = (val as u16).to_le_bytes();
            for chunk in bytes.chunks_exact_mut(2) {
                chunk.copy_from_slice(&b);
            }
        }
        2 => {
            let b = (val as u32).to_le_bytes();
            for chunk in bytes.chunks_exact_mut(4) {
                chunk.copy_from_slice(&b);
            }
        }
        _ => {
            let b = val.to_le_bytes();
            bytes[..8].copy_from_slice(&b);
            bytes[8..].copy_from_slice(&b);
        }
    }
    vconst_bytes(pos, bytes)
}

#[inline]
pub(crate) fn vshuffle_bytes(pos: &mut FuncCursor<'_>, a: Value, b: Value, mask: [u8; 16]) -> Value {
    let imm = pos.func.dfg.immediates.push(ConstantData::from(&mask[..]));
    pos.ins().shuffle(a, b, imm)
}

pub(crate) fn emit_mask_active(
    pos: &mut FuncCursor<'_>,
    v_bytes: Value,
    elem: u8,
    w32: bool,
    is_scalar: bool,
) -> Value {
    if is_scalar {
        match elem {
            0 => {
                let m = vconst_u64x2(pos, 0xff, 0);
                pos.ins().band(v_bytes, m)
            }
            1 => {
                let m = vconst_u64x2(pos, 0xffff, 0);
                pos.ins().band(v_bytes, m)
            }
            2 => {
                let m = vconst_u64x2(pos, 0xffff_ffff, 0);
                pos.ins().band(v_bytes, m)
            }
            _ => emit_vzero_hi(pos, v_bytes),
        }
    } else if w32 {
        emit_vzero_hi(pos, v_bytes)
    } else {
        v_bytes
    }
}

pub(crate) fn emit_or_qc_if_any(
    pos: &mut FuncCursor<'_>,
    sat_mask_bytes: Value,
    elem: u8,
    w32: bool,
    is_scalar: bool,
    x_ptr: Value,
    trusted_mem: MemFlagsData,
) {
    let active = emit_mask_active(pos, sat_mask_bytes, elem, w32, is_scalar);
    let any = pos.ins().vany_true(active);
    let cont_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(cont_blk);
    let set_qc_blk = make_cold_block(pos);
    pos.ins().brif(any, set_qc_blk, &[], cont_blk, &[]);

    pos.goto_bottom(set_qc_blk);
    emit_or_fpsr(pos, x_ptr, FPSR_QC, trusted_mem);
    pos.ins().jump(cont_blk, &[]);

    pos.goto_bottom(cont_blk);
}

pub(crate) fn emit_vec_widen(
    pos: &mut FuncCursor<'_>,
    a_bytes: Value,
    narrow_elem: u8,
    high: bool,
    uns: bool,
) -> Value {
    let a = bitcast_v(pos, v_elem_ty(narrow_elem), a_bytes);
    match (high, uns) {
        (false, false) => pos.ins().swiden_low(a),
        (true, false) => pos.ins().swiden_high(a),
        (false, true) => pos.ins().uwiden_low(a),
        (true, true) => pos.ins().uwiden_high(a),
    }
}

/// GF(2) polynomial multiply on `I8X16` (`PMUL`).
pub(crate) fn emit_vec_pmul8(pos: &mut FuncCursor<'_>, a: Value, b: Value) -> Value {
    let sh7 = pos.ins().iconst(types::I32, 7);
    let b0 = pos.ins().ishl(b, sh7);
    let m0 = pos.ins().sshr(b0, sh7);
    let mut acc = pos.ins().band(a, m0);
    for bit in 1..8i64 {
        let sh_a = pos.ins().iconst(types::I32, bit);
        let sh_b = pos.ins().iconst(types::I32, 7 - bit);
        let b_top = if bit == 7 {
            b
        } else {
            pos.ins().ishl(b, sh_b)
        };
        let mask = pos.ins().sshr(b_top, sh7);
        let a_sh = pos.ins().ishl(a, sh_a);
        let term = pos.ins().band(a_sh, mask);
        acc = pos.ins().bxor(acc, term);
    }
    acc
}

/// Per-lane count leading zeros on `B`, `H`, or `S` lanes via bit-smear + `popcnt`.
pub(crate) fn emit_vec_clz(pos: &mut FuncCursor<'_>, a_bytes: Value, elem: u8) -> Value {
    let vty = v_elem_ty(elem);
    let mut x = bitcast_v(pos, vty, a_bytes);
    let max_sh = match elem {
        0 => 4,
        1 => 8,
        _ => 16,
    };
    let mut sh = 1i64;
    while sh <= max_sh {
        let sh_v = pos.ins().iconst(types::I32, sh);
        let shifted = pos.ins().ushr(x, sh_v);
        x = pos.ins().bor(x, shifted);
        sh *= 2;
    }
    let x_b = bitcast_v(pos, types::I8X16, x);
    let nb = pos.ins().bnot(x_b);
    let cnt8 = pos.ins().popcnt(nb);
    if elem == 0 {
        return cnt8;
    }
    let c8_lo = pos.ins().uwiden_low(cnt8);
    let c8_hi = pos.ins().uwiden_high(cnt8);
    let cnt16 = pos.ins().iadd_pairwise(c8_lo, c8_hi);
    if elem == 1 {
        return bitcast_v(pos, types::I8X16, cnt16);
    }
    let c16_lo = pos.ins().uwiden_low(cnt16);
    let c16_hi = pos.ins().uwiden_high(cnt16);
    let cnt32 = pos.ins().iadd_pairwise(c16_lo, c16_hi);
    bitcast_v(pos, types::I8X16, cnt32)
}

/// Across-lane integer reductions (`ADDV`/`SMAXV`/`SMINV`/`UMAXV`/`UMINV`/`SADDLV`/`UADDLV`).
pub(crate) fn emit_vec_across(
    pos: &mut FuncCursor<'_>,
    a_bytes: Value,
    elem: u8,
    kind: u8,
    w32: bool,
) -> Value {
    let fold_op = |pos: &mut FuncCursor<'_>, vty: Type, k: u8, x: Value, y: Value| -> Value {
        let vx = bitcast_v(pos, vty, x);
        let vy = bitcast_v(pos, vty, y);
        let r = match k {
            0 | 5 | 6 => pos.ins().iadd(vx, vy),
            1 => pos.ins().smax(vx, vy),
            2 => pos.ins().smin(vx, vy),
            3 => pos.ins().umax(vx, vy),
            _ => pos.ins().umin(vx, vy),
        };
        bitcast_v(pos, types::I8X16, r)
    };

    if kind >= 5 {
        // Widening sum: `SADDLV` (5) / `UADDLV` (6).
        let uns = kind == 6;
        let wide_elem = elem + 1;
        let wide_ty = v_elem_ty(wide_elem);
        let mut v = if w32 {
            let w = emit_vec_widen(pos, a_bytes, elem, false, uns);
            bitcast_v(pos, types::I8X16, w)
        } else {
            let lo = emit_vec_widen(pos, a_bytes, elem, false, uns);
            let hi = emit_vec_widen(pos, a_bytes, elem, true, uns);
            let sum = pos.ins().iadd(lo, hi);
            bitcast_v(pos, types::I8X16, sum)
        };
        let hi8 = vshuffle_bytes(
            pos,
            v,
            v,
            [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7],
        );
        v = fold_op(pos, wide_ty, kind, v, hi8);
        if elem <= 1 {
            let hi4 = vshuffle_bytes(
                pos,
                v,
                v,
                [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15],
            );
            v = fold_op(pos, wide_ty, kind, v, hi4);
        }
        if elem == 0 {
            let hi2 = vshuffle_bytes(
                pos,
                v,
                v,
                [2, 3, 0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            );
            v = fold_op(pos, wide_ty, kind, v, hi2);
        }
        return emit_mask_active(pos, v, wide_elem, true, true);
    }

    let vty = v_elem_ty(elem);
    let mut v = a_bytes;
    if !w32 {
        let hi8 = vshuffle_bytes(
            pos,
            v,
            v,
            [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7],
        );
        v = fold_op(pos, vty, kind, v, hi8);
    }
    let hi4 = vshuffle_bytes(
        pos,
        v,
        v,
        [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15],
    );
    v = fold_op(pos, vty, kind, v, hi4);
    if elem <= 1 {
        let hi2 = vshuffle_bytes(
            pos,
            v,
            v,
            [2, 3, 0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        );
        v = fold_op(pos, vty, kind, v, hi2);
    }
    if elem == 0 {
        let hi1 = vshuffle_bytes(
            pos,
            v,
            v,
            [1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        );
        v = fold_op(pos, vty, kind, v, hi1);
    }
    emit_mask_active(pos, v, elem, true, true)
}

/// Exact AArch64 per-lane variable shift `[SU][R]SHL`.
pub(crate) fn emit_vec_shl_reg(
    pos: &mut FuncCursor<'_>,
    a_bytes: Value,
    b_bytes: Value,
    elem: u8,
    signed: bool,
    round: bool,
    w32: bool,
) -> Value {
    if elem <= 1 {
        // B and H lanes via multiplier swizzle + widening multiply (exact, branchless SIMD).
        let h = elem == 1;
        let es: u64 = if h { 16 } else { 8 };
        let b_cnt = if h {
            vshuffle_bytes(
                pos,
                b_bytes,
                b_bytes,
                [0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14],
            )
        } else {
            b_bytes
        };
        let zero_v = vconst_u64x2(pos, 0, 0);
        let ge_zero = pos.ins().icmp(IntCC::SignedGreaterThanOrEqual, b_cnt, zero_v);
        let neg_cnt = pos.ins().isub(zero_v, b_cnt);
        let max_r = vconst_splat_elem(pos, es + u64::from(round), 0);
        let clamped_r = pos.ins().umin(neg_cnt, max_r);
        let es_v = vconst_splat_elem(pos, es, 0);
        let r_idx = pos.ins().isub(es_v, clamped_r);
        let idx = pos.ins().bitselect(ge_zero, b_cnt, r_idx);

        let mult = if h {
            let lut_lo = vconst_u64x2(pos, 0x8040_2010_0804_0201, 0);
            let lut_hi = vconst_u64x2(pos, 0, 0x8040_2010_0804_0201);
            let m_lo = pos.ins().swizzle(lut_lo, idx);
            let m_hi = pos.ins().swizzle(lut_hi, idx);
            let lo_byte_mask = vconst_u64x2(pos, 0x00ff_00ff_00ff_00ff, 0x00ff_00ff_00ff_00ff);
            pos.ins().bitselect(lo_byte_mask, m_lo, m_hi)
        } else {
            let lut = vconst_u64x2(pos, 0x8040_2010_0804_0201, 0);
            pos.ins().swizzle(lut, idx)
        };

        let p_lo = {
            let wa = emit_vec_widen(pos, a_bytes, elem, false, !signed);
            let wm = emit_vec_widen(pos, mult, elem, false, true);
            let prod = pos.ins().imul(wa, wm);
            bitcast_v(pos, types::I8X16, prod)
        };
        let p_hi = {
            let wa = emit_vec_widen(pos, a_bytes, elem, true, !signed);
            let wm = emit_vec_widen(pos, mult, elem, true, true);
            let prod = pos.ins().imul(wa, wm);
            bitcast_v(pos, types::I8X16, prod)
        };

        let lo_mask: [u8; 16] = if h {
            [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29]
        } else {
            [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
        };
        let mut hi_mask = lo_mask;
        let step = (es / 8) as u8;
        for m in &mut hi_mask {
            *m += step;
        }
        let left_b = vshuffle_bytes(pos, p_lo, p_hi, lo_mask);
        let mut right_b = vshuffle_bytes(pos, p_lo, p_hi, hi_mask);
        if round {
            let vty = v_elem_ty(elem);
            let sh = pos.ins().iconst(types::I32, (es - 1) as i64);
            let left_ty = bitcast_v(pos, vty, left_b);
            let rbit = pos.ins().ushr(left_ty, sh);
            let right_ty = bitcast_v(pos, vty, right_b);
            let sum = pos.ins().iadd(right_ty, rbit);
            right_b = bitcast_v(pos, types::I8X16, sum);
        }
        let r = pos.ins().bitselect(ge_zero, left_b, right_b);
        return if w32 { emit_vzero_hi(pos, r) } else { r };
    }

    // S (elem=2) and D (elem=3) lanes via exact per-lane 64-bit shift arithmetic.
    let d64 = elem == 3;
    let es: i64 = if d64 { 64 } else { 32 };
    let lanes: u8 = if d64 {
        if w32 { 1 } else { 2 }
    } else if w32 {
        2
    } else {
        4
    };
    let vty = v_elem_ty(elem);
    let a_ty = bitcast_v(pos, vty, a_bytes);
    let b_ty = bitcast_v(pos, vty, b_bytes);
    let zero_b = vconst_u64x2(pos, 0, 0);
    let mut acc = bitcast_v(pos, vty, zero_b);
    let zero64 = pos.ins().iconst(types::I64, 0);
    let k63 = pos.ins().iconst(types::I64, 63);

    for li in 0..lanes {
        let a_lane = pos.ins().extractlane(a_ty, li);
        let a64 = if d64 {
            a_lane
        } else if signed {
            pos.ins().sextend(types::I64, a_lane)
        } else {
            pos.ins().uextend(types::I64, a_lane)
        };
        let b_lane = pos.ins().extractlane(b_ty, li);
        let b8 = pos.ins().ireduce(types::I8, b_lane);
        let s = pos.ins().sextend(types::I64, b8);

        // Left path (s >= 0): s < es ? (a << s) : 0
        let l_sh = pos.ins().ishl(a64, s);
        let l_in = pos.ins().icmp_imm_s(IntCC::SignedLessThan, s, es);
        let left_v = pos.ins().select(l_in, l_sh, zero64);

        // Right path (s < 0, n = -s in 1..=128):
        let n = pos.ins().ineg(s);
        let mut right_v = if signed {
            let n_lt63 = pos.ins().icmp_imm_s(IntCC::SignedLessThan, n, 63);
            let n_cl = pos.ins().select(n_lt63, n, k63);
            pos.ins().sshr(a64, n_cl)
        } else {
            let r_sh = pos.ins().ushr(a64, n);
            let n_lt64 = pos.ins().icmp_imm_s(IntCC::SignedLessThan, n, 64);
            pos.ins().select(n_lt64, r_sh, zero64)
        };
        if round {
            let n_m1 = pos.ins().iadd_imm_s(n, -1);
            let rbit = if signed {
                let nm1_lt63 = pos.ins().icmp_imm_s(IntCC::SignedLessThan, n_m1, 63);
                let nm1_cl = pos.ins().select(nm1_lt63, n_m1, k63);
                let shifted = pos.ins().sshr(a64, nm1_cl);
                pos.ins().band_imm_s(shifted, 1)
            } else {
                let shifted = pos.ins().ushr(a64, n_m1);
                let bit = pos.ins().band_imm_s(shifted, 1);
                let n_le64 = pos.ins().icmp_imm_s(IntCC::SignedLessThan, n, 65);
                pos.ins().select(n_le64, bit, zero64)
            };
            right_v = pos.ins().iadd(right_v, rbit);
        }
        let is_left = pos.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, s, 0);
        let lane_res64 = pos.ins().select(is_left, left_v, right_v);
        let lane_res = if d64 {
            lane_res64
        } else {
            pos.ins().ireduce(types::I32, lane_res64)
        };
        acc = pos.ins().insertlane(acc, lane_res, li);
    }
    bitcast_v(pos, types::I8X16, acc)
}

/// Portable saturating add/sub with exact saturation lane mask for any lane width.
pub(crate) fn emit_qaddsub_bits(
    pos: &mut FuncCursor<'_>,
    elem: u8,
    uns: bool,
    is_sub: bool,
    a_ty: Value,
    b_ty: Value,
) -> (Value, Value) {
    let vty = v_elem_ty(elem);
    let top: i64 = (8i64 << elem) - 1;
    let top_v = pos.ins().iconst(types::I32, top);
    let w = if is_sub {
        pos.ins().isub(a_ty, b_ty)
    } else {
        pos.ins().iadd(a_ty, b_ty)
    };
    let ovf = if uns && !is_sub {
        // (a & b) | ((a | b) & ~w)
        let ab = pos.ins().band(a_ty, b_ty);
        let aob = pos.ins().bor(a_ty, b_ty);
        let t = pos.ins().band_not(aob, w);
        pos.ins().bor(ab, t)
    } else if uns {
        // (b & ~a) | (w & ~(a ^ b))
        let bna = pos.ins().band_not(b_ty, a_ty);
        let axb = pos.ins().bxor(a_ty, b_ty);
        let t = pos.ins().band_not(w, axb);
        pos.ins().bor(bna, t)
    } else if !is_sub {
        // (w ^ a) & (w ^ b)
        let wa = pos.ins().bxor(w, a_ty);
        let wb = pos.ins().bxor(w, b_ty);
        pos.ins().band(wa, wb)
    } else {
        // (a ^ b) & (a ^ w)
        let ab = pos.ins().bxor(a_ty, b_ty);
        let aw = pos.ins().bxor(a_ty, w);
        pos.ins().band(ab, aw)
    };
    let f = pos.ins().sshr(ovf, top_v);
    let res = if uns {
        if is_sub {
            pos.ins().band_not(w, f)
        } else {
            pos.ins().bor(w, f)
        }
    } else {
        let sign = pos.ins().sshr(a_ty, top_v);
        let max_pos_b = vconst_splat_elem(pos, (1u64 << top) - 1, elem);
        let max_pos = bitcast_v(pos, vty, max_pos_b);
        let bound = pos.ins().bxor(sign, max_pos);
        pos.ins().bitselect(f, bound, w)
    };
    (
        bitcast_v(pos, types::I8X16, res),
        bitcast_v(pos, types::I8X16, f),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_vec_qbin(
    pos: &mut FuncCursor<'_>,
    a_raw: Value,
    b_raw: Value,
    c_opt: Option<Value>,
    elem: u8,
    subop: u8,
    w32: bool,
    is_scalar: bool,
    is_high_half: bool,
    x_ptr: Value,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    match subop {
        0..=3 => {
            // 0=sqadd, 1=uqadd, 2=sqsub, 3=uqsub
            let uns = (subop & 1) != 0;
            let is_sub = (subop & 2) != 0;
            let vty = v_elem_ty(elem);
            let a = bitcast_v(pos, vty, a_raw);
            let b = bitcast_v(pos, vty, b_raw);
            let (res_b, sat_b) = if elem < 2 {
                let sat = match (uns, is_sub) {
                    (false, false) => pos.ins().sadd_sat(a, b),
                    (true, false) => pos.ins().uadd_sat(a, b),
                    (false, true) => pos.ins().ssub_sat(a, b),
                    (true, true) => pos.ins().usub_sat(a, b),
                };
                let wrap = if is_sub {
                    pos.ins().isub(a, b)
                } else {
                    pos.ins().iadd(a, b)
                };
                let sb = bitcast_v(pos, types::I8X16, sat);
                let wb = bitcast_v(pos, types::I8X16, wrap);
                (sb, pos.ins().bxor(sb, wb))
            } else {
                emit_qaddsub_bits(pos, elem, uns, is_sub, a, b)
            };
            emit_or_qc_if_any(pos, sat_b, elem, w32, is_scalar, x_ptr, trusted_mem);
            Ok(emit_mask_active(pos, res_b, elem, w32, is_scalar))
        }
        4 | 5 => {
            // 4=sqdmulh, 5=sqrdmulh (elem 1..=2)
            if elem != 1 && elem != 2 {
                return Err(WireError::UnsupportedInSlice(IrOp::VqBin as u8));
            }
            let is_round = subop == 5;
            let vty = v_elem_ty(elem);
            let a = bitcast_v(pos, vty, a_raw);
            let b = bitcast_v(pos, vty, b_raw);
            let min_val = 1u64 << ((8u32 << elem) - 1);
            let min_b = vconst_splat_elem(pos, min_val, elem);
            let min_v = bitcast_v(pos, vty, min_b);
            let a_min = pos.ins().icmp(IntCC::Equal, a, min_v);
            let b_min = pos.ins().icmp(IntCC::Equal, b, min_v);
            let sat_ty = pos.ins().band(a_min, b_min);
            let sat_b = bitcast_v(pos, types::I8X16, sat_ty);

            let res_b = if elem == 1 {
                if is_round {
                    let qm = pos.ins().sqmul_round_sat(a, b);
                    bitcast_v(pos, types::I8X16, qm)
                } else {
                    let sh15 = pos.ins().iconst(types::I32, 15);
                    let a_lo = pos.ins().swiden_low(a);
                    let b_lo = pos.ins().swiden_low(b);
                    let m_lo = pos.ins().imul(a_lo, b_lo);
                    let p_lo = pos.ins().sshr(m_lo, sh15);
                    let a_hi = pos.ins().swiden_high(a);
                    let b_hi = pos.ins().swiden_high(b);
                    let m_hi = pos.ins().imul(a_hi, b_hi);
                    let p_hi = pos.ins().sshr(m_hi, sh15);
                    let nr = pos.ins().snarrow(p_lo, p_hi);
                    bitcast_v(pos, types::I8X16, nr)
                }
            } else {
                let sh31 = pos.ins().iconst(types::I32, 31);
                let rnd_c = if is_round {
                    let rb = vconst_splat_elem(pos, 1u64 << 30, 3);
                    Some(bitcast_v(pos, types::I64X2, rb))
                } else {
                    None
                };
                let a_lo = pos.ins().swiden_low(a);
                let b_lo = pos.ins().swiden_low(b);
                let mut p_lo = pos.ins().imul(a_lo, b_lo);
                let a_hi = pos.ins().swiden_high(a);
                let b_hi = pos.ins().swiden_high(b);
                let mut p_hi = pos.ins().imul(a_hi, b_hi);
                if let Some(rc) = rnd_c {
                    p_lo = pos.ins().iadd(p_lo, rc);
                    p_hi = pos.ins().iadd(p_hi, rc);
                }
                let s_lo = pos.ins().sshr(p_lo, sh31);
                let r_lo = bitcast_v(pos, types::I8X16, s_lo);
                let s_hi = pos.ins().sshr(p_hi, sh31);
                let r_hi = bitcast_v(pos, types::I8X16, s_hi);
                let packed = vshuffle_bytes(
                    pos,
                    r_lo,
                    r_hi,
                    [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27],
                );
                pos.ins().bxor(packed, sat_b)
            };
            emit_or_qc_if_any(pos, sat_b, elem, w32, is_scalar, x_ptr, trusted_mem);
            Ok(emit_mask_active(pos, res_b, elem, w32, is_scalar))
        }
        6..=8 => {
            // 6=sqdmull, 7=sqdmlal, 8=sqdmlsl (narrow elem 1..=2 -> wide elem+1)
            if elem != 1 && elem != 2 {
                return Err(WireError::UnsupportedInSlice(IrOp::VqBin as u8));
            }
            let wide_elem = elem + 1;
            let wide_ty = v_elem_ty(wide_elem);
            let wa = emit_vec_widen(pos, a_raw, elem, is_high_half, false);
            let wb = emit_vec_widen(pos, b_raw, elem, is_high_half, false);
            let p = pos.ins().imul(wa, wb);
            let p2 = pos.ins().iadd(p, p);
            let wide_min_b = vconst_splat_elem(pos, 1u64 << ((8u32 << wide_elem) - 1), wide_elem);
            let wide_min = bitcast_v(pos, wide_ty, wide_min_b);
            let f1 = pos.ins().icmp(IntCC::Equal, p2, wide_min);
            let p_sat = pos.ins().bxor(p2, f1);
            let f1_b = bitcast_v(pos, types::I8X16, f1);
            let (res_b, sat_b) = if subop == 6 {
                (bitcast_v(pos, types::I8X16, p_sat), f1_b)
            } else {
                let c_raw = c_opt.ok_or(WireError::MissingOperand {
                    inst: 0,
                    slot: "vq_bin c",
                })?;
                let c_ty = bitcast_v(pos, wide_ty, c_raw);
                let (acc_b, f2_b) =
                    emit_qaddsub_bits(pos, wide_elem, false, subop == 8, c_ty, p_sat);
                (acc_b, pos.ins().bor(f1_b, f2_b))
            };
            emit_or_qc_if_any(pos, sat_b, wide_elem, w32, is_scalar, x_ptr, trusted_mem);
            Ok(emit_mask_active(pos, res_b, wide_elem, w32, is_scalar))
        }
        _ => Err(WireError::UnsupportedInSlice(IrOp::VqBin as u8)),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_vec_qun(
    pos: &mut FuncCursor<'_>,
    a_raw: Value,
    elem: u8,
    subop: u8,
    sh: u16,
    w32: bool,
    is_scalar: bool,
    x_ptr: Value,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    let vty = v_elem_ty(elem);
    let a = bitcast_v(pos, vty, a_raw);
    let (res_b, sat_b) = match subop {
        0 | 1 => {
            // 0=sqabs, 1=sqneg
            let min_val = 1u64 << ((8u32 << elem) - 1);
            let min_b = vconst_splat_elem(pos, min_val, elem);
            let min_v = bitcast_v(pos, vty, min_b);
            let f = pos.ins().icmp(IntCC::Equal, a, min_v);
            let r0 = if subop == 1 {
                pos.ins().ineg(a)
            } else {
                pos.ins().iabs(a)
            };
            let res = pos.ins().bxor(r0, f);
            (
                bitcast_v(pos, types::I8X16, res),
                bitcast_v(pos, types::I8X16, f),
            )
        }
        2..=4 => {
            // 2=sqshl, 3=uqshl, 4=sqshlu
            let top: i64 = (8i64 << elem) - 1;
            let sh_v = pos.ins().iconst(types::I32, sh as i64);
            let w = pos.ins().ishl(a, sh_v);
            let back = if subop == 2 {
                pos.ins().sshr(w, sh_v)
            } else {
                pos.ins().ushr(w, sh_v)
            };
            let mut f = pos.ins().icmp(IntCC::NotEqual, back, a);
            let res = match subop {
                2 => {
                    let top_v = pos.ins().iconst(types::I32, top);
                    let sign = pos.ins().sshr(a, top_v);
                    let max_pos_b = vconst_splat_elem(pos, (1u64 << top) - 1, elem);
                    let max_pos = bitcast_v(pos, vty, max_pos_b);
                    let bound = pos.ins().bxor(sign, max_pos);
                    pos.ins().bitselect(f, bound, w)
                }
                3 => pos.ins().bor(w, f),
                _ => {
                    let top_v = pos.ins().iconst(types::I32, top);
                    let neg = pos.ins().sshr(a, top_v);
                    let clamped_pos = pos.ins().bor(w, f);
                    let r = pos.ins().band_not(clamped_pos, neg);
                    f = pos.ins().bor(f, neg);
                    r
                }
            };
            (
                bitcast_v(pos, types::I8X16, res),
                bitcast_v(pos, types::I8X16, f),
            )
        }
        _ => return Err(WireError::UnsupportedInSlice(IrOp::VqUn as u8)),
    };
    emit_or_qc_if_any(pos, sat_b, elem, w32, is_scalar, x_ptr, trusted_mem);
    Ok(emit_mask_active(pos, res_b, elem, w32, is_scalar))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_vec_qnarrow(
    pos: &mut FuncCursor<'_>,
    a_raw: Value,
    b_opt: Option<Value>,
    narrow_elem: u8,
    x_bits: u8,
    sh: u16,
    w32: bool,
    x_ptr: Value,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    if narrow_elem > 2 {
        return Err(WireError::UnsupportedInSlice(IrOp::VqNarrow as u8));
    }
    let wide_elem = narrow_elem + 1;
    let wide_ty = v_elem_ty(wide_elem);
    let src_signed = (x_bits & 1) != 0;
    let dst_signed = (x_bits & 2) != 0;
    let round = (x_bits & 4) != 0;
    let is_scalar = (x_bits & 8) != 0;
    let nb = 8u32 << narrow_elem;

    let a_w = bitcast_v(pos, wide_ty, a_raw);
    let x_w = if sh != 0 {
        let sh_v = pos.ins().iconst(types::I32, sh as i64);
        let shifted = if src_signed {
            pos.ins().sshr(a_w, sh_v)
        } else {
            pos.ins().ushr(a_w, sh_v)
        };
        if round {
            let one_b = vconst_splat_elem(pos, 1, wide_elem);
            let one = bitcast_v(pos, wide_ty, one_b);
            let bit = if sh == 1 {
                pos.ins().band(a_w, one)
            } else {
                let shm1 = pos.ins().iconst(types::I32, (sh - 1) as i64);
                let shr_m1 = pos.ins().ushr(a_w, shm1);
                pos.ins().band(shr_m1, one)
            };
            pos.ins().iadd(shifted, bit)
        } else {
            shifted
        }
    } else {
        a_w
    };

    let hi_val: u64 = (1u64 << (if dst_signed { nb - 1 } else { nb })) - 1;
    let lo_val: u64 = if dst_signed {
        let wide_mask = if 2 * nb == 64 {
            u64::MAX
        } else {
            (1u64 << (2 * nb)) - 1
        };
        wide_mask & !((1u64 << (nb - 1)) - 1)
    } else {
        0
    };
    let hi_b = vconst_splat_elem(pos, hi_val, wide_elem);
    let hi_v = bitcast_v(pos, wide_ty, hi_b);
    let lo_b = vconst_splat_elem(pos, lo_val, wide_elem);
    let lo_v = bitcast_v(pos, wide_ty, lo_b);

    let cl_w = if wide_elem < 3 {
        if src_signed {
            let c1 = pos.ins().smax(x_w, lo_v);
            pos.ins().smin(c1, hi_v)
        } else {
            pos.ins().umin(x_w, hi_v)
        }
    } else if src_signed {
        let gt_hi = pos.ins().icmp(IntCC::SignedGreaterThan, x_w, hi_v);
        let c1 = pos.ins().bitselect(gt_hi, hi_v, x_w);
        let lt_lo = pos.ins().icmp(IntCC::SignedLessThan, c1, lo_v);
        pos.ins().bitselect(lt_lo, lo_v, c1)
    } else {
        let gt_hi = pos.ins().icmp(IntCC::UnsignedGreaterThan, x_w, hi_v);
        pos.ins().bitselect(gt_hi, hi_v, x_w)
    };

    let cl_b = bitcast_v(pos, types::I8X16, cl_w);
    let x_b = bitcast_v(pos, types::I8X16, x_w);
    let sat_b = pos.ins().bxor(cl_b, x_b);
    emit_or_qc_if_any(
        pos,
        sat_b,
        wide_elem,
        is_scalar,
        is_scalar,
        x_ptr,
        trusted_mem,
    );

    if is_scalar {
        return Ok(emit_mask_active(pos, cl_b, narrow_elem, true, true));
    }
    let esz = 1u8 << narrow_elem;
    let mut uzp = [0u8; 16];
    for j in 0..8u8 {
        let src = (j / esz) * 2 * esz + (j % esz);
        uzp[j as usize] = src;
        uzp[(8 + j) as usize] = 16 + src;
    }
    let packed = vshuffle_bytes(pos, cl_b, cl_b, uzp);
    if w32 {
        Ok(emit_vzero_hi(pos, packed))
    } else {
        let vd = b_opt.ok_or(WireError::MissingOperand {
            inst: 0,
            slot: "vq_narrow b",
        })?;
        Ok(vshuffle_bytes(
            pos,
            vd,
            packed,
            [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
        ))
    }
}

pub(crate) fn emit_vec_fp_in_range(pos: &mut FuncCursor<'_>, v_bytes: Value, is_f64: bool) -> Value {
    let sh1 = pos.ins().iconst(types::I32, 1);
    if !is_f64 {
        let bits = bitcast_v(pos, types::I32X4, v_bytes);
        let shl1 = pos.ins().ishl(bits, sh1);
        let lo_b = vconst_splat_elem(pos, 2u64 << 24, 2);
        let lo = bitcast_v(pos, types::I32X4, lo_b);
        let span_b = vconst_splat_elem(pos, (0xffu64 - 3) << 24, 2);
        let span = bitcast_v(pos, types::I32X4, span_b);
        let diff = pos.ins().isub(shl1, lo);
        pos.ins().icmp(IntCC::UnsignedLessThan, diff, span)
    } else {
        let bits = bitcast_v(pos, types::I64X2, v_bytes);
        let shl1 = pos.ins().ishl(bits, sh1);
        let lo_b = vconst_splat_elem(pos, 2u64 << 53, 3);
        let lo = bitcast_v(pos, types::I64X2, lo_b);
        let span_b = vconst_splat_elem(pos, (0x7ffu64 - 3) << 53, 3);
        let span = bitcast_v(pos, types::I64X2, span_b);
        let diff = pos.ins().isub(shl1, lo);
        pos.ins().icmp(IntCC::UnsignedLessThan, diff, span)
    }
}

pub(crate) fn emit_vec_fp_is_zero(pos: &mut FuncCursor<'_>, v_bytes: Value, is_f64: bool) -> Value {
    let vty = if is_f64 { types::I64X2 } else { types::I32X4 };
    let sh1 = pos.ins().iconst(types::I32, 1);
    let bits = bitcast_v(pos, vty, v_bytes);
    let shl1 = pos.ins().ishl(bits, sh1);
    let zero_b = vconst_u64x2(pos, 0, 0);
    let zero = bitcast_v(pos, vty, zero_b);
    pos.ins().icmp(IntCC::Equal, shl1, zero)
}

pub(crate) fn emit_vec_all_active_true(
    pos: &mut FuncCursor<'_>,
    mask_v: Value,
    is_f64: bool,
    w32: bool,
    is_scalar: bool,
) -> Value {
    if is_scalar || (w32 && is_f64) {
        let lane0 = pos.ins().extractlane(mask_v, 0);
        pos.ins().icmp_imm_s(IntCC::NotEqual, lane0, 0)
    } else if w32 {
        let mb = bitcast_v(pos, types::I8X16, mask_v);
        let pad = vconst_u64x2(pos, 0, u64::MAX);
        let or_b = pos.ins().bor(mb, pad);
        let padded = bitcast_v(pos, types::I32X4, or_b);
        pos.ins().vall_true(padded)
    } else {
        pos.ins().vall_true(mask_v)
    }
}

pub(crate) fn emit_vec_frinta(pos: &mut FuncCursor<'_>, a: Value, is_f64: bool) -> Value {
    let fty = if is_f64 { types::F64X2 } else { types::F32X4 };
    let ity = if is_f64 { types::I64X2 } else { types::I32X4 };
    let elem = if is_f64 { 3 } else { 2 };
    let t = pos.ins().trunc(a);
    let sign_mask = vconst_splat_elem(
        pos,
        if is_f64 { 1u64 << 63 } else { 1u64 << 31 },
        elem,
    );
    let one_bits = vconst_splat_elem(
        pos,
        if is_f64 {
            0x3ff0_0000_0000_0000
        } else {
            0x3f80_0000
        },
        elem,
    );
    let half_b = vconst_splat_elem(
        pos,
        if is_f64 {
            0x3fe0_0000_0000_0000
        } else {
            0x3f00_0000
        },
        elem,
    );
    let half_f = bitcast_v(pos, fty, half_b);
    let a_b = bitcast_v(pos, types::I8X16, a);
    let sign_b = pos.ins().band(a_b, sign_mask);
    let signed_one_b = pos.ins().bor(sign_b, one_bits);
    let signed_one = bitcast_v(pos, fty, signed_one_b);
    let away = pos.ins().fadd(t, signed_one);
    let sub_at = pos.ins().fsub(a, t);
    let diff = pos.ins().fabs(sub_at);
    let ge_half = pos.ins().fcmp(FloatCC::GreaterThanOrEqual, diff, half_f);
    let away_i = bitcast_v(pos, ity, away);
    let t_i = bitcast_v(pos, ity, t);
    let sel = pos.ins().bitselect(ge_half, away_i, t_i);
    bitcast_v(pos, fty, sel)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_vec_fp_bin(
    pos: &mut FuncCursor<'_>,
    a_raw: Value,
    b_raw: Value,
    is_f64: bool,
    subop: u8,
    w32: bool,
    is_scalar: bool,
    exact: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    cached_fp_ok: &mut Option<Value>,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    let elem = if is_f64 { 3 } else { 2 };
    let fty = if is_f64 { types::F64X2 } else { types::F32X4 };
    let a = bitcast_v(pos, fty, a_raw);
    let b = bitcast_v(pos, fty, b_raw);

    let r_v = match subop {
        0 => pos.ins().fadd(a, b),
        1 => pos.ins().fsub(a, b),
        2 => pos.ins().fmul(a, b),
        3 => pos.ins().fdiv(a, b),
        4 => {
            let d = pos.ins().fsub(a, b);
            pos.ins().fabs(d)
        }
        5 | 7 => pos.ins().fmax(a, b),
        6 | 8 => pos.ins().fmin(a, b),
        9 => pos.ins().fcmp(FloatCC::Equal, a, b),
        10 => pos.ins().fcmp(FloatCC::GreaterThanOrEqual, a, b),
        11 => pos.ins().fcmp(FloatCC::GreaterThan, a, b),
        12 => pos.ins().fcmp(FloatCC::LessThan, a, b),
        13 => pos.ins().fcmp(FloatCC::LessThanOrEqual, a, b),
        14 => {
            let aa = pos.ins().fabs(a);
            let bb = pos.ins().fabs(b);
            pos.ins().fcmp(FloatCC::GreaterThanOrEqual, aa, bb)
        }
        15 => {
            let aa = pos.ins().fabs(a);
            let bb = pos.ins().fabs(b);
            pos.ins().fcmp(FloatCC::GreaterThan, aa, bb)
        }
        _ => return Err(WireError::UnsupportedInSlice(IrOp::VfpBin as u8)),
    };
    let r_bytes = bitcast_v(pos, types::I8X16, r_v);

    if exact {
        if subop <= 4 {
            let fp_ok = get_or_load_fp_fast_ixc_ok(pos, x_ptr, cached_fp_ok, trusted_mem);
            let r_rng = emit_vec_fp_in_range(pos, r_bytes, is_f64);
            let r_zero = emit_vec_fp_is_zero(pos, r_bytes, is_f64);
            let exact_zero = match subop {
                0 | 1 | 4 => r_zero,
                2 => {
                    let az = emit_vec_fp_is_zero(pos, a_raw, is_f64);
                    let bz = emit_vec_fp_is_zero(pos, b_raw, is_f64);
                    let abz = pos.ins().bor(az, bz);
                    pos.ins().band(r_zero, abz)
                }
                _ => {
                    let az = emit_vec_fp_is_zero(pos, a_raw, is_f64);
                    pos.ins().band(r_zero, az)
                }
            };
            let lane_ok = pos.ins().bor(r_rng, exact_zero);
            let lanes_ok = emit_vec_all_active_true(pos, lane_ok, is_f64, w32, is_scalar);
            let ok = pos.ins().band(fp_ok, lanes_ok);
            let fail = pos.ins().icmp_imm_s(IntCC::Equal, ok, 0);
            emit_single_branch_handback(
                pos,
                fail,
                x_ptr,
                cur_jl,
                op_k,
                NO_VAL,
                &[],
                promoted,
                shared_hb,
                trusted_mem,
            )?;
        } else {
            let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
            let fz_nz = pos.ins().band_imm_s(fpcr, FPCR_FZ as i64);
            let fz_ok = pos.ins().icmp_imm_s(IntCC::Equal, fz_nz, 0);
            let a_ok = pos.ins().fcmp(FloatCC::Equal, a, a);
            let b_ok = pos.ins().fcmp(FloatCC::Equal, b, b);
            let ab_ok = pos.ins().band(a_ok, b_ok);
            let lanes_ok = emit_vec_all_active_true(pos, ab_ok, is_f64, w32, is_scalar);
            let ok = pos.ins().band(fz_ok, lanes_ok);
            let fail = pos.ins().icmp_imm_s(IntCC::Equal, ok, 0);
            emit_single_branch_handback(
                pos,
                fail,
                x_ptr,
                cur_jl,
                op_k,
                NO_VAL,
                &[],
                promoted,
                shared_hb,
                trusted_mem,
            )?;
        }
    }

    Ok(emit_mask_active(pos, r_bytes, elem, w32, is_scalar))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_vec_fp_fma(
    pos: &mut FuncCursor<'_>,
    a_raw: Value,
    b_raw: Value,
    c_raw: Value,
    is_f64: bool,
    subop: u8,
    w32: bool,
    is_scalar: bool,
    exact: bool,
    has_fma: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    cached_fp_ok: &mut Option<Value>,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Option<Value>, WireError> {
    if subop > 1 {
        return Err(WireError::UnsupportedInSlice(IrOp::VfpFma as u8));
    }
    if exact && !has_fma {
        let (hb_blk, hb_args) = prepare_fp_handback(pos, cur_jl, op_k, promoted, shared_hb);
        pos.ins().jump(hb_blk, &hb_args);
        return Ok(None);
    }
    let elem = if is_f64 { 3 } else { 2 };
    let fty = if is_f64 { types::F64X2 } else { types::F32X4 };
    let a = bitcast_v(pos, fty, a_raw);
    let b = bitcast_v(pos, fty, b_raw);
    let c = bitcast_v(pos, fty, c_raw);
    let a_eff = if subop == 1 { pos.ins().fneg(a) } else { a };
    let r = pos.ins().fma(a_eff, b, c);
    let r_bytes = bitcast_v(pos, types::I8X16, r);

    if exact {
        let fp_ok = get_or_load_fp_fast_ixc_ok(pos, x_ptr, cached_fp_ok, trusted_mem);
        let r_rng = emit_vec_fp_in_range(pos, r_bytes, is_f64);
        let r_zero = emit_vec_fp_is_zero(pos, r_bytes, is_f64);
        let a_zero = emit_vec_fp_is_zero(pos, a_raw, is_f64);
        let b_zero = emit_vec_fp_is_zero(pos, b_raw, is_f64);
        let c_zero = emit_vec_fp_is_zero(pos, c_raw, is_f64);
        let ab_zero = pos.ins().bor(a_zero, b_zero);
        let rc_zero = pos.ins().band(r_zero, c_zero);
        let all_zero = pos.ins().band(rc_zero, ab_zero);
        let lane_ok = pos.ins().bor(r_rng, all_zero);
        let lanes_ok = emit_vec_all_active_true(pos, lane_ok, is_f64, w32, is_scalar);
        let ok = pos.ins().band(fp_ok, lanes_ok);
        let fail = pos.ins().icmp_imm_s(IntCC::Equal, ok, 0);
        emit_single_branch_handback(
            pos,
            fail,
            x_ptr,
            cur_jl,
            op_k,
            NO_VAL,
            &[],
            promoted,
            shared_hb,
            trusted_mem,
        )?;
    }

    Ok(Some(emit_mask_active(pos, r_bytes, elem, w32, is_scalar)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_vec_fp_un(
    pos: &mut FuncCursor<'_>,
    a_raw: Value,
    b_opt: Option<Value>,
    is_f64: bool,
    subop: u8,
    w32: bool,
    is_scalar: bool,
    is_high_half: bool,
    exact: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    cached_fp_ok: &mut Option<Value>,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    let elem = if is_f64 { 3 } else { 2 };
    let fty = if is_f64 { types::F64X2 } else { types::F32X4 };
    let ity = if is_f64 { types::I64X2 } else { types::I32X4 };

    match subop {
        0 => {
            // fsqrt
            let a = bitcast_v(pos, fty, a_raw);
            let r = pos.ins().sqrt(a);
            let r_bytes = bitcast_v(pos, types::I8X16, r);
            if exact {
                let fp_ok = get_or_load_fp_fast_ixc_ok(pos, x_ptr, cached_fp_ok, trusted_mem);
                let r_rng = emit_vec_fp_in_range(pos, r_bytes, is_f64);
                let r_zero = emit_vec_fp_is_zero(pos, r_bytes, is_f64);
                let a_zero = emit_vec_fp_is_zero(pos, a_raw, is_f64);
                let exact_zero = pos.ins().band(r_zero, a_zero);
                let lane_ok = pos.ins().bor(r_rng, exact_zero);
                let lanes_ok = emit_vec_all_active_true(pos, lane_ok, is_f64, w32, is_scalar);
                let ok = pos.ins().band(fp_ok, lanes_ok);
                let fail = pos.ins().icmp_imm_s(IntCC::Equal, ok, 0);
                emit_single_branch_handback(
                    pos,
                    fail,
                    x_ptr,
                    cur_jl,
                    op_k,
                    NO_VAL,
                    &[],
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?;
            }
            Ok(emit_mask_active(pos, r_bytes, elem, w32, is_scalar))
        }
        1..=7 => {
            // 1=frintn, 2=frintm, 3=frintp, 4=frintz, 5=frinta, 6=frintx, 7=frinti
            let a = bitcast_v(pos, fty, a_raw);
            if exact {
                let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
                let mask = if subop >= 6 { FPCR_FAST_MASK } else { FPCR_FZ };
                let fpcr_bad = pos.ins().band_imm_s(fpcr, mask as i64);
                let fpcr_ok = pos.ins().icmp_imm_s(IntCC::Equal, fpcr_bad, 0);
                let non_nan = pos.ins().fcmp(FloatCC::Equal, a, a);
                let lanes_ok = emit_vec_all_active_true(pos, non_nan, is_f64, w32, is_scalar);
                let ok = pos.ins().band(fpcr_ok, lanes_ok);
                let fail = pos.ins().icmp_imm_s(IntCC::Equal, ok, 0);
                emit_single_branch_handback(
                    pos,
                    fail,
                    x_ptr,
                    cur_jl,
                    op_k,
                    NO_VAL,
                    &[],
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?;
            }
            let r = match subop {
                1 | 6 | 7 => pos.ins().nearest(a),
                2 => pos.ins().floor(a),
                3 => pos.ins().ceil(a),
                4 => pos.ins().trunc(a),
                _ => emit_vec_frinta(pos, a, is_f64),
            };
            if exact && subop == 6 {
                *cached_fp_ok = None;
                let ne_v = pos.ins().fcmp(FloatCC::NotEqual, r, a);
                let ne = bitcast_v(pos, types::I8X16, ne_v);
                let active_ne = emit_mask_active(pos, ne, elem, w32, is_scalar);
                let any_ne = pos.ins().vany_true(active_ne);
                let cont_blk = pos.func.dfg.make_block();
                pos.func.layout.append_block(cont_blk);
                let set_ixc_blk = make_cold_block(pos);
                pos.ins().brif(any_ne, set_ixc_blk, &[], cont_blk, &[]);
                pos.goto_bottom(set_ixc_blk);
                emit_or_fpsr(pos, x_ptr, FPSR_IXC, trusted_mem);
                pos.ins().jump(cont_blk, &[]);
                pos.goto_bottom(cont_blk);
            }
            let r_bytes = bitcast_v(pos, types::I8X16, r);
            Ok(emit_mask_active(pos, r_bytes, elem, w32, is_scalar))
        }
        8 | 9 => {
            // 8=scvtf, 9=ucvtf
            let is_unsigned = subop == 9;
            if exact {
                let fpcr_fpsr = pos.ins().load(types::I64, trusted_mem, x_ptr, SLOT_FPCR_OFF);
                let masked = pos.ins().band_imm_s(fpcr_fpsr, FPCR_RMODE_AND_IXC_MASK);
                let fail = pos.ins().icmp_imm_s(IntCC::NotEqual, masked, FPSR_IXC_HI64);
                emit_single_branch_handback(
                    pos,
                    fail,
                    x_ptr,
                    cur_jl,
                    op_k,
                    NO_VAL,
                    &[],
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?;
            }
            let a_i = bitcast_v(pos, ity, a_raw);
            let r_f = if !is_f64 {
                if is_unsigned {
                    pos.ins().fcvt_from_uint(types::F32X4, a_i)
                } else {
                    pos.ins().fcvt_from_sint(types::F32X4, a_i)
                }
            } else {
                let l0 = pos.ins().extractlane(a_i, 0);
                let l1 = pos.ins().extractlane(a_i, 1);
                let f0 = if is_unsigned {
                    pos.ins().fcvt_from_uint(types::F64, l0)
                } else {
                    pos.ins().fcvt_from_sint(types::F64, l0)
                };
                let f1 = if is_unsigned {
                    pos.ins().fcvt_from_uint(types::F64, l1)
                } else {
                    pos.ins().fcvt_from_sint(types::F64, l1)
                };
                let v0 = pos.ins().scalar_to_vector(types::F64X2, f0);
                pos.ins().insertlane(v0, f1, 1)
            };
            let r_bytes = bitcast_v(pos, types::I8X16, r_f);
            Ok(emit_mask_active(pos, r_bytes, elem, w32, is_scalar))
        }
        10..=19 => {
            // fcvt{z,n,m,p,a}{s,u}
            let mode = (subop - 10) / 2; // 0=Z, 1=N, 2=M, 3=P, 4=A
            let is_unsigned = ((subop - 10) & 1) != 0;
            let a = bitcast_v(pos, fty, a_raw);
            let rnd = match mode {
                0 => {
                    if exact {
                        pos.ins().trunc(a)
                    } else {
                        a
                    }
                }
                1 => pos.ins().nearest(a),
                2 => pos.ins().floor(a),
                3 => pos.ins().ceil(a),
                _ => emit_vec_frinta(pos, a, is_f64),
            };
            if exact {
                let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
                let fz_nz = pos.ins().band_imm_s(fpcr, FPCR_FZ as i64);
                let fz_ok = pos.ins().icmp_imm_s(IntCC::Equal, fz_nz, 0);
                let (lo_bits, hi_bits) = if is_f64 {
                    if is_unsigned {
                        (0xbff0_0000_0000_0000u64, 0x43f0_0000_0000_0000u64)
                    } else {
                        (0xc3e0_0000_0000_0000u64, 0x43e0_0000_0000_0000u64)
                    }
                } else if is_unsigned {
                    (0xbf80_0000u64, 0x4f80_0000u64)
                } else {
                    (0xcf00_0000u64, 0x4f00_0000u64)
                };
                let lo_b = vconst_splat_elem(pos, lo_bits, elem);
                let lo_v = bitcast_v(pos, fty, lo_b);
                let hi_b = vconst_splat_elem(pos, hi_bits, elem);
                let hi_v = bitcast_v(pos, fty, hi_b);
                let lo_ok = if is_unsigned {
                    pos.ins().fcmp(FloatCC::GreaterThan, rnd, lo_v)
                } else {
                    pos.ins().fcmp(FloatCC::GreaterThanOrEqual, rnd, lo_v)
                };
                let hi_ok = pos.ins().fcmp(FloatCC::LessThan, rnd, hi_v);
                let rng_ok = pos.ins().band(lo_ok, hi_ok);
                let lanes_ok = emit_vec_all_active_true(pos, rng_ok, is_f64, w32, is_scalar);
                let ok = pos.ins().band(fz_ok, lanes_ok);
                let fail = pos.ins().icmp_imm_s(IntCC::Equal, ok, 0);
                emit_single_branch_handback(
                    pos,
                    fail,
                    x_ptr,
                    cur_jl,
                    op_k,
                    NO_VAL,
                    &[],
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?;
            }
            let r_i = if !is_f64 {
                if is_unsigned {
                    pos.ins().fcvt_to_uint_sat(types::I32X4, rnd)
                } else {
                    pos.ins().fcvt_to_sint_sat(types::I32X4, rnd)
                }
            } else {
                let f0 = pos.ins().extractlane(rnd, 0);
                let f1 = pos.ins().extractlane(rnd, 1);
                let i0 = if is_unsigned {
                    pos.ins().fcvt_to_uint_sat(types::I64, f0)
                } else {
                    pos.ins().fcvt_to_sint_sat(types::I64, f0)
                };
                let i1 = if is_unsigned {
                    pos.ins().fcvt_to_uint_sat(types::I64, f1)
                } else {
                    pos.ins().fcvt_to_sint_sat(types::I64, f1)
                };
                let v0 = pos.ins().scalar_to_vector(types::I64X2, i0);
                pos.ins().insertlane(v0, i1, 1)
            };
            if exact {
                *cached_fp_ok = None;
                let ne_v = pos.ins().fcmp(FloatCC::NotEqual, rnd, a);
                let ne = bitcast_v(pos, types::I8X16, ne_v);
                let active_ne = emit_mask_active(pos, ne, elem, w32, is_scalar);
                let any_ne = pos.ins().vany_true(active_ne);
                let cont_blk = pos.func.dfg.make_block();
                pos.func.layout.append_block(cont_blk);
                let set_ixc_blk = make_cold_block(pos);
                pos.ins().brif(any_ne, set_ixc_blk, &[], cont_blk, &[]);
                pos.goto_bottom(set_ixc_blk);
                emit_or_fpsr(pos, x_ptr, FPSR_IXC, trusted_mem);
                pos.ins().jump(cont_blk, &[]);
                pos.goto_bottom(cont_blk);
            }
            let r_bytes = bitcast_v(pos, types::I8X16, r_i);
            Ok(emit_mask_active(pos, r_bytes, elem, w32, is_scalar))
        }
        20 => {
            // fcvtl / fcvtl2 (S -> D)
            let src_b = if is_high_half {
                vshuffle_bytes(
                    pos,
                    a_raw,
                    a_raw,
                    [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7],
                )
            } else {
                a_raw
            };
            let src_f32 = bitcast_v(pos, types::F32X4, src_b);
            if exact {
                let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
                let fz_nz = pos.ins().band_imm_s(fpcr, FPCR_FZ as i64);
                let fz_ok = pos.ins().icmp_imm_s(IntCC::Equal, fz_nz, 0);
                let non_nan = pos.ins().fcmp(FloatCC::Equal, src_f32, src_f32);
                let lanes_ok = emit_vec_all_active_true(pos, non_nan, false, true, false);
                let ok = pos.ins().band(fz_ok, lanes_ok);
                let fail = pos.ins().icmp_imm_s(IntCC::Equal, ok, 0);
                emit_single_branch_handback(
                    pos,
                    fail,
                    x_ptr,
                    cur_jl,
                    op_k,
                    NO_VAL,
                    &[],
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?;
            }
            let r_f64 = pos.ins().fvpromote_low(src_f32);
            Ok(bitcast_v(pos, types::I8X16, r_f64))
        }
        21 => {
            // fcvtn / fcvtn2 (D -> S)
            let a_f64 = bitcast_v(pos, types::F64X2, a_raw);
            let r_f32 = pos.ins().fvdemote(a_f64);
            let r_bytes = bitcast_v(pos, types::I8X16, r_f32);
            if exact {
                let fp_ok = get_or_load_fp_fast_ixc_ok(pos, x_ptr, cached_fp_ok, trusted_mem);
                let r_rng = emit_vec_fp_in_range(pos, r_bytes, false);
                let r_zero = emit_vec_fp_is_zero(pos, r_bytes, false);
                let a_zero64_v = emit_vec_fp_is_zero(pos, a_raw, true);
                let a_zero64 = bitcast_v(pos, types::I8X16, a_zero64_v);
                let zero_v = vconst_u64x2(pos, 0, 0);
                let a_zero32_b = vshuffle_bytes(
                    pos,
                    a_zero64,
                    zero_v,
                    [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 16, 17, 18, 19],
                );
                let a_zero32 = bitcast_v(pos, types::I32X4, a_zero32_b);
                let exact_zero = pos.ins().band(r_zero, a_zero32);
                let lane_ok = pos.ins().bor(r_rng, exact_zero);
                let lanes_ok = emit_vec_all_active_true(pos, lane_ok, false, true, false);
                let ok = pos.ins().band(fp_ok, lanes_ok);
                let fail = pos.ins().icmp_imm_s(IntCC::Equal, ok, 0);
                emit_single_branch_handback(
                    pos,
                    fail,
                    x_ptr,
                    cur_jl,
                    op_k,
                    NO_VAL,
                    &[],
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?;
            }
            if is_high_half {
                let vd = b_opt.ok_or(WireError::MissingOperand {
                    inst: 0,
                    slot: "vfp_un fcvtn2 b",
                })?;
                Ok(vshuffle_bytes(
                    pos,
                    vd,
                    r_bytes,
                    [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
                ))
            } else {
                Ok(r_bytes)
            }
        }
        22..=25 => {
            // 22=fmaxv, 23=fminv, 24=fmaxnmv, 25=fminnmv (4S -> scalar lane 0)
            let a_f32 = bitcast_v(pos, types::F32X4, a_raw);
            if exact {
                let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
                let fz_nz = pos.ins().band_imm_s(fpcr, FPCR_FZ as i64);
                let fz_ok = pos.ins().icmp_imm_s(IntCC::Equal, fz_nz, 0);
                let non_nan = pos.ins().fcmp(FloatCC::Equal, a_f32, a_f32);
                let lanes_ok = pos.ins().vall_true(non_nan);
                let ok = pos.ins().band(fz_ok, lanes_ok);
                let fail = pos.ins().icmp_imm_s(IntCC::Equal, ok, 0);
                emit_single_branch_handback(
                    pos,
                    fail,
                    x_ptr,
                    cur_jl,
                    op_k,
                    NO_VAL,
                    &[],
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?;
            }
            let is_min = subop == 23 || subop == 25;
            let hi8_b = vshuffle_bytes(
                pos,
                a_raw,
                a_raw,
                [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7],
            );
            let hi8 = bitcast_v(pos, types::F32X4, hi8_b);
            let m1 = if is_min {
                pos.ins().fmin(a_f32, hi8)
            } else {
                pos.ins().fmax(a_f32, hi8)
            };
            let m1_b = bitcast_v(pos, types::I8X16, m1);
            let hi4_b = vshuffle_bytes(
                pos,
                m1_b,
                m1_b,
                [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15],
            );
            let hi4 = bitcast_v(pos, types::F32X4, hi4_b);
            let m2 = if is_min {
                pos.ins().fmin(m1, hi4)
            } else {
                pos.ins().fmax(m1, hi4)
            };
            let m2_b = bitcast_v(pos, types::I8X16, m2);
            Ok(emit_mask_active(pos, m2_b, 2, true, true))
        }
        _ => Err(WireError::UnsupportedInSlice(IrOp::VfpUn as u8)),
    }
}

/// ARMv8 FEAT_SHA256 (`SHA256H`, `SHA256H2`, `SHA256SU0`, `SHA256SU1`) lowered
/// to pure cross-platform Cranelift SSA on `I32` / `I32X4` (zero host calls).
///
/// Operand convention matches AArch64 instruction syntax (`a = Vd`, `b = Vn`, `c = Vm`):
/// - `aux = 0` (`SHA256H Qd, Qn, Vm.4S`): 4-round hash on `X = a`, `Y = b`, `W = c` -> new `X`
/// - `aux = 1` (`SHA256H2 Qd, Qn, Vm.4S`): 4-round hash on `X = b`, `Y = a`, `W = c` -> new `Y`
/// - `aux = 2` (`SHA256SU0 Vd.4S, Vn.4S`): `d + sigma0([d1, d2, d3, n0])`
/// - `aux = 3` (`SHA256SU1 Vd.4S, Vn.4S, Vm.4S`): schedule update 1
pub(crate) fn emit_vec_sha256(
    pos: &mut FuncCursor<'_>,
    a_raw: Value,
    b_raw: Value,
    c_opt: Option<Value>,
    aux: u8,
) -> Result<Value, WireError> {
    let pack_i32x4 = |pos: &mut FuncCursor<'_>, lanes: [Value; 4]| -> Value {
        let v0 = pos.ins().scalar_to_vector(types::I32X4, lanes[0]);
        let v1 = pos.ins().insertlane(v0, lanes[1], 1);
        let v2 = pos.ins().insertlane(v1, lanes[2], 2);
        let v3 = pos.ins().insertlane(v2, lanes[3], 3);
        bitcast_v(pos, types::I8X16, v3)
    };

    match aux {
        0 | 1 => {
            let part1 = aux == 0;
            let c_raw = c_opt.ok_or(WireError::MissingOperand {
                inst: 0,
                slot: "vsha256 c",
            })?;
            let x_src = bitcast_v(pos, types::I32X4, if part1 { a_raw } else { b_raw });
            let y_src = bitcast_v(pos, types::I32X4, if part1 { b_raw } else { a_raw });
            let w_src = bitcast_v(pos, types::I32X4, c_raw);

            let mut a = pos.ins().extractlane(x_src, 0);
            let mut b = pos.ins().extractlane(x_src, 1);
            let mut c = pos.ins().extractlane(x_src, 2);
            let mut d = pos.ins().extractlane(x_src, 3);
            let mut e = pos.ins().extractlane(y_src, 0);
            let mut f = pos.ins().extractlane(y_src, 1);
            let mut g = pos.ins().extractlane(y_src, 2);
            let mut h = pos.ins().extractlane(y_src, 3);

            for lane in 0..4u8 {
                let w = pos.ins().extractlane(w_src, lane);
                // Sigma1(e) = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
                let e6 = pos.ins().rotr_imm_u(e, 6);
                let e11 = pos.ins().rotr_imm_u(e, 11);
                let e25 = pos.ins().rotr_imm_u(e, 25);
                let s1_0 = pos.ins().bxor(e6, e11);
                let sig1 = pos.ins().bxor(s1_0, e25);

                // Ch(e, f, g) = ((f ^ g) & e) ^ g
                let fg = pos.ins().bxor(f, g);
                let fge = pos.ins().band(fg, e);
                let ch = pos.ins().bxor(fge, g);

                // t1 = h + Sigma1(e) + Ch(e, f, g) + w
                let t1_0 = pos.ins().iadd(h, sig1);
                let t1_1 = pos.ins().iadd(t1_0, ch);
                let t1 = pos.ins().iadd(t1_1, w);

                // Sigma0(a) = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
                let a2 = pos.ins().rotr_imm_u(a, 2);
                let a13 = pos.ins().rotr_imm_u(a, 13);
                let a22 = pos.ins().rotr_imm_u(a, 22);
                let s0_0 = pos.ins().bxor(a2, a13);
                let sig0 = pos.ins().bxor(s0_0, a22);

                // Maj(a, b, c) = (a & b) | ((a | b) & c)
                let ab_and = pos.ins().band(a, b);
                let ab_or = pos.ins().bor(a, b);
                let abc = pos.ins().band(ab_or, c);
                let maj = pos.ins().bor(ab_and, abc);

                // t2 = Sigma0(a) + Maj(a, b, c)
                let t2 = pos.ins().iadd(sig0, maj);
                let ne = pos.ins().iadd(d, t1);
                let na = pos.ins().iadd(t1, t2);

                d = c;
                c = b;
                b = a;
                a = na;
                h = g;
                g = f;
                f = e;
                e = ne;
            }

            let out = if part1 { [a, b, c, d] } else { [e, f, g, h] };
            Ok(pack_i32x4(pos, out))
        }
        2 => {
            // SHA256SU0: T = [d1, d2, d3, n0]; res = d + (rotr(T, 7) ^ rotr(T, 18) ^ (T >> 3))
            let t_bytes = vshuffle_bytes(
                pos,
                a_raw,
                b_raw,
                [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            );
            let t = bitcast_v(pos, types::I32X4, t_bytes);
            let d = bitcast_v(pos, types::I32X4, a_raw);

            let c7 = pos.ins().iconst(types::I32, 7);
            let c25 = pos.ins().iconst(types::I32, 25);
            let c18 = pos.ins().iconst(types::I32, 18);
            let c14 = pos.ins().iconst(types::I32, 14);
            let c3 = pos.ins().iconst(types::I32, 3);

            let r7_lo = pos.ins().ushr(t, c7);
            let r7_hi = pos.ins().ishl(t, c25);
            let r7 = pos.ins().bor(r7_lo, r7_hi);

            let r18_lo = pos.ins().ushr(t, c18);
            let r18_hi = pos.ins().ishl(t, c14);
            let r18 = pos.ins().bor(r18_lo, r18_hi);

            let s3 = pos.ins().ushr(t, c3);
            let x0 = pos.ins().bxor(r7, r18);
            let sig0 = pos.ins().bxor(x0, s3);
            let res = pos.ins().iadd(d, sig0);
            Ok(bitcast_v(pos, types::I8X16, res))
        }
        3 => {
            // SHA256SU1:
            //   sigma1(x) = rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)
            //   r0 = sigma1(m2) + d0 + n1
            //   r1 = sigma1(m3) + d1 + n2
            //   r2 = sigma1(r0) + d2 + n3
            //   r3 = sigma1(r1) + d3 + m0
            let c_raw = c_opt.ok_or(WireError::MissingOperand {
                inst: 0,
                slot: "vsha256 c",
            })?;
            let d_v = bitcast_v(pos, types::I32X4, a_raw);
            let n_v = bitcast_v(pos, types::I32X4, b_raw);
            let m_v = bitcast_v(pos, types::I32X4, c_raw);

            let d0 = pos.ins().extractlane(d_v, 0);
            let d1 = pos.ins().extractlane(d_v, 1);
            let d2 = pos.ins().extractlane(d_v, 2);
            let d3 = pos.ins().extractlane(d_v, 3);
            let n1 = pos.ins().extractlane(n_v, 1);
            let n2 = pos.ins().extractlane(n_v, 2);
            let n3 = pos.ins().extractlane(n_v, 3);
            let m0 = pos.ins().extractlane(m_v, 0);
            let m2 = pos.ins().extractlane(m_v, 2);
            let m3 = pos.ins().extractlane(m_v, 3);

            let emit_sigma1 = |pos: &mut FuncCursor<'_>, x: Value| -> Value {
                let r17 = pos.ins().rotr_imm_u(x, 17);
                let r19 = pos.ins().rotr_imm_u(x, 19);
                let s10 = pos.ins().ushr_imm_u(x, 10);
                let t = pos.ins().bxor(r17, r19);
                pos.ins().bxor(t, s10)
            };

            let s0 = emit_sigma1(pos, m2);
            let r0_0 = pos.ins().iadd(s0, d0);
            let r0 = pos.ins().iadd(r0_0, n1);

            let s1 = emit_sigma1(pos, m3);
            let r1_0 = pos.ins().iadd(s1, d1);
            let r1 = pos.ins().iadd(r1_0, n2);

            let s2 = emit_sigma1(pos, r0);
            let r2_0 = pos.ins().iadd(s2, d2);
            let r2 = pos.ins().iadd(r2_0, n3);

            let s3 = emit_sigma1(pos, r1);
            let r3_0 = pos.ins().iadd(s3, d3);
            let r3 = pos.ins().iadd(r3_0, m0);

            Ok(pack_i32x4(pos, [r0, r1, r2, r3]))
        }
        _ => Err(WireError::UnsupportedInSlice(IrOp::Vsha256 as u8)),
    }
}

