// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! ARMv8 bit-exact scalar FP32/FP64 lowering (`FLAG_FP_EXACT`): NaN canonicalization,
//! FTZ, FMA, conversions, and comparisons with cold handback.

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value, types};

use crate::abi::{
    FPCR_FAST_AND_IXC_MASK, FPCR_FAST_MASK, FPCR_FZ, FPCR_RMODE_MASK, FPSR_IOC,
    FPSR_IOC_IXC_HI64, FPSR_IXC, FPSR_IXC_HI64, SLOT_FPCR_OFF, SLOT_FPSR_OFF,
};
use crate::exit::{SharedHandback, emit_single_branch_handback};
use crate::plan::{PromotedState, SmallBlockArgs};
use crate::wire::{NO_VAL, WireError};

// ============================================================================
// ARMv8 Bit-Exact FP Guards (`FLAG_FP_EXACT`)
// ============================================================================

#[inline]
pub(crate) fn emit_fp_bits(pos: &mut FuncCursor<'_>, x: Value, is_f32: bool) -> Value {
    let ty = if is_f32 { types::I32 } else { types::I64 };
    pos.ins().bitcast(ty, MemFlagsData::new(), x)
}

#[inline]
pub(crate) fn emit_fp_zero(pos: &mut FuncCursor<'_>, is_f32: bool) -> Value {
    if is_f32 {
        pos.ins().f32const(0.0f32)
    } else {
        pos.ins().f64const(0.0f64)
    }
}

#[inline]
pub(crate) fn emit_fp_exp_in_range(
    pos: &mut FuncCursor<'_>,
    bits: Value,
    is_f32: bool,
    min_exp: u32,
    span_exp: u32,
) -> Value {
    let shl1 = pos.ins().ishl_imm_u(bits, 1);
    if is_f32 {
        let lo = pos.ins().iconst(types::I32, ((min_exp << 24) as i32) as i64);
        let hi = pos.ins().iconst(types::I32, ((span_exp << 24) as i32) as i64);
        let diff = pos.ins().isub(shl1, lo);
        pos.ins().icmp(IntCC::UnsignedLessThan, diff, hi)
    } else {
        let lo = pos.ins().iconst(types::I64, ((min_exp as u64) << 53) as i64);
        let hi = pos.ins().iconst(types::I64, ((span_exp as u64) << 53) as i64);
        let diff = pos.ins().isub(shl1, lo);
        pos.ins().icmp(IntCC::UnsignedLessThan, diff, hi)
    }
}

#[inline]
pub(crate) fn emit_fp_in_range(pos: &mut FuncCursor<'_>, bits: Value, is_f32: bool) -> Value {
    if is_f32 {
        emit_fp_exp_in_range(pos, bits, true, 2, 0xff - 3)
    } else {
        emit_fp_exp_in_range(pos, bits, false, 2, 0x7ff - 3)
    }
}

#[inline]
pub(crate) fn emit_fp_in_mul_exact_range(pos: &mut FuncCursor<'_>, bits: Value, is_f32: bool) -> Value {
    if is_f32 {
        emit_fp_exp_in_range(pos, bits, true, 25, 255 - 25)
    } else {
        emit_fp_exp_in_range(pos, bits, false, 54, 2047 - 54)
    }
}

#[inline]
pub(crate) fn emit_fp_in_sqrt_exact_range(pos: &mut FuncCursor<'_>, bits: Value, is_f32: bool) -> Value {
    if is_f32 {
        emit_fp_exp_in_range(pos, bits, true, 27, 254 - 27)
    } else {
        emit_fp_exp_in_range(pos, bits, false, 56, 2046 - 56)
    }
}

#[inline]
pub(crate) fn emit_fp_is_zero(pos: &mut FuncCursor<'_>, bits: Value) -> Value {
    let shl1 = pos.ins().ishl_imm_u(bits, 1);
    pos.ins().icmp_imm_s(IntCC::Equal, shl1, 0)
}

#[inline]
pub(crate) fn emit_fp_fine_product(
    pos: &mut FuncCursor<'_>,
    a_bits: Value,
    b_bits: Value,
    is_f32: bool,
) -> Value {
    let (sh, mask, min_sum) = if is_f32 {
        (23, 0xffi64, 151i64)
    } else {
        (52, 0x7ffi64, 1076i64)
    };
    let ea_raw = pos.ins().ushr_imm_u(a_bits, sh);
    let ea = pos.ins().band_imm_s(ea_raw, mask);
    let eb_raw = pos.ins().ushr_imm_u(b_bits, sh);
    let eb = pos.ins().band_imm_s(eb_raw, mask);
    let sum = pos.ins().iadd(ea, eb);
    pos.ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, sum, min_sum)
}

#[inline]
pub(crate) fn emit_fp_is_snan(pos: &mut FuncCursor<'_>, x: Value, is_f32: bool) -> Value {
    let is_nan = pos.ins().fcmp(FloatCC::Unordered, x, x);
    let bits = emit_fp_bits(pos, x, is_f32);
    let sh = if is_f32 { 9 } else { 12 };
    let shifted = pos.ins().ishl_imm_u(bits, sh);
    let quiet_clear = pos
        .ins()
        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, shifted, 0);
    pos.ins().band(is_nan, quiet_clear)
}

#[inline]
pub(crate) fn emit_or_fpsr(
    pos: &mut FuncCursor<'_>,
    x_ptr: Value,
    bit: u32,
    trusted_mem: MemFlagsData,
) {
    let fpsr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPSR_OFF);
    let updated = pos.ins().bor_imm_s(fpsr, bit as i64);
    pos.ins().store(trusted_mem, updated, x_ptr, SLOT_FPSR_OFF);
}

#[inline]
pub(crate) fn make_cold_block(pos: &mut FuncCursor<'_>) -> cranelift_codegen::ir::Block {
    let blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(blk);
    pos.func.layout.set_cold(blk);
    blk
}

#[inline]
pub(crate) fn prepare_fp_handback(
    pos: &mut FuncCursor<'_>,
    cur_jl: Value,
    op_k: i64,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
) -> (cranelift_codegen::ir::Block, SmallBlockArgs) {
    let op_k_val = pos.ins().iconst(types::I64, op_k);
    let hb = SharedHandback::get_or_create(shared_hb, pos.func, promoted.plan);
    let hb_blk = hb.blk;
    let hb_args = hb.build_args(op_k_val, cur_jl, promoted);
    (hb_blk, hb_args)
}

#[inline]
pub(crate) fn get_or_load_fp_fast_ixc_ok(
    pos: &mut FuncCursor<'_>,
    x_ptr: Value,
    cached_fp_ok: &mut Option<Value>,
    trusted_mem: MemFlagsData,
) -> Value {
    if let Some(v) = *cached_fp_ok {
        return v;
    }
    let fpcr_fpsr = pos.ins().load(types::I64, trusted_mem, x_ptr, SLOT_FPCR_OFF);
    let masked = pos.ins().band_imm_s(fpcr_fpsr, FPCR_FAST_AND_IXC_MASK);
    let fp_ok = pos.ins().icmp_imm_s(IntCC::Equal, masked, FPSR_IXC_HI64);
    *cached_fp_ok = Some(fp_ok);
    fp_ok
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp_exact_add_sub(
    pos: &mut FuncCursor<'_>,
    a: Value,
    b: Value,
    is_f32: bool,
    is_sub: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    cached_fp_ok: &mut Option<Value>,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Value {
    let r = if is_sub {
        pos.ins().fsub(a, b)
    } else {
        pos.ins().fadd(a, b)
    };
    let r_bits = emit_fp_bits(pos, r, is_f32);
    let fp_ok = get_or_load_fp_fast_ixc_ok(pos, x_ptr, cached_fp_ok, trusted_mem);
    let r_in_range = emit_fp_in_range(pos, r_bits, is_f32);
    let hot_ok = pos.ins().band(fp_ok, r_in_range);

    let cont_blk = pos.func.dfg.make_block();
    let out_fp_ok = pos.func.dfg.append_block_param(cont_blk, types::I8);
    pos.func.layout.append_block(cont_blk);
    let cold_blk = make_cold_block(pos);
    pos.ins()
        .brif(hot_ok, cont_blk, &[fp_ok.into()], cold_blk, &[]);

    pos.goto_bottom(cold_blk);
    let (hb_blk, hb_args) = prepare_fp_handback(pos, cur_jl, op_k, promoted, shared_hb);
    let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
    let fpcr_bad = pos.ins().band_imm_s(fpcr, FPCR_FAST_MASK as i64);
    let check_zero_blk = make_cold_block(pos);
    pos.ins()
        .brif(fpcr_bad, hb_blk, &hb_args, check_zero_blk, &[]);

    pos.goto_bottom(check_zero_blk);
    let r_zero = emit_fp_is_zero(pos, r_bits);
    let check_range_blk = make_cold_block(pos);
    pos.ins()
        .brif(r_zero, cont_blk, &[fp_ok.into()], check_range_blk, &[]);

    pos.goto_bottom(check_range_blk);
    let check_exact_blk = make_cold_block(pos);
    pos.ins()
        .brif(r_in_range, check_exact_blk, &[], hb_blk, &hb_args);

    pos.goto_bottom(check_exact_blk);
    let exact = if is_sub {
        let s1 = pos.ins().fadd(r, b);
        let eq1 = pos.ins().fcmp(FloatCC::Equal, s1, a);
        let d2 = pos.ins().fsub(a, r);
        let eq2 = pos.ins().fcmp(FloatCC::Equal, d2, b);
        pos.ins().band(eq1, eq2)
    } else {
        let d1 = pos.ins().fsub(r, a);
        let eq1 = pos.ins().fcmp(FloatCC::Equal, d1, b);
        let d2 = pos.ins().fsub(r, b);
        let eq2 = pos.ins().fcmp(FloatCC::Equal, d2, a);
        pos.ins().band(eq1, eq2)
    };
    let set_ixc_blk = make_cold_block(pos);
    pos.ins()
        .brif(exact, cont_blk, &[fp_ok.into()], set_ixc_blk, &[]);

    pos.goto_bottom(set_ixc_blk);
    emit_or_fpsr(pos, x_ptr, FPSR_IXC, trusted_mem);
    let one_i8 = pos.ins().iconst(types::I8, 1);
    pos.ins().jump(cont_blk, &[one_i8.into()]);

    pos.goto_bottom(cont_blk);
    *cached_fp_ok = Some(out_fp_ok);
    r
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp_exact_mul(
    pos: &mut FuncCursor<'_>,
    a: Value,
    b: Value,
    is_f32: bool,
    has_fma: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    cached_fp_ok: &mut Option<Value>,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Value {
    let r = pos.ins().fmul(a, b);
    let r_bits = emit_fp_bits(pos, r, is_f32);
    let fp_ok = get_or_load_fp_fast_ixc_ok(pos, x_ptr, cached_fp_ok, trusted_mem);
    let r_in_range = emit_fp_in_range(pos, r_bits, is_f32);
    let hot_ok = pos.ins().band(fp_ok, r_in_range);

    let cont_blk = pos.func.dfg.make_block();
    let out_fp_ok = pos.func.dfg.append_block_param(cont_blk, types::I8);
    pos.func.layout.append_block(cont_blk);
    let cold_blk = make_cold_block(pos);
    pos.ins()
        .brif(hot_ok, cont_blk, &[fp_ok.into()], cold_blk, &[]);

    pos.goto_bottom(cold_blk);
    let (hb_blk, hb_args) = prepare_fp_handback(pos, cur_jl, op_k, promoted, shared_hb);
    let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
    let fpcr_bad = pos.ins().band_imm_s(fpcr, FPCR_FAST_MASK as i64);
    let check_zero_blk = make_cold_block(pos);
    pos.ins()
        .brif(fpcr_bad, hb_blk, &hb_args, check_zero_blk, &[]);

    pos.goto_bottom(check_zero_blk);
    let r_zero = emit_fp_is_zero(pos, r_bits);
    let zero_chk_blk = make_cold_block(pos);
    let check_mul_blk = make_cold_block(pos);
    pos.ins().brif(r_zero, zero_chk_blk, &[], check_mul_blk, &[]);

    pos.goto_bottom(zero_chk_blk);
    let a_bits = emit_fp_bits(pos, a, is_f32);
    let b_bits = emit_fp_bits(pos, b, is_f32);
    let a_zero = emit_fp_is_zero(pos, a_bits);
    let b_zero = emit_fp_is_zero(pos, b_bits);
    let ab_zero = pos.ins().bor(a_zero, b_zero);
    pos.ins()
        .brif(ab_zero, cont_blk, &[fp_ok.into()], hb_blk, &hb_args);

    pos.goto_bottom(check_mul_blk);
    if has_fma {
        let mul_rng = emit_fp_in_mul_exact_range(pos, r_bits, is_f32);
        let fma_chk_blk = make_cold_block(pos);
        pos.ins()
            .brif(mul_rng, fma_chk_blk, &[], hb_blk, &hb_args);

        pos.goto_bottom(fma_chk_blk);
        let neg_r = pos.ins().fneg(r);
        let err = pos.ins().fma(a, b, neg_r);
        let zero = emit_fp_zero(pos, is_f32);
        let exact = pos.ins().fcmp(FloatCC::Equal, err, zero);
        let set_ixc_blk = make_cold_block(pos);
        pos.ins()
            .brif(exact, cont_blk, &[fp_ok.into()], set_ixc_blk, &[]);

        pos.goto_bottom(set_ixc_blk);
        emit_or_fpsr(pos, x_ptr, FPSR_IXC, trusted_mem);
        let one_i8 = pos.ins().iconst(types::I8, 1);
        pos.ins().jump(cont_blk, &[one_i8.into()]);
    } else {
        pos.ins().jump(hb_blk, &hb_args);
    }

    pos.goto_bottom(cont_blk);
    *cached_fp_ok = Some(out_fp_ok);
    r
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp_exact_div(
    pos: &mut FuncCursor<'_>,
    a: Value,
    b: Value,
    is_f32: bool,
    has_fma: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    cached_fp_ok: &mut Option<Value>,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Value {
    let r = pos.ins().fdiv(a, b);
    let r_bits = emit_fp_bits(pos, r, is_f32);
    let fp_ok = get_or_load_fp_fast_ixc_ok(pos, x_ptr, cached_fp_ok, trusted_mem);
    let r_in_range = emit_fp_in_range(pos, r_bits, is_f32);
    let hot_ok = pos.ins().band(fp_ok, r_in_range);

    let cont_blk = pos.func.dfg.make_block();
    let out_fp_ok = pos.func.dfg.append_block_param(cont_blk, types::I8);
    pos.func.layout.append_block(cont_blk);
    let cold_blk = make_cold_block(pos);
    pos.ins()
        .brif(hot_ok, cont_blk, &[fp_ok.into()], cold_blk, &[]);

    pos.goto_bottom(cold_blk);
    let (hb_blk, hb_args) = prepare_fp_handback(pos, cur_jl, op_k, promoted, shared_hb);
    let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
    let fpcr_bad = pos.ins().band_imm_s(fpcr, FPCR_FAST_MASK as i64);
    let check_zero_blk = make_cold_block(pos);
    pos.ins()
        .brif(fpcr_bad, hb_blk, &hb_args, check_zero_blk, &[]);

    pos.goto_bottom(check_zero_blk);
    let r_zero = emit_fp_is_zero(pos, r_bits);
    let zero_chk_blk = make_cold_block(pos);
    let check_div_blk = make_cold_block(pos);
    pos.ins().brif(r_zero, zero_chk_blk, &[], check_div_blk, &[]);

    pos.goto_bottom(zero_chk_blk);
    let a_bits_z = emit_fp_bits(pos, a, is_f32);
    let a_zero = emit_fp_is_zero(pos, a_bits_z);
    pos.ins()
        .brif(a_zero, cont_blk, &[fp_ok.into()], hb_blk, &hb_args);

    pos.goto_bottom(check_div_blk);
    if has_fma {
        let a_bits = emit_fp_bits(pos, a, is_f32);
        let a_rng = emit_fp_in_mul_exact_range(pos, a_bits, is_f32);
        let div_rng = pos.ins().band(r_in_range, a_rng);
        let fma_chk_blk = make_cold_block(pos);
        pos.ins()
            .brif(div_rng, fma_chk_blk, &[], hb_blk, &hb_args);

        pos.goto_bottom(fma_chk_blk);
        let neg_a = pos.ins().fneg(a);
        let err = pos.ins().fma(r, b, neg_a);
        let zero = emit_fp_zero(pos, is_f32);
        let exact = pos.ins().fcmp(FloatCC::Equal, err, zero);
        let set_ixc_blk = make_cold_block(pos);
        pos.ins()
            .brif(exact, cont_blk, &[fp_ok.into()], set_ixc_blk, &[]);

        pos.goto_bottom(set_ixc_blk);
        emit_or_fpsr(pos, x_ptr, FPSR_IXC, trusted_mem);
        let one_i8 = pos.ins().iconst(types::I8, 1);
        pos.ins().jump(cont_blk, &[one_i8.into()]);
    } else {
        pos.ins().jump(hb_blk, &hb_args);
    }

    pos.goto_bottom(cont_blk);
    *cached_fp_ok = Some(out_fp_ok);
    r
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp_exact_sqrt(
    pos: &mut FuncCursor<'_>,
    a: Value,
    is_f32: bool,
    has_fma: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    cached_fp_ok: &mut Option<Value>,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Value {
    let r = pos.ins().sqrt(a);
    let r_bits = emit_fp_bits(pos, r, is_f32);
    let fp_ok = get_or_load_fp_fast_ixc_ok(pos, x_ptr, cached_fp_ok, trusted_mem);
    let r_in_range = emit_fp_in_range(pos, r_bits, is_f32);
    let hot_ok = pos.ins().band(fp_ok, r_in_range);

    let cont_blk = pos.func.dfg.make_block();
    let out_fp_ok = pos.func.dfg.append_block_param(cont_blk, types::I8);
    pos.func.layout.append_block(cont_blk);
    let cold_blk = make_cold_block(pos);
    pos.ins()
        .brif(hot_ok, cont_blk, &[fp_ok.into()], cold_blk, &[]);

    pos.goto_bottom(cold_blk);
    let (hb_blk, hb_args) = prepare_fp_handback(pos, cur_jl, op_k, promoted, shared_hb);
    let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
    let fpcr_bad = pos.ins().band_imm_s(fpcr, FPCR_FAST_MASK as i64);
    let check_zero_blk = make_cold_block(pos);
    pos.ins()
        .brif(fpcr_bad, hb_blk, &hb_args, check_zero_blk, &[]);

    pos.goto_bottom(check_zero_blk);
    let r_zero = emit_fp_is_zero(pos, r_bits);
    let zero_chk_blk = make_cold_block(pos);
    let check_sqrt_blk = make_cold_block(pos);
    pos.ins()
        .brif(r_zero, zero_chk_blk, &[], check_sqrt_blk, &[]);

    pos.goto_bottom(zero_chk_blk);
    let a_bits_z = emit_fp_bits(pos, a, is_f32);
    let a_zero = emit_fp_is_zero(pos, a_bits_z);
    pos.ins()
        .brif(a_zero, cont_blk, &[fp_ok.into()], hb_blk, &hb_args);

    pos.goto_bottom(check_sqrt_blk);
    if has_fma {
        let a_bits = emit_fp_bits(pos, a, is_f32);
        let a_rng = emit_fp_in_sqrt_exact_range(pos, a_bits, is_f32);
        let sqrt_rng = pos.ins().band(r_in_range, a_rng);
        let fma_chk_blk = make_cold_block(pos);
        pos.ins()
            .brif(sqrt_rng, fma_chk_blk, &[], hb_blk, &hb_args);

        pos.goto_bottom(fma_chk_blk);
        let neg_a = pos.ins().fneg(a);
        let err = pos.ins().fma(r, r, neg_a);
        let zero = emit_fp_zero(pos, is_f32);
        let exact = pos.ins().fcmp(FloatCC::Equal, err, zero);
        let set_ixc_blk = make_cold_block(pos);
        pos.ins()
            .brif(exact, cont_blk, &[fp_ok.into()], set_ixc_blk, &[]);

        pos.goto_bottom(set_ixc_blk);
        emit_or_fpsr(pos, x_ptr, FPSR_IXC, trusted_mem);
        let one_i8 = pos.ins().iconst(types::I8, 1);
        pos.ins().jump(cont_blk, &[one_i8.into()]);
    } else {
        pos.ins().jump(hb_blk, &hb_args);
    }

    pos.goto_bottom(cont_blk);
    *cached_fp_ok = Some(out_fp_ok);
    r
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp_exact_fma(
    pos: &mut FuncCursor<'_>,
    a: Value,
    b: Value,
    c: Value,
    is_f32: bool,
    has_fma: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    cached_fp_ok: &mut Option<Value>,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Option<Value> {
    if !has_fma {
        let (hb_blk, hb_args) = prepare_fp_handback(pos, cur_jl, op_k, promoted, shared_hb);
        pos.ins().jump(hb_blk, &hb_args);
        return None;
    }

    let r = pos.ins().fma(a, b, c);
    let r_bits = emit_fp_bits(pos, r, is_f32);
    let fp_ok = get_or_load_fp_fast_ixc_ok(pos, x_ptr, cached_fp_ok, trusted_mem);
    let r_in_range = emit_fp_in_range(pos, r_bits, is_f32);
    let hot_ok = pos.ins().band(fp_ok, r_in_range);

    let cont_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(cont_blk);
    let cold_blk = make_cold_block(pos);
    pos.ins().brif(hot_ok, cont_blk, &[], cold_blk, &[]);

    pos.goto_bottom(cold_blk);
    let (hb_blk, hb_args) = prepare_fp_handback(pos, cur_jl, op_k, promoted, shared_hb);
    let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
    let fpcr_bad = pos.ins().band_imm_s(fpcr, FPCR_FAST_MASK as i64);
    let check_zero_blk = make_cold_block(pos);
    pos.ins()
        .brif(fpcr_bad, hb_blk, &hb_args, check_zero_blk, &[]);

    pos.goto_bottom(check_zero_blk);
    let r_zero = emit_fp_is_zero(pos, r_bits);
    let zero_chk_blk = make_cold_block(pos);
    let check_range_blk = make_cold_block(pos);
    pos.ins()
        .brif(r_zero, zero_chk_blk, &[], check_range_blk, &[]);

    pos.goto_bottom(zero_chk_blk);
    let a_bits_z = emit_fp_bits(pos, a, is_f32);
    let b_bits_z = emit_fp_bits(pos, b, is_f32);
    let c_bits_z = emit_fp_bits(pos, c, is_f32);
    let a_zero_z = emit_fp_is_zero(pos, a_bits_z);
    let b_zero_z = emit_fp_is_zero(pos, b_bits_z);
    let c_zero_z = emit_fp_is_zero(pos, c_bits_z);
    let ab_zero_z = pos.ins().bor(a_zero_z, b_zero_z);
    let all_zero = pos.ins().band(c_zero_z, ab_zero_z);
    let fine = emit_fp_fine_product(pos, a_bits_z, b_bits_z, is_f32);
    let zero_ok = pos.ins().bor(all_zero, fine);
    pos.ins().brif(zero_ok, cont_blk, &[], hb_blk, &hb_args);

    pos.goto_bottom(check_range_blk);
    let exact_blk = make_cold_block(pos);
    pos.ins()
        .brif(r_in_range, exact_blk, &[], hb_blk, &hb_args);

    pos.goto_bottom(exact_blk);
    let p = pos.ins().fmul(a, b);
    let p_bits = emit_fp_bits(pos, p, is_f32);
    let p_zero = emit_fp_is_zero(pos, p_bits);
    let p_zero_blk = make_cold_block(pos);
    let p_nz_blk = make_cold_block(pos);
    let p_err_blk = make_cold_block(pos);
    let sum_exact_blk = make_cold_block(pos);
    pos.ins().brif(p_zero, p_zero_blk, &[], p_nz_blk, &[]);

    pos.goto_bottom(p_zero_blk);
    let a_bits_p = emit_fp_bits(pos, a, is_f32);
    let b_bits_p = emit_fp_bits(pos, b, is_f32);
    let a_zero_p = emit_fp_is_zero(pos, a_bits_p);
    let b_zero_p = emit_fp_is_zero(pos, b_bits_p);
    let ab_zero_p = pos.ins().bor(a_zero_p, b_zero_p);
    pos.ins()
        .brif(ab_zero_p, sum_exact_blk, &[], hb_blk, &hb_args);

    pos.goto_bottom(p_nz_blk);
    let p_mul_rng = emit_fp_in_mul_exact_range(pos, p_bits, is_f32);
    pos.ins()
        .brif(p_mul_rng, p_err_blk, &[], hb_blk, &hb_args);

    pos.goto_bottom(p_err_blk);
    let neg_p = pos.ins().fneg(p);
    let err = pos.ins().fma(a, b, neg_p);
    let zero = emit_fp_zero(pos, is_f32);
    let mul_exact = pos.ins().fcmp(FloatCC::Equal, err, zero);
    pos.ins()
        .brif(mul_exact, sum_exact_blk, &[], hb_blk, &hb_args);

    pos.goto_bottom(sum_exact_blk);
    let d1 = pos.ins().fsub(r, p);
    let eq1 = pos.ins().fcmp(FloatCC::Equal, d1, c);
    let d2 = pos.ins().fsub(r, c);
    let eq2 = pos.ins().fcmp(FloatCC::Equal, d2, p);
    let sum_exact = pos.ins().band(eq1, eq2);
    pos.ins().brif(sum_exact, cont_blk, &[], hb_blk, &hb_args);

    pos.goto_bottom(cont_blk);
    Some(r)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp_exact_fcvt(
    pos: &mut FuncCursor<'_>,
    a: Value,
    to_f32: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    cached_fp_ok: &mut Option<Value>,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    if !to_f32 {
        // f32 -> f64: exact iff FPCR.FZ == 0 && a == a (not NaN)
        let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
        let fz_nz = pos.ins().band_imm_s(fpcr, FPCR_FZ as i64);
        let fz_ok = pos.ins().icmp_imm_s(IntCC::Equal, fz_nz, 0);
        let not_nan = pos.ins().fcmp(FloatCC::Equal, a, a);
        let ok = pos.ins().band(fz_ok, not_nan);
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
        return Ok(pos.ins().fpromote(types::F64, a));
    }

    // f64 -> f32
    let r = pos.ins().fdemote(types::F32, a);
    let r_bits = emit_fp_bits(pos, r, true);
    let fp_ok = get_or_load_fp_fast_ixc_ok(pos, x_ptr, cached_fp_ok, trusted_mem);
    let r_in_range = emit_fp_in_range(pos, r_bits, true);
    let hot_ok = pos.ins().band(fp_ok, r_in_range);

    let cont_blk = pos.func.dfg.make_block();
    let out_fp_ok = pos.func.dfg.append_block_param(cont_blk, types::I8);
    pos.func.layout.append_block(cont_blk);
    let cold_blk = make_cold_block(pos);
    pos.ins()
        .brif(hot_ok, cont_blk, &[fp_ok.into()], cold_blk, &[]);

    pos.goto_bottom(cold_blk);
    let (hb_blk, hb_args) = prepare_fp_handback(pos, cur_jl, op_k, promoted, shared_hb);
    let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
    let fpcr_bad = pos.ins().band_imm_s(fpcr, FPCR_FAST_MASK as i64);
    let check_cold_ok_blk = make_cold_block(pos);
    pos.ins()
        .brif(fpcr_bad, hb_blk, &hb_args, check_cold_ok_blk, &[]);

    pos.goto_bottom(check_cold_ok_blk);
    let a_bits = emit_fp_bits(pos, a, false);
    let a_zero = emit_fp_is_zero(pos, a_bits);
    let cold_ok = pos.ins().bor(r_in_range, a_zero);
    let check_ixc_blk = make_cold_block(pos);
    pos.ins()
        .brif(cold_ok, check_ixc_blk, &[], hb_blk, &hb_args);

    pos.goto_bottom(check_ixc_blk);
    let back = pos.ins().fpromote(types::F64, r);
    let inexact = pos.ins().fcmp(FloatCC::NotEqual, back, a);
    let set_ixc_blk = make_cold_block(pos);
    pos.ins()
        .brif(inexact, set_ixc_blk, &[], cont_blk, &[fp_ok.into()]);

    pos.goto_bottom(set_ixc_blk);
    emit_or_fpsr(pos, x_ptr, FPSR_IXC, trusted_mem);
    let one_i8 = pos.ins().iconst(types::I8, 1);
    pos.ins().jump(cont_blk, &[one_i8.into()]);

    pos.goto_bottom(cont_blk);
    *cached_fp_ok = Some(out_fp_ok);
    Ok(r)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp_exact_fcvt_from_int(
    pos: &mut FuncCursor<'_>,
    raw_a: Value,
    is_f32: bool,
    is_w32_src: bool,
    is_signed: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    let fpcr_fpsr = pos.ins().load(types::I64, trusted_mem, x_ptr, SLOT_FPCR_OFF);
    let rmode_nz = pos.ins().band_imm_s(fpcr_fpsr, FPCR_RMODE_MASK as i64);
    emit_single_branch_handback(
        pos,
        rmode_nz,
        x_ptr,
        cur_jl,
        op_k,
        NO_VAL,
        &[],
        promoted,
        shared_hb,
        trusted_mem,
    )?;

    let src = if is_w32_src {
        pos.ins().ireduce(types::I32, raw_a)
    } else {
        raw_a
    };
    let dst_ty = if is_f32 { types::F32 } else { types::F64 };
    let r = if is_signed {
        pos.ins().fcvt_from_sint(dst_ty, src)
    } else {
        pos.ins().fcvt_from_uint(dst_ty, src)
    };

    let ixc_set = pos.ins().band_imm_s(fpcr_fpsr, FPSR_IXC_HI64);
    let cont_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(cont_blk);
    let check_ixc_blk = make_cold_block(pos);
    pos.ins().brif(ixc_set, cont_blk, &[], check_ixc_blk, &[]);

    pos.goto_bottom(check_ixc_blk);
    let src64 = if is_w32_src {
        if is_signed {
            pos.ins().sextend(types::I64, src)
        } else {
            pos.ins().uextend(types::I64, src)
        }
    } else {
        raw_a
    };
    let mag = if is_signed {
        let is_neg = pos.ins().icmp_imm_s(IntCC::SignedLessThan, src64, 0);
        let neg = pos.ins().ineg(src64);
        pos.ins().select(is_neg, neg, src64)
    } else {
        src64
    };
    // For mag == 0: clz(0) + ctz(0) = 128, which is NOT <u (64 - prec).
    // For mag != 0: (64 - clz(mag) - ctz(mag)) > prec  <==>  clz(mag) + ctz(mag) <u (64 - prec).
    let lz = pos.ins().clz(mag);
    let tz = pos.ins().ctz(mag);
    let sum_z = pos.ins().iadd(lz, tz);
    let max_exact_z: i64 = if is_f32 { 64 - 24 } else { 64 - 53 };
    let inexact = pos
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThan, sum_z, max_exact_z);
    let set_ixc_blk = make_cold_block(pos);
    pos.ins().brif(inexact, set_ixc_blk, &[], cont_blk, &[]);

    pos.goto_bottom(set_ixc_blk);
    emit_or_fpsr(pos, x_ptr, FPSR_IXC, trusted_mem);
    pos.ins().jump(cont_blk, &[]);

    pos.goto_bottom(cont_blk);
    Ok(r)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp_exact_fcvt_to_int(
    pos: &mut FuncCursor<'_>,
    a: Value,
    is_f32: bool,
    is_w32_dst: bool,
    is_signed: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    let fpcr_fpsr = pos.ins().load(types::I64, trusted_mem, x_ptr, SLOT_FPCR_OFF);
    let fz_nz = pos.ins().band_imm_s(fpcr_fpsr, FPCR_FZ as i64);
    emit_single_branch_handback(
        pos,
        fz_nz,
        x_ptr,
        cur_jl,
        op_k,
        NO_VAL,
        &[],
        promoted,
        shared_hb,
        trusted_mem,
    )?;

    let res = if is_w32_dst {
        let v32 = if is_signed {
            pos.ins().fcvt_to_sint_sat(types::I32, a)
        } else {
            pos.ins().fcvt_to_uint_sat(types::I32, a)
        };
        pos.ins().uextend(types::I64, v32)
    } else if is_signed {
        pos.ins().fcvt_to_sint_sat(types::I64, a)
    } else {
        pos.ins().fcvt_to_uint_sat(types::I64, a)
    };

    let masked = pos.ins().band_imm_s(fpcr_fpsr, FPSR_IOC_IXC_HI64);
    let both_set = pos
        .ins()
        .icmp_imm_s(IntCC::Equal, masked, FPSR_IOC_IXC_HI64);
    let cont_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(cont_blk);
    let check_flags_blk = make_cold_block(pos);
    pos.ins()
        .brif(both_set, cont_blk, &[], check_flags_blk, &[]);

    pos.goto_bottom(check_flags_blk);
    let (lo_ok, hi_ok) = if !is_f32 {
        match (is_signed, is_w32_dst) {
            (false, false) => {
                // f64 -> u64
                let lo = pos.ins().f64const(-1.0f64);
                let hi = pos.ins().f64const(f64::from_bits(0x43f0_0000_0000_0000));
                (
                    pos.ins().fcmp(FloatCC::GreaterThan, a, lo),
                    pos.ins().fcmp(FloatCC::LessThan, a, hi),
                )
            }
            (false, true) => {
                // f64 -> u32
                let lo = pos.ins().f64const(-1.0f64);
                let hi = pos.ins().f64const(f64::from_bits(0x41f0_0000_0000_0000));
                (
                    pos.ins().fcmp(FloatCC::GreaterThan, a, lo),
                    pos.ins().fcmp(FloatCC::LessThan, a, hi),
                )
            }
            (true, false) => {
                // f64 -> i64
                let lo = pos.ins().f64const(f64::from_bits(0xc3e0_0000_0000_0001));
                let hi = pos.ins().f64const(f64::from_bits(0x43e0_0000_0000_0000));
                (
                    pos.ins().fcmp(FloatCC::GreaterThan, a, lo),
                    pos.ins().fcmp(FloatCC::LessThan, a, hi),
                )
            }
            (true, true) => {
                // f64 -> i32
                let lo = pos.ins().f64const(-2147483649.0f64);
                let hi = pos.ins().f64const(2147483648.0f64);
                (
                    pos.ins().fcmp(FloatCC::GreaterThan, a, lo),
                    pos.ins().fcmp(FloatCC::LessThan, a, hi),
                )
            }
        }
    } else {
        match (is_signed, is_w32_dst) {
            (false, false) => {
                // f32 -> u64
                let lo = pos.ins().f32const(-1.0f32);
                let hi = pos.ins().f32const(f32::from_bits(0x5f80_0000));
                (
                    pos.ins().fcmp(FloatCC::GreaterThan, a, lo),
                    pos.ins().fcmp(FloatCC::LessThan, a, hi),
                )
            }
            (false, true) => {
                // f32 -> u32
                let lo = pos.ins().f32const(-1.0f32);
                let hi = pos.ins().f32const(f32::from_bits(0x4f80_0000));
                (
                    pos.ins().fcmp(FloatCC::GreaterThan, a, lo),
                    pos.ins().fcmp(FloatCC::LessThan, a, hi),
                )
            }
            (true, false) => {
                // f32 -> i64
                let lo = pos.ins().f32const(-9223372036854775808.0f32);
                let hi = pos.ins().f32const(9223372036854775808.0f32);
                (
                    pos.ins().fcmp(FloatCC::GreaterThanOrEqual, a, lo),
                    pos.ins().fcmp(FloatCC::LessThan, a, hi),
                )
            }
            (true, true) => {
                // f32 -> i32
                let lo = pos.ins().f32const(-2147483648.0f32);
                let hi = pos.ins().f32const(2147483648.0f32);
                (
                    pos.ins().fcmp(FloatCC::GreaterThanOrEqual, a, lo),
                    pos.ins().fcmp(FloatCC::LessThan, a, hi),
                )
            }
        }
    };
    let in_rng = pos.ins().band(lo_ok, hi_ok);
    let in_rng_blk = make_cold_block(pos);
    let oor_blk = make_cold_block(pos);
    pos.ins().brif(in_rng, in_rng_blk, &[], oor_blk, &[]);

    pos.goto_bottom(in_rng_blk);
    let tr = pos.ins().trunc(a);
    let inexact = pos.ins().fcmp(FloatCC::NotEqual, tr, a);
    let set_ixc_blk = make_cold_block(pos);
    pos.ins().brif(inexact, set_ixc_blk, &[], cont_blk, &[]);

    pos.goto_bottom(set_ixc_blk);
    emit_or_fpsr(pos, x_ptr, FPSR_IXC, trusted_mem);
    pos.ins().jump(cont_blk, &[]);

    pos.goto_bottom(oor_blk);
    emit_or_fpsr(pos, x_ptr, FPSR_IOC, trusted_mem);
    pos.ins().jump(cont_blk, &[]);

    pos.goto_bottom(cont_blk);
    Ok(res)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp_exact_fcmp(
    pos: &mut FuncCursor<'_>,
    a: Value,
    b: Value,
    is_f32: bool,
    is_fcmpe: bool,
    is_cmp_zero: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<(), WireError> {
    let fpcr = pos.ins().load(types::I32, trusted_mem, x_ptr, SLOT_FPCR_OFF);
    let fz_nz = pos.ins().band_imm_s(fpcr, FPCR_FZ as i64);
    emit_single_branch_handback(
        pos,
        fz_nz,
        x_ptr,
        cur_jl,
        op_k,
        NO_VAL,
        &[],
        promoted,
        shared_hb,
        trusted_mem,
    )?;

    let unord = pos.ins().fcmp(FloatCC::Unordered, a, b);
    let cont_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(cont_blk);
    let unord_blk = make_cold_block(pos);
    pos.ins().brif(unord, unord_blk, &[], cont_blk, &[]);

    pos.goto_bottom(unord_blk);
    if is_fcmpe {
        emit_or_fpsr(pos, x_ptr, FPSR_IOC, trusted_mem);
        pos.ins().jump(cont_blk, &[]);
    } else {
        let snan_a = emit_fp_is_snan(pos, a, is_f32);
        let need_ioc = if is_cmp_zero {
            snan_a
        } else {
            let snan_b = emit_fp_is_snan(pos, b, is_f32);
            pos.ins().bor(snan_a, snan_b)
        };
        let set_ioc_blk = make_cold_block(pos);
        pos.ins().brif(need_ioc, set_ioc_blk, &[], cont_blk, &[]);

        pos.goto_bottom(set_ioc_blk);
        emit_or_fpsr(pos, x_ptr, FPSR_IOC, trusted_mem);
        pos.ins().jump(cont_blk, &[]);
    }

    pos.goto_bottom(cont_blk);
    Ok(())
}

