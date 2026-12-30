// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa
//! A64 JIT: AdvSIMD and crypto `generic` ops translated inline with wasm
//! SIMD, where the host compiles it (jitcore.zig cap_simd; the V registers
//! are then v128 locals, common.zig). The tier keeps them `generic`: without
//! SIMD, and while an op's feature is off (kw_set_isa), they stay calls of
//! the interpreter (emit.zig, `generic`). generic.zig's inline forms (FMOV,
//! UMOV, INS/DUP general, MOVI/MVNI, AND..EOR) are decoded first.
//!
//!   decode(raw) ?V      the word's form, only for encodings the reference
//!                       accepts with exactly that meaning (routed by
//!                       decode.route, then each group file's own masks and
//!                       legality rules)
//!   usage(v) Use        what it reads and writes
//!   enabled(e, v)       its feature (crypto) is on for this CPU
//!   emit(e, v, at)      its code
//!
//! Integer AdvSIMD maps to wasm SIMD lane ops (lane-wise arithmetic and
//! compares, shifts, extending multiplies, popcnt, bitselect); every fixed
//! byte permutation (UZP, ZIP, TRN, EXT, REV, DUP and INS of elements, the
//! narrowing moves) is one i8x16.shuffle whose indices are computed from
//! the reference's own functions on numbered bytes; TBL/TBX are swizzles.
//!
//! Crypto: AES rounds are table lookups (jitcore.zig AesTab, cpu-relative:
//! SubBytes a byte table, SubBytes + MixColumns of a column four word
//! loads rotated by row; AESE followed by AESMC of the same register is one
//! T-table round, see `Ext`); SHA1, SHA256 and SHA512 run their rounds on
//! i32/i64 locals; PMULL (64-bit) is a Karatsuba of three 32x32 carry-less
//! products, each core.bitmanip's multiply-and-mask sequence. Unlike the
//! interpreter's bitsliced AES (crypto.zig), the AES tables are indexed by
//! data (a64/jit.md).

const std = @import("std");
const c = @import("../common.zig");
const ops = @import("../ops.zig");
const kwemu = @import("../../emu/kwemu.zig");
const jc = @import("../../emu/jitcore.zig");
const dec = @import("../decode.zig");
const simd_move = @import("../simd_move.zig");
const opexec = @import("../opexec.zig");
const jit = @import("emit.zig");
const cm = @import("common.zig");
const Use = jit.Use;
const Emit = jit.Emit;
const At = jit.At;
const W = jc.W;
const Cpu = kwemu.Cpu;

pub const Kind = enum(u8) {
    /// Vd = code(Vn, Vm), one lane op
    bin,
    /// USHL (x 0), SSHL (x 1) by register on S or D lanes (vector, scalar
    /// D): each lane by the signed low byte of Vm's lane, lane by lane in
    /// i64 (wasm shifts take one count for all lanes)
    shlreg,
    /// MLA, MLS: Vd = code2(Vd, code(Vn, Vm))
    mla,
    /// CMTST: (Vn & Vm) != 0 per lane
    cmtst,
    /// CMHI (x 0), CMHS (x 1) on 64-bit lanes (wasm has no unsigned i64x2
    /// compares: both sides with the sign bit flipped, signed)
    cmhu64,
    /// BSL (x 0), BIT (1), BIF (2)
    bsl,
    /// Vd = code(Vn) (code 0: NOT)
    un,
    /// Vd = code(Vn, 0), a compare with zero
    cmz,
    /// Vd = code(Vn, sh) (x 1: the result is 0, USHR by the element size)
    shift,
    /// Vd = Vd + code(Vn, sh) (code2: the add; x 1: the shifted part is 0)
    sra,
    /// SLI, SRI: Vn shifted by code into Vd under the mask in imm (both
    /// halves; x 1: SRI by the element size, Vd unchanged)
    ins_shift,
    /// USHLL, SSHLL (2): code extends, code2 shifts left by sh (0: none)
    shll,
    /// XTN, SHRN (2): code shifts the wide lanes right by sh (0: none),
    /// idx packs their low halves; q: into the upper half, keeping Vd's lower
    narrow,
    /// shuffle(a, b) by idx: x 0 (Vn, Vm), 1 (Vn, Vn), 2 (Vd, Vn), 3 (Vn, 0)
    shuf,
    /// TBL (x 0), TBX (x 1) with sh registers
    tbl,
    /// ADDV, [SU]MAXV, [SU]MINV: code over the lanes, into a scalar
    across,
    /// ADDP, [SU]MAXP, [SU]MINP (vector): code(evens, odds)
    pair,
    /// ADDP (scalar): Dd = Vn.d[0] + Vn.d[1]
    paird,
    /// SDOT (x 0), UDOT (x 1), vector and by element (FEAT_DotProd): each
    /// 32-bit lane of Vd plus the products of its four bytes, as two
    /// i32x4.dot_i16x8_s of the even and the odd byte pairs (the bytes
    /// regrouped by a shuffle and widened to 16 bits)
    dot,
    /// three different: x 0 MULL, 1 MLAL, 2 MLSL (code: extmul, code2: add
    /// or sub), 3 ADDL/SUBL, 4 ADDW/SUBW (code: extend, code2: add or sub)
    long,
    /// ORR (x 0), BIC (x 1) (vector, immediate)
    immlog,
    /// SMOV: Xd/Wd = lane sh of Vn (code: extract_lane_s or i32x4 extract;
    /// x 1: to an X register)
    smov,
    /// INS (general) of a B, H or S lane: lane sh of Vd = Wn (code: replace)
    insx,
    /// LD1, ST1 (multiple structures, sh registers); x 0: no writeback, 1:
    /// post-index by imm, 2: by Xm
    ld1,
    st1,
    /// LD2-LD4, ST2-ST4 (multiple structures, sh = selem in 2..4); x as for ld1
    ldn,
    stn,
    /// LD1-LD4, ST1-ST4 (single structure: lane `idx[0]` of sh = selem
    /// registers, 1 << size bytes each), LD1R-LD4R (Q: both halves); x as
    /// for ld1
    ldlane,
    stlane,
    ldrep,
    /// LDP, STP (and the no-allocate forms) of S, D, Q registers: Rt in d,
    /// Rt2 in m, Xn in n; x: 0 no-allocate, 1 post-index, 2 offset, 3
    /// pre-index; imm the scaled offset; 4 << size bytes each (size 2..4)
    ldpv,
    stpv,
    aese,
    aesd,
    aesmc,
    aesimc,
    /// PMULL, PMULL2 (x: the half) of 64-bit lanes
    pmull,
    sha1h,
    sha1c,
    sha1p,
    sha1m,
    sha1su0,
    sha1su1,
    sha256h,
    sha256h2,
    sha256su0,
    sha256su1,
    sha512h,
    sha512h2,
    sha512su0,
    sha512su1,
    /// FP binary ops (FADD, FSUB, FMUL, FDIV, vector & by-element FMUL): x
    /// 0 add, 1 sub, 2 mul, 3 div, 4 abd, 5 recps, 6 rsqrts; size 2 S, 3 D
    fp_bin,
    /// FADDP (vector): size 2 S, 3 D
    fp_addp,
    /// FP min/max (FMAX, FMIN, FMAXNM, FMINNM): size 2 S, 3 D
    fp_minmax,
    /// FMLA (x 0), FMLS (x 1) (vector & by-element): size 2 S, 3 D
    fp_mla,
    /// FCADD (vector, FEAT_FCMA): x 0 (#90), 1 (#270); size 2 S, 3 D
    fcadd,
    /// FCMLA (vector & by-element, FEAT_FCMA): x = rot (0..3); size 2 S, 3 D
    fcmla,
    /// FSQRT (vector): size 2 S, 3 D
    fp_sqrt,
    /// FP compare (FCMEQ, FCMGE, FCMGT): size 2 S, 3 D
    fp_cmp,
    /// FP compare with zero (FCMGT/FCMEQ/FCMLT/FCMGE/FCMLE #0): size 2 S, 3 D
    fp_cmp0,
    /// SCVTF (x 0), UCVTF (x 1) (vector, S lanes)
    fp_cvtf,
    /// FCVTZS (x 0), FCVTZU (x 1) (vector, S lanes)
    fp_cvtz,
    /// UADDLV (x 0), SADDLV (x 1): the sum at twice the element width, into
    /// a scalar
    addlv,
    /// [SU]ADDLP, [SU]ADALP: adjacent pairs summed at twice the width; x bit
    /// 0 signed, bit 1 accumulate into Vd
    addlp,
    /// [SU]ABD, [SU]ABA (B, H, S): max - min; x bit 0 signed, bit 1
    /// accumulate into Vd
    abd,
    /// [SU]ABDL, [SU]ABAL (2): abd of the half q, zero-extended; x as for abd
    abdl,
    /// [SU]HADD (x 0), SRHADD (x 1), [SU]HSUB (x 2) on B, H, S lanes without
    /// a wider intermediate; code: the shift right by 1 (s or u)
    halve,
    /// CLZ (x 0), CLS (x 1) on B, H, S lanes
    clz,
    /// RBIT (bytes)
    rbit,
    /// PMUL (bytes)
    pmul,
    /// [SU]RSHR (vector, scalar D): Vd = code(Vn, sh) rounding (sh 1 ..
    /// element size - 1; by the element size they are `shift`)
    rshr,
    /// [SU]RSRA: Vd = Vd + code(Vn, sh) rounding (code2: the add; by the
    /// element size `sra`)
    rsra,
    /// RSHRN (2): `narrow` with code shifting the wide lanes right by sh
    /// (1 .. narrow element size) rounding
    rshrn,
    /// ADDHN, SUBHN, RADDHN, RSUBHN (2): code adds or subtracts the wide
    /// lanes (x 1: then adds imm, the rounding constant), idx packs their
    /// high halves; q: into the upper half, keeping Vd's lower
    hnarrow,
    /// MUL (x 0), MLA (1), MLS (2) on B lanes (no i8x16.mul: the low bytes
    /// of the extending multiplies of both halves)
    mul8,
    /// URHADD on S lanes: (a | b) - ((a ^ b) >> 1)
    urhadd32,
    /// USHL, SSHL, URSHL, SRSHL by register on B and H lanes (x bit 0:
    /// signed, bit 1: rounding): a multiply by 2^count from a swizzle table,
    /// the low half of the product for left shifts, the high half for right
    shlreg_bh,
    /// URSHL (x 0), SRSHL (x 1) on S or D lanes (vector, scalar D): lane by
    /// lane in i64, as `shlreg`
    rshlreg,
    // The saturating forms (`sat`): each ORs FPSR.QC in when an active lane
    // saturates; unless q, `imm` is the active bits of the low half (Q = 0:
    // all of it; scalar: the one element).
    /// SQADD, UQADD, SQSUB, UQSUB (x: bit 0 unsigned, bit 1 subtract)
    qaddsub,
    /// SQDMULH (x 0), SQRDMULH (x 1), H and S lanes (also by element)
    qdmulh,
    /// SQABS (x 0), SQNEG (x 1)
    qabsneg,
    /// SQSHL (x 0), UQSHL (1), SQSHLU (2) by the immediate sh
    qshli,
    /// SQXTN, UQXTN, SQXTUN and the saturating shift-right-narrows (2):
    /// the wide lanes of Vn shifted right by sh (0: none), saturated to
    /// size; x: bit 0 source signed, 1 result signed, 2 rounding, 3 scalar
    /// (then imm: the active wide element); vector: packed by idx as narrow
    qnarrow,
    /// SQDMULL (x 0), SQDMLAL (1), SQDMLSL (2) from the half `code` of the
    /// narrow lanes (size); also by element
    qdmull,
    /// SHA3: EOR3, BCAX (Va in sh), RAX1, XAR (the rotation in sh)
    eor3,
    bcax,
    rax1,
    xar,
    // The FP kinds above with sh 1 are scalar forms (q false): fp_cmp,
    // fp_cmp0, fp_bin (FMUL by element, FADDP, FABD), fp_mla (by element),
    // fp_minmax (FMAXP, FMINP, FMAXNMP, FMINNMP; Vm = Vn, its lane 1
    // broadcast by bidx). fp_bin x 4: FABD (the difference's absolute
    // value); fp_cmp x 1: FACGE, FACGT (of absolute values); fp_minmax x 1:
    // the pairwise forms (vector).
    /// FRINTN, FRINTM, FRINTP, FRINTZ, FRINTA, FRINTX, FRINTI (vector): x
    /// the rounding (`rnd_n` ..); size 2 S, 3 D
    fp_rint,
    /// FCVTNS, FCVTMS, FCVTPS, FCVTAS and the U forms (vector), FCVTZS and
    /// FCVTZU on D lanes: x the rounding (`rnd_n` ..), code2 1 unsigned
    fp_cvti,
    /// SCVTF (x 0), UCVTF (x 1) (vector, D lanes)
    fp_cvtf2,
    /// FCVTL, FCVTL2 (q: the upper half) from S to D lanes
    fp_cvtl,
    /// FCVTN, FCVTN2 (q: into the upper half, keeping Vd's lower) from D to S
    fp_cvtn,
    /// FMAXV, FMINV, FMAXNMV, FMINNMV (4S): code over the lanes
    fp_across,
};

pub const V = struct {
    k: Kind,
    d: u8 = 0,
    n: u8 = 0,
    m: u8 = 0,
    q: bool = false,
    size: u2 = 0,
    x: u8 = 0,
    sh: u8 = 0,
    code: u16 = 0,
    code2: u16 = 0,
    /// Per kind: a mask, constant, step or offset; for the AdvSIMD FP
    /// kinds with a slow path, the raw word its call passes.
    imm: u64 = 0,
    idx: [16]u8 = @splat(0),
    /// By element: Vm is its element broadcast by `bidx`.
    bc: bool = false,
    bidx: [16]u8 = @splat(0),
    feat: ?c.Feature = null,
};

// ---- wasm SIMD opcodes by element size (0xffff: none) ----------------------------

const none: u16 = 0xffff;
const op_add = [4]u16{ 0x6e, 0x8e, 0xae, 0xce };
const op_sub = [4]u16{ 0x71, 0x91, 0xb1, 0xd1 };
const op_mul = [4]u16{ none, 0x95, 0xb5, none };
const op_eq = [4]u16{ 0x23, 0x2d, 0x37, 0xd6 };
const op_ne = [4]u16{ 0x24, 0x2e, 0x38, 0xd7 };
const op_lt_s = [4]u16{ 0x25, 0x2f, 0x39, 0xd8 };
const op_gt_s = [4]u16{ 0x27, 0x31, 0x3b, 0xd9 };
const op_le_s = [4]u16{ 0x29, 0x33, 0x3d, 0xda };
const op_ge_s = [4]u16{ 0x2b, 0x35, 0x3f, 0xdb };
const op_gt_u = [4]u16{ 0x28, 0x32, 0x3c, none };
const op_le_u = [4]u16{ 0x2a, 0x34, 0x3e, none };
const op_ge_u = [4]u16{ 0x2c, 0x36, 0x40, none };
const op_min_s = [4]u16{ 0x76, 0x96, 0xb6, none };
const op_min_u = [4]u16{ 0x77, 0x97, 0xb7, none };
const op_max_s = [4]u16{ 0x78, 0x98, 0xb8, none };
const op_max_u = [4]u16{ 0x79, 0x99, 0xb9, none };
const op_avgr_u = [4]u16{ 0x7b, 0x9b, none, none };
const op_shl = [4]u16{ 0x6b, 0x8b, 0xab, 0xcb };
const op_shr_s = [4]u16{ 0x6c, 0x8c, 0xac, 0xcc };
const op_shr_u = [4]u16{ 0x6d, 0x8d, 0xad, 0xcd };
const op_abs = [4]u16{ 0x60, 0x80, 0xa0, 0xc0 };
const op_neg = [4]u16{ 0x61, 0x81, 0xa1, 0xc1 };
/// By the narrow element size: extend low s, high s, low u, high u to twice
/// the width; extmul the same.
const op_ext = [3][4]u16{ .{ 0x87, 0x88, 0x89, 0x8a }, .{ 0xa7, 0xa8, 0xa9, 0xaa }, .{ 0xc7, 0xc8, 0xc9, 0xca } };
const op_extmul = [3][4]u16{ .{ 0x9c, 0x9d, 0x9e, 0x9f }, .{ 0xbc, 0xbd, 0xbe, 0xbf }, .{ 0xdc, 0xdd, 0xde, 0xdf } };
const v128_not = 0x4d;
const v128_and = 0x4e;
const v128_andnot = 0x4f;
const v128_or = 0x50;
const v128_xor = 0x51;
const v128_bitselect = 0x52;
const v128_any_true = 0x53;
const op_all_true = [4]u16{ 0x63, 0x83, 0xa3, 0xc3 };
const i8x16_popcnt = 0x62;
const i8x16_swizzle = 0x0e;
const i8x16_relaxed_swizzle: u16 = 0x100;
const op_relaxed_laneselect = [4]u16{ 0x109, 0x10a, 0x10b, 0x10c };
const f32x4_relaxed_min: u16 = 0x10d;
const f32x4_relaxed_max: u16 = 0x10e;
const f64x2_relaxed_min: u16 = 0x10f;
const f64x2_relaxed_max: u16 = 0x110;
const i8x16_lt_u = 0x26;
const i32x4_splat = 0x11;
const i32x4_dot_i16x8_s = 0xba;
const i64x2_splat = 0x12;
const i8x16_extract_u = 0x16;
const i8x16_extract_s = 0x15;
const i16x8_extract_u = 0x19;
const i16x8_extract_s = 0x18;
const i32x4_extract = 0x1b;
const i64x2_extract = 0x1d;
const i8x16_replace = 0x17;
const i16x8_replace = 0x1a;
const i32x4_replace = 0x1c;
const i64x2_replace = 0x1e;
/// Saturating adds and subtracts of B and H lanes, Q15 multiply, narrow.
const op_add_sat_s = [2]u16{ 0x6f, 0x8f };
const op_add_sat_u = [2]u16{ 0x70, 0x90 };
const op_sub_sat_s = [2]u16{ 0x72, 0x92 };
const op_sub_sat_u = [2]u16{ 0x73, 0x93 };
const i16x8_q15mulr_sat_s = 0x82;
const i16x8_narrow_i32x4_s = 0x85;

fn bits(x: u32, comptime hi: u5, comptime lo: u5) u32 {
    return c.bits(x, hi, lo);
}
fn bit(x: u32, comptime b: u5) bool {
    return (x >> b) & 1 != 0;
}

// ---- decode ------------------------------------------------------------------------

pub fn decode(raw: u32) ?V {
    if (!jc.simd_ok) return null;
    return switch (dec.route(raw)) {
        .simd_arith => arith(raw),
        .simd_move => move(raw),
        .simd_ldst => ldst(raw),
        .crypto => crypto(raw),
        .ldst => pairV(raw),
        else => null,
    };
}

/// ldst.pair of SIMD&FP registers (LDP, STP, LDNP, STNP of S, D, Q; the
/// tier has ops for most Q forms): idx in x (0 no-allocate, 1 post, 2
/// offset, 3 pre), the element size in size, the offset in imm, Rt2 in m.
fn pairV(raw: u32) ?V {
    if (raw & 0x3e00_0000 != 0x2c00_0000) return null;
    const opc = bits(raw, 31, 30);
    if (opc == 3) return null;
    var v = regs3(raw, if (bit(raw, 22)) .ldpv else .stpv);
    v.m = @intCast(bits(raw, 14, 10));
    v.x = @intCast(bits(raw, 24, 23));
    v.size = @intCast(2 + opc);
    v.imm = @bitCast(@as(i64, @as(i7, @bitCast(@as(u7, @intCast(bits(raw, 21, 15)))))) << @intCast(v.size));
    return v;
}

fn regs3(raw: u32, k: Kind) V {
    return .{ .k = k, .d = @intCast(raw & 31), .n = @intCast((raw >> 5) & 31), .m = @intCast((raw >> 16) & 31), .q = bit(raw, 30), .size = @intCast(bits(raw, 23, 22)) };
}

fn arith(raw: u32) ?V {
    if (sat(raw)) |v| return v;
    if (bit(raw, 28)) {
        if (raw & 0xdf20_0400 == 0x5e20_0400) return threeSame(raw, true);
        if (raw & 0xdf3e_0c00 == 0x5e30_0800) {
            if (bits(raw, 16, 12) != 0b11011) return scalarPairFp(raw);
            // ADDP (scalar): opcode 11011, U = 0, size 11
            if (bits(raw, 16, 12) != 0b11011 or bit(raw, 29) or bits(raw, 23, 22) != 3) return null;
            return regs3(raw, .paird);
        }
        if (raw & 0xdf3e_0c00 == 0x5e20_0800) return scalarMisc(raw);
        if (raw & 0xdf80_0400 == 0x5f00_0400) return shiftImm(raw, true);
        if (raw & 0xdf3e_0c00 == 0x5e20_0800) return scalarMiscFp(raw);
        if (raw & 0xdf00_0400 == 0x5f00_0000) return scalarByElemFp(raw);
        return null;
    }
    if (raw & 0x9f20_0400 == 0x0e20_0400) return threeSame(raw, false);
    if (raw & 0x9f3e_0c00 == 0x0e30_0800) return across(raw);
    if (raw & 0x9f3e_0c00 == 0x0e20_0800) return misc(raw);
    if (raw & 0x9f20_0c00 == 0x0e20_0000) return threeDiff(raw);
    if (raw & 0x9f80_0400 == 0x0f00_0400) return shiftImm(raw, false);
    if (raw & 0x9f00_0400 == 0x0f00_0000) return byElem(raw);
    if (raw & 0x9f20_8400 == 0x0e00_8400) return threeSameExtra(raw);
    return null;
}

/// simd_arith.threeSameExtra: SDOT/UDOT (opcode 0010, size 10), FCADD (U=1,
/// opcode 11x0, size 10/11), FCMLA (U=1, opcode 10xx, size 10/11).
fn threeSameExtra(raw: u32) ?V {
    const opcode = bits(raw, 14, 11);
    const sz = bits(raw, 23, 22);
    if (bit(raw, 29)) {
        if ((opcode & 0b1101) == 0b1100) {
            if (sz < 2 or (sz == 3 and !bit(raw, 30))) return null;
            var v = regs3(raw, .fcadd);
            v.x = @intFromBool(bit(raw, 12));
            v.imm = raw;
            v.feat = .fcma;
            return v;
        }
        if ((opcode & 0b1100) == 0b1000) {
            if (sz < 2 or (sz == 3 and !bit(raw, 30))) return null;
            var v = regs3(raw, .fcmla);
            v.x = @intCast(bits(raw, 12, 11));
            v.imm = raw;
            v.feat = .fcma;
            return v;
        }
    }
    if (opcode != 0b0010 or sz != 2) return null;
    var v = regs3(raw, .dot);
    v.x = @intFromBool(bit(raw, 29));
    v.feat = .dotprod;
    return v;
}

/// simd_long.indexed (vector): MUL, MLA, MLS, [SU]MULL, [SU]MLAL, [SU]MLSL,
/// and FP FMUL, FMLA, FMLS by element, as the vector op with the element
/// of Vm broadcast.
fn byElem(raw: u32) ?V {
    var v = regs3(raw, .mla);
    const u = bit(raw, 29);
    const z = v.size;
    const opcode = bits(raw, 15, 12);
    const h: u8 = @intFromBool(bit(raw, 11));
    const l: u8 = @intFromBool(bit(raw, 21));
    // FCMLA by element (`0 1 1 01111 10 0 M Rm 0 rot<1:0> 1 H 0 Rn Rd`): 4S only.
    if (u and (opcode & 0b1001) == 0b0001) {
        if (z != 2 or !v.q or l != 0) return null;
        const rot: u8 = @intCast((opcode >> 1) & 3);
        const base: u8 = h * 8;
        v.k = .fcmla;
        v.size = 2;
        v.x = rot;
        v.imm = raw;
        v.feat = .fcma;
        v.bc = true;
        v.m = @intCast(bits(raw, 20, 16));
        const swap = (rot & 1) != 0;
        const p0: u8 = if (swap) base + 4 else base;
        const p1: u8 = if (swap) base else base + 4;
        v.bidx = .{
            p0, p0 + 1, p0 + 2, p0 + 3, p1, p1 + 1, p1 + 2, p1 + 3,
            p0, p0 + 1, p0 + 2, p0 + 3, p1, p1 + 1, p1 + 2, p1 + 3,
        };
        return v;
    }
    if (opcode == 0b0001 or opcode == 0b0101 or opcode == 0b1001) {
        if ((u and opcode != 0b1001) or !bit(raw, 23)) return null;
        const dbl = bit(raw, 22);
        if (dbl and (l != 0 or !v.q)) return null;
        const index: u8 = if (dbl) h else (h << 1) | l;
        const esz: u8 = if (dbl) 8 else 4;
        v.imm = raw;
        v.size = if (dbl) 3 else 2;
        v.bc = true;
        for (0..16) |i| v.bidx[i] = index * esz + @as(u8, @intCast(i)) % esz;
        switch (opcode) {
            0b1001 => { // FMUL by element
                v.k = .fp_bin;
                v.x = 2;
                v.code = if (dbl) cm.S.f64x2_mul else cm.S.f32x4_mul;
            },
            0b0001, 0b0101 => { // FMLA, FMLS by element
                v.k = .fp_mla;
                v.x = @intFromBool(opcode == 0b0101);
            },
            else => unreachable,
        }
        return v;
    }
    const index: u8 = switch (z) {
        1 => blk: {
            v.m = @intCast(bits(raw, 19, 16));
            break :blk (h << 2) | (l << 1) | @intFromBool(bit(raw, 20));
        },
        2 => (h << 1) | l,
        else => return null,
    };
    const esz = @as(u8, 1) << z;
    v.bc = true;
    for (0..16) |i| v.bidx[i] = index * esz + @as(u8, @intCast(i)) % esz;
    const sel: usize = @as(usize, @intFromBool(v.q)) + 2 * @as(usize, @intFromBool(u));
    switch (opcode) {
        0b0000, 0b0100 => { // MLA, MLS
            if (!u) return null;
            v.code = op_mul[z];
            v.code2 = if (opcode == 0b0000) op_add[z] else op_sub[z];
        },
        0b1000 => { // MUL
            if (u) return null;
            v.k = .bin;
            v.code = op_mul[z];
        },
        0b1110 => { // SDOT, UDOT (by element: S lanes only)
            if (z != 2) return null;
            v.k = .dot;
            v.x = @intFromBool(u);
            v.feat = .dotprod;
        },
        0b0010, 0b0110, 0b1010 => { // [SU]MLAL, [SU]MLSL, [SU]MULL
            v.k = .long;
            v.x = if (opcode == 0b1010) 0 else if (opcode == 0b0010) 1 else 2;
            v.code = op_extmul[z][sel];
            v.code2 = if (opcode == 0b0110) op_sub[z + 1] else op_add[z + 1];
        },
        else => return null,
    }
    return v;
}

/// simd_arith.threeSame's integer ops that map to one wasm op (scalar: the
/// D forms of ADD, SUB and the compares).
fn threeSame(raw: u32, sc: bool) ?V {
    var v = regs3(raw, .bin);
    const u = bit(raw, 29);
    const opcode = bits(raw, 15, 11);
    if (opcode >= 0b11000) return if (sc) scalarThreeSameFp(raw) else threeSameFp(raw);
    const z = v.size;
    if (sc) {
        if (z != 3) return null;
        v.q = false; // one 64-bit lane, the rest zeroed
    } else if (z == 3 and !v.q) return null;
    if (!sc) if (threeSameMore(raw)) |w| return w;
    switch (opcode) {
        0b10000 => v.code = if (u) op_sub[z] else op_add[z],
        0b01000 => { // USHL, SSHL
            v.k = if (z < 2) .shlreg_bh else .shlreg;
            v.x = @intFromBool(!u);
        },
        0b01010 => { // URSHL, SRSHL
            v.k = if (z < 2) .shlreg_bh else .rshlreg;
            v.x = @as(u8, @intFromBool(!u)) | (if (z < 2) @as(u8, 2) else 0);
        },
        0b10001 => if (u) {
            v.code = op_eq[z];
        } else {
            v.k = .cmtst;
        },
        0b00110, 0b00111 => {
            const ge = opcode == 0b00111;
            if (u and z == 3) {
                v.k = .cmhu64;
                v.x = @intFromBool(ge);
            } else v.code = if (u) (if (ge) op_ge_u[z] else op_gt_u[z]) else (if (ge) op_ge_s[z] else op_gt_s[z]);
        },
        0b01100, 0b01101 => {
            if (sc or z == 3) return null;
            v.code = if (opcode == 0b01100) (if (u) op_max_u[z] else op_max_s[z]) else (if (u) op_min_u[z] else op_min_s[z]);
        },
        0b10011 => {
            if (!sc and !u and z == 0) { // MUL b
                v.k = .mul8;
                return v;
            }
            if (sc or u or z == 0 or z == 3) return null; // MUL h, s (PMUL: a call)
            v.code = op_mul[z];
        },
        0b10010 => { // MLA, MLS h, s
            if (!sc and z == 0) { // MLA, MLS b
                v.k = .mul8;
                v.x = if (u) 2 else 1;
                return v;
            }
            if (sc or z == 0 or z == 3) return null;
            v.k = .mla;
            v.code = op_mul[z];
            v.code2 = if (u) op_sub[z] else op_add[z];
        },
        0b00010 => {
            if (!sc and u and z == 2) { // URHADD s
                v.k = .urhadd32;
                return v;
            }
            if (sc or !u or z > 1) return null; // URHADD b, h
            v.code = op_avgr_u[z];
        },
        0b10100, 0b10101, 0b10111 => { // [SU]MAXP, [SU]MINP, ADDP
            if (sc) return null;
            v.k = .pair;
            if (opcode == 0b10111) {
                if (u) return null;
                v.code = op_add[z];
            } else {
                if (z == 3) return null;
                v.code = if (opcode == 0b10100) (if (u) op_max_u[z] else op_max_s[z]) else (if (u) op_min_u[z] else op_min_s[z]);
            }
        },
        else => return null,
    }
    return v;
}

/// simd_fp.threeSame (vector only): FADD, FSUB, FMUL, FDIV, FMAX, FMIN,
/// FADDP, FMAXNM, FMINNM, FMLA, FMLS, FCMEQ, FCMGE, FCMGT, FABD, FACGE,
/// FACGT, FMAXP, FMINP, FMAXNMP, FMINNMP (2S, 4S, 2D).
fn threeSameFp(raw: u32) ?V {
    var v = regs3(raw, .fp_bin);
    const u = bit(raw, 29);
    const a = bit(raw, 23);
    const dbl = bit(raw, 22);
    if (dbl and !v.q) return null;
    v.imm = raw;
    v.size = if (dbl) 3 else 2;
    const k = (@as(u32, @intFromBool(u)) << 6) | (@as(u32, @intFromBool(a)) << 5) | bits(raw, 15, 11);
    switch (k) {
        0b0_0_11111, 0b0_1_11111 => {
            if (!jc.fma_ok) return null;
            v.k = .fp_bin;
            v.x = if (a) 6 else 5;
        },
        0b0_0_11010 => {
            v.x = 0;
            v.code = if (dbl) cm.S.f64x2_add else cm.S.f32x4_add;
        },
        0b1_0_11010 => {
            v.k = .fp_addp;
            v.code = if (dbl) cm.S.f64x2_add else cm.S.f32x4_add;
        },
        0b0_1_11010 => {
            v.x = 1;
            v.code = if (dbl) cm.S.f64x2_sub else cm.S.f32x4_sub;
        },
        0b0_0_11011, 0b1_0_11011 => {
            v.x = 2;
            v.code = if (dbl) cm.S.f64x2_mul else cm.S.f32x4_mul;
        },
        0b1_0_11111 => {
            v.x = 3;
            v.code = if (dbl) cm.S.f64x2_div else cm.S.f32x4_div;
        },
        0b0_0_11000, 0b0_0_11110, 0b0_1_11000, 0b0_1_11110 => {
            v.k = .fp_minmax;
            v.code = if (a) (if (dbl) cm.S.f64x2_min else cm.S.f32x4_min) else (if (dbl) cm.S.f64x2_max else cm.S.f32x4_max);
        },
        0b0_0_11001, 0b0_1_11001 => {
            v.k = .fp_mla;
            v.x = @intFromBool(a);
        },
        0b0_0_11100 => {
            v.k = .fp_cmp;
            v.code = if (dbl) cm.S.f64x2_eq else cm.S.f32x4_eq;
        },
        0b1_0_11100 => {
            v.k = .fp_cmp;
            v.code = if (dbl) cm.S.f64x2_ge else cm.S.f32x4_ge;
        },
        0b1_1_11100 => {
            v.k = .fp_cmp;
            v.code = if (dbl) cm.S.f64x2_gt else cm.S.f32x4_gt;
        },
        0b1_1_11010 => { // FABD
            v.x = 4;
            v.code = if (dbl) cm.S.f64x2_sub else cm.S.f32x4_sub;
        },
        0b1_0_11101, 0b1_1_11101 => { // FACGE, FACGT
            v.k = .fp_cmp;
            v.x = 1;
            v.code = if (a) (if (dbl) cm.S.f64x2_gt else cm.S.f32x4_gt) else (if (dbl) cm.S.f64x2_ge else cm.S.f32x4_ge);
        },
        0b1_0_11110, 0b1_1_11110, 0b1_0_11000, 0b1_1_11000 => { // FMAXP, FMINP, FMAXNMP, FMINNMP
            v.k = .fp_minmax;
            v.x = 1;
            v.code = if (a) (if (dbl) cm.S.f64x2_min else cm.S.f32x4_min) else (if (dbl) cm.S.f64x2_max else cm.S.f32x4_max);
        },
        else => return null,
    }
    return v;
}

/// The scalar forms (sh 1, q false) of simd_fp.scalarThreeSame that have a
/// vector fast path: FCMEQ, FCMGE, FCMGT, FACGE, FACGT, FABD, FMULX (S, D).
fn scalarThreeSameFp(raw: u32) ?V {
    var v = regs3(raw, .fp_cmp);
    const u = bit(raw, 29);
    const a = bit(raw, 23);
    const dbl = bit(raw, 22);
    v.q = false;
    v.sh = 1;
    v.imm = raw;
    v.size = if (dbl) 3 else 2;
    const k = (@as(u32, @intFromBool(u)) << 6) | (@as(u32, @intFromBool(a)) << 5) | bits(raw, 15, 11);
    switch (k) {
        0b0_0_11111, 0b0_1_11111 => {
            if (!jc.fma_ok) return null;
            v.k = .fp_bin;
            v.x = if (a) 6 else 5;
        },
        0b0_0_11011 => {
            v.k = .fp_bin;
            v.x = 2;
            v.code = if (dbl) cm.S.f64x2_mul else cm.S.f32x4_mul;
        },
        0b0_0_11100 => v.code = if (dbl) cm.S.f64x2_eq else cm.S.f32x4_eq,
        0b1_0_11100 => v.code = if (dbl) cm.S.f64x2_ge else cm.S.f32x4_ge,
        0b1_1_11100 => v.code = if (dbl) cm.S.f64x2_gt else cm.S.f32x4_gt,
        0b1_0_11101, 0b1_1_11101 => { // FACGE, FACGT
            v.x = 1;
            v.code = if (a) (if (dbl) cm.S.f64x2_gt else cm.S.f32x4_gt) else (if (dbl) cm.S.f64x2_ge else cm.S.f32x4_ge);
        },
        0b1_1_11010 => { // FABD
            v.k = .fp_bin;
            v.x = 4;
            v.code = if (dbl) cm.S.f64x2_sub else cm.S.f32x4_sub;
        },
        else => return null,
    }
    return v;
}

/// simd_fp.scalarTwoRegMisc's compares with zero (FCMGT, FCMEQ, FCMLT,
/// FCMGE, FCMLE #0; S, D) as scalar fp_cmp0.
fn scalarMiscFp(raw: u32) ?V {
    if (!bit(raw, 23)) return null;
    var v = regs3(raw, .fp_cmp0);
    const dbl = bit(raw, 22);
    v.q = false;
    v.sh = 1;
    v.imm = raw;
    v.size = if (dbl) 3 else 2;
    v.code = switch ((@as(u32, @intFromBool(bit(raw, 29))) << 5) | bits(raw, 16, 12)) {
        0b0_01100 => if (dbl) cm.S.f64x2_gt else cm.S.f32x4_gt,
        0b0_01101 => if (dbl) cm.S.f64x2_eq else cm.S.f32x4_eq,
        0b0_01110 => if (dbl) cm.S.f64x2_lt else cm.S.f32x4_lt,
        0b1_01100 => if (dbl) cm.S.f64x2_ge else cm.S.f32x4_ge,
        0b1_01101 => if (dbl) cm.S.f64x2_le else cm.S.f32x4_le,
        else => return null,
    };
    return v;
}

/// simd_fp.indexed, scalar: FMUL, FMULX, FMLA, FMLS (S, D),
/// with Vm's element broadcast as the vector forms.
fn scalarByElemFp(raw: u32) ?V {
    const opcode = bits(raw, 15, 12);
    if ((bit(raw, 29) and opcode != 0b1001) or !bit(raw, 23)) return null;
    if (opcode != 0b0001 and opcode != 0b0101 and opcode != 0b1001) return null;
    const dbl = bit(raw, 22);
    const h: u8 = @intFromBool(bit(raw, 11));
    const l: u8 = @intFromBool(bit(raw, 21));
    if (dbl and l != 0) return null;
    var v = regs3(raw, .fp_bin);
    v.q = false;
    v.sh = 1;
    v.imm = raw;
    v.size = if (dbl) 3 else 2;
    const index: u8 = if (dbl) h else (h << 1) | l;
    const esz: u8 = if (dbl) 8 else 4;
    v.bc = true;
    for (0..16) |i| v.bidx[i] = index * esz + @as(u8, @intCast(i)) % esz;
    if (opcode == 0b1001) {
        v.x = 2;
        v.code = if (dbl) cm.S.f64x2_mul else cm.S.f32x4_mul;
    } else {
        v.k = .fp_mla;
        v.x = @intFromBool(opcode == 0b0101);
    }
    return v;
}

/// simd_fp.scalarPairwise: FADDP, FMAXP, FMINP, FMAXNMP, FMINNMP (scalar, S
/// from 2S, D from 2D) as fp_bin / fp_minmax of lane 0 and lane 1 of Vn.
fn scalarPairFp(raw: u32) ?V {
    if (!bit(raw, 29)) return null; // U = 0: half precision (FEAT_FP16), an interpreter call
    const a = bit(raw, 23);
    const dbl = bit(raw, 22);
    var v = regs3(raw, .fp_minmax);
    v.m = v.n;
    v.q = false;
    v.sh = 1;
    v.imm = raw;
    v.size = if (dbl) 3 else 2;
    const esz: u8 = if (dbl) 8 else 4;
    v.bc = true;
    for (0..16) |i| v.bidx[i] = esz + @as(u8, @intCast(i)) % esz;
    switch (bits(raw, 16, 12)) {
        0b01100, 0b01111 => v.code = if (a) (if (dbl) cm.S.f64x2_min else cm.S.f32x4_min) else (if (dbl) cm.S.f64x2_max else cm.S.f32x4_max),
        0b01101 => {
            if (a) return null;
            v.k = .fp_bin;
            v.x = 0;
            v.code = if (dbl) cm.S.f64x2_add else cm.S.f32x4_add;
        },
        else => return null,
    }
    return v;
}

/// simd_fp.acrossLanes: FMAXNMV, FMINNMV, FMAXV, FMINV (4S only).
fn acrossFp(raw: u32) ?V {
    if (!bit(raw, 29) or !bit(raw, 30) or bit(raw, 22)) return null;
    var v = regs3(raw, .fp_across);
    v.imm = raw;
    v.size = 2;
    v.code = if (bit(raw, 23)) cm.S.f32x4_min else cm.S.f32x4_max;
    return v;
}

/// simd_fp.twoRegMisc's FCVTN, FCVTN2 (D to S) and FCVTL, FCVTL2 (S to D,
/// size 3; H to S, size 2); FCVTN to half, FCVTXN and BFCVTN stay calls (or
/// ILLEGAL).
fn fpCvtNarrowLong(raw: u32) ?V {
    if (bit(raw, 29) or bit(raw, 23)) return null;
    const long = bits(raw, 16, 12) == 0b10111;
    if (!long and !bit(raw, 22)) return null;
    var v = regs3(raw, if (long) .fp_cvtl else .fp_cvtn);
    v.imm = raw;
    v.size = if (bit(raw, 22)) 3 else 2;
    return v;
}

/// USHL/SSHL lane by lane (simd_int.shlReg without rounding or
/// saturation): s = the signed low byte of Vm's lane; s >= 0: a << s (0 from
/// the element size on); s < 0: a >> -s, logical (0 from the element size
/// on) or arithmetic (the sign from the element size on). S lanes run in
/// native i32 (zero i64 conversions), building the result with splat +
/// replace_lane; unsigned uses a single range test `(s + es - 1) <_u (2*es - 1)`.
fn shlReg(e: *Emit, v: V) void {
    const d64 = v.size == 3;
    const lanes: u8 = if (d64) (if (v.q) 2 else 1) else (if (v.q) 4 else 2);
    const signed = v.x == 1;
    if (!d64) {
        for (0..lanes) |i| {
            const li: u8 = @intCast(i);
            get(e, v.n);
            e.vlane(cm.S.i32x4_extract_lane, li);
            e.set(lw); // a (i32)
            get(e, v.m);
            e.vlane(cm.S.i32x4_extract_lane, li);
            e.op(0xc0); // i32.extend8_s
            e.set(lw + 1); // s in -128..127
            if (!signed) {
                e.get(lw);
                e.get(lw + 1);
                e.op(W.i32_shl);
                e.get(lw);
                e.k32(0);
                e.get(lw + 1);
                e.op(W.i32_sub);
                e.op(W.i32_shr_u);
                e.get(lw + 1);
                e.k32(0);
                e.op(W.i32_ge_s);
                e.op(W.select);
                e.k32(0);
                e.get(lw + 1);
                e.k32(31);
                e.op(W.i32_add);
                e.k32(63);
                e.op(W.i32_lt_u);
                e.op(W.select);
            } else {
                // left: s < 32 ? a << s : 0
                e.get(lw);
                e.get(lw + 1);
                e.op(W.i32_shl);
                e.k32(0);
                e.get(lw + 1);
                e.k32(32);
                e.op(0x48); // i32.lt_s
                e.op(W.select);
                // right: a >>_s (s > -32 ? -s : 31)
                e.get(lw);
                e.k32(0);
                e.get(lw + 1);
                e.op(W.i32_sub);
                e.k32(31);
                e.get(lw + 1);
                e.k32(-32);
                e.op(0x4a); // i32.gt_s
                e.op(W.select);
                e.op(W.i32_shr_s);
                e.get(lw + 1);
                e.k32(0);
                e.op(W.i32_ge_s);
                e.op(W.select);
            }
            if (i == 0) e.vop(cm.S.i32x4_splat) else e.vlane(cm.S.i32x4_replace_lane, li);
        }
        cm.setVq(e, v.d, v.q);
        return;
    }
    for (0..lanes) |i| {
        const li: u8 = @intCast(i);
        get(e, v.n);
        e.vlane(cm.S.i64x2_extract_lane, li);
        e.set(lu); // a
        get(e, v.m);
        e.vlane(cm.S.i64x2_extract_lane, li);
        e.op(0xc2); // i64.extend8_s
        e.set(lu + 1); // s
        if (!signed) {
            e.get(lu);
            e.get(lu + 1);
            e.op(W.i64_shl);
            e.get(lu);
            e.k64(0);
            e.get(lu + 1);
            e.op(W.i64_sub);
            e.op(W.i64_shr_u);
            e.get(lu + 1);
            e.k64(0);
            e.op(W.i64_ge_s);
            e.op(W.select);
            e.k64(0);
            e.get(lu + 1);
            e.k64(63);
            e.op(W.i64_add);
            e.k64(127);
            e.op(W.i64_lt_u);
            e.op(W.select);
        } else {
            // left: s < 64 ? a << s : 0
            e.get(lu);
            e.get(lu + 1);
            e.op(W.i64_shl);
            e.k64(0);
            e.get(lu + 1);
            e.k64(64);
            e.op(W.i64_lt_s);
            e.op(W.select);
            // right: a >>_s (s > -64 ? -s : 63)
            e.get(lu);
            e.k64(0);
            e.get(lu + 1);
            e.op(W.i64_sub);
            e.k64(63);
            e.get(lu + 1);
            e.k64(@bitCast(@as(i64, -64)));
            e.op(W.i64_gt_s);
            e.op(W.select);
            e.op(W.i64_shr_s);
            e.get(lu + 1);
            e.k64(0);
            e.op(W.i64_ge_s);
            e.op(W.select);
        }
        if (i == 0) e.vop(cm.S.i64x2_splat) else e.vlane(cm.S.i64x2_replace_lane, li);
    }
    cm.setVq(e, v.d, v.q);
}

fn across(raw: u32) ?V {
    var v = regs3(raw, .across);
    const u = bit(raw, 29);
    const z = v.size;
    if (z == 3 or (z == 2 and !v.q)) return null;
    v.code = switch (bits(raw, 16, 12)) {
        0b00011 => { // UADDLV, SADDLV
            v.k = .addlv;
            v.x = @intFromBool(!u);
            return v;
        },
        0b11011 => if (u) return null else op_add[z],
        0b01010 => if (u) op_max_u[z] else op_max_s[z],
        0b11010 => if (u) op_min_u[z] else op_min_s[z],
        0b01100, 0b01111 => return acrossFp(raw),
        else => return null,
    };
    return v;
}

/// simd_arith.twoRegMisc (vector): REV*, CNT, NOT, the compares with zero,
/// ABS, NEG, XTN, [SU]ADDLP, [SU]ADALP, CLZ, CLS, RBIT.
fn misc(raw: u32) ?V {
    var v = regs3(raw, .un);
    const u = bit(raw, 29);
    const z = v.size;
    const opcode = bits(raw, 16, 12);
    switch (opcode) {
        0b00000, 0b00001 => {
            if (opcode == 1 and u) return null;
            const cont: u2 = if (opcode == 1) 1 else if (u) 2 else 3;
            if (z >= cont) return null;
            const esz = @as(u8, 1) << z;
            const per = @as(u8, 1) << (cont - z);
            v.k = .shuf;
            v.x = 1;
            for (0..16) |i| {
                const e: u8 = @intCast(i / esz);
                v.idx[i] = (e ^ (per - 1)) * esz + @as(u8, @intCast(i % esz));
            }
        },
        0b00101 => {
            if (u and z == 1) v.k = .rbit else if (z != 0) return null;
            v.code = if (u) 0 else i8x16_popcnt;
        },
        0b00010, 0b00110 => { // [SU]ADDLP, [SU]ADALP
            if (z == 3) return null;
            v.k = .addlp;
            v.x = @as(u8, @intFromBool(!u)) | (@as(u8, @intFromBool(opcode == 0b00110)) << 1);
        },
        0b00100 => { // CLS, CLZ
            if (z == 3) return null;
            v.k = .clz;
            v.x = @intFromBool(!u);
        },
        0b01000, 0b01001, 0b01010, 0b01011 => {
            if (z == 3 and !v.q) return null;
            v.k = .cmz;
            switch (opcode) {
                0b01000 => v.code = if (u) op_ge_s[z] else op_gt_s[z],
                0b01001 => v.code = if (u) op_le_s[z] else op_eq[z],
                0b01010 => v.code = if (u) return null else op_lt_s[z],
                else => {
                    v.k = .un;
                    v.code = if (u) op_neg[z] else op_abs[z];
                },
            }
        },
        0b10010 => { // XTN, XTN2
            if (u or z == 3) return null;
            v.k = .narrow;
            narrowIdx(&v);
        },
        0b10011 => { // SHLL, SHLL2: extended, shifted left by the element size
            if (!u or z == 3) return null;
            v.k = .shll;
            v.code = op_ext[z][@as(usize, @intFromBool(v.q)) + 2];
            v.code2 = op_shl[z + 1];
            v.sh = @as(u8, 8) << z;
        },
        0b10110, 0b10111 => return fpCvtNarrowLong(raw),
        else => return miscFp(raw),
    }
    return v;
}

/// simd_arith.scalarTwoRegMisc: the D forms of ABS, NEG and the compares
/// with zero (one 64-bit lane, the rest zeroed).
fn scalarMisc(raw: u32) ?V {
    var v = regs3(raw, .cmz);
    const u = bit(raw, 29);
    if (v.size != 3) return null;
    v.q = false;
    switch (bits(raw, 16, 12)) {
        0b01000 => v.code = if (u) op_ge_s[3] else op_gt_s[3],
        0b01001 => v.code = if (u) op_le_s[3] else op_eq[3],
        0b01010 => v.code = if (u) return null else op_lt_s[3],
        0b01011 => {
            v.k = .un;
            v.code = if (u) op_neg[3] else op_abs[3];
        },
        else => return null,
    }
    return v;
}

/// simd_fp.twoRegMisc (vector): FABS, FNEG, FSQRT, FCM{GT,EQ,LT,GE,LE} #0,
/// SCVTF/UCVTF, FCVTZS/FCVTZU, FCVT{N,M,P,A}{S,U}, FRINT{N,M,P,Z,A,X,I}.
fn miscFp(raw: u32) ?V {
    var v = regs3(raw, .un);
    const u = bit(raw, 29);
    const a = bit(raw, 23);
    const dbl = bit(raw, 22);
    if (dbl and !v.q) return null;
    v.imm = raw;
    v.size = if (dbl) 3 else 2;
    const k = (@as(u32, @intFromBool(u)) << 6) | (@as(u32, @intFromBool(a)) << 5) | bits(raw, 16, 12);
    switch (k) {
        0b0_1_01111 => v.code = if (dbl) cm.S.f64x2_abs else cm.S.f32x4_abs,
        0b1_1_01111 => v.code = if (dbl) cm.S.f64x2_neg else cm.S.f32x4_neg,
        0b1_1_11111 => {
            v.k = .fp_sqrt;
            v.code = if (dbl) cm.S.f64x2_sqrt else cm.S.f32x4_sqrt;
        },
        0b0_1_01100 => {
            v.k = .fp_cmp0;
            v.code = if (dbl) cm.S.f64x2_gt else cm.S.f32x4_gt;
        },
        0b0_1_01101 => {
            v.k = .fp_cmp0;
            v.code = if (dbl) cm.S.f64x2_eq else cm.S.f32x4_eq;
        },
        0b0_1_01110 => {
            v.k = .fp_cmp0;
            v.code = if (dbl) cm.S.f64x2_lt else cm.S.f32x4_lt;
        },
        0b1_1_01100 => {
            v.k = .fp_cmp0;
            v.code = if (dbl) cm.S.f64x2_ge else cm.S.f32x4_ge;
        },
        0b1_1_01101 => {
            v.k = .fp_cmp0;
            v.code = if (dbl) cm.S.f64x2_le else cm.S.f32x4_le;
        },
        0b0_0_11101, 0b1_0_11101 => {
            if (dbl) {
                v.k = .fp_cvtf2;
                v.x = @intFromBool(u);
                return v;
            }
            v.k = .fp_cvtf;
            v.x = @intFromBool(u);
            v.code = if (u) cm.S.f32x4_convert_i32x4_u else cm.S.f32x4_convert_i32x4_s;
        },
        0b0_1_11011, 0b1_1_11011 => {
            if (dbl) {
                v.k = .fp_cvti;
                v.x = rnd_z;
                v.code2 = @intFromBool(u);
                return v;
            }
            v.k = .fp_cvtz;
            v.x = @intFromBool(u);
            v.code = if (u) cm.S.i32x4_trunc_sat_f32x4_u else cm.S.i32x4_trunc_sat_f32x4_s;
        },
        0b0_0_11000, 0b0_0_11001, 0b0_1_11000, 0b0_1_11001, 0b1_0_11000, 0b1_0_11001, 0b1_1_11001 => {
            v.k = .fp_rint;
            v.x = switch (k) {
                0b0_0_11000 => rnd_n,
                0b0_0_11001 => rnd_m,
                0b0_1_11000 => rnd_p,
                0b0_1_11001 => rnd_z,
                0b1_0_11000 => rnd_a,
                0b1_0_11001 => rnd_x,
                else => rnd_i,
            };
        },
        0b0_0_11010, 0b0_1_11010, 0b0_0_11011, 0b0_0_11100, 0b1_0_11010, 0b1_1_11010, 0b1_0_11011, 0b1_0_11100 => {
            // FCVTNS, FCVTPS, FCVTMS, FCVTAS and the U forms
            v.k = .fp_cvti;
            v.code2 = @intFromBool(u);
            v.x = switch (k & 0b0_1_11111) {
                0b0_0_11010 => rnd_n,
                0b0_1_11010 => rnd_p,
                0b0_0_11011 => rnd_m,
                else => rnd_a,
            };
        },
        else => return null,
    }
    return v;
}

/// The bytes of the low halves of the wide (2 << size bytes) lanes, packed.
fn narrowIdx(v: *V) void {
    const esz = @as(u8, 1) << v.size;
    for (0..8) |j| {
        const b: u8 = @intCast(j);
        const src = (b / esz) * 2 * esz + b % esz;
        if (v.q) {
            v.idx[j] = b; // Vd's lower half
            v.idx[8 + j] = 16 + src;
        } else {
            v.idx[j] = src;
            v.idx[8 + j] = src;
        }
    }
}

/// The bytes of the high halves of the wide (2 << size bytes) lanes,
/// packed, as `narrowIdx` places them.
fn narrowHighIdx(v: *V) void {
    const esz = @as(u8, 1) << v.size;
    for (0..8) |j| {
        const b: u8 = @intCast(j);
        const src = (b / esz) * 2 * esz + esz + b % esz;
        if (v.q) {
            v.idx[j] = b; // Vd's lower half
            v.idx[8 + j] = 16 + src;
        } else {
            v.idx[j] = src;
            v.idx[8 + j] = src;
        }
    }
}

fn threeDiff(raw: u32) ?V {
    var v = regs3(raw, .long);
    const u = bit(raw, 29);
    const z = v.size;
    const opcode = bits(raw, 15, 12);
    if (opcode == 0b1110) { // PMULL
        if (u or z != 3) return null;
        v.k = .pmull;
        v.x = @intFromBool(v.q);
        v.feat = .pmull;
        return v;
    }
    if (z == 3) return null;
    const sel: usize = @as(usize, @intFromBool(v.q)) + 2 * @as(usize, @intFromBool(u)); // low/high, s/u
    switch (opcode) {
        0b1100, 0b1000, 0b1010 => {
            v.x = if (opcode == 0b1100) 0 else if (opcode == 0b1000) 1 else 2;
            v.code = op_extmul[z][sel];
            v.code2 = if (opcode == 0b1010) op_sub[z + 1] else op_add[z + 1];
        },
        0b0000, 0b0010, 0b0001, 0b0011 => {
            v.x = if (opcode & 1 == 0) 3 else 4;
            v.code = op_ext[z][sel];
            v.code2 = if (opcode & 2 != 0) op_sub[z + 1] else op_add[z + 1];
        },
        0b0100, 0b0110 => { // ADDHN, RADDHN (U = 1), SUBHN, RSUBHN (2)
            v.k = .hnarrow;
            v.code = if (opcode == 0b0110) op_sub[z + 1] else op_add[z + 1];
            v.x = @intFromBool(u);
            v.imm = c.replicate(@as(u64, 1) << @intCast((@as(u32, 8) << z) - 1), @as(u7, 16) << z);
            narrowHighIdx(&v);
        },
        0b0101, 0b0111 => { // [SU]ABAL, [SU]ABDL
            v.k = .abdl;
            v.x = @as(u8, @intFromBool(!u)) | (@as(u8, @intFromBool(opcode == 0b0101)) << 1);
        },
        else => return null,
    }
    return v;
}

/// simd_arith.threeSame (vector) ops of tsInfo with no single wasm op:
/// [SU]HADD, SRHADD, [SU]HSUB, [SU]ABD, [SU]ABA (B, H, S), PMUL (B). Null
/// leaves the word to threeSame's switch, which rejects the rest of these
/// opcodes.
fn threeSameMore(raw: u32) ?V {
    var v = regs3(raw, .halve);
    const u = bit(raw, 29);
    const z = v.size;
    const opcode = bits(raw, 15, 11);
    switch (opcode) {
        0b00000, 0b00100 => { // [SU]HADD, [SU]HSUB
            if (z == 3) return null;
            v.x = if (opcode == 0b00000) 0 else 2;
            v.code = if (u) op_shr_u[z] else op_shr_s[z];
        },
        0b00010 => { // SRHADD (URHADD: threeSame)
            if (u or z == 3) return null;
            v.x = 1;
            v.code = op_shr_s[z];
        },
        0b01110, 0b01111 => { // [SU]ABD, [SU]ABA
            if (z == 3) return null;
            v.k = .abd;
            v.x = @as(u8, @intFromBool(!u)) | (@as(u8, @intFromBool(opcode == 0b01111)) << 1);
        },
        0b10011 => { // PMUL
            if (!u or z != 0) return null;
            v.k = .pmul;
        },
        else => return null,
    }
    return v;
}

fn shiftImm(raw: u32, sc: bool) ?V {
    var v = regs3(raw, .shift);
    const u = bit(raw, 29);
    const immh = bits(raw, 22, 19);
    if (immh == 0) return null;
    const opcode = bits(raw, 15, 11);
    const z: u2 = @intCast(31 - @clz(immh));
    v.size = z;
    const esize: u32 = @as(u32, 8) << z;
    const immhb = bits(raw, 22, 16);
    const right = 2 * esize - immhb;
    const left = immhb - esize;
    switch (opcode) {
        0b00000, 0b00010, 0b01000, 0b01010 => {
            if (sc) {
                if (z != 3) return null;
                v.q = false;
            } else if (z == 3 and !v.q) return null;
            const ones: u64 = if (esize == 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(esize)) - 1;
            switch (opcode) {
                0b00000, 0b00010 => { // [SU]SHR, [SU]SRA
                    v.k = if (opcode == 0) .shift else .sra;
                    v.code2 = op_add[z];
                    if (right == esize) {
                        if (u) v.x = 1 else v.sh = @intCast(esize - 1);
                    } else v.sh = @intCast(right);
                    v.code = if (u) op_shr_u[z] else op_shr_s[z];
                },
                0b01000 => { // SRI
                    if (!u) return null;
                    v.k = .ins_shift;
                    v.code = op_shr_u[z];
                    v.sh = @intCast(right);
                    if (right == esize) v.x = 1 else v.imm = c.replicate(ones >> @intCast(right), @intCast(esize));
                },
                else => { // SHL, SLI
                    v.k = if (u) .ins_shift else .shift;
                    v.code = op_shl[z];
                    v.sh = @intCast(left);
                    v.imm = c.replicate((ones << @intCast(left)) & ones, @intCast(esize));
                },
            }
        },
        0b10100 => { // SSHLL, USHLL (2)
            if (sc or z == 3) return null;
            v.k = .shll;
            v.code = op_ext[z][@as(usize, @intFromBool(v.q)) + 2 * @as(usize, @intFromBool(u))];
            v.code2 = op_shl[z + 1];
            v.sh = @intCast(left);
        },
        0b10000 => { // SHRN (2)
            if (sc or u or z == 3) return null;
            v.k = .narrow;
            v.code = op_shr_u[z + 1];
            v.sh = @intCast(right);
            narrowIdx(&v);
        },
        0b00100, 0b00110 => { // [SU]RSHR, [SU]RSRA
            if (sc) {
                if (z != 3) return null;
                v.q = false;
            } else if (z == 3 and !v.q) return null;
            const acc = opcode == 0b00110;
            v.code2 = op_add[z];
            if (right == esize) {
                // simd_int.shr: SRSHR by the element size is 0, URSHR the top bit
                v.k = if (acc) .sra else .shift;
                v.code = op_shr_u[z];
                if (u) v.sh = @intCast(esize - 1) else v.x = 1;
            } else {
                v.k = if (acc) .rsra else .rshr;
                v.code = if (u) op_shr_u[z] else op_shr_s[z];
                v.sh = @intCast(right);
            }
        },
        0b10001 => { // RSHRN (2)
            if (sc or u or z == 3) return null;
            v.k = .rshrn;
            v.code = op_shr_u[z + 1];
            v.sh = @intCast(right);
            narrowIdx(&v);
        },
        else => return null,
    }
    return v;
}

fn move(raw: u32) ?V {
    var v = regs3(raw, .shuf);
    const imm5 = bits(raw, 20, 16);
    if (raw & 0xdfe0_8400 == 0x5e00_0400) { // DUP (element), scalar
        if (bit(raw, 29) or bits(raw, 14, 11) != 0 or imm5 & 15 == 0) return null;
        const z: u3 = @intCast(@ctz(imm5));
        const esz = @as(u8, 1) << z;
        const index: u8 = @intCast(imm5 >> (z + 1));
        v.x = 3;
        v.q = true;
        for (0..16) |i| v.idx[i] = if (i < esz) index * esz + @as(u8, @intCast(i)) else 16;
        return v;
    }
    if (raw & 0x9fe0_8400 == 0x0e00_0400) { // copy
        if (imm5 & 15 == 0) return null;
        const z: u2 = @intCast(@ctz(imm5));
        const esz = @as(u8, 1) << z;
        const index: u8 = @intCast(imm5 >> (@as(u3, z) + 1));
        const imm4 = bits(raw, 14, 11);
        if (bit(raw, 29)) { // INS (element)
            if (!v.q) return null;
            const src: u8 = @intCast(imm4 >> z);
            v.x = 2;
            for (0..16) |i| {
                const b: u8 = @intCast(i);
                v.idx[i] = if (b / esz == index) 16 + src * esz + b % esz else b;
            }
            return v;
        }
        switch (imm4) {
            0b0000 => { // DUP (element)
                if (z == 3 and !v.q) return null;
                v.x = 1;
                for (0..16) |i| v.idx[i] = index * esz + @as(u8, @intCast(i)) % esz;
                return v;
            },
            0b0011 => { // INS (general), B/H/S (D is generic.zig's)
                if (!v.q or z == 3) return null;
                v.k = .insx;
                v.code = ([3]u16{ i8x16_replace, i16x8_replace, i32x4_replace })[z];
                v.sh = index;
                return v;
            },
            0b0101 => { // SMOV
                if (z == 3 or (z == 2 and !v.q)) return null;
                v.k = .smov;
                v.code = ([3]u16{ i8x16_extract_s, i16x8_extract_s, i32x4_extract })[z];
                v.sh = index;
                v.x = @intFromBool(v.q);
                return v;
            },
            else => return null,
        }
    }
    if (raw & 0xbf20_8c00 == 0x0e00_0000) { // TBL, TBX
        if (bits(raw, 23, 22) != 0) return null;
        v.k = .tbl;
        v.sh = @intCast(bits(raw, 14, 13) + 1);
        v.x = @intFromBool(bit(raw, 12));
        return v;
    }
    if (raw & 0xbf20_8c00 == 0x0e00_0800) { // UZP, TRN, ZIP
        const opcode: u3 = @intCast(bits(raw, 14, 12));
        if (opcode & 3 == 0 or (v.size == 3 and !v.q)) return null;
        // For Q = 0 permutes whose low 64 bits match a native 16-byte ARM64
        // instruction (TRN1, TRN2, ZIP1, and ZIP2.2s == TRN2.4s low half),
        // emit the full 16-byte shuffle so Cranelift lowers to 1 native insn
        // instead of tbl2 + literal load (`cm.setVq` clears bytes 8..15).
        const use_full = !v.q and (opcode == 0b010 or opcode == 0b110 or opcode == 0b011 or (opcode == 0b111 and v.size == 2));
        const eff_op: u3 = if (use_full and opcode == 0b111) 0b110 else opcode;
        const eff_q = v.q or use_full;
        const r = switch (v.size) {
            0 => simd_move.permuteOp(u8, eff_op, eff_q, numbered(1), numbered(17)),
            1 => simd_move.permuteOp(u16, eff_op, eff_q, numbered(1), numbered(17)),
            2 => simd_move.permuteOp(u32, eff_op, eff_q, numbered(1), numbered(17)),
            3 => simd_move.permuteOp(u64, eff_op, eff_q, numbered(1), numbered(17)),
        };
        fromNumbered(&v, r);
        return v;
    }
    if (raw & 0xbf20_8400 == 0x2e00_0000) { // EXT
        const imm4 = bits(raw, 14, 11);
        if (bits(raw, 23, 22) != 0 or (!v.q and imm4 >= 8)) return null;
        fromNumbered(&v, simd_move.ext(v.q, imm4, numbered(1), numbered(17)));
        return v;
    }
    if (raw & 0x9ff8_0400 == 0x0f00_0400) { // ORR, BIC (vector, immediate)
        if (bit(raw, 11)) return null;
        const cmode: u4 = @intCast(bits(raw, 15, 12));
        if (!(cmode & 1 == 1 and cmode < 12)) return null; // MOVI, MVNI, FMOV: generic.zig
        const op = bit(raw, 29);
        const imm8: u8 = @intCast((bits(raw, 18, 16) << 5) | bits(raw, 9, 5));
        v.k = .immlog;
        v.x = @intFromBool(op);
        v.imm = simd_move.expandImm(op, cmode, imm8, v.q) orelse return null;
        return v;
    }
    if (raw & 0x9f20_fc00 == 0x0e20_1c00) { // BSL, BIT, BIF
        const op = (bits(raw, 29, 29) << 2) | bits(raw, 23, 22);
        if (op < 5) return null; // AND..EOR: generic.zig
        v.k = .bsl;
        v.x = @intCast(op - 5);
        return v;
    }
    return null;
}

/// 16 bytes numbered first, first + 1, ... (to trace a permutation).
fn numbered(first: u8) u128 {
    var b: [16]u8 = undefined;
    for (&b, 0..) |*x, i| x.* = first + @as(u8, @intCast(i));
    return @bitCast(b);
}
/// The shuffle of (Vn, Vm) that moves numbered bytes as `r` shows (0: a
/// zeroed upper half, which the Q = 0 write gives).
fn fromNumbered(v: *V, r: u128) void {
    const b: [16]u8 = @bitCast(r);
    for (b, 0..) |x, i| v.idx[i] = if (x == 0) 0 else x - 1;
    v.x = 0;
}

fn ldst(raw: u32) ?V {
    if (bit(raw, 24)) return single(raw);
    const post = bit(raw, 23);
    if (if (post) bit(raw, 21) else bits(raw, 21, 16) != 0) return null;
    const load = bit(raw, 22);
    const nregs: u8, const interleave: bool = switch (bits(raw, 15, 12)) {
        0b0111 => .{ 1, false },
        0b1010 => .{ 2, false },
        0b0110 => .{ 3, false },
        0b0010 => .{ 4, false },
        0b1000 => .{ 2, true },
        0b0100 => .{ 3, true },
        0b0000 => .{ 4, true },
        else => return null,
    };
    var v = regs3(raw, if (interleave) (if (load) .ldn else .stn) else (if (load) .ld1 else .st1));
    v.size = @intCast(bits(raw, 11, 10));
    if (interleave and v.size == 3 and !v.q) return null; // LD2-4/ST2-4 .1d is illegal
    v.sh = nregs;
    if (post) {
        if (v.m == 31) {
            v.x = 1;
            v.imm = @as(u64, nregs) * (if (v.q) @as(u64, 16) else 8);
        } else v.x = 2;
    }
    return v;
}

/// simd_ldst.single: LD1-LD4/ST1-ST4 (one lane), LD1R-LD4R.
fn single(raw: u32) ?V {
    const post = bit(raw, 23);
    if (!post and bits(raw, 20, 16) != 0) return null;
    const opcode = bits(raw, 15, 13);
    const load = bit(raw, 22);
    var v = regs3(raw, if (load) .ldlane else .stlane);
    const selem: u8 = @intCast((((opcode & 1) << 1) | bits(raw, 21, 21)) + 1);
    const qb: u8 = @intFromBool(v.q);
    const sbit: u8 = @intFromBool(bit(raw, 12));
    const size: u8 = @intCast(bits(raw, 11, 10));
    var index: u8 = 0;
    switch (opcode >> 1) {
        0 => {
            v.size = 0;
            index = (qb << 3) | (sbit << 2) | size;
        },
        1 => {
            if (size & 1 != 0) return null;
            v.size = 1;
            index = (qb << 2) | (sbit << 1) | (size >> 1);
        },
        2 => if (size == 0) {
            v.size = 2;
            index = (qb << 1) | sbit;
        } else {
            if (size != 1 or sbit != 0) return null;
            v.size = 3;
            index = qb;
        },
        else => {
            if (!load or sbit != 0) return null;
            v.k = .ldrep;
            v.size = @intCast(size);
        },
    }
    v.idx[0] = index;
    v.sh = selem;
    if (post) {
        if (v.m == 31) {
            v.x = 1;
            v.imm = @as(u64, selem) << v.size;
        } else v.x = 2;
    }
    return v;
}

fn crypto(raw: u32) ?V {
    var v = regs3(raw, .aese);
    if (raw & 0xff3e_0c00 == 0x4e28_0800) {
        if (bits(raw, 23, 22) != 0) return null;
        v.feat = .aes;
        v.k = switch (bits(raw, 16, 12)) {
            0b00100 => .aese,
            0b00101 => .aesd,
            0b00110 => .aesmc,
            0b00111 => .aesimc,
            else => return null,
        };
        return v;
    }
    if (raw & 0xff20_8c00 == 0x5e00_0000) {
        if (bits(raw, 23, 22) != 0) return null;
        const op = bits(raw, 14, 12);
        v.feat = if (op < 4) .sha1 else .sha2;
        v.k = switch (op) {
            0 => .sha1c,
            1 => .sha1p,
            2 => .sha1m,
            3 => .sha1su0,
            4 => .sha256h,
            5 => .sha256h2,
            6 => .sha256su1,
            else => return null,
        };
        return v;
    }
    if (raw & 0xff3e_0c00 == 0x5e28_0800) {
        if (bits(raw, 23, 22) != 0) return null;
        switch (bits(raw, 16, 12)) {
            0 => {
                v.k = .sha1h;
                v.feat = .sha1;
            },
            1 => {
                v.k = .sha1su1;
                v.feat = .sha1;
            },
            2 => {
                v.k = .sha256su0;
                v.feat = .sha2;
            },
            else => return null,
        }
        return v;
    }
    if (raw & 0xffe0_b000 == 0xce60_8000) {
        if (bit(raw, 14)) return null;
        v.feat = .sha512;
        v.k = switch (bits(raw, 11, 10)) {
            0 => .sha512h,
            1 => .sha512h2,
            2 => .sha512su1,
            else => .rax1,
        };
        if (v.k == .rax1) v.feat = .sha3;
        return v;
    }
    if (raw & 0xffff_f000 == 0xcec0_8000) {
        if (bits(raw, 11, 10) != 0) return null;
        v.k = .sha512su0;
        v.feat = .sha512;
        return v;
    }
    if (raw & 0xff80_8000 == 0xce00_0000) { // EOR3, BCAX (op0 10: SM3SS1)
        const op0 = bits(raw, 22, 21);
        if (op0 >= 2) return null;
        v.k = if (op0 == 0) .eor3 else .bcax;
        v.sh = @intCast(bits(raw, 14, 10));
        v.feat = .sha3;
        return v;
    }
    if (raw & 0xffe0_0000 == 0xce80_0000) { // XAR
        v.k = .xar;
        v.sh = @intCast(bits(raw, 15, 10));
        v.feat = .sha3;
        return v;
    }
    return null;
}

// ---- saturating forms (FPSR.QC) ------------------------------------------------------

/// The saturating integer forms of simd_arith.zig, simd_shift.zig and
/// simd_long.zig, vector and scalar, with each file's own legality rules:
/// [SU]QADD, [SU]QSUB, SQDMULH, SQRDMULH (three same and by element),
/// SQABS, SQNEG, SQXTN, UQXTN, SQXTUN (2), SQSHL, UQSHL, SQSHLU
/// (immediate), SQ[R]SHRN, UQ[R]SHRN, SQ[R]SHRUN (2), SQDMULL, SQDMLAL,
/// SQDMLSL (three different and by element). The rest (SUQADD, USQADD, the
/// shifts by register) stays calls.
fn sat(raw: u32) ?V {
    if (bit(raw, 28)) {
        if (raw & 0xdf20_0400 == 0x5e20_0400) return satSame(raw, true);
        if (raw & 0xdf3e_0c00 == 0x5e20_0800) return satMisc(raw, true);
        if (raw & 0xdf20_0c00 == 0x5e20_0000) return satLong(raw, true);
        if (raw & 0xdf80_0400 == 0x5f00_0400) return satShift(raw, true);
        if (raw & 0xdf00_0400 == 0x5f00_0000) return satElem(raw, true);
        return null;
    }
    if (raw & 0x9f20_0400 == 0x0e20_0400) return satSame(raw, false);
    if (raw & 0x9f3e_0c00 == 0x0e20_0800) return satMisc(raw, false);
    if (raw & 0x9f20_0c00 == 0x0e20_0000) return satLong(raw, false);
    if (raw & 0x9f80_0400 == 0x0f00_0400) return satShift(raw, false);
    if (raw & 0x9f00_0400 == 0x0f00_0000) return satElem(raw, false);
    return null;
}

fn lowOnes(n: u32) u64 {
    return if (n >= 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(n)) - 1;
}
/// The active lanes of a same-size form (`Kind.qaddsub`): scalar one
/// element of v.size, Q = 0 the low half; null for the reserved .1D.
fn satLanes(v: *V, sc: bool) bool {
    v.imm = ~@as(u64, 0);
    if (sc) {
        v.q = false;
        v.imm = lowOnes(@as(u32, 8) << v.size);
    } else if (v.size == 3 and !v.q) return false;
    return true;
}

/// simd_arith.threeSame: [SU]QADD, [SU]QSUB (every size), SQDMULH,
/// SQRDMULH (H, S).
fn satSame(raw: u32, sc: bool) ?V {
    var v = regs3(raw, .qaddsub);
    const u = bit(raw, 29);
    switch (bits(raw, 15, 11)) {
        0b00001 => v.x = @intFromBool(u),
        0b00101 => v.x = 2 | @as(u8, @intFromBool(u)),
        0b10110 => {
            if (v.size == 0 or v.size == 3) return null;
            v.k = .qdmulh;
            v.x = @intFromBool(u);
        },
        else => return null,
    }
    return if (satLanes(&v, sc)) v else null;
}

/// simd_arith.twoRegMisc / scalarTwoRegMisc: SQABS, SQNEG (every size),
/// SQXTN, UQXTN, SQXTUN (2) (not XTN).
fn satMisc(raw: u32, sc: bool) ?V {
    var v = regs3(raw, .qabsneg);
    const u = bit(raw, 29);
    switch (bits(raw, 16, 12)) {
        0b00111 => {
            v.x = @intFromBool(u);
            return if (satLanes(&v, sc)) v else null;
        },
        0b10010, 0b10100 => {
            const xtun = bits(raw, 16, 12) == 0b10010;
            if (v.size == 3 or (xtun and !u)) return null;
            v.k = .qnarrow;
            // source signed (bit 0) except UQXTN; result signed (bit 1): SQXTN
            v.x = if (xtun) 1 else if (u) 0 else 3;
            satNarrow(&v, sc);
            return v;
        },
        else => return null,
    }
}

/// The narrowing forms' scalar bit, active wide element and packing.
fn satNarrow(v: *V, sc: bool) void {
    if (sc) {
        v.x |= 8;
        v.q = false;
        v.imm = lowOnes(@as(u32, 16) << v.size);
    } else narrowIdx(v);
}

/// simd_shift.shiftImm: SQSHLU, SQSHL, UQSHL (immediate; every size, the
/// vector .1D reserved), SQ[R]SHRUN, SQ[R]SHRN, UQ[R]SHRN (2) (not
/// [R]SHRN).
fn satShift(raw: u32, sc: bool) ?V {
    var v = regs3(raw, .qshli);
    const u = bit(raw, 29);
    const immh = bits(raw, 22, 19);
    if (immh == 0) return null;
    const opcode = bits(raw, 15, 11);
    v.size = @intCast(31 - @clz(immh));
    const esize: u32 = @as(u32, 8) << v.size;
    const immhb = bits(raw, 22, 16);
    switch (opcode) {
        0b01100, 0b01110 => {
            if (opcode == 0b01100 and !u) return null;
            v.x = if (opcode == 0b01100) 2 else @intFromBool(u);
            v.sh = @intCast(immhb - esize);
            return if (satLanes(&v, sc)) v else null;
        },
        0b10000...0b10011 => {
            if (v.size == 3) return null;
            const shrun = opcode >> 1 == 0b1000; // U = 0: [R]SHRN
            if (shrun and !u) return null;
            v.k = .qnarrow;
            v.sh = @intCast(2 * esize - immhb);
            const signs: u8 = if (shrun) 1 else if (u) 0 else 3;
            v.x = signs | (if (opcode & 1 != 0) @as(u8, 4) else 0);
            satNarrow(&v, sc);
            return v;
        },
        else => return null,
    }
}

/// simd_long.threeDiff: SQDMLAL, SQDMLSL, SQDMULL (H, S; vector and
/// scalar).
fn satLong(raw: u32, sc: bool) ?V {
    var v = regs3(raw, .qdmull);
    if (bit(raw, 29) or v.size == 0 or v.size == 3) return null;
    v.x = switch (bits(raw, 15, 12)) {
        0b1101 => 0,
        0b1001 => 1,
        0b1011 => 2,
        else => return null,
    };
    satWide(&v, sc);
    return v;
}

/// The long forms' half (code) and active lanes: the vector writes every
/// wide lane, the scalar one.
fn satWide(v: *V, sc: bool) void {
    v.code = @intFromBool(v.q and !sc);
    v.q = !sc;
    v.imm = lowOnes(@as(u32, 16) << v.size);
}

/// simd_long.indexed: SQDMULL, SQDMLAL, SQDMLSL, SQDMULH, SQRDMULH by
/// element (H: Vm in V0..V15), vector and scalar.
fn satElem(raw: u32, sc: bool) ?V {
    var v = regs3(raw, .qdmull);
    if (bit(raw, 29)) return null; // SQRDMLAH (v8.1) and unallocated
    const long = switch (bits(raw, 15, 12)) {
        0b1011 => blk: {
            v.x = 0;
            break :blk true;
        },
        0b0011 => blk: {
            v.x = 1;
            break :blk true;
        },
        0b0111 => blk: {
            v.x = 2;
            break :blk true;
        },
        0b1100, 0b1101 => blk: {
            v.k = .qdmulh;
            v.x = @intFromBool(bits(raw, 15, 12) == 0b1101);
            break :blk false;
        },
        else => return null,
    };
    const h: u8 = @intFromBool(bit(raw, 11));
    const l: u8 = @intFromBool(bit(raw, 21));
    const index: u8 = switch (v.size) {
        1 => blk: {
            v.m = @intCast(bits(raw, 19, 16));
            break :blk (h << 2) | (l << 1) | @intFromBool(bit(raw, 20));
        },
        2 => (h << 1) | l,
        else => return null,
    };
    const esz = @as(u8, 1) << v.size;
    v.bc = true;
    for (0..16) |i| v.bidx[i] = index * esz + @as(u8, @intCast(i)) % esz;
    if (long) satWide(&v, sc) else _ = satLanes(&v, sc);
    return v;
}

// ---- usage, feature --------------------------------------------------------------

fn vr(r: u8) Use {
    return cm.rd(ops.v0_slot + 2 * (r & 31));
}
fn vw(r: u8) Use {
    return cm.wr(ops.v0_slot + 2 * (r & 31));
}
fn xs(r: u8) u8 {
    return if (r == 31) ops.zr else r;
}

pub fn usage(v: V) Use {
    const nm = vr(v.n).with(vr(v.m));
    return switch (v.k) {
        .bin, .shlreg, .cmtst, .cmhu64, .pair, .pmull, .fp_bin, .fp_addp, .fp_minmax, .fp_cmp, .fcadd => nm.with(vw(v.d)),
        .un, .cmz, .shift, .shll, .across, .paird, .aesmc, .aesimc, .sha1h, .fp_sqrt, .fp_cmp0, .fp_cvtf, .fp_cvtz => vr(v.n).with(vw(v.d)),
        .sra, .ins_shift, .narrow, .aese, .aesd, .sha256su0, .sha1su1, .sha512su0 => vr(v.n).with(vr(v.d)).with(vw(v.d)),
        .bsl, .long, .mla, .dot, .fp_mla, .fcmla, .sha1c, .sha1p, .sha1m, .sha1su0, .sha256h, .sha256h2, .sha256su1, .sha512h, .sha512h2, .sha512su1 => nm.with(vr(v.d)).with(vw(v.d)),
        .shuf => (switch (v.x) {
            0 => nm,
            1, 3 => vr(v.n),
            else => vr(v.n).with(vr(v.d)),
        }).with(vw(v.d)),
        .tbl => blk: {
            var u = vr(v.m).with(vw(v.d));
            if (v.x == 1) u = u.with(vr(v.d));
            for (0..v.sh) |j| u = u.with(vr(v.n + @as(u8, @intCast(j))));
            break :blk u;
        },
        .immlog => vr(v.d).with(vw(v.d)),
        .qaddsub, .qdmulh, .rax1, .xar => nm.with(vw(v.d)),
        .qabsneg, .qshli => vr(v.n).with(vw(v.d)),
        .qnarrow => (if (v.q) vr(v.n).with(vr(v.d)) else vr(v.n)).with(vw(v.d)),
        .qdmull => (if (v.x != 0) nm.with(vr(v.d)) else nm).with(vw(v.d)),
        .eor3, .bcax => nm.with(vr(v.sh)).with(vw(v.d)),
        .fp_rint, .fp_cvti, .fp_cvtf2, .fp_cvtl, .fp_across => vr(v.n).with(vw(v.d)),
        .fp_cvtn => (if (v.q) vr(v.n).with(vr(v.d)) else vr(v.n)).with(vw(v.d)),
        .smov => vr(v.n).with(cm.wr(xs(v.d))),
        .insx => cm.rd(xs(v.n)).with(vr(v.d)).with(vw(v.d)),
        .ldpv, .stpv => blk: {
            var u = cm.rd(v.n);
            if (v.x == 1 or v.x == 3) u = u.with(cm.wr(v.n));
            break :blk u.with(if (v.k == .ldpv) vw(v.d).with(vw(v.m)) else vr(v.d).with(vr(v.m)));
        },
        .ld1, .st1, .ldn, .stn, .ldlane, .stlane, .ldrep => blk: {
            var u = cm.rd(v.n); // Rn = 31 is SP (slot 31)
            if (v.x != 0) u = u.with(cm.wr(v.n));
            if (v.x == 2) u = u.with(cm.rd(v.m));
            for (0..v.sh) |j| {
                const t = v.d + @as(u8, @intCast(j));
                u = u.with(switch (v.k) {
                    .ld1, .ldn, .ldrep => vw(t),
                    .ldlane => vr(t).with(vw(t)),
                    else => vr(t),
                });
            }
            break :blk u;
        },
        .addlv, .clz, .rbit => vr(v.n).with(vw(v.d)),
        .halve, .pmul => nm.with(vw(v.d)),
        .addlp => (if (v.x & 2 != 0) vr(v.n).with(vr(v.d)) else vr(v.n)).with(vw(v.d)),
        .abd, .abdl => (if (v.x & 2 != 0) nm.with(vr(v.d)) else nm).with(vw(v.d)),
        .rshr => vr(v.n).with(vw(v.d)),
        .rsra, .rshrn => vr(v.n).with(vr(v.d)).with(vw(v.d)),
        .hnarrow => nm.with(vr(v.d)).with(vw(v.d)),
        .urhadd32, .shlreg_bh, .rshlreg => nm.with(vw(v.d)),
        .mul8 => if (v.x == 0) nm.with(vw(v.d)) else nm.with(vr(v.d)).with(vw(v.d)),
    };
}

/// The op's feature is implemented and on (kw_set_isa) for e's CPU; else
/// the interpreter runs it (and raises ILLEGAL).
pub fn enabled(e: *Emit, v: V) bool {
    if (!e.simd) return false;
    // Exact IEEE-754 FCMLA requires fused relaxed_madd (`jc.fma_ok`); under
    // opt-in `cap_fast_fp` (fp_level == 3) unfused mul+add is allowed.
    if (v.k == .fcmla and !jc.fma_ok and (if (comptime jc.ir_only) !e.fast_fp else e.x.fp_level != 3)) return false;
    const f = v.feat orelse return true;
    return c.implemented & c.featureBit(f) != 0 and e.cpu().priv.a64.isa & c.featureBit(f) != 0;
}

// ---- emission helpers ---------------------------------------------------------------

fn k128(e: *Emit, lo: u64, hi: u64) void {
    e.vop(cm.S.v128_const);
    for (0..8) |i| e.op(@truncate(lo >> @intCast(8 * i)));
    for (0..8) |i| e.op(@truncate(hi >> @intCast(8 * i)));
}
fn k32x4(e: *Emit, x: u32) void {
    const p: u64 = (@as(u64, x) << 32) | x;
    k128(e, p, p);
}
fn k64x2(e: *Emit, x: u64) void {
    k128(e, x, x);
}
fn shuffle(e: *Emit, idx: [16]u8) void {
    e.vop(cm.S.i8x16_shuffle);
    for (idx) |b| e.op(b);
}
fn get(e: *Emit, r: u8) void {
    cm.getV(e, r & 31);
}
/// Push Vm, or for a by-element op its element broadcast.
fn getM(e: *Emit, v: V) void {
    get(e, v.m);
    if (!v.bc) return;
    get(e, v.m);
    shuffle(e, v.bidx);
}
/// Whether op `o` can clobber `l_aes` / `l_bc` (`l_q + 7`) or alter control flow.
fn clobbersBc(o: ops.Op, m_bit: u32) bool {
    const fam = jit.family(o.h);
    if (fam == .branch) return true;
    const u = jit.usage(o);
    if (u.vwrite & m_bit != 0) return true;
    if (fam != .none) return false;
    if (@import("generic.zig").decode(o.aux()) != null) return false;
    const w = decode(@truncate(o.aux())) orelse return true;
    return switch (w.k) {
        .aese, .aesd => true,
        .fp_mla => !jc.fma_ok,
        else => false,
    };
}
/// Whether the in-block by-element broadcast cache (`l_bc = l_q + 7`) still
/// holds `(v.m, v.bidx)` at `at.k`.
fn canReuseBc(e: *const Emit, v: V, at: At) bool {
    const vx = &e.x.vec;
    if (!v.bc or vx.seg.on or vx.pend != no_pend) return false;
    const mr = v.m & 31;
    if (vx.bc_reg != mr or vx.bc_k >= at.k or at.k >= e.x.member.len) return false;
    if (!std.mem.eql(u8, &vx.bc_bidx, &v.bidx)) return false;
    if (e.x.lm.active and e.x.lm.map[l_aes] == 0xffff) return false;
    const m_bit = @as(u32, 1) << @intCast(mr);
    for (e.x.member[vx.bc_k + 1 .. at.k]) |o| {
        if (clobbersBc(o, m_bit)) return false;
    }
    return true;
}
/// Look ahead to check if another op in this straight-line run reuses the same
/// by-element broadcast `(v.m, v.bidx)` before `v.m` or `l_bc` is clobbered.
fn shouldCacheBc(e: *const Emit, v: V, at: At) bool {
    const vx = &e.x.vec;
    if (!v.bc or vx.seg.on or vx.pend != no_pend) return false;
    if (at.k + 1 >= e.x.member.len) return false;
    if (e.x.lm.active and e.x.lm.map[l_aes] == 0xffff) return false;
    const mr = v.m & 31;
    const m_bit = @as(u32, 1) << @intCast(mr);
    const lim = @min(e.x.member.len, at.k + 12);
    for (e.x.member[at.k + 1 .. lim]) |o| {
        if (jit.family(o.h) == .none) {
            if (decode(@truncate(o.aux()))) |w| {
                if (w.bc and (w.m & 31) == mr and std.mem.eql(u8, &w.bidx, &v.bidx)) return true;
            }
        }
        if (clobbersBc(o, m_bit)) return false;
    }
    return false;
}
/// Push Vm (or its broadcast), caching repeated by-element broadcasts in
/// `l_bc` (`l_q + 7`) across consecutive SDOT / FMLA / FMUL / MLA / MUL ops.
fn getMAt(e: *Emit, v: V, at: At) void {
    if (!v.bc) {
        get(e, v.m);
        return;
    }
    if (canReuseBc(e, v, at)) {
        e.get(l_aes);
        return;
    }
    getM(e, v);
    if (shouldCacheBc(e, v, at)) {
        e.tee(l_aes);
        e.x.vec.bc_k = at.k;
        e.x.vec.bc_reg = v.m & 31;
        e.x.vec.bc_bidx = v.bidx;
    }
}
/// Pack the low (`high == false`) or high (`high == true`) halves of wide lanes
/// in `src_loc` into `Vd` using native ARM64 `uzp1`/`uzp2` + `setV64` (Q = 0)
/// or `uzp1`/`uzp2` + `zip1.2d` (Q = 1), avoiding `v128.const 0` and `tbl2`.
fn emitNarrowPack(e: *Emit, v: V, src_loc: u32, high: bool) void {
    const esz = @as(u8, 1) << v.size;
    const off: u8 = if (high) esz else 0;
    var uzp_idx: [16]u8 = undefined;
    for (0..8) |j| {
        const b: u8 = @intCast(j);
        const src = (b / esz) * 2 * esz + off + (b % esz);
        uzp_idx[j] = src;
        uzp_idx[8 + j] = 16 + src;
    }
    if (v.q) {
        get(e, v.d);
        e.get(src_loc);
        e.get(src_loc);
        shuffle(e, uzp_idx);
        shuffle(e, .{ 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23 });
        cm.setV(e, v.d);
    } else {
        e.get(src_loc);
        e.get(src_loc);
        shuffle(e, uzp_idx);
        cm.setV64(e, v.d);
    }
}
/// Gather the even or odd operands of Vn's pairs followed by Vm's. For
/// Q = 0, repeat the active lanes in the upper half so guards ignore
/// the source high halves. The destination clears its own upper half.
fn pairOperand(e: *Emit, v: V, odd: u8) void {
    const esz = @as(u8, 1) << v.size;
    const lanes = (if (v.q) @as(u8, 16) else 8) / esz;
    var idx: [16]u8 = undefined;
    for (&idx, 0..) |*b, i| {
        const lane: u8 = @intCast((i / esz) % lanes);
        const byte: u8 = @intCast(i % esz);
        const src = if (lane < lanes / 2)
            (2 * lane + odd) * esz
        else
            16 + (2 * (lane - lanes / 2) + odd) * esz;
        b.* = src + byte;
    }
    get(e, v.n);
    get(e, v.m);
    shuffle(e, idx);
}

fn vop(e: *Emit, code: u16) void {
    std.debug.assert(code != none);
    e.vop(code);
}

/// Emit `i8x16.relaxed_swizzle` when Relaxed-SIMD is enabled (`jc.fma_ok`) and
/// indices are statically proven in `0..15`, else exact `i8x16.swizzle`.
fn emitSwizzleInRange(e: *Emit) void {
    vop(e, if (jc.fma_ok) i8x16_relaxed_swizzle else i8x16_swizzle);
}

/// Emit `i*x*.relaxed_laneselect` when Relaxed-SIMD is enabled (`jc.fma_ok`)
/// and the mask is statically guaranteed all-0s/all-1s per lane of size `z`,
/// else exact `v128.bitselect`.
fn emitLaneSelect(e: *Emit, z: u2) void {
    vop(e, if (jc.fma_ok) op_relaxed_laneselect[z] else v128_bitselect);
}

/// Map `f32x4/f64x2.min/max` to `relaxed_min/max` under `CAP_FAST_FP` + `CAP_FMA`.
fn fpMinmaxCode(code: u16) u16 {
    if (!jc.fma_ok) return code;
    return switch (code) {
        cm.S.f32x4_min => f32x4_relaxed_min,
        cm.S.f32x4_max => f32x4_relaxed_max,
        cm.S.f64x2_min => f64x2_relaxed_min,
        cm.S.f64x2_max => f64x2_relaxed_max,
        else => code,
    };
}

fn isCmpBinCode(code: u16, z: u2) bool {
    return code == op_eq[z] or code == op_gt_s[z] or code == op_ge_s[z] or code == op_gt_u[z] or code == op_ge_u[z];
}

/// If `mask_reg` was produced earlier in the current straight-line member by a
/// vector compare (every lane guaranteed all-0s or all-1s), return its lane size.
fn laneMaskSize(e: *const Emit, at: At, mask_reg: u8) ?u2 {
    if (!jc.fma_ok or at.k == 0 or at.k > e.x.member.len) return null;
    const target = mask_reg & 31;
    const tbit = @as(u32, 1) << @intCast(target);
    const start: usize = if (at.k > 16) at.k - 16 else 0;
    var i = at.k;
    while (i > start) {
        i -= 1;
        const o = e.x.member[i];
        const fam = jit.family(o.h);
        if (fam == .branch) return null;
        const u = jit.usage(o);
        if (u.vwrite & tbit == 0) continue;
        if (fam != .none) return null;
        const w = decode(@truncate(o.aux())) orelse return null;
        if ((w.d & 31) != target) return null;
        return switch (w.k) {
            .cmtst, .cmhu64, .cmz, .fp_cmp, .fp_cmp0 => w.size,
            .bin => if (isCmpBinCode(w.code, w.size)) w.size else null,
            else => null,
        };
    }
    return null;
}

/// True iff `idx_reg` was produced earlier in the current straight-line member
/// with every byte statically in `0..15` (so `i8x16.relaxed_swizzle` is 100%
/// bit-exact on both AArch64 `tbl` and x86 `pshufb`).
fn swizzleIdxInRange(e: *const Emit, at: At, idx_reg: u8) bool {
    if (!jc.fma_ok or at.k == 0 or at.k > e.x.member.len) return false;
    const target = idx_reg & 31;
    const tbit = @as(u32, 1) << @intCast(target);
    const start: usize = if (at.k > 8) at.k - 8 else 0;
    var i = at.k;
    while (i > start) {
        i -= 1;
        const o = e.x.member[i];
        const fam = jit.family(o.h);
        if (fam == .branch) return false;
        const u = jit.usage(o);
        if (u.vwrite & tbit == 0) continue;
        if (fam != .none) return false;
        const w = decode(@truncate(o.aux())) orelse return false;
        if ((w.d & 31) != target) return false;
        return w.k == .shift and w.size == 0 and w.code == op_shr_u[0] and w.sh >= 4;
    }
    return false;
}

fn isMinMaxCode(code: u16, z: u2) bool {
    return code == op_min_u[z] or code == op_max_u[z] or code == op_min_s[z] or code == op_max_s[z];
}

/// Largest lane size `z` (0..3) at which every `(1 << z)`-byte lane of `k`
/// is strictly all-0s or all-1s, or `null` if some byte is neither `0x00`
/// nor `0xff`.
fn constMaskSize(k: u64) ?u2 {
    if (k == 0 or k == ~@as(u64, 0)) return 3;
    const lo32: u32 = @truncate(k);
    const hi32: u32 = @truncate(k >> 32);
    if ((lo32 == 0 or lo32 == 0xffff_ffff) and (hi32 == 0 or hi32 == 0xffff_ffff)) return 2;
    var ok16 = true;
    for (0..4) |i| {
        const h: u16 = @truncate(k >> @intCast(i * 16));
        if (h != 0 and h != 0xffff) {
            ok16 = false;
            break;
        }
    }
    if (ok16) return 1;
    for (0..8) |i| {
        const b: u8 = @truncate(k >> @intCast(i * 8));
        if (b != 0 and b != 0xff) return null;
    }
    return 0;
}

fn clearMaskBits(masks: *[32]?u2, vwrite: u32) void {
    var m = vwrite;
    while (m != 0) {
        const r: u5 = @intCast(@ctz(m));
        masks[r] = null;
        m &= m - 1;
    }
}

/// If `reg` is statically proven at `at.k` to hold a lane-mask across all 128
/// bits (every lane of size `1 << mz` bytes is strictly `0` or all-1s `~0`),
/// return `mz`. Tracks compare producers (`cmeq`/`cmgt`/`cmge`/`cmhi`/`cmhs`/
/// `cmtst`/`cmz`/`fcmeq`/`fcmgt`/`fcmge`/`facge`/`facgt`) and mask-preserving
/// bitwise/vector ops (`and`/`bic`/`orr`/`orn`/`eor`/`not`/`movi`/`bsl`/
/// `min`/`max`/`minp`/`maxp`/`shuf`/`immlog`) since the last branch in the
/// current straight-line member.
fn acrossMaskSize(e: *const Emit, at: At, reg: u8) ?u2 {
    if (at.k == 0 or at.k > e.x.member.len) return null;
    const gen = @import("generic.zig");
    var start: usize = at.k;
    const floor: usize = if (at.k > 32) at.k - 32 else 0;
    while (start > floor) {
        if (jit.family(e.x.member[start - 1].h) == .branch) break;
        start -= 1;
    }
    var masks: [32]?u2 = @splat(null);
    for (e.x.member[start..at.k]) |o| {
        const fam = jit.family(o.h);
        if (fam == .branch) {
            masks = @splat(null);
            continue;
        }
        if (fam != .none) {
            clearMaskBits(&masks, jit.usage(o).vwrite);
            continue;
        }
        if (gen.decode(o.aux())) |f| {
            const mn = masks[f.n & 31];
            const mm = masks[f.m & 31];
            clearMaskBits(&masks, gen.usage(f).vwrite);
            switch (f.kind) {
                .movi => masks[f.d & 31] = constMaskSize(f.k),
                .logic => {
                    if (f.n == f.m) {
                        masks[f.d & 31] = switch (f.op) {
                            0, 2 => mn, // AND/ORR Vn, Vn (MOV)
                            else => 3, // BIC/EOR Vn, Vn = 0; ORN Vn, Vn = ~0
                        };
                    } else if (mn != null and mm != null) {
                        masks[f.d & 31] = @min(mn.?, mm.?);
                    }
                },
                else => {},
            }
            continue;
        }
        const w = decode(@truncate(o.aux())) orelse {
            masks = @splat(null);
            continue;
        };
        if (!enabled(@constCast(e), w)) {
            masks = @splat(null);
            continue;
        }
        const mn = masks[w.n & 31];
        const mm = masks[w.m & 31];
        const md = masks[w.d & 31];
        clearMaskBits(&masks, usage(w).vwrite);
        const dst = w.d & 31;
        switch (w.k) {
            .cmtst, .cmhu64, .cmz, .fp_cmp, .fp_cmp0 => masks[dst] = w.size,
            .bin => {
                if (isCmpBinCode(w.code, w.size)) {
                    masks[dst] = w.size;
                } else if (!w.bc and isMinMaxCode(w.code, w.size) and mn != null and mm != null) {
                    masks[dst] = @min(mn.?, mm.?);
                }
            },
            .un => if (w.code == 0) {
                masks[dst] = mn; // NOT / MVN
            },
            .pair => if (isMinMaxCode(w.code, w.size) and mn != null and mm != null) {
                masks[dst] = @min(@min(mn.?, mm.?), w.size);
            },
            .bsl => if (mn != null and mm != null and md != null) {
                masks[dst] = @min(mn.?, @min(mm.?, md.?));
            },
            .shuf => {
                const ok = switch (w.x) {
                    0 => mn != null and mm != null,
                    1, 3 => mn != null,
                    else => md != null and mn != null,
                };
                if (ok) masks[dst] = 0;
            },
            .immlog => if (md != null) {
                if (constMaskSize(w.imm)) |mc| masks[dst] = @min(md.?, mc);
            },
            .across => if (isMinMaxCode(w.code, w.size) and mn != null and mn.? >= w.size) {
                masks[dst] = w.size;
            },
            else => {},
        }
    }
    return masks[reg & 31];
}

/// True iff `Vd` of an unsigned `umaxv`/`uminv` at `at.k` is ONLY tested for
/// zero/non-zero and neither `Vd` nor its scalar extract is ever observed on a
/// non-zero path (nor exposed to any possible trap/exit before overwrite).
fn acrossZeroTestOnly(e: *const Emit, v: V, at: At, lane_mask: u64) bool {
    if (at.k + 1 >= e.x.member.len) return false;
    const gen = @import("generic.zig");
    const vd = v.d & 31;
    const vbit = @as(u32, 1) << @intCast(vd);
    const o1 = e.x.member[at.k + 1];

    // Pattern C2: `umaxv`/`uminv` immediately followed by `cmeq Vd, Vd, #0`
    // (lane size >= v.size), which only depends on `Vd == 0` and overwrites Vd.
    if (jit.family(o1.h) == .none and gen.decode(o1.aux()) == null) {
        if (decode(@truncate(o1.aux()))) |w1| {
            if (enabled(@constCast(e), w1) and w1.k == .cmz and w1.code == op_eq[w1.size] and
                (w1.n & 31) == vd and (w1.d & 31) == vd and w1.size >= v.size)
            {
                return true;
            }
        }
    }

    // Pattern C1: `umaxv`/`uminv` -> `fmov`/`umov Wd, Vd` -> `cbz_x Wd, target`
    // (taken iff 0 -> both Vd=0 and Wd=0 are bit-exact!) -> straight-line kill
    // of both Vd and Wd before any read, branch, memory op, or trap/call.
    if (at.k + 3 >= e.x.member.len) return false;
    if (jit.family(o1.h) != .none) return false;
    const f1 = gen.decode(o1.aux()) orelse return false;
    if (f1.kind != .to_x or (f1.n & 31) != vd or f1.h != 0 or f1.shift != 0 or f1.mask < lane_mask or f1.d >= 31) {
        return false;
    }
    const o2 = e.x.member[at.k + 2];
    if (o2.h != .cbz_x or o2.d != 0 or o2.a != f1.d) return false;

    const wbit = @as(u32, 1) << @intCast(f1.d);
    var need_vd = true;
    var need_wd = true;
    for (e.x.member[at.k + 3 ..]) |ok| {
        const fam = jit.family(ok.h);
        switch (fam) {
            .alu, .bits => {},
            .none => {
                if (gen.decode(ok.aux())) |fk| {
                    switch (fk.kind) {
                        .to_x, .from_x, .ins64, .movi, .logic, .dup, .mrs_k, .fmov1, .fimm => {},
                        else => return false,
                    }
                } else if (decode(@truncate(ok.aux()))) |wk| {
                    if (!enabled(@constCast(e), wk)) return false;
                    switch (wk.k) {
                        .bin, .mla, .cmtst, .cmhu64, .bsl, .un, .cmz, .shift, .sra, .ins_shift, .shll, .narrow, .shuf, .tbl, .across, .pair, .paird, .dot, .long, .immlog, .smov, .insx, .addlv, .addlp, .abd, .abdl, .halve, .clz, .rbit, .pmul, .rshr, .rsra, .rshrn, .hnarrow, .mul8, .urhadd32, .shlreg_bh, .shlreg, .rshlreg => {},
                        else => return false,
                    }
                } else return false;
            },
            else => return false,
        }
        const u = jit.usage(ok);
        if (need_vd and (u.vread & vbit) != 0) return false;
        if (need_wd and (u.read & wbit) != 0) return false;
        if ((u.vwrite & vbit) != 0) need_vd = false;
        if ((u.write & wbit) != 0) need_wd = false;
        if (!need_vd and !need_wd) return true;
    }
    return false;
}

/// Emit `Vd = select(mask, 0, any_true / all_true(active_lanes(Vn)))` with
/// upper bits of `Vd` zeroed (9 Wasm ops, 0 `i8x16.shuffle`, 0 scratch locals).
fn emitAcrossBool(e: *Emit, v: V, mask: u64, is_any: bool) void {
    e.k32(0);
    e.vop(i32x4_splat);
    e.k32(@bitCast(@as(u32, @truncate(mask))));
    e.k32(0);
    get(e, v.n);
    if (!v.q) {
        e.k64(if (is_any) 0 else @bitCast(@as(i64, -1)));
        e.vlane(i64x2_replace, 1);
    }
    vop(e, if (is_any) v128_any_true else op_all_true[v.size]);
    e.op(W.select);
    e.vlane(i32x4_replace, 0);
    cm.setV(e, v.d);
}
/// Rotate every 32-bit (64-bit) lane of the v128 in local l right by k.
fn ror(e: *Emit, l: u32, k: u8, wide: bool) void {
    const w: u8 = if (wide) 64 else 32;
    e.get(l);
    e.k32(k);
    e.vop(if (wide) op_shr_u[3] else op_shr_u[2]);
    e.get(l);
    e.k32(w - k);
    e.vop(if (wide) op_shl[3] else op_shl[2]);
    e.vop(v128_or);
}
/// The v128 in local l shifted right (logically) by k in 32/64-bit lanes.
fn shrLanes(e: *Emit, l: u32, k: u8, wide: bool) void {
    e.get(l);
    e.k32(k);
    e.vop(if (wide) op_shr_u[3] else op_shr_u[2]);
}

/// SDOT/UDOT: Vd + sum of 4 byte products per 32-bit lane.
/// Extend the low (and, for Q = 1, high) 8 bytes of Vn and Vm to i16x8,
/// take i32x4.dot_i16x8_s (giving adjacent 2-byte partial sums), then add
/// even and odd 32-bit lanes via uzp1.4s / uzp2.4s shuffles. By-element
/// broadcasts and extends Vm's 4-byte lane once into lq + 2.
const i32x4_relaxed_dot_i8x16_i7x16_add_s: u16 = 0x113;

fn dot(e: *Emit, v: V, at: At) void {
    // Hardware SDOT (1 Wasm op -> 1 aarch64 `sdot` insn!) when host probed exact
    // signed i8*i8 semantics (`cap_sdot`, never Winch/V8/x86).
    if (v.x == 0 and @hasField(Emit, "sdot") and e.sdot) {
        get(e, v.n);
        getMAt(e, v, at);
        get(e, v.d);
        vop(e, i32x4_relaxed_dot_i8x16_i7x16_add_s);
        cm.setVq(e, v.d, v.q);
        return;
    }
    // Fallback (!e.sdot: Winch/V8/x86) & UDOT:
    // i16x8.extmul_{low,high}_i8x16_{s,u} + i32x4.extadd_pairwise_i16x8_{s,u}
    // (smull/umull + saddlp/uaddlp = 4 aarch64 insns vs 10 for extend + dot_i16x8_s!).
    const extmul_lo: u16 = if (v.x == 1) op_extmul[0][2] else op_extmul[0][0];
    const extmul_hi: u16 = if (v.x == 1) op_extmul[0][3] else op_extmul[0][1];
    const extadd_p: u16 = op_extadd[1][v.x];
    const save_bc = v.bc and v.q;
    if (save_bc) {
        getMAt(e, v, at);
        e.set(lq + 2);
    }
    get(e, v.n);
    if (save_bc) e.get(lq + 2) else getMAt(e, v, at);
    vop(e, extmul_lo);
    vop(e, extadd_p);
    e.set(lq);
    if (v.q) {
        get(e, v.n);
        if (save_bc) e.get(lq + 2) else get(e, v.m);
        vop(e, extmul_hi);
        vop(e, extadd_p);
        e.set(lq + 1);
    }
    const hi_loc: u32 = if (v.q) lq + 1 else lq;
    get(e, v.d);
    e.get(lq);
    e.get(hi_loc);
    shuffle(e, .{ 0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27 });
    e.get(lq);
    e.get(hi_loc);
    shuffle(e, .{ 4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31 });
    vop(e, op_add[2]);
    vop(e, op_add[2]);
    cm.setVq(e, v.d, v.q);
}

const lq = cm.l_q;
const lw = cm.l_w;
const lu = cm.l_u;
const lt = cm.l_t;
/// The v128 scratch local that holds a pending AESE/AESD's state (`Ext`).
const l_aes = cm.l_q + cm.n_q - 1;

pub fn emit(e: *Emit, v: V, at: At) void {
    switch (v.k) {
        .bin => {
            get(e, v.n);
            getMAt(e, v, at);
            vop(e, v.code);
            cm.setVq(e, v.d, v.q);
        },
        .mla => {
            get(e, v.d);
            get(e, v.n);
            getMAt(e, v, at);
            vop(e, v.code);
            vop(e, v.code2);
            cm.setVq(e, v.d, v.q);
        },
        .shlreg => shlReg(e, v),
        .cmtst => {
            get(e, v.n);
            get(e, v.m);
            vop(e, v128_and);
            k128(e, 0, 0);
            vop(e, op_ne[v.size]);
            cm.setVq(e, v.d, v.q);
        },
        .cmhu64 => {
            const sign: u64 = 1 << 63;
            get(e, v.n);
            k128(e, sign, sign);
            vop(e, v128_xor);
            get(e, v.m);
            k128(e, sign, sign);
            vop(e, v128_xor);
            vop(e, if (v.x == 1) op_ge_s[3] else op_gt_s[3]);
            cm.setVq(e, v.d, v.q);
        },
        .bsl => {
            // bitselect(a, b, mask) = a & mask | b & ~mask
            const mask_reg: u8 = if (v.x == 0) v.d else v.m;
            switch (v.x) {
                0 => { // BSL: n where d, m elsewhere
                    get(e, v.n);
                    get(e, v.m);
                    get(e, v.d);
                },
                1 => { // BIT: n where m, d elsewhere
                    get(e, v.n);
                    get(e, v.d);
                    get(e, v.m);
                },
                else => { // BIF: d where m, n elsewhere
                    get(e, v.d);
                    get(e, v.n);
                    get(e, v.m);
                },
            }
            if (laneMaskSize(e, at, mask_reg)) |mz| emitLaneSelect(e, mz) else vop(e, v128_bitselect);
            cm.setVq(e, v.d, v.q);
        },
        .un => {
            get(e, v.n);
            vop(e, if (v.code == 0) v128_not else v.code);
            cm.setVq(e, v.d, v.q);
        },
        .cmz => {
            get(e, v.n);
            k128(e, 0, 0);
            vop(e, v.code);
            cm.setVq(e, v.d, v.q);
        },
        .shift => {
            if (v.x == 1) k128(e, 0, 0) else {
                get(e, v.n);
                if (v.sh != 0) {
                    e.k32(v.sh);
                    vop(e, v.code);
                }
            }
            cm.setVq(e, v.d, v.q);
        },
        .sra => {
            get(e, v.d);
            if (v.x != 1) {
                get(e, v.n);
                e.k32(v.sh);
                vop(e, v.code);
                vop(e, v.code2);
            }
            cm.setVq(e, v.d, v.q);
        },
        .ins_shift => {
            if (v.x == 1) get(e, v.d) else {
                get(e, v.n);
                if (v.sh != 0) {
                    e.k32(v.sh);
                    vop(e, v.code);
                }
                get(e, v.d);
                k128(e, v.imm, v.imm);
                vop(e, v128_bitselect);
            }
            cm.setVq(e, v.d, v.q);
        },
        .shll => {
            get(e, v.n);
            vop(e, v.code);
            if (v.sh != 0) {
                e.k32(v.sh);
                vop(e, v.code2);
            }
            cm.setV(e, v.d);
        },
        .narrow => {
            get(e, v.n);
            if (v.sh != 0) {
                e.k32(v.sh);
                vop(e, v.code);
            }
            e.set(lq);
            emitNarrowPack(e, v, lq, false);
        },
        .shuf => {
            switch (v.x) {
                0 => {
                    get(e, v.n);
                    get(e, v.m);
                },
                1 => {
                    get(e, v.n);
                    get(e, v.n);
                },
                2 => {
                    get(e, v.d);
                    get(e, v.n);
                },
                else => {
                    get(e, v.n);
                    k128(e, 0, 0);
                },
            }
            shuffle(e, v.idx);
            cm.setVq(e, v.d, v.q);
        },
        .tbl => {
            const safe_relaxed = v.sh == 1 and swizzleIdxInRange(e, at, v.m);
            for (0..v.sh) |j| {
                get(e, v.n + @as(u8, @intCast(j)));
                get(e, v.m);
                if (j > 0) {
                    const k = c.replicate(16 * @as(u64, j), 8);
                    k128(e, k, k);
                    vop(e, op_sub[0]);
                }
                if (safe_relaxed) emitSwizzleInRange(e) else vop(e, i8x16_swizzle);
                if (j > 0) vop(e, v128_or);
            }
            if (v.x == 1) {
                get(e, v.d);
                get(e, v.m);
                const k = c.replicate(16 * @as(u64, v.sh), 8);
                k128(e, k, k);
                vop(e, i8x16_lt_u);
                emitLaneSelect(e, 0);
            }
            cm.setVq(e, v.d, v.q);
        },
        .across => {
            const mask: u64 = (@as(u64, 1) << (@as(u6, 8) << v.size)) - 1;
            const is_umax = v.code == op_max_u[v.size];
            const is_umin = v.code == op_min_u[v.size];
            const is_smin = v.code == op_min_s[v.size];
            const is_smax = v.code == op_max_s[v.size];
            if (is_umax or is_umin or is_smin or is_smax) {
                const is_any = is_umax or is_smin;
                const mask_exact = if (acrossMaskSize(e, at, v.n)) |mz| mz >= v.size else false;
                if (mask_exact or ((is_umax or is_umin) and acrossZeroTestOnly(e, v, at, mask))) {
                    emitAcrossBool(e, v, mask, is_any);
                    return;
                }
            }
            if (v.code == op_add[v.size] and v.size < 2) {
                // ADDV on B/H lanes: pairwise extending adds wrap identically mod 2^(8<<size).
                get(e, v.n);
                if (!v.q) {
                    k128(e, ~@as(u64, 0), 0);
                    vop(e, v128_and);
                }
                if (v.size == 0) vop(e, op_extadd[0][1]);
                vop(e, op_extadd[1][1]);
                if (v.q) {
                    e.tee(lq);
                    e.get(lq);
                    e.get(lq);
                    shuffle(e, .{ 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7 });
                    vop(e, op_add[2]);
                }
                e.tee(lq);
                e.get(lq);
                e.get(lq);
                shuffle(e, .{ 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3 });
                vop(e, op_add[2]);
                k128(e, mask, 0);
                vop(e, v128_and);
                cm.setV(e, v.d);
                return;
            }
            const esz = @as(u8, 1) << v.size;
            var lanes: u8 = (if (v.q) @as(u8, 16) else 8) / esz;
            get(e, v.n);
            while (lanes > 1) {
                lanes /= 2;
                e.tee(lq);
                e.get(lq);
                e.get(lq);
                var idx: [16]u8 = undefined;
                for (&idx, 0..) |*b, i| b.* = @intCast((i + lanes * esz) % 16);
                shuffle(e, idx);
                vop(e, v.code);
            }
            k128(e, mask, 0);
            vop(e, v128_and);
            cm.setV(e, v.d);
        },
        .pair => {
            pairOperand(e, v, 0);
            pairOperand(e, v, 1);
            vop(e, v.code);
            cm.setVq(e, v.d, v.q);
        },
        .paird => {
            get(e, v.n);
            get(e, v.n);
            get(e, v.n);
            shuffle(e, .{ 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7 });
            vop(e, op_add[3]);
            cm.setV64(e, v.d);
        },
        .dot => dot(e, v, at),
        .long => {
            switch (v.x) {
                0, 1, 2 => {
                    if (v.x != 0) get(e, v.d);
                    get(e, v.n);
                    getMAt(e, v, at);
                    vop(e, v.code);
                    if (v.x != 0) vop(e, v.code2);
                },
                3 => {
                    get(e, v.n);
                    vop(e, v.code);
                    get(e, v.m);
                    vop(e, v.code);
                    vop(e, v.code2);
                },
                else => {
                    get(e, v.n);
                    get(e, v.m);
                    vop(e, v.code);
                    vop(e, v.code2);
                },
            }
            cm.setV(e, v.d);
        },
        .immlog => {
            get(e, v.d);
            k128(e, v.imm, v.imm);
            vop(e, if (v.x == 1) v128_andnot else v128_or);
            cm.setVq(e, v.d, v.q);
        },
        .smov => {
            get(e, v.n);
            e.vlane(v.code, v.sh);
            e.op(if (v.x == 1) W.i64_ext_s else W.i64_ext_u);
            cm.set(e, xs(v.d));
        },
        .insx => {
            get(e, v.d);
            cm.get(e, xs(v.n));
            e.op(W.i32_wrap);
            e.vlane(v.code, v.sh);
            cm.setV(e, v.d);
        },
        .ld1, .st1 => ldst1(e, v, at),
        .ldn, .stn => ldstN(e, v, at),
        .ldlane, .stlane, .ldrep => ldstSingle(e, v, at),
        .ldpv, .stpv => pairEmit(e, v, at),
        .aese, .aesd => {
            // AddRoundKey now; the rest waits for an AESMC/AESIMC (`Ext`).
            e.x.vec.bc_reg = 0xff;
            get(e, v.d);
            get(e, v.n);
            vop(e, v128_xor);
            e.set(l_aes);
            e.x.vec.pend = v.d;
            e.x.vec.dec = v.k == .aesd;
        },
        .aesmc, .aesimc => {
            if (e.x.vec.pend == v.n and v.d == v.n and e.x.vec.dec == (v.k == .aesimc)) {
                // (Inv)SubBytes, (Inv)ShiftRows and (Inv)MixColumns of the
                // pending state: one T-table round.
                e.x.vec.pend = no_pend;
                columns(e, l_aes, if (v.k == .aesimc) tab_td else tab_te, if (v.k == .aesimc) inv_shift_rows else shift_rows);
            } else {
                get(e, v.n);
                e.set(lq);
                columns(e, lq, if (v.k == .aesimc) tab_im else tab_mc, identity);
            }
            cm.setV(e, v.d);
        },
        .pmull => pmull(e, v),
        .sha1h => {
            get(e, v.n);
            e.vlane(i32x4_extract, 0);
            e.k32(30);
            e.op(W.i32_rotl);
            e.op(W.i64_ext_u);
            cm.setScalar(e, ops.v0_slot + 2 * v.d);
        },
        .sha1c, .sha1p, .sha1m => sha1(e, v),
        .sha1su0 => {
            get(e, v.d);
            get(e, v.n);
            shuffle(e, .{ 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 });
            get(e, v.d);
            vop(e, v128_xor);
            get(e, v.m);
            vop(e, v128_xor);
            cm.setV(e, v.d);
        },
        .sha1su1 => {
            // T = d ^ (n >> 32); each word rotated left by 1, the top one
            // also xored with T<31:0> rotated left by 2
            get(e, v.d);
            get(e, v.n);
            k128(e, 0, 0);
            shuffle(e, .{ 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 });
            vop(e, v128_xor);
            e.set(lq);
            ror(e, lq, 31, false);
            e.get(lq);
            k128(e, 0, 0);
            shuffle(e, .{ 16, 17, 18, 19, 16, 17, 18, 19, 16, 17, 18, 19, 0, 1, 2, 3 });
            e.set(lq + 1);
            ror(e, lq + 1, 30, false);
            vop(e, v128_xor);
            cm.setV(e, v.d);
        },
        .sha256h, .sha256h2 => sha256(e, v),
        .sha256su0 => {
            // d + sigma0(n<31:0> : d<127:32>) per word
            get(e, v.d);
            get(e, v.n);
            shuffle(e, .{ 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 });
            e.set(lq);
            get(e, v.d);
            sigmaV(e, lq, .{ 7, 18, 3 }, false);
            vop(e, op_add[2]);
            cm.setV(e, v.d);
        },
        .sha256su1 => {
            // a = d + (m<31:0> : n<127:32>); words 0-1 + sigma1(m<127:64>),
            // words 2-3 + sigma1 of the new words 0-1
            get(e, v.d);
            get(e, v.n);
            get(e, v.m);
            shuffle(e, .{ 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 });
            vop(e, op_add[2]);
            e.set(lq);
            get(e, v.m);
            get(e, v.m);
            shuffle(e, .{ 8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15 });
            e.set(lq + 1);
            e.get(lq);
            sigmaV(e, lq + 1, .{ 17, 19, 10 }, false);
            vop(e, op_add[2]);
            e.set(lq + 2); // words 0-1 right
            e.get(lq + 2);
            e.get(lq + 2);
            shuffle(e, .{ 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7 });
            e.set(lq + 1);
            e.get(lq + 2);
            e.get(lq);
            sigmaV(e, lq + 1, .{ 17, 19, 10 }, false);
            vop(e, op_add[2]); // words 2-3 right
            shuffle(e, .{ 0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 26, 27, 28, 29, 30, 31 });
            cm.setV(e, v.d);
        },
        .sha512h, .sha512h2 => sha512(e, v),
        .sha512su0 => {
            // (w0 + sigma0(w1), w1 + sigma0(x0))
            get(e, v.d);
            get(e, v.n);
            shuffle(e, .{ 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 });
            e.set(lq);
            get(e, v.d);
            sigmaV(e, lq, .{ 1, 8, 7 }, true);
            vop(e, op_add[3]);
            cm.setV(e, v.d);
        },
        .sha512su1 => {
            // d + sigma1(n) + m per lane
            get(e, v.n);
            e.set(lq);
            get(e, v.d);
            sigmaV(e, lq, .{ 19, 61, 6 }, true);
            vop(e, op_add[3]);
            get(e, v.m);
            vop(e, op_add[3]);
            cm.setV(e, v.d);
        },
        .fp_bin, .fp_addp, .fp_mla => {
            if (e.x.vec.seg.on and segCheckable(v)) return segOp(e, v, at);
            if (at.k >= e.x.vec.fp_end and !emitFpRun(e, v, at)) emitFpSingle(e, v, at);
        },
        .fcadd => emitFcadd(e, v, at),
        .fcmla => emitFcmla(e, v, at),
        .fp_minmax => emitFpMinmax(e, v, at),
        .fp_sqrt => emitFpSqrt(e, v, at),
        .fp_cmp => emitFpCmp(e, v, at),
        .fp_cmp0 => emitFpCmp0(e, v, at),
        .fp_cvtf => emitFpCvtf(e, v, at),
        .fp_cvtz => emitFpCvtz(e, v, at),
        .fp_rint => emitFpRint(e, v, at),
        .fp_cvti => emitFpCvti(e, v, at),
        .fp_cvtf2 => emitFpCvtf2(e, v, at),
        .fp_cvtl => emitFpCvtl(e, v, at),
        .fp_cvtn => emitFpCvtn(e, v, at),
        .fp_across => emitFpAcross(e, v, at),
        .qaddsub => emitQaddsub(e, v),
        .qdmulh => emitQdmulh(e, v),
        .qabsneg => emitQabsneg(e, v),
        .qshli => emitQshli(e, v),
        .qnarrow => emitQnarrow(e, v),
        .qdmull => emitQdmull(e, v),
        .eor3, .bcax => {
            get(e, v.n);
            if (v.k == .eor3) {
                get(e, v.m);
                vop(e, v128_xor);
                get(e, v.sh);
            } else {
                get(e, v.m);
                get(e, v.sh);
                vop(e, v128_andnot); // m & ~a
            }
            vop(e, v128_xor);
            cm.setV(e, v.d);
        },
        .rax1 => {
            get(e, v.n);
            get(e, v.m);
            e.k32(1);
            vop(e, op_shl[3]);
            get(e, v.m);
            e.k32(63);
            vop(e, op_shr_u[3]);
            vop(e, v128_or);
            vop(e, v128_xor);
            cm.setV(e, v.d);
        },
        .xar => {
            get(e, v.n);
            get(e, v.m);
            vop(e, v128_xor);
            e.set(lq);
            ror(e, lq, v.sh, true);
            cm.setV(e, v.d);
        },
        .addlv => emitAddlv(e, v),
        .addlp => emitAddlp(e, v),
        .abd, .abdl => emitAbd(e, v),
        .halve => emitHalve(e, v),
        .clz => emitClz(e, v),
        .rbit => emitRbit(e, v),
        .pmul => emitPmul(e, v),
        .rshr, .rsra => {
            if (v.k == .rsra) get(e, v.d);
            get(e, v.n);
            roundShr(e, v.size, v.code, v.sh);
            if (v.k == .rsra) vop(e, v.code2);
            cm.setVq(e, v.d, v.q);
        },
        .rshrn, .hnarrow => {
            if (v.k == .rshrn) {
                get(e, v.n);
                roundShr(e, v.size + 1, v.code, v.sh);
            } else {
                get(e, v.n);
                get(e, v.m);
                vop(e, v.code);
                if (v.x == 1) {
                    k128(e, v.imm, v.imm);
                    vop(e, op_add[v.size + 1]);
                }
            }
            e.set(lq);
            emitNarrowPack(e, v, lq, v.k == .hnarrow);
        },
        .mul8 => {
            if (v.x != 0) get(e, v.d);
            get(e, v.n);
            get(e, v.m);
            vop(e, op_extmul[0][2]);
            get(e, v.n);
            get(e, v.m);
            vop(e, op_extmul[0][3]);
            shuffle(e, .{ 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30 });
            if (v.x != 0) vop(e, if (v.x == 1) op_add[0] else op_sub[0]);
            cm.setVq(e, v.d, v.q);
        },
        .urhadd32 => {
            get(e, v.n);
            get(e, v.m);
            vop(e, v128_or);
            get(e, v.n);
            get(e, v.m);
            vop(e, v128_xor);
            e.k32(1);
            vop(e, op_shr_u[2]);
            vop(e, op_sub[2]);
            cm.setVq(e, v.d, v.q);
        },
        .shlreg_bh => shlRegBH(e, v),
        .rshlreg => rshlReg(e, v),
    }
}

/// The v128 on the stack shifted right by k (1 .. lane width - 1) in lanes
/// of 8 << z bits by code (shr_s or shr_u), rounding: (a >> k) + bit k - 1
/// of a (simd_int.shr with round). Uses lq.
fn roundShr(e: *Emit, z: u2, code: u16, k: u8) void {
    e.tee(lq);
    e.k32(k);
    vop(e, code);
    e.get(lq);
    if (k > 1) {
        e.k32(k - 1);
        vop(e, op_shr_u[z]);
    }
    const one = c.replicate(1, @as(u7, 8) << z);
    k128(e, one, one);
    vop(e, v128_and);
    vop(e, op_add[z]);
}

/// USHL, SSHL, URSHL, SRSHL on B and H lanes (simd_int.shlReg), by count
/// s = the signed low byte of Vm's lane, element size es. A table lookup
/// (swizzle: 0 from index 16 on) gives the multiplier 2^idx (0 for idx in
/// es..15), with idx = s for s >= 0 (0 from es on: the shift's 0) and es -
/// min(-s, es) for s < 0. The product a * 2^idx at twice the width holds
/// a << s in its low half and a >> -s in its high half: logical from the
/// unsigned extending multiply; arithmetic from the signed a times the
/// unsigned multiplier (min(-s, es) = es gives the sign). Rounding adds
/// bit -s - 1 of a, the low half's top bit, and takes min(-s, es + 1):
/// idx -1 has multiplier 0, so a shift past es gives 0.
fn shlRegBH(e: *Emit, v: V) void {
    const z = v.size;
    const h = z == 1;
    const es: u64 = if (h) 16 else 8;
    const signed = v.x & 1 != 0;
    const round = v.x & 2 != 0;
    // lq: the count in every byte of its lane; lq + 1: the lanes with s >= 0
    get(e, v.m);
    if (h) {
        get(e, v.m);
        shuffle(e, .{ 0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14 });
    }
    e.tee(lq);
    k128(e, 0, 0);
    vop(e, op_ge_s[0]);
    e.set(lq + 1);
    // idx (bytewise)
    e.get(lq);
    k64x2(e, c.replicate(es, 8));
    k128(e, 0, 0);
    e.get(lq);
    vop(e, op_sub[0]);
    k64x2(e, c.replicate(es + @intFromBool(round), 8));
    vop(e, op_min_u[0]);
    vop(e, op_sub[0]);
    e.get(lq + 1);
    emitLaneSelect(e, 0);
    e.set(lq + 2);
    // the multiplier
    if (h) {
        k128(e, 0x8040_2010_0804_0201, 0); // low bytes of 2^0 .. 2^15
        e.get(lq + 2);
        vop(e, i8x16_swizzle);
        k128(e, 0, 0x8040_2010_0804_0201); // high bytes
        e.get(lq + 2);
        vop(e, i8x16_swizzle);
        k64x2(e, 0x00ff_00ff_00ff_00ff);
        vop(e, v128_bitselect);
    } else {
        k128(e, 0x8040_2010_0804_0201, 0);
        e.get(lq + 2);
        vop(e, i8x16_swizzle);
    }
    e.set(lq + 2);
    // the products of both halves at twice the width
    for (0..2) |hi| {
        if (signed) {
            get(e, v.n);
            vop(e, op_ext[z][hi]);
            e.get(lq + 2);
            vop(e, op_ext[z][2 + hi]);
            vop(e, op_mul[z + 1]);
        } else {
            get(e, v.n);
            e.get(lq + 2);
            vop(e, op_extmul[z][2 + hi]);
        }
        e.set(lq + 3 + @as(u32, @intCast(hi)));
    }
    // the low halves (left shifts) where s >= 0, else the high halves
    // (right shifts), plus the rounding bit
    const lo_idx: [16]u8 = if (h) .{ 0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29 } else .{ 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30 };
    var hi_idx: [16]u8 = undefined;
    for (&hi_idx, lo_idx) |*b, l| b.* = l + @as(u8, @intCast(es / 8));
    e.get(lq + 3);
    e.get(lq + 4);
    shuffle(e, lo_idx);
    e.tee(lq + 2);
    e.get(lq + 3);
    e.get(lq + 4);
    shuffle(e, hi_idx);
    if (round) {
        e.get(lq + 2);
        e.k32(@intCast(es - 1));
        vop(e, op_shr_u[z]);
        vop(e, op_add[z]);
    }
    e.get(lq + 1);
    emitLaneSelect(e, z);
    cm.setVq(e, v.d, v.q);
}

/// URSHL, SRSHL lane by lane, as `shlReg` but rounding right shifts
/// (simd_int.shr with round): by n = -s, (a >> n) + bit n - 1 of a, on a
/// zero- or sign-extended to i64. Signed: both shift counts clamped to 63
/// (the sign from there on); unsigned: 0 where a count reaches 64.
fn rshlReg(e: *Emit, v: V) void {
    const d64 = v.size == 3;
    const lanes: u8 = if (d64) (if (v.q) 2 else 1) else (if (v.q) 4 else 2);
    const es: u64 = if (d64) 64 else 32;
    const signed = v.x == 1;
    for (0..lanes) |i| {
        const li: u8 = @intCast(i);
        get(e, v.n);
        if (d64) e.vlane(cm.S.i64x2_extract_lane, li) else {
            e.vlane(cm.S.i32x4_extract_lane, li);
            e.op(if (signed) W.i64_ext_s else W.i64_ext_u);
        }
        e.set(lu); // a
        get(e, v.m);
        if (d64) {
            e.vlane(cm.S.i64x2_extract_lane, li);
            e.op(0xc2); // i64.extend8_s
        } else {
            e.vlane(cm.S.i32x4_extract_lane, li);
            e.op(0xc0); // i32.extend8_s
            e.op(W.i64_ext_s);
        }
        e.set(lu + 1); // s
        // left: s < es ? a << s : 0
        e.get(lu);
        e.get(lu + 1);
        e.op(W.i64_shl);
        e.k64(0);
        e.get(lu + 1);
        e.k64(es);
        e.op(W.i64_lt_s);
        e.op(W.select);
        // right, by n = -s (1..128): a >> n
        e.k64(0);
        e.get(lu + 1);
        e.op(W.i64_sub);
        e.set(lu + 2);
        e.get(lu);
        if (signed) {
            minCount(e, lu + 2, 0);
            e.op(W.i64_shr_s);
        } else {
            e.get(lu + 2);
            e.op(W.i64_shr_u);
            e.k64(0);
            e.get(lu + 2);
            e.k64(64);
            e.op(W.i64_lt_s);
            e.op(W.select);
        }
        // + bit n - 1
        e.get(lu);
        if (signed) minCount(e, lu + 2, 1) else {
            e.get(lu + 2);
            e.k64(1);
            e.op(W.i64_sub);
        }
        e.op(W.i64_shr_u);
        e.k64(1);
        e.op(W.i64_and);
        if (!signed) {
            e.k64(0);
            e.get(lu + 2);
            e.k64(65);
            e.op(W.i64_lt_s);
            e.op(W.select);
        }
        e.op(W.i64_add);
        e.get(lu + 1);
        e.k64(0);
        e.op(W.i64_ge_s);
        e.op(W.select);
        if (d64) {
            if (i == 0) e.vop(cm.S.i64x2_splat) else e.vlane(cm.S.i64x2_replace_lane, li);
        } else {
            e.op(W.i32_wrap);
            if (i == 0) e.vop(cm.S.i32x4_splat) else e.vlane(cm.S.i32x4_replace_lane, li);
        }
    }
    cm.setVq(e, v.d, v.q);
}
/// Push min(local l - k, 63) (l: an i64 count 1..128).
fn minCount(e: *Emit, l: u32, k: u64) void {
    e.get(l);
    if (k != 0) {
        e.k64(k);
        e.op(W.i64_sub);
    }
    e.k64(63);
    e.get(l);
    e.k64(63 + k);
    e.op(W.i64_lt_s);
    e.op(W.select);
}

// ---- integer extras: long sums, absolute differences, halving, bit counts ----------

/// i16x8.extadd_pairwise_i8x16 and i32x4.extadd_pairwise_i16x8 (s, u) by
/// the narrow element size.
const op_extadd = [2][2]u16{ .{ 0x7c, 0x7d }, .{ 0x7e, 0x7f } };

/// Push the 128-bit constant with x in every lane of 8 << z bits.
fn kLanes(e: *Emit, x: u64, z: u2) void {
    const r = c.replicate(x, @as(u7, 8) << z);
    k128(e, r, r);
}

/// UADDLV, SADDLV: B and H lanes summed by pairwise extending adds into
/// i32x4 (no overflow), then halving shuffles; S lanes (Q = 1 only) as two
/// i64x2 extensions. Q = 0 zeroes the upper half first.
fn emitAddlv(e: *Emit, v: V) void {
    const s: usize = @intFromBool(v.x & 1 == 0); // extadd/ext index: 0 signed, 1 unsigned
    get(e, v.n);
    if (!v.q) {
        k128(e, ~@as(u64, 0), 0);
        vop(e, v128_and);
    }
    if (v.size == 2) {
        e.set(lq);
        e.get(lq);
        vop(e, op_ext[2][2 * s]);
        e.get(lq);
        vop(e, op_ext[2][2 * s + 1]);
        vop(e, op_add[3]);
        e.set(lq);
        e.get(lq);
        e.vlane(i64x2_extract, 0);
        e.get(lq);
        e.vlane(i64x2_extract, 1);
        e.op(W.i64_add);
    } else {
        if (v.size == 0) vop(e, op_extadd[0][s]);
        vop(e, op_extadd[1][s]);
        for ([2]u8{ 8, 4 }) |sh| {
            e.set(lq);
            e.get(lq);
            e.get(lq);
            e.get(lq);
            var idx: [16]u8 = undefined;
            for (&idx, 0..) |*b, i| b.* = @intCast((i + sh) % 16);
            shuffle(e, idx);
            vop(e, op_add[2]);
        }
        e.vlane(i32x4_extract, 0);
        if (v.size == 0) {
            e.k32(0xffff);
            e.op(W.i32_and);
        }
        e.op(W.i64_ext_u);
    }
    cm.setScalar(e, ops.v0_slot + 2 * v.d);
}

/// [SU]ADDLP, [SU]ADALP: extadd_pairwise for B and H; S pairs in i64 lanes
/// as the low word extended plus the high word shifted down.
fn emitAddlp(e: *Emit, v: V) void {
    const signed = v.x & 1 != 0;
    const acc = v.x & 2 != 0;
    if (acc) get(e, v.d);
    get(e, v.n);
    if (v.size < 2) vop(e, op_extadd[v.size][@intFromBool(!signed)]) else {
        e.set(lq);
        e.get(lq);
        if (signed) {
            e.k32(32);
            vop(e, op_shl[3]);
            e.k32(32);
            vop(e, op_shr_s[3]);
        } else {
            k64x2(e, 0xffff_ffff);
            vop(e, v128_and);
        }
        e.get(lq);
        e.k32(32);
        vop(e, if (signed) op_shr_s[3] else op_shr_u[3]);
        vop(e, op_add[3]);
    }
    if (acc) vop(e, op_add[@as(usize, v.size) + 1]);
    cm.setVq(e, v.d, v.q);
}

/// [SU]ABD, [SU]ABA: max(n, m) - min(n, m) (its exact value fits the lane
/// unsigned); the long forms zero-extend the half q of that.
fn emitAbd(e: *Emit, v: V) void {
    const z = v.size;
    const signed = v.x & 1 != 0;
    const acc = v.x & 2 != 0;
    if (acc) get(e, v.d);
    get(e, v.n);
    get(e, v.m);
    vop(e, if (signed) op_max_s[z] else op_max_u[z]);
    get(e, v.n);
    get(e, v.m);
    vop(e, if (signed) op_min_s[z] else op_min_u[z]);
    vop(e, op_sub[z]);
    if (v.k == .abdl) {
        vop(e, op_ext[z][@as(usize, @intFromBool(v.q)) + 2]);
        if (acc) vop(e, op_add[@as(usize, z) + 1]);
        cm.setV(e, v.d);
        return;
    }
    if (acc) vop(e, op_add[z]);
    cm.setVq(e, v.d, v.q);
}

/// Halving adds and subtractions without overflow (Hacker's Delight 2-5):
/// floor((a + b) / 2) = (a & b) + ((a ^ b) >> 1), ceil = (a | b) - ((a ^ b)
/// >> 1), floor((a - b) / 2) = ((a ^ b) >> 1) - (~a & b), the shift
/// arithmetic for the signed forms.
fn emitHalve(e: *Emit, v: V) void {
    const z = v.size;
    if (v.x != 2) {
        get(e, v.n);
        get(e, v.m);
        vop(e, if (v.x == 0) v128_and else v128_or);
    }
    get(e, v.n);
    get(e, v.m);
    vop(e, v128_xor);
    e.k32(1);
    vop(e, v.code);
    if (v.x == 2) {
        get(e, v.m);
        get(e, v.n);
        vop(e, v128_andnot); // m & ~n
    }
    vop(e, if (v.x == 0) op_add[z] else op_sub[z]);
    cm.setVq(e, v.d, v.q);
}

/// clz of each 4-bit value (4 for 0), and each 4-bit value reversed (low and pre-shifted high nibbles).
const clz4_tab: [2]u64 = .{ 0x0101_0101_0202_0304, 0 };
const rev4_tab: [2]u64 = .{ 0x0e06_0a02_0c04_0800, 0x0f07_0b03_0d05_0901 };
const rev4_hi_tab: [2]u64 = .{ 0xe060_a020_c040_8000, 0xf070_b030_d050_9010 };

/// CLZ: per byte from the nibbles (clz4(hi), plus clz4(lo) where hi is 0),
/// then twice as wide from the two halves (hi, plus lo where hi is the half
/// width) up to the element size. CLS: clz(a ^ (a >> 1, arithmetic)) - 1.
fn emitClz(e: *Emit, v: V) void {
    const z = v.size;
    get(e, v.n);
    if (v.x == 1) {
        e.set(lq);
        e.get(lq);
        e.get(lq);
        e.k32(1);
        vop(e, op_shr_s[z]);
        vop(e, v128_xor);
    }
    e.set(lq);
    k128(e, clz4_tab[0], clz4_tab[1]);
    e.get(lq);
    e.k32(4);
    vop(e, op_shr_u[0]);
    emitSwizzleInRange(e);
    e.set(lq + 1); // clz of the high nibbles
    k128(e, clz4_tab[0], clz4_tab[1]);
    e.get(lq);
    kLanes(e, 0x0f, 0);
    vop(e, v128_and);
    emitSwizzleInRange(e);
    e.get(lq + 1);
    kLanes(e, 4, 0);
    vop(e, op_eq[0]);
    vop(e, v128_and);
    e.get(lq + 1);
    vop(e, op_add[0]);
    var w: u2 = 1;
    while (w <= z) : (w += 1) {
        const half: u8 = @as(u8, 4) << w; // the narrower width in bits
        e.set(lq);
        e.get(lq);
        e.k32(half);
        vop(e, op_shr_u[w]);
        e.set(lq + 1); // the high half's count
        e.get(lq);
        kLanes(e, (@as(u64, 1) << @intCast(half)) - 1, w);
        vop(e, v128_and);
        e.get(lq + 1);
        kLanes(e, half, w);
        vop(e, op_eq[w]);
        vop(e, v128_and);
        e.get(lq + 1);
        vop(e, op_add[w]);
    }
    if (v.x == 1) {
        kLanes(e, 1, z);
        vop(e, op_sub[z]);
    }
    cm.setVq(e, v.d, v.q);
}

/// RBIT: each byte's nibbles reversed by dual pre-shifted LUTs (no i8x16.shl).
fn emitRbit(e: *Emit, v: V) void {
    get(e, v.n);
    e.set(lq);
    k128(e, rev4_hi_tab[0], rev4_hi_tab[1]);
    e.get(lq);
    kLanes(e, 0x0f, 0);
    vop(e, v128_and);
    emitSwizzleInRange(e);
    k128(e, rev4_tab[0], rev4_tab[1]);
    e.get(lq);
    e.k32(4);
    vop(e, op_shr_u[0]);
    emitSwizzleInRange(e);
    vop(e, v128_or);
    cm.setVq(e, v.d, v.q);
}

/// PMUL (bytes): XOR of n << i where bit i of m is set, the bit broadcast
/// over its byte by shifting it to the top and back (arithmetic).
fn emitPmul(e: *Emit, v: V) void {
    for (0..8) |i| {
        const k: i32 = @intCast(i);
        get(e, v.n);
        if (k != 0) {
            e.k32(k);
            vop(e, op_shl[0]);
        }
        get(e, v.m);
        if (k != 7) {
            e.k32(7 - k);
            vop(e, op_shl[0]);
        }
        e.k32(7);
        vop(e, op_shr_s[0]);
        vop(e, v128_and);
        if (k != 0) vop(e, v128_xor);
    }
    cm.setVq(e, v.d, v.q);
}

// ---- AdvSIMD FP fast paths --------------------------------------------------------

const fpcr_off = cm.off(ops.nzcv_slot) + 4;
const fpsr_off = fpcr_off + 4;
// FZ is not in the mask: with FPCR.FZ set the fast paths also need no
// operand lane to be a denormal (fzOkV), and then FZ changes nothing.
const fpcr_fast_mask: i32 = @bitCast(@as(u32, 3 << c.FPCR_RMODE_SHIFT));

fn fpcrFast(e: *Emit) void {
    e.ptrX();
    e.mem(W.i32_load, 2, fpcr_off);
    e.k32(fpcr_fast_mask);
    e.op(W.i32_and);
    e.op(W.i32_eqz);
}
fn fzClear(e: *Emit) void {
    e.ptrX();
    e.mem(W.i32_load, 2, fpcr_off);
    e.k32(@bitCast(c.FPCR_FZ));
    e.op(W.i32_and);
    e.op(W.i32_eqz);
}

/// Load FPCR (lo 32) and FPSR (hi 32) in one i64 load into local `save`.
fn loadFpEnv(e: *Emit, save: u32) void {
    e.ptrX();
    e.mem(W.i64_load, 2, fpcr_off);
    e.set(save);
}

/// Push "FPCR.RMode == 0 and FPCR.FZ == 0 and FPSR.IXC == 1" in one i64 load.
fn fastEnvV(e: *Emit) void {
    const ixc: u64 = @as(u64, c.FPSR_IXC) << 32;
    e.ptrX();
    e.mem(W.i64_load, 2, fpcr_off);
    e.k64(@as(u64, (3 << c.FPCR_RMODE_SHIFT) | c.FPCR_FZ) | ixc);
    e.op(W.i64_and);
    e.k64(ixc);
    e.op(W.i64_eq);
}

/// AND "FPCR.RMode is nearest, FPCR.FZ is clear and FPSR.IXC is set" into
/// the i32 on the stack in one i64 load.
fn andEnvNoFz(e: *Emit) void {
    if (e.x.fp_checked) return;
    fastEnvV(e);
    e.op(W.i32_and);
}

/// AND "FPCR.FZ is clear" into the i32 on the stack; nothing behind an FP entry check.
fn andFzClear(e: *Emit) void {
    if (e.x.fp_checked) return;
    fzClear(e);
    e.op(W.i32_and);
}

/// Push the v128 lane mask "lane of local l is a denormal" (S or D lanes).
fn denormMask(e: *Emit, l: u32, dbl: bool) void {
    if (dbl) {
        e.get(l);
        e.k32(1);
        e.vop(cm.S.i64x2_shl);
        e.set(lq + 6);
        e.get(lq + 6);
        e.k32(53);
        e.vop(cm.S.i64x2_shr_u);
        k128(e, 0, 0);
        e.vop(cm.S.i64x2_eq);
        e.get(lq + 6);
        k128(e, 0, 0);
        e.vop(cm.S.i64x2_ne);
        e.vop(v128_and);
    } else {
        // (x << 1) - 1 below 2^24 - 1 (unsigned): exponent 0, not zero
        e.get(l);
        e.k32(1);
        e.vop(cm.S.i32x4_shl);
        k32x4(e, 1);
        e.vop(cm.S.i32x4_sub);
        k32x4(e, 0x00ff_ffff);
        e.vop(cm.S.i32x4_lt_u);
    }
}

/// Push the i32 "FPCR.FZ is clear, or no active lane of the operands in
/// `ls` is a denormal" (Q = 0: lanes 0 and 1 of S lanes). One branch on FZ,
/// so FZ = 0 code runs no operand checks.
fn fzOkVFrom(e: *Emit, ls: []const u32, dbl: bool, q: bool, saved: ?u32) void {
    if (saved) |l| {
        e.get(l);
        e.op(W.i32_wrap);
    } else {
        e.ptrX();
        e.mem(W.i32_load, 2, fpcr_off);
    }
    e.k32(@bitCast(c.FPCR_FZ));
    e.op(W.i32_and);
    e.hintUnlikely();
    e.open(W.@"if", W.i32_t);
    for (ls, 0..) |l, i| {
        denormMask(e, l, dbl);
        if (i > 0) e.vop(v128_or);
    }
    if (!q) {
        k128(e, ~@as(u64, 0), 0);
        e.vop(v128_and);
    }
    e.vop(v128_any_true);
    e.op(W.i32_eqz);
    e.op(W.@"else");
    e.k32(1);
    e.close();
}

/// Slow path for AdvSIMD FP: flush only the V registers `v` reads, run the
/// interpreter once, and reload `Vd` without disturbing unrelated locals.
fn vecFpSlow(e: *Emit, v: V, at: At) void {
    if (!e.table) {
        e.handBack(at.k, at.pc);
        return;
    }
    cm.storeV(e, v.n);
    switch (v.k) {
        .fp_bin, .fp_addp, .fp_minmax, .fp_mla, .fp_cmp, .fcadd, .fcmla => if (v.m != v.n) cm.storeV(e, v.m),
        else => {},
    }
    if ((v.k == .fp_mla or v.k == .fcmla) and v.d != v.n and v.d != v.m) cm.storeV(e, v.d);
    if (v.k == .fp_cvtn and v.q and v.d != v.n) cm.storeV(e, v.d);
    e.get(jc.l_x);
    e.get(jc.l_cpu);
    e.k64(v.imm);
    e.emitPc(at.pc);
    e.callTable(@intFromPtr(&opexec.jitFp));
    e.op(W.drop);
    cm.loadV(e, v.d);
}

/// Push Vn (`m = false`) or getM (`m = true`), replacing lanes 2..3 with
/// `neutral` when Q = 0 so inactive high lanes never poison vector checks.
fn normOp(e: *Emit, v: V, m: bool, neutral: u32) void {
    if (m) getM(e, v) else get(e, v.n);
    if (isSc(v)) { // a scalar form: lane 0 (or Vm's element) in every lane
        if (!(m and v.bc)) bcast0(e, v.size == 3);
        return;
    }
    if (v.q) return;
    k32x4(e, neutral);
    shuffle(e, .{ 0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 26, 27, 28, 29, 30, 31 });
}

fn inRangeMask(e: *Emit, l: u32, dbl: bool) void {
    if (dbl) {
        e.get(l);
        e.k32(1);
        e.vop(cm.S.i64x2_shl);
        e.k32(53);
        e.vop(cm.S.i64x2_shr_u);
        e.set(lq + 5);
        e.get(lq + 5);
        k64x2(e, 1);
        e.vop(cm.S.i64x2_gt_s);
        e.get(lq + 5);
        k64x2(e, 2046);
        e.vop(cm.S.i64x2_lt_s);
        e.vop(v128_and);
    } else {
        e.get(l);
        e.k32(1);
        e.vop(cm.S.i32x4_shl);
        e.k32(24);
        e.vop(cm.S.i32x4_shr_u);
        k32x4(e, 2);
        e.vop(cm.S.i32x4_sub);
        k32x4(e, 252);
        e.vop(cm.S.i32x4_lt_u);
    }
}

fn isZeroMask(e: *Emit, l: u32, dbl: bool) void {
    e.get(l);
    e.k32(1);
    e.vop(if (dbl) cm.S.i64x2_shl else cm.S.i32x4_shl);
    k128(e, 0, 0);
    e.vop(if (dbl) cm.S.i64x2_eq else cm.S.i32x4_eq);
}

fn emitFpSingle(e: *Emit, v: V, at: At) void {
    if (v.k == .fp_mla) emitFpMla(e, v, at) else emitFpBin(e, v, at);
}

fn canGroup(v: V) bool {
    return v.q and (v.size == 2 or v.size == 3) and switch (v.k) {
        .fp_bin => v.x < 2 and !v.bc,
        .fp_addp => true,
        .fp_mla => jc.fma_ok,
        else => false,
    };
}

/// Share one guard over a straight-line run of adds and fused multiply-adds
/// (.4s or .2d, never mixed). External lanes are zero or have magnitude in
/// [2^-32, 2^32) (.4s) / [2^-256, 2^256) (.2d), so products of external lanes
/// lie on the 2^-110 / 2^-616 grid (well inside normal range). No computed
/// lane is used as a factor. Even doubling a sum at each of 16 steps cannot
/// overflow, and rounding preserves the grid. Thus only IXC could be raised;
/// the fast arm requires it already sticky.
fn emitFpRun(e: *Emit, first: V, at: At) bool {
    if ((e.x.fp_checked and e.x.fp_level == 3) or !canGroup(first)) return false;
    const dbl = first.size == 3;
    var run: [16]V = undefined;
    var count: usize = 0;
    var inputs: u32 = 0;
    var writes: u32 = 0;
    for (e.x.member[at.k..]) |o| {
        if (count == run.len or o.h != .generic) break;
        const v = if (count == 0) first else decode(@truncate(o.aux())) orelse break;
        if (!canGroup(v) or v.size != first.size) break;
        const factors = (@as(u32, 1) << @intCast(v.n)) | (@as(u32, 1) << @intCast(v.m));
        const dest = @as(u32, 1) << @intCast(v.d);
        if (v.k == .fp_mla and writes & factors != 0) break;
        inputs |= (factors | if (v.k == .fp_mla) dest else 0) & ~writes;
        writes |= dest;
        run[count] = v;
        count += 1;
    }
    if (count < 3) return false;
    e.x.vec.fp_end = at.k + count;
    e.x.vec.bc_reg = 0xff;
    // The member's entry check established RMode nearest and IXC.
    const checked = e.x.fp_checked;
    if (!checked) {
        fastEnvV(e);
    }
    var first_mask = true;
    if (dbl) {
        k64x2(e, @bitCast(@as(f64, 0x1p-256)));
        e.set(lq + 1);
        k64x2(e, @bitCast(@as(f64, 0x1p+256)));
        e.set(lq + 2);
        k128(e, 0, 0);
        e.set(lq + 3);
    }
    while (inputs != 0) : (inputs &= inputs - 1) {
        get(e, @ctz(inputs));
        if (dbl) {
            e.vop(cm.S.f64x2_abs);
            e.tee(lq);
            e.get(lq + 1);
            e.vop(cm.S.f64x2_ge);
            e.get(lq);
            e.get(lq + 2);
            e.vop(cm.S.f64x2_lt);
            e.vop(v128_and);
            e.get(lq);
            e.get(lq + 3);
            e.vop(cm.S.f64x2_eq);
            e.vop(v128_or);
        } else {
            e.vop(cm.S.f32x4_abs);
            e.tee(lq);
            k32x4(e, 0x2f80_0000); // 2^-32
            e.vop(cm.S.i32x4_sub);
            k32x4(e, 0x4f80_0000 - 0x2f80_0000); // 2^32 minus lower bound in bit space
            e.vop(cm.S.i32x4_lt_u);
            e.get(lq);
            k128(e, 0, 0);
            e.vop(cm.S.i32x4_eq);
            e.vop(v128_or);
        }
        if (!first_mask) e.vop(v128_and);
        first_mask = false;
    }
    e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
    if (!checked) e.op(W.i32_and);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    for (run[0..count], 0..) |v, i| {
        var next = at;
        next.k += i;
        next.pc +%= 4 * i;
        emitFpSingle(e, v, next);
    }
    e.op(W.@"else");
    for (run[0..count]) |v| {
        if (v.k == .fp_addp) {
            pairOperand(e, v, 0);
            pairOperand(e, v, 1);
        } else {
            get(e, v.n);
            getM(e, v);
        }
        if (v.k == .fp_mla) {
            get(e, v.d);
            e.vop(if (dbl)
                (if (v.x == 0) cm.S.f64x2_relaxed_madd else cm.S.f64x2_relaxed_nmadd)
            else if (v.x == 0) cm.S.f32x4_relaxed_madd else cm.S.f32x4_relaxed_nmadd);
        } else vop(e, v.code);
        cm.setV(e, v.d);
    }
    e.close();
    return true;
}

/// Push the level 1 mask of the result lanes in local r that raised no flag
/// but IXC: finite, and, where tiny results may be inexact (`factors`: the
/// locals of a product's factors or of a quotient's dividend), with a biased
/// exponent of at least 2 unless a factor is zero (the result is then exact:
/// zero, or a multiply-add's addend). No branch on zero lanes: image and
/// matrix data has them at random places, and mispredicting them made level 1
/// slower than level 0. Uses local tmp.
fn noFlagMask(e: *Emit, r: u32, factors: []const u32, dbl: bool, tmp: u32) void {
    e.get(r);
    e.vop(if (dbl) cm.S.f64x2_abs else cm.S.f32x4_abs);
    if (factors.len != 0) {
        e.tee(tmp);
        if (dbl) k64x2(e, 2 << 52) else e.get(cm.l_fpk + 1);
        for (factors, 0..) |l, i| {
            e.get(l);
            e.get(cm.l_fpk);
            e.vop(if (dbl) cm.S.f64x2_eq else cm.S.f32x4_eq);
            if (i != 0) e.vop(v128_or);
        }
        e.vop(cm.S.v128_andnot);
        e.vop(if (dbl) cm.S.f64x2_ge else cm.S.f32x4_ge);
        e.get(tmp);
    }
    if (dbl) k64x2(e, 0x7ff << 52) else e.get(cm.l_fpk + 2);
    e.vop(if (dbl) cm.S.f64x2_lt else cm.S.f32x4_lt);
    if (factors.len != 0) e.vop(v128_and);
}

/// Pop a comparison mask (each lane all ones or zero: `bitmask` reads only
/// the top bits) and push whether a lane is zero. V8 on x86-64 branches on it
/// after movmskps/movmskpd and a compare, on `all_true` after pxor, pcmpeq,
/// ptest, setz and a test.
fn notAllLanes(e: *Emit, dbl: bool) void {
    e.vop(if (dbl) cm.S.i64x2_bitmask else cm.S.i32x4_bitmask);
    e.k32(if (dbl) 0b11 else 0b1111);
    e.op(W.i32_ne);
}

/// FADD, FSUB, FMUL, FMULX, FDIV .4s and .2d (FMUL, FMULX also by element)
/// in a member behind an FP entry check (emit.zig `fpEntry`): FPCR and FPSR
/// hold e.x.fp_level's state, so at level 1 every lane that `noFlagMask`
/// accepts (a sum is exact when it is tiny) raises nothing new, and at level
/// 2 everything but a NaN lane (Arm's payload) is exact. Any other result
/// hands the op back.
fn emitFpBinChecked(e: *Emit, v: V, at: At) void {
    if (e.x.fp_level == 3) {
        get(e, v.n);
        getMAt(e, v, at);
        vop(e, v.code);
        cm.setV(e, v.d);
        return;
    }
    const dbl = v.size == 3;
    const r_loc = lq + 2;
    const mask_loc = lq + 3;
    const m_loc = lq + 4;
    get(e, v.n);
    getMAt(e, v, at);
    if (v.bc and e.x.fp_level == 1) e.tee(m_loc);
    vop(e, v.code);
    e.set(r_loc);
    if (e.x.fp_level == 2) {
        e.get(r_loc);
        e.get(r_loc);
        e.vop(if (dbl) cm.S.f64x2_ne else cm.S.f32x4_ne);
        e.vop(v128_any_true);
    } else {
        const n_loc = cm.vloc(v.n & 31);
        const vm = if (v.bc) m_loc else cm.vloc(v.m & 31);
        const factors: []const u32 = if (v.x < 2) &.{} else if (v.x == 3 or vm == n_loc) &.{n_loc} else &.{ n_loc, vm };
        noFlagMask(e, r_loc, factors, dbl, mask_loc);
        notAllLanes(e, dbl);
    }
    checkFailed(e, v, at);
    e.get(r_loc);
    cm.setV(e, v.d);
    if (e.x.fp_calls) e.close();
}

/// The i32 "v's result r fails its check" is on the stack: hand the op back,
/// or (`fp_calls`) call the interpreter and leave the `else` open for r.
fn checkFailed(e: *Emit, v: V, at: At) void {
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    if (e.x.fp_calls) {
        vecFpSlow(e, v, at);
        e.op(W.@"else");
        return;
    }
    jit.fpFail(e, jc.fp_fail_value);
    e.handBack(at.k, at.pc);
    e.close();
}

/// Where a member behind an FP entry check at level 1 starts: set the .4s
/// constants of `noFlagMask` if one of its ops uses them.
pub fn fpConsts(e: *Emit, o: anytype) void {
    for (o) |x| {
        if (x.h != .generic) continue;
        const v = decode(@truncate(x.aux())) orelse continue;
        if (v.size == 2 and fpCheckable(v)) break;
    } else return;
    k32x4(e, 2 << 23);
    e.set(cm.l_fpk + 1);
    k32x4(e, 0xff << 23);
    e.set(cm.l_fpk + 2);
}

pub fn fpCheckable(v: V) bool {
    if (v.k == .fp_mla) return jc.fma_ok and v.q and !isSc(v);
    return v.k == .fp_bin and v.size >= 2 and v.q and !isSc(v) and v.x <= 3;
}

/// FCADD (vector, FEAT_FCMA): `i8x16.shuffle` pair-swap + `v128.xor` sign-flip
/// + `f32x4.add`/`f64x2.add`, with exact IEEE-754/FPSR/NaN guard matching `emitFpBin`.
fn emitFcadd(e: *Emit, v: V, at: At) void {
    const dbl = v.size == 3;
    const rot270 = v.x != 0;
    const r_loc = lq;
    get(e, v.n);
    get(e, v.m);
    get(e, v.m);
    if (dbl) {
        shuffle(e, .{ 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7 });
        if (!rot270) k128(e, 0x8000_0000_0000_0000, 0) else k128(e, 0, 0x8000_0000_0000_0000);
    } else {
        shuffle(e, .{ 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11 });
        if (!rot270)
            k128(e, 0x0000_0000_8000_0000, 0x0000_0000_8000_0000)
        else
            k128(e, 0x8000_0000_0000_0000, 0x8000_0000_0000_0000);
    }
    vop(e, v128_xor);
    e.vop(if (dbl) cm.S.f64x2_add else cm.S.f32x4_add);
    if (e.x.fp_checked and e.x.fp_level == 3) {
        setFpRes(e, v);
        return;
    }
    e.set(r_loc);
    if (e.x.fp_checked and e.x.fp_level == 2) {
        // All 5 FPSR flags set, default RNE+no-FZ: only NaN needs interpreter.
        e.get(r_loc);
        e.get(r_loc);
        e.vop(if (dbl) cm.S.f64x2_ne else cm.S.f32x4_ne);
        if (v.q) {
            e.vop(v128_any_true);
        } else {
            e.vop(cm.S.i32x4_bitmask);
            e.k32(0b0011);
            e.op(W.i32_and);
        }
    } else {
        // Sums/diffs are exact when subnormal: |r| < +Inf guarantees no IOC/OFC/UFC/NaN.
        e.get(r_loc);
        e.vop(if (dbl) cm.S.f64x2_abs else cm.S.f32x4_abs);
        if (dbl) k64x2(e, 0x7ff0_0000_0000_0000) else k32x4(e, 0x7f80_0000);
        e.vop(if (dbl) cm.S.f64x2_lt else cm.S.f32x4_lt);
        if (v.q) {
            e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
            e.op(W.i32_eqz);
        } else {
            e.vop(cm.S.i32x4_bitmask);
            e.k32(0b0011);
            e.op(W.i32_and);
            e.k32(0b0011);
            e.op(W.i32_ne);
        }
        if (!e.x.fp_checked) {
            const t7 = lt + 7;
            loadFpEnv(e, t7);
            e.get(t7);
            e.k64(@as(u32, @bitCast(fpcr_fast_mask)));
            e.op(W.i64_and);
            e.k64(0);
            e.op(W.i64_ne);
            e.op(W.i32_or);
            e.get(t7);
            e.k64(@as(u64, c.FPSR_IXC) << 32);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_or);
        }
    }
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    e.get(r_loc);
    setFpRes(e, v);
    e.close();
}

/// FCMLA (vector & by-element, FEAT_FCMA): `i8x16.shuffle` + sign-flip +
/// `f32x4.relaxed_madd`/`f64x2.relaxed_madd` (with exact IEEE-754/FPSR/NaN guard).
fn emitFcmla(e: *Emit, v: V, at: At) void {
    const dbl = v.size == 3;
    const rot = v.x;
    const n_loc = lq;
    const m_loc = lq + 1;
    const d_loc = lq + 2;
    const r_loc = lq + 3;
    const need_operands = !(e.x.fp_checked and e.x.fp_level >= 2);

    // 1. n_dup: duplicate even lanes (rot 0/2) or odd lanes (rot 1/3).
    get(e, v.n);
    get(e, v.n);
    if (dbl) {
        if ((rot & 1) == 0)
            shuffle(e, .{ 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7 })
        else
            shuffle(e, .{ 8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15 });
    } else {
        if ((rot & 1) == 0)
            shuffle(e, .{ 0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11 })
        else
            shuffle(e, .{ 4, 5, 6, 7, 4, 5, 6, 7, 12, 13, 14, 15, 12, 13, 14, 15 });
    }
    if (need_operands) e.tee(n_loc);

    // 2. m_rot: vector (optional pair-swap) or by-element (`v.bidx` already selects & swaps) + sign flip.
    if (v.bc) {
        getMAt(e, v, at);
    } else {
        get(e, v.m);
        if ((rot & 1) != 0) {
            get(e, v.m);
            if (dbl)
                shuffle(e, .{ 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7 })
            else
                shuffle(e, .{ 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11 });
        }
    }
    switch (rot) {
        0 => {},
        1 => {
            if (dbl)
                k128(e, 0x8000_0000_0000_0000, 0)
            else
                k128(e, 0x0000_0000_8000_0000, 0x0000_0000_8000_0000);
            vop(e, v128_xor);
        },
        2 => e.vop(if (dbl) cm.S.f64x2_neg else cm.S.f32x4_neg),
        3 => {
            if (dbl)
                k128(e, 0, 0x8000_0000_0000_0000)
            else
                k128(e, 0x8000_0000_0000_0000, 0x8000_0000_0000_0000);
            vop(e, v128_xor);
        },
        else => unreachable,
    }
    if (need_operands) e.tee(m_loc);

    // 3. Fused multiply-add (or unfused mul+add in fast-FP mode when !jc.fma_ok).
    if (e.x.fp_checked and e.x.fp_level == 3) {
        if (jc.fma_ok) {
            get(e, v.d);
            e.vop(if (dbl) cm.S.f64x2_relaxed_madd else cm.S.f32x4_relaxed_madd);
        } else {
            e.vop(if (dbl) cm.S.f64x2_mul else cm.S.f32x4_mul);
            get(e, v.d);
            e.vop(if (dbl) cm.S.f64x2_add else cm.S.f32x4_add);
        }
        setFpRes(e, v);
        return;
    }

    get(e, v.d);
    if (need_operands) e.tee(d_loc);
    e.vop(if (dbl) cm.S.f64x2_relaxed_madd else cm.S.f32x4_relaxed_madd);
    e.set(r_loc);

    if (e.x.fp_checked and e.x.fp_level == 2) {
        e.get(r_loc);
        e.get(r_loc);
        e.vop(if (dbl) cm.S.f64x2_ne else cm.S.f32x4_ne);
        if (v.q) {
            e.vop(v128_any_true);
        } else {
            e.vop(cm.S.i32x4_bitmask);
            e.k32(0b0011);
            e.op(W.i32_and);
        }
    } else {
        inRangeMask(e, r_loc, dbl);
        isZeroMask(e, r_loc, dbl);
        isZeroMask(e, d_loc, dbl);
        e.vop(v128_and);
        isZeroMask(e, n_loc, dbl);
        isZeroMask(e, m_loc, dbl);
        e.vop(v128_or);
        e.vop(v128_and);
        e.vop(v128_or);
        if (v.q) {
            e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
            e.op(W.i32_eqz);
        } else {
            e.vop(cm.S.i32x4_bitmask);
            e.k32(0b0011);
            e.op(W.i32_and);
            e.k32(0b0011);
            e.op(W.i32_ne);
        }
        if (!e.x.fp_checked) {
            const t7 = lt + 7;
            loadFpEnv(e, t7);
            e.get(t7);
            e.k64(@as(u32, @bitCast(fpcr_fast_mask)));
            e.op(W.i64_and);
            e.k64(0);
            e.op(W.i64_ne);
            e.op(W.i32_or);
            e.get(t7);
            e.k64(@as(u64, c.FPSR_IXC) << 32);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_or);
        }
    }
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    e.get(r_loc);
    setFpRes(e, v);
    e.close();
}

fn emitFpBin(e: *Emit, v: V, at: At) void {
    const dbl = v.size == 3;
    if (e.x.fp_checked and e.x.fp_level == 3) {
        if (v.k == .fp_addp) {
            pairOperand(e, v, 0);
            pairOperand(e, v, 1);
        } else {
            get(e, v.n);
            getMAt(e, v, at);
        }
        if (v.x >= 5) {
            const half = v.x == 6;
            if (dbl) k64x2(e, if (half) 0x4008_0000_0000_0000 else 0x4000_0000_0000_0000) else k32x4(e, if (half) 0x4040_0000 else 0x4000_0000);
            e.vop(if (dbl) cm.S.f64x2_relaxed_nmadd else cm.S.f32x4_relaxed_nmadd);
            if (half) {
                if (dbl) k64x2(e, 0x3fe0_0000_0000_0000) else k32x4(e, 0x3f00_0000);
                e.vop(if (dbl) cm.S.f64x2_mul else cm.S.f32x4_mul);
            }
        } else {
            vop(e, v.code);
            if (v.x == 4) e.vop(if (dbl) cm.S.f64x2_abs else cm.S.f32x4_abs);
        }
        setFpRes(e, v);
        return;
    }
    if (e.x.fp_checked and fpCheckable(v)) return emitFpBinChecked(e, v, at);
    // Checked fast path for vector `.2s` (Q = 0), `FADDP`, and `FABD`:
    // skips `normOp` shuffles/constants (72 B/op) and checks only active lanes;
    // sums/diffs/FADDP/FABD are always exact when subnormal (only |r| < +Inf).
    if (e.x.fp_checked and !isSc(v) and v.x <= 4) {
        const a_loc = lq;
        const b_loc = lq + 1;
        const r_loc = lq + 2;
        const is_add = v.k == .fp_addp or v.x <= 1 or v.x == 4;
        if (v.k == .fp_addp) {
            pairOperand(e, v, 0);
            pairOperand(e, v, 1);
            vop(e, v.code);
            e.set(r_loc);
        } else if (is_add or e.x.fp_level == 2) {
            get(e, v.n);
            getMAt(e, v, at);
            vop(e, v.code);
            e.set(r_loc);
        } else {
            get(e, v.n);
            e.tee(a_loc);
            getMAt(e, v, at);
            e.tee(b_loc);
            vop(e, v.code);
            e.set(r_loc);
        }
        if (e.x.fp_level == 2) {
            e.get(r_loc);
            e.get(r_loc);
            e.vop(if (dbl) cm.S.f64x2_ne else cm.S.f32x4_ne);
            if (v.q) {
                e.vop(v128_any_true);
            } else {
                e.vop(cm.S.i32x4_bitmask);
                e.k32(0b0011);
                e.op(W.i32_and);
            }
        } else if (is_add) {
            e.get(r_loc);
            e.vop(if (dbl) cm.S.f64x2_abs else cm.S.f32x4_abs);
            if (dbl) k64x2(e, 0x7ff0_0000_0000_0000) else k32x4(e, 0x7f80_0000);
            e.vop(if (dbl) cm.S.f64x2_lt else cm.S.f32x4_lt);
            if (v.q) {
                e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
                e.op(W.i32_eqz);
            } else {
                e.vop(cm.S.i32x4_bitmask);
                e.k32(0b0011);
                e.op(W.i32_and);
                e.k32(0b0011);
                e.op(W.i32_ne);
            }
        } else {
            inRangeMask(e, r_loc, false);
            isZeroMask(e, r_loc, false);
            if (v.x == 2) {
                isZeroMask(e, a_loc, false);
                isZeroMask(e, b_loc, false);
                e.vop(v128_or);
                e.vop(v128_and);
            } else {
                isZeroMask(e, a_loc, false);
                e.vop(v128_and);
            }
            e.vop(v128_or);
            e.vop(cm.S.i32x4_bitmask);
            e.k32(0b0011);
            e.op(W.i32_and);
            e.k32(0b0011);
            e.op(W.i32_ne);
        }
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        vecFpSlow(e, v, at);
        e.op(W.@"else");
        e.get(r_loc);
        if (v.x == 4) e.vop(if (dbl) cm.S.f64x2_abs else cm.S.f32x4_abs);
        setFpRes(e, v);
        e.close();
        return;
    }
    const a_loc = lq;
    const b_loc = lq + 1;
    const r_loc = lq + 2;
    if (v.k == .fp_addp) pairOperand(e, v, 0) else normOp(e, v, false, 0x4080_0000); // 4.0f
    e.set(a_loc);
    if (v.k == .fp_addp) pairOperand(e, v, 1) else normOp(e, v, true, 0x3f80_0000); // 1.0f
    e.set(b_loc);
    e.get(a_loc);
    e.get(b_loc);
    if (v.x >= 5) {
        const half = v.x == 6;
        if (dbl) k64x2(e, if (half) 0x4008_0000_0000_0000 else 0x4000_0000_0000_0000) else k32x4(e, if (half) 0x4040_0000 else 0x4000_0000);
        e.vop(if (dbl) cm.S.f64x2_relaxed_nmadd else cm.S.f32x4_relaxed_nmadd);
        if (half) {
            if (dbl) k64x2(e, 0x3fe0_0000_0000_0000) else k32x4(e, 0x3f00_0000);
            e.vop(if (dbl) cm.S.f64x2_mul else cm.S.f32x4_mul);
        }
        e.set(r_loc);
        // A finite normal result excludes nonfinite factors. The exponent
        // margin keeps the halving exact and excludes intermediate overflow.
        inRangeMask(e, r_loc, dbl);
    } else {
        vop(e, v.code);
        e.set(r_loc);
        inRangeMask(e, r_loc, dbl);
        isZeroMask(e, r_loc, dbl);
        if (v.x == 2) {
            isZeroMask(e, a_loc, dbl);
            isZeroMask(e, b_loc, dbl);
            e.vop(v128_or);
            e.vop(v128_and);
        } else if (v.x == 3) {
            isZeroMask(e, a_loc, dbl);
            e.vop(v128_and);
        }
        e.vop(v128_or);
    }
    e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
    if (!e.x.fp_checked) {
        if (v.k == .fp_addp) {
            // Single i64 load for FPCR+FPSR; keep fzOkV inline for FADDP.
            const t7 = lt + 7;
            loadFpEnv(e, t7);
            e.get(t7);
            e.k64(@as(u32, @bitCast(fpcr_fast_mask)));
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_and);
            e.get(t7);
            e.k64(@as(u64, c.FPSR_IXC) << 32);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
            // Addition of binary floats is on the subnormal grid. A result of
            // zero is exact; fzOkV still checks for an input flushed by Arm.
            e.get(r_loc);
            e.vop(if (dbl) cm.S.f64x2_abs else cm.S.f32x4_abs);
            if (!v.q) {
                k128(e, ~@as(u64, 0), 0);
                e.vop(v128_and);
            }
            e.vop(v128_any_true);
            e.op(W.i32_eqz);
            e.op(W.i32_or);
            e.op(W.i32_and);
            fzOkVFrom(e, &.{ a_loc, b_loc }, dbl, true, t7);
            e.op(W.i32_and);
        } else {
            andEnvNoFz(e);
        }
    }
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    e.get(r_loc);
    if (v.x == 4) e.vop(if (dbl) cm.S.f64x2_abs else cm.S.f32x4_abs);
    setFpRes(e, v);
    e.close();
}

fn emitFpSqrt(e: *Emit, v: V, at: At) void {
    if (e.x.fp_checked and e.x.fp_level == 3) {
        get(e, v.n);
        vop(e, v.code);
        cm.setVq(e, v.d, v.q);
        return;
    }
    const dbl = v.size == 3;
    const r_loc = lq + 1;
    const a_loc = lq + 2;
    normOp(e, v, false, 0x4080_0000);
    e.tee(a_loc);
    vop(e, v.code);
    e.set(r_loc);
    inRangeMask(e, r_loc, dbl);
    isZeroMask(e, r_loc, dbl);
    e.vop(v128_or);
    e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
    andEnvNoFz(e);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    e.get(r_loc);
    cm.setVq(e, v.d, v.q);
    e.close();
}

fn emitFpMinmax(e: *Emit, v: V, at: At) void {
    if (e.x.fp_checked and e.x.fp_level == 3) {
        if (v.x == 1) pairOperand(e, v, 0) else get(e, v.n);
        if (v.x == 1) pairOperand(e, v, 1) else getM(e, v);
        vop(e, fpMinmaxCode(v.code));
        setFpRes(e, v);
        return;
    }
    const dbl = v.size == 3;
    const r_loc = lq;
    if (e.x.fp_checked and !isSc(v) and v.x == 0) {
        // FZ is clear: check NaN on active lanes without normOp shuffles.
        get(e, v.n);
        getM(e, v);
        vop(e, v.code);
        e.tee(r_loc);
        e.get(r_loc);
        e.vop(if (dbl) cm.S.f64x2_ne else cm.S.f32x4_ne);
        if (v.q) {
            e.vop(v128_any_true);
        } else {
            e.vop(cm.S.i32x4_bitmask);
            e.k32(0b0011);
            e.op(W.i32_and);
        }
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        vecFpSlow(e, v, at);
        e.op(W.@"else");
        e.get(r_loc);
        setFpRes(e, v);
        e.close();
        return;
    }
    if (v.x == 1) pairOperand(e, v, 0) else normOp(e, v, false, 0x4080_0000);
    if (v.x == 1) pairOperand(e, v, 1) else normOp(e, v, true, 0x3f80_0000);
    vop(e, v.code);
    e.set(r_loc);
    e.get(r_loc);
    e.get(r_loc);
    e.vop(if (dbl) cm.S.f64x2_eq else cm.S.f32x4_eq);
    e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
    andFzClear(e);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    e.get(r_loc);
    setFpRes(e, v);
    e.close();
}

fn emitFpCmp(e: *Emit, v: V, at: At) void {
    const dbl = v.size == 3;
    const abs: u32 = if (dbl) cm.S.f64x2_abs else cm.S.f32x4_abs;
    // At fp_level >= 2, FPCR.FZ == 0 and FPSR.IOC is already sticky: Wasm FP
    // compares produce 0 on NaN and all-1s on true, 100% bit-exact with ARMv8!
    if (e.x.fp_checked and e.x.fp_level >= 2) {
        get(e, v.n);
        if (v.x == 1) e.vop(abs);
        getM(e, v);
        if (v.x == 1) e.vop(abs);
        vop(e, v.code);
        setFpRes(e, v);
        return;
    }
    const ne: u32 = if (dbl) cm.S.f64x2_ne else cm.S.f32x4_ne;
    const eq: u32 = if (dbl) cm.S.f64x2_eq else cm.S.f32x4_eq;
    const a_loc = lq;
    const b_loc = lq + 1;
    if (e.x.fp_checked and !isSc(v)) {
        get(e, v.n);
        if (v.x == 1) e.vop(abs);
        e.tee(a_loc);
        e.get(a_loc);
        e.vop(ne);
        getM(e, v);
        if (v.x == 1) e.vop(abs);
        e.tee(b_loc);
        e.get(b_loc);
        e.vop(ne);
        e.vop(v128_or);
        if (v.q) {
            e.vop(v128_any_true);
        } else {
            e.vop(cm.S.i32x4_bitmask);
            e.k32(0b0011);
            e.op(W.i32_and);
        }
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        vecFpSlow(e, v, at);
        e.op(W.@"else");
        e.get(a_loc);
        e.get(b_loc);
        vop(e, v.code);
        setFpRes(e, v);
        e.close();
        return;
    }
    normOp(e, v, false, 0x4080_0000);
    if (v.x == 1) e.vop(abs);
    e.set(a_loc);
    normOp(e, v, true, 0x3f80_0000);
    if (v.x == 1) e.vop(abs);
    e.set(b_loc);
    e.get(a_loc);
    e.get(a_loc);
    e.vop(eq);
    e.get(b_loc);
    e.get(b_loc);
    e.vop(eq);
    e.vop(v128_and);
    e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
    andFzClear(e);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    e.get(a_loc);
    e.get(b_loc);
    vop(e, v.code);
    setFpRes(e, v);
    e.close();
}

fn emitFpCmp0(e: *Emit, v: V, at: At) void {
    // At fp_level >= 2, FPCR.FZ == 0 and FPSR.IOC is sticky -> 100% bit-exact!
    if (e.x.fp_checked and e.x.fp_level >= 2) {
        get(e, v.n);
        k128(e, 0, 0);
        vop(e, v.code);
        setFpRes(e, v);
        return;
    }
    const dbl = v.size == 3;
    const ne: u32 = if (dbl) cm.S.f64x2_ne else cm.S.f32x4_ne;
    const eq: u32 = if (dbl) cm.S.f64x2_eq else cm.S.f32x4_eq;
    const a_loc = lq;
    if (e.x.fp_checked and !isSc(v)) {
        get(e, v.n);
        e.tee(a_loc);
        e.get(a_loc);
        e.vop(ne);
        if (v.q) {
            e.vop(v128_any_true);
        } else {
            e.vop(cm.S.i32x4_bitmask);
            e.k32(0b0011);
            e.op(W.i32_and);
        }
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        vecFpSlow(e, v, at);
        e.op(W.@"else");
        e.get(a_loc);
        k128(e, 0, 0);
        vop(e, v.code);
        setFpRes(e, v);
        e.close();
        return;
    }
    normOp(e, v, false, 0x4080_0000);
    e.set(a_loc);
    e.get(a_loc);
    e.get(a_loc);
    e.vop(eq);
    e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
    andFzClear(e);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    e.get(a_loc);
    k128(e, 0, 0);
    vop(e, v.code);
    setFpRes(e, v);
    e.close();
}

fn pushHalfF64(e: *Emit, l: u32, hi: bool) void {
    e.get(l);
    if (hi) {
        e.get(l);
        shuffle(e, .{ 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7 });
    }
    e.vop(cm.S.f64x2_promote_low_f32x4);
}

/// Compute d ± a * b for one pair of single lanes via f64 (exact product),
/// demote to r_loc (upper 64 bits zeroed), and push the i64x2 "bit-exact" mask.
/// If `exact_out` is non-null, store the i64x2 "exact in f32 (no rounding error)"
/// mask there. Uses lq + 5 as scratch.
fn emitMlaPair(e: *Emit, l_a: u32, l_b: u32, l_d: u32, hi: bool, sub: bool, m_is_f64: bool, s_loc: u32, r_loc: u32, exact_out: ?u32) void {
    const p_loc = lq + 5;
    pushHalfF64(e, l_a, hi);
    if (sub) e.vop(cm.S.f64x2_neg);
    if (m_is_f64) e.get(l_b) else pushHalfF64(e, l_b, hi);
    e.vop(cm.S.f64x2_mul);
    if (exact_out != null) e.tee(p_loc);
    pushHalfF64(e, l_d, hi);
    e.vop(cm.S.f64x2_add);
    e.tee(s_loc);
    e.vop(cm.S.f32x4_demote_f64x2_zero);
    e.set(r_loc);
    // exact_f64 = (s - p == d) & (s - d == p): guarantees zero f64 rounding,
    // so even an exact f32 halfway tie (0x1000_0000) has no double rounding.
    // Under fp_checked (`exact_out == null`), skip exact_f64 to save 14 SIMD ops
    // per half (a 1-in-536M halfway tie simply falls back to vecFpSlow).
    if (exact_out) |ex| {
        e.get(s_loc);
        e.get(p_loc);
        e.vop(cm.S.f64x2_sub);
        pushHalfF64(e, l_d, hi);
        e.vop(cm.S.f64x2_eq);
        e.get(s_loc);
        pushHalfF64(e, l_d, hi);
        e.vop(cm.S.f64x2_sub);
        e.get(p_loc);
        e.vop(cm.S.f64x2_eq);
        e.vop(v128_and);
        e.tee(p_loc); // p_loc now holds exact_f64
        e.get(r_loc);
        e.vop(cm.S.f64x2_promote_low_f32x4);
        e.get(s_loc);
        e.vop(cm.S.f64x2_eq);
        e.vop(v128_and);
        e.set(ex);
    }
    // not_tie_or_exact = (s & 0x1fff_ffff != 0x1000_0000) [| exact_f64]
    e.get(s_loc);
    k64x2(e, 0x1fff_ffff);
    e.vop(v128_and);
    k64x2(e, 0x1000_0000);
    e.vop(cm.S.i64x2_ne);
    if (exact_out != null) {
        e.get(p_loc);
        e.vop(v128_or);
    }
    // s in normal f32 range (|s| in [2^-125, 2^+127))
    e.get(s_loc);
    e.vop(cm.S.f64x2_abs);
    e.tee(p_loc);
    k64x2(e, @bitCast(@as(f64, 0x1p-125)));
    e.vop(cm.S.f64x2_ge);
    e.get(p_loc);
    k64x2(e, @bitCast(@as(f64, 0x1p+127)));
    e.vop(cm.S.f64x2_lt);
    e.vop(v128_and);
    e.vop(v128_and);
    isZeroMask(e, s_loc, true);
    e.vop(v128_or);
}

/// FMLA/FMLS where the host's relaxed multiply-adds are fused (jc.fma_ok):
/// f32x4/f64x2 relaxed_madd (FMLA) or relaxed_nmadd (FMLS, Arm's FPMulAdd
/// with Vn negated, the same for every number) of Vn, Vm (or its element)
/// and Vd; with Q = 0 the high lanes of all three are neutral (4 * 1 + 1).
/// Every lane must be in range or an exact zero (a zero addend and a zero
/// factor: a zero from no flag, unless the other factor is an infinity or
/// a NaN, which the result shows). With IXC clear, also require a zero
/// addend and either a zero multiplicand or a power-of-two scale in
/// every active lane.
fn emitFpMlaFused(e: *Emit, v: V, at: At) void {
    const dbl = v.size == 3;
    if (e.x.fp_checked and fpCheckable(v)) {
        // The member's entry check (emit.zig `fpEntry`): RMode nearest, FZ
        // clear and FPSR.IXC set (level 2: all five flags), so a fused
        // result whose lanes `noFlagMask` accepts (level 2: no lane a
        // NaN) raises nothing new and is Arm's. Anything else hands the op back. Vn, Vd and a
        // vector Vm keep their values until Vd is written.
        const r_loc = lq;
        const mask_loc = lq + 1;
        const m_loc = lq + 2;
        get(e, v.n);
        getMAt(e, v, at);
        if (v.bc and e.x.fp_level == 1) e.tee(m_loc);
        get(e, v.d);
        e.vop(if (dbl)
            (if (v.x == 1) cm.S.f64x2_relaxed_nmadd else cm.S.f64x2_relaxed_madd)
        else if (v.x == 1) cm.S.f32x4_relaxed_nmadd else cm.S.f32x4_relaxed_madd);
        if (e.x.fp_level == 2) {
            e.tee(r_loc);
            e.get(r_loc);
            e.vop(if (dbl) cm.S.f64x2_ne else cm.S.f32x4_ne);
            e.vop(v128_any_true);
        } else {
            e.set(r_loc);
            const n_loc = cm.vloc(v.n & 31);
            const vm = if (v.bc) m_loc else cm.vloc(v.m & 31);
            noFlagMask(e, r_loc, if (vm == n_loc) &.{n_loc} else &.{ n_loc, vm }, dbl, mask_loc);
            notAllLanes(e, dbl);
        }
        checkFailed(e, v, at);
        e.get(r_loc);
        cm.setV(e, v.d & 31);
        if (e.x.fp_calls) e.close();
        return;
    }
    // Checked fast path for `.2s` (Q = 0) fused FMLA/FMLS: skips 3x `normOp`
    // shuffles (108 B/op) and inspects only lanes 0 and 1 via bitmask & 0b0011.
    if (e.x.fp_checked and !v.q and !isSc(v) and !dbl) {
        const n_loc = lq;
        const m_loc = lq + 1;
        const d_loc = lq + 2;
        const r_loc = lq + 3;
        if (e.x.fp_level == 2) {
            get(e, v.n);
            getMAt(e, v, at);
            get(e, v.d);
            e.vop(if (v.x == 1) cm.S.f32x4_relaxed_nmadd else cm.S.f32x4_relaxed_madd);
            e.tee(r_loc);
            e.get(r_loc);
            e.vop(cm.S.f32x4_ne);
            e.vop(cm.S.i32x4_bitmask);
            e.k32(0b0011);
            e.op(W.i32_and);
        } else {
            get(e, v.n);
            e.tee(n_loc);
            getMAt(e, v, at);
            e.tee(m_loc);
            get(e, v.d);
            e.tee(d_loc);
            e.vop(if (v.x == 1) cm.S.f32x4_relaxed_nmadd else cm.S.f32x4_relaxed_madd);
            e.set(r_loc);
            inRangeMask(e, r_loc, false);
            isZeroMask(e, r_loc, false);
            isZeroMask(e, d_loc, false);
            e.vop(v128_and);
            isZeroMask(e, n_loc, false);
            isZeroMask(e, m_loc, false);
            e.vop(v128_or);
            e.vop(v128_and);
            e.vop(v128_or);
            e.vop(cm.S.i32x4_bitmask);
            e.k32(0b0011);
            e.op(W.i32_and);
            e.k32(0b0011);
            e.op(W.i32_ne);
        }
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        vecFpSlow(e, v, at);
        e.op(W.@"else");
        e.get(r_loc);
        setFpRes(e, v);
        e.close();
        return;
    }
    const n_loc = lq;
    const m_loc = lq + 1;
    const d_loc = lq + 2;
    const r_loc = lq + 3;
    normOp(e, v, false, 0x4080_0000); // 4.0f
    e.set(n_loc);
    normOp(e, v, true, 0x3f80_0000); // 1.0f
    e.set(m_loc);
    get(e, v.d);
    if (isSc(v)) bcast0(e, dbl) else if (!v.q) {
        k32x4(e, 0x3f80_0000);
        shuffle(e, .{ 0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 26, 27, 28, 29, 30, 31 });
    }
    e.set(d_loc);
    e.get(n_loc);
    e.get(m_loc);
    e.get(d_loc);
    e.vop(if (dbl)
        (if (v.x == 1) cm.S.f64x2_relaxed_nmadd else cm.S.f64x2_relaxed_madd)
    else if (v.x == 1) cm.S.f32x4_relaxed_nmadd else cm.S.f32x4_relaxed_madd);
    e.set(r_loc);
    inRangeMask(e, r_loc, dbl);
    isZeroMask(e, r_loc, dbl);
    isZeroMask(e, d_loc, dbl);
    e.vop(v128_and);
    isZeroMask(e, n_loc, dbl);
    isZeroMask(e, m_loc, dbl);
    e.vop(v128_or);
    e.vop(v128_and);
    e.vop(v128_or);
    e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
    if (!e.x.fp_checked) {
        const t7 = lt + 7;
        loadFpEnv(e, t7);
        e.get(t7);
        e.k64(@as(u32, @bitCast(fpcr_fast_mask)));
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.op(W.i32_and);
        e.get(t7);
        e.k64(@as(u64, c.FPSR_IXC) << 32);
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.i32_t);
        // A zero addend and a power-of-two scale have no rounding error for
        // the normal results admitted above. The zero-result guard rules out
        // a nonzero product rounded to zero. FZ inputs are still checked below.
        e.get(d_loc);
        e.vop(if (dbl) cm.S.f64x2_abs else cm.S.f32x4_abs);
        e.get(m_loc);
        if (dbl) k64x2(e, 0x000f_ffff_ffff_ffff) else k32x4(e, 0x007f_ffff);
        e.vop(v128_and);
        // A zero multiplicand also gives an exact zero with any finite
        // multiplier. The result guard rejects 0 times infinity or NaN.
        isZeroMask(e, n_loc, dbl);
        e.vop(cm.S.v128_andnot);
        e.vop(v128_or);
        if (!v.q) {
            k128(e, ~@as(u64, 0), 0);
            e.vop(v128_and);
        }
        e.vop(v128_any_true);
        e.op(W.i32_eqz);
        e.op(W.@"else");
        e.k32(1);
        e.close();
        e.op(W.i32_and);
        fzOkVFrom(e, &.{ n_loc, m_loc, d_loc }, dbl, true, t7);
        e.op(W.i32_and);
    }
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    e.get(r_loc);
    setFpRes(e, v);
    e.close();
}

/// Push the v128 i64x2 mask "double lane of local l has a biased exponent
/// in 580..1460" (|x| in [2^-443, 2^+438); Dekker TwoProd / Knuth TwoSum exact).
fn fmaRangeV(e: *Emit, l: u32) void {
    e.get(l);
    e.vop(cm.S.f64x2_abs);
    e.tee(lq + 3);
    k64x2(e, @bitCast(@as(f64, 0x1p-443)));
    e.vop(cm.S.f64x2_ge);
    e.get(lq + 3);
    k64x2(e, @bitCast(@as(f64, 0x1p+438)));
    e.vop(cm.S.f64x2_lt);
    e.vop(v128_and);
}

/// Veltkamp split of the f64x2 in local l: hi into `hi`, lo into `lo` (tmp scratch).
fn splitV(e: *Emit, l: u32, hi: u32, lo: u32, tmp: u32) void {
    e.get(l);
    k64x2(e, @bitCast(@as(f64, 134217729.0)));
    e.vop(cm.S.f64x2_mul);
    e.tee(tmp);
    e.get(tmp);
    e.get(l);
    e.vop(cm.S.f64x2_sub);
    e.vop(cm.S.f64x2_sub);
    e.set(hi);
    e.get(l);
    e.get(hi);
    e.vop(cm.S.f64x2_sub);
    e.set(lo);
}

/// Knuth TwoSum of f64x2 locals a, b: s = fl(a + b) into `s`, the exact
/// error into `err` (bb scratch).
fn twoSumV(e: *Emit, a: u32, b: u32, s_: u32, err: u32, bb: u32) void {
    e.get(a);
    e.get(b);
    e.vop(cm.S.f64x2_add);
    e.tee(s_);
    e.get(a);
    e.vop(cm.S.f64x2_sub);
    e.set(bb);
    e.get(a);
    e.get(s_);
    e.get(bb);
    e.vop(cm.S.f64x2_sub);
    e.vop(cm.S.f64x2_sub);
    e.get(b);
    e.get(bb);
    e.vop(cm.S.f64x2_sub);
    e.vop(cm.S.f64x2_add);
    e.set(err);
}

/// FMLA/FMLS (vector and by element) on D lanes without host FMA: Dekker
/// TwoProd + three Knuth TwoSums lane-wise. Handles both exact (rerr == 0 and
/// eerr == 0, including powers of two and signed zeros, leaving FPSR.IXC
/// unchanged) and inexact results (ORing FPSR.IXC if clear, using 0.49 *
/// half_ulp for powers of two and 0.99 * half_ulp otherwise).
/// Locals lq .. lq + 7 (lq + 3 also scratch for range checks).
fn emitFpMlaD(e: *Emit, v: V, at: At) void {
    e.x.vec.bc_reg = 0xff;
    const sub = v.x == 1;
    const is_sq = !v.bc and v.n == v.m;
    const m = lq;
    const n_ = cm.vloc(v.n & 31);
    const d_ = cm.vloc(v.d & 31);
    const t7 = lt + 7;
    if (!is_sq) {
        getM(e, v);
        e.set(m);
    }
    // Combined f64x2 input range check: |n|,|m|,|d| in [2^-443, 2^+438) or +-0.0
    // (3 v128.consts instead of 15!).
    e.get(n_);
    e.vop(cm.S.f64x2_abs);
    e.tee(lq + 1);
    if (!is_sq) {
        e.get(m);
        e.vop(cm.S.f64x2_abs);
        e.tee(lq + 2);
        e.vop(cm.S.f64x2_max);
    }
    e.get(d_);
    e.vop(cm.S.f64x2_abs);
    e.vop(cm.S.f64x2_max);
    k64x2(e, @bitCast(@as(f64, 0x1p+438)));
    e.vop(cm.S.f64x2_lt);
    if (is_sq) {
        e.get(lq + 1);
    } else {
        e.get(lq + 1);
        e.get(lq + 2);
        e.vop(cm.S.f64x2_min);
        e.tee(lq + 1);
    }
    k64x2(e, @bitCast(@as(f64, 0x1p-443)));
    e.vop(cm.S.f64x2_ge);
    e.get(lq + 1);
    k128(e, 0, 0);
    e.vop(cm.S.f64x2_eq);
    e.vop(v128_or);
    e.vop(v128_and);
    if (isSc(v)) { // lane 0 only
        k128(e, 0, ~@as(u64, 0));
        e.vop(v128_or);
    }
    e.vop(cm.S.i64x2_all_true);
    if (!e.x.fp_checked) {
        loadFpEnv(e, t7);
        e.get(t7);
        e.k64(@as(u64, (3 << c.FPCR_RMODE_SHIFT) | c.FPCR_FZ));
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.op(W.i32_and);
    }
    e.open(W.@"if", W.i32_t);
    {
        if (is_sq) {
            // Dekker TwoSquare(n_) -> p (lq+2), perr (lq+1): 1 split + 4 ops (saves 7 f64x2 ops!)
            splitV(e, n_, lq + 4, lq + 5, lq + 2);
            e.get(n_);
            e.get(n_);
            e.vop(cm.S.f64x2_mul);
            e.set(lq + 2); // p_pos
            e.get(lq + 4);
            e.get(lq + 4);
            e.vop(cm.S.f64x2_mul);
            e.get(lq + 2);
            e.vop(cm.S.f64x2_sub);
            e.get(lq + 4);
            e.get(lq + 4);
            e.vop(cm.S.f64x2_add);
            e.get(lq + 5);
            e.vop(cm.S.f64x2_mul);
            e.vop(cm.S.f64x2_add);
            e.get(lq + 5);
            e.get(lq + 5);
            e.vop(cm.S.f64x2_mul);
            e.vop(cm.S.f64x2_add);
            if (sub) e.vop(cm.S.f64x2_neg);
            e.set(lq + 1);
            if (sub) {
                e.get(lq + 2);
                e.vop(cm.S.f64x2_neg);
                e.set(lq + 2);
            }
        } else {
            // u = +-n (lq + 1); split u (hi lq + 4, lo lq + 5) and m (hi lq + 6, lo lq + 7)
            e.get(n_);
            if (sub) e.vop(cm.S.f64x2_neg);
            e.set(lq + 1);
            splitV(e, lq + 1, lq + 4, lq + 5, lq + 2);
            splitV(e, m, lq + 6, lq + 7, lq + 2);
            // p = u * m (lq + 2); perr (lq + 1) = ((uh*mh - p) + uh*ml + ul*mh) + ul*ml
            e.get(lq + 1);
            e.get(m);
            e.vop(cm.S.f64x2_mul);
            e.set(lq + 2);
            e.get(lq + 4);
            e.get(lq + 6);
            e.vop(cm.S.f64x2_mul);
            e.get(lq + 2);
            e.vop(cm.S.f64x2_sub);
            e.get(lq + 4);
            e.get(lq + 7);
            e.vop(cm.S.f64x2_mul);
            e.vop(cm.S.f64x2_add);
            e.get(lq + 5);
            e.get(lq + 6);
            e.vop(cm.S.f64x2_mul);
            e.vop(cm.S.f64x2_add);
            e.get(lq + 5);
            e.get(lq + 7);
            e.vop(cm.S.f64x2_mul);
            e.vop(cm.S.f64x2_add);
            e.set(lq + 1);
        }
        // s, serr = TwoSum(p=lq+2, d)     -> lq + 4, lq + 5
        twoSumV(e, lq + 2, d_, lq + 4, lq + 5, lq + 3);
        // e = serr + perr (lq + 6); exact error |delta| <= 2^-53 * |e| (0 when serr == 0).
        e.get(lq + 5);
        e.get(lq + 1);
        e.vop(cm.S.f64x2_add);
        e.set(lq + 6);
        // FastTwoSum(s=lq+4, e=lq+6)      -> r (lq + 2), rerr (lq + 7)
        e.get(lq + 4);
        e.get(lq + 6);
        e.vop(cm.S.f64x2_add);
        e.tee(lq + 2);
        e.get(lq + 4);
        e.vop(cm.S.f64x2_sub);
        e.set(lq + 3);
        e.get(lq + 6);
        e.get(lq + 3);
        e.vop(cm.S.f64x2_sub);
        e.set(lq + 7);
        // r in range and |rerr| + e_bound < (pow2 ? 0.49 : 0.99) * 2^(exp(r) - 53)
        // where e_bound = (serr == 0) ? 0 : 2^-52 * |e| (preserves exact cancellation residue!).
        fmaRangeV(e, lq + 2);
        e.get(lq + 7);
        e.vop(cm.S.f64x2_abs);
        k64x2(e, @bitCast(@as(f64, 0x1p-52)));
        e.get(lq + 6);
        e.vop(cm.S.f64x2_abs);
        e.vop(cm.S.f64x2_mul);
        e.get(lq + 5);
        k128(e, 0, 0);
        e.vop(cm.S.f64x2_eq);
        e.vop(v128_andnot);
        e.vop(cm.S.f64x2_add);
        e.get(lq + 2);
        k64x2(e, 0x7ff0_0000_0000_0000);
        e.vop(v128_and);
        k64x2(e, @as(u64, 53) << 52);
        e.vop(cm.S.i64x2_sub);
        // scale = bitselect(0.5 - 2^-49, 1.0 - 2^-48, mantissa(r) == 0)
        k64x2(e, @bitCast(@as(f64, 0.5 - 0x1p-49)));
        k64x2(e, @bitCast(@as(f64, 1.0 - 0x1p-48)));
        e.get(lq + 2);
        k64x2(e, 0x000f_ffff_ffff_ffff);
        e.vop(v128_and);
        k64x2(e, 0);
        e.vop(cm.S.i64x2_eq);
        e.vop(v128_bitselect);
        e.vop(cm.S.f64x2_mul);
        e.vop(cm.S.f64x2_lt);
        e.vop(v128_and);
        // Or exact zero: r == +-0 && rerr == 0 && e == 0; restore -0.0 when s == -0.0.
        e.get(lq + 2);
        k128(e, 0, 0);
        e.vop(cm.S.f64x2_eq);
        e.get(lq + 7);
        k128(e, 0, 0);
        e.vop(cm.S.f64x2_eq);
        e.vop(v128_and);
        e.get(lq + 6);
        k128(e, 0, 0);
        e.vop(cm.S.f64x2_eq);
        e.vop(v128_and);
        e.vop(v128_or);
        if (isSc(v)) {
            k128(e, 0, ~@as(u64, 0));
            e.vop(v128_or);
        }
        e.vop(cm.S.i64x2_all_true);
    }
    e.op(W.@"else");
    e.k32(0);
    e.close();
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    // Restore -0.0 if s == -0.0 (only possible when p == -0.0 and d == -0.0, so r == +0.0).
    e.get(lq + 2);
    e.get(lq + 4);
    e.get(lq + 4);
    k64x2(e, @as(u64, 1) << 63);
    e.vop(cm.S.i64x2_eq);
    e.vop(v128_and);
    e.vop(v128_or);
    cm.setVq(e, v.d, !isSc(v));
    if (!e.x.fp_checked) {
        // OR IXC only when IXC was clear and some active lane was inexact:
        // exact_lane = (rerr == 0) & ((e == 0) | ((e - serr == perr) & (e - perr == serr))).
        e.get(t7);
        e.k64(@as(u64, c.FPSR_IXC) << 32);
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        e.get(lq + 7);
        k128(e, 0, 0);
        e.vop(cm.S.f64x2_eq);
        e.get(lq + 6);
        k128(e, 0, 0);
        e.vop(cm.S.f64x2_eq);
        e.get(lq + 6);
        e.get(lq + 5);
        e.vop(cm.S.f64x2_sub);
        e.get(lq + 1);
        e.vop(cm.S.f64x2_eq);
        e.get(lq + 6);
        e.get(lq + 1);
        e.vop(cm.S.f64x2_sub);
        e.get(lq + 5);
        e.vop(cm.S.f64x2_eq);
        e.vop(v128_and);
        e.vop(v128_or);
        e.vop(v128_and);
        if (isSc(v)) {
            k128(e, 0, ~@as(u64, 0));
            e.vop(v128_or);
        }
        e.vop(cm.S.i64x2_all_true);
        e.op(W.i32_eqz);
        orIxcV(e);
        e.close();
    }
    e.close();
}

fn emitFpMla(e: *Emit, v: V, at: At) void {
    if (e.x.fp_checked and e.x.fp_level == 3) {
        const dbl = v.size == 3;
        if (jc.fma_ok) {
            get(e, v.n);
            getMAt(e, v, at);
            get(e, v.d);
            e.vop(if (dbl)
                (if (v.x == 1) cm.S.f64x2_relaxed_nmadd else cm.S.f64x2_relaxed_madd)
            else if (v.x == 1) cm.S.f32x4_relaxed_nmadd else cm.S.f32x4_relaxed_madd);
        } else {
            get(e, v.d);
            get(e, v.n);
            getMAt(e, v, at);
            e.vop(if (dbl) cm.S.f64x2_mul else cm.S.f32x4_mul);
            e.vop(if (dbl)
                (if (v.x == 1) cm.S.f64x2_sub else cm.S.f64x2_add)
            else if (v.x == 1) cm.S.f32x4_sub else cm.S.f32x4_add);
        }
        setFpRes(e, v);
        return;
    }
    if (jc.fma_ok) return emitFpMlaFused(e, v, at);
    if (v.size == 3) return emitFpMlaD(e, v, at);
    e.x.vec.bc_reg = 0xff;
    const sub = v.x == 1;
    const m_loc = lq;
    const s_loc = lq + 1;
    const r0_loc = lq + 2;
    const r1_loc = lq + 3;
    const ok_loc = lq + 4;
    const t7 = lt + 7;
    var a_loc = cm.vloc(v.n & 31);
    var d_loc = cm.vloc(v.d & 31);
    if (isSc(v)) { // lane 0 of Vn and Vd in both lanes of the low half
        get(e, v.n);
        bcast0(e, false);
        e.set(lq + 6);
        get(e, v.d);
        bcast0(e, false);
        e.set(lq + 7);
        a_loc = lq + 6;
        d_loc = lq + 7;
    }
    const need_exact = !e.x.fp_checked;
    // Free locals for exact_f32 mask: when !isSc, lq+6 and lq+7 are free; when isSc, r1_loc (lq+3) is free!
    const ex0_loc: ?u32 = if (!need_exact) null else if (isSc(v)) lq + 3 else lq + 6;
    const ex1_loc: ?u32 = if (!need_exact or !v.q) null else lq + 7;
    if (v.bc) {
        // Broadcast element promoted to f64x2 once (eliminates shuffle + 2x promote).
        get(e, v.m);
        e.vlane(cm.S.f32x4_extract_lane, v.bidx[0] >> 2);
        e.op(0xbb); // f64.promote_f32
        e.vop(0x14); // f64x2.splat
    } else {
        getM(e, v);
    }
    e.set(m_loc);
    emitMlaPair(e, a_loc, m_loc, d_loc, false, sub, v.bc, s_loc, r0_loc, ex0_loc);
    if (v.q) {
        e.set(ok_loc);
        emitMlaPair(e, a_loc, m_loc, d_loc, true, sub, v.bc, s_loc, r1_loc, ex1_loc);
        e.get(ok_loc);
        e.vop(v128_and);
    }
    e.vop(cm.S.i64x2_all_true);
    if (need_exact) {
        loadFpEnv(e, t7);
        e.get(t7);
        e.k64(@as(u64, (3 << c.FPCR_RMODE_SHIFT) | c.FPCR_FZ));
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.op(W.i32_and);
    }
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    e.get(r0_loc);
    if (v.q) {
        e.get(r1_loc);
        shuffle(e, .{ 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23 });
    }
    if (isSc(v)) setFpRes(e, v) else cm.setV(e, v.d);
    if (need_exact) {
        e.get(t7);
        e.k64(@as(u64, c.FPSR_IXC) << 32);
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.get(ex0_loc.?);
        if (ex1_loc) |ex1| {
            e.get(ex1);
            e.vop(v128_and);
        }
        e.vop(cm.S.i64x2_all_true);
        e.op(W.i32_eqz);
        e.op(W.i32_and);
        orIxcV(e);
    }
    e.close();
}

fn emitFpCvtf(e: *Emit, v: V, at: At) void {
    if (e.x.fp_checked) {
        get(e, v.n);
        vop(e, v.code);
        cm.setVq(e, v.d, v.q);
        return;
    }
    const t7 = lt + 7;
    loadFpEnv(e, t7);
    e.get(t7);
    e.k64(@as(u32, @bitCast(fpcr_fast_mask)));
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.get(t7);
    e.k64(@as(u64, c.FPSR_IXC) << 32);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.i32_t);
    // Every integer through 2^24 in magnitude is exactly representable.
    // Mask inactive lanes before reducing the per-lane comparison.
    normOp(e, v, false, 0);
    if (v.x == 0) e.vop(op_abs[2]);
    k32x4(e, 0x0100_0001);
    e.vop(cm.S.i32x4_lt_u);
    e.vop(cm.S.i32x4_all_true);
    e.op(W.@"else");
    e.k32(1);
    e.close();
    e.op(W.i32_and);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    get(e, v.n);
    vop(e, v.code);
    cm.setVq(e, v.d, v.q);
    e.close();
}

fn emitFpCvtz(e: *Emit, v: V, at: At) void {
    // At fp_level >= 2, FPCR.FZ == 0 and FPSR.IOC/IXC are already sticky:
    // Wasm `i32x4.trunc_sat_f32x4_{s,u}` is 100% bit-exact for ALL 2^32 f32 inputs
    // (NaN -> 0, overflow -> saturate, fractional -> truncate)!
    if (e.x.fp_checked and e.x.fp_level >= 2) {
        get(e, v.n);
        vop(e, v.code);
        cm.setVq(e, v.d, v.q);
        return;
    }
    const a_loc = lq;
    if (e.x.fp_checked and !v.q) {
        get(e, v.n);
        e.tee(a_loc);
        if (v.x == 1) {
            k32x4(e, 0xbf80_0000); // -1.0f
            e.vop(cm.S.f32x4_gt);
            e.get(a_loc);
            k32x4(e, 0x4f80_0000); // 2^32
            e.vop(cm.S.f32x4_lt);
        } else {
            k32x4(e, 0xcf00_0000); // -2^31
            e.vop(cm.S.f32x4_ge);
            e.get(a_loc);
            k32x4(e, 0x4f00_0000); // 2^31
            e.vop(cm.S.f32x4_lt);
        }
        e.vop(v128_and);
        e.vop(cm.S.i32x4_bitmask);
        e.k32(0b0011);
        e.op(W.i32_and);
        e.k32(0b0011);
        e.op(W.i32_ne);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        vecFpSlow(e, v, at);
        e.op(W.@"else");
        e.get(a_loc);
        vop(e, v.code);
        cm.setV64(e, v.d);
        e.close();
        return;
    }
    normOp(e, v, false, 0x4080_0000);
    e.set(a_loc);
    e.get(a_loc);
    if (v.x == 1) {
        k32x4(e, 0xbf80_0000); // -1.0f
        e.vop(cm.S.f32x4_gt);
        e.get(a_loc);
        k32x4(e, 0x4f80_0000); // 2^32
        e.vop(cm.S.f32x4_lt);
    } else {
        k32x4(e, 0xcf00_0000); // -2^31
        e.vop(cm.S.f32x4_ge);
        e.get(a_loc);
        k32x4(e, 0x4f00_0000); // 2^31
        e.vop(cm.S.f32x4_lt);
    }
    e.vop(v128_and);
    e.vop(cm.S.i32x4_all_true);
    if (!e.x.fp_checked) {
        const ixc: u64 = @as(u64, c.FPSR_IXC) << 32;
        e.ptrX();
        e.mem(W.i64_load, 2, fpcr_off);
        e.k64(@as(u64, c.FPCR_FZ) | ixc);
        e.op(W.i64_and);
        e.k64(ixc);
        e.op(W.i64_eq);
        e.op(W.i32_and);
    }
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    e.get(a_loc);
    vop(e, v.code);
    cm.setVq(e, v.d, v.q);
    e.close();
}

// ---- AdvSIMD FP fast paths: scalar forms, rounding, conversions --------------------
//
// Scalar forms (sh 1) reuse the vector paths with lane 0 (or Vm's element)
// broadcast to every lane (normOp, bcast0), so the guards see only that
// value, and keep only lane 0 of the result (setFpRes). FRINT* and FCVT* to
// an integer round with wasm's ceil/floor/trunc/nearest (FRINTA: trunc, then
// away from zero where the cut fraction is at least one half), exact and
// flag-free for a lane that is not a NaN (and not a denormal under FZ);
// the conversions then check the rounded lanes against the integer range
// (no IOC), and FRINTX and the conversions OR in IXC where a rounded lane
// differs from its input. SCVTF/UCVTF on D lanes convert lane by lane:
// exact for integers of at most 53 significant bits (any rounding mode),
// else with FPCR.RMode = nearest and IXC ORed in. FCVTL is exact for a
// non-NaN (FZ: non-denormal) single; FCVTN needs nearest and each result a
// normal single with biased exponent 2..253 or a zero from a zero, then
// IXC where the round trip differs.

const rnd_n = 0; // nearest, ties to even
const rnd_m = 1; // towards minus infinity
const rnd_p = 2; // towards plus infinity
const rnd_z = 3; // towards zero
const rnd_a = 4; // nearest, ties away from zero
const rnd_x = 5; // FPCR.RMode, IXC when inexact (FRINTX)
const rnd_i = 6; // FPCR.RMode (FRINTI)

const f32x4_ceil: u32 = 0x67;
const f32x4_floor: u32 = 0x68;
const f32x4_trunc: u32 = 0x69;
const f32x4_nearest: u32 = 0x6a;
const f64x2_ceil: u32 = 0x74;
const f64x2_floor: u32 = 0x75;
const f64x2_trunc: u32 = 0x7a;
const f64x2_nearest: u32 = 0x94;

fn isSc(v: V) bool {
    return v.sh == 1;
}

/// Replace the v128 on the stack by its lane 0 in every lane.
fn bcast0(e: *Emit, dbl: bool) void {
    k128(e, 0, 0);
    shuffle(e, if (dbl) .{ 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7 } else .{ 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3 });
}

/// Pop an AdvSIMD FP result into Vd: Q = 0 zeroes the upper half, a scalar
/// form everything above lane 0.
fn setFpRes(e: *Emit, v: V) void {
    if (isSc(v) and v.size == 2) {
        k128(e, 0xffff_ffff, 0);
        e.vop(v128_and);
    }
    cm.setVq(e, v.d, v.q and !isSc(v));
}

/// Pop the i32 "inexact" and, if set, OR IXC into FPSR.
fn orIxcV(e: *Emit) void {
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    e.ptrX();
    e.ptrX();
    e.mem(W.i32_load, 2, fpsr_off);
    e.k32(@bitCast(c.FPSR_IXC));
    e.op(W.i32_or);
    e.mem(W.i32_store, 2, fpsr_off);
    e.close();
}

/// Push the v128 mask "bit `b` of FPCR.RMode is set" in every lane.
fn rmodeMask(e: *Emit, b: u5) void {
    e.k32(0);
    e.ptrX();
    e.mem(W.i32_load, 2, fpcr_off);
    e.k32(c.FPCR_RMODE_SHIFT + b);
    e.op(W.i32_shr_u);
    e.k32(1);
    e.op(W.i32_and);
    e.op(W.i32_sub);
    e.vop(cm.S.i32x4_splat);
}

/// Push the lanes of local l rounded to integral values by `rnd` (scratch:
/// local t). Exact for every lane that is not a NaN.
fn roundV(e: *Emit, l: u32, dbl: bool, rnd: u8, t: u32) void {
    const nearest = if (dbl) f64x2_nearest else f32x4_nearest;
    const floor = if (dbl) f64x2_floor else f32x4_floor;
    const ceil = if (dbl) f64x2_ceil else f32x4_ceil;
    const trunc = if (dbl) f64x2_trunc else f32x4_trunc;
    switch (rnd) {
        rnd_n, rnd_m, rnd_p, rnd_z => {
            e.get(l);
            e.vop(([4]u32{ nearest, floor, ceil, trunc })[rnd]);
        },
        rnd_a => {
            // t = trunc(x); |x - t| (exact) >= 1/2 ? t + copysign(1, x) : t
            e.get(l);
            e.vop(trunc);
            e.set(t);
            e.get(t);
            e.get(l);
            if (dbl) k64x2(e, 1 << 63) else k32x4(e, 1 << 31);
            e.vop(v128_and);
            if (dbl) k64x2(e, 0x3ff0_0000_0000_0000) else k32x4(e, 0x3f80_0000);
            e.vop(v128_or);
            e.vop(if (dbl) cm.S.f64x2_add else cm.S.f32x4_add);
            e.get(t);
            e.get(l);
            e.get(t);
            e.vop(if (dbl) cm.S.f64x2_sub else cm.S.f32x4_sub);
            e.vop(if (dbl) cm.S.f64x2_abs else cm.S.f32x4_abs);
            if (dbl) k64x2(e, 0x3fe0_0000_0000_0000) else k32x4(e, 0x3f00_0000);
            e.vop(if (dbl) cm.S.f64x2_ge else cm.S.f32x4_ge);
            emitLaneSelect(e, if (dbl) 3 else 2);
        },
        else => {
            // RMode RN nearest, RP ceil, RM floor, RZ trunc: bit 1 picks
            // floor/trunc over nearest/ceil, bit 0 the second of each
            e.get(l);
            e.vop(trunc);
            e.get(l);
            e.vop(floor);
            rmodeMask(e, 0);
            emitLaneSelect(e, 2);
            e.get(l);
            e.vop(ceil);
            e.get(l);
            e.vop(nearest);
            rmodeMask(e, 0);
            emitLaneSelect(e, 2);
            rmodeMask(e, 1);
            emitLaneSelect(e, 2);
        },
    }
}

/// FRINT* (vector): no lane a NaN, with FZ no lane a denormal; FRINTX ORs
/// in IXC where a lane changed.
fn emitFpRint(e: *Emit, v: V, at: At) void {
    const dbl = v.size == 3;
    if (e.x.fp_checked and e.x.fp_level == 3) {
        if (v.x != rnd_a) {
            const r = if (v.x >= rnd_x) rnd_n else v.x;
            const ops_r = if (dbl) [4]u32{ f64x2_nearest, f64x2_floor, f64x2_ceil, f64x2_trunc } else [4]u32{ f32x4_nearest, f32x4_floor, f32x4_ceil, f32x4_trunc };
            get(e, v.n);
            e.vop(ops_r[r]);
        } else {
            get(e, v.n);
            e.set(lq);
            roundV(e, lq, dbl, rnd_a, lq + 2);
        }
        cm.setVq(e, v.d, v.q);
        return;
    }
    const a_loc = lq;
    const r_loc = lq + 1;
    normOp(e, v, false, 0x4080_0000);
    e.set(a_loc);
    roundV(e, a_loc, dbl, v.x, lq + 2);
    e.set(r_loc);
    e.get(a_loc);
    e.get(a_loc);
    e.vop(if (dbl) cm.S.f64x2_eq else cm.S.f32x4_eq);
    e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
    andFzClear(e);
    e.open(W.@"if", W.void_t);
    e.get(r_loc);
    cm.setVq(e, v.d, v.q);
    if (v.x == rnd_x and !e.x.fp_checked) {
        e.get(r_loc);
        e.get(a_loc);
        e.vop(if (dbl) cm.S.f64x2_ne else cm.S.f32x4_ne);
        e.vop(v128_any_true);
        orIxcV(e);
    }
    e.op(W.@"else");
    vecFpSlow(e, v, at);
    e.close();
}

/// FCVT{N,M,P,Z,A}{S,U} (vector): every rounded lane in the integer range
/// (signed [-2^(n-1), 2^(n-1)), unsigned (-1, 2^n); a NaN fails both), with
/// FZ no lane a denormal; IXC where a lane was not integral. D lanes are
/// converted lane by lane (no i64x2 conversion in wasm).
fn emitFpCvti(e: *Emit, v: V, at: At) void {
    const dbl = v.size == 3;
    const unsigned = v.code2 == 1;
    // At fp_level >= 2, FPCR.FZ == 0 and FPSR.IOC/IXC are sticky: roundV +
    // trunc_sat is 100% bit-exact for all NaN/Inf/out-of-range/normal inputs!
    if (e.x.fp_checked and e.x.fp_level >= 2) {
        const r_loc = lq + 1;
        if (v.x == rnd_z) {
            get(e, v.n);
        } else {
            get(e, v.n);
            e.set(lq);
            roundV(e, lq, dbl, v.x, lq + 2);
        }
        if (dbl) {
            e.set(r_loc);
            e.get(r_loc);
            e.vlane(cm.S.f64x2_extract_lane, 0);
            e.op(0xfc);
            e.op(if (unsigned) 0x07 else 0x06); // i64.trunc_sat_f64_u / _s
            e.vop(cm.S.i64x2_splat);
            e.get(r_loc);
            e.vlane(cm.S.f64x2_extract_lane, 1);
            e.op(0xfc);
            e.op(if (unsigned) 0x07 else 0x06);
            e.vlane(cm.S.i64x2_replace_lane, 1);
        } else {
            e.vop(if (unsigned) cm.S.i32x4_trunc_sat_f32x4_u else cm.S.i32x4_trunc_sat_f32x4_s);
        }
        cm.setVq(e, v.d, v.q);
        return;
    }
    const a_loc = lq;
    const r_loc = lq + 1;
    normOp(e, v, false, 0x4080_0000);
    e.set(a_loc);
    roundV(e, a_loc, dbl, v.x, lq + 2);
    e.set(r_loc);
    e.get(r_loc);
    if (dbl)
        k64x2(e, if (unsigned) 0xbff0_0000_0000_0000 else 0xc3e0_0000_0000_0000) // -1, -2^63
    else
        k32x4(e, if (unsigned) 0xbf80_0000 else 0xcf00_0000); // -1, -2^31
    e.vop(if (unsigned) (if (dbl) cm.S.f64x2_gt else cm.S.f32x4_gt) else (if (dbl) cm.S.f64x2_ge else cm.S.f32x4_ge));
    e.get(r_loc);
    if (dbl)
        k64x2(e, if (unsigned) 0x43f0_0000_0000_0000 else 0x43e0_0000_0000_0000) // 2^64, 2^63
    else
        k32x4(e, if (unsigned) 0x4f80_0000 else 0x4f00_0000); // 2^32, 2^31
    e.vop(if (dbl) cm.S.f64x2_lt else cm.S.f32x4_lt);
    e.vop(v128_and);
    e.vop(if (dbl) cm.S.i64x2_all_true else cm.S.i32x4_all_true);
    andFzClear(e);
    e.open(W.@"if", W.void_t);
    if (dbl) {
        k128(e, 0, 0);
        for (0..2) |i| {
            e.get(r_loc);
            e.vlane(cm.S.f64x2_extract_lane, @intCast(i));
            e.op(if (unsigned) W.i64_trunc_f64_u else W.i64_trunc_f64_s);
            e.vlane(cm.S.i64x2_replace_lane, @intCast(i));
        }
    } else {
        e.get(r_loc);
        e.vop(if (unsigned) cm.S.i32x4_trunc_sat_f32x4_u else cm.S.i32x4_trunc_sat_f32x4_s);
    }
    cm.setVq(e, v.d, v.q);
    if (!e.x.fp_checked) {
        e.get(r_loc);
        e.get(a_loc);
        e.vop(if (dbl) cm.S.f64x2_ne else cm.S.f32x4_ne);
        e.vop(v128_any_true);
        orIxcV(e);
    }
    e.op(W.@"else");
    vecFpSlow(e, v, at);
    e.close();
}

/// SCVTF, UCVTF (vector, D lanes), lane by lane: an integer of at most 53
/// significant bits (clz + ctz of its magnitude >= 11) is exact in every
/// rounding mode; otherwise FPCR.RMode must be nearest, and IXC is ORed in.
fn emitFpCvtf2(e: *Emit, v: V, at: At) void {
    const unsigned = v.x == 1;
    if (e.x.fp_checked) {
        // RMode == nearest and FPSR.IXC already set: unconditional conversion (no 18B v128.const 0!).
        get(e, v.n);
        e.vlane(cm.S.i64x2_extract_lane, 0);
        e.op(if (unsigned) W.f64_convert_i64_u else W.f64_convert_i64_s);
        e.vop(0x14); // f64x2.splat
        get(e, v.n);
        e.vlane(cm.S.i64x2_extract_lane, 1);
        e.op(if (unsigned) W.f64_convert_i64_u else W.f64_convert_i64_s);
        e.vlane(cm.S.f64x2_replace_lane, 1);
        cm.setV(e, v.d);
        return;
    }
    for (0..2) |i| {
        const li: u8 = @intCast(i);
        get(e, v.n);
        e.vlane(cm.S.i64x2_extract_lane, li);
        e.set(lu + li);
        if (unsigned) e.get(lu + li) else {
            e.k64(0);
            e.get(lu + li);
            e.op(W.i64_sub);
            e.get(lu + li);
            e.get(lu + li);
            e.k64(0);
            e.op(W.i64_lt_s);
            e.op(W.select);
        }
        e.set(lu + 2);
        e.get(lu + 2);
        e.op(W.i64_clz);
        e.get(lu + 2);
        e.op(W.i64_ctz);
        e.op(W.i64_add);
        e.k64(11);
        e.op(W.i64_lt_u);
        if (i > 0) e.op(W.i32_or);
    }
    e.set(lw); // some lane is inexact
    if (e.x.fp_checked) e.k32(1) else fpcrFast(e);
    e.get(lw);
    e.op(W.i32_eqz);
    e.op(W.i32_or);
    e.open(W.@"if", W.void_t);
    k128(e, 0, 0);
    for (0..2) |i| {
        e.get(lu + @as(u32, @intCast(i)));
        e.op(if (unsigned) W.f64_convert_i64_u else W.f64_convert_i64_s);
        e.vlane(cm.S.f64x2_replace_lane, @intCast(i));
    }
    cm.setV(e, v.d);
    e.get(lw);
    orIxcV(e);
    e.op(W.@"else");
    vecFpSlow(e, v, at);
    e.close();
}

/// FCVTL, FCVTL2 (S to D): exact for lanes that are not NaNs (with FZ, not
/// denormals either), in any rounding mode.
fn emitFpCvtl(e: *Emit, v: V, at: At) void {
    if (v.size == 2) return emitFpCvtlHalf(e, v, at);
    if (e.x.fp_checked and e.x.fp_level == 3) {
        get(e, v.n);
        if (v.q) {
            get(e, v.n);
            shuffle(e, .{ 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7 });
        }
        e.vop(cm.S.f64x2_promote_low_f32x4);
        cm.setV(e, v.d);
        return;
    }
    get(e, v.n);
    k128(e, 0, 0);
    shuffle(e, if (v.q) .{ 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 } else .{ 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23 });
    e.set(lq);
    e.get(lq);
    e.get(lq);
    e.vop(cm.S.f32x4_eq);
    e.vop(cm.S.i32x4_all_true);
    andFzClear(e);
    e.open(W.@"if", W.void_t);
    e.get(lq);
    e.vop(cm.S.f64x2_promote_low_f32x4);
    cm.setV(e, v.d);
    e.op(W.@"else");
    vecFpSlow(e, v, at);
    e.close();
}

/// FCVTL, FCVTL2 (H to S) as generic.zig's FCVT Sd, Hn lane by lane: every
/// lane a zero or normal half (exact under any FPCR, no flags), else
/// vecFpSlow. Locals: lq the halves, lq + 1 their magnitudes, lq + 2 the
/// zero lanes.
fn emitFpCvtlHalf(e: *Emit, v: V, at: At) void {
    const h_loc = lq;
    const m_loc = lq + 1;
    const z_loc = lq + 2;
    get(e, v.n);
    e.vop(if (v.q) cm.S.i32x4_extend_high_i16x8_u else cm.S.i32x4_extend_low_i16x8_u);
    e.tee(h_loc);
    k32x4(e, 0x7fff);
    e.vop(v128_and);
    e.tee(m_loc);
    k32x4(e, 0x400);
    e.vop(cm.S.i32x4_sub);
    k32x4(e, 0x7800);
    e.vop(cm.S.i32x4_lt_u);
    e.get(m_loc);
    k32x4(e, 0);
    e.vop(cm.S.i32x4_eq);
    e.tee(z_loc);
    e.vop(v128_or);
    e.vop(cm.S.i32x4_all_true);
    e.open(W.@"if", W.void_t);
    e.get(h_loc);
    e.get(m_loc);
    e.vop(v128_xor);
    e.k32(16);
    e.vop(cm.S.i32x4_shl);
    e.get(m_loc);
    k32x4(e, (127 - 15) << 10);
    e.vop(cm.S.i32x4_add);
    e.k32(13);
    e.vop(cm.S.i32x4_shl);
    e.get(z_loc);
    e.vop(v128_andnot);
    e.vop(v128_or);
    cm.setV(e, v.d);
    e.op(W.@"else");
    vecFpSlow(e, v, at);
    e.close();
}

/// FCVTN, FCVTN2 (D to S): FPCR.RMode nearest, each result lane a normal
/// single with biased exponent 2..253 (not tiny, no overflow) or a zero
/// from a zero input; IXC where it does not convert back exactly.
fn emitFpCvtn(e: *Emit, v: V, at: At) void {
    if (e.x.fp_checked and e.x.fp_level == 3) {
        if (v.q) {
            get(e, v.d);
            get(e, v.n);
            e.vop(cm.S.f32x4_demote_f64x2_zero);
            shuffle(e, .{ 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23 });
            cm.setV(e, v.d);
        } else {
            get(e, v.n);
            e.vop(cm.S.f32x4_demote_f64x2_zero);
            cm.setV(e, v.d);
        }
        return;
    }
    const a_loc = lq;
    const r_loc = lq + 1;
    get(e, v.n);
    e.set(a_loc);
    e.get(a_loc);
    e.vop(cm.S.f32x4_demote_f64x2_zero);
    e.set(r_loc);
    inRangeMask(e, r_loc, false);
    isZeroMask(e, r_loc, false);
    isZeroMask(e, a_loc, true);
    k128(e, 0, 0);
    shuffle(e, .{ 0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 16, 17, 18, 19 }); // the D masks as S lanes 0, 1
    e.vop(v128_and);
    e.vop(v128_or);
    k128(e, 0, ~@as(u64, 0)); // lanes 2, 3 are not results
    e.vop(v128_or);
    e.vop(cm.S.i32x4_all_true);
    if (!e.x.fp_checked) {
        fpcrFast(e);
        e.op(W.i32_and);
    }
    e.open(W.@"if", W.void_t);
    if (v.q) {
        get(e, v.d);
        e.get(r_loc);
        shuffle(e, .{ 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23 });
        cm.setV(e, v.d);
    } else {
        e.get(r_loc);
        cm.setV(e, v.d); // f32x4.demote_f64x2_zero already zeroed upper 64 bits
    }
    if (!e.x.fp_checked) {
        e.get(r_loc);
        e.vop(cm.S.f64x2_promote_low_f32x4);
        e.get(a_loc);
        e.vop(cm.S.f64x2_ne);
        e.vop(v128_any_true);
        orIxcV(e);
    }
    e.op(W.@"else");
    vecFpSlow(e, v, at);
    e.close();
}

/// FMAXV, FMINV, FMAXNMV, FMINNMV (4S) by halving: for lanes that are not
/// NaNs (wasm's result is then not a NaN; with FZ no lane a denormal) the
/// order of the reduction does not matter, also for signed zeros.
fn emitFpAcross(e: *Emit, v: V, at: At) void {
    const fast = e.x.fp_checked and e.x.fp_level == 3;
    const mm_code = if (fast) fpMinmaxCode(v.code) else v.code;
    get(e, v.n);
    e.tee(lq + 1);
    e.get(lq + 1);
    e.get(lq + 1);
    shuffle(e, .{ 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7 });
    vop(e, mm_code);
    e.tee(lq);
    e.get(lq);
    e.get(lq);
    shuffle(e, .{ 4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15 });
    vop(e, mm_code);
    if (fast) {
        k128(e, 0xffff_ffff, 0);
        e.vop(v128_and);
        cm.setV(e, v.d);
        return;
    }
    e.set(lq);
    e.get(lq);
    e.get(lq);
    e.vop(cm.S.f32x4_eq);
    e.vlane(cm.S.i32x4_extract_lane, 0);
    andFzClear(e);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    vecFpSlow(e, v, at);
    e.op(W.@"else");
    e.get(lq);
    k128(e, 0xffff_ffff, 0);
    e.vop(v128_and);
    cm.setV(e, v.d);
    e.close();
}

/// Push ror(x, k0) ^ ror(x, k1) ^ (x >> k2) per 32/64-bit lane of local l.
fn sigmaV(e: *Emit, l: u32, k: [3]u8, wide: bool) void {
    ror(e, l, k[0], wide);
    ror(e, l, k[1], wide);
    vop(e, v128_xor);
    shrLanes(e, l, k[2], wide);
    vop(e, v128_xor);
}

/// Whether `v` accesses guest memory (used by `emit.zig:scanMemberDemand` to
/// allocate `l_perm32` and `l_mem32` under `CAP_HW_MMU`).
pub fn isMem(v: V) bool {
    return switch (v.k) {
        .ld1, .st1, .ldn, .stn, .ldpv, .stpv, .ldlane, .stlane, .ldrep => true,
        else => false,
    };
}

inline fn guestMem(e: *Emit, opc: u8, alignment: u8, off: u64) void {
    if (e.hw_mmu) e.mem1(opc, alignment, off) else e.mem(opc, alignment, off);
}

inline fn guestVmem(e: *Emit, code: u32, off: u64) void {
    if (e.hw_mmu) {
        e.vmem1(code, 0, off);
    } else {
        e.vop(code);
        e.uleb(0);
        e.uleb(off);
    }
}

fn vecAddrCheck(e: *Emit, at: At, load: bool, total: u64, keep: bool) void {
    if (e.hw_mmu) {
        e.hwPermCheck(at.k, at.pc, !load, total, total);
        if (keep) {
            if (e.hasPtrs()) e.set(cm.l_mem32) else {
                e.op(W.i64_ext_u);
                e.set(lu);
            }
        }
    } else {
        if (load) e.tlbCheckSplit(at.k, at.pc, total) else e.tlbCheck(at.k, at.pc, jc.tlb_w_off, total);
        if (keep) {
            if (e.mem32) e.op(W.i64_ext_u);
            e.set(lu);
        }
    }
}

fn pushVecAddr(e: *Emit) void {
    if (e.hw_mmu and e.hasPtrs()) {
        e.get(cm.l_mem32);
    } else {
        e.get(lu);
        e.addr();
    }
}

// ---- LD1, ST1 (multiple structures) ---------------------------------------------------

fn ldst1(e: *Emit, v: V, at: At) void {
    const per: u64 = if (v.q) 16 else 8;
    const load = v.k == .ld1;
    cm.get(e, v.n);
    e.set(cm.l_va);
    vecAddrCheck(e, at, load, per * v.sh, v.sh > 1);
    for (0..v.sh) |j| {
        const r: u8 = @intCast((v.d + j) & 31);
        if (v.sh > 1) pushVecAddr(e);
        if (load) {
            guestVmem(e, if (v.q) cm.S.v128_load else cm.S.v128_load64_zero, per * j);
            cm.setV(e, r);
        } else {
            get(e, r);
            guestVmem(e, if (v.q) cm.S.v128_store else cm.S.v128_store64_lane, per * j);
            if (!v.q) e.op(0); // lane
        }
    }
    if (v.x != 0) {
        cm.get(e, v.n);
        if (v.x == 1) e.k64(v.imm) else cm.get(e, v.m);
        e.op(W.i64_add);
        cm.set(e, v.n);
    }
}

// ---- LD2-LD4, ST2-ST4 (multiple structures) -------------------------------------------

fn ldstN(e: *Emit, v: V, at: At) void {
    const selem: usize = v.sh; // 2..4
    const per: usize = if (v.q) 16 else 8;
    const total: usize = per * selem; // 16, 24, 32, 48, 64
    const chunks: usize = (total + 15) / 16; // 1..4
    const esz: usize = @as(usize, 1) << v.size;
    const load = v.k == .ldn;
    cm.get(e, v.n);
    e.set(cm.l_va);
    vecAddrCheck(e, at, load, total, true);
    if (load) {
        for (0..chunks) |ci| {
            pushVecAddr(e);
            guestVmem(e, if (16 * ci + 16 <= total) cm.S.v128_load else cm.S.v128_load64_zero, 16 * ci);
            e.set(lq + @as(u32, @intCast(ci)));
        }
        for (0..selem) |r| {
            var src: [16]u8 = @splat(0);
            for (0..per) |b| {
                const elem = b / esz;
                src[b] = @intCast((elem * selem + r) * esz + (b % esz));
            }
            if (chunks == 1) {
                e.get(lq + 0);
                e.get(lq + 0);
                shuffle(e, src);
            } else if (chunks == 2) {
                e.get(lq + 0);
                e.get(lq + 1);
                shuffle(e, src);
            } else if (chunks == 3) {
                var idx1: [16]u8 = @splat(0);
                var idx2: [16]u8 = @splat(0);
                for (0..per) |b| {
                    if (src[b] < 32) {
                        idx1[b] = src[b];
                        idx2[b] = @intCast(b);
                    } else {
                        idx2[b] = 16 + (src[b] - 32);
                    }
                }
                e.get(lq + 0);
                e.get(lq + 1);
                shuffle(e, idx1);
                e.get(lq + 2);
                shuffle(e, idx2);
            } else {
                var idx1: [16]u8 = @splat(0);
                var idx2: [16]u8 = @splat(0);
                var idx3: [16]u8 = @splat(0);
                for (0..per) |b| {
                    if (src[b] < 32) {
                        idx1[b] = src[b];
                        idx3[b] = @intCast(b);
                    } else {
                        idx2[b] = src[b] - 32;
                        idx3[b] = @intCast(16 + b);
                    }
                }
                e.get(lq + 0);
                e.get(lq + 1);
                shuffle(e, idx1);
                e.get(lq + 2);
                e.get(lq + 3);
                shuffle(e, idx2);
                shuffle(e, idx3);
            }
            cm.setVq(e, @intCast((v.d + r) & 31), v.q);
        }
    } else {
        for (0..chunks) |ci| {
            const base_b = 16 * ci;
            const clen = @min(16, total - base_b);
            pushVecAddr(e);
            if (selem == 2) {
                var idx: [16]u8 = @splat(0);
                for (0..clen) |j| {
                    const mb = base_b + j;
                    const ge = mb / esz;
                    const r = ge % 2;
                    const rb = (ge / 2) * esz + (mb % esz);
                    idx[j] = @intCast(r * 16 + rb);
                }
                get(e, v.d);
                get(e, v.d + 1);
                shuffle(e, idx);
            } else if (selem == 3) {
                var idx1: [16]u8 = @splat(0);
                var idx2: [16]u8 = @splat(0);
                for (0..clen) |j| {
                    const mb = base_b + j;
                    const ge = mb / esz;
                    const r = ge % 3;
                    const rb = (ge / 3) * esz + (mb % esz);
                    if (r < 2) {
                        idx1[j] = @intCast(r * 16 + rb);
                        idx2[j] = @intCast(j);
                    } else {
                        idx2[j] = @intCast(16 + rb);
                    }
                }
                get(e, v.d);
                get(e, v.d + 1);
                shuffle(e, idx1);
                get(e, v.d + 2);
                shuffle(e, idx2);
            } else {
                var idx1: [16]u8 = @splat(0);
                var idx2: [16]u8 = @splat(0);
                var idx3: [16]u8 = @splat(0);
                for (0..clen) |j| {
                    const mb = base_b + j;
                    const ge = mb / esz;
                    const r = ge % 4;
                    const rb = (ge / 4) * esz + (mb % esz);
                    if (r < 2) {
                        idx1[j] = @intCast(r * 16 + rb);
                        idx3[j] = @intCast(j);
                    } else {
                        idx2[j] = @intCast((r - 2) * 16 + rb);
                        idx3[j] = @intCast(16 + j);
                    }
                }
                get(e, v.d);
                get(e, v.d + 1);
                shuffle(e, idx1);
                get(e, v.d + 2);
                get(e, v.d + 3);
                shuffle(e, idx2);
                shuffle(e, idx3);
            }
            if (clen == 16) {
                guestVmem(e, cm.S.v128_store, 16 * ci);
            } else {
                guestVmem(e, cm.S.v128_store64_lane, 16 * ci);
                e.op(0);
            }
        }
    }
    if (v.x != 0) {
        cm.get(e, v.n);
        if (v.x == 1) e.k64(v.imm) else cm.get(e, v.m);
        e.op(W.i64_add);
        cm.set(e, v.n);
    }
}

/// LDP/STP of S, D, Q registers: one TLB/perm check over both, loads zero the
/// rest of each register; the writeback after the accesses (the base is
/// an X register, the data V registers: no overlap); Rt2 written after Rt.
fn pairEmit(e: *Emit, v: V, at: At) void {
    const n: u64 = @as(u64, 1) << v.size; // bytes per register (4 << (size - 2))
    const load = v.k == .ldpv;
    cm.get(e, v.n);
    if (v.x != 1) {
        e.k64(v.imm);
        e.op(W.i64_add);
    }
    e.set(cm.l_va);
    vecAddrCheck(e, at, load, 2 * n, true);
    for (0..2) |j| {
        const r = if (j == 0) v.d else v.m;
        pushVecAddr(e);
        if (load) {
            if (v.size == 3 and cm.isDOnly(e, r)) {
                guestMem(e, 0x2b, 0, n * j); // f64.load
                e.set(cm.vloc(r));
            } else if (v.size == 2 and cm.isSOnly(e, r)) {
                guestMem(e, 0x2a, 0, n * j); // f32.load
                e.set(cm.vloc(r));
            } else {
                guestVmem(e, switch (v.size) {
                    2 => cm.S.v128_load32_zero,
                    3 => cm.S.v128_load64_zero,
                    else => cm.S.v128_load,
                }, n * j);
                cm.setV(e, r);
            }
        } else {
            if (v.size == 3 and cm.isDOnly(e, r)) {
                e.get(cm.vloc(r));
                guestMem(e, 0x39, 0, n * j); // f64.store
            } else if (v.size == 2 and cm.isSOnly(e, r)) {
                e.get(cm.vloc(r));
                guestMem(e, 0x38, 0, n * j); // f32.store
            } else {
                get(e, r);
                guestVmem(e, switch (v.size) {
                    2 => cm.S.v128_store32_lane,
                    3 => cm.S.v128_store64_lane,
                    else => cm.S.v128_store,
                }, n * j);
                if (v.size != 4) e.op(0);
            }
        }
    }
    if (v.x == 1 or v.x == 3) {
        cm.get(e, v.n);
        e.k64(v.imm);
        e.op(W.i64_add);
        cm.set(e, v.n);
    }
}

/// LD1-LD4/ST1-ST4 of one lane, LD1R-LD4R: one TLB/perm check over the
/// structure's elements, then one access of 1 << size bytes per register.
fn ldstSingle(e: *Emit, v: V, at: At) void {
    const n: u64 = @as(u64, 1) << v.size;
    const total = n * v.sh; // 1..32
    cm.get(e, v.n);
    e.set(cm.l_va);
    vecAddrCheck(e, at, v.k != .stlane, total, v.sh > 1);
    for (0..v.sh) |j| {
        const r: u8 = @intCast((v.d + j) & 31);
        if (v.sh > 1) pushVecAddr(e);
        if (v.k != .ldrep) get(e, r);
        guestVmem(e, @as(u32, switch (v.k) {
            .ldlane => 0x54, // v128.load{8,16,32,64}_lane
            .stlane => 0x58, // v128.store{8,16,32,64}_lane
            else => 0x07, // v128.load{8,16,32,64}_splat
        }) + v.size, n * j);
        if (v.k != .ldrep) e.op(v.idx[0]);
        switch (v.k) {
            .ldlane => cm.setV(e, r),
            .stlane => {},
            else => cm.setVq(e, r, v.q),
        }
    }
    if (v.x != 0) {
        cm.get(e, v.n);
        if (v.x == 1) e.k64(v.imm) else cm.get(e, v.m);
        e.op(W.i64_add);
        cm.set(e, v.n);
    }
}

// ---- AES ---------------------------------------------------------------------------

/// Emission state: an AESE or AESD whose AddRoundKey is done (the state in
/// `l_aes`) and whose (Inv)ShiftRows and (Inv)SubBytes are not, pending for
/// register `pend`: the next op, if it is AESMC (AESIMC) of that register
/// into itself, does all three in one T-table round; anything else writes
/// the pending register first (`flush`: before the next op, and on every
/// path out, `sync`). Nothing can leave between the two ops of a pair (both
/// are translated, neither can fault), so the fused pair is exact.
pub const Ext = struct {
    fp_end: usize = 0,
    seg: Seg = .{},
    pend: u8 = no_pend,
    dec: bool = false,
    /// In-block by-element broadcast cache stored in `l_aes` (`l_q + 7`) when
    /// no AES op is pending (`pend == no_pend`).
    bc_k: usize = std.math.maxInt(usize),
    bc_reg: u8 = 0xff,
    bc_bidx: [16]u8 = undefined,

    pub fn initInPlace(ext: *Ext) void {
        ext.fp_end = 0;
        ext.seg = .{};
        ext.pend = no_pend;
        ext.dec = false;
        ext.bc_k = std.math.maxInt(usize);
        ext.bc_reg = 0xff;
    }
};
const no_pend: u8 = 0xff;

pub fn beginMember(e: *Emit) void {
    e.x.vec.initInPlace();
}

// ---- FP check segments --------------------------------------------------------
//
// In a member behind an FP entry check, a run of ops that write registers
// only (loads into V registers, .4s FADD/FSUB/FMUL/FMLA/FMLS, ALU ops that
// leave NZCV alone) tests its FP results once, at its end. A failure, or a
// load that misses, puts back the registers that the run overwrote after
// reading them and hands the run's first op back: nothing else changed, so
// the interpreter runs all of it again.
//
// What is tested (level 1: FPSR.IXC is set):
// - Factors: every lane of a factor is zero or at least 2^-51 in magnitude.
//   Products are then multiples of 2^-148, and so are their sums with any
//   binary32 number multiples of 2^-149: a tiny result is exact, no UFC.
// - Results: an infinity or a NaN goes on into the result of every add,
//   subtract, multiply and multiply-add that takes it as a whole operand, so
//   only the results that no later op of the run takes so are tested.
// At level 2 only NaNs matter, and factors are not tested.

pub const Seg = struct {
    on: bool = false,
    scalar: bool = false,
    dbl: bool = false,
    saves_flags: bool = false,
    start: usize = 0,
    end: usize = 0,
    pc: u64 = 0,
    /// Registers to put back, in the order of their locals.
    vsave: u32 = 0,
    xsave: u32 = 0,
    /// Factors tested since they were written, whole or by lane (vector segments).
    tested: [32]u8 = @splat(0),
    /// Cached by-element broadcast in `l_seg_bc` (when `vsave` leaves a spare slot).
    bc_on: bool = false,
    bc_reg: u8 = 0xff,
    bc_bidx: [16]u8 = @splat(0),
    /// Vector segment tracking: lazy init & cached -1 constant in `l_seg_neg1`.
    has_fac: bool = false,
    have_min: bool = false,
    have_max: bool = false,
    neg1_on: bool = false,
    /// Scalar segment tracking (`scalar == true`).
    sc_have_max: bool = false,
    sc_have_min: bool = false,
    sc_needs_min: bool = false,
    sc_has_fma: bool = false,
    sc_q_reg: u8 = 0xff,
    sc_q_k: usize = std.math.maxInt(usize),
    sc_checked_fac: u32 = 0,
    dw_saved: u32 = 0,
    dw_seg: u32 = 0,
};
const l_seg_bc: u32 = cm.l_seg + cm.n_seg - 1;
const l_seg_neg1: u32 = cm.l_seg + cm.n_seg - 2;

fn segCheckable(v: V) bool {
    if (v.k == .fp_mla and !jc.fma_ok) return false;
    return fpCheckable(v) and (v.size == 2 or v.size == 3) and (v.k == .fp_mla or v.x <= 2);
}

/// What a segment may hold: ops that write V and X registers only, so that
/// running them again from the registers put back gives the same. A load may:
/// memory is read again, and no other access depends on the first read.
const SegOp = struct {
    ok: bool,
    fp: ?V = null,
    gen_fp: ?@import("generic.zig").Fast = null,
    use: Use = .{},
    is_mem: bool = false,
    is_pure: bool = false,
    writes_flags: bool = false,
};
fn segClass(e: *const Emit, o: anytype) SegOp {
    const gen = @import("generic.zig");
    switch (jit.family(o.h)) {
        .alu => {
            const u = jit.usage(o);
            if (u.flags_read or u.tpidr_read or u.tpidr_write) return .{ .ok = false };
            return .{ .ok = true, .use = u, .writes_flags = u.flags_write };
        },
        .bits => {
            const u = jit.usage(o);
            if (u.flags_read or u.flags_write or u.tpidr_read or u.tpidr_write) return .{ .ok = false };
            return .{ .ok = true, .use = u };
        },
        .mem => switch (o.h) {
            .ldr_q_i, .ldr_q_w, .ldr_q_r, .ldp_q, .ldp_q_w, .ldr_v, .ldr64_i, .ldr32_i => return .{ .ok = true, .use = jit.usage(o), .is_mem = true },
            else => return .{ .ok = false },
        },
        .none => {
            if (gen.decode(o.aux())) |gf| {
                if (gf.kind == .movi or gf.kind == .logic or gf.kind == .fmov1 or gf.kind == .fimm) {
                    return .{ .ok = true, .use = gen.usage(gf), .is_pure = true };
                }
                const is_chk = (gf.kind == .farith and gf.op != 1) or gf.kind == .fsqrt or (gf.kind == .fmadd and jc.fma_ok);
                if (is_chk and !cm.isDOnly(e, gf.d) and !cm.isSOnly(e, gf.d)) {
                    return .{ .ok = true, .gen_fp = gf, .use = gen.usage(gf) };
                }
                return .{ .ok = false };
            }
            const v = decode(@truncate(o.aux())) orelse return .{ .ok = false };
            if (segCheckable(v)) return .{ .ok = true, .fp = v, .use = usage(v) };
            if (v.k == .ld1 or v.k == .ldrep or v.k == .ldpv) {
                return .{ .ok = true, .use = usage(v), .is_mem = true };
            }
            // Pure non-FPSR, non-flag vector ops (FABS/FNEG, DUP/ZIP/UZP/EXT,
            // BSL, SMAX/SMIN, ADD/SUB, shifts, SDOT, ...) can bridge FP ops
            // inside one segment without breaking it.
            switch (v.k) {
                .bin, .mla, .cmtst, .cmhu64, .bsl, .un, .cmz, .shift, .sra, .ins_shift, .shll, .narrow, .shuf, .tbl, .across, .pair, .paird, .dot, .long, .immlog, .smov, .insx, .addlv, .addlp, .abd, .abdl, .halve, .clz, .rbit, .pmul, .rshr, .rsra, .rshrn, .hnarrow, .mul8, .urhadd32, .shlreg_bh, .shlreg, .rshlreg => {
                    if (enabled(@constCast(e), v)) return .{ .ok = true, .use = usage(v), .is_pure = true };
                },
                else => {},
            }
            return .{ .ok = false };
        },
        else => return .{ .ok = false },
    }
}

/// Fewest checked ops of a segment: its own test costs about as much as two
/// for .4s, or less than two for .2d / shared by-element broadcasts.
const seg_min = 3;

/// Before op `at` (locals current, no AESE pending): start a vector or scalar
/// FP check segment here if enough checked ops follow in one run.
pub fn segBefore(e: *Emit, at: At) void {
    const s = &e.x.vec.seg;
    if (s.on or !e.x.fp_checked or e.x.fp_calls or e.x.fp_level == 3 or at.k < s.end or at.k < e.x.vec.fp_end) return;
    if (e.x.fp_has_vec and segBeforeVec(e, at)) return;
    if (at.k >= e.x.scalar_end) segBeforeScalar(e, at);
}

fn segBeforeVec(e: *Emit, at: At) bool {
    const s = &e.x.vec.seg;
    const m = e.x.member;
    const c0 = segClass(e, m[at.k]);
    if (!c0.ok or c0.is_pure or c0.writes_flags) return false;
    const can_flags = !c0.is_mem and e.x.lm.active and e.x.lm.map[cm.l_nzcv] != 0xffff;
    var fps: usize = 0;
    var vec_fps: usize = 0;
    var gen_fmas: usize = 0;
    var bc_cnt: usize = 0;
    var seg_size: ?u2 = null;
    var end = at.k;
    var read: u32 = 0;
    var written: u32 = 0;
    var vsave: u32 = 0;
    var xsave: u32 = 0;
    var saves_flags = false;
    var vs: u32 = 0;
    var xs_: u32 = 0;
    var seen_flags = false;
    var seen_mul = false;
    var has_fac = false;
    var stopped_on_flags = false;
    for (m[at.k..], at.k..) |o, k| {
        const c1 = segClass(e, o);
        if (!c1.ok) break;
        if ((c1.use.vwrite & (e.x.d_only | e.x.s_only)) != 0) break;
        if (c1.writes_flags) {
            if (!can_flags) {
                stopped_on_flags = true;
                break;
            }
            seen_flags = true;
        }
        if (seen_flags and c1.is_mem) break;
        const op_sz: ?u2 = if (c1.fp) |fv| fv.size else if (c1.gen_fp) |gf| (if (gf.h == 1) @as(u2, 3) else @as(u2, 2)) else null;
        if (op_sz) |osz| {
            if (seg_size) |sz| {
                if (osz != sz) break;
            } else {
                seg_size = osz;
            }
        }
        read |= c1.use.vread & ~written;
        vs |= c1.use.vwrite & read;
        written |= c1.use.vwrite;
        xs_ |= c1.use.write;
        if (@popCount(vs) > cm.n_seg - 2 or @popCount(xs_) + @intFromBool(seen_flags) > cm.n_segx) break;
        if (op_sz != null) {
            fps += 1;
            if (c1.fp) |fv| {
                vec_fps += 1;
                if (fv.bc) bc_cnt += 1;
                if (fv.k == .fp_mla or fv.x == 2) seen_mul = true;
            } else if (c1.gen_fp) |gf| {
                if (gf.kind == .fmadd) {
                    gen_fmas += 1;
                    seen_mul = true;
                } else if (gf.kind == .farith and gf.op == 0) {
                    seen_mul = true;
                }
            }
            end = k + 1;
            vsave = vs;
            xsave = xs_;
            saves_flags = seen_flags;
            has_fac = seen_mul;
        }
    }
    const allow_two = (!saves_flags and vec_fps >= 1 and seg_size == @as(?u2, 3)) or gen_fmas >= 2;
    const min_ops: usize = if (allow_two) 2 else seg_min;
    if (fps < min_ops) {
        if (!stopped_on_flags and fps > 0) s.end = end;
        return false;
    }
    s.end = end;
    s.scalar = false;
    s.dbl = seg_size.? == 3;
    s.saves_flags = saves_flags;
    s.start = at.k;
    s.pc = at.pc;
    s.vsave = vsave;
    s.xsave = xsave;
    s.tested = @splat(0);
    s.bc_on = @popCount(vsave) < cm.n_seg - 2;
    s.bc_reg = 0xff;
    s.has_fac = e.x.fp_level == 1 and has_fac;
    s.have_min = false;
    s.have_max = false;
    s.neg1_on = s.has_fac and (@popCount(vsave) < cm.n_seg - 3);
    s.on = true;
    if (saves_flags) {
        jit.alu.sync(e);
        jit.alu.exactNow(e);
    }
    segCopy(e, false);
    if (s.neg1_on) {
        k32x4(e, 0xffff_ffff);
        e.set(l_seg_neg1);
    }
    return true;
}

const ScSegOp = struct {
    ok: bool,
    fp_checked: bool = false,
    fp_h: u8 = 0,
    is_mul: bool = false,
    is_fma: bool = false,
    is_mem: bool = false,
    is_pure: bool = false,
    writes_flags: bool = false,
    use: Use = .{},
};

fn scSegClass(e: *const Emit, o: anytype) ScSegOp {
    const gen = @import("generic.zig");
    switch (jit.family(o.h)) {
        .alu => {
            const u = jit.usage(o);
            if (u.flags_read or u.tpidr_read or u.tpidr_write) return .{ .ok = false };
            return .{ .ok = true, .use = u, .writes_flags = u.flags_write };
        },
        .bits => {
            const u = jit.usage(o);
            if (u.flags_read or u.flags_write or u.tpidr_read or u.tpidr_write) return .{ .ok = false };
            return .{ .ok = true, .use = u };
        },
        .mem => switch (o.h) {
            .ldr_v, .ldr64_i, .ldr32_i => return .{ .ok = true, .use = jit.usage(o), .is_mem = true },
            else => return .{ .ok = false },
        },
        .none => {
            const f = gen.decode(o.aux()) orelse return .{ .ok = false };
            const u = gen.usage(f);
            switch (f.kind) {
                .farith => {
                    if (f.op == 1) return .{ .ok = false }; // leave FDIV per-op
                    const unboxed_d = if (f.h == 1) cm.isDOnly(e, f.d) else cm.isSOnly(e, f.d);
                    if (!unboxed_d) return .{ .ok = false };
                    return .{ .ok = true, .fp_checked = true, .fp_h = f.h, .is_mul = f.op == 0, .use = u };
                },
                .fsqrt => {
                    const unboxed_d = if (f.h == 1) cm.isDOnly(e, f.d) else cm.isSOnly(e, f.d);
                    if (!unboxed_d) return .{ .ok = false };
                    return .{ .ok = true, .fp_checked = true, .fp_h = f.h, .use = u };
                },
                .fmadd => {
                    if (!jc.fma_ok) return .{ .ok = false };
                    const unboxed_d = if (f.h == 1) cm.isDOnly(e, f.d) else cm.isSOnly(e, f.d);
                    if (!unboxed_d) return .{ .ok = false };
                    return .{ .ok = true, .fp_checked = true, .fp_h = f.h, .is_mul = true, .is_fma = true, .use = u };
                },
                .fmov1, .fimm => {
                    const unboxed_d = if (f.h == 1) cm.isDOnly(e, f.d) else cm.isSOnly(e, f.d);
                    if (!unboxed_d) return .{ .ok = false };
                    return .{ .ok = true, .fp_h = f.h, .is_pure = true, .use = u };
                },
                else => return .{ .ok = false },
            }
        },
        else => return .{ .ok = false },
    }
}

/// Start a scalar FP check segment (`s.scalar = true`) bridging interleaved
/// `ldr_v`/`ldr64_i`/`ldr32_i`/ALU/BITS ops and scalar `f64`/`f32` FP ops,
/// using `l_irf64`/`l_irf32 + 0..7` and `l_u + 0..7` for rollback.
fn segBeforeScalar(e: *Emit, at: At) void {
    if (!e.simd or !e.x.lm.active) return;
    const s = &e.x.vec.seg;
    const m = e.x.member;
    const c0 = scSegClass(e, m[at.k]);
    if (!c0.ok or c0.is_pure or c0.writes_flags) return;
    const has_u = e.x.lm.map[cm.l_u + cm.n_u - 1] != 0xffff;
    const can_flags = !c0.is_mem and has_u and e.x.lm.map[cm.l_nzcv] != 0xffff;
    const max_xsave: u32 = if (has_u) cm.n_u else 0;
    const unboxed_any = e.x.d_only | e.x.s_only;
    var seg_h: ?u8 = null;
    var fps: usize = 0;
    var end = at.k;
    var vs: u32 = 0;
    var xs_: u32 = 0;
    var vsave: u32 = 0;
    var xsave: u32 = 0;
    var saves_flags = false;
    var needs_min = false;
    var has_fma = false;
    var seen_mul = false;
    var seen_fma = false;
    var seen_flags = false;
    var vw_d: u32 = 0;
    var vw_s: u32 = 0;
    for (m[at.k..], at.k..) |o, k| {
        const c1 = scSegClass(e, o);
        if (!c1.ok) break;
        if ((c1.use.vwrite & ~unboxed_any) != 0) break;
        vw_d |= c1.use.vwrite & e.x.d_only;
        vw_s |= c1.use.vwrite & e.x.s_only;
        if (vw_d != 0 and vw_s != 0) break;
        if (c1.writes_flags) {
            if (!can_flags) break;
            seen_flags = true;
        }
        if (seen_flags and c1.is_mem) break;
        if (c1.fp_checked) {
            if (seg_h) |sh| {
                if (c1.fp_h != sh) break;
            } else {
                seg_h = c1.fp_h;
            }
            if (c1.is_mul) seen_mul = true;
            if (c1.is_fma) seen_fma = true;
        }
        if (seg_h) |sh| {
            if (sh == 1 and vw_s != 0) break;
            if (sh == 0 and vw_d != 0) break;
        }
        vs |= c1.use.vwrite;
        xs_ |= c1.use.write;
        if (@popCount(vs) > 5 or @popCount(xs_) + @intFromBool(seen_flags) > max_xsave) break;
        if (c1.fp_checked) {
            fps += 1;
            end = k + 1;
            vsave = vs;
            xsave = xs_;
            saves_flags = seen_flags;
            needs_min = seen_mul;
            has_fma = seen_fma;
        }
    }
    const min_ops: usize = if (e.x.fp_level == 1 and needs_min and !has_fma) 3 else 2;
    if (fps < min_ops) return;
    const dbl = seg_h.? == 1;
    const fl_base: u32 = if (dbl) cm.l_irf64 else cm.l_irf32;
    if (e.x.lm.map[fl_base + 7] == 0xffff) return;
    s.end = end;
    s.scalar = true;
    s.dbl = dbl;
    s.saves_flags = saves_flags;
    s.start = at.k;
    s.pc = at.pc;
    s.vsave = vsave;
    s.xsave = xsave;
    s.sc_have_max = false;
    s.sc_have_min = false;
    s.sc_needs_min = needs_min;
    s.sc_has_fma = has_fma;
    s.sc_q_reg = 0xff;
    s.sc_q_k = std.math.maxInt(usize);
    s.sc_checked_fac = 0;
    s.dw_saved = e.x.dw_written;
    s.dw_seg = 0;
    s.on = true;
    if (saves_flags) {
        jit.alu.sync(e);
        jit.alu.exactNow(e);
    }
    segCopy(e, false);
}

/// Keep the registers a failure puts back, or (`back`) put them back.
fn segCopy(e: *Emit, back: bool) void {
    const s = &e.x.vec.seg;
    var l: u32 = if (s.scalar) ((if (s.dbl) cm.l_irf64 else cm.l_irf32) + 3) else (cm.l_seg + 2);
    var b = s.vsave;
    while (b != 0) : (b &= b - 1) {
        const r = cm.vloc(@intCast(@ctz(b)));
        e.get(if (back) l else r);
        e.set(if (back) r else l);
        l += 1;
    }
    l = if (s.scalar) cm.l_u else cm.l_segx;
    b = s.xsave;
    while (b != 0) : (b &= b - 1) {
        const r = cm.local(@intCast(@ctz(b)));
        e.get(if (back) l else r);
        e.set(if (back) r else l);
        l += 1;
    }
    if (s.saves_flags) {
        e.get(if (back) l else cm.l_nzcv);
        e.set(if (back) cm.l_nzcv else l);
    }
}

/// In a segment, a hand-back puts the registers back and names its first op.
pub fn segHandBack(e: *Emit) ?struct { k: usize, pc: u64 } {
    const s = &e.x.vec.seg;
    if (!s.on) return null;
    segCopy(e, true);
    return .{ .k = s.start, .pc = s.pc };
}

/// After op `at`: the segment's test, if it ends here.
pub fn segAfter(e: *Emit, at: At) void {
    const s = &e.x.vec.seg;
    if (!s.on) return;
    if (s.scalar) {
        const u = jit.usage(e.x.member[at.k]);
        s.sc_checked_fac &= ~u.vwrite;
        if (s.sc_q_reg < 32 and s.sc_q_k != at.k and (u.vwrite & (@as(u32, 1) << @intCast(s.sc_q_reg))) != 0) s.sc_q_reg = 0xff;
        // Keep e.x.dw_written at pre-segment state during interior ops so any
        // mid-segment TLB miss rollback never clobbers upper bits in guest memory.
        s.dw_seg |= e.x.dw_written & ~s.dw_saved;
        e.x.dw_written = s.dw_saved;
        if (at.k + 1 < s.end) return;
        s.sc_q_reg = 0xff;
        @import("generic.zig").emitScalarSegCheck(e, s.dbl, s.sc_needs_min, s.sc_has_fma);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        const saved_alu = if (s.saves_flags) jit.alu.saveState(e) else undefined;
        if (s.saves_flags) jit.alu.exactNow(e);
        segCopy(e, true);
        s.on = false;
        e.handBackFpFail(s.start, s.pc);
        if (s.saves_flags) jit.alu.restoreState(e, saved_alu);
        e.close();
        e.x.dw_written = s.dw_saved | s.dw_seg;
        return;
    }
    const o = segClass(e, e.x.member[at.k]);
    var w = o.use.vwrite;
    if (s.bc_reg < 32 and (w & (@as(u32, 1) << @intCast(s.bc_reg))) != 0) s.bc_reg = 0xff;
    while (w != 0) : (w &= w - 1) s.tested[@ctz(w)] = 0;
    if (at.k + 1 < s.end) return;
    s.bc_reg = 0xff;
    if (s.dbl) {
        if (e.x.fp_level == 2) {
            e.get(cm.l_seg + 1);
            e.get(cm.l_seg + 1);
            e.vop(cm.S.f64x2_ne);
            e.vop(cm.S.v128_any_true);
        } else {
            // Level 1 (.2d): check upper 32-bit words (lanes 1, 3) directly:
            // lane 0/2 >_u 0xffff_ffff is always false; lane 1/3 >_u 0xffdf_ffff iff >= 0xffe0_0000.
            // lane 0/2 <_u 0 is always false; lane 1/3 <_u 0x43c0_0000 iff <= 0x43bf_ffff.
            e.get(cm.l_seg + 1);
            k64x2(e, 0xffdf_ffff_ffff_ffff);
            e.vop(op_gt_u[2]);
            if (s.have_min) {
                e.get(cm.l_seg);
                k64x2(e, 0x43c0_0000_0000_0000);
                e.vop(cm.S.i32x4_lt_u);
                e.vop(v128_or);
            }
            e.vop(cm.S.v128_any_true);
        }
    } else {
        e.get(cm.l_seg + 1);
        k32x4(e, if (e.x.fp_level == 1) 0xff00_0000 else 0xff00_0001);
        e.vop(op_ge_u[2]);
        if (s.have_min) {
            e.get(cm.l_seg);
            k32x4(e, 2 * ((127 - 51) << 23) - 2);
            e.vop(op_le_u[2]);
            e.vop(v128_or);
        }
        e.vop(cm.S.v128_any_true);
    }
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    const saved_alu = if (s.saves_flags) jit.alu.saveState(e) else undefined;
    if (s.saves_flags) jit.alu.exactNow(e);
    segCopy(e, true);
    s.on = false;
    e.handBackFpFail(s.start, s.pc);
    if (s.saves_flags) jit.alu.restoreState(e, saved_alu);
    e.close();
}

/// Test the lanes of factor Vr that the segment's ops from `k` on take
/// before Vr is written again.
fn segFactor(e: *Emit, r: u8, k: usize, now: u8) void {
    const s = &e.x.vec.seg;
    if (s.tested[r] & now == now) return;
    const full: u8 = if (s.dbl) 3 else 15;
    if ((s.dbl and cm.isDOnly(e, r)) or (!s.dbl and cm.isSOnly(e, r))) {
        s.tested[r] = full;
        if (s.have_min) e.get(cm.l_seg);
        e.get(cm.vloc(r));
        e.vop(if (s.dbl) 0x14 else 0x13); // f64x2/f32x4.splat
        e.tee(lq);
        e.get(lq);
        if (s.dbl) {
            e.vop(cm.S.i64x2_add);
            if (s.neg1_on) e.get(l_seg_neg1) else k64x2(e, ~@as(u64, 0));
            e.vop(cm.S.i64x2_add);
        } else {
            e.vop(cm.S.i32x4_add);
            if (s.neg1_on) e.get(l_seg_neg1) else k32x4(e, 0xffff_ffff);
            e.vop(cm.S.i32x4_add);
        }
        if (s.have_min) e.vop(op_min_u[2]);
        e.set(cm.l_seg);
        s.have_min = true;
        return;
    }
    var lanes: u8 = now;
    for (e.x.member[k..s.end]) |o| {
        const c1 = segClass(e, o);
        if (c1.fp) |v| if (v.k == .fp_mla or v.x == 2) {
            if (v.n == r) lanes = full;
            if (v.m == r) lanes |= if (v.bc) laneOf(v) else full;
        };
        if (c1.gen_fp) |gf| if (gf.kind == .fmadd or (gf.kind == .farith and gf.op == 0)) {
            if (gf.n == r or gf.m == r) lanes |= 1;
        };
        if (c1.use.vwrite & (@as(u32, 1) << @intCast(r)) != 0) break;
    }
    lanes &= ~s.tested[r];
    s.tested[r] |= lanes;
    if (s.have_min) e.get(cm.l_seg);
    if (s.dbl) {
        if (lanes != 3) {
            const b: u8 = @as(u8, @ctz(lanes)) * 8;
            if (s.bc_on and s.bc_reg == r and s.bc_bidx[0] == b) {
                e.get(l_seg_bc);
                e.get(l_seg_bc);
            } else {
                cm.getV(e, r);
                cm.getV(e, r);
                shuffle(e, .{ b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7, b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7 });
                e.tee(lq);
                e.get(lq);
            }
        } else {
            cm.getV(e, r);
            cm.getV(e, r);
        }
        e.vop(cm.S.i64x2_add);
        if (s.neg1_on) e.get(l_seg_neg1) else k64x2(e, ~@as(u64, 0));
        e.vop(cm.S.i64x2_add);
        if (s.have_min) e.vop(op_min_u[2]);
        e.set(cm.l_seg);
        s.have_min = true;
        return;
    }
    if (lanes != 15) {
        var ix: [16]u8 = undefined;
        for (0..4) |i| {
            const l: u8 = if (lanes >> @intCast(i) & 1 != 0) @intCast(i) else @ctz(lanes);
            for (0..4) |j| ix[4 * i + j] = @intCast(4 * l + j);
        }
        if (s.bc_on and s.bc_reg == r and std.mem.eql(u8, &s.bc_bidx, &ix)) {
            e.get(l_seg_bc);
            e.get(l_seg_bc);
        } else {
            cm.getV(e, r);
            cm.getV(e, r);
            shuffle(e, ix);
            e.tee(lq);
            e.get(lq);
        }
    } else {
        cm.getV(e, r);
        cm.getV(e, r);
    }
    e.vop(cm.S.i32x4_add);
    if (s.neg1_on) e.get(l_seg_neg1) else k32x4(e, 0xffff_ffff);
    e.vop(cm.S.i32x4_add);
    if (s.have_min) e.vop(op_min_u[2]);
    e.set(cm.l_seg);
    s.have_min = true;
}

fn laneOf(v: V) u8 {
    return @as(u8, 1) << @intCast(v.bidx[0] >> v.size);
}

/// Checked op v of a segment: no test of its own, but its factors and, if no
/// later op of the segment takes it as a whole operand, its result go into
/// the segment's.
fn segOp(e: *Emit, v: V, at: At) void {
    const s = &e.x.vec.seg;
    const d = v.d & 31;
    const full: u8 = if (s.dbl) 3 else 15;
    // Cache by-element broadcast in `l_seg_bc` BEFORE `segFactor` so both
    // `segFactor` and all subsequent FMLA/FMULs reuse the single shuffle!
    const use_bc_cache = v.bc and s.bc_on;
    if (use_bc_cache) {
        const mr = v.m & 31;
        if (s.bc_reg != mr or !std.mem.eql(u8, &s.bc_bidx, &v.bidx)) {
            getM(e, v);
            e.set(l_seg_bc);
            s.bc_reg = mr;
            s.bc_bidx = v.bidx;
        }
    }
    if (e.x.fp_level == 1 and (v.k == .fp_mla or v.x == 2)) {
        segFactor(e, v.n & 31, at.k, full);
        segFactor(e, v.m & 31, at.k, if (v.bc) laneOf(v) else full);
    }
    get(e, v.n);
    if (use_bc_cache) e.get(l_seg_bc) else getM(e, v);
    if (v.k == .fp_mla) {
        get(e, v.d);
        e.vop(if (s.dbl)
            (if (v.x == 1) cm.S.f64x2_relaxed_nmadd else cm.S.f64x2_relaxed_madd)
        else if (v.x == 1) cm.S.f32x4_relaxed_nmadd else cm.S.f32x4_relaxed_madd);
    } else vop(e, v.code);
    cm.setV(e, d);
    const dbit = @as(u32, 1) << @intCast(d);
    for (e.x.member[at.k + 1 .. s.end]) |o| {
        const c1 = segClass(e, o);
        if (c1.fp) |x| {
            if (x.n == d or (!x.bc and x.m == d) or (x.k == .fp_mla and x.d == d)) return;
        }
        if (c1.use.vwrite & dbit != 0) break;
    }
    if (s.have_max) e.get(cm.l_seg + 1);
    cm.getV(e, d);
    if (s.dbl and e.x.fp_level == 2) {
        e.vop(cm.S.f64x2_abs);
        if (s.have_max) e.vop(cm.S.f64x2_max);
    } else if (s.dbl) {
        cm.getV(e, d);
        e.vop(cm.S.i64x2_add);
        if (s.have_max) e.vop(op_max_u[2]);
    } else {
        cm.getV(e, d);
        e.vop(cm.S.i32x4_add);
        if (s.have_max) e.vop(op_max_u[2]);
    }
    e.set(cm.l_seg + 1);
    s.have_max = true;
}

fn pushVecOp(e: *Emit, r: u8, dbl: bool) void {
    if (dbl and cm.isDOnly(e, r)) {
        e.get(cm.vloc(r));
        e.vop(0x14); // f64x2.splat
    } else if (!dbl and cm.isSOnly(e, r)) {
        e.get(cm.vloc(r));
        e.vop(0x13); // f32x4.splat
    } else {
        cm.getV(e, r);
    }
}

/// Emit a scalar FP op writing a `v128` register inside an active vector FP
/// segment (`s.on and !s.scalar`), fusing mixed `.2d` + scalar `D` 3D loops
/// (`raytrace`, `nbody_mandel`).
pub fn emitGenInVecSeg(e: *Emit, f: @import("generic.zig").Fast, at: At) void {
    const s = &e.x.vec.seg;
    const dbl = s.dbl;
    const d = f.d & 31;
    if (e.x.fp_level == 1 and (f.kind == .fmadd or (f.kind == .farith and f.op == 0))) {
        segFactor(e, f.n & 31, at.k, 1);
        if (f.m != f.n) segFactor(e, f.m & 31, at.k, 1);
    }
    switch (f.kind) {
        .farith => {
            pushVecOp(e, f.n, dbl);
            pushVecOp(e, f.m, dbl);
            e.vop(if (dbl) switch (f.op) {
                0 => cm.S.f64x2_mul,
                2 => cm.S.f64x2_add,
                else => cm.S.f64x2_sub,
            } else switch (f.op) {
                0 => cm.S.f32x4_mul,
                2 => cm.S.f32x4_add,
                else => cm.S.f32x4_sub,
            });
            if (f.neg) e.vop(if (dbl) cm.S.f64x2_neg else cm.S.f32x4_neg);
            k128(e, if (dbl) ~@as(u64, 0) else 0xffff_ffff, 0);
            e.vop(v128_and);
            cm.setV(e, d);
        },
        .fsqrt => {
            k128(e, 0, 0);
            if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
            e.op(if (dbl) 0x9f else 0x91); // f64.sqrt / f32.sqrt
            e.vlane(if (dbl) cm.S.f64x2_replace_lane else cm.S.f32x4_replace_lane, 0);
            cm.setV(e, d);
        },
        .fmadd => {
            const neg_a = (f.op & 2) != 0;
            const neg_p = ((f.op >> 1) ^ (f.op & 1)) != 0;
            pushVecOp(e, f.n, dbl);
            pushVecOp(e, f.m, dbl);
            pushVecOp(e, f.a, dbl);
            if (neg_a) e.vop(if (dbl) cm.S.f64x2_neg else cm.S.f32x4_neg);
            e.vop(if (dbl)
                (if (neg_p) cm.S.f64x2_relaxed_nmadd else cm.S.f64x2_relaxed_madd)
            else if (neg_p) cm.S.f32x4_relaxed_nmadd else cm.S.f32x4_relaxed_madd);
            k128(e, if (dbl) ~@as(u64, 0) else 0xffff_ffff, 0);
            e.vop(v128_and);
            cm.setV(e, d);
        },
        else => unreachable,
    }
    // Scalar op only wrote lane 0 (upper lanes are 0): any later vector OR scalar
    // checked op reading `d` consumes lane 0 and propagates Inf/NaN.
    const dbit = @as(u32, 1) << @intCast(d);
    for (e.x.member[at.k + 1 .. s.end]) |o| {
        const c1 = segClass(e, o);
        if (c1.fp) |x| {
            if (x.n == d or (!x.bc and x.m == d) or (x.k == .fp_mla and x.d == d)) return;
        }
        if (c1.gen_fp) |gf| {
            if (gf.n == d or (gf.kind != .fsqrt and gf.m == d) or (gf.kind == .fmadd and gf.a == d)) return;
        }
        if (c1.use.vwrite & dbit != 0) break;
    }
    if (s.have_max) e.get(cm.l_seg + 1);
    cm.getV(e, d);
    if (s.dbl and e.x.fp_level == 2) {
        e.vop(cm.S.f64x2_abs);
        if (s.have_max) e.vop(cm.S.f64x2_max);
    } else if (s.dbl) {
        cm.getV(e, d);
        e.vop(cm.S.i64x2_add);
        if (s.have_max) e.vop(op_max_u[2]);
    } else {
        cm.getV(e, d);
        e.vop(cm.S.i32x4_add);
        if (s.have_max) e.vop(op_max_u[2]);
    }
    e.set(cm.l_seg + 1);
    s.have_max = true;
}

/// Whether op v consumes the pending AESE/AESD (emit.zig: else `flush`).
pub fn consumes(e: *Emit, v: V) bool {
    return (v.k == .aesmc or v.k == .aesimc) and e.x.vec.pend == v.n and v.d == v.n and e.x.vec.dec == (v.k == .aesimc);
}

fn syncAes(e: *Emit) void {
    const p = e.x.vec.pend;
    if (p == no_pend) return;
    // out byte i = S[state byte perm[i]], into a v128 lane by lane
    const dec_ = e.x.vec.dec;
    const perm = if (dec_) inv_shift_rows else shift_rows;
    k128(e, 0, 0);
    for (0..16) |i| {
        tabAddr(e, l_aes, perm[i], 0);
        e.mem(0x2d, 0, aes_off + (if (dec_) tab_is else tab_s)); // i32.load8_u
        e.vlane(i8x16_replace, @intCast(i));
    }
    cm.setV(e, p);
}
/// Write the pending register (SubBytes and ShiftRows of the state), on
/// this path only (`sync`), or for good (`flush`).
pub fn sync(e: *Emit) void {
    e.x.vec.bc_reg = 0xff;
    syncAes(e);
}
pub fn flush(e: *Emit) void {
    if (e.x.vec.pend != no_pend) {
        syncAes(e);
        e.x.vec.pend = no_pend;
        e.x.vec.bc_reg = 0xff;
    }
}

const aes_off: u64 = jc.priv_off + @offsetOf(@FieldType(Cpu, "priv"), "jit") + @offsetOf(jc.State, "aes");
const tab_te: u64 = @offsetOf(jc.AesTab, "te");
const tab_td: u64 = @offsetOf(jc.AesTab, "td");
const tab_im: u64 = @offsetOf(jc.AesTab, "im");
const tab_mc: u64 = @offsetOf(jc.AesTab, "mc");
const tab_s: u64 = @offsetOf(jc.AesTab, "s");
const tab_is: u64 = @offsetOf(jc.AesTab, "is");

/// ShiftRows: out byte r + 4c = in byte r + 4((c + r) % 4); inverse c - r
/// (crypto.zig).
const shift_rows = rowShift(1);
const inv_shift_rows = rowShift(3);
const identity = rowShift(0);
fn rowShift(comptime dir: u32) [16]u8 {
    var m: [16]u8 = undefined;
    for (0..16) |i| m[i] = @intCast(i % 4 + 4 * ((i / 4 + dir * (i % 4)) % 4));
    return m;
}

/// Push the address operand of entry (byte `b` of the v128 in local l) of a
/// table with entries of 2^shift bytes, relative to aes_off (cpu-relative).
fn tabAddr(e: *Emit, l: u32, b: u8, shift: u5) void {
    e.get(l);
    e.vlane(i8x16_extract_u, b);
    if (shift != 0) {
        e.k32(shift);
        e.op(W.i32_shl);
    }
    if (e.mem32) {
        e.ptrCpu();
        e.op(0x6a); // i32.add
    } else {
        e.op(W.i64_ext_u);
        e.ptrCpu();
        e.op(W.i64_add);
    }
}

/// Push the v128 whose column c is XOR over rows r of rotl(tab[state byte
/// perm[4c + r]], 8r) (state: the v128 in local l): SubBytes + MixColumns
/// (te), InvSubBytes + InvMixColumns (td), MixColumns (mc), InvMixColumns
/// (im) after the row shift `perm`.
fn columns(e: *Emit, l: u32, tab: u64, perm: [16]u8) void {
    for (0..4) |col| {
        for (0..4) |r| {
            tabAddr(e, l, perm[4 * col + r], 2);
            e.mem(W.i32_load, 2, aes_off + tab);
            if (r > 0) {
                e.k32(@intCast(8 * r));
                e.op(W.i32_rotl);
                e.op(W.i32_xor);
            }
        }
        e.set(lw + @as(u32, @intCast(col)));
    }
    buildI32x4(e, .{ lw, lw + 1, lw + 2, lw + 3 });
}

/// Push the v128 of the four i32 locals (lane 0 first).
fn buildI32x4(e: *Emit, l: [4]u32) void {
    e.get(l[0]);
    e.vop(i32x4_splat);
    for (1..4) |i| {
        e.get(l[i]);
        e.vlane(i32x4_replace, @intCast(i));
    }
}

// ---- PMULL (64-bit lanes) -------------------------------------------------------------

/// Push clmul(x, y) of two values below 2^32 (i64 locals xa, ya):
/// core.bitmanip.clmul's sequence on 32-bit operands (each column of a product
/// has at most 8 terms, and the 64-bit product is exact). Scratch: l_t + 0..7.
fn clmul32(e: *Emit, xa: u32, ya: u32) void {
    const m0: u64 = 0x1111_1111;
    for (0..2) |s| {
        for (0..4) |i| {
            e.get(if (s == 0) xa else ya);
            e.k64(m0 << @intCast(i));
            e.op(W.i64_and);
            e.set(lt + @as(u32, @intCast(4 * s + i)));
        }
    }
    const mk: u64 = 0x1111_1111_1111_1111;
    for (0..4) |k| {
        for (0..4) |i| {
            e.get(lt + @as(u32, @intCast(i)));
            e.get(lt + 4 + @as(u32, @intCast((k + 4 - i) % 4)));
            e.op(W.i64_mul);
            if (i > 0) e.op(W.i64_xor);
        }
        e.k64(mk << @intCast(k));
        e.op(W.i64_and);
        if (k > 0) e.op(W.i64_or);
    }
}

/// PMULL/PMULL2 .1Q: the 128-bit carry-less product of lane x of Vn and Vm,
/// Karatsuba over 32-bit halves: lo*lo, hi*hi, (lo^hi)*(lo^hi).
fn pmull(e: *Emit, v: V) void {
    const lane_base: u8 = 2 * v.x;
    for (0..2) |s| {
        const reg = if (s == 0) v.n else v.m;
        get(e, reg);
        e.vlane(i32x4_extract, lane_base);
        e.op(W.i64_ext_u);
        e.set(lu + 2 * @as(u32, @intCast(s)));
        get(e, reg);
        e.vlane(i32x4_extract, lane_base + 1);
        e.op(W.i64_ext_u);
        e.set(lu + 2 * @as(u32, @intCast(s)) + 1);
    }
    // lu + 0, 1: a0, a1; lu + 2, 3: b0, b1
    clmul32(e, lu, lu + 2);
    e.set(lu + 4); // L
    clmul32(e, lu + 1, lu + 3);
    e.set(lu + 5); // H
    // Precompute a0 ^ a1 and b0 ^ b1 once (saves 6 gets + 6 xors inside clmul32!).
    e.get(lu);
    e.get(lu + 1);
    e.op(W.i64_xor);
    e.set(lu);
    e.get(lu + 2);
    e.get(lu + 3);
    e.op(W.i64_xor);
    e.set(lu + 2);
    clmul32(e, lu, lu + 2);
    e.get(lu + 4);
    e.op(W.i64_xor);
    e.get(lu + 5);
    e.op(W.i64_xor);
    e.set(lu + 6); // M = mid ^ L ^ H
    e.get(lu + 4);
    e.get(lu + 6);
    e.k64(32);
    e.op(W.i64_shl);
    e.op(W.i64_xor);
    e.vop(i64x2_splat);
    e.get(lu + 5);
    e.get(lu + 6);
    e.k64(32);
    e.op(W.i64_shr_u);
    e.op(W.i64_xor);
    e.vlane(i64x2_replace, 1);
    cm.setV(e, v.d);
}

// ---- SHA1, SHA256, SHA512 -------------------------------------------------------------

/// Extract the four 32-bit lanes of V register r into i32 locals l[0..3].
fn lanes32(e: *Emit, r: u8, l: [4]u32) void {
    for (0..4) |i| {
        get(e, r);
        e.vlane(i32x4_extract, @intCast(i));
        e.set(l[i]);
    }
}

/// SHA1C, SHA1P, SHA1M (crypto.sha1Hash): four rounds on X = Vd (a, b, c,
/// d), Y = Sn (e), W = Vm. Locals: the five state words rotate through
/// lw + 0..4 by renaming; W in lw + 8..11.
fn sha1(e: *Emit, v: V) void {
    var x = [4]u32{ lw, lw + 1, lw + 2, lw + 3 };
    var y: u32 = lw + 4;
    const w = [4]u32{ lw + 8, lw + 9, lw + 10, lw + 11 };
    lanes32(e, v.d, x);
    get(e, v.n);
    e.vlane(i32x4_extract, 0);
    e.set(y);
    lanes32(e, v.m, w);
    for (0..4) |r| {
        // y += rotl(x0, 5) + f(x1, x2, x3) + w[r]
        e.get(y);
        e.get(x[0]);
        e.k32(5);
        e.op(W.i32_rotl);
        e.op(0x6a); // i32.add
        switch (v.k) {
            .sha1c => { // ((x2 ^ x3) & x1) ^ x3
                e.get(x[2]);
                e.get(x[3]);
                e.op(W.i32_xor);
                e.get(x[1]);
                e.op(W.i32_and);
                e.get(x[3]);
                e.op(W.i32_xor);
            },
            .sha1p => {
                e.get(x[1]);
                e.get(x[2]);
                e.op(W.i32_xor);
                e.get(x[3]);
                e.op(W.i32_xor);
            },
            else => { // (x1 & x2) | ((x1 | x2) & x3)
                e.get(x[1]);
                e.get(x[2]);
                e.op(W.i32_and);
                e.get(x[1]);
                e.get(x[2]);
                e.op(W.i32_or);
                e.get(x[3]);
                e.op(W.i32_and);
                e.op(W.i32_or);
            },
        }
        e.op(0x6a);
        e.get(w[r]);
        e.op(0x6a);
        e.set(y);
        e.get(x[1]);
        e.k32(30);
        e.op(W.i32_rotl);
        e.set(x[1]);
        // <Y, X> = ROL(Y:X, 32), through a copy (an aggregate assigned to
        // x while it reads x would see its own writes)
        const nx = [4]u32{ y, x[0], x[1], x[2] };
        y = x[3];
        x = nx;
    }
    buildI32x4(e, x);
    cm.setV(e, v.d);
}

/// Push rotr(l, k0) ^ rotr(l, k1) ^ rotr(l, k2) (i32 local l).
fn bigSigma32(e: *Emit, l: u32, k: [3]u8) void {
    for (k, 0..) |r, i| {
        e.get(l);
        e.k32(r);
        e.op(W.i32_rotr);
        if (i > 0) e.op(W.i32_xor);
    }
}

/// SHA256H, SHA256H2 (crypto.sha256Hash): four rounds on X = (a, b, c, d),
/// Y = (e, f, g, h); H: X = Vd, Y = Vn, result X; H2: X = Vn, Y = Vd,
/// result Y. Locals: X lw + 0..3, Y lw + 4..7 (renamed per round), W
/// lw + 8..11, t1 lw + 12.
fn sha256(e: *Emit, v: V) void {
    const h1 = v.k == .sha256h;
    var x = [4]u32{ lw, lw + 1, lw + 2, lw + 3 };
    var y = [4]u32{ lw + 4, lw + 5, lw + 6, lw + 7 };
    const w = [4]u32{ lw + 8, lw + 9, lw + 10, lw + 11 };
    const t = lw + 12;
    lanes32(e, if (h1) v.d else v.n, x);
    lanes32(e, if (h1) v.n else v.d, y);
    lanes32(e, v.m, w);
    for (0..4) |r| {
        // t1 = y3 + Sigma1(y0) + Ch(y0, y1, y2) + w[r]
        e.get(y[3]);
        bigSigma32(e, y[0], .{ 6, 11, 25 });
        e.op(0x6a);
        e.get(y[1]);
        e.get(y[2]);
        e.op(W.i32_xor);
        e.get(y[0]);
        e.op(W.i32_and);
        e.get(y[2]);
        e.op(W.i32_xor);
        e.op(0x6a);
        e.get(w[r]);
        e.op(0x6a);
        e.tee(t);
        // x3 += t1
        e.get(x[3]);
        e.op(0x6a);
        e.set(x[3]);
        // y3 = t1 + Sigma0(x0) + Maj(x0, x1, x2)
        e.get(t);
        bigSigma32(e, x[0], .{ 2, 13, 22 });
        e.op(0x6a);
        e.get(x[0]);
        e.get(x[1]);
        e.op(W.i32_and);
        e.get(x[0]);
        e.get(x[1]);
        e.op(W.i32_or);
        e.get(x[2]);
        e.op(W.i32_and);
        e.op(W.i32_or);
        e.op(0x6a);
        e.set(y[3]);
        // <Y, X> = ROL(Y:X, 32)
        const nx = [4]u32{ y[3], x[0], x[1], x[2] };
        const ny = [4]u32{ x[3], y[0], y[1], y[2] };
        x = nx;
        y = ny;
    }
    buildI32x4(e, if (h1) x else y);
    cm.setV(e, v.d);
}

/// Push rotr(l, k0) ^ rotr(l, k1) ^ rotr(l, k2) (i64 local l).
fn bigSigma64(e: *Emit, l: u32, k: [3]u8) void {
    for (k, 0..) |r, i| {
        e.get(l);
        e.k64(r);
        e.op(W.i64_rotr);
        if (i > 0) e.op(W.i64_xor);
    }
}

/// SHA512H, SHA512H2 (crypto.sha512h, sha512h2; d = W, n = X, m = Y).
/// Locals: w0, w1, x0, x1, y0, y1 in lu + 0..5, hi lu + 6, tmp lu + 7.
fn sha512(e: *Emit, v: V) void {
    const src = [6]struct { u8, u8 }{ .{ v.d, 0 }, .{ v.d, 1 }, .{ v.n, 0 }, .{ v.n, 1 }, .{ v.m, 0 }, .{ v.m, 1 } };
    for (src, 0..) |s, i| {
        get(e, s[0]);
        e.vlane(i64x2_extract, s[1]);
        e.set(lu + @as(u32, @intCast(i)));
    }
    const w0 = lu;
    const w1 = lu + 1;
    const x0 = lu + 2;
    const x1 = lu + 3;
    const y0 = lu + 4;
    const y1 = lu + 5;
    const hi = lu + 6;
    const tmp = lu + 7;
    if (v.k == .sha512h) {
        // hi = Ch(y1, x0, x1) + Sigma1(y1) + w1
        ch64(e, y1, x0, x1);
        bigSigma64(e, y1, .{ 14, 18, 41 });
        e.op(W.i64_add);
        e.get(w1);
        e.op(W.i64_add);
        e.tee(hi);
        e.get(y0);
        e.op(W.i64_add);
        e.set(tmp);
        // lo = Ch(tmp, y1, x0) + Sigma1(tmp) + w0
        ch64(e, tmp, y1, x0);
        bigSigma64(e, tmp, .{ 14, 18, 41 });
        e.op(W.i64_add);
        e.get(w0);
        e.op(W.i64_add);
    } else {
        // hi = Maj(x0, y1, y0) + Sigma0(y0) + w1
        maj64(e, x0, y1, y0);
        bigSigma64(e, y0, .{ 28, 34, 39 });
        e.op(W.i64_add);
        e.get(w1);
        e.op(W.i64_add);
        e.set(hi);
        // lo = Maj(hi, y0, y1) + Sigma0(hi) + w0
        maj64(e, hi, y0, y1);
        bigSigma64(e, hi, .{ 28, 34, 39 });
        e.op(W.i64_add);
        e.get(w0);
        e.op(W.i64_add);
    }
    e.vop(i64x2_splat);
    e.get(hi);
    e.vlane(i64x2_replace, 1);
    cm.setV(e, v.d);
}
/// Push ((y ^ z) & x) ^ z.
fn ch64(e: *Emit, x: u32, y: u32, z: u32) void {
    e.get(y);
    e.get(z);
    e.op(W.i64_xor);
    e.get(x);
    e.op(W.i64_and);
    e.get(z);
    e.op(W.i64_xor);
}
/// Push (x & y) | ((x | y) & z).
fn maj64(e: *Emit, x: u32, y: u32, z: u32) void {
    e.get(x);
    e.get(y);
    e.op(W.i64_and);
    e.get(x);
    e.get(y);
    e.op(W.i64_or);
    e.get(z);
    e.op(W.i64_and);
    e.op(W.i64_or);
}

// ---- saturating forms: results and FPSR.QC --------------------------------------------
//
// Each computes its result and a v128 that is nonzero in exactly the lanes
// that saturated (a lane mask, or the saturated result xor the wrapped
// one), clears the inactive lanes of both (`active`), ORs QC into FPSR
// behind one any_true test (`orQc`: one branch, not taken while nothing
// saturates) and writes Vd. Only the lanes that can saturate are tested:
// SQDMULH, SQRDMULH, SQDMULL and their doubling saturate only for both
// operands the most negative value, SQABS and SQNEG only for it.

/// FPSR.QC |= (the v128 on the stack is nonzero).
fn orQc(e: *Emit) void {
    e.vop(v128_any_true);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    e.ptrX();
    e.ptrX();
    e.mem(W.i32_load, 2, fpsr_off);
    e.k32(@bitCast(c.FPSR_QC));
    e.op(W.i32_or);
    e.mem(W.i32_store, 2, fpsr_off);
    e.close();
}

/// Clear the inactive lanes of the v128 on the stack: unless q, all but
/// the bits imm of the low half.
fn active(e: *Emit, v: V) void {
    if (v.q) return;
    k128(e, v.imm, 0);
    e.vop(v128_and);
}

/// QC from the saturated lanes in local f, then Vd = the result in local
/// r (inactive lanes zero).
fn satFinish(e: *Emit, v: V, r: u32, f: u32) void {
    e.get(f);
    active(e, v);
    orQc(e);
    e.get(r);
    active(e, v);
    cm.setV(e, v.d);
}

/// [SU]Q{ADD,SUB} of the v128s in locals a and b by bit arithmetic (any
/// lane size; wasm saturates only B and H lanes): the wrapped result into
/// w, the saturated lanes (all ones) into f, the result pushed. Unsigned:
/// the carry (borrow) out of the top bit gives all ones (zero); signed:
/// an overflow gives the bound of a's sign.
fn qaddsubBits(e: *Emit, z: u2, uns: bool, sub: bool, a: u32, b: u32, w: u32, f: u32) void {
    const top: u8 = (@as(u8, 8) << z) - 1;
    e.get(a);
    e.get(b);
    vop(e, if (sub) op_sub[z] else op_add[z]);
    e.set(w);
    if (uns and !sub) { // (a & b) | ((a | b) & ~w)
        e.get(a);
        e.get(b);
        vop(e, v128_and);
        e.get(a);
        e.get(b);
        vop(e, v128_or);
        e.get(w);
        vop(e, v128_andnot);
        vop(e, v128_or);
    } else if (uns) { // (b & ~a) | (w & ~(a ^ b))
        e.get(b);
        e.get(a);
        vop(e, v128_andnot);
        e.get(w);
        e.get(a);
        e.get(b);
        vop(e, v128_xor);
        vop(e, v128_andnot);
        vop(e, v128_or);
    } else if (!sub) { // (w ^ a) & (w ^ b)
        e.get(w);
        e.get(a);
        vop(e, v128_xor);
        e.get(w);
        e.get(b);
        vop(e, v128_xor);
        vop(e, v128_and);
    } else { // (a ^ b) & (a ^ w)
        e.get(a);
        e.get(b);
        vop(e, v128_xor);
        e.get(a);
        e.get(w);
        vop(e, v128_xor);
        vop(e, v128_and);
    }
    e.k32(top);
    vop(e, op_shr_s[z]);
    e.set(f);
    if (uns) {
        e.get(w);
        e.get(f);
        vop(e, if (sub) v128_andnot else v128_or);
    } else {
        signBound(e, a, z);
        e.get(w);
        e.get(f);
        emitLaneSelect(e, z);
    }
}

/// Push the bound of the sign of each lane of local a: the most negative
/// value for a negative lane, else the most positive.
fn signBound(e: *Emit, a: u32, z: u2) void {
    const top: u8 = (@as(u8, 8) << z) - 1;
    e.get(a);
    e.k32(top);
    vop(e, op_shr_s[z]);
    kLanes(e, lowOnes(top), z);
    vop(e, v128_xor);
}

/// SQADD, UQADD, SQSUB, UQSUB: B and H lanes saturate in wasm (QC: the
/// result differs from the wrapped one), S and D lanes by `qaddsubBits`.
fn emitQaddsub(e: *Emit, v: V) void {
    const z = v.size;
    const uns = v.x & 1 != 0;
    const sub = v.x & 2 != 0;
    const a = cm.vloc(v.n);
    const b = cm.vloc(v.m);
    if (z < 2) {
        e.get(a);
        e.get(b);
        vop(e, (if (sub) (if (uns) op_sub_sat_u else op_sub_sat_s) else (if (uns) op_add_sat_u else op_add_sat_s))[z]);
        e.tee(lq);
        e.get(a);
        e.get(b);
        vop(e, if (sub) op_sub[z] else op_add[z]);
        vop(e, v128_xor);
        e.set(lq + 1);
    } else {
        qaddsubBits(e, z, uns, sub, a, b, lq + 2, lq + 1);
        e.set(lq);
    }
    satFinish(e, v, lq, lq + 1);
}

/// SQDMULH, SQRDMULH: H lanes SQRDMULH is q15mulr_sat_s, SQDMULH the high
/// halves of the 32-bit products shifted right by 15 and narrowed with
/// saturation; S lanes from the 64-bit products (+ 2^30) shifted right by
/// 31, whose low words are exact but for both operands 0x80000000 (0x80000000
/// for 0x7fffffff: xor with that lane mask).
fn emitQdmulh(e: *Emit, v: V) void {
    const z = v.size;
    const a = cm.vloc(v.n);
    const b = lq + 1;
    const f = lq + 2;
    const min = @as(u64, 1) << @intCast((@as(u32, 8) << z) - 1);
    getM(e, v);
    e.set(b);
    e.get(a);
    kLanes(e, min, z);
    vop(e, op_eq[z]);
    e.get(b);
    kLanes(e, min, z);
    vop(e, op_eq[z]);
    vop(e, v128_and);
    e.set(f);
    if (z == 1) {
        if (v.x == 1) {
            e.get(a);
            e.get(b);
            vop(e, i16x8_q15mulr_sat_s);
        } else {
            for (0..2) |half| {
                e.get(a);
                e.get(b);
                vop(e, op_extmul[1][half]);
                e.k32(15);
                vop(e, op_shr_s[2]);
            }
            vop(e, i16x8_narrow_i32x4_s);
        }
    } else {
        for (0..2) |half| {
            e.get(a);
            e.get(b);
            vop(e, op_extmul[2][half]);
            if (v.x == 1) {
                k64x2(e, 1 << 30);
                vop(e, op_add[3]);
            }
            e.k32(31);
            vop(e, op_shr_s[3]);
        }
        shuffle(e, .{ 0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27 });
        e.get(f);
        vop(e, v128_xor);
    }
    e.set(lq);
    satFinish(e, v, lq, f);
}

/// SQABS, SQNEG: wasm's abs and neg, the most negative lanes (wasm leaves
/// them) xored to the most positive.
fn emitQabsneg(e: *Emit, v: V) void {
    const z = v.size;
    const a = cm.vloc(v.n);
    e.get(a);
    kLanes(e, @as(u64, 1) << @intCast((@as(u32, 8) << z) - 1), z);
    vop(e, op_eq[z]);
    e.set(lq + 1);
    e.get(a);
    vop(e, if (v.x == 1) op_neg[z] else op_abs[z]);
    e.get(lq + 1);
    vop(e, v128_xor);
    e.set(lq);
    satFinish(e, v, lq, lq + 1);
}

/// SQSHL, UQSHL, SQSHLU (immediate): a lane overflowed when shifting the
/// result back (arithmetic for SQSHL) does not give it again; SQSHLU's
/// negative lanes give 0 and saturate too.
fn emitQshli(e: *Emit, v: V) void {
    const z = v.size;
    const a = cm.vloc(v.n);
    const w = lq + 2;
    const f = lq + 1;
    e.get(a);
    e.k32(v.sh);
    vop(e, op_shl[z]);
    e.set(w);
    e.get(w);
    e.k32(v.sh);
    vop(e, if (v.x == 0) op_shr_s[z] else op_shr_u[z]);
    e.get(a);
    vop(e, op_ne[z]);
    e.set(f);
    switch (v.x) {
        0 => {
            signBound(e, a, z);
            e.get(w);
            e.get(f);
            emitLaneSelect(e, z);
        },
        1 => {
            e.get(w);
            e.get(f);
            vop(e, v128_or);
        },
        else => {
            e.get(a);
            e.k32((@as(u8, 8) << z) - 1);
            vop(e, op_shr_s[z]);
            e.set(lq + 3); // the negative lanes
            e.get(w);
            e.get(f);
            vop(e, v128_or);
            e.get(lq + 3);
            vop(e, v128_andnot);
            e.get(f);
            e.get(lq + 3);
            vop(e, v128_or);
            e.set(f);
        },
    }
    e.set(lq);
    satFinish(e, v, lq, f);
}

/// SQXTN, UQXTN, SQXTUN and the saturating shift-right-narrows: the wide
/// lanes shifted (rounding: plus bit sh - 1 of the lane, which is
/// (x + 2^(sh-1)) >> sh without overflow), clamped to the narrow range in
/// the wide lanes (QC: the clamp changed an active lane), then packed.
fn emitQnarrow(e: *Emit, v: V) void {
    const wz: u2 = v.size + 1;
    const ss = v.x & 1 != 0;
    const ds = v.x & 2 != 0;
    const nb = @as(u32, 8) << v.size;
    const x = lq;
    const cl = lq + 1;
    get(e, v.n);
    if (v.sh != 0) {
        e.set(x);
        e.get(x);
        e.k32(v.sh);
        vop(e, if (ss) op_shr_s[wz] else op_shr_u[wz]);
        if (v.x & 4 != 0) {
            e.get(x);
            e.k32(v.sh - 1);
            vop(e, op_shr_u[wz]);
            kLanes(e, 1, wz);
            vop(e, v128_and);
            vop(e, op_add[wz]);
        }
    }
    e.set(x);
    const hi = lowOnes(if (ds) nb - 1 else nb);
    const lo: u64 = if (ds) lowOnes(2 * nb) & ~lowOnes(nb - 1) else 0;
    if (wz < 3) {
        e.get(x);
        if (ss) {
            kLanes(e, lo, wz);
            vop(e, op_max_s[wz]);
            kLanes(e, hi, wz);
            vop(e, op_min_s[wz]);
        } else {
            kLanes(e, hi, wz);
            vop(e, op_min_u[wz]);
        }
    } else if (ss) { // no i64x2 min or max
        k64x2(e, hi);
        e.get(x);
        e.get(x);
        k64x2(e, hi);
        vop(e, op_gt_s[3]);
        vop(e, v128_bitselect);
        e.set(cl);
        k64x2(e, lo);
        e.get(cl);
        e.get(cl);
        k64x2(e, lo);
        vop(e, op_lt_s[3]);
        vop(e, v128_bitselect);
    } else {
        k64x2(e, hi);
        e.get(x);
        e.get(x);
        e.k32(32);
        vop(e, op_shr_u[3]);
        k128(e, 0, 0);
        vop(e, op_ne[3]);
        vop(e, v128_bitselect);
    }
    e.set(cl);
    e.get(cl);
    e.get(x);
    vop(e, v128_xor);
    const sc = v.x & 8 != 0;
    if (sc) active(e, v);
    orQc(e);
    if (sc) {
        e.get(cl);
        k128(e, lowOnes(nb), 0);
        vop(e, v128_and);
        cm.setV(e, v.d);
    } else {
        emitNarrowPack(e, v, cl, false);
    }
}

/// SQDMULL, SQDMLAL, SQDMLSL: the exact products doubled with wrapping,
/// which wraps only to the most negative value (QC; xored to the most
/// positive), then the saturating accumulation of `qaddsubBits`.
fn emitQdmull(e: *Emit, v: V) void {
    const wz: u2 = v.size + 1;
    const a = cm.vloc(v.n);
    const b = lq + 1;
    const p = lq + 2;
    const f = lq + 3;
    getM(e, v);
    e.set(b);
    e.get(a);
    e.get(b);
    vop(e, op_extmul[v.size][v.code]);
    e.set(p);
    e.get(p);
    e.get(p);
    vop(e, op_add[wz]);
    e.set(p);
    e.get(p);
    kLanes(e, @as(u64, 1) << @intCast((@as(u32, 16) << v.size) - 1), wz);
    vop(e, op_eq[wz]);
    e.tee(f);
    e.get(p);
    vop(e, v128_xor);
    e.set(p);
    if (v.x == 0) {
        satFinish(e, v, p, f);
        return;
    }
    qaddsubBits(e, wz, false, v.x == 2, cm.vloc(v.d), p, lq + 4, lq + 5);
    e.set(lq);
    e.get(f);
    e.get(lq + 5);
    vop(e, v128_or);
    e.set(f);
    satFinish(e, v, lq, f);
}

// ---- tests (kindtest.zig: against the reference, compiled eagerly in the wasm64 unit tests) ----

const kt = @import("kindtest.zig");

fn vreg(r: std.Random) u32 {
    // a few registers often, so that results feed later ops
    return if (r.uintLessThan(u32, 4) == 0) r.uintLessThan(u32, 32) else r.uintLessThan(u32, 6);
}
pub fn pick(r: std.Random, comptime T: type, xs_: []const T) T {
    return xs_[r.uintLessThan(usize, xs_.len)];
}

/// An edge-valued vector into a register: MOVI (bytes 0x00/0xff, Q at
/// random), MOVI/MVNI of a shifted byte (0x80, 0x7f, 0x01, 0xfe, ...).
fn edgeV(r: std.Random) u32 {
    const vd = vreg(r);
    const q = r.uintLessThan(u32, 2) << 30;
    if (r.boolean()) return 0x6f00_e400 | q | (r.uintLessThan(u32, 8) << 16) | (r.uintLessThan(u32, 32) << 5) | vd; // movi .2d, #bytes
    const imm8 = pick(r, u32, &.{ 0x80, 0x7f, 0x01, 0xfe, 0xff, 0x00, 0x40 });
    const cmode = pick(r, u32, &.{ 0, 2, 4, 6, 8, 10, 14 }); // 32-bit shifted, 16-bit shifted, 8-bit
    return 0x0f00_0400 | q | (r.uintLessThan(u32, 2) << 29) | ((imm8 >> 5) << 16) | (cmode << 12) | ((imm8 & 31) << 5) | vd;
}

/// Words of the AdvSIMD classes vec.zig translates, with random fields
/// (sizes, Q, U, opcodes of the class: also reserved and untranslated
/// neighbours, which are interpreter calls or ILLEGAL), between edge values.
fn genArith(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = vreg(r);
    const q = r.uintLessThan(u32, 2) << 30;
    const u = r.uintLessThan(u32, 2) << 29;
    const size = r.uintLessThan(u32, 4) << 22;
    const rr = (vm << 16) | (vn << 5) | vd;
    out[0] = switch (r.uintLessThan(u32, 14)) {
        0, 1 => 0x0e20_0400 | q | u | size | (pick(r, u32, &.{ 0b10000, 0b10001, 0b00110, 0b00111, 0b01100, 0b01101, 0b10011, 0b00010, 0b10100, 0b10101, 0b10111, 0b01000, r.uintLessThan(u32, 24) }) << 11) | rr, // three same
        2 => 0x5e20_0400 | u | (if (r.uintLessThan(u32, 4) == 0) size else 3 << 22) | (pick(r, u32, &.{ 0b10000, 0b10001, 0b00110, 0b00111, 0b01100, 0b01000 }) << 11) | rr, // scalar three same
        3, 4 => 0x0e20_0800 | q | u | size | (pick(r, u32, &.{ 0, 1, 5, 8, 9, 10, 11, 18, 4 }) << 12) | (vn << 5) | vd, // two-reg misc
        5 => 0x0e30_0800 | q | u | size | (pick(r, u32, &.{ 0x1b, 0x0a, 0x1a, 0x03 }) << 12) | (vn << 5) | vd, // across lanes
        6 => 0x0e20_0000 | q | u | (r.uintLessThan(u32, 3) << 22) | (pick(r, u32, &.{ 0xc, 0x8, 0xa, 0, 1, 2, 3, 4, 0xe }) << 12) | rr, // three different
        7, 8 => blk: { // shift by immediate, vector and scalar
            const sc = r.uintLessThan(u32, 4) == 0;
            const immhb = (@as(u32, 1) << @intCast(if (sc) 6 else 3 + r.uintLessThan(u32, 4))) | r.uintLessThan(u32, 64);
            const opc = pick(r, u32, &.{ 0, 2, 8, 0xa, 0x14, 0x10, 0x4 });
            break :blk (if (sc) @as(u32, 0x5f00_0400) else 0x0f00_0400 | q) | u | ((immhb & 0x7f) << 16) | (opc << 11) | (vn << 5) | vd;
        },
        9 => if (r.boolean()) 0x5ef1_b800 | (vn << 5) | vd // addp d
        else 0x0f00_0000 | q | u | (r.uintLessThan(u32, 4) << 22) | (r.uintLessThan(u32, 8) << 20) | (pick(r, u32, &.{ 0, 4, 8, 2, 6, 10, 1 }) << 12) | (r.uintLessThan(u32, 2) << 11) | (vm << 16) | (vn << 5) | vd, // by element
        10 => edgeV(r),
        11 => 0x0e20_1c00 | q | (1 << 29) | (r.uintLessThan(u32, 4) << 22) | rr, // EOR, BSL, BIT, BIF
        12 => if (r.boolean()) 0x0e80_9400 | q | u | rr // SDOT, UDOT (vector)
        else 0x0f80_e000 | q | u | (r.uintLessThan(u32, 2) << 21) | (r.uintLessThan(u32, 2) << 11) | rr, // SDOT, UDOT (by element)
        else => 0x0f00_0400 | q | (r.uintLessThan(u32, 2) << 29) | (r.uintLessThan(u32, 8) << 16) | ((r.uintLessThan(u32, 6) * 2 + 1) << 12) | (r.uintLessThan(u32, 32) << 5) | vd, // ORR, BIC (immediate)
    };
    return 1;
}

/// Copies, permutes, table lookups, extracts.
fn genMove(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = vreg(r);
    const q = r.uintLessThan(u32, 2) << 30;
    const rr = (vm << 16) | (vn << 5) | vd;
    out[0] = switch (r.uintLessThan(u32, 9)) {
        0, 1 => 0x0e00_0400 | q | (r.uintLessThan(u32, 2) << 29) | (r.uintLessThan(u32, 32) << 16) | (pick(r, u32, &.{ 0, 3, 5, r.uintLessThan(u32, 16) }) << 11) | (vn << 5) | (if (r.boolean()) vd else kt.dst(r)), // DUP/INS (element), INS (general), SMOV
        2 => 0x5e00_0400 | (r.uintLessThan(u32, 32) << 16) | (vn << 5) | vd, // DUP (element), scalar
        3, 4 => 0x0e00_0800 | q | (r.uintLessThan(u32, 4) << 22) | (r.uintLessThan(u32, 8) << 12) | rr, // UZP, TRN, ZIP
        5 => 0x2e00_0000 | q | (r.uintLessThan(u32, 16) << 11) | rr, // EXT
        6 => 0x0e00_0000 | q | (r.uintLessThan(u32, 4) << 13) | (r.uintLessThan(u32, 2) << 12) | rr, // TBL, TBX
        7 => edgeV(r),
        else => blk: { // small indices into Vm for TBL (bytes 0..0x47)
            break :blk 0x6f00_e400 | (r.uintLessThan(u32, 8) << 16) | (r.uintLessThan(u32, 32) << 5) | vm; // movi vm.2d
        },
    };
    if (out[0] & 0xbf20_8c00 == 0x0e00_0000 and r.boolean()) {
        // TBL with in-range indices: AND Vm with 0x3f bytes first (movi + and)
        out[1] = out[0];
        out[0] = 0x4f01_e7e0 | 30; // movi v30.16b, #0x3f
        out[2] = out[1];
        out[1] = 0x4e20_1c00 | (30 << 16) | (vm << 5) | vm; // and vm, vm, v30
        return 3;
    }
    return 1;
}

/// AES (AESE + AESMC and AESD + AESIMC pairs as OpenSSL writes them, lone
/// ops, pairs on other registers), SHA1, SHA256, SHA512, PMULL.
fn genCrypto(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = vreg(r);
    const rr = (vm << 16) | (vn << 5) | vd;
    switch (r.uintLessThan(u32, 12)) {
        0, 1, 2 => { // aese/aesd vd, vn; aesmc/aesimc vd, vd
            const d = r.boolean();
            out[0] = (if (d) @as(u32, 0x4e28_5800) else 0x4e28_4800) | (vn << 5) | vd;
            const second = (if (d) @as(u32, 0x4e28_7800) else 0x4e28_6800);
            out[1] = switch (r.uintLessThan(u32, 8)) {
                0 => second | (vd << 5) | vm, // into another register
                1 => second | (vm << 5) | vm, // of another register
                2 => (if (d) @as(u32, 0x4e28_6800) else 0x4e28_7800) | (vd << 5) | vd, // the other direction
                3 => 0x4e20_1c00 | (vn << 16) | (vd << 5) | vd, // something else first
                else => second | (vd << 5) | vd,
            };
            return 2;
        },
        3 => out[0] = 0x4e28_4800 | (r.uintLessThan(u32, 4) << 12) | (vn << 5) | vd, // any AES op
        4 => out[0] = 0x5e00_0000 | (r.uintLessThan(u32, 8) << 12) | rr, // SHA1C/P/M/SU0, SHA256H/H2/SU1
        5 => out[0] = 0x5e28_0800 | (r.uintLessThan(u32, 4) << 12) | (vn << 5) | vd, // SHA1H, SHA1SU1, SHA256SU0
        6 => out[0] = 0xce60_8000 | (r.uintLessThan(u32, 4) << 10) | rr, // SHA512H/H2/SU1, RAX1
        7 => out[0] = 0xcec0_8000 | (vn << 5) | vd, // SHA512SU0
        8, 9 => out[0] = 0x0ee0_e000 | (r.uintLessThan(u32, 2) << 30) | rr, // PMULL, PMULL2 .1q
        10 => out[0] = edgeV(r),
        else => out[0] = 0x0e20_0400 | (1 << 30) | (pick(r, u32, &.{ 0b10000, 0b10001 }) << 11) | (r.uintLessThan(u32, 4) << 22) | rr,
    }
    return 1;
}

/// LD1/ST1 (multiple structures, 1-4 registers, Q at random) at the data
/// pages (also across a page end: handed back), post-index by immediate or
/// register, the base SP or x20..x22; ST1 into the code page with rwx_code.
fn genLd1(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const t = vreg(r);
    const q = r.uintLessThan(u32, 2) << 30;
    const l = r.uintLessThan(u32, 2) << 22;
    const opc = pick(r, u32, &.{ 0b0111, 0b1010, 0b0110, 0b0010, 0b1000, 0b0100, 0b0000 });
    const base = pick(r, u32, &.{ 20, 21, 22, 31, 19 });
    const post: u32 = switch (r.uintLessThan(u32, 3)) {
        0 => 0,
        1 => (1 << 23) | (31 << 16),
        else => (1 << 23) | (pick(r, u32, &.{ 9, 10 }) << 16),
    };
    // x9, x10: small positive or negative strides
    out[0] = 0xd280_0000 | (r.uintLessThan(u32, 128) << 5) | 9; // movz x9, #k
    out[1] = 0x9280_0000 | (r.uintLessThan(u32, 128) << 5) | 10; // movn x10, #k
    out[2] = if (r.uintLessThan(u32, 3) == 0)
        0x0c00_0000 | q | l | post | (opc << 12) | (r.uintLessThan(u32, 4) << 10) | (base << 5) | t
    else // single structure: LD1-4/ST1-4 lane, LD1R-LD4R (and unallocated neighbours)
        0x0d00_0000 | q | l | post | (r.uintLessThan(u32, 8) << 13) | (r.uintLessThan(u32, 2) << 12) | (r.uintLessThan(u32, 4) << 10) | (r.uintLessThan(u32, 2) << 21) | (base << 5) | t;
    if (out[2] & 0x0100_0000 != 0 and post == 0) out[2] &= ~@as(u32, 0x1f << 16);
    if (r.uintLessThan(u32, 4) == 0) // LDP/STP/LDNP/STNP of S, D, Q (opc 3: reserved)
        out[2] = 0x2c00_0000 | (r.uintLessThan(u32, 4) << 30) | (r.uintLessThan(u32, 4) << 23) | l | (r.uintLessThan(u32, 128) << 15) | (vreg(r) << 10) | (base << 5) | t;
    return 3;
}

fn genFpVec(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = vreg(r);
    const q = r.uintLessThan(u32, 2) << 30;
    const dbl = r.uintLessThan(u32, 2) << 22;
    const x9: u32 = 9;
    const rr = (vm << 16) | (vn << 5) | vd;
    switch (r.uintLessThan(u32, 18)) {
        0, 1 => { // edge f32 vector or lane insert
            const exps = [_]u32{ 0, 1, 2, 126, 127, 128, 158, 159, 253, 254, 255 };
            const mids = [_]u32{ 0x0000_0000, 0x8000_0000, 0x0000_0001, 0x007f_ffff, 0x0080_0000, 0x0080_0001, 0x0100_0000, 0x3380_0000, 0x3f80_0000, 0x3f80_0001, 0xbf00_0000, 0xbf80_0000, 0xbf80_0001, 0x4f00_0000, 0xcf00_0000, 0x4f80_0000, 0x7f7f_ffff, 0x7f80_0000, 0x7fc0_0042, 0x7f80_0042 };
            if (r.boolean()) {
                const w = mids[r.uintLessThan(usize, mids.len)] ^ (r.uintLessThan(u32, 2) << 31);
                out[0] = 0x5280_0000 | ((w & 0xffff) << 5) | x9; // movz w9, #lo
                out[1] = 0x72a0_0000 | (((w >> 16) & 0xffff) << 5) | x9; // movk w9, #hi, lsl 16
            } else {
                const top = (r.uintLessThan(u32, 2) << 15) | (exps[r.uintLessThan(usize, exps.len)] << 7) | pick(r, u32, &.{ 0, 1, 0x40, 0x7f });
                out[0] = 0x52a0_0000 | (top << 5) | x9; // movz w9, #top, lsl 16
                out[1] = 0x7280_0000 | (pick(r, u32, &.{ 0, 1, 0xffff }) << 5) | x9;
            }
            if (r.uintLessThan(u32, 3) == 0) {
                const lane = r.uintLessThan(u32, 4);
                out[2] = 0x4e04_1c00 | (lane << 19) | (x9 << 5) | vd; // ins vD.s[lane], w9
            } else {
                out[2] = 0x0e04_0c00 | q | (x9 << 5) | vd; // dup vD.{2,4}s, w9
            }
            return 3;
        },
        2 => { // edge f64 vector or lane insert
            const exps = [_]u32{ 0, 1, 2, 1022, 1023, 1024, 2045, 2046, 2047 };
            const top = (r.uintLessThan(u32, 2) << 15) | (exps[r.uintLessThan(usize, exps.len)] << 4) | pick(r, u32, &.{ 0, 1, 8, 15 });
            out[0] = 0xd2e0_0000 | (top << 5) | x9; // movz x9, #top, lsl 48
            out[1] = 0xf280_0000 | (pick(r, u32, &.{ 0, 1, 0xffff }) << 5) | x9;
            if (r.boolean()) {
                const lane = r.uintLessThan(u32, 2);
                out[2] = 0x4e08_1c00 | (lane << 20) | (x9 << 5) | vd; // ins vD.d[lane], x9
            } else {
                out[2] = 0x4e08_0c00 | (x9 << 5) | vd; // dup vD.2d, x9
            }
            return 3;
        },
        3 => { // FPCR: mostly 0, else RMode / FZ / DN
            const fc: u32 = if (r.uintLessThan(u32, 3) != 0) 0 else (r.uintLessThan(u32, 8) << 6) | (r.uintLessThan(u32, 2) << 9);
            out[0] = 0xd2a0_0000 | (fc << 5) | x9;
            out[1] = 0xd51b_4400 | x9; // msr fpcr, x9
            return 2;
        },
        4 => { // FPSR: 0, IXC, or all flags
            const fs = pick(r, u32, &.{ 0, 0x10, 0x9f });
            out[0] = 0xd280_0000 | (fs << 5) | x9;
            out[1] = 0xd51b_4420 | x9; // msr fpsr, x9
            return 2;
        },
        5, 6, 7, 8 => { // three same FP (FADD, FSUB, FMUL, FDIV, FMLA, FMLS, FMIN/FMAX/NM, FCMEQ/GE/GT + neighbours)
            const k = pick(r, u32, &.{
                0b0_0_11000, 0b0_0_11001, 0b0_0_11010, 0b0_0_11100, 0b0_0_11110,
                0b0_1_11000, 0b0_1_11001, 0b0_1_11010, 0b0_1_11110, 0b1_0_11011,
                0b1_0_11100, 0b1_0_11111, 0b1_1_11100,
                0b1_0_11010, // FADDP
            });
            const u = (k >> 6) & 1;
            const a = (k >> 5) & 1;
            const opc = k & 31;
            out[0] = 0x0e20_0400 | q | (u << 29) | (a << 23) | dbl | (opc << 11) | rr;
        },
        9, 10, 11 => { // two-register misc FP (FABS, FNEG, FSQRT, zero compares, SCVTF/UCVTF, FCVTZS/ZU)
            const k = pick(r, u32, &.{
                0b0_1_01100, 0b0_1_01101, 0b0_1_01110, 0b0_1_01111,
                0b1_1_01100, 0b1_1_01101, 0b1_1_01111, 0b1_1_11111,
                0b0_0_11101, 0b1_0_11101, 0b0_1_11011, 0b1_1_11011,
            });
            const u = (k >> 6) & 1;
            const a = (k >> 5) & 1;
            const opc = k & 31;
            out[0] = 0x0e20_0800 | q | (u << 29) | (a << 23) | dbl | (opc << 12) | (vn << 5) | vd;
        },
        12, 13 => { // by-element FMUL, FMLA, FMLS (+ .1d illegal neighbour when q==0, L==1)
            const opc = pick(r, u32, &.{ 0b1001, 0b0001, 0b0101 });
            const h = r.uintLessThan(u32, 2);
            const l = r.uintLessThan(u32, 2);
            const a: u32 = if (r.uintLessThan(u32, 8) == 0) 0 else 1;
            out[0] = 0x0f00_0000 | q | (a << 23) | dbl | (l << 21) | (opc << 12) | (h << 11) | rr;
        },
        14 => { // edge integer vectors for SCVTF/UCVTF
            out[0] = 0x5280_0000 | (pick(r, u32, &.{ 0, 1, 0xffff }) << 5) | x9;
            out[1] = 0x72a0_0000 | (pick(r, u32, &.{ 0, 0x4000, 0x7fff, 0x8000, 0xffff }) << 5) | x9;
            out[2] = 0x0e04_0c00 | q | (x9 << 5) | vd;
            return 3;
        },
        else => { // mix dirty high half before Q = 0
            out[0] = 0x4f01_e7e0 | vd; // movi vD.16b, #0x3f
            return 1;
        },
    }
    if (r.boolean()) {
        out[1] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
        out[2] = 0xd51b_4420 | 31; // msr fpsr, xzr
        return 3;
    }
    return 1;
}

/// Vector FMLA and FMLS (2S, 4S, 2D; vector and by element) over operands
/// whose fused and unfused results differ: the error of a product (FMUL,
/// FNEG, then FMLA, or FMUL then FMLS), significands at random next to 1
/// (MOVZ/MOVK, DUP or INS), zeros, between `genFpVec`'s words (edge lanes,
/// random FPCR and FPSR, dirty high halves); FPSR mostly with IXC set, and
/// read back after half the FMLAs.
fn genFmaVec(r: std.Random, out: []u32, pc: u64) usize {
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = vreg(r);
    const dbl = r.boolean();
    const q: u32 = if (dbl or r.boolean()) 1 << 30 else 0;
    const sz: u32 = @as(u32, @intFromBool(dbl)) << 22;
    const x9: u32 = 9;
    const sub = r.boolean();
    const mla = if (r.uintLessThan(u32, 3) == 0) blk: { // by element (D: L = 0), a third scalar
        const h = r.uintLessThan(u32, 2);
        const l: u32 = if (dbl) 0 else r.uintLessThan(u32, 2);
        const base: u32 = if (r.uintLessThan(u32, 3) == 0) 0x5f80_0000 else 0x0f80_0000 | q;
        break :blk base | sz | (l << 21) | (vm << 16) | (@as(u32, if (sub) 0b0101 else 0b0001) << 12) | (h << 11) | (vn << 5);
    } else 0x0e20_cc00 | q | (@as(u32, @intFromBool(sub)) << 23) | sz | (vm << 16) | (vn << 5);
    var i: usize = 0;
    switch (r.uintLessThan(u32, 12)) {
        0, 1 => return genFpVec(r, out, pc),
        2 => {
            out[0] = 0xd280_0000 | ((if (r.uintLessThan(u32, 4) == 0) @as(u32, 0) else 0x10) << 5) | x9;
            out[1] = 0xd51b_4420 | x9; // msr fpsr, x9
            return 2;
        },
        3, 4, 5 => { // a significand at random next to 1 (or 0) into all lanes or one lane of Vd
            const sign: u32 = r.uintLessThan(u32, 2) << 15;
            const zero = r.uintLessThan(u32, 6) == 0;
            if (dbl) {
                const top: u32 = if (zero) sign else sign | pick(r, u32, &.{ 0x3ff0, 0x3fe0, 0x4000, 0x3c90 }) | r.uintLessThan(u32, 16);
                out[0] = 0xd2e0_0000 | (top << 5) | x9; // movz x9, #top, lsl 48
                out[1] = 0xf2c0_0000 | ((if (zero) 0 else r.uintLessThan(u32, 65536)) << 5) | x9; // movk x9, #r, lsl 32
                out[2] = if (r.boolean()) 0x4e08_0c00 | (x9 << 5) | vd else 0x4e08_1c00 | (r.uintLessThan(u32, 2) << 20) | (x9 << 5) | vd; // dup vD.2d / ins vD.d[i]
            } else {
                const top: u32 = if (zero) sign else sign | pick(r, u32, &.{ 0x3f80, 0x3f00, 0x4000, 0x3300 }) | r.uintLessThan(u32, 128);
                out[0] = 0x52a0_0000 | (top << 5) | x9; // movz w9, #top, lsl 16
                out[1] = 0x7280_0000 | ((if (zero) 0 else r.uintLessThan(u32, 65536)) << 5) | x9; // movk w9, #r
                out[2] = if (r.boolean()) 0x0e04_0c00 | q | (x9 << 5) | vd else 0x4e04_1c00 | (r.uintLessThan(u32, 4) << 19) | (x9 << 5) | vd; // dup / ins vD.s[i]
            }
            return 3;
        },
        6, 7, 8 => { // the products' errors: Vd = fl(Vn * Vm), negated for FMLA
            out[0] = 0x2e20_dc00 | q | sz | (vm << 16) | (vn << 5) | vd; // fmul
            i = 1;
            if (!sub) {
                out[1] = 0x2ea0_f800 | q | sz | (vd << 5) | vd; // fneg
                i = 2;
            }
        },
        else => {},
    }
    out[i] = mla | vd;
    i += 1;
    if (r.boolean()) {
        out[i] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
        out[i + 1] = 0xd280_0200 | x9; // movz x9, #0x10 (IXC)
        out[i + 2] = 0xd51b_4420 | x9; // msr fpsr, x9
        return i + 3;
    }
    return i;
}

/// Scalar FCMEQ/FCMGE/FCMGT (register and #0), FCMLE/FCMLT #0, FACGE,
/// FACGT, FABD (vector and scalar), FMUL/FMLA/FMLS by element (scalar),
/// FADDP/FMAXP/FMINP/FMAXNMP/FMINNMP (vector and scalar), FMAXV/FMINV/
/// FMAXNMV/FMINNMV, FRINT*, FCVT{N,M,P,Z,A}{S,U}, SCVTF/UCVTF (D lanes),
/// FCVTN(2), FCVTL(2) (also from half edge values), with random Q, sz, U and neighbouring opcodes
/// (reserved, half precision, FCVTXN: calls or ILLEGAL), between
/// `genFpVec`'s words and values at rounding ties, at the integral limit
/// (2^23, 2^52), at the integer limits, at single precision's ends (for
/// FCVTN, also exact ties of its rounding) and 64-bit integers around 2^53;
/// FPCR with every rounding mode, FPSR read back after half the forms.
fn genFpMore(r: std.Random, out: []u32, pc: u64) usize {
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = vreg(r);
    const q = r.uintLessThan(u32, 2) << 30;
    const dbl = r.uintLessThan(u32, 2) << 22;
    const x9: u32 = 9;
    const rr = (vm << 16) | (vn << 5) | vd;
    switch (r.uintLessThan(u32, 22)) {
        0, 1, 2 => return genFpVec(r, out, pc),
        20 => { // FPCR, FPSR cleared, a NaN, denormal, tie or limit into Vn, FCVTL or FCVTN of it, FPSR read
            const fc = pick(r, u32, &.{ 0, 0, 1 << 6, 2 << 6, 3 << 6, 1 << 8, 1 << 9, 3 << 8, 1 << 10, (1 << 10) | (1 << 9), 1 << 3 });
            out[0] = 0xd2a0_0000 | (fc << 5) | x9; // movz x9, #fc, lsl 16
            out[1] = 0xd51b_4400 | x9; // msr fpcr, x9
            out[2] = 0xd51b_4420 | 31; // msr fpsr, xzr
            const form = r.uintLessThan(u32, 3);
            const narrow = form == 0;
            if (form == 2) { // a half into Vn's H lanes, FCVTL(2) .4s, .4h/.8h
                const h = pick(r, u32, &.{ 0x0000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x3555, 0x7bff, 0x7c00, 0x7c01, 0x7e00, 0x7fff, r.uintLessThan(u32, 0x8000) }) | (r.uintLessThan(u32, 2) << 15);
                out[3] = 0x5280_0000 | (h << 5) | x9; // movz w9, #h
                out[4] = if (r.uintLessThan(u32, 3) == 0)
                    0x4e02_1c00 | (r.uintLessThan(u32, 8) << 18) | (x9 << 5) | vn // ins vN.h[lane], w9
                else
                    0x4e02_0c00 | (x9 << 5) | vn; // dup vN.8h, w9
                out[5] = 0x0e21_7800 | q | (vn << 5) | vd; // fcvtl{2}
                out[6] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
                out[7] = 0xd51b_4420 | 31; // msr fpsr, xzr
                return 8;
            }
            if (narrow) {
                const top = pick(r, u32, &.{ 0x3ff0, 0x3ff0, 0x3fb9, 0x47ef, 0x47f0, 0x3810, 0x380f, 0x36a0, 0x0008, 0x0000, 0x7ff4, 0x7ff8 }) | (r.uintLessThan(u32, 2) << 15);
                out[3] = 0xd2e0_0000 | (top << 5) | x9; // movz x9, #top, lsl 48
                out[4] = 0xf2a0_0000 | (pick(r, u32, &.{ 0, 0x1000, 0x3000, 0x0001, 0xf000, 0xffff }) << 5) | x9; // movk x9, #k, lsl 16 (0x1000: a single tie)
                out[5] = if (r.uintLessThan(u32, 3) == 0)
                    0x4e08_1c00 | (r.uintLessThan(u32, 2) << 20) | (x9 << 5) | vn // ins vN.d[lane], x9
                else
                    0x4e08_0c00 | (x9 << 5) | vn; // dup vN.2d, x9
            } else {
                const w = pick(r, u32, &.{ 0x7f80_0001, 0x7fa0_0000, 0x7fc0_0001, 0x0000_0001, 0x0040_0000, 0x3fc0_0000, 0x7f80_0000 }) | (r.uintLessThan(u32, 2) << 31);
                out[3] = 0x5280_0000 | ((w & 0xffff) << 5) | x9; // movz w9, #lo
                out[4] = 0x72a0_0000 | (((w >> 16) & 0xffff) << 5) | x9; // movk w9, #hi, lsl 16
                out[5] = if (r.uintLessThan(u32, 3) == 0)
                    0x4e04_1c00 | (r.uintLessThan(u32, 4) << 19) | (x9 << 5) | vn // ins vN.s[lane], w9
                else
                    0x4e04_0c00 | (x9 << 5) | vn; // dup vN.4s, w9
            }
            out[6] = (if (narrow) @as(u32, 0x0e61_6800) else 0x0e61_7800) | q | (vn << 5) | vd; // fcvtn{2} / fcvtl{2}
            out[7] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
            out[8] = 0xd51b_4420 | 31; // msr fpsr, xzr
            return 9;
        },
        19 => { // a 64-bit integer around 2^53 or the limits into Vn, then SCVTF/UCVTF .2d of it
            out[0] = 0xd2e0_0000 | (pick(r, u32, &.{ 0x0020, 0x001f, 0x0040, 0x003f, 0x8000, 0xffff, 0xffe0, 0xffdf, 0x7fff, 0x0000 }) << 5) | x9; // movz x9, #k, lsl 48
            out[1] = 0xf280_0000 | (pick(r, u32, &.{ 0, 1, 2, 3, 0xffff }) << 5) | x9; // movk x9, #k
            out[2] = if (r.boolean()) 0x4e08_0c00 | (x9 << 5) | vn else 0x4e08_1c00 | (r.uintLessThan(u32, 2) << 20) | (x9 << 5) | vn;
            out[3] = 0x4e61_d800 | (r.uintLessThan(u32, 2) << 29) | (vn << 5) | vd; // scvtf/ucvtf vD.2d, vN.2d
            if (r.boolean()) {
                out[4] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
                out[5] = 0xd51b_4420 | 31; // msr fpsr, xzr
                return 6;
            }
            return 4;
        },
        17, 18 => { // FPCR, FPSR cleared, a tie, limit, denormal or NaN into every lane of Vn, a rounding or conversion of it
            const fc = pick(r, u32, &.{ 0, 0, 0, 1 << 6, 2 << 6, 3 << 6, 1 << 8, 1 << 8, 1 << 8 | 1 << 6, 1 << 9 });
            out[0] = 0xd2a0_0000 | (fc << 5) | x9; // movz x9, #fc, lsl 16
            out[1] = 0xd51b_4400 | x9; // msr fpcr, x9
            out[2] = 0xd51b_4420 | 31; // msr fpsr, xzr
            const d = r.boolean();
            const sign = r.uintLessThan(u32, 2);
            if (d) {
                const top = pick(r, u32, &.{ 0x3fe0, 0x3ff8, 0x4004, 0x400c, 0x3fd0, 0x4330, 0x43df, 0x43e0, 0x43ef, 0x43f0, 0x41df, 0x41e0, 0x41ef, 0x41f0, 0x0008, 0x0000, 0x7ff4, 0x7ff8 }) | (sign << 15);
                out[3] = 0xd2e0_0000 | (top << 5) | x9; // movz x9, #top, lsl 48
                out[4] = 0xf2c0_0000 | (pick(r, u32, &.{ 0, 0, 0xffff, 1 }) << 5) | x9; // movk x9, #k, lsl 32
                out[5] = 0x4e08_0c00 | (x9 << 5) | vn; // dup vN.2d, x9
            } else {
                const w = pick(r, u32, &.{ 0x3f00_0000, 0x3fc0_0000, 0x4020_0000, 0x4060_0000, 0x3e80_0000, 0x4aff_ffff, 0x4eff_ffff, 0x4f00_0000, 0x4f7f_ffff, 0x4f80_0000, 0x0000_0001, 0x0040_0000, 0x0000_0000, 0x7f80_0001, 0x7fc0_0001 }) | (sign << 31);
                out[3] = 0x5280_0000 | ((w & 0xffff) << 5) | x9; // movz w9, #lo
                out[4] = 0x72a0_0000 | (((w >> 16) & 0xffff) << 5) | x9; // movk w9, #hi, lsl 16
                out[5] = 0x0e04_0c00 | q | (x9 << 5) | vn; // dup vN.{2,4}s, w9
            }
            const k = pick(r, u32, &.{
                0b0_0_11000, 0b0_0_11001, 0b0_1_11000, 0b0_1_11001, 0b1_0_11000, 0b1_0_11001, 0b1_1_11001, // FRINTN, M, P, Z, A, X, I
                0b0_0_11010, 0b0_0_11011, 0b0_0_11100, 0b0_1_11010, 0b0_1_11011, // FCVTNS, MS, AS, PS, ZS
                0b1_0_11010, 0b1_0_11011, 0b1_0_11100, 0b1_1_11010, 0b1_1_11011, // FCVTNU, MU, AU, PU, ZU
            });
            out[6] = 0x0e20_0800 | (if (d) @as(u32, 1 << 30 | 1 << 22) else q) | (((k >> 6) & 1) << 29) | (((k >> 5) & 1) << 23) | ((k & 31) << 12) | (vn << 5) | vd;
            out[7] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
            out[8] = 0xd51b_4420 | 31; // msr fpsr, xzr
            return 9;
        },
        3 => { // f32 lanes at ties and limits
            const w = pick(r, u32, &.{
                0x3f00_0000, 0x3fc0_0000, 0x4020_0000, 0x3eff_ffff, 0x3f00_0001, 0x3f7f_ffff, // 0.5, 1.5, 2.5, below/above 0.5, below 1
                0x4b00_0000, 0x4b00_0001, 0x4aff_ffff, 0x4b40_0000, 0x4b80_0000, // around 2^23
                0x4eff_ffff, 0x4f00_0000, 0x4f7f_ffff, 0x4f80_0000, // 2^31, 2^32 and the floats below
                0x0000_0001, 0x0080_0000, 0x7f80_0000, 0x7f80_0001,
                0x7fc0_0000, 0x0000_0000,
            }) ^ (r.uintLessThan(u32, 2) << 31);
            out[0] = 0x5280_0000 | ((w & 0xffff) << 5) | x9; // movz w9, #lo
            out[1] = 0x72a0_0000 | (((w >> 16) & 0xffff) << 5) | x9; // movk w9, #hi, lsl 16
            out[2] = if (r.uintLessThan(u32, 3) == 0)
                0x4e04_1c00 | (r.uintLessThan(u32, 4) << 19) | (x9 << 5) | vd // ins vD.s[lane], w9
            else
                0x0e04_0c00 | q | (x9 << 5) | vd; // dup vD.{2,4}s, w9
            return 3;
        },
        4 => { // f64 lanes at ties and limits, single precision's ends and ties
            const top = pick(r, u32, &.{
                0x3fe0, 0x3ff8, 0x4004, 0x3ff0, 0x0000, 0x0008, // 0.5, 1.5, 2.5, 1, 0, a denormal
                0x4330, 0x4338, 0x4340, 0x41e0, 0x41f0, 0x43e0, 0x43df, 0x43f0, 0x43ef, // 2^52, 2^53, 2^31, 2^32, 2^63, 2^64
                0x3800, 0x380f, 0x3810, 0x3820, 0x47e0, 0x47ef, 0x47f0, // single denormal, normal, overflow
                0x7ff0, 0x7ff4, 0x7ff8,
            }) | (r.uintLessThan(u32, 2) << 15);
            out[0] = 0xd2e0_0000 | (top << 5) | x9; // movz x9, #top, lsl 48
            out[1] = switch (r.uintLessThan(u32, 3)) {
                0 => 0xf280_0000 | (pick(r, u32, &.{ 0, 1, 0xffff }) << 5) | x9, // movk x9, #k
                1 => 0xf2a0_0000 | (pick(r, u32, &.{ 0x1000, 0x3000, 0x2000, 0x0fff, 0x1001, 0xe000 }) << 5) | x9, // movk x9, #k, lsl 16 (0x1000: a single tie)
                else => 0xf2c0_0000 | (pick(r, u32, &.{ 0xffff, 0x8000, 1 }) << 5) | x9, // movk x9, #k, lsl 32
            };
            out[2] = if (r.boolean())
                0x4e08_1c00 | (r.uintLessThan(u32, 2) << 20) | (x9 << 5) | vd // ins vD.d[lane], x9
            else
                0x4e08_0c00 | (x9 << 5) | vd; // dup vD.2d, x9
            return 3;
        },
        5 => { // 64-bit integers around 2^53 and the limits (SCVTF/UCVTF .2d)
            out[0] = if (r.uintLessThan(u32, 4) == 0)
                0x9280_0000 | (pick(r, u32, &.{ 0, 1, 0xffff }) << 5) | x9 // movn x9, #k
            else
                0xd2e0_0000 | (pick(r, u32, &.{ 0, 0x0020, 0x001f, 0x0040, 0x003f, 0x8000, 0xffff, 0x7fff, 0xffe0, 0xffdf }) << 5) | x9; // movz x9, #k, lsl 48
            out[1] = 0xf280_0000 | (pick(r, u32, &.{ 0, 1, 2, 3, 0xffff }) << 5) | x9; // movk x9, #k
            out[2] = if (r.boolean()) 0x4e08_1c00 | (r.uintLessThan(u32, 2) << 20) | (x9 << 5) | vd else 0x4e08_0c00 | (x9 << 5) | vd;
            return 3;
        },
        6, 7 => { // three same: vector, or scalar (a third)
            const sc = r.uintLessThan(u32, 3) == 0;
            const k = if (sc) pick(r, u32, &.{
                0b0_0_11100, 0b1_0_11100, 0b1_1_11100, 0b1_0_11101, 0b1_1_11101, 0b1_1_11010,
                0b0_0_11011, 0b0_0_11010, 0b0_0_11111, // FMULX, (no scalar FADD), FRECPS
            }) else pick(r, u32, &.{
                0b1_1_11010, 0b1_0_11101, 0b1_1_11101, // FABD, FACGE, FACGT
                0b1_0_11110, 0b1_1_11110, 0b1_0_11000, 0b1_1_11000, 0b1_0_11010, // FMAXP, FMINP, FMAXNMP, FMINNMP, FADDP
                0b0_0_11011, // FMULX
            });
            const u = (k >> 6) & 1;
            const a = (k >> 5) & 1;
            out[0] = (if (sc) @as(u32, 0x5e20_0400) else 0x0e20_0400 | q) | (u << 29) | (a << 23) | dbl | ((k & 31) << 11) | rr;
        },
        8, 9, 10 => { // two-register misc: vector, or scalar compares with zero (a fifth)
            const sc = r.uintLessThan(u32, 5) == 0;
            const k = if (sc) pick(r, u32, &.{
                0b0_1_01100, 0b0_1_01101, 0b0_1_01110, 0b1_1_01100, 0b1_1_01101,
                0b1_1_01110, 0b0_0_01100, 0b0_1_01111, // reserved, no scalar FABS
            }) else pick(r, u32, &.{
                0b0_0_11000, 0b0_0_11001, 0b0_1_11000, 0b0_1_11001, 0b1_0_11000, 0b1_0_11001, 0b1_1_11001, // FRINTN, M, P, Z, A, X, I
                0b0_0_11010, 0b0_0_11011, 0b0_0_11100, 0b0_1_11010, 0b0_1_11011, // FCVTNS, MS, AS, PS, ZS
                0b1_0_11010, 0b1_0_11011, 0b1_0_11100, 0b1_1_11010, 0b1_1_11011, // FCVTNU, MU, AU, PU, ZU
                0b0_0_11101, 0b1_0_11101, // SCVTF, UCVTF
                0b0_0_10110, 0b0_0_10111, 0b1_0_10110, 0b1_0_10111, 0b0_1_10110, // FCVTN, FCVTL, FCVTXN, -, BFCVTN
                0b0_1_11000, // FRINT32Z
            });
            const u = (k >> 6) & 1;
            const a = (k >> 5) & 1;
            // FCVTN, FCVTL and the conversions mostly with sz = 1 (D lanes)
            const sz = if (r.uintLessThan(u32, 4) == 0) dbl else @as(u32, 1) << 22;
            out[0] = (if (sc) @as(u32, 0x5e20_0800) else 0x0e20_0800 | q) | (u << 29) | (a << 23) | sz | ((k & 31) << 12) | (vn << 5) | vd;
        },
        11 => { // scalar FMUL, FMLA, FMLS by element (+ FMULX, FCMLA and size 0 neighbours)
            const opc = pick(r, u32, &.{ 0b1001, 0b0001, 0b0101 });
            const u: u32 = if (r.uintLessThan(u32, 8) == 0) 1 else 0;
            const a: u32 = if (r.uintLessThan(u32, 8) == 0) 0 else 1;
            out[0] = 0x5f00_0000 | (u << 29) | (a << 23) | dbl | (r.uintLessThan(u32, 2) << 21) | (opc << 12) | (r.uintLessThan(u32, 2) << 11) | rr;
        },
        12 => { // scalar pairwise FMAXNMP, FADDP, FMAXP (+ U = 0, a = 1 neighbours, ADDP)
            const opc = pick(r, u32, &.{ 0b01100, 0b01101, 0b01111, 0b11011 });
            const u: u32 = if (r.uintLessThan(u32, 8) == 0) 0 else 1;
            out[0] = 0x5e30_0800 | (u << 29) | (r.uintLessThan(u32, 2) << 23) | dbl | (opc << 12) | (vn << 5) | vd;
        },
        13 => { // across lanes FMAXNMV, FMAXV (+ Q = 0, sz = 1, U = 0 neighbours)
            const opc = pick(r, u32, &.{ 0b01100, 0b01111 });
            const qq: u32 = if (r.uintLessThan(u32, 8) == 0) 0 else 1 << 30;
            const u: u32 = if (r.uintLessThan(u32, 8) == 0) 0 else 1;
            const sz: u32 = if (r.uintLessThan(u32, 8) == 0) 1 << 22 else 0;
            out[0] = 0x0e30_0800 | qq | (u << 29) | (r.uintLessThan(u32, 2) << 23) | sz | (opc << 12) | (vn << 5) | vd;
        },
        14 => { // FPCR: every rounding mode, FZ, DN
            const fc: u32 = (r.uintLessThan(u32, 4) << 6) | (@as(u32, @intFromBool(r.uintLessThan(u32, 4) == 0)) << 8) | (r.uintLessThan(u32, 2) << 9);
            out[0] = 0xd2a0_0000 | (fc << 5) | x9;
            out[1] = 0xd51b_4400 | x9; // msr fpcr, x9
            return 2;
        },
        15 => { // FPCR = 0 (RMode nearest)
            out[0] = 0xd51b_4400 | 31; // msr fpcr, xzr
            return 1;
        },
        else => { // FPSR: 0 or IXC
            out[0] = 0xd280_0000 | (pick(r, u32, &.{ 0, 0x10 }) << 5) | x9;
            out[1] = 0xd51b_4420 | x9; // msr fpsr, x9
            return 2;
        },
    }
    if (r.boolean()) {
        out[1] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
        out[2] = 0xd51b_4420 | 31; // msr fpsr, xzr
        return 3;
    }
    return 1;
}

/// A special FP value (`dbl`: the top 16 and low 16 bits of a double, else
/// the high and low halves of a single) into x9 by MOVZ/MOVK: quiet NaNs
/// (also with a payload), signalling NaNs, infinities, zeros, denormals, the
/// smallest normal, the magnitudes next to 2^emin+1 (FADD's exact tiny
/// sums), 1, 2, values whose products overflow, the largest normal; either
/// sign.
pub fn specialFp(r: std.Random, out: []u32, dbl: bool) void {
    const x9: u32 = 9;
    const sign: u32 = r.uintLessThan(u32, 2) << 15;
    const T = struct { hi: u32, lo: u32 };
    const t = if (dbl) pick(r, T, &.{
        .{ .hi = 0x7ff8, .lo = 0 },      .{ .hi = 0x7fff, .lo = 0x1234 }, .{ .hi = 0x7ff8, .lo = 1 },
        .{ .hi = 0x7ff4, .lo = 0 },      .{ .hi = 0x7ff0, .lo = 1 },      .{ .hi = 0x7ff0, .lo = 0 },
        .{ .hi = 0x7ff0, .lo = 0 },      .{ .hi = 0, .lo = 0 },           .{ .hi = 0, .lo = 1 },
        .{ .hi = 0x000f, .lo = 0xffff }, .{ .hi = 0x0010, .lo = 0 },      .{ .hi = 0x001f, .lo = 0xffff },
        .{ .hi = 0x0020, .lo = 0 },      .{ .hi = 0x3ff0, .lo = 0 },      .{ .hi = 0x4000, .lo = 1 },
        .{ .hi = 0x7fe0, .lo = 0 },      .{ .hi = 0x7fef, .lo = 0xffff }, .{ .hi = 0x3ff8, .lo = 0 },
    }) else pick(r, T, &.{
        .{ .hi = 0x7fc0, .lo = 0 },      .{ .hi = 0x7fff, .lo = 0x1234 }, .{ .hi = 0x7fc0, .lo = 1 },
        .{ .hi = 0x7fa0, .lo = 0 },      .{ .hi = 0x7f80, .lo = 1 },      .{ .hi = 0x7f80, .lo = 0 },
        .{ .hi = 0x7f80, .lo = 0 },      .{ .hi = 0, .lo = 0 },           .{ .hi = 0, .lo = 1 },
        .{ .hi = 0x007f, .lo = 0xffff }, .{ .hi = 0x0080, .lo = 0 },      .{ .hi = 0x00ff, .lo = 0xffff },
        .{ .hi = 0x0100, .lo = 0 },      .{ .hi = 0x3f80, .lo = 0 },      .{ .hi = 0x4000, .lo = 1 },
        .{ .hi = 0x7f00, .lo = 0 },      .{ .hi = 0x7f7f, .lo = 0xffff }, .{ .hi = 0x3fc0, .lo = 0 },
    });
    if (dbl) {
        out[0] = 0xd2e0_0000 | ((t.hi | sign) << 5) | x9; // movz x9, #hi, lsl 48
        out[1] = 0xf280_0000 | (t.lo << 5) | x9; // movk x9, #lo
    } else {
        out[0] = 0x5280_0000 | (t.lo << 5) | x9; // movz w9, #lo
        out[1] = 0x72a0_0000 | ((t.hi | sign) << 5) | x9; // movk w9, #hi, lsl 16
    }
}

/// The AdvSIMD FP forms off their fast paths (`vecFpSlow`, through
/// opexec.jitFp) over registers whose lanes are mostly NaN, infinite and
/// tiny values (`specialFp`, by DUP or INS): FADD, FSUB, FMUL, FDIV, FABD, FADDP,
/// FMAX/FMIN(NM)(P), FCMEQ/GE/GT, FACGE/GT, the compares with zero, FSQRT,
/// FRINT*, FMLA/FMLS (vector and by element), and the scalar forms (FABD,
/// compares, FMUL/FMLA/FMLS by element, pairwise); FPCR mostly 0 (else FZ,
/// DN or a rounding mode), FPSR mostly IXC alone, read back after half the
/// ops and set to IXC again.
fn genFpSpecialVec(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = vreg(r);
    const q = r.uintLessThan(u32, 2) << 30;
    const sz = r.uintLessThan(u32, 2);
    const x9: u32 = 9;
    const rr = (vm << 16) | (vn << 5) | vd;
    switch (r.uintLessThan(u32, 16)) {
        0, 1, 2, 3, 4 => {
            const dbl = r.boolean();
            specialFp(r, out, dbl);
            const t = r.uintLessThan(u32, 6);
            out[2] = if (dbl)
                (if (r.boolean()) 0x4e08_0c00 | (x9 << 5) | t else 0x4e08_1c00 | (r.uintLessThan(u32, 2) << 20) | (x9 << 5) | t) // dup .2d / ins .d[i]
            else if (r.boolean()) 0x0e04_0c00 | q | (x9 << 5) | t else 0x4e04_1c00 | (r.uintLessThan(u32, 4) << 19) | (x9 << 5) | t; // dup / ins .s[i]
            return 3;
        },
        5 => {
            const fc: u32 = if (r.uintLessThan(u32, 4) != 0) 0 else pick(r, u32, &.{ 1 << 8, 1 << 9, 1 << 6, 2 << 6, 3 << 6 });
            out[0] = 0xd2a0_0000 | (fc << 5) | x9; // movz x9, #fc, lsl 16
            out[1] = 0xd51b_4400 | x9; // msr fpcr, x9
            return 2;
        },
        6 => {
            out[0] = 0xd280_0000 | (pick(r, u32, &.{ 0x10, 0x10, 0x10, 0, 0x9f }) << 5) | x9;
            out[1] = 0xd51b_4420 | x9; // msr fpsr, x9
            return 2;
        },
        7, 8, 9, 10 => { // three same: FADD FSUB FMUL FDIV FABD FADDP FMAX FMIN FMAXNM FMINNM, pairwise, compares
            const k = pick(r, u32, &.{
                0b0_0_11010, 0b0_1_11010, 0b1_0_11011, 0b1_0_11111, 0b1_1_11010, 0b1_0_11010,
                0b0_0_11110, 0b0_1_11110, 0b0_0_11000, 0b0_1_11000, 0b1_0_11110, 0b1_1_11000,
                0b0_0_11100, 0b1_0_11100, 0b1_1_11100, 0b1_0_11101, 0b1_1_11101,
                0b0_0_11001, 0b0_1_11001, 0b0_0_11001, 0b0_1_11001, // FMLA, FMLS
            });
            const qq: u32 = if (sz == 1) 1 << 30 else q;
            out[0] = 0x0e20_0400 | qq | (((k >> 6) & 1) << 29) | (((k >> 5) & 1) << 23) | (sz << 22) | ((k & 31) << 11) | rr;
        },
        11 => { // compares with zero, FSQRT, FRINT[NMPZAXI]
            const k = pick(r, u32, &.{
                0b0_1_01100, 0b0_1_01101, 0b0_1_01110, 0b1_1_01100, 0b1_1_01101, 0b1_1_11111,
                0b0_0_11000, 0b0_0_11001, 0b0_1_11000, 0b0_1_11001, 0b1_0_11000, 0b1_0_11001,
                0b1_1_11001,
            });
            const qq: u32 = if (sz == 1) 1 << 30 else q;
            out[0] = 0x0e20_0800 | qq | ((k >> 6) << 29) | (((k >> 5) & 1) << 23) | (sz << 22) | ((k & 31) << 12) | (vn << 5) | vd;
        },
        12 => { // scalar three same: FABD, FCMEQ/GE/GT, FACGE/GT
            const k = pick(r, u32, &.{ 0b1_1_11010, 0b0_0_11100, 0b1_0_11100, 0b1_1_11100, 0b1_0_11101, 0b1_1_11101 });
            out[0] = 0x5e20_0400 | (((k >> 6) & 1) << 29) | (((k >> 5) & 1) << 23) | (sz << 22) | ((k & 31) << 11) | rr;
        },
        13 => { // scalar compares with zero
            const k = pick(r, u32, &.{ 0b0_01100, 0b0_01101, 0b0_01110, 0b1_01100, 0b1_01101 });
            out[0] = 0x5e20_0800 | ((k >> 5) << 29) | (1 << 23) | (sz << 22) | ((k & 31) << 12) | (vn << 5) | vd;
        },
        14 => { // scalar pairwise: FADDP, FMAXNMP, FMINNMP, FMAXP, FMINP
            out[0] = pick(r, u32, &.{ 0x7e30_d800, 0x7e30_c800, 0x7eb0_c800, 0x7e30_f800, 0x7eb0_f800 }) | (sz << 22) | (vn << 5) | vd;
        },
        else => { // FMUL, FMLA, FMLS by element (vector and scalar)
            const h = r.uintLessThan(u32, 2);
            const l: u32 = if (sz == 1) 0 else r.uintLessThan(u32, 2);
            const op = pick(r, u32, &.{ 0x9000, 0x1000, 0x5000 });
            const base: u32 = if (r.boolean()) 0x5f80_0000 else 0x0f80_0000 | (if (sz == 1) @as(u32, 1) << 30 else q);
            out[0] = base | op | (sz << 22) | (l << 21) | (h << 11) | rr;
        },
    }
    if (r.boolean()) {
        out[1] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
        out[2] = 0xd280_0200 | x9; // movz x9, #0x10 (IXC)
        out[3] = 0xd51b_4420 | x9; // msr fpsr, x9
        return 4;
    }
    return 1;
}

test "a64 jit vec: NaN, infinite and tiny lanes" {
    try kt.kind(.generic, genFpSpecialVec, .{ .rounds = 300, .words = 48 });
    try kt.kind(.generic, genFpSpecialVec, .{ .seed = 2, .rounds = 300, .words = 48 });
}

test "a64 jit vec: arithmetic" {
    try kt.kind(.generic, genArith, .{ .rounds = 300, .words = 48 });
    try kt.kind(.generic, genArith, .{ .seed = 2, .rounds = 300, .words = 48 });
}
test "a64 jit vec: AdvSIMD FP" {
    try kt.kind(.generic, genFpVec, .{ .rounds = 300, .words = 48 });
    try kt.kind(.generic, genFpVec, .{ .seed = 2, .rounds = 300, .words = 48 });
}
test "a64 jit vec: AdvSIMD FP scalar, rounding, conversions" {
    try kt.kind(.generic, genFpMore, .{ .rounds = 300, .words = 48 });
    try kt.kind(.generic, genFpMore, .{ .seed = 2, .rounds = 300, .words = 48 });
    try kt.kind(.generic, genFpMore, .{ .seed = 3, .rounds = 300, .words = 48 });
}
test "a64 jit vec: fused multiply-add" {
    try kt.kind(.generic, genFmaVec, .{ .rounds = 300, .words = 48 });
    try kt.kind(.generic, genFmaVec, .{ .seed = 2, .rounds = 300, .words = 48 });
}
test "a64 jit vec: moves and permutes" {
    try kt.kind(.generic, genMove, .{ .rounds = 300, .words = 48 });
}
test "a64 jit vec: crypto" {
    try kt.kind(.generic, genCrypto, .{ .rounds = 300, .words = 48 });
    try kt.kind(.generic, genCrypto, .{ .seed = 2, .rounds = 300, .words = 48 });
}
test "a64 jit vec: ld1, st1" {
    try kt.kind(.generic, genLd1, .{ .rounds = 200 });
    try kt.kind(.generic, genLd1, .{ .seed = 2, .warm_tlb = true, .rounds = 200 });
    try kt.kind(.generic, genLd1, .{ .seed = 3, .warm_tlb = true, .rwx_code = true, .rounds = 100 });
}

/// The classes of the long sums, absolute differences, halving ops, CLZ,
/// CLS, RBIT and PMUL with random Q, U and size (reserved sizes too) and a
/// neighbouring opcode now and then, between edge values, shifted edge
/// values (leading zeros and ones for CLZ/CLS) and the popcount idiom (CNT
/// then UADDLV).
fn genIntMore(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = vreg(r);
    const q = r.uintLessThan(u32, 2) << 30;
    const u = r.uintLessThan(u32, 2) << 29;
    const size = r.uintLessThan(u32, 4) << 22;
    const rr = (vm << 16) | (vn << 5) | vd;
    out[0] = switch (r.uintLessThan(u32, 10)) {
        0, 1 => 0x0e20_0400 | q | u | size | (pick(r, u32, &.{ 0b00000, 0b00010, 0b00100, 0b01110, 0b01111, 0b10011, r.uintLessThan(u32, 24) }) << 11) | rr, // three same
        2, 3 => 0x0e20_0800 | q | u | size | (pick(r, u32, &.{ 0b00010, 0b00110, 0b00100, 0b00101, r.uintLessThan(u32, 32) }) << 12) | (vn << 5) | vd, // two-reg misc
        4 => 0x0e30_0800 | q | u | size | (pick(r, u32, &.{ 0b00011, 0b00011, r.uintLessThan(u32, 32) }) << 12) | (vn << 5) | vd, // across lanes
        5 => 0x0e20_0000 | q | u | size | (pick(r, u32, &.{ 0b0101, 0b0111, r.uintLessThan(u32, 16) }) << 12) | rr, // three different
        6 => { // CNT, then UADDLV h of its bytes
            out[0] = 0x0e20_5800 | q | (vn << 5) | vd;
            out[1] = 0x2e30_3800 | q | (vd << 5) | vreg(r);
            return 2;
        },
        7 => blk: { // [SU]SHR by any amount: leading zeros or sign bits
            const immhb = (@as(u32, 1) << @intCast(3 + r.uintLessThan(u32, 3))) | r.uintLessThan(u32, 64);
            break :blk 0x0f00_0400 | q | u | ((immhb & 0x7f) << 16) | (vn << 5) | vd;
        },
        else => edgeV(r),
    };
    return 1;
}

test "a64 jit vec: long sums, absolute differences, halving, bit counts" {
    try kt.kind(.generic, genIntMore, .{ .rounds = 300, .words = 48 });
    try kt.kind(.generic, genIntMore, .{ .seed = 2, .rounds = 300, .words = 48 });
}

test "a64 jit vec: long sums, absolute differences, halving, bit counts are decoded and drawn" {
    const saved = jc.simd_ok;
    defer jc.simd_ok = saved;
    jc.simd_ok = true;
    // every legal form (registers 0) with its kind; the reserved sizes decode to nothing
    const Form = struct { w: u32, k: ?Kind };
    var forms: [512]Form = undefined;
    var nf: usize = 0;
    for (0..2) |qi| for (0..2) |ui| for (0..4) |zi| {
        const q: u32 = @intCast(qi);
        const u: u32 = @intCast(ui);
        const z: u32 = @intCast(zi);
        const f = (q << 30) | (u << 29) | (z << 22);
        for ([_]u32{ 0b00000, 0b00010, 0b00100, 0b01110, 0b01111, 0b10011 }) |opc| {
            if (opc == 0b00010 and u == 1) continue; // URHADD
            if (opc == 0b10011 and u == 0) continue; // MUL
            const k: ?Kind = if (z == 3 or (opc == 0b10011 and z != 0)) null else if (opc == 0b10011) .pmul else if (opc >= 0b01110) .abd else .halve;
            forms[nf] = .{ .w = 0x0e20_0400 | f | (opc << 11), .k = k };
            nf += 1;
        }
        for ([_]u32{ 0b00010, 0b00110, 0b00100 }) |opc| {
            forms[nf] = .{ .w = 0x0e20_0800 | f | (opc << 12), .k = if (z == 3) null else if (opc == 0b00100) .clz else .addlp };
            nf += 1;
        }
        if (u == 1 and z == 1) {
            forms[nf] = .{ .w = 0x0e20_0800 | f | (0b00101 << 12), .k = .rbit };
            nf += 1;
        }
        forms[nf] = .{ .w = 0x0e30_0800 | f | (0b00011 << 12), .k = if (z == 3 or (z == 2 and q == 0)) null else .addlv };
        nf += 1;
        for ([_]u32{ 0b0101, 0b0111 }) |opc| {
            forms[nf] = .{ .w = 0x0e20_0000 | f | (opc << 12), .k = if (z == 3) null else .abdl };
            nf += 1;
        }
    };
    var drawn: [512]bool = @splat(false);
    var prng = std.Random.DefaultPrng.init(1);
    var buf: [2]u32 = undefined;
    for (0..100_000) |_| {
        const n = genIntMore(prng.random(), &buf, 0);
        for (buf[0..n]) |w| for (forms[0..nf], 0..) |f, i| {
            // bits 20..16: Rm, but opcode bits in two-reg misc and across lanes
            const mask: u32 = if (w & 0xc00 == 0x800) 0xffff_fc00 else 0xffe0_fc00;
            if (w & mask == f.w) drawn[i] = true;
        };
    }
    for (forms[0..nf], 0..) |f, i| {
        const got: ?Kind = if (decode(f.w)) |v| v.k else null;
        if (got != f.k or !drawn[i]) {
            std.debug.print("form {x}: want {any} got {any}, drawn {}\n", .{ f.w, f.k, got, drawn[i] });
            return error.TestUnexpectedResult;
        }
    }
}

/// Rounding shifts by immediate ([SU]RSHR, [SU]RSRA, vector and scalar,
/// right shifts of 1, 2, esize - 1, esize and at random, next to [SU]SHR,
/// SHRN and RSHRN), the high-half narrows, SHLL, shifts by register on
/// every lane size (also scalar), MUL/MLA/MLS/URHADD on every size, scalar
/// two-reg misc; with random fields (also reserved and untranslated
/// neighbours), between edge vectors and per-lane shift counts around 0
/// and each element size (MOVI of a byte, INS of a byte or halfword).
fn genShiftNarrow(r: std.Random, out: []u32, pc: u64) usize {
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = vreg(r);
    const q = r.uintLessThan(u32, 2) << 30;
    const u = r.uintLessThan(u32, 2) << 29;
    const size = r.uintLessThan(u32, 4) << 22;
    const rr = (vm << 16) | (vn << 5) | vd;
    const counts = [_]u32{ 0, 1, 2, 0xff, 0xfe, 0x7f, 0x80, 7, 8, 9, 0xf9, 0xf8, 0xf7, 15, 16, 17, 0xf1, 0xf0, 0xef, 31, 32, 33, 0xe1, 0xe0, 0xdf, 63, 64, 65, 0xc1, 0xc0, 0xbf };
    out[0] = switch (r.uintLessThan(u32, 14)) {
        0, 1, 2 => blk: { // shift by immediate
            const sc = r.uintLessThan(u32, 4) == 0;
            const z: u5 = if (sc and r.uintLessThan(u32, 4) != 0) 3 else @intCast(r.uintLessThan(u32, 4));
            const esize = @as(u32, 8) << z;
            const right: u32 = switch (r.uintLessThan(u32, 5)) {
                0 => 1,
                1 => 2,
                2 => esize - 1,
                3 => esize,
                else => 1 + r.uintLessThan(u32, esize),
            };
            const opc = pick(r, u32, &.{ 0b00100, 0b00110, 0b00100, 0b00110, 0b10001, 0b10001, 0b10000, 0b00000, 0b00010 });
            break :blk (if (sc) @as(u32, 0x5f00_0400) else 0x0f00_0400 | q) | u | ((2 * esize - right) << 16) | (opc << 11) | (vn << 5) | vd;
        },
        3 => 0x0e20_0000 | q | u | size | (pick(r, u32, &.{ 0b0100, 0b0110, 0b0100, 0b0110, 0b0101, 0b0111 }) << 12) | rr, // [R]ADDHN, [R]SUBHN
        4 => 0x0e20_0800 | q | (if (r.uintLessThan(u32, 4) == 0) u else 1 << 29) | size | (0b10011 << 12) | (vn << 5) | vd, // SHLL
        5, 6 => 0x0e20_0400 | q | u | size | (pick(r, u32, &.{ 0b01000, 0b01010 }) << 11) | rr, // [SU][R]SHL
        7 => 0x5e20_0400 | u | (if (r.uintLessThan(u32, 4) == 0) size else 3 << 22) | (pick(r, u32, &.{ 0b01000, 0b01010 }) << 11) | rr, // scalar
        8 => 0x0e20_0400 | q | u | (if (r.boolean()) 0 else size) | (pick(r, u32, &.{ 0b10011, 0b10010, 0b00010 }) << 11) | rr, // MUL, MLA, MLS, URHADD (PMUL, SRHADD)
        9 => 0x5e20_0800 | u | (if (r.uintLessThan(u32, 4) == 0) size else 3 << 22) | (pick(r, u32, &.{ 8, 9, 10, 11, 3, 7 }) << 12) | (vn << 5) | vd, // scalar two-reg misc
        10 => blk: { // movi vD.16b/8b, #count
            const k = pick(r, u32, &counts);
            break :blk 0x0f00_e400 | q | ((k >> 5) << 16) | ((k & 31) << 5) | vd;
        },
        11 => { // movz w9, #count (random high byte); ins vD.b[i] or vD.h[i], w9
            out[0] = 0x5280_0000 | (((r.uintLessThan(u32, 256) << 8) | pick(r, u32, &counts)) << 5) | 9;
            out[1] = 0x4e00_1c00 | (if (r.boolean()) (r.uintLessThan(u32, 16) << 17) | (1 << 16) else (r.uintLessThan(u32, 8) << 18) | (2 << 16)) | (9 << 5) | vd;
            return 2;
        },
        12 => edgeV(r),
        else => return genArith(r, out, pc),
    };
    if (out[0] & 0x8f20_ec00 == 0x0e20_4400 and r.boolean()) { // [SU][R]SHL: a count around the element size into Vm first
        const es = @as(u32, 8) << @intCast(bits(out[0], 23, 22));
        const k = pick(r, u32, &.{ es - 1, es, es + 1, 0x100 - es + 1, 0x100 - es, 0x100 - es - 1, 0, 0xff }) & 0xff;
        out[1] = out[0];
        out[0] = 0x4f00_e400 | ((k >> 5) << 16) | ((k & 31) << 5) | vm; // movi vm.16b, #count
        return 2;
    }
    return 1;
}

test "a64 jit vec: rounding shifts, narrows, lane sizes" {
    try kt.kind(.generic, genShiftNarrow, .{ .rounds = 300, .words = 48 });
    try kt.kind(.generic, genShiftNarrow, .{ .seed = 2, .rounds = 300, .words = 48 });
}

/// The saturating forms (`sat`) and SHA3 with random fields (sizes, Q, U,
/// shifts, indices; also reserved and untranslated neighbours) between
/// edge vectors: MOVI edges, edge lane values (the most negative and
/// positive, ...) by DUP or INS, edge vectors whose low element is then
/// zeroed (lanes that saturate only where Q = 0 or a scalar form does not
/// look); FPSR.QC set or clear before, read back after half the ops.
fn genSat(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = if (r.uintLessThan(u32, 4) == 0) vn else vreg(r); // both operands extreme
    const q = r.uintLessThan(u32, 2) << 30;
    const u = r.uintLessThan(u32, 2) << 29;
    const size = r.uintLessThan(u32, 4) << 22;
    const rr = (vm << 16) | (vn << 5) | vd;
    const x9: u32 = 9;
    const sc = r.uintLessThan(u32, 3) == 0;
    const pre: u32 = if (sc) 0x5000_0000 else q; // scalar: bits 30, 28
    var w: u32 = undefined;
    var i: usize = 0; // setup words before w
    switch (r.uintLessThan(u32, 22)) {
        0, 1 => out[0] = edgeV(r),
        2 => { // FPSR: clear, QC, or QC and IXC
            out[0] = 0xd2a0_0000 | (pick(r, u32, &.{ 0, 0x800, 0x800, 0x810 }) << 5) | x9; // movz x9, #k, lsl 16
            out[1] = 0xd51b_4420 | x9; // msr fpsr, x9
            return 2;
        },
        3, 4 => { // an edge lane value in every lane (DUP) or one lane (INS)
            const top = pick(r, u32, &.{ 0x8000, 0x7fff, 0xffff, 0x0000, 0x0001, 0x8001, 0x7ffe, 0x00ff, 0x0080, 0x007f });
            out[0] = 0xd280_0000 | (r.uintLessThan(u32, 4) << 21) | (top << 5) | x9; // movz x9, #top, lsl 16 k
            out[1] = 0xf280_0000 | (r.uintLessThan(u32, 4) << 21) | (pick(r, u32, &.{ 0, 1, 0xffff, 0x8000, 0x7fff }) << 5) | x9; // movk
            const z: u5 = @intCast(r.uintLessThan(u32, 4));
            const imm5 = ((@as(u32, 1) << z) | (r.uintLessThan(u32, 16) << (z + 1))) & 0x1f;
            out[2] = if (r.boolean())
                0x0e00_0c00 | (if (z == 3) @as(u32, 1) << 30 else q) | ((@as(u32, 1) << z) << 16) | (x9 << 5) | vd // dup
            else
                0x4e00_1c00 | (imm5 << 16) | (x9 << 5) | vd; // ins
            return 3;
        },
        5 => { // an edge vector (Q = 1), then its low element or low half zeroed
            out[0] = (edgeV(r) & ~@as(u32, 31)) | vd | (1 << 30);
            const z: u5 = @intCast(r.uintLessThan(u32, 4));
            out[1] = 0x4e00_1c00 | ((@as(u32, 1) << z) << 16) | (31 << 5) | vd; // ins vD.<z>[0], wzr
            return 2;
        },
        6, 7 => { // three same: [SU]QADD, [SU]QSUB, SQ[R]DMULH and neighbours
            const opc = pick(r, u32, &.{ 0b00001, 0b00101, 0b10110, 0b00001, 0b00101, 0b10110, 0b01001, 0b01011, r.uintLessThan(u32, 24) });
            w = 0x0e20_0400 | pre | u | size | (opc << 11) | rr;
        },
        8, 9 => { // two-reg misc: SQABS, SQNEG, SQXTN, UQXTN, SQXTUN, XTN, SUQADD/USQADD, ABS/NEG
            const opc = pick(r, u32, &.{ 0b00111, 0b10100, 0b10010, 0b00111, 0b10100, 0b10010, 0b00011, 0b01011 });
            w = 0x0e20_0800 | pre | u | size | (opc << 12) | (vn << 5) | vd;
        },
        10, 11, 12 => { // shift by immediate: SQSHLU, [SU]QSHL, the narrowing shifts
            const top: u5 = @intCast(r.uintLessThan(u32, 4));
            const low = pick(r, u32, &.{ r.uintLessThan(u32, 64), r.uintLessThan(u32, 64), 0, 63 }); // 0: shift left by 0, right by the size
            const immhb = ((@as(u32, 1) << (top + 3)) | low) & 0x7f;
            const opc = pick(r, u32, &.{ 0b01100, 0b01110, 0b10000, 0b10001, 0b10010, 0b10011 });
            w = 0x0f00_0400 | pre | u | (immhb << 16) | (opc << 11) | (vn << 5) | vd;
        },
        13 => { // three different: SQDMULL, SQDMLAL, SQDMLSL (U rarely)
            const opc = pick(r, u32, &.{ 0b1101, 0b1001, 0b1011 });
            const uu: u32 = if (r.uintLessThan(u32, 8) == 0) 1 << 29 else 0;
            w = 0x0e20_0000 | pre | uu | size | (opc << 12) | rr;
        },
        14, 15 => { // by element: SQDMULL, SQDMLAL, SQDMLSL, SQDMULH, SQRDMULH (U rarely)
            const opc = pick(r, u32, &.{ 0b1011, 0b0011, 0b0111, 0b1100, 0b1101 });
            const uu: u32 = if (r.uintLessThan(u32, 8) == 0) 1 << 29 else 0;
            w = 0x0f00_0000 | pre | uu | size | (r.uintLessThan(u32, 4) << 20) | (opc << 12) | (r.uintLessThan(u32, 2) << 11) | rr;
        },
        16 => w = switch (r.uintLessThan(u32, 4)) { // SHA3 (and SM3SS1, SHA512 neighbours)
            0 => 0xce00_0000 | (r.uintLessThan(u32, 4) << 21) | (vreg(r) << 10) | rr, // EOR3, BCAX
            1 => 0xce60_8c00 | rr, // RAX1
            2 => 0xce60_8000 | (r.uintLessThan(u32, 2) << 14) | (r.uintLessThan(u32, 4) << 10) | rr,
            else => 0xce80_0000 | (r.uintLessThan(u32, 64) << 10) | rr, // XAR
        },
        17 => { // read FPSR, clear it
            out[0] = 0xd53b_4420 | kt.dst(r);
            out[1] = 0xd51b_4420 | 31;
            return 2;
        },
        18, 19 => { // a wide lane value at a narrow range's ends (DUP of 2 << z bytes)
            const z: u6 = @intCast(1 + r.uintLessThan(u32, 3));
            const nb: u6 = @as(u6, 4) << @intCast(z); // the narrow width: 8, 16, 32
            const half = @as(u64, 1) << (nb - 1);
            const base = pick(r, u64, &.{ half - 1, half, 2 * half - 1, 2 * half, 0 -% half, 0 -% half -% 1, 0, ~@as(u64, 0) });
            const val = base +% pick(r, u64, &.{ 0, 0, 1, ~@as(u64, 0), 2 });
            for (0..4) |hw| out[hw] = (if (hw == 0) @as(u32, 0xd280_0000) else 0xf280_0000) | (@as(u32, @intCast(hw)) << 21) | (@as(u32, @truncate(val >> @intCast(16 * hw))) << 5) | x9; // movz/movk x9
            out[4] = 0x4e00_0c00 | ((@as(u32, 1) << @intCast(z)) << 16) | (x9 << 5) | vn; // dup vN, x9/w9
            i = 5;
            // then a narrow of it: SQXTN, UQXTN, SQXTUN, or a saturating shift-right-narrow by 1..4
            const ns: u32 = z - 1;
            w = if (r.boolean())
                0x0e20_0800 | pre | u | (ns << 22) | (pick(r, u32, &.{ 0b10100, 0b10010 }) << 12) | (vn << 5) | vd
            else
                0x0f00_0400 | pre | u | ((((@as(u32, 16) << @intCast(ns)) - 1 - r.uintLessThan(u32, 4)) & 0x7f) << 16) | (pick(r, u32, &.{ 0b10000, 0b10001, 0b10010, 0b10011 }) << 11) | (vn << 5) | vd;
        },
        20 => { // the most negative H or S value in every lane of Vn, used as both operands
            const z: u32 = 1 + r.uintLessThan(u32, 2);
            out[0] = 0x4f04_0400 | ((if (z == 1) @as(u32, 0b1010) else 0b0110) << 12) | vn; // movi vN.8h/4s, #0x80, lsl 8/24
            i = 1;
            const nn = (vn << 16) | (vn << 5) | vd;
            w = switch (r.uintLessThan(u32, 3)) {
                0 => 0x0e20_b400 | pre | u | (z << 22) | nn, // SQDMULH, SQRDMULH
                1 => 0x0f00_0000 | pre | (z << 22) | (r.uintLessThan(u32, 4) << 20) | (pick(r, u32, &.{ 0b1100, 0b1101, 0b1011, 0b0011, 0b0111 }) << 12) | (r.uintLessThan(u32, 2) << 11) | nn, // by element
                else => 0x0e20_0000 | pre | (z << 22) | (pick(r, u32, &.{ 0b1101, 0b1001, 0b1011 }) << 12) | nn, // SQDMULL, SQDMLAL, SQDMLSL
            };
        },
        else => w = 0x0e20_0400 | (1 << 30) | (pick(r, u32, &.{ 0b10000, 0b00001 }) << 11) | size | rr,
    }
    // Mostly FPSR cleared just before and read just after (QC of this op
    // alone), else read with what earlier ops left in it, or not at all.
    const o = out[i..];
    switch (r.uintLessThan(u32, 4)) {
        0 => {
            o[0] = w;
            return i + 1;
        },
        1 => {
            o[0] = w;
            o[1] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
            return i + 2;
        },
        else => {
            o[0] = 0xd51b_4420 | 31; // msr fpsr, xzr
            o[1] = w;
            o[2] = 0xd53b_4420 | kt.dst(r);
            return i + 3;
        },
    }
}

test "a64 jit vec: saturating forms and SHA3" {
    try kt.kind(.generic, genSat, .{ .rounds = 300, .words = 48 });
    try kt.kind(.generic, genSat, .{ .seed = 2, .rounds = 300, .words = 48 });
    try kt.kind(.generic, genSat, .{ .seed = 3, .rounds = 300, .words = 48 });
}

test "a64 jit vec: genSat draws every saturating and SHA3 form" {
    // Every kind, operation (x), element size and shape (Q, by element,
    // shifting) the JIT translates, decoded from the generator's words.
    const saved = jc.simd_ok;
    defer jc.simd_ok = saved;
    jc.simd_ok = true;
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    const first: usize = @intFromEnum(Kind.qaddsub);
    var seen = std.StaticBitSet(16 * 16 * 4 * 4).initEmpty();
    var buf: [8]u32 = undefined;
    for (0..200_000) |_| {
        const n = genSat(r, &buf, 0);
        for (buf[0..n]) |w| {
            const v = decode(w) orelse continue;
            const k: usize = @intFromEnum(v.k);
            if (k < first) continue;
            const shape: usize = switch (v.k) {
                .qnarrow => @as(usize, @intFromBool(v.q)) | (@as(usize, @intFromBool(v.sh != 0)) << 1),
                .qdmull, .qdmulh => @as(usize, @intFromBool(v.q)) | (@as(usize, @intFromBool(v.bc)) << 1),
                else => @intFromBool(v.q),
            };
            const sz: usize = switch (v.k) {
                .eor3, .bcax, .rax1, .xar => 0,
                else => v.size,
            };
            seen.set((((k - first) * 16 + @as(usize, v.x & 15)) * 4 + shape) * 4 + sz);
        }
    }
    const Want = struct { k: Kind, xs: []const u8, sizes: []const u8, shapes: []const u8 };
    const want = [_]Want{
        .{ .k = .qaddsub, .xs = &.{ 0, 1, 2, 3 }, .sizes = &.{ 0, 1, 2, 3 }, .shapes = &.{ 0, 1 } },
        .{ .k = .qdmulh, .xs = &.{ 0, 1 }, .sizes = &.{ 1, 2 }, .shapes = &.{ 0, 1, 2, 3 } },
        .{ .k = .qabsneg, .xs = &.{ 0, 1 }, .sizes = &.{ 0, 1, 2, 3 }, .shapes = &.{ 0, 1 } },
        .{ .k = .qshli, .xs = &.{ 0, 1, 2 }, .sizes = &.{ 0, 1, 2, 3 }, .shapes = &.{ 0, 1 } },
        // vector, Q = 0 and 1: XTN forms (no shift), shifting and rounding forms
        .{ .k = .qnarrow, .xs = &.{ 0, 1, 3 }, .sizes = &.{ 0, 1, 2 }, .shapes = &.{ 0, 1, 2, 3 } },
        .{ .k = .qnarrow, .xs = &.{ 4, 5, 7 }, .sizes = &.{ 0, 1, 2 }, .shapes = &.{ 2, 3 } },
        // scalar (x bit 3), unshifted and shifted
        .{ .k = .qnarrow, .xs = &.{ 8, 9, 11 }, .sizes = &.{ 0, 1, 2 }, .shapes = &.{ 0, 2 } },
        .{ .k = .qnarrow, .xs = &.{ 12, 13, 15 }, .sizes = &.{ 0, 1, 2 }, .shapes = &.{2} },
        .{ .k = .qdmull, .xs = &.{ 0, 1, 2 }, .sizes = &.{ 1, 2 }, .shapes = &.{ 0, 1, 2, 3 } },
        .{ .k = .eor3, .xs = &.{0}, .sizes = &.{0}, .shapes = &.{1} },
        .{ .k = .bcax, .xs = &.{0}, .sizes = &.{0}, .shapes = &.{1} },
        .{ .k = .rax1, .xs = &.{0}, .sizes = &.{0}, .shapes = &.{1} },
        .{ .k = .xar, .xs = &.{0}, .sizes = &.{0}, .shapes = &.{1} },
    };
    var missing: usize = 0;
    for (want) |wt| for (wt.xs) |x| for (wt.sizes) |sz| for (wt.shapes) |shape| {
        const k = @as(usize, @intFromEnum(wt.k)) - first;
        if (!seen.isSet(((k * 16 + x) * 4 + shape) * 4 + sz)) {
            std.debug.print("genSat: no {t} x {d} size {d} shape {d}\n", .{ wt.k, x, sz, shape });
            missing += 1;
        }
    };
    try std.testing.expectEqual(@as(usize, 0), missing);
}

test "a64 jit vec: SHA3 runs inline only while the CPU has it" {
    // Off, compiled code calls the interpreter, which raises ILLEGAL; on,
    // the word retires. Each word runs from a fresh decode.
    const mach = @import("../machine.zig");
    const run = @import("../run.zig");
    var m = try mach.Machine.init(std.testing.allocator);
    defer m.deinit();
    const words = [_]u32{ 0xce020c20, 0xce220c20, 0xce628c20, 0xce821c20 }; // eor3, bcax, rax1, xar
    for (words) |w| for ([_]bool{ false, true }) |on| {
        _ = run.setIsa(m.cpu, if (on) std.math.maxInt(u64) else ~c.featureBit(.sha3));
        m.code(0x10000, &.{ w, mach.svc0 });
        m.cpu.flushAll();
        for (0..4) |i| m.regs.v[i] = @as(u128, 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210) +% i;
        const ev = m.run(10);
        try std.testing.expectEqual(@as(u32, if (on) mach.EV_SYSCALL else mach.EV_ILLEGAL), ev);
        if (!on) try std.testing.expectEqual(@as(u64, w), m.cpu.ev.insn);
        if (!on) try std.testing.expectEqual(@as(u128, 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210), m.regs.v[0]);
    };
}

test "a64 jit vec: Q=0 TRN/ZIP native 16-byte shuffles, narrow uzp, shlreg i32, bc cache, level-2 FP" {
    const t = std.testing;
    const mach = @import("../machine.zig");
    const saved = jc.simd_ok;
    defer jc.simd_ok = saved;
    jc.simd_ok = true;

    // 1. Q=0 TRN1.8b, TRN2.8b, ZIP1.8b, ZIP2.2s decode to full 16-byte ARM64 native patterns
    //    (low 8 bytes match Q=0, upper 8 bytes complete the native 16-byte pattern; Q stays false).
    {
        // trn1 v0.8b, v1.8b, v2.8b = 0x0e02_2820
        const trn1_8b = decode(0x0e02_2820).?;
        try t.expect(!trn1_8b.q);
        try t.expectEqualSlices(u8, &.{ 0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30 }, &trn1_8b.idx);
        // zip1 v0.8b, v1.8b, v2.8b = 0x0e02_3820
        const zip1_8b = decode(0x0e02_3820).?;
        try t.expect(!zip1_8b.q);
        try t.expectEqualSlices(u8, &.{ 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23 }, &zip1_8b.idx);
        // zip2 v0.2s, v1.2s, v2.2s = 0x0e82_7820 -> TRN2.4s pattern
        const zip2_2s = decode(0x0e82_7820).?;
        try t.expect(!zip2_2s.q);
        try t.expectEqualSlices(u8, &.{ 4, 5, 6, 7, 20, 21, 22, 23, 12, 13, 14, 15, 28, 29, 30, 31 }, &zip2_2s.idx);
    }

    // 2. Live JIT vs reference interpreter parity for:
    //    - Q=0 permutes + RADDHN/RADDHN2 + XTN/XTN2 with dirty high halves
    //    - USHL/SSHL .4s/.2s/.2d across edge shift counts (-128, -33, -32, -31, -1, 0, 1, 31, 32, 33, 127)
    //    - Consecutive by-element SDOT / FMLA (exercises l_bc broadcast cache + invalidation)
    //    - Level-2 zero-guard FCMEQ/FCMGE/FCMGT/FCVTZS/FCVTZU/FCVTNS/FCVTAS with NaN/Inf/OOR lanes
    //    - Vector FP segment bridging FNEG.2d / BSL / SMAX with rollback on NaN/Inf/tiny lane
    const prog = [_]u32{
        0x0e02_2823, // trn1 v3.8b, v1.8b, v2.8b
        0x0e02_6824, // trn2 v4.8b, v1.8b, v2.8b
        0x0e02_3825, // zip1 v5.8b, v1.8b, v2.8b
        0x0e82_7826, // zip2 v6.2s, v1.2s, v2.2s
        0x2e22_4027, // raddhn v7.8b, v1.8h, v2.8h
        0x6e22_4027, // raddhn2 v7.16b, v1.8h, v2.8h
        0x0e21_2828, // xtn v8.8b, v1.8h
        0x4e21_2828, // xtn2 v8.16b, v1.8h
        0x6ea2_4429, // ushl v9.4s, v1.4s, v2.4s
        0x4ea2_442a, // sshl v10.4s, v1.4s, v2.4s
        0x2ea2_442b, // ushl v11.2s, v1.2s, v2.2s
        0x0ea2_442c, // sshl v12.2s, v1.2s, v2.2s
        0x6ee2_442d, // ushl v13.2d, v1.2d, v2.2d
        0x4ee2_442e, // sshl v14.2d, v1.2d, v2.2d
        0x4f82_e02f, // sdot v15.4s, v1.16b, v2.4b[0] (caches broadcast)
        0x4f82_e050, // sdot v16.4s, v2.16b, v2.4b[0] (reuses broadcast!)
        0x4f82_e071, // sdot v17.4s, v3.16b, v2.4b[0] (reuses broadcast!)
        0x4ea0_9821, // cmeq v1.4s, v1.4s, #0 (clobbers v1)
        0x4f81_e092, // sdot v18.4s, v4.16b, v1.4b[0] (fresh broadcast after write!)
        mach.svc0,
    };
    var m_jit = try mach.Machine.init(t.allocator);
    defer m_jit.deinit();
    var m_ref = try mach.Machine.init(t.allocator);
    defer m_ref.deinit();
    if (jc.enabled) m_ref.cpu.priv.jit.threshold = jc.never;

    const shifts = [_][4]u32{
        .{ 0, 1, 31, 32 },
        .{ 33, 127, 0xffff_ffff, 0xffff_ffe1 }, // -1, -31
        .{ 0xffff_ffe0, 0xffff_ffdf, 0xffff_ff80, 0x0000_0040 }, // -32, -33, -128, +64
        .{ 0x1234_00c0, 0xabcd_00c1, 0x5678_003f, 0x9abc_00bf }, // -64, -63, +63, -65
    };
    for (shifts, 0..) |sh, si| {
        m_jit.code(kt.code_va, &prog);
        m_ref.code(kt.code_va, &prog);
        m_jit.regs.pc = kt.code_va;
        m_ref.regs.pc = kt.code_va;
        const v1: u128 = 0x8000_0001_7fff_fffe_fedc_ba98_0123_4567 +% (@as(u128, si) << 40);
        const v2: u128 = @bitCast(sh);
        for ([_]*mach.Machine{ &m_jit, &m_ref }) |mc| {
            mc.regs.v[1] = v1;
            mc.regs.v[2] = v2;
            for (3..19) |r| mc.regs.v[r] = @as(u128, 0xdead_beef_cafe_babe_1122_3344_5566_7788) +% r;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_jit.run(100));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_ref.run(100));
        for (0..20) |r| try t.expectEqual(m_ref.regs.v[r], m_jit.regs.v[r]);
    }

    // 3. Level-2 FP (FPSR = CUMULATIVE) zero-guard FCMP/FCVTZS/FCVTZU/FCVTNS + .2s FP + segment rollback.
    const fp_prog = [_]u32{
        0x4e22_d423, // fadd v3.4s, v1.4s, v2.4s (enables fp_checked)
        0x6e22_e424, // fcmge v4.4s, v1.4s, v2.4s
        0x6ea2_e425, // fcmgt v5.4s, v1.4s, v2.4s
        0x4e22_e426, // fcmeq v6.4s, v1.4s, v2.4s
        0x4ea0_d827, // fcmeq v7.4s, v1.4s, #0.0
        0x4ea1_b828, // fcvtzs v8.4s, v1.4s
        0x6ea1_b829, // fcvtzu v9.4s, v1.4s
        0x4e21_a82a, // fcvtns v10.4s, v1.4s
        0x6e21_c82b, // fcvtau v11.4s, v1.4s
        0x0e22_d42c, // fadd v12.2s, v1.2s, v2.2s (Q=0 checked)
        0x2e22_dc2d, // fmul v13.2s, v1.2s, v2.2s (Q=0 checked)
        0x0e22_cc2e, // fmla v14.2s, v1.2s, v2.2s (Q=0 checked)
        0x6e22_d42f, // faddp v15.4s, v1.4s, v2.4s (FADDP checked)
        0x6ea2_d430, // fabd v16.4s, v1.4s, v2.4s (FABD checked)
        // Segment with interleaved FNEG.4s (pure un op) + FADD/FMUL:
        0x6e22_dc31, // fmul v17.4s, v1.4s, v2.4s
        0x6ea0_f831, // fneg v17.4s, v17.4s
        0x4e22_d631, // fadd v17.4s, v17.4s, v2.4s
        0x4e21_ce31, // fmla v17.4s, v17.4s, v1.4s
        mach.svc0,
    };
    const fp_cases = [_][2][4]u32{
        // Normal lanes
        .{ .{ 0x3fc0_0000, 0xbf00_0000, 0x4228_0000, 0xc37a_8000 }, .{ 0x3f80_0000, 0x4000_0000, 0xbf80_0000, 0x3e80_0000 } },
        // NaN, +Inf, -Inf, out-of-range, -0.0, subnormal
        .{ .{ 0x7fc0_0042, 0x7f80_0000, 0xff80_0000, 0x4f80_0000 }, .{ 0x8000_0000, 0x0000_0001, 0xcf00_0000, 0x7fa0_0001 } },
        // Exact ties and tiny normal (triggers segment rollback at level 1!)
        .{ .{ 0x3f00_0000, 0xbf00_0000, 0x0080_0000, 0x4020_0000 }, .{ 0x0080_0000, 0x3f00_0000, 0x0080_0000, 0xbf80_0000 } },
    };
    for ([_]u32{ c.FPSR_IXC, c.FPSR_CUMULATIVE }) |fpsr_init| {
        m_jit.cpu.resetCache();
        for (fp_cases) |fc| {
            m_jit.code(kt.code_va, &fp_prog);
            m_ref.code(kt.code_va, &fp_prog);
            for ([_]*mach.Machine{ &m_jit, &m_ref }) |mc| {
                mc.regs.pc = kt.code_va;
                mc.regs.fpcr = 0;
                mc.regs.fpsr = fpsr_init;
                mc.regs.v[1] = @bitCast(fc[0]);
                mc.regs.v[2] = @bitCast(fc[1]);
                for (3..18) |r| mc.regs.v[r] = @bitCast([4]f32{ 1.25, -2.5, 3.75, -0.5 });
            }
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_jit.run(100));
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_ref.run(100));
            try t.expectEqual(m_ref.regs.fpsr, m_jit.regs.fpsr);
            for (0..18) |r| try t.expectEqual(m_ref.regs.v[r], m_jit.regs.v[r]);
        }
    }
}

test "a64 jit vec: relaxed-SIMD fast_fp minmax, compare+BSL laneselect, in-range swizzle, fallback" {
    if (!jc.enabled) return error.SkipZigTest;
    const t = std.testing;
    const mach = @import("../machine.zig");
    var m = try mach.Machine.init(t.allocator);
    defer m.deinit();
    const buf = &m.cpu.priv.jit.buf;
    const block = std.mem.zeroes(kwemu.Block);

    const saved_simd = jc.simd_ok;
    const saved_fma = jc.fma_ok;
    defer {
        jc.simd_ok = saved_simd;
        jc.fma_ok = saved_fma;
    }
    jc.simd_ok = true;

    const hasSub = struct {
        fn f(hay: []const u8, needle: []const u8) bool {
            return std.mem.indexOf(u8, hay, needle) != null;
        }
    }.f;

    // 1. FMIN/FMAX .4s/.2d under fp_level == 3 + fma_ok emit relaxed_min/max (0x10d..0x110);
    //    when fma_ok == false or fp_level < 3, fall back to standard f32x4/f64x2.min/max.
    // fmin v0.4s, v1.4s, v2.4s = 0x4ea2_f420; fmax v0.2d, v1.2d, v2.2d = 0x4e62_f420
    const v_fmin_4s = decode(0x4ea2_f420).?;
    const v_fmax_2d = decode(0x4e62_f420).?;
    for ([_]bool{ true, false }) |fma| {
        jc.fma_ok = fma;
        var e: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
        e.x.fp_checked = true;
        e.x.fp_level = 3;
        emit(&e, v_fmin_4s, .{ .k = 0, .pc = 0, .b = &block, .self_loop = false });
        // 0x10d ULEB128 = 0x8d, 0x02
        try t.expectEqual(fma, hasSub(buf[0..e.pos], &.{ 0xfd, 0x8d, 0x02 }));
        try t.expectEqual(!fma, hasSub(buf[0..e.pos], &.{ 0xfd, 0xe8, 0x01 }));

        var e2: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
        e2.x.fp_checked = true;
        e2.x.fp_level = 3;
        emit(&e2, v_fmax_2d, .{ .k = 0, .pc = 0, .b = &block, .self_loop = false });
        // 0x110 ULEB128 = 0x90, 0x02
        try t.expectEqual(fma, hasSub(buf[0..e2.pos], &.{ 0xfd, 0x90, 0x02 }));
        try t.expectEqual(!fma, hasSub(buf[0..e2.pos], &.{ 0xfd, 0xf5, 0x01 }));
    }

    // 2. FCMGT.4S + BSL.16B emits i32x4.relaxed_laneselect (0x10b = 0x8b 0x02) when fma_ok,
    //    and falls back to v128.bitselect (0x52) when !fma_ok OR when mask is NOT from a compare!
    const mkGeneric = struct {
        fn f(raw: u32) ops.Op {
            return .{
                .h = .generic,
                .d = @truncate(raw),
                .e = @truncate(raw >> 8),
                .f = @truncate(raw >> 16),
                .g = @truncate(raw >> 24),
            };
        }
    }.f;
    const fcmgt_w: u32 = 0x6ea2_e420; // fcmgt v0.4s, v1.4s, v2.4s
    const bsl_w: u32 = 0x6e64_1c60; // bsl v0.16b, v3.16b, v4.16b
    const seq_cmp = [_]ops.Op{ mkGeneric(fcmgt_w), mkGeneric(bsl_w) };
    const v_bsl = decode(bsl_w).?;
    for ([_]bool{ true, false }) |fma| {
        jc.fma_ok = fma;
        var e: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
        e.x.member = &seq_cmp;
        emit(&e, v_bsl, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
        try t.expectEqual(fma, hasSub(buf[0..e.pos], &.{ 0xfd, 0x8b, 0x02 }));
        try t.expectEqual(!fma, hasSub(buf[0..e.pos], &.{ 0xfd, 0x52 }));
    }
    // Without a preceding compare producer, BSL MUST keep exact bitwise v128.bitselect!
    {
        jc.fma_ok = true;
        var e: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
        emit(&e, v_bsl, .{ .k = 0, .pc = 0, .b = &block, .self_loop = false });
        try t.expect(hasSub(buf[0..e.pos], &.{ 0xfd, 0x52 }));
        try t.expect(!hasSub(buf[0..e.pos], &.{ 0xfd, 0x8b, 0x02 }));
    }

    // 3. RBIT.16B uses dual pre-shifted LUTs (no i8x16.shl!) and i8x16.relaxed_swizzle (0x100) when fma_ok.
    const v_rbit = decode(0x6e60_5820).?; // rbit v0.16b, v1.16b
    for ([_]bool{ true, false }) |fma| {
        jc.fma_ok = fma;
        var e: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
        emit(&e, v_rbit, .{ .k = 0, .pc = 0, .b = &block, .self_loop = false });
        try t.expect(!hasSub(buf[0..e.pos], &.{ 0xfd, 0x6b })); // no i8x16.shl!
        try t.expectEqual(fma, hasSub(buf[0..e.pos], &.{ 0xfd, 0x80, 0x02 }));
        try t.expectEqual(!fma, hasSub(buf[0..e.pos], &.{ 0xfd, 0x0e }));
    }
}

test "a64 jit vec: FEAT_FCMA (FCADD & FCMLA vector & by-element) differential parity across rotations, sizes, NaN, Inf, -0.0" {
    const t = std.testing;
    const mach = @import("../machine.zig");
    var ms: [2]mach.Machine = .{ try mach.Machine.init(t.allocator), try mach.Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();

    // All valid JIT-accelerated FCMA encodings (v0 = op(v1, v2)):
    const insns = [_]u32{
        // FCADD vector: .2s #90/#270, .4s #90/#270, .2d #90/#270
        0x2e82_e420, 0x2e82_f420,
        0x6e82_e420, 0x6e82_f420,
        0x6ec2_e420, 0x6ec2_f420,
        // FCMLA vector: .2s #0/#90/#180/#270, .4s #0/#90/#180/#270, .2d #0/#90/#180/#270
        0x2e82_c420, 0x2e82_cc20, 0x2e82_d420, 0x2e82_dc20,
        0x6e82_c420, 0x6e82_cc20, 0x6e82_d420, 0x6e82_dc20,
        0x6ec2_c420, 0x6ec2_cc20, 0x6ec2_d420, 0x6ec2_dc20,
        // FCMLA by-element .4s: v2.s[0] #0/#90/#180/#270, v2.s[1] #0/#90/#180/#270
        0x6f82_1020, 0x6f82_3020, 0x6f82_5020, 0x6f82_7020,
        0x6f82_1820, 0x6f82_3820, 0x6f82_5820, 0x6f82_7820,
    };

    const s_vals = [_]u32{
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x3f80_0000, // +1.0
        0xbf80_0000, // -1.0
        0x4020_0000, // +2.5
        0xc0e0_0000, // -7.0
        0x0000_0001, // min subnormal
        0x0080_0000, // min normal
        0x7f7f_ffff, // max finite
        0x7f80_0000, // +Inf
        0xff80_0000, // -Inf
        0x7fc0_0011, // +qNaN
        0xffc0_0022, // -qNaN
        0x7f80_0033, // +sNaN
        0x3f80_0001, // 1 + 2^-23 (fused vs unfused rounding edge!)
    };
    const d_vals = [_]u64{
        0x0000_0000_0000_0000, // +0.0
        0x8000_0000_0000_0000, // -0.0
        0x3ff0_0000_0000_0000, // +1.0
        0xbff0_0000_0000_0000, // -1.0
        0x4004_0000_0000_0000, // +2.5
        0xc01c_0000_0000_0000, // -7.0
        0x0000_0000_0000_0001, // min subnormal
        0x7fef_ffff_ffff_ffff, // max finite
        0x7ff0_0000_0000_0000, // +Inf
        0xfff0_0000_0000_0000, // -Inf
        0x7ff8_0000_0000_0011, // +qNaN
        0xfff8_0000_0000_0022, // -qNaN
        0x7ff0_0000_0000_0033, // +sNaN
        0x3ff0_0000_0000_0001, // 1 + 2^-52 (fused vs unfused rounding edge!)
    };

    var prng = std.Random.DefaultPrng.init(0xFC3A_2026_0200);
    const r = prng.random();
    const fpsr_modes = [_]u32{ 0, c.FPSR_IXC, c.FPSR_CUMULATIVE };

    for (insns) |w| {
        const is_d = ((w >> 22) & 3) == 3;
        for (&ms) |*m| m.code(0x10000, &.{ w, mach.svc0 });
        for (0..32) |iter| {
            var regs = std.mem.zeroes(mach.Regs);
            regs.pc = 0x10000;
            regs.fpsr = fpsr_modes[iter % fpsr_modes.len];
            regs.fpcr = if (iter == 31) (1 << c.FPCR_RMODE_SHIFT) else if (iter == 30) c.FPCR_FZ else 0;
            for (0..3) |vr_i| {
                if (is_d) {
                    const a = d_vals[r.uintLessThan(usize, d_vals.len)];
                    const b = d_vals[r.uintLessThan(usize, d_vals.len)];
                    regs.v[vr_i] = c.fromLanes(u64, .{ a, b });
                } else {
                    var ls: [4]u32 = undefined;
                    for (&ls) |*lv| lv.* = s_vals[r.uintLessThan(usize, s_vals.len)];
                    regs.v[vr_i] = c.fromLanes(u32, ls);
                }
            }
            ms[0].regs = regs;
            ms[1].regs = regs;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[0].run(100));
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[1].runRef(100));
            try t.expectEqual(ms[1].regs.v[0], ms[0].regs.v[0]);
            try t.expectEqual(ms[1].regs.fpsr, ms[0].regs.fpsr);
        }
    }
}

test "a64 jit vec: umaxv/uminv/smaxv/sminv any_true/all_true fast-path structural bytecode" {
    if (!jc.enabled) return error.SkipZigTest;
    const t = std.testing;
    const mach = @import("../machine.zig");
    var m = try mach.Machine.init(t.allocator);
    defer m.deinit();
    const buf = &m.cpu.priv.jit.buf;
    const block = std.mem.zeroes(kwemu.Block);

    const saved_simd = jc.simd_ok;
    const saved_fma = jc.fma_ok;
    defer {
        jc.simd_ok = saved_simd;
        jc.fma_ok = saved_fma;
    }
    jc.simd_ok = true;

    const mkGen = struct {
        fn f(raw: u32) ops.Op {
            return .{
                .h = .generic,
                .d = @truncate(raw),
                .e = @truncate(raw >> 8),
                .f = @truncate(raw >> 16),
                .g = @truncate(raw >> 24),
            };
        }
    }.f;
    const hasSub = struct {
        fn f(hay: []const u8, needle: []const u8) bool {
            return std.mem.indexOf(u8, hay, needle) != null;
        }
    }.f;
    const countSub = struct {
        fn f(hay: []const u8, needle: []const u8) usize {
            var cnt: usize = 0;
            var pos: usize = 0;
            while (std.mem.indexOfPos(u8, hay, pos, needle)) |idx| {
                cnt += 1;
                pos = idx + needle.len;
            }
            return cnt;
        }
    }.f;

    const cmeq_16b: u32 = 0x6e21_8c00; // cmeq v0.16b, v0.16b, v1.16b
    const cmeq_8b: u32 = 0x2e21_8c00; // cmeq v0.8b, v0.8b, v1.8b
    const cmeq_8h: u32 = 0x6e61_8c00; // cmeq v0.8h, v0.8h, v1.8h
    const cmeq_4h: u32 = 0x2e61_8c00; // cmeq v0.4h, v0.4h, v1.4h
    const cmeq_4s: u32 = 0x6ea1_8c00; // cmeq v0.4s, v0.4s, v1.4s
    const cmeq_v3_16b: u32 = 0x6e22_8c63; // cmeq v3.16b, v3.16b, v2.16b
    const orr_v0_v3: u32 = 0x4ea3_1c00; // orr v0.16b, v0.16b, v3.16b
    const not_v0: u32 = 0x6e20_5800; // not v0.16b, v0.16b

    const umaxv_16b: u32 = 0x6e30_a800; // umaxv b0, v0.16b
    const umaxv_8b: u32 = 0x2e30_a800; // umaxv b0, v0.8b
    const umaxv_8h: u32 = 0x6e70_a800; // umaxv h0, v0.8h
    const umaxv_4h: u32 = 0x2e70_a800; // umaxv h0, v0.4h
    const umaxv_4s: u32 = 0x6eb0_a800; // umaxv s0, v0.4s
    const uminv_16b: u32 = 0x6e31_a800; // uminv b0, v0.16b
    const uminv_8b: u32 = 0x2e31_a800; // uminv b0, v0.8b
    const uminv_8h: u32 = 0x6e71_a800; // uminv h0, v0.8h
    const uminv_4h: u32 = 0x2e71_a800; // uminv h0, v0.4h
    const uminv_4s: u32 = 0x6eb1_a800; // uminv s0, v0.4s
    const sminv_16b: u32 = 0x4e31_a800; // sminv b0, v0.16b
    const smaxv_16b: u32 = 0x4e30_a800; // smaxv b0, v0.16b

    const v_umaxv_16b = decode(umaxv_16b).?;
    const v_uminv_16b = decode(uminv_16b).?;

    // Baseline non-mask umaxv.16b MUST emit 4 i8x16.shuffle ops and NO v128.any_true.
    var baseline_bytes: usize = 0;
    {
        var e: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
        emit(&e, v_umaxv_16b, .{ .k = 0, .pc = 0, .b = &block, .self_loop = false });
        baseline_bytes = e.pos;
        try t.expectEqual(@as(usize, 4), countSub(buf[0..e.pos], &.{ 0xfd, 0x0d }));
        try t.expect(!hasSub(buf[0..e.pos], &.{ 0xfd, 0x53 }));
    }

    // Fast-path works regardless of Relaxed-SIMD (`fma_ok` true or false).
    for ([_]bool{ false, true }) |fma| {
        jc.fma_ok = fma;

        // 1. cmeq.16b + umaxv.16b -> v128.any_true (0xfd, 0x53), ZERO i8x16.shuffle!
        {
            const seq = [_]ops.Op{ mkGen(cmeq_16b), mkGen(umaxv_16b) };
            var e: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e.x.member = &seq;
            emit(&e, v_umaxv_16b, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e.pos], &.{ 0xfd, 0x53 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e.pos], &.{ 0xfd, 0x0d }));
            try t.expect(e.pos * 4 < baseline_bytes); // >4x bytecode reduction!
        }

        // 2. cmeq.16b + uminv.16b -> i8x16.all_true (0xfd, 0x63), ZERO i8x16.shuffle!
        {
            const seq = [_]ops.Op{ mkGen(cmeq_16b), mkGen(uminv_16b) };
            var e: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e.x.member = &seq;
            emit(&e, v_uminv_16b, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e.pos], &.{ 0xfd, 0x63 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e.pos], &.{ 0xfd, 0x0d }));
        }

        // 3. cmeq.8h + umaxv/uminv.8h -> v128.any_true / i16x8.all_true (0xfd, 0x83, 0x01), ZERO shuffles!
        {
            const seq_max = [_]ops.Op{ mkGen(cmeq_8h), mkGen(umaxv_8h) };
            var em: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            em.x.member = &seq_max;
            emit(&em, decode(umaxv_8h).?, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..em.pos], &.{ 0xfd, 0x53 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..em.pos], &.{ 0xfd, 0x0d }));

            const seq = [_]ops.Op{ mkGen(cmeq_8h), mkGen(uminv_8h) };
            var e: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e.x.member = &seq;
            emit(&e, decode(uminv_8h).?, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e.pos], &.{ 0xfd, 0x83, 0x01 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e.pos], &.{ 0xfd, 0x0d }));
        }

        // 4. cmeq.4s + uminv.4s -> i32x4.all_true (0xfd, 0xa3, 0x01), ZERO i8x16.shuffle!
        {
            const seq = [_]ops.Op{ mkGen(cmeq_4s), mkGen(uminv_4s) };
            var e: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e.x.member = &seq;
            emit(&e, decode(uminv_4s).?, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e.pos], &.{ 0xfd, 0xa3, 0x01 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e.pos], &.{ 0xfd, 0x0d }));
        }

        // 5. Q=0 forms: cmeq.8b + umaxv/uminv.8b and cmeq.4h + umaxv/uminv.4h, ZERO shuffles!
        {
            const seq_8b = [_]ops.Op{ mkGen(cmeq_8b), mkGen(umaxv_8b) };
            var e1: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e1.x.member = &seq_8b;
            emit(&e1, decode(umaxv_8b).?, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e1.pos], &.{ 0x42, 0x00, 0xfd, 0x1e, 0x01 }));
            try t.expect(hasSub(buf[0..e1.pos], &.{ 0xfd, 0x53 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e1.pos], &.{ 0xfd, 0x0d }));

            const seq_8b_min = [_]ops.Op{ mkGen(cmeq_8b), mkGen(uminv_8b) };
            var e1m: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e1m.x.member = &seq_8b_min;
            emit(&e1m, decode(uminv_8b).?, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e1m.pos], &.{ 0x42, 0x7f, 0xfd, 0x1e, 0x01 }));
            try t.expect(hasSub(buf[0..e1m.pos], &.{ 0xfd, 0x63 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e1m.pos], &.{ 0xfd, 0x0d }));

            const seq_4h_max = [_]ops.Op{ mkGen(cmeq_4h), mkGen(umaxv_4h) };
            var e2m: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e2m.x.member = &seq_4h_max;
            emit(&e2m, decode(umaxv_4h).?, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e2m.pos], &.{ 0x42, 0x00, 0xfd, 0x1e, 0x01 }));
            try t.expect(hasSub(buf[0..e2m.pos], &.{ 0xfd, 0x53 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e2m.pos], &.{ 0xfd, 0x0d }));

            const seq_4h = [_]ops.Op{ mkGen(cmeq_4h), mkGen(uminv_4h) };
            var e2: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e2.x.member = &seq_4h;
            emit(&e2, decode(uminv_4h).?, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e2.pos], &.{ 0x42, 0x7f, 0xfd, 0x1e, 0x01 }));
            try t.expect(hasSub(buf[0..e2.pos], &.{ 0xfd, 0x83, 0x01 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e2.pos], &.{ 0xfd, 0x0d }));
        }

        // 6. Bitwise chain: cmeq + cmeq + orr + not + umaxv/sminv/smaxv -> fast-path!
        {
            const seq = [_]ops.Op{ mkGen(cmeq_16b), mkGen(cmeq_v3_16b), mkGen(orr_v0_v3), mkGen(not_v0), mkGen(umaxv_16b) };
            var e: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e.x.member = &seq;
            emit(&e, v_umaxv_16b, .{ .k = 4, .pc = 16, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e.pos], &.{ 0xfd, 0x53 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e.pos], &.{ 0xfd, 0x0d }));

            var e_smin: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e_smin.x.member = &seq;
            emit(&e_smin, decode(sminv_16b).?, .{ .k = 4, .pc = 16, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e_smin.pos], &.{ 0xfd, 0x53 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e_smin.pos], &.{ 0xfd, 0x0d }));

            var e_smax: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e_smax.x.member = &seq;
            emit(&e_smax, decode(smaxv_16b).?, .{ .k = 4, .pc = 16, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e_smax.pos], &.{ 0xfd, 0x63 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e_smax.pos], &.{ 0xfd, 0x0d }));
        }

        // 7. Narrowing vs widening lane-size safety:
        //    cmeq.4s -> umaxv.16b is SAFE (every 32b mask lane is uniform across 8b sub-lanes).
        //    cmeq.16b -> umaxv.4s is UNSAFE (0x0000_00ff != 0xffff_ffff) -> MUST fall back!
        {
            const seq_ok = [_]ops.Op{ mkGen(cmeq_4s), mkGen(umaxv_16b) };
            var e_ok: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e_ok.x.member = &seq_ok;
            emit(&e_ok, v_umaxv_16b, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e_ok.pos], &.{ 0xfd, 0x53 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e_ok.pos], &.{ 0xfd, 0x0d }));

            const seq_bad = [_]ops.Op{ mkGen(cmeq_16b), mkGen(umaxv_4s) };
            var e_bad: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e_bad.x.member = &seq_bad;
            emit(&e_bad, decode(umaxv_4s).?, .{ .k = 1, .pc = 4, .b = &block, .self_loop = false });
            try t.expect(!hasSub(buf[0..e_bad.pos], &.{ 0xfd, 0x53 }));
            try t.expect(countSub(buf[0..e_bad.pos], &.{ 0xfd, 0x0d }) > 0);
        }

        // 8. Case C: non-mask umaxv/uminv feeding zero-test only (cmeq #0 or fmov+cbz_x+kill),
        //    and negative test: fmov+cbnz_x MUST fall back to preserve exact non-zero value!
        {
            const cmeq0_16b: u32 = 0x4e20_9800; // cmeq v0.16b, v0.16b, #0
            const seq_c2 = [_]ops.Op{ mkGen(umaxv_16b), mkGen(cmeq0_16b) };
            var e_c2: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e_c2.x.member = &seq_c2;
            emit(&e_c2, v_umaxv_16b, .{ .k = 0, .pc = 0, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e_c2.pos], &.{ 0xfd, 0x53 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e_c2.pos], &.{ 0xfd, 0x0d }));

            const fmov_w0_s0: u32 = 0x1e26_0000;
            const movi_v0_0: u32 = 0x4f00_0400;
            const cbz_x_w0: ops.Op = .{ .h = .cbz_x, .a = 0, .d = 0, .e = 32 };
            const cbnz_x_w0: ops.Op = .{ .h = .cbz_x, .a = 0, .d = 1, .e = 32 };
            const mov_w0_k: ops.Op = .{ .h = .movi, .a = 0, .imm = 42 };

            const seq_c1 = [_]ops.Op{ mkGen(umaxv_16b), mkGen(fmov_w0_s0), cbz_x_w0, mkGen(movi_v0_0), mov_w0_k };
            var e_c1: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e_c1.x.member = &seq_c1;
            emit(&e_c1, v_umaxv_16b, .{ .k = 0, .pc = 0, .b = &block, .self_loop = false });
            try t.expect(hasSub(buf[0..e_c1.pos], &.{ 0xfd, 0x53 }));
            try t.expectEqual(@as(usize, 0), countSub(buf[0..e_c1.pos], &.{ 0xfd, 0x0d }));

            const seq_cbnz = [_]ops.Op{ mkGen(umaxv_16b), mkGen(fmov_w0_s0), cbnz_x_w0, mkGen(movi_v0_0), mov_w0_k };
            var e_neg: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
            e_neg.x.member = &seq_cbnz;
            emit(&e_neg, v_umaxv_16b, .{ .k = 0, .pc = 0, .b = &block, .self_loop = false });
            try t.expect(!hasSub(buf[0..e_neg.pos], &.{ 0xfd, 0x53 }));
            try t.expectEqual(@as(usize, 4), countSub(buf[0..e_neg.pos], &.{ 0xfd, 0x0d }));
        }
    }
}

test "a64 jit vec: umaxv/uminv/smaxv/sminv differential parity (compare masks, bitwise chains, Q=0, fallback, zero-test)" {
    const t = std.testing;
    const mach = @import("../machine.zig");
    var m_jit = try mach.Machine.init(t.allocator);
    defer m_jit.deinit();
    var m_ref = try mach.Machine.init(t.allocator);
    defer m_ref.deinit();
    if (jc.enabled) m_ref.cpu.priv.jit.threshold = jc.never;

    const saved_simd = jc.simd_ok;
    defer jc.simd_ok = saved_simd;
    jc.simd_ok = true;

    // 1. Compare producers + bitwise mask chains + all 5 shapes (16b, 8b, 8h, 4h, 4s)
    //    for umaxv, uminv, sminv, smaxv, plus lane-size mismatch fallback & arbitrary fallback.
    const prog = [_]u32{
        // cmeq.16b -> umaxv/uminv/sminv/smaxv (.16b & .8b with potentially non-zero hi64!)
        0x6e22_8c20, // cmeq v0.16b, v1.16b, v2.16b
        0x6e30_a804, // umaxv b4, v0.16b
        0x6e31_a805, // uminv b5, v0.16b
        0x4e31_a806, // sminv b6, v0.16b
        0x4e30_a807, // smaxv b7, v0.16b
        0x2e30_a808, // umaxv b8, v0.8b (hi64 of v0 may be non-zero!)
        0x2e31_a809, // uminv b9, v0.8b (hi64 of v0 may be zero while lo64 all-1s!)
        // Widening mismatch: cmeq.16b -> umaxv.4s / uminv.4s (MUST fall back!)
        0x6eb0_a80a, // umaxv s10, v0.4s
        0x6eb1_a80b, // uminv s11, v0.4s
        // cmgt.8h -> umaxv/uminv (.8h & .4h)
        0x4e62_342c, // cmgt v12.8h, v1.8h, v2.8h
        0x6e70_a98d, // umaxv h13, v12.8h
        0x6e71_a98e, // uminv h14, v12.8h
        0x2e70_a98f, // umaxv h15, v12.4h
        0x2e71_a990, // uminv h16, v12.4h
        // cmhs.4s -> umaxv/uminv (.4s & narrowing .16b)
        0x6ea2_3c31, // cmhs v17.4s, v1.4s, v2.4s
        0x6eb0_aa32, // umaxv s18, v17.4s
        0x6eb1_aa33, // uminv s19, v17.4s
        0x6e30_aa34, // umaxv b20, v17.16b (narrowing mask -> fast-path!)
        // cmtst.16b + bitwise orr/and/bic/not + umaxp -> umaxv/uminv
        0x4e22_8c35, // cmtst v21.16b, v1.16b, v2.16b
        0x4ea0_1eb5, // orr v21.16b, v21.16b, v0.16b
        0x6e20_5ab6, // not v22.16b, v21.16b
        0x4e75_1ec0, // bic v0.16b, v22.16b, v21.16b
        0x6e35_a6d7, // umaxp v23.16b, v22.16b, v21.16b
        0x6e30_aaf8, // umaxv b24, v23.16b
        0x6e31_aaf9, // uminv b25, v23.16b
        // Non-mask arbitrary inputs v1 -> umaxv/uminv/smaxv/sminv (MUST produce exact values!)
        0x6e30_a83a, // umaxv b26, v1.16b
        0x6e31_a83b, // uminv b27, v1.16b
        0x4e30_a83c, // smaxv b28, v1.16b
        0x4e31_a83d, // sminv b29, v1.16b
        // Case C2: non-mask umaxv + cmeq #0
        0x6e30_a83e, // umaxv b30, v1.16b
        0x4e20_9bde, // cmeq v30.16b, v30.16b, #0
        // FP compare mask: fcmeq.4s -> umaxv.4s / uminv.4s
        0x4e22_e43f, // fcmeq v31.4s, v1.4s, v2.4s
        0x6eb0_abff, // umaxv s31, v31.4s
        mach.svc0,
    };

    const cases = [_][2]u128{
        // All equal (all-1s mask)
        .{ 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10, 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10 },
        // None equal (all-0s mask)
        .{ 0x0001_0203_0405_0607_0809_0a0b_0c0d_0e0f, 0xfffe_fdfc_fbfa_f9f8_f7f6_f5f4_f3f2_f1f0 },
        // Single byte match at lane 0 only
        .{ 0x0001_0203_0405_0607_0809_0a0b_0c0d_0e42, 0xfffe_fdfc_fbfa_f9f8_f7f6_f5f4_f3f2_f142 },
        // Single byte match at lane 15 only (lo64 = all 0, hi64 has hit -> tests Q=0 8b!)
        .{ 0x4201_0203_0405_0607_0809_0a0b_0c0d_0e0f, 0x42fe_fdfc_fbfa_f9f8_f7f6_f5f4_f3f2_f1f0 },
        // lo64 all-equal, hi64 all-unequal (tests Q=0 uminv.8b / uminv.4h!)
        .{ 0x1111_2222_3333_4444_aaaa_bbbb_cccc_dddd, 0x5555_6666_7777_8888_aaaa_bbbb_cccc_dddd },
        // Edge values 0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff
        .{ 0x0001_7f80_feff_0001_7f80_feff_0100_807f, 0x0000_7f80_0000_0001_0000_feff_0000_807f },
        // All zeros (arbitrary non-mask Case C2 zero path!)
        .{ 0, 0 },
        // Single 0x01 byte in high half (arbitrary non-mask Case C2 non-zero path!)
        .{ @as(u128, 1) << 120, 0 },
        // Single 0x80 byte (signed min vs unsigned max!)
        .{ @as(u128, 0x80) << 24, 0 },
    };

    for (cases) |tc| {
        m_jit.code(kt.code_va, &prog);
        m_ref.code(kt.code_va, &prog);
        for ([_]*mach.Machine{ &m_jit, &m_ref }) |mc| {
            mc.regs.pc = kt.code_va;
            mc.regs.fpcr = 0;
            mc.regs.fpsr = 0;
            mc.regs.v[1] = tc[0];
            mc.regs.v[2] = tc[1];
            // Pre-fill destinations with dirty non-zero values to verify upper-bit zeroing!
            for (0..32) |r| {
                if (r != 1 and r != 2) mc.regs.v[r] = 0xdead_beef_cafe_babe_a5a5_5a5a_f0f0_0f0f;
            }
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_jit.run(100));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_ref.run(100));
        for (0..32) |r| try t.expectEqual(m_ref.regs.v[r], m_jit.regs.v[r]);
        try t.expectEqual(m_ref.regs.fpsr, m_jit.regs.fpsr);
    }

    // 2. Case C1 differential test (non-mask umaxv + fmov w0, s0 + cbz w0, +16 + kill v0 & w0)
    //    verifying BOTH taken (zero) and fallthrough (non-zero) paths!
    const prog_c1 = [_]u32{
        0x6e30_a820, // umaxv b0, v1.16b
        0x1e26_0000, // fmov w0, s0
        0x3400_0080, // cbz w0, +16 (to svc #0 at offset +16)
        0x4f00_0400, // movi v0.16b, #0 (kills v0)
        0x5280_0840, // movz w0, #0x42 (kills w0)
        0x9100_0421, // add x1, x1, #1
        mach.svc0, // target of cbz
    };
    for ([_]u128{ 0, 1, 0x80, @as(u128, 0x7f) << 120, 0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff }) |v1| {
        m_jit.code(kt.code_va, &prog_c1);
        m_ref.code(kt.code_va, &prog_c1);
        for ([_]*mach.Machine{ &m_jit, &m_ref }) |mc| {
            mc.regs.pc = kt.code_va;
            mc.regs.x[0] = 0x1234_5678;
            mc.regs.x[1] = 10;
            mc.regs.v[0] = 0xdead_beef_cafe_babe_1122_3344_5566_7788;
            mc.regs.v[1] = v1;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_jit.run(100));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_ref.run(100));
        try t.expectEqual(m_ref.regs.x[0], m_jit.regs.x[0]);
        try t.expectEqual(m_ref.regs.x[1], m_jit.regs.x[1]);
        try t.expectEqual(m_ref.regs.v[0], m_jit.regs.v[0]);
        try t.expectEqual(m_ref.regs.v[1], m_jit.regs.v[1]);
    }

    // 3. Real NEON memchr loop pattern (cmeq + umaxv + fmov + cbz loop) verifying exact
    //    execution across hot JIT compilation (threshold reached)!
    const prog_loop = [_]u32{
        0x6e22_8c20, // cmeq v0.16b, v1.16b, v2.16b
        0x6e30_a800, // umaxv b0, v0.16b
        0x1e26_0000, // fmov w0, s0
        0xf100_0463, // subs x3, x3, #1
        0x54ff_ff81, // b.ne -16 (loop back to cmeq)
        mach.svc0,
    };
    for ([_]u128{
        0x0000_0000_0000_0000_0000_0000_0000_0000,
        0x0000_0000_0000_0000_0000_0000_0000_005a,
        0x5a00_0000_0000_0000_0000_0000_0000_0000,
    }) |v1| {
        m_jit.code(kt.code_va, &prog_loop);
        m_ref.code(kt.code_va, &prog_loop);
        for ([_]*mach.Machine{ &m_jit, &m_ref }) |mc| {
            mc.regs.pc = kt.code_va;
            mc.regs.x[0] = 0xbeef;
            mc.regs.x[3] = 200; // exceed JIT compile threshold
            mc.regs.v[0] = 0xaaaa_bbbb_cccc_dddd_1111_2222_3333_4444;
            mc.regs.v[1] = v1;
            mc.regs.v[2] = 0x5a5a_5a5a_5a5a_5a5a_5a5a_5a5a_5a5a_5a5a;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_jit.run(5000));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_ref.run(5000));
        try t.expectEqual(m_ref.regs.x[0], m_jit.regs.x[0]);
        try t.expectEqual(m_ref.regs.v[0], m_jit.regs.v[0]);
    }
}
