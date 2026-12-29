// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa
//! A64 JIT: the `generic` ops that compiled code runs inline instead of
//! calling the interpreter (emit.zig, `generic`). The tier keeps them
//! `generic` (the reference interpreter runs them there); these are the
//! frequent ones on the image, measured 2026-11-18 with a stats kernel:
//! musl's soft long double in printf (busybox `seq`: FMOV between general
//! and FP registers, MRS FPCR, MOVI, ORR (vector) as MOV, FCMPE) and its
//! memset (DUP, MOVI, MVNI, MRS DCZID_EL0), and UMOV/INS of 64-bit lanes;
//! and V8's scalar FP (SCVTF, FCVTZS, FADD, FMUL, FSQRT, ...), with a fast
//! path and the interpreter on the rest (see "scalar FP" below).
//!
//!   decode(raw) ?Fast   the word's fast form, only for encodings the
//!                       reference accepts with exactly that meaning
//!   usage(f) Use        what it reads and writes
//!   emit(e, f, at)      its code; FCMP hands back on a NaN operand or
//!                       FPCR.FZ (flags or flushing to compute), the FP
//!                       arithmetic calls the interpreter off its fast path
//!
//! Each is checked against the reference by emit.zig's generic kind test.

const std = @import("std");
const c = @import("../common.zig");
const ops = @import("../ops.zig");
const jc = @import("../../emu/jitcore.zig");
const simd_move = @import("../simd_move.zig");
const branch = @import("../branch.zig");
const jit = @import("emit.zig");
const cm = @import("common.zig");
const alu = @import("alu.zig");
const fa = @import("../fparith.zig");
const opexec = @import("../opexec.zig");
const Use = jit.Use;
const Emit = jit.Emit;
const At = jit.At;
const W = jc.W;

pub const Kind = enum(u8) {
    /// Xd = (Vn's 64-bit half h) & mask (FMOV Wd/Xd from Sn/Dn/Vn.D[1], UMOV)
    to_x,
    /// Vd: lo = Xn & mask, hi = 0 (FMOV Sd, Wn and Dd, Xn)
    from_x,
    /// Vd's half h = Xn (FMOV Vd.D[1], Xn; INS Vd.D[i], Xn)
    ins64,
    /// Vd = the constant k in lo and, if q, in hi (MOVI, MVNI)
    movi,
    /// Vd = n op m per half (AND, BIC, ORR, ORN, EOR; vector)
    logic,
    /// Vd = (Xn & mask) * pattern in lo and, if q, in hi (DUP general)
    dup,
    /// Xt = regs.fpcr / regs.fpsr (MRS)
    mrs_fp,
    /// Xt = NZCV (MRS)
    mrs_nzcv,
    /// Xt = the constant k (MRS DCZID_EL0, CTR_EL0, CNTFRQ_EL0)
    mrs_k,
    /// NZCV = compare of Sn/Dn with Sm/Dm or +0 (FCMP, FCMPE)
    fcmp,
    /// FCCMP/FCCMPE: compare when condition k holds, otherwise install NZCV from d.
    fccmp,
    /// Sd/Dd = Sn/Dn op Sm/Dm (FMUL, FDIV, FADD, FSUB: op 0..3; h: double;
    /// FNMUL: op 0 with `neg`)
    farith,
    /// Sd/Dd = sqrt(Sn/Dn) (FSQRT)
    fsqrt,
    /// Sd/Dd = Sn/Dn with its sign kept, cleared or flipped (FMOV, FABS,
    /// FNEG (register): op 0..2)
    fmov1,
    /// Sd/Dd = the constant k (FMOV (immediate))
    fimm,
    /// Sd/Dd = the condition k holds ? Sn/Dn : Sm/Dm (FCSEL)
    fcsel,
    /// Sd/Dd = min/max/minnm/maxnm of Sn/Dn and Sm/Dm (FMAX, FMIN, FMAXNM, FMINNM: op 0..3; h: double)
    fminmax,
    /// Sd/Dd = ±Sa/Da ± Sn/Dn * Sm/Dm (FMADD, FMSUB, FNMADD, FNMSUB: op = (o1<<1)|o0; h: double)
    fmadd,
    /// Sd/Dd = Wn/Xn (SCVTF, UCVTF (integer): op 1 unsigned; q: Xn); with
    /// `vr` the integer is Sn/Dn (the scalar AdvSIMD form, q = h); with
    /// `fbits` the fixed-point form (Wn/Xn / 2^fbits)
    cvtf,
    /// Wd/Xd = Sn/Dn rounded towards zero (FCVTZS, FCVTZU (integer): op 1
    /// unsigned; q: Xd); with `vr` the result goes to Sd/Dd (the scalar
    /// AdvSIMD form, q = h); with `fbits` the fixed-point form (Sn/Dn *
    /// 2^fbits)
    cvtz,
    /// Wd/Xd = Sn/Dn rounded to nearest with ties away (FCVTAS, FCVTAU:
    /// op 1 unsigned; q: Xd)
    cvta,
    /// Wd = Dn truncated modulo 2^32, NZCV = 0Z00 (FJCVTZS; JSCVT only)
    fjcvtzs,
    /// Dd = Sn (h 0) or Sd = Dn (h 1) (FCVT)
    fcvt,
    /// Sd = Hn (h 0) or Dd = Hn (h 1) (FCVT from half)
    fcvth,
    /// Sd/Dd = Sn/Dn rounded to an integral value (FRINTN, FRINTP, FRINTM,
    /// FRINTZ, FRINTA, FRINTX, FRINTI: `rnd` = opcode<2:0>, 0 N, 1 P, 2 M,
    /// 3 Z, 4 A, 6 X, 7 I; X and I round as FPCR.RMode says, X raises IXC)
    frint,
    /// Wd/Xd = Sn/Dn rounded as `rnd` says (FCVTNS/NU, FCVTPS/PU,
    /// FCVTMS/MU: rmode 0 N, 1 P, 2 M; op 1 unsigned; q: Xd)
    cvtr,
    /// SVC (any immediate; it ends its block): leave with pc past it and
    /// jc.code_syscall, `run` raises KW_EV_SYSCALL
    svc,
};

pub const Fast = struct {
    kind: Kind,
    /// Register numbers (V or X by kind; 31 is XZR for X).
    d: u8 = 0,
    n: u8 = 0,
    m: u8 = 0,
    a: u8 = 0,
    /// to_x: which half (0 lo, 1 hi) and the shift in it; ins64: the half;
    /// mrs_fp: 0 FPCR, 1 FPSR; fcmp: 1 = double.
    h: u8 = 0,
    shift: u8 = 0,
    q: bool = false,
    /// fcmp: compare with +0.0
    zero: bool = false,
    /// cvtf, cvtz: the integer side is a V register (the scalar AdvSIMD form)
    vr: bool = false,
    /// logic: 0 AND, 1 BIC, 2 ORR, 3 ORN, 4 EOR
    op: u8 = 0,
    mask: u64 = 0,
    k: u64 = 0,
    /// The raw word (the FP kinds call the interpreter with it on their
    /// slow path).
    raw: u32 = 0,
    /// frint: opcode<2:0>; cvtr: rmode.
    rnd: u8 = 0,
    /// cvtf, cvtz: the fraction bits of the fixed-point forms (0: integer).
    fbits: u8 = 0,
    /// farith: the product negated (FNMUL, op 0).
    neg: bool = false,
};

fn bits(x: u32, comptime hi: u5, comptime lo: u5) u32 {
    return c.bits(x, hi, lo);
}

pub fn decode(raw: u32) ?Fast {
    const d: u8 = @intCast(raw & 31);
    const n: u8 = @intCast((raw >> 5) & 31);
    const m: u8 = @intCast((raw >> 16) & 31);
    // SVC #imm16 (branch.exception; Linux ignores the immediate)
    if (raw & 0xffe0_001f == 0xd400_0001) return .{ .kind = .svc };
    // FMOV (general): sf 0 0 11110 ftype 1 rmode opcode 000000 Rn Rd
    switch (raw & 0xffff_fc00) {
        0x1e7e_0000 => return .{ .kind = .fjcvtzs, .d = d, .n = n, .h = 1, .raw = raw },
        0x1e26_0000 => return .{ .kind = .to_x, .d = d, .n = n, .mask = 0xffff_ffff }, // fmov wd, sn
        0x9e66_0000 => return .{ .kind = .to_x, .d = d, .n = n, .mask = ~@as(u64, 0) }, // fmov xd, dn
        0x9eae_0000 => return .{ .kind = .to_x, .d = d, .n = n, .h = 1, .mask = ~@as(u64, 0) }, // fmov xd, vn.d[1]
        0x1e27_0000 => return .{ .kind = .from_x, .d = d, .n = n, .mask = 0xffff_ffff }, // fmov sd, wn
        0x9e67_0000 => return .{ .kind = .from_x, .d = d, .n = n, .mask = ~@as(u64, 0) }, // fmov dd, xn
        0x9eaf_0000 => return .{ .kind = .ins64, .d = d, .n = n, .h = 1 }, // fmov vd.d[1], xn
        else => {},
    }
    // MRS Xt, <reg> (L = 1, op0 = 3, op1 = 3 or 0)
    switch (raw & 0xffff_ffe0) {
        0xd53b_4400 => return .{ .kind = .mrs_fp, .d = d, .h = 0 }, // FPCR
        0xd53b_4420 => return .{ .kind = .mrs_fp, .d = d, .h = 1 }, // FPSR
        0xd53b_4200 => return .{ .kind = .mrs_nzcv, .d = d },
        0xd53b_00e0 => return .{ .kind = .mrs_k, .d = d, .k = branch.dczid }, // DCZID_EL0
        0xd53b_0020 => return .{ .kind = .mrs_k, .d = d, .k = branch.ctr }, // CTR_EL0
        0xd53b_e000 => return .{ .kind = .mrs_k, .d = d, .k = branch.cntfrq }, // CNTFRQ_EL0
        0xd53b_d060 => return .{ .kind = .mrs_k, .d = d, .k = 0 }, // TPIDRRO_EL0
        0xd538_0000 => return .{ .kind = .mrs_k, .d = d, .k = branch.midr }, // MIDR_EL1
        0xd538_00a0 => return .{ .kind = .mrs_k, .d = d, .k = branch.mpidr }, // MPIDR_EL1
        0xd538_00c0 => return .{ .kind = .mrs_k, .d = d, .k = 0 }, // REVIDR_EL1
        else => {},
    }
    // AdvSIMD modified immediate: MOVI, MVNI (not ORR/BIC, not FMOV half)
    if (raw & 0x9ff8_0c00 == 0x0f00_0400) {
        const q = raw & (1 << 30) != 0;
        const op = raw & (1 << 29) != 0;
        const cmode: u4 = @intCast(bits(raw, 15, 12));
        if (cmode & 1 == 1 and cmode < 12) return null; // ORR, BIC: read Vd
        const imm8: u8 = @intCast((bits(raw, 18, 16) << 5) | bits(raw, 9, 5));
        const imm = simd_move.expandImm(op, cmode, imm8, q) orelse return null;
        return .{ .kind = .movi, .d = d, .q = q, .k = if (op and cmode < 14) ~imm else imm };
    }
    // AdvSIMD three same, logical: AND, BIC, ORR, ORN, EOR (not BSL/BIT/BIF)
    if (raw & 0x9f20_fc00 == 0x0e20_1c00) {
        const op = (bits(raw, 29, 29) << 2) | bits(raw, 23, 22);
        if (op > 4) return null;
        return .{ .kind = .logic, .d = d, .n = n, .m = m, .q = raw & (1 << 30) != 0, .op = @intCast(op) };
    }
    // AdvSIMD copy: DUP (general), INS (general), UMOV
    if (raw & 0xbfe0_8400 == 0x0e00_0400) {
        const q = raw & (1 << 30) != 0;
        const imm5 = bits(raw, 20, 16);
        if (imm5 & 15 == 0) return null;
        const size: u6 = @intCast(@ctz(imm5));
        const index = imm5 >> @intCast(size + 1);
        const esize: u7 = @as(u7, 8) << @intCast(size);
        const mask: u64 = if (esize == 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(esize)) - 1;
        const bit = index * esize; // 0..127
        switch (bits(raw, 14, 11)) {
            0b0001 => { // DUP (general)
                if (size == 3 and !q) return null;
                return .{ .kind = .dup, .d = d, .n = n, .q = q, .mask = mask, .k = c.replicate(1, esize) };
            },
            0b0011 => { // INS (general): only whole 64-bit lanes
                if (!q or size != 3) return null;
                return .{ .kind = .ins64, .d = d, .n = n, .h = @intCast(bit >> 6) };
            },
            0b0111 => { // UMOV
                if ((q and size != 3) or (!q and size == 3)) return null;
                return .{ .kind = .to_x, .d = d, .n = n, .h = @intCast(bit >> 6), .shift = @intCast(bit & 63), .mask = mask };
            },
            else => return null,
        }
    }
    // SCVTF/UCVTF (scalar, integer) and FCVTZS/FCVTZU (scalar, integer):
    // 01 U 11110 0 sz 10000 11101 10 / 01 U 11110 1 sz 10000 11011 10, the
    // integer as wide as the float, in Vn / Vd.
    {
        const u: u8 = @intCast(bits(raw, 29, 29));
        const sz: u8 = @intCast(bits(raw, 22, 22));
        switch (raw & 0xdfbf_fc00) {
            0x5e21_d800 => return .{ .kind = .cvtf, .d = d, .n = n, .h = sz, .q = sz == 1, .op = u, .vr = true, .raw = raw },
            0x5ea1_b800 => return .{ .kind = .cvtz, .d = d, .n = n, .h = sz, .q = sz == 1, .op = u, .vr = true, .raw = raw },
            else => {},
        }
    }
    // FCMP, FCMPE (single, double; register or #0.0; bit 4 = E/signal)
    if (raw & 0xffa0_fc07 == 0x1e20_2000) {
        return .{ .kind = .fcmp, .n = n, .m = m, .h = @intCast(bits(raw, 22, 22)), .zero = raw & 8 != 0, .op = @intCast(bits(raw, 4, 4)) };
    }
    return decodeFp(raw, d, n, m);
}

/// Scalar FP data processing and conversions (fp.zig's encodings, single
/// and double only).
fn decodeFp(raw: u32, d: u8, n: u8, m: u8) ?Fast {
    const h: u8 = @intCast(bits(raw, 22, 22));
    // Data-processing (3 source): M = 0, S = 0, bits 28..24 = 11111, ftype 00/01.
    if (raw & 0xff80_0000 == 0x1f00_0000) {
        return .{
            .kind = .fmadd,
            .d = d,
            .n = n,
            .m = m,
            .a = @intCast(bits(raw, 14, 10)),
            .h = h,
            .op = @intCast((bits(raw, 21, 21) << 1) | bits(raw, 15, 15)),
            .raw = raw,
        };
    }
    // Conversion (fixed point): sf 0 0 11110 ftype 0 rmode opcode scale Rn
    // Rd, fbits = 64 - scale (a W form needs scale >= 32).
    if (raw & 0x7fa0_0000 == 0x1e00_0000) {
        const scale = bits(raw, 15, 10);
        if (raw >> 31 == 0 and scale < 32) return null;
        const fb: u8 = @intCast(64 - scale);
        const q = raw >> 31 != 0;
        return switch (bits(raw, 20, 16)) {
            0b00_010, 0b00_011 => .{ .kind = .cvtf, .d = d, .n = n, .h = h, .q = q, .op = @intCast(bits(raw, 16, 16)), .fbits = fb, .raw = raw },
            0b11_000, 0b11_001 => .{ .kind = .cvtz, .d = d, .n = n, .h = h, .q = q, .op = @intCast(bits(raw, 16, 16)), .fbits = fb, .raw = raw },
            else => null,
        };
    }
    // FCVT Sd, Hn / Dd, Hn: ftype 11, opcode 00010 opc<0>
    if (raw & 0xffff_7c00 == 0x1ee2_4000) return .{ .kind = .fcvth, .d = d, .n = n, .h = @intCast(bits(raw, 15, 15)), .raw = raw };
    // ftype 00 or 01 (bit 23 clear), M = S = 0, bit 21 set
    if (raw & 0x7fa0_0000 != 0x1e20_0000) return null;
    const sf = raw >> 31 != 0;
    // Conversion (integer): sf 0 0 11110 ftype 1 rmode opcode 000000 Rn Rd
    if (bits(raw, 15, 10) == 0) {
        return switch (bits(raw, 20, 16)) {
            0b00_010, 0b00_011 => .{ .kind = .cvtf, .d = d, .n = n, .h = h, .q = sf, .op = @intCast(bits(raw, 16, 16)), .raw = raw },
            0b00_100, 0b00_101 => .{ .kind = .cvta, .d = d, .n = n, .h = h, .q = sf, .op = @intCast(bits(raw, 16, 16)), .raw = raw },
            0b11_000, 0b11_001 => .{ .kind = .cvtz, .d = d, .n = n, .h = h, .q = sf, .op = @intCast(bits(raw, 16, 16)), .raw = raw },
            0b00_000, 0b00_001, 0b01_000, 0b01_001, 0b10_000, 0b10_001 => .{ .kind = .cvtr, .d = d, .n = n, .h = h, .q = sf, .op = @intCast(bits(raw, 16, 16)), .rnd = @intCast(bits(raw, 20, 19)), .raw = raw },
            else => null,
        };
    }
    if (sf) return null; // M
    if (bits(raw, 11, 10) == 0b01) return .{ .kind = .fccmp, .n = n, .m = m, .h = h, .d = d & 15, .op = @intCast(bits(raw, 4, 4)), .k = ops.condMask(@intCast(bits(raw, 15, 12))) };
    // 1 source: opcode 10000 Rn Rd
    if (bits(raw, 14, 10) == 0b10000) {
        return switch (bits(raw, 20, 15)) {
            0, 1, 2 => .{ .kind = .fmov1, .d = d, .n = n, .h = h, .op = @intCast(bits(raw, 20, 15)), .raw = raw },
            3 => .{ .kind = .fsqrt, .d = d, .n = n, .h = h, .raw = raw },
            0b000101 => if (h == 0) .{ .kind = .fcvt, .d = d, .n = n, .h = 0, .raw = raw } else null, // FCVT Dd, Sn
            0b000100 => if (h == 1) .{ .kind = .fcvt, .d = d, .n = n, .h = 1, .raw = raw } else null, // FCVT Sd, Dn
            0b001000...0b001100, 0b001110, 0b001111 => .{ .kind = .frint, .d = d, .n = n, .h = h, .rnd = @intCast(bits(raw, 17, 15)), .raw = raw }, // FRINT[NPMZAXI]
            else => null,
        };
    }
    // Immediate: imm8 100 00000 Rd
    if (bits(raw, 12, 10) == 0b100) {
        if (bits(raw, 9, 5) != 0) return null;
        const imm8: u8 = @intCast(bits(raw, 20, 13));
        return .{ .kind = .fimm, .d = d, .h = h, .k = if (h == 1) fa.expandImm(u64, imm8) else fa.expandImm(u32, imm8), .raw = raw };
    }
    if (bits(raw, 13, 10) == 0b1000) return null; // compare (above)
    return switch (bits(raw, 11, 10)) {
        // 2 source: Rm opcode 10 Rn Rd
        0b10 => blk: {
            const opc: u8 = @intCast(bits(raw, 15, 12));
            if (opc <= 3) break :blk .{ .kind = .farith, .d = d, .n = n, .m = m, .h = h, .op = opc, .raw = raw };
            if (opc <= 7) break :blk .{ .kind = .fminmax, .d = d, .n = n, .m = m, .h = h, .op = opc - 4, .raw = raw };
            if (opc == 8) break :blk .{ .kind = .farith, .d = d, .n = n, .m = m, .h = h, .op = 0, .neg = true, .raw = raw }; // FNMUL
            break :blk null;
        },
        // FCSEL: Rm cond 11 Rn Rd
        0b11 => .{ .kind = .fcsel, .d = d, .n = n, .m = m, .h = h, .k = ops.condMask(@intCast(bits(raw, 15, 12))), .raw = raw },
        else => null,
    };
}

fn xs(r: u8) u8 {
    return if (r == 31) ops.zr else r;
}
fn vlo(r: u8) u8 {
    return ops.v0_slot + 2 * r;
}

pub fn usage(f: Fast) Use {
    return switch (f.kind) {
        .to_x => cm.rd(vlo(f.n)).with(cm.wr(xs(f.d))),
        .from_x => cm.rd(xs(f.n)).with(cm.wr(vlo(f.d))),
        .ins64 => cm.rd(xs(f.n)).with(cm.rd(vlo(f.d))).with(cm.wr(vlo(f.d))),
        .movi => cm.wr(vlo(f.d)),
        .logic => cm.rd(vlo(f.n)).with(cm.rd(vlo(f.m))).with(cm.wr(vlo(f.d))),
        .dup => cm.rd(xs(f.n)).with(cm.wr(vlo(f.d))),
        .mrs_fp, .mrs_k => cm.wr(xs(f.d)),
        .mrs_nzcv => cm.wr(xs(f.d)).with(.{ .flags_read = true }),
        .fccmp => cm.rd(vlo(f.n)).with(cm.rd(vlo(f.m))).with(.{ .flags_read = true, .flags_write = true }),
        .fcmp => cm.rd(vlo(f.n)).with(if (f.zero) .{} else cm.rd(vlo(f.m))).with(.{ .flags_write = true }),
        .farith, .fminmax => cm.rd(vlo(f.n)).with(cm.rd(vlo(f.m))).with(cm.wr(vlo(f.d))),
        .fmadd => cm.rd(vlo(f.n)).with(cm.rd(vlo(f.m))).with(cm.rd(vlo(f.a))).with(cm.wr(vlo(f.d))),
        .fsqrt, .fmov1, .fcvt, .fcvth, .frint => cm.rd(vlo(f.n)).with(cm.wr(vlo(f.d))),
        .fimm => cm.wr(vlo(f.d)),
        .fcsel => cm.rd(vlo(f.n)).with(cm.rd(vlo(f.m))).with(cm.wr(vlo(f.d))).with(.{ .flags_read = true }),
        .cvtf => cm.rd(if (f.vr) vlo(f.n) else xs(f.n)).with(cm.wr(vlo(f.d))),
        .fjcvtzs => cm.rd(vlo(f.n)).with(cm.wr(xs(f.d))).with(.{ .flags_write = true }),
        .cvtz, .cvta, .cvtr => cm.rd(vlo(f.n)).with(cm.wr(if (f.vr) vlo(f.d) else xs(f.d))),
        .svc => .{},
    };
}

fn andMask(e: *Emit, m: u64) void {
    if (m == ~@as(u64, 0)) return;
    e.k64(m);
    e.op(W.i64_and);
}

/// Push FP operand r (single: its low 32 bits as f32; double: lo as f64).
fn fp(e: *Emit, r: u8, double: bool) void {
    if (e.simd) {
        if (double) cm.getF64(e, r) else cm.getF32(e, r);
        return;
    }
    cm.get(e, vlo(r));
    if (double) e.op(0xbf) else { // f64.reinterpret_i64
        e.op(W.i32_wrap);
        e.op(0xbe); // f32.reinterpret_i32
    }
}
fn fzero(e: *Emit, double: bool) void {
    if (double) e.kf(0.0) else {
        e.op(0x43); // f32.const 0
        e.ops(&.{ 0, 0, 0, 0 });
    }
}
/// Push the i32 "operand is a NaN".
fn isNan(e: *Emit, r: u8, double: bool) void {
    fp(e, r, double);
    fp(e, r, double);
    e.op(if (double) W.f64_ne else 0x5c); // f32.ne
}
/// Push the i32 "operand is a signalling NaN": a NaN whose quiet bit,
/// shifted up to bit 63, is clear (`nan`: the operand is known to be one).
fn isSnan(e: *Emit, r: u8, double: bool, nan: bool) void {
    if (!nan) isNan(e, r, double);
    cm.get(e, vlo(r));
    e.k64(if (double) 12 else 41);
    e.op(W.i64_shl);
    e.k64(0);
    e.op(W.i64_ge_s);
    if (!nan) e.op(W.i32_and);
}

/// Push the i32 "operand in native f64/f32 local `loc` is a signalling NaN".
fn isSnanLoc(e: *Emit, loc: u32, double: bool, nan: bool) void {
    if (!nan) {
        e.get(loc);
        e.get(loc);
        e.op(if (double) Fo.f64_ne else Fo.f32_ne);
    }
    e.get(loc);
    if (double) {
        e.op(Fo.i64_reinterpret);
        e.k64(12);
        e.op(W.i64_shl);
        e.k64(0);
        e.op(W.i64_ge_s);
    } else {
        e.op(Fo.i32_reinterpret);
        e.k32(9);
        e.op(W.i32_shl);
        e.k32(0);
        e.op(0x4e); // i32.ge_s
    }
    if (!nan) e.op(W.i32_and);
}

pub const fpcr_off = cm.off(ops.nzcv_slot) + 4;

const FastEmitFn = *const fn (*Emit, Fast, At) void;

fn emitSvc(e: *Emit, f: Fast, at: At) void {
    _ = f;
    e.exit(at.pc +% 4, jc.code_syscall);
    e.brExit();
}

fn emitToX(e: *Emit, f: Fast, at: At) void {
    _ = at;
    if (e.simd and !cm.isDOnly(e, f.n) and !cm.isSOnly(e, f.n)) {
        if (f.mask == 0xffff_ffff and (f.shift == 0 or f.shift == 32)) {
            cm.getV(e, f.n);
            e.vlane(cm.S.i32x4_extract_lane, @as(u8, f.h) * 2 + @as(u8, @intCast(f.shift >> 5)));
            e.op(W.i64_ext_u);
            cm.set(e, xs(f.d));
            return;
        }
        if (f.mask == 0xffff and (f.shift & 15) == 0) {
            cm.getV(e, f.n);
            e.vlane(cm.S.i16x8_extract_lane_u, @as(u8, f.h) * 4 + @as(u8, @intCast(f.shift >> 4)));
            e.op(W.i64_ext_u);
            cm.set(e, xs(f.d));
            return;
        }
        if (f.mask == 0xff and (f.shift & 7) == 0) {
            cm.getV(e, f.n);
            e.vlane(cm.S.i8x16_extract_lane_u, @as(u8, f.h) * 8 + @as(u8, @intCast(f.shift >> 3)));
            e.op(W.i64_ext_u);
            cm.set(e, xs(f.d));
            return;
        }
    }
    cm.get(e, vlo(f.n) + f.h);
    if (f.shift != 0) {
        e.k64(f.shift);
        e.op(W.i64_shr_u);
    }
    andMask(e, f.mask);
    cm.set(e, xs(f.d));
}

fn emitFromX(e: *Emit, f: Fast, at: At) void {
    if (at.k < e.x.scalar_end) return;
    if (f.mask == 0xffff_ffff) {
        if (cm.isSOnly(e, f.d)) {
            cm.get(e, xs(f.n));
            e.op(W.i32_wrap);
            e.op(Fo.f32_reinterpret);
            e.set(cm.vloc(f.d));
            return;
        }
        if (e.simd and !cm.isDOnly(e, f.d)) {
            k128(e, 0, 0);
            cm.get(e, xs(f.n));
            e.op(W.i32_wrap);
            e.vlane(cm.S.i32x4_replace_lane, 0);
            cm.setV(e, f.d);
            return;
        }
    } else if (f.mask == ~@as(u64, 0)) {
        if (cm.isDOnly(e, f.d)) {
            cm.get(e, xs(f.n));
            e.op(Fo.f64_reinterpret);
            e.set(cm.vloc(f.d));
            return;
        }
        if (e.simd and !cm.isSOnly(e, f.d)) {
            k128(e, 0, 0);
            cm.get(e, xs(f.n));
            e.vlane(cm.S.i64x2_replace_lane, 0);
            cm.setV(e, f.d);
            return;
        }
    }
    cm.get(e, xs(f.n));
    andMask(e, f.mask);
    cm.setScalar(e, vlo(f.d));
}

fn emitIns64(e: *Emit, f: Fast, at: At) void {
    _ = at;
    cm.get(e, xs(f.n));
    cm.set(e, vlo(f.d) + f.h);
}

fn emitMovi(e: *Emit, f: Fast, at: At) void {
    if (at.k < e.x.scalar_end) return;
    if (!f.q and cm.isDOnly(e, f.d)) {
        e.kf(@bitCast(f.k));
        e.set(cm.vloc(f.d));
        return;
    }
    if (!f.q and cm.isSOnly(e, f.d)) {
        kf32(e, @truncate(f.k));
        e.set(cm.vloc(f.d));
        return;
    }
    if (e.simd) {
        k128(e, f.k, if (f.q) f.k else 0);
        cm.setV(e, f.d);
    } else if (!f.q) {
        e.k64(f.k);
        cm.setScalar(e, vlo(f.d));
    } else {
        e.k64(f.k);
        cm.set(e, vlo(f.d));
        e.k64(f.k);
        cm.set(e, vlo(f.d) + 1);
    }
}

fn emitLogic(e: *Emit, f: Fast, at: At) void {
    _ = at;
    if (e.simd) {
        cm.getV(e, f.n);
        cm.getV(e, f.m);
        switch (f.op) {
            0 => e.vop(cm.S.v128_and),
            1 => e.vop(cm.S.v128_andnot),
            2 => e.vop(cm.S.v128_or),
            3 => {
                e.vop(cm.S.v128_not);
                e.vop(cm.S.v128_or);
            },
            else => e.vop(cm.S.v128_xor),
        }
        cm.setVq(e, f.d, f.q);
    } else {
        for (0..2) |h| {
            if (h == 1 and !f.q) {
                e.k64(0);
            } else {
                cm.get(e, vlo(f.n) + @as(u8, @intCast(h)));
                cm.get(e, vlo(f.m) + @as(u8, @intCast(h)));
                if (f.op == 1 or f.op == 3) {
                    e.k64(~@as(u64, 0));
                    e.op(W.i64_xor);
                }
                e.op(switch (f.op) {
                    0, 1 => W.i64_and,
                    2, 3 => W.i64_or,
                    else => W.i64_xor,
                });
            }
            e.set(cm.l_t + @as(u32, @intCast(h)));
        }
        e.get(cm.l_t);
        cm.set(e, vlo(f.d));
        e.get(cm.l_t + 1);
        cm.set(e, vlo(f.d) + 1);
    }
}

fn emitDup(e: *Emit, f: Fast, at: At) void {
    _ = at;
    if (e.simd) {
        if (f.mask == 0xffff_ffff and f.k == 0x0000_0001_0000_0001) {
            cm.get(e, xs(f.n));
            e.op(W.i32_wrap);
            e.vop(cm.S.i32x4_splat);
            cm.setVq(e, f.d, f.q);
            return;
        }
        if (f.mask == 0xffff and f.k == 0x0001_0001_0001_0001) {
            cm.get(e, xs(f.n));
            e.op(W.i32_wrap);
            e.vop(cm.S.i16x8_splat);
            cm.setVq(e, f.d, f.q);
            return;
        }
        if (f.mask == 0xff and f.k == 0x0101_0101_0101_0101) {
            cm.get(e, xs(f.n));
            e.op(W.i32_wrap);
            e.vop(cm.S.i8x16_splat);
            cm.setVq(e, f.d, f.q);
            return;
        }
    }
    cm.get(e, xs(f.n));
    andMask(e, f.mask);
    if (f.k != 1) {
        e.k64(f.k);
        e.op(W.i64_mul);
    }
    if (e.simd) {
        e.vop(cm.S.i64x2_splat);
        cm.setVq(e, f.d, f.q);
        return;
    }
    e.set(cm.l_t);
    e.get(cm.l_t);
    cm.set(e, vlo(f.d));
    if (f.q) e.get(cm.l_t) else e.k64(0);
    cm.set(e, vlo(f.d) + 1);
}

fn emitMrsFp(e: *Emit, f: Fast, at: At) void {
    _ = at;
    e.ptrX();
    e.mem(W.i64_load32_u, 2, fpcr_off + 4 * @as(u64, f.h));
    cm.set(e, xs(f.d));
}

fn emitMrsNzcv(e: *Emit, f: Fast, at: At) void {
    _ = at;
    alu.nzcv(e);
    cm.set(e, xs(f.d));
}

fn emitMrsK(e: *Emit, f: Fast, at: At) void {
    _ = at;
    e.k64(f.k);
    cm.set(e, xs(f.d));
}

fn emitFcmp(e: *Emit, f: Fast, at: At) void {
    const dbl = f.h == 1;
    const checked = e.x.fp_checked; // FZ is clear
    const fl_base: u32 = if (dbl) cm.l_irf64 else cm.l_irf32;
    const n_unboxed = (dbl and cm.isDOnly(e, f.n)) or (!dbl and cm.isSOnly(e, f.n));
    const m_unboxed = f.zero or (dbl and cm.isDOnly(e, f.m)) or (!dbl and cm.isSOnly(e, f.m));
    const need_fl: u32 = @as(u32, @intFromBool(!n_unboxed)) + @as(u32, @intFromBool(!m_unboxed));
    const use_loc = need_fl == 0 or (e.x.lm.active and e.x.lm.map[fl_base + need_fl - 1] != 0xffff);
    if (checked and e.x.fp_level >= 2) {
        if (use_loc) {
            var next_fl = fl_base;
            const la: u32 = if (n_unboxed) cm.vloc(f.n) else blk: {
                fp(e, f.n, dbl);
                e.set(next_fl);
                const l = next_fl;
                next_fl += 1;
                break :blk l;
            };
            const lb: u32 = if (f.zero) 0 else if (m_unboxed) cm.vloc(f.m) else blk: {
                fp(e, f.m, dbl);
                e.set(next_fl);
                break :blk next_fl;
            };
            e.k64(c.N);
            e.k64(c.Z | c.C);
            e.k64(c.C);
            e.k64(c.C | c.V);
            e.get(la);
            if (f.zero) fzero(e, dbl) else e.get(lb);
            e.op(if (dbl) Fo.f64_gt else Fo.f32_gt);
            e.op(W.select);
            e.get(la);
            if (f.zero) fzero(e, dbl) else e.get(lb);
            e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
            e.op(W.select);
            e.get(la);
            if (f.zero) fzero(e, dbl) else e.get(lb);
            e.op(if (dbl) Fo.f64_lt else Fo.f32_lt);
            e.op(W.select);
        } else {
            e.k64(c.N);
            e.k64(c.Z | c.C);
            e.k64(c.C);
            e.k64(c.C | c.V);
            fp(e, f.n, dbl);
            if (f.zero) fzero(e, dbl) else fp(e, f.m, dbl);
            e.op(if (dbl) Fo.f64_gt else Fo.f32_gt);
            e.op(W.select);
            fp(e, f.n, dbl);
            if (f.zero) fzero(e, dbl) else fp(e, f.m, dbl);
            e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
            e.op(W.select);
            fp(e, f.n, dbl);
            if (f.zero) fzero(e, dbl) else fp(e, f.m, dbl);
            e.op(if (dbl) Fo.f64_lt else Fo.f32_lt);
            e.op(W.select);
        }
        if (f.kind == .fccmp) {
            e.k64(@as(u64, f.d) << 28);
            alu.cond(e, @intCast(f.k));
            e.op(W.select);
        }
        e.set(cm.l_nzcv);
        alu.exactNow(e);
        return;
    }
    if (f.kind == .fccmp) {
        alu.cond(e, @intCast(f.k));
        e.open(W.@"if", W.void_t);
    }
    if (!checked) {
        e.ptrX();
        e.mem(W.i32_load, 2, fpcr_off);
        e.k32(@bitCast(c.FPCR_FZ));
        e.op(W.i32_and);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        const top: u6 = if (dbl) 53 else 56;
        const regs_list: []const u8 = if (f.zero) &.{f.n} else &.{ f.n, f.m };
        for (regs_list, 0..) |r, i| {
            cm.get(e, vlo(r));
            e.k64(if (dbl) 1 else 33);
            e.op(W.i64_shl);
            e.k64(1);
            e.op(W.i64_sub);
            e.k64((@as(u64, 1) << top) - 1);
            e.op(W.i64_lt_u);
            if (i > 0) e.op(W.i32_or);
        }
        e.open(W.@"if", W.void_t);
        e.handBack(at.k, at.pc);
        e.close();
        e.close();
    }
    if (use_loc) {
        var next_fl = fl_base;
        const la: u32 = if (n_unboxed) cm.vloc(f.n) else blk: {
            fp(e, f.n, dbl);
            e.set(next_fl);
            const l = next_fl;
            next_fl += 1;
            break :blk l;
        };
        const lb: u32 = if (f.zero) 0 else if (m_unboxed) cm.vloc(f.m) else blk: {
            fp(e, f.m, dbl);
            e.set(next_fl);
            break :blk next_fl;
        };
        if (f.zero) {
            e.get(la);
            e.get(la);
            e.op(if (dbl) Fo.f64_ne else Fo.f32_ne);
        } else {
            e.get(la);
            e.get(lb);
            e.op(if (dbl) Fo.f64_lt else Fo.f32_lt);
            e.get(la);
            e.get(lb);
            e.op(if (dbl) Fo.f64_ge else Fo.f32_ge);
            e.op(W.i32_or);
            e.op(W.i32_eqz);
        }
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        comptime std.debug.assert(c.FPSR_IOC == 1);
        if (!(e.x.fp_checked and e.x.fp_level >= 2)) {
            e.ptrX();
            e.ptrX();
            e.mem(W.i32_load, 2, fpsr_off);
            if (f.op == 1) e.k32(c.FPSR_IOC) else {
                isSnanLoc(e, la, dbl, f.zero);
                if (!f.zero) {
                    isSnanLoc(e, lb, dbl, false);
                    e.op(W.i32_or);
                }
            }
            e.op(W.i32_or);
            e.mem(W.i32_store, 2, fpsr_off);
        }
        e.k64(c.C | c.V);
        e.set(cm.l_nzcv);
        e.op(W.@"else");
        e.k64(c.N);
        e.k64(c.Z | c.C);
        e.k64(c.C);
        e.get(la);
        if (f.zero) fzero(e, dbl) else e.get(lb);
        e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
        e.op(W.select);
        e.get(la);
        if (f.zero) fzero(e, dbl) else e.get(lb);
        e.op(if (dbl) Fo.f64_lt else Fo.f32_lt);
        e.op(W.select);
        e.set(cm.l_nzcv);
        e.close();
    } else {
        isNan(e, f.n, dbl);
        if (!f.zero) {
            isNan(e, f.m, dbl);
            e.op(W.i32_or);
        }
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        comptime std.debug.assert(c.FPSR_IOC == 1);
        if (!(e.x.fp_checked and e.x.fp_level >= 2)) {
            e.ptrX();
            e.ptrX();
            e.mem(W.i32_load, 2, fpsr_off);
            if (f.op == 1) e.k32(c.FPSR_IOC) else {
                isSnan(e, f.n, dbl, f.zero);
                if (!f.zero) {
                    isSnan(e, f.m, dbl, false);
                    e.op(W.i32_or);
                }
            }
            e.op(W.i32_or);
            e.mem(W.i32_store, 2, fpsr_off);
        }
        e.k64(c.C | c.V);
        e.set(cm.l_nzcv);
        e.op(W.@"else");
        e.k64(c.N);
        e.k64(c.Z | c.C);
        e.k64(c.C);
        fp(e, f.n, dbl);
        if (f.zero) fzero(e, dbl) else fp(e, f.m, dbl);
        e.op(if (dbl) W.f64_eq else W.f32_eq);
        e.op(W.select);
        fp(e, f.n, dbl);
        if (f.zero) fzero(e, dbl) else fp(e, f.m, dbl);
        e.op(if (dbl) W.f64_lt else W.f32_lt);
        e.op(W.select);
        e.set(cm.l_nzcv);
        e.close();
    }
    if (f.kind == .fccmp) {
        e.op(W.@"else");
        e.k64(@as(u64, f.d) << 28);
        e.set(cm.l_nzcv);
        e.close();
    }
    alu.exactNow(e);
}

fn emitFcvtMinMax(e: *Emit, f: Fast, at: At) void {
    if (at.k >= e.x.scalar_end and !emitRangeRun(e, f, at) and ((f.kind != .fminmax and !(f.kind == .fcvt and f.h == 0)) or !emitFpScalarRun(e, f, at))) fpFast(e, f, at);
}

fn emitFarithFma(e: *Emit, f: Fast, at: At) void {
    if (e.x.vec.seg.on) {
        if (e.x.vec.seg.scalar) return emitScalarSegOp(e, f, at);
        return @import("vec.zig").emitGenInVecSeg(e, f, at);
    }
    if (at.k >= e.x.scalar_end and !(f.kind == .fmadd and emitFastFmaRun(e, f, at)) and !emitFpScalarRun(e, f, at)) fpFast(e, f, at);
}

fn emitCvtf(e: *Emit, f: Fast, at: At) void {
    if (at.k < e.x.scalar_end) return;
    fpFast(e, f, at);
}

fn emitFmov1(e: *Emit, f: Fast, at: At) void {
    if (at.k < e.x.scalar_end) return;
    if (f.h == 1 and cm.isDOnly(e, f.d)) {
        cm.getF64(e, f.n);
        switch (f.op) {
            1 => e.op(Fo.f64_abs),
            2 => e.op(Fo.f64_neg),
            else => {},
        }
        e.set(cm.vloc(f.d));
        return;
    }
    if (f.h == 0 and cm.isSOnly(e, f.d)) {
        cm.getF32(e, f.n);
        switch (f.op) {
            1 => e.op(Fo.f32_abs),
            2 => e.op(Fo.f32_neg),
            else => {},
        }
        e.set(cm.vloc(f.d));
        return;
    }
    if (e.simd) {
        const dbl_m = f.h == 1;
        if (dbl_m and cm.isDOnly(e, f.n)) {
            k128(e, 0, 0);
            e.get(cm.vloc(f.n));
            switch (f.op) {
                1 => e.op(Fo.f64_abs),
                2 => e.op(Fo.f64_neg),
                else => {},
            }
            e.vlane(cm.S.f64x2_replace_lane, 0);
            cm.setV(e, f.d);
            return;
        }
        if (!dbl_m and cm.isSOnly(e, f.n)) {
            k128(e, 0, 0);
            e.get(cm.vloc(f.n));
            switch (f.op) {
                1 => e.op(Fo.f32_abs),
                2 => e.op(Fo.f32_neg),
                else => {},
            }
            e.vlane(cm.S.f32x4_replace_lane, 0);
            cm.setV(e, f.d);
            return;
        }
        cm.getV(e, f.n);
        switch (f.op) {
            1 => e.vop(if (dbl_m) cm.S.f64x2_abs else cm.S.f32x4_abs),
            2 => e.vop(if (dbl_m) cm.S.f64x2_neg else cm.S.f32x4_neg),
            else => {},
        }
        if (dbl_m) {
            e.k64(0);
            e.vlane(cm.S.i64x2_replace_lane, 1);
        } else {
            k128(e, 0xffff_ffff, 0);
            e.vop(cm.S.v128_and);
        }
        cm.setV(e, f.d);
        return;
    }
    const sign: u64 = if (f.h == 1) 1 << 63 else 1 << 31;
    cm.get(e, vlo(f.n));
    if (f.h == 0) andMask(e, 0xffff_ffff);
    switch (f.op) {
        1 => andMask(e, ~sign),
        2 => {
            e.k64(sign);
            e.op(W.i64_xor);
        },
        else => {},
    }
    cm.setScalar(e, vlo(f.d));
}

fn emitFimm(e: *Emit, f: Fast, at: At) void {
    if (at.k < e.x.scalar_end) return;
    if (f.h == 1 and cm.isDOnly(e, f.d)) {
        e.kf(@bitCast(f.k));
        e.set(cm.vloc(f.d));
        return;
    }
    if (f.h == 0 and cm.isSOnly(e, f.d)) {
        kf32(e, @truncate(f.k));
        e.set(cm.vloc(f.d));
        return;
    }
    if (e.simd) {
        k128(e, f.k, 0);
        cm.setV(e, f.d);
        return;
    }
    e.k64(f.k);
    cm.setScalar(e, vlo(f.d));
}

fn emitFcsel(e: *Emit, f: Fast, at: At) void {
    if (at.k < e.x.scalar_end) return;
    if (f.h == 1 and cm.isDOnly(e, f.d)) {
        cm.getF64(e, f.n);
        cm.getF64(e, f.m);
        alu.cond(e, @intCast(f.k));
        e.op(W.select);
        e.set(cm.vloc(f.d));
        return;
    }
    if (f.h == 0 and cm.isSOnly(e, f.d)) {
        cm.getF32(e, f.n);
        cm.getF32(e, f.m);
        alu.cond(e, @intCast(f.k));
        e.op(W.select);
        e.set(cm.vloc(f.d));
        return;
    }
    if (e.simd) {
        const dbl_c = f.h == 1;
        k128(e, 0, 0);
        if (dbl_c) cm.getF64(e, f.n) else cm.getF32(e, f.n);
        if (dbl_c) cm.getF64(e, f.m) else cm.getF32(e, f.m);
        alu.cond(e, @intCast(f.k));
        e.op(W.select);
        e.vlane(if (dbl_c) cm.S.f64x2_replace_lane else cm.S.f32x4_replace_lane, 0);
        cm.setV(e, f.d);
        return;
    }
    const m: u64 = if (f.h == 1) ~@as(u64, 0) else 0xffff_ffff;
    cm.get(e, vlo(f.n));
    andMask(e, m);
    cm.get(e, vlo(f.m));
    andMask(e, m);
    alu.cond(e, @intCast(f.k));
    e.op(W.select);
    cm.setScalar(e, vlo(f.d));
}

const fast_emit_table: [@typeInfo(Kind).@"enum".fields.len]FastEmitFn = blk: {
    var t: [@typeInfo(Kind).@"enum".fields.len]FastEmitFn = undefined;
    t[@intFromEnum(Kind.svc)] = &emitSvc;
    t[@intFromEnum(Kind.to_x)] = &emitToX;
    t[@intFromEnum(Kind.from_x)] = &emitFromX;
    t[@intFromEnum(Kind.ins64)] = &emitIns64;
    t[@intFromEnum(Kind.movi)] = &emitMovi;
    t[@intFromEnum(Kind.logic)] = &emitLogic;
    t[@intFromEnum(Kind.dup)] = &emitDup;
    t[@intFromEnum(Kind.mrs_fp)] = &emitMrsFp;
    t[@intFromEnum(Kind.mrs_nzcv)] = &emitMrsNzcv;
    t[@intFromEnum(Kind.mrs_k)] = &emitMrsK;
    t[@intFromEnum(Kind.fcmp)] = &emitFcmp;
    t[@intFromEnum(Kind.fccmp)] = &emitFcmp;
    t[@intFromEnum(Kind.farith)] = &emitFarithFma;
    t[@intFromEnum(Kind.fsqrt)] = &emitFarithFma;
    t[@intFromEnum(Kind.fmov1)] = &emitFmov1;
    t[@intFromEnum(Kind.fimm)] = &emitFimm;
    t[@intFromEnum(Kind.fcsel)] = &emitFcsel;
    t[@intFromEnum(Kind.fminmax)] = &emitFcvtMinMax;
    t[@intFromEnum(Kind.fmadd)] = &emitFarithFma;
    t[@intFromEnum(Kind.cvtf)] = &emitCvtf;
    t[@intFromEnum(Kind.cvtz)] = &fpFast;
    t[@intFromEnum(Kind.cvta)] = &fpFast;
    t[@intFromEnum(Kind.fjcvtzs)] = &fjcvtzs;
    t[@intFromEnum(Kind.fcvt)] = &emitFcvtMinMax;
    t[@intFromEnum(Kind.fcvth)] = &fcvtFromHalf;
    t[@intFromEnum(Kind.frint)] = &frint;
    t[@intFromEnum(Kind.cvtr)] = &fpFast;
    break :blk t;
};

pub fn emit(e: *Emit, f: Fast, at: At) void {
    fast_emit_table[@intFromEnum(f.kind)](e, f, at);
}

// ---- scalar FP arithmetic and conversions -----------------------------------------
//
// Bit-exact with the interpreter (fparith.zig) on a fast path, and the
// interpreter itself (opexec.jitFp) on the rest. The fast path needs
// FPCR.RMode = round to nearest and FPCR.FZ = 0 (DN and AHP do not matter
// for it: it never produces or meets a NaN, nor a half). FADD, FSUB, FMUL,
// FDIV and FSQRT then check only the result, not the operands: a result
// that is a normal number away from both ends of the range (biased exponent
// 2 .. max - 1) is not a NaN (no IOC), an infinity (no DZC, OFC) or tiny
// (no UFC), and with FZ = 0 a denormal operand raises no IDC, so IXC is the
// only flag that can arise and wasm's result (IEEE, gradual underflow) is
// the Arm one. The hot path is that result with FPSR.IXC set already: the
// result is written and FPSR is not. Otherwise (the cold path) an exact
// zero takes the fast path too: a zero sum of two numbers is exact (a
// non-zero one is never rounded to zero), and FMUL, FDIV and FSQRT take a
// zero result only from a zero first operand (either for FMUL), as 0 * inf,
// 0 / 0 and the NaNs give a NaN. And a result in range with IXC clear, IXC
// ORed in when it is inexact: exactly computed for FADD/FSUB (TwoSum in the
// same format, exact with denormals), single FMUL/FDIV/FSQRT (the exact
// product in double); double FMUL, FDIV and FSQRT call the interpreter then
// (an exact product would need an FMA, which MVP wasm lacks). FMAX, FMIN,
// FMAXNM and FMINNM are wasm's min/max with FZ = 0 and a result that is not
// a NaN. FMADD, FMSUB, FNMADD and FNMSUB take the path with FPSR.IXC set,
// and operands that are normal numbers or zeros: single in f64 (the
// product is exact) unless the sum is an f32 tie, double by TwoProd and
// TwoSum over bounded exponents unless the error is near half an ulp or the
// result a power of two; and with any FPSR for an exact zero result (a
// zero sum in f64; double: from non-zero operands, r and both errors
// zero). Conversions to an integer take the path while the rounded value
// is in range (no IOC), under any RMode (their rounding is fixed, done in
// binary64: roundF64), from an integer always (the result
// is a normal number or zero), double to single for a result in range or a
// zero input, single to double for all but a NaN; with IXC clear, IXC from
// the integer's significant bits or the single's round trip to double. The
// fixed-point forms scale by 2^fbits, exactly: after the conversion from an
// integer, before the one to an integer. FNMUL is FMUL with the sign of
// what is written flipped. FRINT* (`frint`) need only a non-NaN operand
// (with FZ set, not a denormal either).

const fpsr_off = fpcr_off + 4;
// Both RMode = nearest and FZ = 0 are checked together in one mask so the
// hot path has no per-operand denormal branch; FZ = 1 takes fpSlow.
const fpcr_fast_mask: i32 = @bitCast(@as(u32, (3 << c.FPCR_RMODE_SHIFT) | c.FPCR_FZ));
const fpcr_rmode_mask: i32 = @bitCast(@as(u32, 3 << c.FPCR_RMODE_SHIFT));

const Fo = struct {
    const f32_abs = 0x8b;
    const f32_ceil = 0x8d;
    const f32_floor = 0x8e;
    const f32_trunc = 0x8f;
    const f32_nearest = 0x90;
    const f32_sqrt = 0x91;
    const f32_add = 0x92;
    const f32_sub = 0x93;
    const f32_mul = 0x94;
    const f32_div = 0x95;
    const f32_min = 0x96;
    const f32_max = 0x97;
    const f64_abs = 0x99;
    const f64_neg = 0x9a;
    const f64_trunc = 0x9d;
    const f64_sqrt = 0x9f;
    const f64_add = 0xa0;
    const f64_sub = 0xa1;
    const f64_mul = 0xa2;
    const f64_div = 0xa3;
    const f64_min = 0xa4;
    const f64_max = 0xa5;
    const f64_copysign = 0xa6;
    const f32_neg = 0x8c;
    const f32_eq = 0x5b;
    const f32_ne = 0x5c;
    const f32_lt = 0x5d;
    const f32_gt = 0x5e;
    const f32_ge = 0x60;
    const f64_eq = 0x61;
    const f64_ne = 0x62;
    const f64_lt = 0x63;
    const f64_gt = 0x64;
    const f64_ge = 0x66;
    const i32_trunc_f32_s = 0xa8;
    const i32_trunc_f32_u = 0xa9;
    const i32_trunc_f64_s = 0xaa;
    const i32_trunc_f64_u = 0xab;
    const i64_trunc_f32_s = 0xae;
    const i64_trunc_f32_u = 0xaf;
    const i64_trunc_f64_s = 0xb0;
    const i64_trunc_f64_u = 0xb1;
    const f32_convert_i32_s = 0xb2;
    const f32_convert_i32_u = 0xb3;
    const f32_convert_i64_s = 0xb4;
    const f32_convert_i64_u = 0xb5;
    const f32_demote = 0xb6;
    const f64_convert_i32_s = 0xb7;
    const f64_convert_i32_u = 0xb8;
    const f64_convert_i64_s = 0xb9;
    const f64_convert_i64_u = 0xba;
    const f64_promote = 0xbb;
    const i32_reinterpret = 0xbc;
    const i64_reinterpret = 0xbd;
    const f32_reinterpret = 0xbe;
    const f64_reinterpret = 0xbf;
    const i64_clz = 0x79;
    const i64_ctz = 0x7a;
    const f64_floor = 0x9c;
    const f64_nearest = 0x9e;
};

/// Push local l (raw bits) as an f64 or f32.
fn pushF(e: *Emit, l: u32, dbl: bool) void {
    e.get(l);
    if (dbl) e.op(Fo.f64_reinterpret) else {
        e.op(W.i32_wrap);
        e.op(Fo.f32_reinterpret);
    }
}
/// Pop an f64 or f32 into local l as its raw bits (zero-extended).
fn popF(e: *Emit, l: u32, dbl: bool) void {
    if (dbl) e.op(Fo.i64_reinterpret) else {
        e.op(Fo.i32_reinterpret);
        e.op(W.i64_ext_u);
    }
    e.set(l);
}
/// Push local l (single) as an exact f64.
fn pushSD(e: *Emit, l: u32) void {
    pushF(e, l, false);
    e.op(Fo.f64_promote);
}
fn fop(e: *Emit, dbl: bool, d: u8, s_: u8) void {
    e.op(if (dbl) d else s_);
}

/// FMUL, FDIV, FADD, FSUB (Fast.op 0..3) on the two operands on the stack.
fn farithOp(e: *Emit, op: u8, dbl: bool) void {
    fop(e, dbl, switch (op) {
        0 => Fo.f64_mul,
        1 => Fo.f64_div,
        2 => Fo.f64_add,
        else => Fo.f64_sub,
    }, switch (op) {
        0 => Fo.f32_mul,
        1 => Fo.f32_div,
        2 => Fo.f32_add,
        else => Fo.f32_sub,
    });
}

/// The i64 local holding slot `slot` (a V half): its own local, or with
/// SIMD a copy in `scratch`.
fn srcLocal(e: *Emit, slot: u8, scratch: u32) u32 {
    if (!e.simd) return cm.local(slot);
    cm.get(e, slot);
    e.set(scratch);
    return scratch;
}

/// Push the i32 "the raw bits in local l are a normal number with a biased
/// exponent of 2 .. max - 1": shifted up so that the exponent is the top
/// bits (the sign shifted out), less 2, below max - 3 (unsigned).
fn inRange(e: *Emit, l: u32, dbl: bool) void {
    if (!dbl) {
        e.get(l);
        e.op(W.i32_wrap);
        e.k32(1);
        e.op(W.i32_shl);
        e.k32(@bitCast(@as(u32, 2 << 24)));
        e.op(W.i32_sub);
        e.k32(@bitCast(@as(u32, (0xff - 3) << 24)));
        e.op(0x49); // i32.lt_u
        return;
    }
    e.get(l);
    e.k64(1);
    e.op(W.i64_shl);
    e.k64(@as(u64, 2) << 53);
    e.op(W.i64_sub);
    e.k64(@as(u64, 0x7ff - 3) << 53);
    e.op(W.i64_lt_u);
}

/// Push the i32 "the raw bits in local l are +0.0 or -0.0".
fn isZero(e: *Emit, l: u32, dbl: bool) void {
    e.get(l);
    if (dbl) {
        e.k64(1);
        e.op(W.i64_shl);
        e.op(W.i64_eqz);
    } else {
        e.op(W.i32_wrap);
        e.k32(1);
        e.op(W.i32_shl);
        e.op(W.i32_eqz);
    }
}

/// Push the i32 "inRange(l) or +-0.0".
fn inRangeOrZero(e: *Emit, l: u32, dbl: bool) void {
    inRange(e, l, dbl);
    isZero(e, l, dbl);
    e.op(W.i32_or);
}

/// Push the i32 "double l has biased exponent in 580..1460" (safe for Dekker TwoProd + Knuth TwoSum).
fn fmaRangeD(e: *Emit, l: u32) void {
    e.get(l);
    e.k64(1);
    e.op(W.i64_shl);
    e.k64(@as(u64, 580) << 53);
    e.op(W.i64_sub);
    e.k64(@as(u64, 881) << 53);
    e.op(W.i64_lt_u);
}

fn fmaRangeOrZeroD(e: *Emit, l: u32) void {
    fmaRangeD(e, l);
    isZero(e, l, true);
    e.op(W.i32_or);
}

/// Knuth TwoSum in native `f64` locals (zero `i64`/`f64` reinterprets);
/// stores `out_s` and `out_err`, leaving `out_err` on top of the stack.
fn twoSumF64(e: *Emit, la: u32, lb: u32, out_s: u32, out_err: u32, tmp_v: u32) void {
    e.get(la);
    e.get(lb);
    e.op(Fo.f64_add);
    e.tee(out_s);
    e.get(la);
    e.op(Fo.f64_sub);
    e.set(tmp_v);
    e.get(la);
    e.get(out_s);
    e.get(tmp_v);
    e.op(Fo.f64_sub);
    e.op(Fo.f64_sub);
    e.get(lb);
    e.get(tmp_v);
    e.op(Fo.f64_sub);
    e.op(Fo.f64_add);
    e.tee(out_err);
}

/// Veltkamp split in native `f64` locals (C = 2^27 + 1; zero reinterprets).
fn splitDF64(e: *Emit, l: u32, hi: u32, lo: u32, tmp: u32) void {
    e.get(l);
    e.kf(134217729.0);
    e.op(Fo.f64_mul);
    e.tee(tmp);
    e.get(tmp);
    e.get(l);
    e.op(Fo.f64_sub);
    e.op(Fo.f64_sub);
    e.set(hi);
    e.get(l);
    e.get(hi);
    e.op(Fo.f64_sub);
    e.set(lo);
}

fn k128(e: *Emit, lo: u64, hi: u64) void {
    e.vop(cm.S.v128_const);
    for (0..8) |i| e.op(@truncate(lo >> @intCast(8 * i)));
    for (0..8) |i| e.op(@truncate(hi >> @intCast(8 * i)));
}

/// Push the i32 "FPCR selects round to nearest and FZ is clear".
fn fpcrFast(e: *Emit) void {
    e.ptrX();
    e.mem(W.i32_load, 2, fpcr_off);
    e.k32(fpcr_fast_mask);
    e.op(W.i32_and);
    e.op(W.i32_eqz);
}

/// Push the i32 "FPCR allows the fast path (RMode=0, FZ=0) and FPSR.IXC is
/// set": FPCR and FPSR in one i64 load, kept in local `save` if any.
fn fastIxc(e: *Emit, save: ?u32) void {
    const ixc: u64 = @as(u64, c.FPSR_IXC) << 32;
    e.ptrX();
    e.mem(W.i64_load, 2, fpcr_off);
    if (save) |l| e.tee(l);
    e.k64(@as(u64, @as(u32, @bitCast(fpcr_fast_mask))) | ixc);
    e.op(W.i64_and);
    e.k64(ixc);
    e.op(W.i64_eq);
}

/// Push the i32 "FPCR allows the fast path (RMode=0, FZ=0)" from FPCR and
/// FPSR as `fastIxc` saved them in local l.
fn fastFrom(e: *Emit, l: u32) void {
    e.get(l);
    e.k64(@as(u32, @bitCast(fpcr_fast_mask)));
    e.op(W.i64_and);
    e.op(W.i64_eqz);
}

/// Push the i32 "FPCR selects round to nearest (FZ ignored; for integer sources)"
/// from FPCR and FPSR as saved in local l.
fn rmodeNearestFrom(e: *Emit, l: u32) void {
    e.get(l);
    e.k64(@as(u32, @bitCast(fpcr_rmode_mask)));
    e.op(W.i64_and);
    e.op(W.i64_eqz);
}

/// Push the i32 "the i64 mag (an integer magnitude, as the u64 in local l)
/// has more than `p` significant bits" (a conversion to a format of
/// precision p is inexact).
fn wide(e: *Emit, l: u32, p: u64) void {
    e.k64(64);
    e.get(l);
    e.op(Fo.i64_clz);
    e.op(W.i64_sub);
    e.get(l);
    e.op(Fo.i64_ctz);
    e.op(W.i64_sub);
    e.k64(p);
    e.op(W.i64_gt_s);
}

/// FCVT Sd, Hn and Dd, Hn: a zero or normal half (m = h & 0x7fff, m = 0
/// or m - 0x400 <u 0x7800) converts exactly under any FPCR (AHP changes
/// only exponent 31, halves are never flushed) and raises nothing: the
/// sign (h ^ m) moved up, m rebiased and shifted into place, 0 for a zero.
/// Subnormals and exponent 31 (Inf, NaN, AHP) take fpSlow.
fn fcvtFromHalf(e: *Emit, f: Fast, at: At) void {
    const dbl = f.h == 1;
    const t0 = cm.l_t;
    const t1 = cm.l_t + 1;
    cm.get(e, vlo(f.n));
    andMask(e, 0xffff);
    e.tee(t0);
    andMask(e, 0x7fff);
    e.tee(t1);
    e.k64(0x400);
    e.op(W.i64_sub);
    e.k64(0x7800);
    e.op(W.i64_lt_u);
    e.get(t1);
    e.op(W.i64_eqz);
    e.op(W.i32_or);
    e.open(W.@"if", W.void_t);
    e.get(t0);
    e.get(t1);
    e.op(W.i64_xor);
    e.k64(if (dbl) 48 else 16);
    e.op(W.i64_shl);
    e.get(t1);
    e.k64(if (dbl) (1023 - 15) << 10 else (127 - 15) << 10);
    e.op(W.i64_add);
    e.k64(if (dbl) 42 else 13);
    e.op(W.i64_shl);
    e.k64(0);
    e.get(t1);
    e.op(W.i32_wrap);
    e.op(W.select);
    e.op(W.i64_or);
    cm.setScalar(e, vlo(f.d));
    e.op(W.@"else");
    fpSlow(e, f, at);
    e.close();
}

/// The slow path: the interpreter runs the word (it cannot fault or trap,
/// and touches only Vn/Vm/Xn, Vd/Xd and FPSR): what it reads is written to
/// memory first, what it writes loaded after.
fn fpSlow(e: *Emit, f: Fast, at: At) void {
    if (!e.table) {
        e.handBack(at.k, at.pc);
        return;
    }
    const reads: [3]u8 = switch (f.kind) {
        .cvtf => .{ if (f.vr) vlo(f.n) else xs(f.n), ops.zr, ops.zr },
        .farith, .fminmax => .{ vlo(f.n), vlo(f.m), ops.zr },
        .fmadd => .{ vlo(f.n), vlo(f.m), vlo(f.a) },
        else => .{ vlo(f.n), ops.zr, ops.zr },
    };
    for (reads) |r| {
        if (r == ops.zr) continue;
        if (e.simd and cm.isV(r) and ((r - ops.v0_slot) & 1) == 0) {
            const vr = (r - ops.v0_slot) / 2;
            if (cm.isSOnly(e, vr)) {
                e.ptrX();
                e.get(cm.vloc(vr));
                e.mem(0x38, 2, cm.off(r)); // f32.store: preserves bytes 4..7 if read-only
                continue;
            }
            if (cm.isDOnly(e, vr)) {
                e.ptrX();
                e.get(cm.vloc(vr));
                e.mem(0x39, 3, cm.off(r)); // f64.store
                continue;
            }
        }
        e.ptrX();
        cm.get(e, r);
        e.mem(W.i64_store, 3, cm.off(r));
    }
    e.get(jc.l_x);
    e.get(jc.l_cpu);
    e.k64(f.raw);
    e.emitPc(at.pc);
    e.callTable(@intFromPtr(&opexec.jitFp));
    e.op(W.drop);
    if ((f.kind != .cvtz and f.kind != .cvta and f.kind != .cvtr) or f.vr) return cm.loadV(e, f.d);
    if (xs(f.d) == ops.zr) return;
    e.ptrX();
    e.mem(W.i64_load, 3, cm.off(xs(f.d)));
    cm.set(e, xs(f.d));
}

const RangeValue = union(enum) {
    single: u8,
    double: u8,
    scratch: u32,

    fn source(values: *const [32]?RangeValue, reg: u8, dbl: bool) RangeValue {
        return values[reg] orelse if (dbl) .{ .double = reg } else .{ .single = reg };
    }

    fn push(value: RangeValue, e: *Emit) void {
        switch (value) {
            .single => |reg| fp(e, reg, false),
            .double => |reg| {
                fp(e, reg, true);
                e.op(Fo.f32_demote);
            },
            .scratch => |local| pushF(e, local, false),
        }
    }
};

/// True if scalar FP register `d` written at `k` is consumed by a later checked
/// scalar FP op in `member[k + 1 .. end]` before any overwrite of `d`. Any Inf or
/// NaN in `d` is guaranteed to propagate into that consumer's result.
fn scalarResultConsumed(member: []const ops.Op, k: usize, end: usize, d: u8, seg_h: u8) bool {
    return scalarResultConsumedOpt(member, k, end, d, seg_h, false);
}

fn scalarResultConsumedOpt(member: []const ops.Op, k: usize, end: usize, d: u8, seg_h: u8, allow_div: bool) bool {
    const dbit = @as(u32, 1) << @intCast(d);
    for (member[k + 1 .. end]) |o| {
        if (o.h == .generic) {
            if (decode(o.aux())) |f| {
                if (f.h == seg_h) {
                    const is_checked = (f.kind == .farith and (allow_div or f.op != 1)) or f.kind == .fsqrt or (f.kind == .fmadd and jc.fma_ok) or f.kind == .fminmax;
                    if (is_checked) {
                        if (f.n == d or (f.kind != .fsqrt and f.m == d) or (f.kind == .fmadd and f.a == d)) return true;
                    }
                }
            }
        }
        if (jit.usage(o).vwrite & dbit != 0) return false;
    }
    return false;
}

/// True if `d` written by an `.fmadd` at `k` is read by the next `.fmadd`
/// in `member[k + 1 .. end]` before any overwrite of `d`.
fn scalarFmaNextReads(member: []const ops.Op, k: usize, end: usize, d: u8, seg_h: u8) bool {
    const dbit = @as(u32, 1) << @intCast(d);
    for (member[k + 1 .. end]) |o| {
        if (o.h == .generic) {
            if (decode(o.aux())) |f| {
                if (f.kind == .fmadd and f.h == seg_h) {
                    return f.n == d or f.m == d or f.a == d;
                }
            }
        }
        if (jit.usage(o).vwrite & dbit != 0) return false;
    }
    return false;
}

/// True if `d` written by an `.fmadd` at `k` is consumed ONLY as the addend (`a`)
/// of the very next `.fmadd` in `member[k + 1 .. end]`, which overwrites `d` with
/// no other op reading or writing `d` in between. Since `l_q` carries the v128
/// result directly to that next `.fmadd` and any rollback restores `vloc(d)` from
/// `vsave`, `extract_lane 0` and `set(vloc(d))` are completely dead.
fn scalarFmaDeadExtract(member: []const ops.Op, k: usize, end: usize, d: u8, seg_h: u8) bool {
    const dbit = @as(u32, 1) << @intCast(d);
    for (member[k + 1 .. end]) |o| {
        if (o.h == .generic) {
            if (decode(o.aux())) |f| {
                if (f.kind == .fmadd and f.h == seg_h) {
                    return f.d == d and f.a == d and f.n != d and f.m != d;
                }
            }
        }
        const u = jit.usage(o);
        if ((u.vread | u.vwrite) & dbit != 0) return false;
    }
    return false;
}

/// Like `scalarFmaDeadExtract`, but allows intervening `.fmadd` ops that do not
/// touch `d` (interleaved 2-accumulator FMA chains when the caller preserves `l_q`
/// while `q_dead` is true).
fn scalarFmaDeadExtractAny(member: []const ops.Op, k: usize, end: usize, d: u8, seg_h: u8) bool {
    const dbit = @as(u32, 1) << @intCast(d);
    for (member[k + 1 .. end]) |o| {
        if (o.h == .generic) {
            if (decode(o.aux())) |f| {
                if (f.kind == .fmadd and f.h == seg_h) {
                    if (f.d == d or f.a == d or f.n == d or f.m == d) {
                        return f.d == d and f.a == d and f.n != d and f.m != d;
                    }
                    continue;
                }
            }
        }
        const u = jit.usage(o);
        if ((u.vread | u.vwrite) & dbit != 0) return false;
    }
    return false;
}

/// True if `vloc(d)`'s upper lanes (bits 64..127 if `dbl`, 32..127 if `!dbl`)
/// written at `k` under `fp_level == 3` cannot be observed before `d` is
/// completely overwritten by a later pure scalar FP op in the same straight-line
/// block (no faulting/branching/vector/slow-path ops in between).
fn deadUpperLane(member: []const ops.Op, k: usize, d: u8, dbl: bool) bool {
    const want_h: u8 = if (dbl) 1 else 0;
    for (member[k + 1 ..]) |o| {
        if (o.h == .generic) {
            const f = decode(o.aux()) orelse return false;
            switch (f.kind) {
                .farith, .fsqrt, .fmadd, .fminmax, .fmov1, .fcsel => {
                    const reads_d = f.n == d or ((f.kind != .fsqrt and f.kind != .fmov1) and f.m == d) or (f.kind == .fmadd and f.a == d);
                    if (reads_d and f.h != want_h) return false;
                    if (f.d == d) return f.h == want_h;
                },
                .fcmp, .fccmp => {
                    const reads_d = f.n == d or (!f.zero and f.m == d);
                    if (reads_d and f.h != want_h) return false;
                },
                .fcvt => {
                    if (f.n == d and f.h != want_h) return false;
                    if (f.d == d) return true;
                },
                .fimm, .movi, .from_x => {
                    if (f.d == d) return true;
                },
                .cvtf => {
                    if (f.vr and f.n == d) return false;
                    if (f.d == d) return true;
                },
                .to_x => {
                    if (f.n == d) return false;
                },
                .mrs_fp, .mrs_nzcv, .mrs_k => {},
                else => return false,
            }
            continue;
        }
        switch (o.h) {
            .nop,
            .movi,
            .movk,
            .mov,
            .add_i,
            .adds_i,
            .logic_i,
            .ands_i,
            .addsub_r,
            .addsubs_r,
            .add_rr,
            .adds_rr,
            .logic_r,
            .ands_r,
            .logic_ror,
            .ubfm,
            .sbfm,
            .bfm,
            .extr,
            .lslv,
            .lsrv,
            .asrv,
            .rorv,
            .csel,
            .ccmp,
            .madd,
            .maddl,
            .umulh,
            .smulh,
            .udiv,
            .sdiv,
            => {},
            else => return false,
        }
    }
    return false;
}

/// True if scalar FP register `r` is already provably safe (zero or |r| >= thresh
/// and finite) at `at_k` from a prior `.fimm`, `.cvtf`, `.movi`, `.fmov1`, or
/// `.fsqrt` in `member[0 .. at_k]` given already-checked factor mask `checked`
/// (valid from `checked_start` onward).
fn isSafeSegFactor(member: []const ops.Op, checked_start: usize, at_k: usize, r_init: u8, seg_h: u8, checked: u32) bool {
    var r = r_init;
    var rbit = @as(u32, 1) << @intCast(r);
    var overwritten: u32 = 0;
    var k = at_k;
    while (k > 0) {
        k -= 1;
        const o = member[k];
        const u = jit.usage(o);
        if (o.h == .generic and decode(o.aux()) == null and u.read == 0 and u.write == 0 and u.vread == 0 and u.vwrite == 0 and !u.flags_read and !u.flags_write and !u.tpidr_read and !u.tpidr_write) {
            return false; // conservative stop at untranslated generic call
        }
        if ((u.vwrite & rbit) != 0) {
            if (o.h != .generic) return false;
            const f = decode(o.aux()) orelse return false;
            switch (f.kind) {
                .fimm => return f.h == seg_h, // FMOV #imm is always normal and >= 0.125
                .cvtf => return f.h == seg_h and (f.fbits == 0 or (seg_h == 1 and f.fbits <= 64) or (seg_h == 0 and f.fbits <= 40)),
                .movi => {
                    if (f.k == 0) return true;
                    if (seg_h == 1) {
                        const v: f64 = @bitCast(f.k);
                        return @abs(v) >= 0x1p-450 and @abs(v) < std.math.inf(f64);
                    }
                    const v: f32 = @bitCast(@as(u32, @truncate(f.k)));
                    return @abs(v) >= 0x1p-40 and @abs(v) < std.math.inf(f32);
                },
                .fmov1 => {
                    if (f.h != seg_h) return false;
                    const nbit = @as(u32, 1) << @intCast(f.n);
                    if (k >= checked_start and (overwritten & nbit) == 0 and (checked & nbit) != 0) return true;
                    r = f.n;
                    rbit = nbit;
                    overwritten |= u.vwrite;
                    continue;
                },
                .fsqrt => {
                    if (f.h != seg_h) return false;
                    const nbit = @as(u32, 1) << @intCast(f.n);
                    return k >= checked_start and (overwritten & nbit) == 0 and (checked & nbit) != 0;
                },
                .fcsel, .fminmax => {
                    if (f.h != seg_h) return false;
                    const nbit = @as(u32, 1) << @intCast(f.n);
                    const mbit = @as(u32, 1) << @intCast(f.m);
                    return k >= checked_start and (overwritten & (nbit | mbit)) == 0 and (checked & nbit) != 0 and (checked & mbit) != 0;
                },
                else => return false,
            }
        }
        overwritten |= u.vwrite;
    }
    return false;
}

/// Emit one checked scalar FP op inside an active `vec.zig` scalar FP segment
/// (`e.x.vec.seg.on and e.x.vec.seg.scalar`). Updates deduplicated zero-safe factor
/// `min` and sink-only result `max` in `l_irf64`/`l_irf32 + 0..1`.
fn emitScalarSegOp(e: *Emit, f: Fast, at: At) void {
    const s = &e.x.vec.seg;
    const dbl = s.dbl;
    const fl_base: u32 = if (dbl) cm.l_irf64 else cm.l_irf32;
    const max_loc = fl_base;
    const min_loc = fl_base + 1;
    const abs_loc = fl_base + 2;
    const lvl2 = e.x.fp_level == 2;
    if (!lvl2 and (f.kind == .fmadd or (f.kind == .farith and f.op == 0))) {
        const factors: []const u8 = if (f.n == f.m) &.{f.n} else &.{ f.n, f.m };
        for (factors) |r| {
            const rbit = @as(u32, 1) << @intCast(r);
            if ((s.sc_checked_fac & rbit) != 0) continue;
            const prev_checked = s.sc_checked_fac;
            s.sc_checked_fac |= rbit;
            if (isSafeSegFactor(e.x.member, s.start, at.k, r, f.h, prev_checked)) continue;
            const unboxed_r = if (dbl) cm.isDOnly(e, r) else cm.isSOnly(e, r);
            if (dbl) e.kf(1.0) else kf32(e, 0x3f80_0000);
            if (unboxed_r) {
                e.get(cm.vloc(r));
                e.op(if (dbl) Fo.f64_abs else Fo.f32_abs);
                e.get(cm.vloc(r));
            } else {
                if (dbl) cm.getF64(e, r) else cm.getF32(e, r);
                e.tee(abs_loc);
                e.op(if (dbl) Fo.f64_abs else Fo.f32_abs);
                e.get(abs_loc);
            }
            fzero(e, dbl);
            e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
            e.op(W.select);
            if (s.sc_have_min) {
                e.get(min_loc);
                e.op(if (dbl) Fo.f64_min else Fo.f32_min);
            }
            e.set(min_loc);
            s.sc_have_min = true;
        }
    }
    switch (f.kind) {
        .farith => {
            if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
            if (dbl) cm.getF64(e, f.m) else cm.getF32(e, f.m);
            farithOp(e, f.op, dbl);
            if (f.neg) e.op(if (dbl) Fo.f64_neg else Fo.f32_neg);
        },
        .fsqrt => {
            if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
            e.op(if (dbl) Fo.f64_sqrt else Fo.f32_sqrt);
        },
        .fmadd => {
            const neg_a = (f.op & 2) != 0;
            const neg_p = ((f.op >> 1) ^ (f.op & 1)) != 0;
            const sq = f.n == f.m and ((dbl and cm.isDOnly(e, f.n)) or (!dbl and cm.isSOnly(e, f.n)));
            if (sq and (s.sc_q_reg == f.n or s.sc_q_reg != f.a)) {
                if (s.sc_q_reg == f.n) {
                    e.get(cm.l_q);
                    e.get(cm.l_q);
                } else {
                    e.get(cm.vloc(f.n));
                    e.vop(if (dbl) 0x14 else 0x13);
                    e.tee(cm.l_q);
                    e.get(cm.l_q);
                    s.sc_q_reg = f.n;
                }
            } else {
                for ([_]u8{ f.n, f.m }) |r| {
                    if (s.sc_q_reg == r) {
                        e.get(cm.l_q);
                    } else if (dbl and cm.isDOnly(e, r)) {
                        e.get(cm.vloc(r));
                        e.vop(0x14);
                    } else if (!dbl and cm.isSOnly(e, r)) {
                        e.get(cm.vloc(r));
                        e.vop(0x13);
                    } else cm.getV(e, r);
                }
            }
            if (s.sc_q_reg == f.a) {
                e.get(cm.l_q);
            } else if (dbl and cm.isDOnly(e, f.a)) {
                e.get(cm.vloc(f.a));
                e.vop(0x14);
            } else if (!dbl and cm.isSOnly(e, f.a)) {
                e.get(cm.vloc(f.a));
                e.vop(0x13);
            } else cm.getV(e, f.a);
            if (neg_a) e.vop(if (dbl) cm.S.f64x2_neg else cm.S.f32x4_neg);
            e.vop(if (dbl)
                (if (neg_p) cm.S.f64x2_relaxed_nmadd else cm.S.f64x2_relaxed_madd)
            else if (neg_p) cm.S.f32x4_relaxed_nmadd else cm.S.f32x4_relaxed_madd);
            s.sc_q_reg = 0xff;
            if (scalarFmaDeadExtract(e.x.member, at.k, s.end, f.d, f.h)) {
                e.set(cm.l_q);
                s.sc_q_reg = f.d;
                s.sc_q_k = at.k;
                s.sc_checked_fac &= ~(@as(u32, 1) << @intCast(f.d));
                return;
            }
            if (scalarFmaNextReads(e.x.member, at.k, s.end, f.d, f.h)) {
                e.tee(cm.l_q);
                s.sc_q_reg = f.d;
                s.sc_q_k = at.k;
            }
            e.vlane(if (dbl) cm.S.f64x2_extract_lane else cm.S.f32x4_extract_lane, 0);
        },
        else => unreachable,
    }
    s.sc_checked_fac &= ~(@as(u32, 1) << @intCast(f.d));
    if (scalarResultConsumed(e.x.member, at.k, s.end, f.d, f.h)) {
        e.set(cm.vloc(f.d));
        return;
    }
    e.tee(cm.vloc(f.d));
    if (!lvl2) e.op(if (dbl) Fo.f64_abs else Fo.f32_abs);
    if (s.sc_have_max) {
        e.get(max_loc);
        e.op(if (dbl) Fo.f64_max else Fo.f32_max);
    }
    e.set(max_loc);
    s.sc_have_max = true;
}

/// Emit the end-of-segment check condition (leaves i32 "failed" on stack) for a
/// `vec.zig` scalar FP segment.
pub fn emitScalarSegCheck(e: *Emit, dbl: bool, needs_min: bool, has_fma: bool) void {
    const fl_base: u32 = if (dbl) cm.l_irf64 else cm.l_irf32;
    const max_loc = fl_base;
    const min_loc = fl_base + 1;
    if (e.x.fp_level == 2) {
        e.get(max_loc);
        e.get(max_loc);
        e.op(if (dbl) Fo.f64_ne else Fo.f32_ne);
        return;
    }
    e.get(max_loc);
    if (dbl) e.kf(@bitCast(@as(u64, 0x7ff0_0000_0000_0000))) else kf32(e, 0x7f80_0000);
    e.op(if (dbl) Fo.f64_lt else Fo.f32_lt);
    if (needs_min and e.x.vec.seg.sc_have_min) {
        e.get(min_loc);
        if (dbl)
            e.kf(if (has_fma) 0x1p-450 else 0x1p-510)
        else
            kf32(e, if (has_fma) 0x2b80_0000 else 0x2080_0000);
        e.op(if (dbl) Fo.f64_ge else Fo.f32_ge);
        e.op(W.i32_and);
    }
    e.op(W.i32_eqz);
}

/// Helper: store unboxed scalar `f64`/`f32` value on top of stack into `vloc(d)`
/// and optionally fold into `max_loc`.
fn storeRunScalar(e: *Emit, d: u8, dbl: bool, track_max: bool, max_loc: u32, have_max: *bool, lvl2: bool) void {
    if (!track_max) {
        e.set(cm.vloc(d));
        return;
    }
    e.tee(cm.vloc(d));
    if (!lvl2) e.op(if (dbl) Fo.f64_abs else Fo.f32_abs);
    if (have_max.*) {
        e.get(max_loc);
        e.op(if (dbl) Fo.f64_max else Fo.f32_max);
    }
    e.set(max_loc);
    have_max.* = true;
}

/// Under `--fast-fp` (`fp_level == 3`) with host FMA and `cm.l_q` mapped,
/// chain contiguous same-precision `.fmadd` ops so unboxed `d_only`/`s_only`
/// accumulators stay in `cm.l_q` across steps (including interleaved 2-acc
/// chains), eliminating intermediate `extract_lane` + `set(vloc)` + `splat`.
fn emitFastFmaRun(e: *Emit, first: Fast, at: At) bool {
    if (!e.simd or !jc.fma_ok or !e.x.fp_checked or e.x.fp_level != 3) return false;
    if (!e.x.lm.active or e.x.lm.map[cm.l_q] == 0xffff) return false;
    const dbl = first.h == 1;
    var run: [32]Fast = undefined;
    var count: usize = 0;
    var has_unboxed = false;
    for (e.x.member[at.k..]) |o| {
        if (count == run.len or o.h != .generic) break;
        const f = if (count == 0) first else decode(o.aux()) orelse break;
        if (f.kind != .fmadd or f.h != first.h) break;
        if (if (dbl) cm.isDOnly(e, f.d) else cm.isSOnly(e, f.d)) has_unboxed = true;
        run[count] = f;
        count += 1;
    }
    if (count < 2 or !has_unboxed) return false;

    e.x.scalar_end = at.k + count;
    if (e.x.vec.seg.end < at.k + count) e.x.vec.seg.end = at.k + count;
    var q_reg: u8 = 0xff;
    var q_dead = false;
    for (run[0..count], 0..) |f, ri| {
        const neg_a = (f.op & 2) != 0;
        const neg_p = ((f.op >> 1) ^ (f.op & 1)) != 0;
        const d_unboxed = if (dbl) cm.isDOnly(e, f.d) else cm.isSOnly(e, f.d);
        const sq = f.n == f.m and (if (dbl) cm.isDOnly(e, f.n) else cm.isSOnly(e, f.n));
        if (sq and (q_reg == f.n or (!q_dead and q_reg != f.a))) {
            if (q_reg == f.n) {
                e.get(cm.l_q);
                e.get(cm.l_q);
            } else {
                e.get(cm.vloc(f.n));
                e.vop(if (dbl) 0x14 else 0x13);
                e.tee(cm.l_q);
                e.get(cm.l_q);
                q_reg = f.n;
            }
        } else {
            for ([_]u8{ f.n, f.m }) |r| {
                if (q_reg == r) {
                    e.get(cm.l_q);
                } else if (dbl and cm.isDOnly(e, r)) {
                    e.get(cm.vloc(r));
                    e.vop(0x14);
                } else if (!dbl and cm.isSOnly(e, r)) {
                    e.get(cm.vloc(r));
                    e.vop(0x13);
                } else cm.getV(e, r);
            }
        }
        if (q_reg == f.a) {
            e.get(cm.l_q);
        } else if (dbl and cm.isDOnly(e, f.a)) {
            e.get(cm.vloc(f.a));
            e.vop(0x14);
        } else if (!dbl and cm.isSOnly(e, f.a)) {
            e.get(cm.vloc(f.a));
            e.vop(0x13);
        } else cm.getV(e, f.a);
        if (neg_a) e.vop(if (dbl) cm.S.f64x2_neg else cm.S.f32x4_neg);
        e.vop(if (dbl)
            (if (neg_p) cm.S.f64x2_relaxed_nmadd else cm.S.f64x2_relaxed_madd)
        else if (neg_p) cm.S.f32x4_relaxed_nmadd else cm.S.f32x4_relaxed_madd);

        if (q_reg == f.d or (q_dead and q_reg == f.a)) {
            q_reg = 0xff;
            q_dead = false;
        }
        if (d_unboxed) {
            if (!q_dead and scalarFmaDeadExtractAny(e.x.member, at.k + ri, at.k + count, f.d, first.h)) {
                e.set(cm.l_q);
                q_reg = f.d;
                q_dead = true;
                continue;
            }
            if (!q_dead and scalarFmaNextReads(e.x.member, at.k + ri, at.k + count, f.d, first.h)) {
                e.tee(cm.l_q);
                q_reg = f.d;
            }
            e.vlane(if (dbl) cm.S.f64x2_extract_lane else cm.S.f32x4_extract_lane, 0);
            e.set(cm.vloc(f.d));
        } else {
            if (!deadUpperLane(e.x.member, at.k + ri, f.d, dbl)) {
                k128(e, if (dbl) ~@as(u64, 0) else 0xffff_ffff, 0);
                e.vop(cm.S.v128_and);
            }
            cm.setV(e, f.d);
        }
    }
    std.debug.assert(!q_dead);
    return true;
}

/// Batch a contiguous run of >= 2 scalar FP arithmetic / FMADD / FMINMAX ops
/// (all same precision `f64` or `f32`, writing unboxed `d_only`/`s_only` regs,
/// bridging pure `.fmov1`/`.fimm`/`.from_x`/`.fcsel`/`.cvtf`/`.movi`, plus
/// `FDIV` at `fp_level == 2` and widening `FCVT Dd, Sn` in `f64` runs) behind
/// an FP entry check (`fp_checked and !fp_calls`) with ONE end-of-run check
/// and register rollback on failure.
fn emitFpScalarRun(e: *Emit, first: Fast, at: At) bool {
    if (!e.simd or !e.x.fp_checked or e.x.fp_calls or e.x.fp_level == 3) return false;
    const run_h: u8 = if (first.kind == .fcvt and first.h == 0) 1 else first.h;
    const dbl = run_h == 1;
    const fl_base: u32 = if (dbl) cm.l_irf64 else cm.l_irf32;
    if (!e.x.lm.active or e.x.lm.map[fl_base + 7] == 0xffff) return false;
    const max_loc = fl_base;
    const min_loc = fl_base + 1;
    const abs_loc = fl_base + 2;
    const save_base = fl_base + 3; // 5 unboxed save slots (fl_base + 3..7)

    var run: [32]Fast = undefined;
    var count: usize = 0;
    var fp_ops: usize = 0;
    var saved_sc: [5]u8 = undefined;
    var n_saved_sc: usize = 0;
    var saved_mask: u32 = 0;
    var needs_min = false;
    var has_fma = false;
    var sim_checked: u32 = 0;
    var n_fac_checks: usize = 0;
    const lvl2 = e.x.fp_level == 2;

    for (e.x.member[at.k..], at.k..) |o, cur_k| {
        if (count == run.len or o.h != .generic) break;
        const f = if (count == 0) first else decode(o.aux()) orelse break;
        const unboxed_d = if (dbl) cm.isDOnly(e, f.d) else cm.isSOnly(e, f.d);
        if (!unboxed_d) break;
        const is_checked_op = switch (f.kind) {
            .farith => if (f.h != run_h or (!lvl2 and f.op == 1)) break else true, // FADD/FSUB/FMUL/FNMUL (+ FDIV at lvl2)
            .fsqrt => if (f.h != run_h) break else true,
            .fmadd => if (f.h != run_h or !jc.fma_ok) break else true,
            .fminmax => if (f.h != run_h) break else true,
            .fcvt => if (dbl and f.h == 0) true else break, // widening FCVT Dd, Sn
            .fmov1, .fimm, .fcsel => if (f.h != run_h) break else false,
            .from_x => if ((dbl and f.mask == ~@as(u64, 0)) or (!dbl and f.mask == 0xffff_ffff)) false else break,
            .cvtf => if (f.vr or f.h != run_h) break else false,
            .movi => if (!f.q and f.k == 0) false else break,
            else => break,
        };
        const dbit = @as(u32, 1) << @intCast(f.d);
        if ((saved_mask & dbit) == 0) {
            if (n_saved_sc == saved_sc.len) break;
            saved_sc[n_saved_sc] = f.d;
            n_saved_sc += 1;
            saved_mask |= dbit;
        }
        if (is_checked_op) {
            fp_ops += 1;
            if (f.kind == .fmadd) {
                needs_min = true;
                has_fma = true;
            } else if (f.kind == .farith and f.op == 0) {
                needs_min = true;
            }
            if (!lvl2 and (f.kind == .fmadd or (f.kind == .farith and f.op == 0))) {
                const factors: []const u8 = if (f.n == f.m) &.{f.n} else &.{ f.n, f.m };
                for (factors) |r| {
                    const rbit = @as(u32, 1) << @intCast(r);
                    if ((sim_checked & rbit) != 0) continue;
                    const prev = sim_checked;
                    sim_checked |= rbit;
                    if (!isSafeSegFactor(e.x.member, at.k, cur_k, r, run_h, prev)) {
                        n_fac_checks += 1;
                    }
                }
            }
        }
        // Track provably-safe destinations for accurate factor-check estimation.
        switch (f.kind) {
            .fimm, .movi => sim_checked |= dbit,
            .cvtf => if (dbl or f.fbits <= 40) {
                sim_checked |= dbit;
            } else {
                sim_checked &= ~dbit;
            },
            .fmov1 => if ((sim_checked & (@as(u32, 1) << @intCast(f.n))) != 0) {
                sim_checked |= dbit;
            } else {
                sim_checked &= ~dbit;
            },
            .fcsel, .fminmax => if ((sim_checked & (@as(u32, 1) << @intCast(f.n))) != 0 and (sim_checked & (@as(u32, 1) << @intCast(f.m))) != 0) {
                sim_checked |= dbit;
            } else {
                sim_checked &= ~dbit;
            },
            else => sim_checked &= ~dbit,
        }
        run[count] = f;
        count += 1;
    }
    // Trim trailing pure/bridged ops so the last op in the run is always checked.
    while (count > 0) {
        const lk = run[count - 1].kind;
        if (lk == .farith or lk == .fsqrt or lk == .fmadd or lk == .fminmax or lk == .fcvt) break;
        count -= 1;
    }
    if (fp_ops < 2) return false;
    // At level 1 with mul/fma factor checks, only batch 2-op runs when <= 1
    // runtime factor check is needed (e.g. FMUL(x,const)+FADD, FMUL(x,x)+FADD,
    // FSQRT(x)+FMADD with constant); 2+ runtime `nz_abs` factor checks on a
    // 2-op run add more FP-port pressure than 2 per-op checks.
    if (e.x.fp_level == 1 and needs_min and fp_ops == 2 and n_fac_checks > 1) return false;

    // Recompute exact saved regs after trailing trim.
    n_saved_sc = 0;
    saved_mask = 0;
    for (run[0..count]) |f| {
        const dbit = @as(u32, 1) << @intCast(f.d);
        if ((saved_mask & dbit) == 0) {
            saved_sc[n_saved_sc] = f.d;
            n_saved_sc += 1;
            saved_mask |= dbit;
        }
    }

    e.x.scalar_end = at.k + count;
    if (e.x.vec.seg.end < at.k + count) e.x.vec.seg.end = at.k + count;
    // Save pre-run values of all overwritten FP regs for exact rollback on failure.
    for (saved_sc[0..n_saved_sc], 0..) |r, idx| {
        e.get(cm.vloc(r));
        e.set(save_base + @as(u32, @intCast(idx)));
    }

    var have_max = false;
    var have_min = false;
    var checked_factors: u32 = 0;
    var q_reg: u8 = 0xff;
    var q_dead = false;
    for (run[0..count], 0..) |f, ri| {
        const dbit = @as(u32, 1) << @intCast(f.d);
        // At level 1, check each distinct unchecked factor of FMUL/FNMUL/FMADD once
        // (before any overwrite of f.d): nz_abs(x) = (x == 0.0) ? 1.0 : |x|.
        if (!lvl2 and (f.kind == .fmadd or (f.kind == .farith and f.op == 0))) {
            const factors: []const u8 = if (f.n == f.m) &.{f.n} else &.{ f.n, f.m };
            for (factors) |r| {
                const rbit = @as(u32, 1) << @intCast(r);
                if ((checked_factors & rbit) != 0) continue;
                const prev_checked = checked_factors;
                checked_factors |= rbit;
                if (isSafeSegFactor(e.x.member, at.k, at.k + ri, r, run_h, prev_checked)) continue;
                const unboxed_r = if (dbl) cm.isDOnly(e, r) else cm.isSOnly(e, r);
                if (dbl) e.kf(1.0) else kf32(e, 0x3f80_0000);
                if (unboxed_r) {
                    e.get(cm.vloc(r));
                    e.op(if (dbl) Fo.f64_abs else Fo.f32_abs);
                    e.get(cm.vloc(r));
                } else {
                    if (dbl) cm.getF64(e, r) else cm.getF32(e, r);
                    e.tee(abs_loc);
                    e.op(if (dbl) Fo.f64_abs else Fo.f32_abs);
                    e.get(abs_loc);
                }
                fzero(e, dbl);
                e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
                e.op(W.select);
                if (have_min) {
                    e.get(min_loc);
                    e.op(if (dbl) Fo.f64_min else Fo.f32_min);
                }
                e.set(min_loc);
                have_min = true;
            }
        }
        switch (f.kind) {
            .fmov1 => {
                if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
                switch (f.op) {
                    1 => e.op(if (dbl) Fo.f64_abs else Fo.f32_abs),
                    2 => e.op(if (dbl) Fo.f64_neg else Fo.f32_neg),
                    else => {},
                }
                e.set(cm.vloc(f.d));
                if (q_reg == f.d) q_reg = 0xff;
                if ((checked_factors & (@as(u32, 1) << @intCast(f.n))) != 0)
                    checked_factors |= dbit
                else
                    checked_factors &= ~dbit;
                continue;
            },
            .fimm => {
                if (dbl) e.kf(@bitCast(f.k)) else kf32(e, @truncate(f.k));
                e.set(cm.vloc(f.d));
                if (q_reg == f.d) q_reg = 0xff;
                checked_factors |= dbit;
                continue;
            },
            .movi => {
                fzero(e, dbl);
                e.set(cm.vloc(f.d));
                if (q_reg == f.d) q_reg = 0xff;
                checked_factors |= dbit;
                continue;
            },
            .from_x => {
                cm.get(e, xs(f.n));
                if (dbl) {
                    e.op(Fo.f64_reinterpret);
                } else {
                    e.op(W.i32_wrap);
                    e.op(Fo.f32_reinterpret);
                }
                e.set(cm.vloc(f.d));
                if (q_reg == f.d) q_reg = 0xff;
                checked_factors &= ~dbit;
                continue;
            },
            .fcsel => {
                if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
                if (dbl) cm.getF64(e, f.m) else cm.getF32(e, f.m);
                alu.cond(e, @intCast(f.k));
                e.op(W.select);
                e.set(cm.vloc(f.d));
                if (q_reg == f.d) q_reg = 0xff;
                if ((checked_factors & (@as(u32, 1) << @intCast(f.n))) != 0 and (checked_factors & (@as(u32, 1) << @intCast(f.m))) != 0)
                    checked_factors |= dbit
                else
                    checked_factors &= ~dbit;
                continue;
            },
            .cvtf => {
                cm.get(e, xs(f.n));
                if (!f.q) {
                    e.op(W.i32_wrap);
                    e.op(if (dbl)
                        (if (f.op == 1) Fo.f64_convert_i32_u else Fo.f64_convert_i32_s)
                    else if (f.op == 1) Fo.f32_convert_i32_u else Fo.f32_convert_i32_s);
                } else {
                    e.op(if (dbl)
                        (if (f.op == 1) Fo.f64_convert_i64_u else Fo.f64_convert_i64_s)
                    else if (f.op == 1) Fo.f32_convert_i64_u else Fo.f32_convert_i64_s);
                }
                if (f.fbits != 0) {
                    if (dbl) e.kf(@bitCast(@as(u64, 1023 - @as(u64, f.fbits)) << 52)) else kf32(e, @as(u32, 127 - @as(u32, f.fbits)) << 23);
                    fop(e, dbl, Fo.f64_mul, Fo.f32_mul);
                }
                e.set(cm.vloc(f.d));
                if (q_reg == f.d) q_reg = 0xff;
                if (dbl or f.fbits <= 40)
                    checked_factors |= dbit
                else
                    checked_factors &= ~dbit;
                continue;
            },
            .fcvt => {
                // Widening FCVT Dd, Sn (FZ=0): exact for all non-NaNs; NaN propagates to max_loc.
                cm.getF32(e, f.n);
                e.op(Fo.f64_promote);
                if (q_reg == f.d) q_reg = 0xff;
                checked_factors &= ~dbit;
                const track = !scalarResultConsumedOpt(e.x.member, at.k + ri, at.k + count, f.d, run_h, lvl2);
                storeRunScalar(e, f.d, true, track, max_loc, &have_max, lvl2);
                continue;
            },
            .fminmax => {
                if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
                if (dbl) cm.getF64(e, f.m) else cm.getF32(e, f.m);
                fop(e, dbl, if (f.op & 1 != 0) Fo.f64_min else Fo.f64_max, if (f.op & 1 != 0) Fo.f32_min else Fo.f32_max);
                if (q_reg == f.d) q_reg = 0xff;
                const track = !scalarResultConsumedOpt(e.x.member, at.k + ri, at.k + count, f.d, run_h, lvl2);
                storeRunScalar(e, f.d, dbl, track, max_loc, &have_max, lvl2);
                if ((checked_factors & (@as(u32, 1) << @intCast(f.n))) != 0 and (checked_factors & (@as(u32, 1) << @intCast(f.m))) != 0)
                    checked_factors |= dbit
                else
                    checked_factors &= ~dbit;
                continue;
            },
            .farith => {
                if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
                if (dbl) cm.getF64(e, f.m) else cm.getF32(e, f.m);
                farithOp(e, f.op, dbl);
                if (f.neg) e.op(if (dbl) Fo.f64_neg else Fo.f32_neg);
                if (q_reg == f.d) q_reg = 0xff;
                checked_factors &= ~dbit;
                const track = !scalarResultConsumedOpt(e.x.member, at.k + ri, at.k + count, f.d, run_h, lvl2);
                storeRunScalar(e, f.d, dbl, track, max_loc, &have_max, lvl2);
                continue;
            },
            .fsqrt => {
                if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
                e.op(if (dbl) Fo.f64_sqrt else Fo.f32_sqrt);
                if (q_reg == f.d) q_reg = 0xff;
                checked_factors &= ~dbit;
                const track = !scalarResultConsumedOpt(e.x.member, at.k + ri, at.k + count, f.d, run_h, lvl2);
                storeRunScalar(e, f.d, dbl, track, max_loc, &have_max, lvl2);
                continue;
            },
            .fmadd => {
                const neg_a = (f.op & 2) != 0;
                const neg_p = ((f.op >> 1) ^ (f.op & 1)) != 0;
                const sq = f.n == f.m and ((dbl and cm.isDOnly(e, f.n)) or (!dbl and cm.isSOnly(e, f.n)));
                if (sq and (q_reg == f.n or (!q_dead and q_reg != f.a))) {
                    if (q_reg == f.n) {
                        e.get(cm.l_q);
                        e.get(cm.l_q);
                    } else {
                        e.get(cm.vloc(f.n));
                        e.vop(if (dbl) 0x14 else 0x13); // f64x2/f32x4.splat
                        e.tee(cm.l_q);
                        e.get(cm.l_q);
                        q_reg = f.n;
                    }
                } else {
                    for ([_]u8{ f.n, f.m }) |r| {
                        if (q_reg == r) {
                            e.get(cm.l_q);
                        } else if (dbl and cm.isDOnly(e, r)) {
                            e.get(cm.vloc(r));
                            e.vop(0x14);
                        } else if (!dbl and cm.isSOnly(e, r)) {
                            e.get(cm.vloc(r));
                            e.vop(0x13);
                        } else cm.getV(e, r);
                    }
                }
                if (q_reg == f.a) {
                    e.get(cm.l_q);
                } else if (dbl and cm.isDOnly(e, f.a)) {
                    e.get(cm.vloc(f.a));
                    e.vop(0x14);
                } else if (!dbl and cm.isSOnly(e, f.a)) {
                    e.get(cm.vloc(f.a));
                    e.vop(0x13);
                } else cm.getV(e, f.a);
                if (neg_a) e.vop(if (dbl) cm.S.f64x2_neg else cm.S.f32x4_neg);
                e.vop(if (dbl)
                    (if (neg_p) cm.S.f64x2_relaxed_nmadd else cm.S.f64x2_relaxed_madd)
                else if (neg_p) cm.S.f32x4_relaxed_nmadd else cm.S.f32x4_relaxed_madd);
                if (q_reg == f.d or (q_dead and q_reg == f.a)) {
                    q_reg = 0xff;
                    q_dead = false;
                }
                checked_factors &= ~dbit;
                if (!q_dead and scalarFmaDeadExtractAny(e.x.member, at.k + ri, at.k + count, f.d, run_h)) {
                    e.set(cm.l_q);
                    q_reg = f.d;
                    q_dead = true;
                    continue;
                }
                if (!q_dead and scalarFmaNextReads(e.x.member, at.k + ri, at.k + count, f.d, run_h)) {
                    e.tee(cm.l_q);
                    q_reg = f.d;
                }
                e.vlane(if (dbl) cm.S.f64x2_extract_lane else cm.S.f32x4_extract_lane, 0);
                const track = !scalarResultConsumedOpt(e.x.member, at.k + ri, at.k + count, f.d, run_h, lvl2);
                storeRunScalar(e, f.d, dbl, track, max_loc, &have_max, lvl2);
                continue;
            },
            else => unreachable,
        }
    }
    std.debug.assert(!q_dead);

    // Single end-of-run check!
    if (lvl2) {
        e.get(max_loc);
        e.get(max_loc);
        e.op(if (dbl) Fo.f64_ne else Fo.f32_ne);
    } else {
        e.get(max_loc);
        if (dbl) e.kf(@bitCast(@as(u64, 0x7ff0_0000_0000_0000))) else kf32(e, 0x7f80_0000); // +Inf
        e.op(if (dbl) Fo.f64_lt else Fo.f32_lt);
        if (have_min) {
            e.get(min_loc);
            if (dbl)
                e.kf(if (has_fma) 0x1p-450 else 0x1p-510)
            else
                kf32(e, if (has_fma) 0x2b80_0000 else 0x2080_0000); // 2^-40 / 2^-62
            e.op(if (dbl) Fo.f64_ge else Fo.f32_ge);
            e.op(W.i32_and);
        }
        e.op(W.i32_eqz);
    }
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    for (saved_sc[0..n_saved_sc], 0..) |r, idx| {
        e.get(save_base + @as(u32, @intCast(idx)));
        e.set(cm.vloc(r));
    }
    e.handBackFpFail(at.k, at.pc);
    e.close();
    return true;
}

/// Emit a pure run of >= 2 scalar `FMIN`/`FMAX`/`FMINNM`/`FMAXNM` (same
/// precision) or >= 2 scalar `FCVT Dd, Sn` widening conversions behind ONE
/// combined non-NaN live-in check (+ ONE `fzClear` check when `!fp_checked`).
/// Also handles mixed `FCVT` + `FMIN`/`FMAX` runs of >= 2 ops (converting
/// through exact binary32 values when all inputs are representable as binary32).
fn emitRangeRun(e: *Emit, first: Fast, at: At) bool {
    if (e.x.fp_checked and e.x.fp_level == 3) return false;
    var run: [cm.n_u]Fast = undefined;
    var count: usize = 0;
    var conversions: usize = 0;
    var writes: u32 = 0;
    var doubles: u32 = 0;
    var single_in: u32 = 0;
    var double_in: u32 = 0;
    var same_h = true;
    var all_widen = true;
    var raw_dep = false;
    for (e.x.member[at.k..]) |o| {
        if (count == run.len or o.h != .generic) break;
        const f = if (count == 0) first else decode(o.aux()) orelse break;
        if (f.kind != .fcvt and f.kind != .fminmax) break;
        const inputs = (@as(u32, 1) << @intCast(f.n)) | (if (f.kind == .fminmax) @as(u32, 1) << @intCast(f.m) else 0);
        const dbl = f.h == 1;
        if (inputs & writes & (if (dbl) ~doubles else doubles) != 0) break;
        if (inputs & writes != 0) raw_dep = true;
        if (f.h != first.h) same_h = false;
        if (f.kind != .fcvt or f.h != 0) all_widen = false;
        if (dbl) double_in |= inputs & ~writes else single_in |= inputs & ~writes;
        const d = @as(u32, 1) << @intCast(f.d);
        writes |= d;
        if (dbl != (f.kind == .fcvt)) doubles |= d else doubles &= ~d;
        conversions += @intFromBool(f.kind == .fcvt);
        run[count] = f;
        count += 1;
    }
    if (count < 2) return false;

    // Case 1: Pure same-precision FMIN/FMAX/FMINNM/FMAXNM run (no demote needed!).
    if (conversions == 0 and same_h) {
        const dbl = first.h == 1;
        e.x.scalar_end = at.k + count;
        if (e.x.vec.seg.end < at.k + count) e.x.vec.seg.end = at.k + count;
        var mask = if (dbl) double_in else single_in;
        var first_chk = true;
        while (mask != 0) : (mask &= mask - 1) {
            const r: u8 = @intCast(@ctz(mask));
            fp(e, r, dbl);
            fp(e, r, dbl);
            e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
            if (!first_chk) e.op(W.i32_and);
            first_chk = false;
        }
        if (!e.x.fp_checked) {
            fzClear(e);
            if (!first_chk) e.op(W.i32_and);
        }
        e.op(W.i32_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        for (run[0..count], 0..) |f, i| {
            var next = at;
            next.k += i;
            next.pc +%= 4 * i;
            fpFast(e, f, next);
        }
        e.op(W.@"else");
        for (run[0..count]) |f| {
            const unboxed_d = if (dbl) cm.isDOnly(e, f.d) else cm.isSOnly(e, f.d);
            if (e.simd and !unboxed_d) k128(e, 0, 0);
            fp(e, f.n, dbl);
            fp(e, f.m, dbl);
            fop(e, dbl, if (f.op & 1 != 0) Fo.f64_min else Fo.f64_max, if (f.op & 1 != 0) Fo.f32_min else Fo.f32_max);
            if (unboxed_d) {
                e.set(cm.vloc(f.d));
            } else if (e.simd) {
                e.vlane(if (dbl) cm.S.f64x2_replace_lane else cm.S.f32x4_replace_lane, 0);
                cm.setV(e, f.d);
            } else {
                if (dbl) e.op(Fo.i64_reinterpret) else {
                    e.op(Fo.i32_reinterpret);
                    e.op(W.i64_ext_u);
                }
                cm.setScalar(e, vlo(f.d));
            }
        }
        e.close();
        return true;
    }

    // Case 2: Pure FCVT Dd, Sn widening run (independent sources, exact for all non-NaNs when FZ=0).
    if (conversions == count and all_widen and !raw_dep) {
        e.x.scalar_end = at.k + count;
        if (e.x.vec.seg.end < at.k + count) e.x.vec.seg.end = at.k + count;
        var mask = single_in;
        var first_chk = true;
        while (mask != 0) : (mask &= mask - 1) {
            const r: u8 = @intCast(@ctz(mask));
            fp(e, r, false);
            fp(e, r, false);
            e.op(Fo.f32_eq);
            if (!first_chk) e.op(W.i32_and);
            first_chk = false;
        }
        if (!e.x.fp_checked) {
            fzClear(e);
            if (!first_chk) e.op(W.i32_and);
        }
        e.op(W.i32_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        for (run[0..count], 0..) |f, i| {
            var next = at;
            next.k += i;
            next.pc +%= 4 * i;
            fpFast(e, f, next);
        }
        e.op(W.@"else");
        for (run[0..count]) |f| {
            if (cm.isDOnly(e, f.d)) {
                fp(e, f.n, false);
                e.op(Fo.f64_promote);
                e.set(cm.vloc(f.d));
            } else if (e.simd) {
                k128(e, 0, 0);
                fp(e, f.n, false);
                e.op(Fo.f64_promote);
                e.vlane(cm.S.f64x2_replace_lane, 0);
                cm.setV(e, f.d);
            } else {
                fp(e, f.n, false);
                e.op(Fo.f64_promote);
                e.op(Fo.i64_reinterpret);
                cm.setScalar(e, vlo(f.d));
            }
        }
        e.close();
        return true;
    }

    // Case 3: Mixed FCVT + FMIN/FMAX run (>= 2 ops).
    if (conversions == 0 or conversions == count) return false;
    e.x.scalar_end = at.k + count;
    if (e.x.vec.seg.end < at.k + count) e.x.vec.seg.end = at.k + count;
    e.k32(1);
    inline for (.{ false, true }) |dbl| {
        var mask = if (dbl) double_in else single_in;
        while (mask != 0) : (mask &= mask - 1) {
            const r: u8 = @intCast(@ctz(mask));
            fp(e, r, dbl);
            if (dbl) e.op(Fo.f32_demote);
            popF(e, cm.l_t, false);
            // The allowed single exponents lie strictly inside the normal
            // range (plus signed zeros). This conservative bound is enough.
            inRangeOrZero(e, cm.l_t, false);
            if (dbl) {
                pushSD(e, cm.l_t);
                fp(e, r, true);
                e.op(W.f64_eq);
                e.op(W.i32_and);
            }
            e.op(W.i32_and);
        }
    }
    e.open(W.@"if", W.void_t);
    // Conversions of the proven inputs are exact. Track their binary32
    // values, only materialising the architectural width on the last write.
    var values: [32]?RangeValue = @splat(null);
    for (run[0..count], 0..) |f, i| {
        const dbl = f.h == 1;
        const n = RangeValue.source(&values, f.n, dbl);
        if (f.kind == .fcvt) {
            values[f.d] = n;
        } else {
            n.push(e);
            RangeValue.source(&values, f.m, dbl).push(e);
            e.op(if (f.op & 1 != 0) Fo.f32_min else Fo.f32_max);
            const local = cm.l_u + @as(u32, @intCast(i));
            popF(e, local, false);
            values[f.d] = .{ .scratch = local };
        }
    }
    // Stage all results before writing back an original input register.
    var outputs = writes;
    while (outputs != 0) : (outputs &= outputs - 1) {
        const d = @ctz(outputs);
        values[d].?.push(e);
        if ((doubles >> @intCast(d)) & 1 != 0) {
            e.op(Fo.f64_promote);
            if (!cm.isDOnly(e, @intCast(d))) e.op(Fo.i64_reinterpret);
        } else if (!cm.isSOnly(e, @intCast(d))) {
            e.op(Fo.i32_reinterpret);
            e.op(W.i64_ext_u);
        }
    }
    while (writes != 0) {
        const d: u5 = @intCast(31 - @clz(writes));
        const is_d = (doubles >> d) & 1 != 0;
        if ((is_d and cm.isDOnly(e, d)) or (!is_d and cm.isSOnly(e, d))) {
            e.set(cm.vloc(d));
        } else {
            cm.setScalar(e, vlo(d));
        }
        writes &= ~(@as(u32, 1) << d);
    }
    e.op(W.@"else");
    for (run[0..count], 0..) |f, i| {
        var next = at;
        next.k += i;
        next.pc +%= 4 * i;
        fpFast(e, f, next);
    }
    e.close();
    return true;
}

/// The cold path of FADD and FSUB (FPSR.IXC clear, or a zero result):
/// a zero sum under RMode=nearest and FZ=0 is always exact (no flags);
/// anything else (IXC clear, tiny/Inf/NaN, FZ/RMode) calls fpSlow.
fn pushRegF(e: *Emit, r: u8, dbl: bool, scratch: u32) void {
    if (e.simd) {
        if (dbl) cm.getF64(e, r) else cm.getF32(e, r);
    } else {
        pushF(e, srcLocal(e, vlo(r), scratch), dbl);
    }
}

/// Push i32 "local l (raw IEEE bits) has biased exponent in [54..2046] (f64)
/// or [25..254] (f32)": finite and large enough that any non-zero rounding
/// error `a*b - fl(a*b)` is >= min_subnormal so `fma(a, b, -fl(a*b))` cannot
/// underflow to 0.
fn inMulExactRange(e: *Emit, l: u32, dbl: bool) void {
    if (dbl) {
        e.get(l);
        e.k64(1);
        e.op(W.i64_shl);
        e.k64(@as(u64, 54) << 53);
        e.op(W.i64_sub);
        e.k64(@as(u64, 2047 - 54) << 53);
        e.op(W.i64_lt_u);
    } else {
        e.get(l);
        e.op(W.i32_wrap);
        e.k32(1);
        e.op(W.i32_shl);
        e.k32(@bitCast(@as(u32, 25 << 24)));
        e.op(W.i32_sub);
        e.k32(@bitCast(@as(u32, (255 - 25) << 24)));
        e.op(W.i32_lt_u);
    }
}

/// Push i32 "fma(a, b, -p_raw) == 0.0" purely on the Wasm operand stack
/// (never touches `cm.l_q` or `cm.l_irf*`, requires `e.simd and jc.fma_ok`).
fn emitFmaMulErrZero(e: *Emit, rn: u8, rm: u8, lp: u32, dbl: bool) void {
    if (dbl) {
        cm.getF64(e, rn);
        e.vop(0x14); // f64x2.splat
        cm.getF64(e, rm);
        e.vop(0x14);
        pushF(e, lp, true);
        e.op(Fo.f64_neg);
        e.vop(0x14);
        e.vop(cm.S.f64x2_relaxed_madd);
        e.vlane(cm.S.f64x2_extract_lane, 0);
        e.kf(0.0);
        e.op(Fo.f64_eq);
    } else {
        cm.getF32(e, rn);
        e.vop(0x13); // f32x4.splat
        cm.getF32(e, rm);
        e.vop(0x13);
        pushF(e, lp, false);
        e.op(Fo.f32_neg);
        e.vop(0x13);
        e.vop(cm.S.f32x4_relaxed_madd);
        e.vlane(cm.S.f32x4_extract_lane, 0);
        f32zero(e);
        e.op(Fo.f32_eq);
    }
}

noinline fn coldAddSub(e: *Emit, f: Fast, at: At, dbl: bool) void {
    const t0 = cm.l_t;
    const t4 = cm.l_t + 4;
    const t5 = cm.l_t + 5;
    const t7 = cm.l_t + 7;
    // With default FPCR (`RMode=0, FZ=0`) and `FPSR.IXC == 0`:
    // - An exact zero (`r == ±0.0`) never underflows for add/sub with gradual underflow.
    // - A normal `inRange(r)` result is 100% exact over R iff:
    //     FADD: fl(r - a) == b && fl(r - b) == a
    //     FSUB: fl(r + b) == a && fl(a - r) == b  (Sterbenz's Lemma).
    fastFrom(e, t7);
    e.open(W.@"if", W.void_t);
    isZero(e, t0, dbl);
    e.open(W.@"if", W.void_t);
    e.get(t0);
    cm.setScalar(e, vlo(f.d));
    e.op(W.@"else");
    inRange(e, t0, dbl);
    e.open(W.@"if", W.void_t);
    if (f.op == 2) {
        // FADD: (r - a == b) && (r - b == a)
        pushF(e, t0, dbl);
        pushRegF(e, f.n, dbl, t4);
        fop(e, dbl, Fo.f64_sub, Fo.f32_sub);
        pushRegF(e, f.m, dbl, t5);
        fop(e, dbl, Fo.f64_eq, Fo.f32_eq);
        pushF(e, t0, dbl);
        pushRegF(e, f.m, dbl, t5);
        fop(e, dbl, Fo.f64_sub, Fo.f32_sub);
        pushRegF(e, f.n, dbl, t4);
        fop(e, dbl, Fo.f64_eq, Fo.f32_eq);
        e.op(W.i32_and);
    } else {
        // FSUB: (r + b == a) && (a - r == b)
        pushF(e, t0, dbl);
        pushRegF(e, f.m, dbl, t5);
        fop(e, dbl, Fo.f64_add, Fo.f32_add);
        pushRegF(e, f.n, dbl, t4);
        fop(e, dbl, Fo.f64_eq, Fo.f32_eq);
        pushRegF(e, f.n, dbl, t4);
        pushF(e, t0, dbl);
        fop(e, dbl, Fo.f64_sub, Fo.f32_sub);
        pushRegF(e, f.m, dbl, t5);
        fop(e, dbl, Fo.f64_eq, Fo.f32_eq);
        e.op(W.i32_and);
    }
    e.open(W.@"if", W.void_t);
    e.get(t0);
    cm.setScalar(e, vlo(f.d));
    e.op(W.@"else");
    fpSlow(e, f, at);
    e.close();
    e.op(W.@"else");
    fpSlow(e, f, at);
    e.close();
    e.close();
    e.op(W.@"else");
    fpSlow(e, f, at);
    e.close();
}

/// Flip the sign of lane 0 of the v128 on the stack (FNMUL).
fn negLane0(e: *Emit, dbl: bool) void {
    e.vop(cm.S.v128_const);
    const sign: u64 = if (dbl) 1 << 63 else 1 << 31;
    for (0..8) |i| e.op(@truncate(sign >> @intCast(8 * i)));
    for (0..8) |_| e.op(0);
    e.vop(cm.S.v128_xor);
}

/// fpFast for FADD, FSUB, FMUL, FNMUL, FDIV and FSQRT with SIMD: the
/// operands come from the V registers' v128 locals as f64/f32 lanes and
/// the result goes back as a v128, so that a chain of FP ops does not move
/// each value through i64 locals. The guard and the cold paths read the
/// result's bits (t0) and, on the cold path, the operands' (ln, lm), as in
/// fpFast.
const fp_domain_table = [_]FastEmitFn{
    &fpDomainDOnly,
    &fpDomainSOnly,
    &fpDomainVec,
};

fn fpDomain(e: *Emit, f: Fast, at: At) void {
    const dbl = f.h == 1;
    const idx: usize = if (dbl and cm.isDOnly(e, f.d)) 0 else if (!dbl and cm.isSOnly(e, f.d)) 1 else 2;
    fp_domain_table[idx](e, f, at);
}

fn fpDomainDOnly(e: *Emit, f: Fast, at: At) void {
    const t0 = cm.l_t;
    const t7 = cm.l_t + 7;
    const ln = cm.l_t + 4;
    const lm = cm.l_t + 5;
    {
        const ft = cm.l_irf64;
        cm.getF64(e, f.n);
        if (f.kind == .farith) {
            cm.getF64(e, f.m);
            farithOp(e, f.op, true);
        } else e.op(Fo.f64_sqrt);
        if (e.x.fp_checked and e.x.fp_level == 3) {
            if (f.neg) e.op(Fo.f64_neg);
            e.set(cm.vloc(f.d));
            return;
        }
        e.tee(ft);
        if (e.x.fp_checked) {
            if (e.x.fp_level == 2) {
                e.get(ft);
                e.op(Fo.f64_ne);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                checkFailed(e, f, at);
                e.get(ft);
                if (f.neg) e.op(Fo.f64_neg);
                e.set(cm.vloc(f.d));
                if (e.x.fp_calls) e.close();
                return;
            }
            if (f.kind != .farith or f.op > 1) {
                // Finite check 100% in FP domain: (r - r) != 0.0 iff Inf or NaN.
                e.get(ft);
                e.op(Fo.f64_sub);
                e.kf(0.0);
                e.op(Fo.f64_ne);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                checkFailed(e, f, at);
                e.get(ft);
                if (f.neg) e.op(Fo.f64_neg);
                e.set(cm.vloc(f.d));
                if (e.x.fp_calls) e.close();
                return;
            }
            // FMUL/FDIV: out-of-range check directly on stack i64 (zero t0, zero i32.eqz).
            e.op(Fo.i64_reinterpret);
            e.k64(1);
            e.op(W.i64_shl);
            e.k64(@as(u64, 2) << 53);
            e.op(W.i64_sub);
            e.k64(@as(u64, 0x7ff - 3) << 53);
            e.op(W.i64_ge_u);
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            // Direct f64.eq(r, 0.0) in IEEE 754 matches +-0.0 without i64 reinterpret!
            e.get(ft);
            e.kf(0.0);
            e.op(W.f64_eq);
            cm.getF64(e, f.n);
            e.kf(0.0);
            e.op(W.f64_eq);
            if (f.op == 0 and f.m != f.n) {
                cm.getF64(e, f.m);
                e.kf(0.0);
                e.op(W.f64_eq);
                e.op(W.i32_or);
            }
            e.op(W.i32_and);
            e.op(W.i32_eqz);
            e.open(W.@"if", W.void_t);
            if (e.x.fp_calls) {
                fpSlow(e, f, at);
                e.op(W.@"else");
                e.get(ft);
                if (f.neg) e.op(Fo.f64_neg);
                e.set(cm.vloc(f.d));
                e.close();
                e.op(W.@"else");
                e.get(ft);
                if (f.neg) e.op(Fo.f64_neg);
                e.set(cm.vloc(f.d));
                e.close();
            } else {
                e.handBackFpFail(at.k, at.pc);
                e.close();
                e.close();
                e.get(ft);
                if (f.neg) e.op(Fo.f64_neg);
                e.set(cm.vloc(f.d));
            }
            return;
        }
        e.op(Fo.i64_reinterpret);
        e.set(t0);
        inRange(e, t0, true);
        fastIxc(e, t7);
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        if (f.kind == .farith and f.op >= 2) {
            coldAddSub(e, f, at, true);
        } else {
            cm.get(e, vlo(f.n));
            e.set(ln);
            if (f.kind == .farith) {
                cm.get(e, vlo(f.m));
                e.set(lm);
            }
            coldExactOrZero(e, f, at, true, ln, lm);
        }
        e.op(W.@"else");
        e.get(ft);
        if (f.neg) e.op(Fo.f64_neg);
        e.set(cm.vloc(f.d));
        e.close();
    }
}

fn fpDomainSOnly(e: *Emit, f: Fast, at: At) void {
    const t0 = cm.l_t;
    const t7 = cm.l_t + 7;
    const ln = cm.l_t + 4;
    const lm = cm.l_t + 5;
    {
        const ft = cm.l_irf32;
        cm.getF32(e, f.n);
        if (f.kind == .farith) {
            cm.getF32(e, f.m);
            farithOp(e, f.op, false);
        } else e.op(Fo.f32_sqrt);
        if (e.x.fp_checked and e.x.fp_level == 3) {
            if (f.neg) e.op(Fo.f32_neg);
            e.set(cm.vloc(f.d));
            return;
        }
        e.tee(ft);
        if (e.x.fp_checked) {
            if (e.x.fp_level == 2) {
                e.get(ft);
                e.op(Fo.f32_ne);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                checkFailed(e, f, at);
                e.get(ft);
                if (f.neg) e.op(Fo.f32_neg);
                e.set(cm.vloc(f.d));
                if (e.x.fp_calls) e.close();
                return;
            }
            if (f.kind != .farith or f.op > 1) {
                // Finite check 100% in f32 domain: (r - r) != 0.0f iff Inf or NaN.
                e.get(ft);
                e.op(Fo.f32_sub);
                f32zero(e);
                e.op(Fo.f32_ne);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                checkFailed(e, f, at);
                e.get(ft);
                if (f.neg) e.op(Fo.f32_neg);
                e.set(cm.vloc(f.d));
                if (e.x.fp_calls) e.close();
                return;
            }
            // FMUL/FDIV: out-of-range check directly on stack i32 (zero i64, zero i32.eqz).
            e.op(Fo.i32_reinterpret);
            e.k32(1);
            e.op(W.i32_shl);
            e.k32(@bitCast(@as(u32, 2 << 24)));
            e.op(W.i32_sub);
            e.k32(@bitCast(@as(u32, (0xff - 3) << 24)));
            e.op(W.i32_ge_u);
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            e.get(ft);
            f32zero(e);
            e.op(Fo.f32_eq);
            cm.getF32(e, f.n);
            f32zero(e);
            e.op(Fo.f32_eq);
            if (f.op == 0 and f.m != f.n) {
                cm.getF32(e, f.m);
                f32zero(e);
                e.op(Fo.f32_eq);
                e.op(W.i32_or);
            }
            e.op(W.i32_and);
            e.op(W.i32_eqz);
            e.open(W.@"if", W.void_t);
            if (e.x.fp_calls) {
                fpSlow(e, f, at);
                e.op(W.@"else");
                e.get(ft);
                if (f.neg) e.op(Fo.f32_neg);
                e.set(cm.vloc(f.d));
                e.close();
                e.op(W.@"else");
                e.get(ft);
                if (f.neg) e.op(Fo.f32_neg);
                e.set(cm.vloc(f.d));
                e.close();
            } else {
                e.handBackFpFail(at.k, at.pc);
                e.close();
                e.close();
                e.get(ft);
                if (f.neg) e.op(Fo.f32_neg);
                e.set(cm.vloc(f.d));
            }
            return;
        }
        e.op(Fo.i32_reinterpret);
        e.op(W.i64_ext_u);
        e.set(t0);
        inRange(e, t0, false);
        fastIxc(e, t7);
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        if (f.kind == .farith and f.op >= 2) {
            coldAddSub(e, f, at, false);
        } else {
            cm.get(e, vlo(f.n));
            e.set(ln);
            if (f.kind == .farith) {
                cm.get(e, vlo(f.m));
                e.set(lm);
            }
            coldExactOrZero(e, f, at, false, ln, lm);
        }
        e.op(W.@"else");
        e.get(ft);
        if (f.neg) e.op(Fo.f32_neg);
        e.set(cm.vloc(f.d));
        e.close();
    }
}

fn fpDomainVec(e: *Emit, f: Fast, at: At) void {
    const dbl = f.h == 1;
    const t0 = cm.l_t;
    const t7 = cm.l_t + 7;
    const ln = cm.l_t + 4;
    const lm = cm.l_t + 5;
    const vr = cm.l_q;
    // For v128-to-v128 FADD/FSUB/FMUL (never FDIV/FSQRT to avoid dead-lane denormal/NaN
    // assist), run vector op + lane-0 mask directly: avoids 2x extract_lane + replace_lane.
    const vec_direct = f.kind == .farith and f.op != 1 and
        (if (dbl) !cm.isDOnly(e, f.n) and !cm.isDOnly(e, f.m) else !cm.isSOnly(e, f.n) and !cm.isSOnly(e, f.m));
    if (e.x.fp_checked and e.x.fp_level == 3) {
        if (vec_direct) {
            cm.getV(e, f.n);
            cm.getV(e, f.m);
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
            if (!deadUpperLane(e.x.member, at.k, f.d, dbl)) {
                k128(e, if (dbl) ~@as(u64, 0) else 0xffff_ffff, 0);
                e.vop(cm.S.v128_and);
            }
            cm.setV(e, f.d);
        } else {
            const rep: u32 = if (dbl) cm.S.f64x2_replace_lane else cm.S.f32x4_replace_lane;
            k128(e, 0, 0);
            if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
            if (f.kind == .farith) {
                if (dbl) cm.getF64(e, f.m) else cm.getF32(e, f.m);
                farithOp(e, f.op, dbl);
            } else fop(e, dbl, Fo.f64_sqrt, Fo.f32_sqrt);
            if (f.neg) fop(e, dbl, Fo.f64_neg, Fo.f32_neg);
            e.vlane(rep, 0);
            cm.setV(e, f.d);
        }
        return;
    }
    const fl_sc: u32 = if (dbl) cm.l_irf64 else cm.l_irf32;
    const use_fl_sc = !vec_direct and e.x.fp_checked and (e.x.fp_level == 2 or f.kind != .farith or f.op > 1) and
        e.x.lm.active and e.x.lm.map[fl_sc] != 0xffff;
    if (vec_direct) {
        cm.getV(e, f.n);
        cm.getV(e, f.m);
        e.vop(if (dbl) switch (f.op) {
            0 => cm.S.f64x2_mul,
            2 => cm.S.f64x2_add,
            else => cm.S.f64x2_sub,
        } else switch (f.op) {
            0 => cm.S.f32x4_mul,
            2 => cm.S.f32x4_add,
            else => cm.S.f32x4_sub,
        });
        k128(e, if (dbl) ~@as(u64, 0) else 0xffff_ffff, 0);
        e.vop(cm.S.v128_and);
        e.tee(vr);
    } else {
        const rep: u32 = if (dbl) cm.S.f64x2_replace_lane else cm.S.f32x4_replace_lane;
        k128(e, 0, 0); // the other lanes zero (zero cross-bank GPR->SIMD move)
        if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
        if (f.kind == .farith) {
            if (dbl) cm.getF64(e, f.m) else cm.getF32(e, f.m);
            farithOp(e, f.op, dbl);
        } else fop(e, dbl, Fo.f64_sqrt, Fo.f32_sqrt);
        if (use_fl_sc) e.tee(fl_sc);
        e.vlane(rep, 0);
        if (use_fl_sc) e.set(vr) else e.tee(vr);
    }
    if (e.x.fp_checked) {
        if (e.x.fp_level == 2) {
            if (use_fl_sc) {
                e.get(fl_sc);
                e.get(fl_sc);
            } else {
                e.vlane(if (dbl) cm.S.f64x2_extract_lane else cm.S.f32x4_extract_lane, 0);
                e.get(vr);
                e.vlane(if (dbl) cm.S.f64x2_extract_lane else cm.S.f32x4_extract_lane, 0);
            }
            fop(e, dbl, Fo.f64_ne, Fo.f32_ne);
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            checkFailed(e, f, at);
            e.get(vr);
            if (f.neg) negLane0(e, dbl);
            cm.setV(e, f.d);
            if (e.x.fp_calls) e.close();
            return;
        }
        if (f.kind != .farith or f.op > 1) {
            // Finite check 100% in FP domain: (r - r) != 0.0 iff Inf or NaN
            // (zero cross-bank i64x2.extract_lane -> GPR move).
            if (use_fl_sc) {
                e.get(fl_sc);
                e.get(fl_sc);
            } else {
                e.vlane(if (dbl) cm.S.f64x2_extract_lane else cm.S.f32x4_extract_lane, 0);
                e.get(vr);
                e.vlane(if (dbl) cm.S.f64x2_extract_lane else cm.S.f32x4_extract_lane, 0);
            }
            fop(e, dbl, Fo.f64_sub, Fo.f32_sub);
            fzero(e, dbl);
            fop(e, dbl, Fo.f64_ne, Fo.f32_ne);
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            checkFailed(e, f, at);
            e.get(vr);
            if (f.neg) negLane0(e, dbl);
            cm.setV(e, f.d);
            if (e.x.fp_calls) e.close();
            return;
        }
        // Level 1 mul/div: direct stack ge_u out-of-range check (no t0 store/load, no i32.eqz).
        if (dbl) {
            e.vlane(cm.S.i64x2_extract_lane, 0);
            e.k64(1);
            e.op(W.i64_shl);
            e.k64(@as(u64, 2) << 53);
            e.op(W.i64_sub);
            e.k64(@as(u64, 0x7ff - 3) << 53);
            e.op(W.i64_ge_u);
        } else {
            e.vlane(cm.S.i32x4_extract_lane, 0);
            e.k32(1);
            e.op(W.i32_shl);
            e.k32(@bitCast(@as(u32, 2 << 24)));
            e.op(W.i32_sub);
            e.k32(@bitCast(@as(u32, (0xff - 3) << 24)));
            e.op(W.i32_ge_u);
        }
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        e.get(vr);
        e.vlane(if (dbl) cm.S.f64x2_extract_lane else cm.S.f32x4_extract_lane, 0);
        fzero(e, dbl);
        e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
        if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
        fzero(e, dbl);
        e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
        if (f.op == 0 and f.m != f.n) {
            if (dbl) cm.getF64(e, f.m) else cm.getF32(e, f.m);
            fzero(e, dbl);
            e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
            e.op(W.i32_or);
        }
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.open(W.@"if", W.void_t);
        if (e.x.fp_calls) {
            fpSlow(e, f, at);
            e.op(W.@"else");
            e.get(vr);
            if (f.neg) negLane0(e, dbl);
            cm.setV(e, f.d);
            e.close();
            e.op(W.@"else");
            e.get(vr);
            if (f.neg) negLane0(e, dbl);
            cm.setV(e, f.d);
            e.close();
        } else {
            e.handBackFpFail(at.k, at.pc);
            e.close();
            e.close();
            e.get(vr);
            if (f.neg) negLane0(e, dbl);
            cm.setV(e, f.d);
        }
        return;
    }
    e.vlane(cm.S.i64x2_extract_lane, 0);
    e.set(t0);
    inRange(e, t0, dbl);
    fastIxc(e, t7);
    e.op(W.i32_and);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    if (f.kind == .farith and f.op >= 2) {
        coldAddSub(e, f, at, dbl);
    } else {
        cm.get(e, vlo(f.n));
        e.set(ln);
        if (f.kind == .farith) {
            cm.get(e, vlo(f.m));
            e.set(lm);
        }
        coldExactOrZero(e, f, at, dbl, ln, lm);
    }
    e.op(W.@"else");
    e.get(vr);
    if (f.neg) negLane0(e, dbl);
    cm.setV(e, f.d);
    e.close();
}

/// fpDomain in a member behind an FP entry check (emit.zig `fpEntry`):
/// FPCR and FPSR hold e.x.fp_level's state and nothing in the module
/// changes them, so at level 1 a finite sum or root raises nothing new, nor
/// does a product or quotient in range or an exact zero (a product with a
/// zero factor; a quotient of a zero), and at level 2 only a NaN result
/// (whose payload is Arm's, not wasm's) needs the interpreter. Anything else
/// hands the op back or calls it (`checkFailed`). t0 holds the result's bits, vr the result as a v128
/// (other lanes zero); the operands are read only for a zero result.
fn fpCheckedResult(e: *Emit, f: Fast, at: At, dbl: bool, t0: u32, vr: u32) void {
    if (e.x.fp_level == 2) {
        pushF(e, t0, dbl);
        pushF(e, t0, dbl);
        fop(e, dbl, Fo.f64_ne, Fo.f32_ne);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        checkFailed(e, f, at);
        e.get(vr);
        if (f.neg) negLane0(e, dbl);
        cm.setV(e, f.d);
        if (e.x.fp_calls) e.close();
        return;
    }
    if (f.kind != .farith or f.op > 1) {
        // A sum is exact when it is tiny and a root never is, so a finite
        // result raised nothing but IXC (no branch on a zero, as in vec.zig
        // `noFlagMask`).
        if (dbl) {
            e.get(t0);
            e.k64(1);
            e.op(W.i64_shl);
            e.k64(@as(u64, 0x7ff) << 53);
            e.op(W.i64_ge_u);
        } else {
            e.get(t0);
            e.op(W.i32_wrap);
            e.k32(1);
            e.op(W.i32_shl);
            e.k32(@bitCast(@as(u32, 0xff << 24)));
            e.op(W.i32_ge_u);
        }
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        checkFailed(e, f, at);
        e.get(vr);
        if (f.neg) negLane0(e, dbl);
        cm.setV(e, f.d);
        if (e.x.fp_calls) e.close();
        return;
    }
    // Single flat cold-hinted `if` on `!inRange(t0)`: moves BOTH the exact-zero
    // check and `checkFailed` completely out of the hot path in TurboFan!
    inRange(e, t0, dbl);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    isZero(e, t0, dbl);
    isZero(e, srcLocal(e, vlo(f.n), cm.l_t + 4), dbl);
    if (f.op == 0) {
        isZero(e, srcLocal(e, vlo(f.m), cm.l_t + 5), dbl);
        e.op(W.i32_or);
    }
    e.op(W.i32_and);
    e.op(W.i32_eqz);
    e.open(W.@"if", W.void_t);
    if (e.x.fp_calls) {
        fpSlow(e, f, at);
        e.op(W.@"else");
        e.get(vr);
        if (f.neg) negLane0(e, dbl);
        cm.setV(e, f.d);
        e.close();
        e.op(W.@"else");
        e.get(vr);
        if (f.neg) negLane0(e, dbl);
        cm.setV(e, f.d);
        e.close();
    } else {
        e.handBackFpFail(at.k, at.pc);
        e.close();
        e.close();
        e.get(vr);
        if (f.neg) negLane0(e, dbl);
        cm.setV(e, f.d);
    }
}

/// The rest of an `if` that a failed check of f's result opened: hand the op
/// back and close it, or (`fp_calls`) call the interpreter and leave the
/// `else` open for the result.
fn checkFailed(e: *Emit, f: Fast, at: At) void {
    if (e.x.fp_calls) {
        fpSlow(e, f, at);
        e.op(W.@"else");
        return;
    }
    e.handBackFpFail(at.k, at.pc);
    e.close();
}

/// FADD, FSUB, FMUL, FNMUL, FDIV, FSQRT, FMAX/FMIN(NM), FMADD/FMSUB/FNMADD/
/// FNMSUB, SCVTF, UCVTF, FCVT[ZNPMA][SU], FCVT (see above): one test and branch on
/// the hot path, the zero and IXC-clear cases behind it. Locals: t0 the
/// result (raw bits or the integer), t1 "inexact" (0/1), t2 scratch (an f64
/// or the integer's magnitude), t3 scratch, t4..t6 the operands where a
/// register has no local of its own, t7 "fast path taken" (FMADD); FMADD
/// also uses l_u + 0..7.
const fp_fast_table = [_]FastEmitFn{
    &fpDomain,
    &fpToInt,
    &fmaFused,
    &fmaSoft,
    &fpFastCvtf,
    &fpFastFcvt,
    &fpFastFminmax,
    &fpFastBoxed,
};

fn fpFast(e: *Emit, f: Fast, at: At) void {
    const idx: usize = if (e.simd and (f.kind == .farith or f.kind == .fsqrt))
        0
    else if (f.kind == .cvtz or f.kind == .cvta or f.kind == .cvtr)
        1
    else if (f.kind == .fmadd)
        (if (e.simd and jc.fma_ok) @as(usize, 2) else 3)
    else if (f.kind == .cvtf and ((!f.vr and f.h == 1 and !f.q) or e.x.fp_checked))
        4
    else if (f.kind == .fcvt and e.simd and (f.h == 0 or e.x.fp_checked))
        5
    else if (f.kind == .fminmax)
        6
    else
        7;
    fp_fast_table[idx](e, f, at);
}

fn fpFastCvtf(e: *Emit, f: Fast, at: At) void {
    // SCVTF/UCVTF Dd, Wn[, #fbits] (32-bit int -> f64): ALWAYS 100% exact
    // under EVERY FPCR (<= 32 significant bits <= 53, normal exp >= -32,
    // 0 -> +0.0 under all RMode, integer source ignores FZ, zero flags!).
    if (!f.vr and f.h == 1 and !f.q) {
        const d_unboxed = cm.isDOnly(e, f.d);
        if (e.simd and !d_unboxed) k128(e, 0, 0);
        cm.get(e, xs(f.n));
        e.op(W.i32_wrap);
        e.op(if (f.op == 1) Fo.f64_convert_i32_u else Fo.f64_convert_i32_s);
        if (f.fbits != 0) {
            e.kf(@bitCast(@as(u64, 1023 - @as(u64, f.fbits)) << 52));
            e.op(Fo.f64_mul);
        }
        if (d_unboxed) {
            e.set(cm.vloc(f.d));
        } else if (e.simd) {
            e.vlane(cm.S.f64x2_replace_lane, 0);
            cm.setV(e, f.d);
        } else {
            e.op(Fo.i64_reinterpret);
            cm.setScalar(e, vlo(f.d));
        }
        return;
    }
    if (e.x.fp_checked) {
        if (e.simd and f.vr and !f.q and f.h == 0 and f.fbits == 0) {
            cm.getV(e, f.n);
            e.vop(if (f.op == 1) 0xfb else 0xfa); // f32x4.convert_i32x4_u / _s
            k128(e, 0xffff_ffff, 0);
            e.vop(cm.S.v128_and);
            cm.setV(e, f.d);
            return;
        }
        if (!f.vr) {
            const dbl_c = f.h == 1;
            const d_unboxed = if (dbl_c) cm.isDOnly(e, f.d) else cm.isSOnly(e, f.d);
            if (e.simd and !d_unboxed) k128(e, 0, 0);
            cm.get(e, xs(f.n));
            if (!f.q) {
                e.op(W.i32_wrap);
                e.op(if (dbl_c)
                    (if (f.op == 1) Fo.f64_convert_i32_u else Fo.f64_convert_i32_s)
                else if (f.op == 1) Fo.f32_convert_i32_u else Fo.f32_convert_i32_s);
            } else {
                e.op(if (dbl_c)
                    (if (f.op == 1) Fo.f64_convert_i64_u else Fo.f64_convert_i64_s)
                else if (f.op == 1) Fo.f32_convert_i64_u else Fo.f32_convert_i64_s);
            }
            if (f.fbits != 0) {
                if (dbl_c) e.kf(@bitCast(@as(u64, 1023 - @as(u64, f.fbits)) << 52)) else kf32(e, @as(u32, 127 - @as(u32, f.fbits)) << 23);
                fop(e, dbl_c, Fo.f64_mul, Fo.f32_mul);
            }
            if (d_unboxed) {
                e.set(cm.vloc(f.d));
            } else if (e.simd) {
                e.vlane(if (dbl_c) cm.S.f64x2_replace_lane else cm.S.f32x4_replace_lane, 0);
                cm.setV(e, f.d);
            } else {
                if (dbl_c) e.op(Fo.i64_reinterpret) else {
                    e.op(Fo.i32_reinterpret);
                    e.op(W.i64_ext_u);
                }
                cm.setScalar(e, vlo(f.d));
            }
            return;
        }
    }
    fpFastBoxed(e, f, at);
}

fn fpFastFcvt(e: *Emit, f: Fast, at: At) void {
    // Direct FP-domain widening FCVT Dd, Sn when !e.x.fp_checked (e.simd):
    // exact for all non-NaN inputs when FPCR.FZ == 0 (zero i64 reinterprets!).
    if (f.h == 0 and !e.x.fp_checked) {
        cm.getF32(e, f.n);
        cm.getF32(e, f.n);
        e.op(Fo.f32_eq);
        fzClear(e);
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        fpSlow(e, f, at);
        e.op(W.@"else");
        if (cm.isDOnly(e, f.d)) {
            cm.getF32(e, f.n);
            e.op(Fo.f64_promote);
            e.set(cm.vloc(f.d));
        } else {
            k128(e, 0, 0);
            cm.getF32(e, f.n);
            e.op(Fo.f64_promote);
            e.vlane(cm.S.f64x2_replace_lane, 0);
            cm.setV(e, f.d);
        }
        e.close();
        return;
    }
    if (e.x.fp_checked) {
        if (e.x.fp_level == 3) {
            if (f.h == 0) {
                if (cm.isDOnly(e, f.d)) {
                    cm.getF32(e, f.n);
                    e.op(Fo.f64_promote);
                    e.set(cm.vloc(f.d));
                } else {
                    k128(e, 0, 0);
                    cm.getF32(e, f.n);
                    e.op(Fo.f64_promote);
                    e.vlane(cm.S.f64x2_replace_lane, 0);
                    cm.setV(e, f.d);
                }
            } else {
                if (cm.isSOnly(e, f.d)) {
                    cm.getF64(e, f.n);
                    e.op(Fo.f32_demote);
                    e.set(cm.vloc(f.d));
                } else {
                    k128(e, 0, 0);
                    cm.getF64(e, f.n);
                    e.op(Fo.f32_demote);
                    e.vlane(cm.S.f32x4_replace_lane, 0);
                    cm.setV(e, f.d);
                }
            }
            return;
        }
        if (f.h == 0) {
            if (cm.isDOnly(e, f.d)) {
                const ft = if (e.x.lm.active and e.x.lm.map[cm.l_irf64] != 0xffff) cm.l_irf64 else cm.vloc(f.d);
                cm.getF32(e, f.n);
                e.op(Fo.f64_promote);
                e.tee(ft);
                e.get(ft);
                e.op(Fo.f64_ne);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                fpSlow(e, f, at);
                if (ft != cm.vloc(f.d)) {
                    e.op(W.@"else");
                    e.get(ft);
                    e.set(cm.vloc(f.d));
                }
                e.close();
                return;
            }
            if (e.x.lm.active and e.x.lm.map[cm.l_q] != 0xffff) {
                const vr = cm.l_q;
                k128(e, 0, 0);
                cm.getF32(e, f.n);
                e.op(Fo.f64_promote);
                e.vlane(cm.S.f64x2_replace_lane, 0);
                e.tee(vr);
                e.vlane(cm.S.f64x2_extract_lane, 0);
                e.get(vr);
                e.vlane(cm.S.f64x2_extract_lane, 0);
                e.op(Fo.f64_ne);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                fpSlow(e, f, at);
                e.op(W.@"else");
                e.get(vr);
                cm.setV(e, f.d);
                e.close();
                return;
            }
            cm.getF32(e, f.n);
            cm.getF32(e, f.n);
            e.op(Fo.f32_ne);
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            fpSlow(e, f, at);
            e.op(W.@"else");
            k128(e, 0, 0);
            cm.getF32(e, f.n);
            e.op(Fo.f64_promote);
            e.vlane(cm.S.f64x2_replace_lane, 0);
            cm.setV(e, f.d);
            e.close();
            return;
        }
        if (cm.isSOnly(e, f.d)) {
            const has_ft = e.x.lm.active and e.x.lm.map[cm.l_irf32] != 0xffff;
            const ft = if (has_ft) cm.l_irf32 else cm.vloc(f.d);
            cm.getF64(e, f.n);
            e.op(Fo.f32_demote);
            e.tee(ft);
            e.op(Fo.i32_reinterpret);
            e.k32(1);
            e.op(W.i32_shl);
            e.k32(@bitCast(@as(u32, 2 << 24)));
            e.op(W.i32_sub);
            e.k32(@bitCast(@as(u32, (0xff - 3) << 24)));
            e.op(W.i32_ge_u);
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            cm.getF64(e, f.n);
            e.kf(0.0);
            e.op(Fo.f64_ne);
            e.open(W.@"if", W.void_t);
            fpSlow(e, f, at);
            if (has_ft) {
                e.op(W.@"else");
                e.get(ft);
                e.set(cm.vloc(f.d));
                e.close();
                e.op(W.@"else");
                e.get(ft);
                e.set(cm.vloc(f.d));
                e.close();
            } else {
                e.close();
                e.close();
            }
            return;
        }
        if (!cm.isSOnly(e, f.d) and e.x.lm.active and e.x.lm.map[cm.l_q] != 0xffff) {
            const vr = cm.l_q;
            k128(e, 0, 0);
            cm.getF64(e, f.n);
            e.op(Fo.f32_demote);
            e.vlane(cm.S.f32x4_replace_lane, 0);
            e.tee(vr);
            e.vlane(cm.S.i32x4_extract_lane, 0);
            e.k32(1);
            e.op(W.i32_shl);
            e.k32(@bitCast(@as(u32, 2 << 24)));
            e.op(W.i32_sub);
            e.k32(@bitCast(@as(u32, (0xff - 3) << 24)));
            e.op(W.i32_ge_u);
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            cm.getF64(e, f.n);
            e.kf(0.0);
            e.op(Fo.f64_ne);
            e.open(W.@"if", W.void_t);
            fpSlow(e, f, at);
            e.op(W.@"else");
            e.get(vr);
            cm.setV(e, f.d);
            e.close();
            e.op(W.@"else");
            e.get(vr);
            cm.setV(e, f.d);
            e.close();
            return;
        }
    }
    fpFastBoxed(e, f, at);
}

fn fpFastFminmax(e: *Emit, f: Fast, at: At) void {
    const dbl_m = f.h == 1;
    if (e.simd) {
        const is_unboxed = if (dbl_m) cm.isDOnly(e, f.d) else cm.isSOnly(e, f.d);
        if (e.x.fp_checked and e.x.fp_level == 3) {
            if (is_unboxed) {
                if (dbl_m) {
                    cm.getF64(e, f.n);
                    cm.getF64(e, f.m);
                    e.op(if (f.op & 1 != 0) Fo.f64_min else Fo.f64_max);
                } else {
                    cm.getF32(e, f.n);
                    cm.getF32(e, f.m);
                    e.op(if (f.op & 1 != 0) Fo.f32_min else Fo.f32_max);
                }
                e.set(cm.vloc(f.d));
            } else {
                k128(e, 0, 0);
                if (dbl_m) {
                    cm.getF64(e, f.n);
                    cm.getF64(e, f.m);
                    e.op(if (f.op & 1 != 0) Fo.f64_min else Fo.f64_max);
                    e.vlane(cm.S.f64x2_replace_lane, 0);
                } else {
                    cm.getF32(e, f.n);
                    cm.getF32(e, f.m);
                    e.op(if (f.op & 1 != 0) Fo.f32_min else Fo.f32_max);
                    e.vlane(cm.S.f32x4_replace_lane, 0);
                }
                cm.setV(e, f.d);
            }
            return;
        }
        if (is_unboxed) {
            const ft: u32 = if (dbl_m) cm.l_irf64 else cm.l_irf32;
            const has_ft = e.x.lm.active and e.x.lm.map[ft] != 0xffff;
            if (has_ft) {
                if (dbl_m) {
                    cm.getF64(e, f.n);
                    cm.getF64(e, f.m);
                    e.op(if (f.op & 1 != 0) Fo.f64_min else Fo.f64_max);
                    e.tee(ft);
                    e.get(ft);
                    e.op(Fo.f64_eq);
                } else {
                    cm.getF32(e, f.n);
                    cm.getF32(e, f.m);
                    e.op(if (f.op & 1 != 0) Fo.f32_min else Fo.f32_max);
                    e.tee(ft);
                    e.get(ft);
                    e.op(Fo.f32_eq);
                }
                if (!e.x.fp_checked) {
                    fzClear(e);
                    e.op(W.i32_and);
                }
                e.op(W.i32_eqz);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                fpSlow(e, f, at);
                e.op(W.@"else");
                e.get(ft);
                e.set(cm.vloc(f.d));
                e.close();
                return;
            }
            if (dbl_m) {
                cm.getF64(e, f.n);
                cm.getF64(e, f.n);
                e.op(Fo.f64_eq);
                cm.getF64(e, f.m);
                cm.getF64(e, f.m);
                e.op(Fo.f64_eq);
            } else {
                cm.getF32(e, f.n);
                cm.getF32(e, f.n);
                e.op(Fo.f32_eq);
                cm.getF32(e, f.m);
                cm.getF32(e, f.m);
                e.op(Fo.f32_eq);
            }
            e.op(W.i32_and);
            if (!e.x.fp_checked) {
                fzClear(e);
                e.op(W.i32_and);
            }
            e.op(W.i32_eqz);
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            fpSlow(e, f, at);
            e.op(W.@"else");
            if (dbl_m) {
                cm.getF64(e, f.n);
                cm.getF64(e, f.m);
                e.op(if (f.op & 1 != 0) Fo.f64_min else Fo.f64_max);
            } else {
                cm.getF32(e, f.n);
                cm.getF32(e, f.m);
                e.op(if (f.op & 1 != 0) Fo.f32_min else Fo.f32_max);
            }
            e.set(cm.vloc(f.d));
            e.close();
            return;
        }
        if (e.x.lm.active and e.x.lm.map[cm.l_q] != 0xffff) {
            const vr = cm.l_q;
            if (dbl_m) {
                k128(e, 0, 0);
                cm.getF64(e, f.n);
                cm.getF64(e, f.m);
                e.op(if (f.op & 1 != 0) Fo.f64_min else Fo.f64_max);
                e.vlane(cm.S.f64x2_replace_lane, 0);
                e.tee(vr);
                e.vlane(cm.S.f64x2_extract_lane, 0);
                e.get(vr);
                e.vlane(cm.S.f64x2_extract_lane, 0);
                e.op(Fo.f64_eq);
            } else {
                k128(e, 0, 0);
                cm.getF32(e, f.n);
                cm.getF32(e, f.m);
                e.op(if (f.op & 1 != 0) Fo.f32_min else Fo.f32_max);
                e.vlane(cm.S.f32x4_replace_lane, 0);
                e.tee(vr);
                e.vlane(cm.S.f32x4_extract_lane, 0);
                e.get(vr);
                e.vlane(cm.S.f32x4_extract_lane, 0);
                e.op(Fo.f32_eq);
            }
            if (!e.x.fp_checked) {
                fzClear(e);
                e.op(W.i32_and);
            }
            e.op(W.i32_eqz);
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            fpSlow(e, f, at);
            e.op(W.@"else");
            e.get(vr);
            cm.setV(e, f.d);
            e.close();
            return;
        }
    }
    const t0 = cm.l_t;
    const ln = srcLocal(e, vlo(f.n), cm.l_t + 4);
    const lm = srcLocal(e, vlo(f.m), cm.l_t + 5);
    pushF(e, ln, dbl_m);
    pushF(e, lm, dbl_m);
    fop(e, dbl_m, if (f.op & 1 != 0) Fo.f64_min else Fo.f64_max, if (f.op & 1 != 0) Fo.f32_min else Fo.f32_max);
    popF(e, t0, dbl_m);
    pushF(e, t0, dbl_m);
    pushF(e, t0, dbl_m);
    e.op(if (dbl_m) W.f64_eq else W.f32_eq);
    if (!e.x.fp_checked) {
        fzClear(e);
        e.op(W.i32_and);
    }
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    fpSlow(e, f, at);
    e.op(W.@"else");
    e.get(t0);
    cm.setScalar(e, vlo(f.d));
    e.close();
}

fn fpFastBoxed(e: *Emit, f: Fast, at: At) void {
    const dbl = f.h == 1;
    const t0 = cm.l_t;
    const t2 = cm.l_t + 2;
    const t3 = cm.l_t + 3;
    const t7 = cm.l_t + 7;
    const ln = if (f.kind == .cvtf) 0 else srcLocal(e, vlo(f.n), cm.l_t + 4);
    const lm = if (f.kind == .farith) srcLocal(e, vlo(f.m), cm.l_t + 5) else 0;

    // The result in t0 (SCVTF/UCVTF: the integer in t3), and the i32 "the
    // result is one that no flag but IXC goes with" (see above).
    switch (f.kind) {
        .farith => {
            pushF(e, ln, dbl);
            pushF(e, lm, dbl);
            farithOp(e, f.op, dbl);
            popF(e, t0, dbl);
            inRange(e, t0, dbl);
        },
        .fsqrt => {
            pushF(e, ln, dbl);
            fop(e, dbl, Fo.f64_sqrt, Fo.f32_sqrt);
            popF(e, t0, dbl);
            inRange(e, t0, dbl);
        },
        .cvtf => {
            // The integer, sign- or zero-extended from W (or from Sn).
            cm.get(e, if (f.vr) vlo(f.n) else xs(f.n));
            if (!f.q) {
                e.k64(32);
                e.op(W.i64_shl);
                e.k64(32);
                e.op(if (f.op == 1) W.i64_shr_u else W.i64_shr_s);
            }
            e.set(t3);
            e.get(t3);
            e.op(if (dbl)
                (if (f.op == 1) Fo.f64_convert_i64_u else Fo.f64_convert_i64_s)
            else if (f.op == 1) Fo.f32_convert_i64_u else Fo.f32_convert_i64_s);
            // Fixed point: / 2^fbits is exact (the magnitude stays a
            // normal number from 2^-64 up), so the integer's rounding is it.
            if (f.fbits != 0) {
                if (dbl) e.kf(@bitCast(@as(u64, 1023 - @as(u64, f.fbits)) << 52)) else kf32(e, @as(u32, 127 - @as(u32, f.fbits)) << 23);
                fop(e, dbl, Fo.f64_mul, Fo.f32_mul);
            }
            popF(e, t0, dbl);
            e.k32(1);
        },
        .fcvt => if (dbl) {
            // Sd = Dn: the rounded single must be in range.
            pushF(e, ln, true);
            e.op(Fo.f32_demote);
            popF(e, t0, false);
            inRange(e, t0, false);
        } else {
            // Dd = Sn: exact; not for a NaN (quieted, payload rules).
            pushSD(e, ln);
            popF(e, t0, true);
            e.get(ln);
            e.k64(0x7fff_ffff);
            e.op(W.i64_and);
            e.k64(0x7f80_0000);
            e.op(W.i64_le_u);
        },
        else => unreachable,
    }
    // The hot path: FPSR.IXC set already (FCVT to double is never inexact),
    // so the result is all there is to write. t7 keeps FPCR and FPSR.
    if (e.x.fp_checked and f.kind == .cvtf) { // RMode nearest, IXC set: always
        e.op(W.drop);
        return putRes(e, f, t0);
    }
    if (!(e.x.fp_checked and f.kind == .fcvt)) {
        if (f.kind == .fcvt and !dbl) fzClear(e) else fastIxc(e, t7);
        e.op(W.i32_and);
    }
    e.open(W.@"if", W.void_t);
    putRes(e, f, t0);
    e.op(W.@"else");
    if (f.kind == .fcvt and !dbl) {
        fpSlow(e, f, at);
        e.close();
        return;
    }
    // The cold path. Past the hot test, FPCR fast and a result in range
    // mean IXC clear: IXC is ORed in when the result is inexact, which is
    // stored only then (an exact loop stores nothing for the next op's
    // FPCR/FPSR load to wait on), before Vd is written (without SIMD, ln
    // and lm are the registers' own locals, and Vd may be one of them).
    // Then the exact zeros.
    switch (f.kind) {
        .farith => if (f.op >= 2) coldAddSub(e, f, at, dbl) else coldExactOrZero(e, f, at, dbl, ln, lm),
        .fsqrt => coldExactOrZero(e, f, at, dbl, ln, lm),
        .cvtf => {
            rmodeNearestFrom(e, t7);
            e.open(W.@"if", W.void_t);
            e.get(t0);
            cm.setScalar(e, vlo(f.d));
            // |x| (2^63 stays 2^63 as a u64) has more significant bits than
            // fit (from t3, a copy of Xn)
            if (f.op == 1) {
                e.get(t3);
            } else {
                e.k64(0);
                e.get(t3);
                e.op(W.i64_sub);
                e.get(t3);
                e.get(t3);
                e.k64(0);
                e.op(W.i64_lt_s);
                e.op(W.select);
            }
            e.set(t2);
            wide(e, t2, if (dbl) 53 else 24);
            orIxcIf(e);
            e.op(W.@"else");
            fpSlow(e, f, at);
            e.close();
        },
        .fcvt => {
            // Sd = Dn: in range, or from a zero.
            inRange(e, t0, false);
            isZero(e, ln, true);
            e.op(W.i32_or);
            if (!e.x.fp_checked) {
                fastFrom(e, t7);
                e.op(W.i32_and);
            }
            e.open(W.@"if", W.void_t);
            pushSD(e, t0);
            pushF(e, ln, true);
            e.op(Fo.f64_ne);
            orIxcIf(e);
            e.get(t0);
            cm.setScalar(e, vlo(f.d));
            e.op(W.@"else");
            fpSlow(e, f, at);
            e.close();
        },
        else => unreachable,
    }
    e.close();
}

fn writeFmaS(e: *Emit, f: Fast, use_f32: bool, t0: u32) void {
    if (cm.isSOnly(e, f.d)) {
        e.get(cm.l_irf32);
        e.set(cm.vloc(f.d));
    } else if (e.simd) {
        k128(e, 0, 0);
        if (use_f32) {
            e.get(cm.l_irf32);
            e.vlane(cm.S.f32x4_replace_lane, 0);
        } else {
            e.get(t0);
            e.op(W.i32_wrap);
            e.vlane(cm.S.i32x4_replace_lane, 0);
        }
        cm.setV(e, f.d);
    } else if (use_f32) {
        e.get(cm.l_irf32);
        e.op(Fo.i32_reinterpret);
        e.op(W.i64_ext_u);
        cm.setScalar(e, vlo(f.d));
    } else {
        e.get(t0);
        cm.setScalar(e, vlo(f.d));
    }
}

fn writeFmaD(e: *Emit, f: Fast, rloc: u32) void {
    if (cm.isDOnly(e, f.d)) {
        e.get(rloc);
        e.set(cm.vloc(f.d));
    } else if (e.simd) {
        k128(e, 0, 0);
        e.get(rloc);
        e.vlane(cm.S.f64x2_replace_lane, 0);
        cm.setV(e, f.d);
    } else {
        e.get(rloc);
        e.op(Fo.i64_reinterpret);
        cm.setScalar(e, vlo(f.d));
    }
}

/// Push the i32 "factors n (and m if !is_sq) have |x| < 2^438 and (|x| >= 2^-443 or x == 0.0)"
/// (sufficient for Dekker TwoProd + Knuth TwoSum; `a` needs no check because Knuth TwoSum(p, a')
/// is exact for all finite |a'| < 2^1023 and |a'| >= 2^1023 or Inf/NaN fails fmaRangeD(r)).
fn emitFmaInOkD(e: *Emit, f: Fast, is_sq: bool, tmp0: u32, tmp1: u32) void {
    if (e.simd) cm.getF64(e, f.n) else fp(e, f.n, true);
    e.op(Fo.f64_abs);
    e.tee(tmp0);
    if (!is_sq) {
        if (e.simd) cm.getF64(e, f.m) else fp(e, f.m, true);
        e.op(Fo.f64_abs);
        e.tee(tmp1);
        e.op(Fo.f64_max);
    }
    e.kf(0x1p+438);
    e.op(Fo.f64_lt);
    if (is_sq) {
        e.get(tmp0);
        e.kf(0x1p-443);
        e.op(Fo.f64_ge);
        e.get(tmp0);
        e.kf(0.0);
        e.op(Fo.f64_eq);
        e.op(W.i32_or);
        e.op(W.i32_and);
    } else {
        e.get(tmp0);
        e.get(tmp1);
        e.op(Fo.f64_min);
        e.tee(tmp0);
        e.kf(0x1p-443);
        e.op(Fo.f64_ge);
        e.get(tmp0);
        e.kf(0.0);
        e.op(Fo.f64_eq);
        e.op(W.i32_or);
        e.op(W.i32_and);
    }
}

/// Scalar FMADD/FMSUB/FNMADD/FNMSUB without host FMA (`!jc.fma_ok` or `!e.simd`):
/// runs all arithmetic in native `f64` locals (`cm.l_irf64 + 0..7` for double,
/// `0..2` for single), eliminating ~46 `i64`/`f64` cross-bank reinterprets on Winch.
const fma_soft_table = [_]FastEmitFn{
    &fmaSoftFast3,
    &fmaSoftSingle,
    &fmaSoftDouble,
};

fn fmaSoft(e: *Emit, f: Fast, at: At) void {
    const idx: usize = if (e.x.fp_checked and e.x.fp_level == 3) 0 else if (f.h == 0) 1 else 2;
    fma_soft_table[idx](e, f, at);
}

fn fmaSoftFast3(e: *Emit, f: Fast, at: At) void {
    _ = at;
    const dbl = f.h == 1;
    const neg_a = (f.op & 2) != 0;
    const neg_p = ((f.op >> 1) ^ (f.op & 1)) != 0;
    {
        // Opt-in CAP_FAST_FP without host FMA (Winch): unfused mul + add/sub.
        const d_unboxed = (dbl and cm.isDOnly(e, f.d)) or (!dbl and cm.isSOnly(e, f.d));
        if (e.simd and !d_unboxed) k128(e, 0, 0);
        const pushOp = struct {
            fn push(em: *Emit, r: u8, is_dbl: bool) void {
                if (em.simd) {
                    if (is_dbl) cm.getF64(em, r) else cm.getF32(em, r);
                } else fp(em, r, is_dbl);
            }
        }.push;
        if (neg_p and !neg_a) {
            pushOp(e, f.a, dbl);
            pushOp(e, f.n, dbl);
            pushOp(e, f.m, dbl);
            fop(e, dbl, Fo.f64_mul, Fo.f32_mul);
            fop(e, dbl, Fo.f64_sub, Fo.f32_sub);
        } else {
            pushOp(e, f.n, dbl);
            pushOp(e, f.m, dbl);
            fop(e, dbl, Fo.f64_mul, Fo.f32_mul);
            if (neg_p) fop(e, dbl, Fo.f64_neg, Fo.f32_neg);
            pushOp(e, f.a, dbl);
            fop(e, dbl, if (neg_a) Fo.f64_sub else Fo.f64_add, if (neg_a) Fo.f32_sub else Fo.f32_add);
        }
        if (d_unboxed) {
            e.set(cm.vloc(f.d));
        } else if (e.simd) {
            e.vlane(if (dbl) cm.S.f64x2_replace_lane else cm.S.f32x4_replace_lane, 0);
            cm.setV(e, f.d);
        } else {
            if (dbl) e.op(Fo.i64_reinterpret) else {
                e.op(Fo.i32_reinterpret);
                e.op(W.i64_ext_u);
            }
            cm.setScalar(e, vlo(f.d));
        }
    }
}

fn fmaSoftSingle(e: *Emit, f: Fast, at: At) void {
    const t0 = cm.l_t;
    const t7 = cm.l_t + 7;
    const neg_a = (f.op & 2) != 0;
    const neg_p = ((f.op >> 1) ^ (f.op & 1)) != 0;
    const checked = e.x.fp_checked;
    const fl = cm.l_irf64;
    {
        // For ALL finite f32 inputs (even subnormals!), p = (f64)n * (f64)m is 100% exact
        // (48-bit mantissa <= 53, exp in [-298, 254] << [-1022, 1023]), and s = fl_f64(p + a')
        // never overflows or underflows f64. If any input is NaN/Inf, s is NaN/Inf so both
        // inRange(f32(s)) and (s == 0.0) are false! Zero input range checks needed!
        const use_f32 = cm.isSOnly(e, f.d) or (e.x.lm.active and e.x.lm.map[cm.l_irf32] != 0xffff);
        if (checked) {
            if (e.simd) cm.getF32(e, f.n) else fp(e, f.n, false);
            e.op(Fo.f64_promote);
            if (neg_p) e.op(Fo.f64_neg);
            if (e.simd) cm.getF32(e, f.m) else fp(e, f.m, false);
            e.op(Fo.f64_promote);
            e.op(Fo.f64_mul);
            if (e.simd) cm.getF32(e, f.a) else fp(e, f.a, false);
            e.op(Fo.f64_promote);
            if (neg_a) e.op(Fo.f64_neg);
            e.op(Fo.f64_add);
            e.tee(fl);
            e.op(Fo.f32_demote);
            if (use_f32) {
                e.tee(cm.l_irf32);
                e.op(Fo.i32_reinterpret);
            } else {
                e.op(Fo.i32_reinterpret);
                e.op(W.i64_ext_u);
                e.tee(t0);
                e.op(W.i32_wrap);
            }
            // inRange(r, false) directly on stack i32 + not an f32 halfway tie in f64:
            e.k32(1);
            e.op(W.i32_shl);
            e.k32(@bitCast(@as(u32, 2 << 24)));
            e.op(W.i32_sub);
            e.k32(@bitCast(@as(u32, (0xff - 3) << 24)));
            e.op(0x49); // i32.lt_u
            e.get(fl);
            e.op(Fo.i64_reinterpret);
            e.k64(0x1fff_ffff);
            e.op(W.i64_and);
            e.k64(0x1000_0000);
            e.op(W.i64_ne);
            e.op(W.i32_and);
            e.op(W.i32_eqz);
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            // Cold path: exact zero (s == 0.0 -> no rounding/UFC/IXC, exact sign); else fpSlow
            // (never handBackFpFail here so rare ties/subnormals never trigger module recompiles).
            e.get(fl);
            e.kf(0.0);
            e.op(Fo.f64_ne);
            e.open(W.@"if", W.void_t);
            fpSlow(e, f, at);
            e.op(W.@"else");
            writeFmaS(e, f, use_f32, t0);
            e.close();
            e.op(W.@"else");
            writeFmaS(e, f, use_f32, t0);
            e.close();
            return;
        }
        // Unchecked (!e.x.fp_checked): keep p in fl+0, a' in fl+2, s in fl+1 for exact/IXC checks.
        e.ptrX();
        e.mem(W.i64_load, 2, fpcr_off);
        e.set(t7);
        if (e.simd) cm.getF32(e, f.n) else fp(e, f.n, false);
        e.op(Fo.f64_promote);
        if (neg_p) e.op(Fo.f64_neg);
        if (e.simd) cm.getF32(e, f.m) else fp(e, f.m, false);
        e.op(Fo.f64_promote);
        e.op(Fo.f64_mul);
        e.tee(fl);
        if (e.simd) cm.getF32(e, f.a) else fp(e, f.a, false);
        e.op(Fo.f64_promote);
        if (neg_a) e.op(Fo.f64_neg);
        e.tee(fl + 2);
        e.op(Fo.f64_add);
        e.tee(fl + 1);
        e.op(Fo.f32_demote);
        if (use_f32) {
            e.tee(cm.l_irf32);
            e.op(Fo.i32_reinterpret);
        } else {
            e.op(Fo.i32_reinterpret);
            e.op(W.i64_ext_u);
            e.tee(t0);
            e.op(W.i32_wrap);
        }
        e.k32(1);
        e.op(W.i32_shl);
        e.k32(@bitCast(@as(u32, 2 << 24)));
        e.op(W.i32_sub);
        e.k32(@bitCast(@as(u32, (0xff - 3) << 24)));
        e.op(0x49); // i32.lt_u
        e.get(fl + 1);
        e.op(Fo.i64_reinterpret);
        e.k64(0x1fff_ffff);
        e.op(W.i64_and);
        e.k64(0x1000_0000);
        e.op(W.i64_ne);
        // Allow exact f32 halfway ties when f64 sum was exact: (s - p == a') & (s - a' == p).
        e.get(fl + 1);
        e.get(fl);
        e.op(Fo.f64_sub);
        e.get(fl + 2);
        e.op(Fo.f64_eq);
        e.get(fl + 1);
        e.get(fl + 2);
        e.op(Fo.f64_sub);
        e.get(fl);
        e.op(Fo.f64_eq);
        e.op(W.i32_and);
        e.op(W.i32_or);
        e.op(W.i32_and);
        fastFrom(e, t7);
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        // Cold path: accept exact zero (s == 0.0) under RMode=nearest & FZ=0; else fpSlow.
        e.get(fl + 1);
        e.kf(0.0);
        e.op(Fo.f64_eq);
        fastFrom(e, t7);
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.open(W.@"if", W.void_t);
        fpSlow(e, f, at);
        e.op(W.@"else");
        writeFmaS(e, f, use_f32, t0);
        e.close();
        e.op(W.@"else");
        ixcSet(e, t7);
        e.op(W.i32_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        if (use_f32) {
            e.get(cm.l_irf32);
            e.op(Fo.f64_promote);
        } else pushSD(e, t0);
        e.get(fl + 1);
        e.op(Fo.f64_ne);
        e.get(fl + 1);
        e.get(fl);
        e.op(Fo.f64_sub);
        e.get(fl + 2);
        e.op(Fo.f64_ne);
        e.op(W.i32_or);
        e.get(fl + 1);
        e.get(fl + 2);
        e.op(Fo.f64_sub);
        e.get(fl);
        e.op(Fo.f64_ne);
        e.op(W.i32_or);
        orIxcIf(e);
        e.close();
        writeFmaS(e, f, use_f32, t0);
        e.close();
    }
}

fn fmaSoftDouble(e: *Emit, f: Fast, at: At) void {
    const t0 = cm.l_t;
    const t7 = cm.l_t + 7;
    const neg_a = (f.op & 2) != 0;
    const neg_p = ((f.op >> 1) ^ (f.op & 1)) != 0;
    const checked = e.x.fp_checked;
    const fl = cm.l_irf64;

    // Double precision: straight-line Dekker TwoProd (or TwoSquare when f.n == f.m) +
    // Knuth TwoSum + single-add + FastTwoSum in fl+0..7 (zero hot-path `if (result i32)`!).
    if (!checked) {
        e.ptrX();
        e.mem(W.i64_load, 2, fpcr_off);
        e.set(t7);
    }
    const is_sq = f.n == f.m;
    const ln_f: u32 = if ((!neg_p or is_sq) and cm.isDOnly(e, f.n)) cm.vloc(f.n) else blk: {
        if (e.simd) cm.getF64(e, f.n) else fp(e, f.n, true);
        if (neg_p and !is_sq) e.op(Fo.f64_neg);
        e.set(fl);
        break :blk fl;
    };
    const lm_f: u32 = if (is_sq) ln_f else if (cm.isDOnly(e, f.m)) cm.vloc(f.m) else blk: {
        if (e.simd) cm.getF64(e, f.m) else fp(e, f.m, true);
        e.set(fl + 1);
        break :blk fl + 1;
    };
    const la_f: u32 = if (!neg_a and cm.isDOnly(e, f.a)) cm.vloc(f.a) else blk: {
        if (e.simd) cm.getF64(e, f.a) else fp(e, f.a, true);
        if (neg_a) e.op(Fo.f64_neg);
        e.set(fl + 2);
        break :blk fl + 2;
    };
    if (is_sq) {
        // Dekker TwoSquare(ln_f) -> (fl+3 = +-p, fl+0 = +-perr): 1 split + 4 ops (saves 7 FP ops!)
        splitDF64(e, ln_f, fl + 4, fl + 5, fl + 3);
        e.get(ln_f);
        e.get(ln_f);
        e.op(Fo.f64_mul);
        e.set(fl + 3); // p_pos
        e.get(fl + 4);
        e.get(fl + 4);
        e.op(Fo.f64_mul);
        e.get(fl + 3);
        e.op(Fo.f64_sub);
        e.get(fl + 4);
        e.get(fl + 4);
        e.op(Fo.f64_add);
        e.get(fl + 5);
        e.op(Fo.f64_mul);
        e.op(Fo.f64_add);
        e.get(fl + 5);
        e.get(fl + 5);
        e.op(Fo.f64_mul);
        e.op(Fo.f64_add);
        if (neg_p) e.op(Fo.f64_neg);
        e.set(fl); // perr
        if (neg_p) {
            e.get(fl + 3);
            e.op(Fo.f64_neg);
            e.set(fl + 3);
        }
    } else {
        // Dekker TwoProd(ln_f, lm_f) -> (fl+3 = p, fl+0 = perr)
        splitDF64(e, ln_f, fl + 4, fl + 5, fl + 3);
        splitDF64(e, lm_f, fl + 6, fl + 7, fl + 3);
        e.get(ln_f);
        e.get(lm_f);
        e.op(Fo.f64_mul);
        e.set(fl + 3); // p
        e.get(fl + 4);
        e.get(fl + 6);
        e.op(Fo.f64_mul);
        e.get(fl + 3);
        e.op(Fo.f64_sub);
        e.get(fl + 4);
        e.get(fl + 7);
        e.op(Fo.f64_mul);
        e.op(Fo.f64_add);
        e.get(fl + 5);
        e.get(fl + 6);
        e.op(Fo.f64_mul);
        e.op(Fo.f64_add);
        e.get(fl + 5);
        e.get(fl + 7);
        e.op(Fo.f64_mul);
        e.op(Fo.f64_add);
        e.set(fl); // perr (fl+0)
    }
    // Knuth TwoSum(p=fl+3, a'=la_f) -> s (fl+4), serr (fl+5, left on stack!)
    twoSumF64(e, fl + 3, la_f, fl + 4, fl + 5, fl + 6);
    // Single-add e (fl+6, left on stack) = serr + perr (fl+0).
    e.get(fl);
    e.op(Fo.f64_add);
    e.tee(fl + 6);
    // Dekker FastTwoSum(s=fl+4, e=fl+6) -> r (fl+3), rerr (fl+7, left on stack!):
    // r = e + s, rerr = -(r - s) + e (bit-exact for |rerr| and rerr == 0).
    e.get(fl + 4);
    e.op(Fo.f64_add);
    e.tee(fl + 3);
    e.get(fl + 4);
    e.op(Fo.f64_sub);
    e.op(Fo.f64_neg);
    e.get(fl + 6);
    e.op(Fo.f64_add);
    e.tee(fl + 7);
    // |rerr| + 2^-52 * |e| < bit-exact threshold 2^(exp(r)-53) * (pow2 ? 0.5-2^-49 : 1.0-2^-48).
    e.op(Fo.f64_abs);
    e.kf(0x1p-52);
    e.get(fl + 6);
    e.op(Fo.f64_abs);
    e.op(Fo.f64_mul);
    e.op(Fo.f64_add);
    e.get(fl + 3);
    e.op(Fo.i64_reinterpret);
    e.tee(t0);
    e.k64(0x7ff0_0000_0000_0000);
    e.op(W.i64_and);
    e.k64(0x0360_0000_0000_0020);
    e.k64(0x0350_0000_0000_0020);
    e.get(t0);
    e.k64(0x000f_ffff_ffff_ffff);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.op(W.select);
    e.op(W.i64_sub);
    e.op(Fo.f64_reinterpret);
    e.op(Fo.f64_lt);
    fmaRangeD(e, t0);
    e.op(W.i32_and);
    const t1 = cm.l_t + 1;
    // fl+1 and fl+2 are dead after TwoProd/TwoSum; compute factor range check ONCE,
    // caching the i32 result in t1 so the cold path never duplicates emitFmaInOkD.
    emitFmaInOkD(e, f, is_sq, fl + 1, fl + 2);
    e.op(W.i64_ext_u);
    e.tee(t1);
    e.op(W.i32_wrap);
    e.op(W.i32_and);
    if (!checked) {
        fastFrom(e, t7);
        e.op(W.i32_and);
    }
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    // Single compact cold path (uses fpSlow directly so rare tiny/tie inputs never cause
    // full-module recompiles): accept exact cancellation or exact zero (restoring -0.0).
    // Exact cancellation: fmaRangeD(t0) & rerr == 0 & serr == 0 (100% exact, no IXC).
    fmaRangeD(e, t0);
    e.get(fl + 7);
    e.kf(0.0);
    e.op(Fo.f64_eq);
    e.op(W.i32_and);
    e.get(fl + 5);
    e.kf(0.0);
    e.op(Fo.f64_eq);
    e.op(W.i32_and);
    // Exact zero: r == 0 & rerr == 0 & e == 0 (100% exact, no IXC).
    e.get(fl + 3);
    e.kf(0.0);
    e.op(Fo.f64_eq);
    e.get(fl + 7);
    e.kf(0.0);
    e.op(Fo.f64_eq);
    e.op(W.i32_and);
    e.get(fl + 6);
    e.kf(0.0);
    e.op(Fo.f64_eq);
    e.op(W.i32_and);
    e.op(W.i32_or);
    e.get(t1);
    e.op(W.i32_wrap);
    e.op(W.i32_and);
    if (!checked) {
        fastFrom(e, t7);
        e.op(W.i32_and);
    }
    e.open(W.@"if", W.void_t);
    // Restore -0.0 when r == 0 and s == -0.0 (no-op for non-zero exact cancellation).
    e.kf(-0.0);
    e.get(fl + 3);
    e.get(fl + 3);
    e.kf(0.0);
    e.op(Fo.f64_eq);
    e.get(fl + 4);
    e.op(Fo.i64_reinterpret);
    e.k64(@as(u64, 1) << 63);
    e.op(W.i64_eq);
    e.op(W.i32_and);
    e.op(W.select);
    e.set(fl + 3);
    writeFmaD(e, f, fl + 3);
    e.op(W.@"else");
    fpSlow(e, f, at);
    e.close();
    e.op(W.@"else");
    // Hot path: fmaRangeD(t0) proved r != 0.0 (no -0.0 restore needed!).
    if (!checked) {
        ixcSet(e, t7);
        e.op(W.i32_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        // Inexact iff rerr != 0 OR (e != 0 && (e - serr != perr || e - perr != serr)).
        e.get(fl + 7);
        e.kf(0.0);
        e.op(Fo.f64_ne);
        e.get(fl + 6);
        e.kf(0.0);
        e.op(Fo.f64_ne);
        e.get(fl + 6);
        e.get(fl + 5);
        e.op(Fo.f64_sub);
        e.get(fl);
        e.op(Fo.f64_ne);
        e.get(fl + 6);
        e.get(fl);
        e.op(Fo.f64_sub);
        e.get(fl + 5);
        e.op(Fo.f64_ne);
        e.op(W.i32_or);
        e.op(W.i32_and);
        e.op(W.i32_or);
        orIxcIf(e);
        e.close();
    }
    writeFmaD(e, f, fl + 3);
    e.close();
}

/// FMADD, FMSUB, FNMADD, FNMSUB where the host's relaxed multiply-adds are
/// fused (jitcore.zig cap_fma): lane 0 of f64x2/f32x4 relaxed_madd (FMADD,
/// FNMSUB) or relaxed_nmadd (FMSUB, FNMADD) of Vn, Vm and Va (negated for
/// FNMADD, FNMSUB). Arm's FPMulAdd negates operands, which
/// for every number (zeros too) is IEEE fma with the product or addend
/// negated, as these ops are. The hot path, one test: FPCR fast, FPSR.IXC
/// set, and a result in range (as FADD's: no operand was a NaN or an
/// infinity, and nothing but IXC can arise). Behind it an exact zero: a
/// zero addend and a zero factor (the result then is a zero, from no
/// flag, unless the other factor is an infinity or a NaN, which the result
/// shows), or factors whose product is a multiple of the smallest denormal
/// (`fineProduct`: a zero result is then an exact cancellation, +0, no
/// flag), with any FPSR and FPCR.FZ clear (one mask test: checking the
/// operands for denormals under FZ here cost about 70 module bytes per op,
/// and module bytes decide how far a region grows within the emit buffer).
/// Anything else calls the interpreter: with FPSR.IXC
/// clear inexactness would need the FMA's error (ErrFma, about 20 more
/// ops), and the state is brief (IXC is sticky). The operands are looked
/// at only for a zero result (extracting them for every cold pass cost
/// the IXC-clear case about 3%). Locals: t0 the result, l_q the double hot-path
/// v128 result, t1 "an exact zero", t4..t6 the operands on the cold path.
fn fmaFused(e: *Emit, f: Fast, at: At) void {
    const dbl = f.h == 1;
    const t0 = cm.l_t;
    const t1 = cm.l_t + 1;
    const t7 = cm.l_t + 7;
    const neg_a = (f.op & 2) != 0;
    const neg_p = ((f.op >> 1) ^ (f.op & 1)) != 0;
    const d_unboxed = dbl and cm.isDOnly(e, f.d);
    const s_unboxed = !dbl and cm.isSOnly(e, f.d);
    const sq_fused = f.n == f.m and ((dbl and cm.isDOnly(e, f.n)) or (!dbl and cm.isSOnly(e, f.n)));
    if (sq_fused) {
        e.get(cm.vloc(f.n));
        e.vop(if (dbl) 0x14 else 0x13); // f64x2/f32x4.splat
        e.tee(cm.l_q);
        e.get(cm.l_q);
    } else {
        for ([_]u8{ f.n, f.m }) |r| {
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
    }
    if (dbl and cm.isDOnly(e, f.a)) {
        e.get(cm.vloc(f.a));
        e.vop(0x14); // f64x2.splat
    } else if (!dbl and cm.isSOnly(e, f.a)) {
        e.get(cm.vloc(f.a));
        e.vop(0x13); // f32x4.splat
    } else {
        cm.getV(e, f.a);
    }
    if (neg_a) e.vop(if (dbl) cm.S.f64x2_neg else cm.S.f32x4_neg);
    e.vop(if (dbl)
        (if (neg_p) cm.S.f64x2_relaxed_nmadd else cm.S.f64x2_relaxed_madd)
    else if (neg_p) cm.S.f32x4_relaxed_nmadd else cm.S.f32x4_relaxed_madd);
    if (e.x.fp_checked and e.x.fp_level == 3) {
        if (d_unboxed) {
            e.vlane(cm.S.f64x2_extract_lane, 0);
            e.set(cm.vloc(f.d));
        } else if (s_unboxed) {
            e.vlane(cm.S.f32x4_extract_lane, 0);
            e.set(cm.vloc(f.d));
        } else {
            if (!deadUpperLane(e.x.member, at.k, f.d, dbl)) {
                k128(e, if (dbl) ~@as(u64, 0) else 0xffff_ffff, 0);
                e.vop(cm.S.v128_and);
            }
            cm.setV(e, f.d);
        }
        return;
    }
    if (d_unboxed) {
        const ft = cm.l_irf64;
        e.vlane(cm.S.f64x2_extract_lane, 0);
        e.tee(ft);
        if (e.x.fp_checked) {
            if (e.x.fp_level == 2) {
                e.get(ft);
                e.op(Fo.f64_ne);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                checkFailed(e, f, at);
                e.get(ft);
                e.set(cm.vloc(f.d));
                if (e.x.fp_calls) e.close();
                return;
            }
            // Level 1: direct stack i64.ge_u out-of-range check (no t0 store/load, no i32.eqz).
            e.op(Fo.i64_reinterpret);
            e.k64(1);
            e.op(W.i64_shl);
            e.k64(@as(u64, 2) << 53);
            e.op(W.i64_sub);
            e.k64(@as(u64, 0x7ff - 3) << 53);
            e.op(W.i64_ge_u);
            return fmaCheckedUnboxedCold(e, f, at, true, ft);
        }
        e.op(Fo.i64_reinterpret);
    } else if (s_unboxed) {
        const ft = cm.l_irf32;
        e.vlane(cm.S.f32x4_extract_lane, 0);
        e.tee(ft);
        if (e.x.fp_checked) {
            if (e.x.fp_level == 2) {
                e.get(ft);
                e.op(Fo.f32_ne);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                checkFailed(e, f, at);
                e.get(ft);
                e.set(cm.vloc(f.d));
                if (e.x.fp_calls) e.close();
                return;
            }
            // Level 1: direct stack i32.ge_u out-of-range check (no i64_ext_u, t0, i32_wrap, i32_eqz).
            e.op(Fo.i32_reinterpret);
            e.k32(1);
            e.op(W.i32_shl);
            e.k32(@bitCast(@as(u32, 2 << 24)));
            e.op(W.i32_sub);
            e.k32(@bitCast(@as(u32, (0xff - 3) << 24)));
            e.op(W.i32_ge_u);
            return fmaCheckedUnboxedCold(e, f, at, false, ft);
        }
        e.op(Fo.i32_reinterpret);
        e.op(W.i64_ext_u);
    } else if (dbl) {
        e.tee(cm.l_q);
        e.vlane(cm.S.i64x2_extract_lane, 0);
        if (e.x.fp_checked and e.x.fp_level == 1) {
            e.k64(1);
            e.op(W.i64_shl);
            e.k64(@as(u64, 2) << 53);
            e.op(W.i64_sub);
            e.k64(@as(u64, 0x7ff - 3) << 53);
            e.op(W.i64_ge_u);
            return fmaCheckedVecCold(e, f, at, true);
        }
    } else {
        e.tee(cm.l_q);
        e.vlane(cm.S.i32x4_extract_lane, 0);
        if (e.x.fp_checked and e.x.fp_level == 1) {
            e.k32(1);
            e.op(W.i32_shl);
            e.k32(@bitCast(@as(u32, 2 << 24)));
            e.op(W.i32_sub);
            e.k32(@bitCast(@as(u32, (0xff - 3) << 24)));
            e.op(W.i32_ge_u);
            return fmaCheckedVecCold(e, f, at, false);
        }
        e.op(W.i64_ext_u);
    }
    e.set(t0);
    if (e.x.fp_checked) return fmaChecked(e, f, at, dbl);
    inRange(e, t0, dbl);
    fastIxc(e, t7);
    e.op(W.i32_and);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    // t1 = "an exact zero", the operands looked at only for a zero result
    e.k64(0);
    e.set(t1);
    isZero(e, t0, dbl);
    e.open(W.@"if", W.void_t);
    const ln = srcLocal(e, vlo(f.n), cm.l_t + 4);
    const lm = srcLocal(e, vlo(f.m), cm.l_t + 5);
    const la = srcLocal(e, vlo(f.a), cm.l_t + 6);
    isZero(e, la, dbl);
    isZero(e, ln, dbl);
    isZero(e, lm, dbl);
    e.op(W.i32_or);
    e.op(W.i32_and);
    // Or factors whose product is a multiple of the smallest denormal (the
    // addend is one too): then a non-zero exact result is at least that
    // and never rounds to zero, so a zero result is the exact one.
    fineProduct(e, ln, lm, dbl);
    e.op(W.i32_or);
    // FPCR allows the fast path and FZ is clear.
    e.get(t7);
    e.k64(@as(u32, @bitCast(fpcr_fast_mask)) | c.FPCR_FZ);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.op(W.i32_and);
    e.op(W.i64_ext_u);
    e.set(t1);
    e.op(W.@"else");
    // Exact non-zero FMA when FPCR is default (RMode=0, FZ=0) and FPSR.IXC == 0:
    //   1) p_raw = a * b is exact over R iff (p_raw == 0 && (a == 0 || b == 0))
    //      or (inMulExactRange(p_raw) && fma(a, b, -p_raw) == 0.0).
    //   2) With p = neg_p ? -p_raw : p_raw, sc = neg_a ? -c : c, and inRange(r),
    //      p + sc == r is exact over R iff (r - p == sc) && (r - sc == p) [Sterbenz].
    inRange(e, t0, dbl);
    fastFrom(e, t7);
    e.op(W.i32_and);
    e.open(W.@"if", W.void_t);
    const t2 = cm.l_t + 2;
    const t3 = cm.l_t + 3;
    const t4 = cm.l_t + 4;
    if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
    if (dbl) cm.getF64(e, f.m) else cm.getF32(e, f.m);
    fop(e, dbl, Fo.f64_mul, Fo.f32_mul);
    popF(e, t2, dbl);
    isZero(e, t2, dbl);
    e.open(W.@"if", W.i32_t);
    if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
    fzero(e, dbl);
    fop(e, dbl, Fo.f64_eq, Fo.f32_eq);
    if (f.m != f.n) {
        if (dbl) cm.getF64(e, f.m) else cm.getF32(e, f.m);
        fzero(e, dbl);
        fop(e, dbl, Fo.f64_eq, Fo.f32_eq);
        e.op(W.i32_or);
    }
    e.op(W.@"else");
    inMulExactRange(e, t2, dbl);
    e.open(W.@"if", W.i32_t);
    emitFmaMulErrZero(e, f.n, f.m, t2, dbl);
    e.op(W.@"else");
    e.k32(0);
    e.close();
    e.close();
    e.open(W.@"if", W.void_t);
    pushF(e, t2, dbl);
    if (neg_p) fop(e, dbl, Fo.f64_neg, Fo.f32_neg);
    popF(e, t3, dbl);
    if (dbl) cm.getF64(e, f.a) else cm.getF32(e, f.a);
    if (neg_a) fop(e, dbl, Fo.f64_neg, Fo.f32_neg);
    popF(e, t4, dbl);
    pushF(e, t0, dbl);
    pushF(e, t3, dbl);
    fop(e, dbl, Fo.f64_sub, Fo.f32_sub);
    pushF(e, t4, dbl);
    fop(e, dbl, Fo.f64_eq, Fo.f32_eq);
    pushF(e, t0, dbl);
    pushF(e, t4, dbl);
    fop(e, dbl, Fo.f64_sub, Fo.f32_sub);
    pushF(e, t3, dbl);
    fop(e, dbl, Fo.f64_eq, Fo.f32_eq);
    e.op(W.i32_and);
    e.op(W.i64_ext_u);
    e.set(t1);
    e.close();
    e.close();
    e.close();
    e.get(t1);
    e.op(W.i32_wrap);
    e.open(W.@"if", W.void_t);
    fmaWrite(e, f, dbl);
    e.op(W.@"else");
    fpSlow(e, f, at);
    e.close();
    e.op(W.@"else");
    fmaWrite(e, f, dbl);
    e.close();
}

fn fmaCheckedZeroGuard(e: *Emit, f: Fast, dbl: bool) void {
    const ln = srcLocal(e, vlo(f.n), cm.l_t + 4);
    const lm = if (f.m == f.n) ln else srcLocal(e, vlo(f.m), cm.l_t + 5);
    if (dbl) cm.getF64(e, f.a) else cm.getF32(e, f.a);
    fzero(e, dbl);
    e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
    isZero(e, ln, dbl);
    if (f.m != f.n) {
        isZero(e, lm, dbl);
        e.op(W.i32_or);
    }
    e.op(W.i32_and);
    fineProduct(e, ln, lm, dbl);
    e.op(W.i32_or);
    e.op(W.i32_and);
    e.op(W.i32_eqz);
}

fn fmaCheckedVecCold(e: *Emit, f: Fast, at: At, dbl: bool) void {
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    e.get(cm.l_q);
    e.vlane(if (dbl) cm.S.f64x2_extract_lane else cm.S.f32x4_extract_lane, 0);
    fzero(e, dbl);
    e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
    fmaCheckedZeroGuard(e, f, dbl);
    e.open(W.@"if", W.void_t);
    if (e.x.fp_calls) {
        fpSlow(e, f, at);
        e.op(W.@"else");
        fmaWrite(e, f, dbl);
        e.close();
        e.op(W.@"else");
        fmaWrite(e, f, dbl);
        e.close();
    } else {
        e.handBackFpFail(at.k, at.pc);
        e.close();
        e.close();
        fmaWrite(e, f, dbl);
    }
}

fn fmaCheckedUnboxedCold(e: *Emit, f: Fast, at: At, dbl: bool, ft: u32) void {
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    e.get(ft);
    fzero(e, dbl);
    e.op(if (dbl) Fo.f64_eq else Fo.f32_eq);
    fmaCheckedZeroGuard(e, f, dbl);
    e.open(W.@"if", W.void_t);
    if (e.x.fp_calls) {
        fpSlow(e, f, at);
        e.op(W.@"else");
        e.get(ft);
        e.set(cm.vloc(f.d));
        e.close();
        e.op(W.@"else");
        e.get(ft);
        e.set(cm.vloc(f.d));
        e.close();
    } else {
        e.handBackFpFail(at.k, at.pc);
        e.close();
        e.close();
        e.get(ft);
        e.set(cm.vloc(f.d));
    }
}

fn fmaWrite(e: *Emit, f: Fast, dbl: bool) void {
    if (dbl and cm.isDOnly(e, f.d)) {
        e.get(cm.l_irf64);
        e.set(cm.vloc(f.d));
    } else if (!dbl and cm.isSOnly(e, f.d)) {
        e.get(cm.l_irf32);
        e.set(cm.vloc(f.d));
    } else if (dbl) {
        e.get(cm.l_q);
        k128(e, ~@as(u64, 0), 0);
        e.vop(cm.S.v128_and);
        cm.setV(e, f.d);
    } else {
        e.get(cm.l_q);
        k128(e, 0xffff_ffff, 0);
        e.vop(cm.S.v128_and);
        cm.setV(e, f.d);
    }
}

/// fmaFused in a member behind an FP entry check (emit.zig `fpEntry`, level
/// e.x.fp_level), with the result in t0 (and in l_q / l_irf64 / l_irf32):
/// FPCR and FPSR need no test. Level 2: only a NaN result goes back to the
/// interpreter; level 1: anything but a result in range or an exact zero
/// (as in fmaFused). A failure hands the op back or calls it (`checkFailed`).
fn fmaChecked(e: *Emit, f: Fast, at: At, dbl: bool) void {
    const t0 = cm.l_t;
    if (e.x.fp_level == 2) {
        pushF(e, t0, dbl);
        pushF(e, t0, dbl);
        fop(e, dbl, Fo.f64_ne, Fo.f32_ne);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        checkFailed(e, f, at);
        fmaWrite(e, f, dbl);
        if (e.x.fp_calls) e.close();
        return;
    }
    // Single flat cold-hinted `if` on `!inRange(t0)`: moves the exact-zero
    // operand checks and `checkFailed` completely out-of-line in TurboFan!
    inRange(e, t0, dbl);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    isZero(e, t0, dbl);
    fmaCheckedZeroGuard(e, f, dbl);
    e.open(W.@"if", W.void_t);
    if (e.x.fp_calls) {
        fpSlow(e, f, at);
        e.op(W.@"else");
        fmaWrite(e, f, dbl);
        e.close();
        e.op(W.@"else");
        fmaWrite(e, f, dbl);
        e.close();
    } else {
        e.handBackFpFail(at.k, at.pc);
        e.close();
        e.close();
        fmaWrite(e, f, dbl);
    }
}

/// The cold path of FMUL, FDIV, FSQRT (t0 the result, t7 FPCR and FPSR):
/// an exact zero from a zero first operand (either for FMUL) under RMode=0
/// and FZ=0 needs no flag; anything else calls fpSlow.
noinline fn coldExactOrZero(e: *Emit, f: Fast, at: At, dbl: bool, ln: u32, lm: u32) void {
    const t0 = cm.l_t;
    const t7 = cm.l_t + 7;
    isZero(e, ln, dbl);
    if (f.kind == .farith and f.op == 0) {
        isZero(e, lm, dbl);
        e.op(W.i32_or);
    }
    if (f.kind == .farith) {
        isZero(e, t0, dbl);
        e.op(W.i32_and);
    }
    fastFrom(e, t7);
    e.op(W.i32_and);
    e.open(W.@"if", W.void_t);
    putRes(e, f, t0);
    e.op(W.@"else");
    if (e.simd and jc.fma_ok and f.kind == .farith and f.op == 0) {
        // Exact non-zero FMUL/FNMUL when FPCR is default and FPSR.IXC == 0:
        // Dekker TwoProd: a*b == fl(a*b) over R iff fma(a, b, -fl(a*b)) == 0.0
        // (for biased exponent >= 54 [f64] / 25 [f32] so residual cannot underflow).
        inMulExactRange(e, t0, dbl);
        fastFrom(e, t7);
        e.op(W.i32_and);
        e.open(W.@"if", W.void_t);
        emitFmaMulErrZero(e, f.n, f.m, t0, dbl);
        e.open(W.@"if", W.void_t);
        putRes(e, f, t0);
        e.op(W.@"else");
        fpSlow(e, f, at);
        e.close();
        e.op(W.@"else");
        fpSlow(e, f, at);
        e.close();
    } else {
        fpSlow(e, f, at);
    }
    e.close();
}

/// Pop the i32 "inexact" and, if set, OR IXC into FPSR.
fn orIxcIf(e: *Emit) void {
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

/// FPSR |= the flags in local l (an i64).
fn orFpsr(e: *Emit, l: u32) void {
    e.ptrX();
    e.ptrX();
    e.mem(W.i32_load, 2, fpsr_off);
    e.get(l);
    e.op(W.i32_wrap);
    e.op(W.i32_or);
    e.mem(W.i32_store, 2, fpsr_off);
}

/// Push the i32 "FPCR.FZ is clear".
fn fzClear(e: *Emit) void {
    e.ptrX();
    e.mem(W.i32_load, 2, fpcr_off);
    e.k32(@bitCast(c.FPCR_FZ));
    e.op(W.i32_and);
    e.op(W.i32_eqz);
}

/// Use wasm truncation for finite magnitudes below 2^63. Outside this
/// interval high significand bits may still contribute to the low word.
fn fjcvtzs(e: *Emit, f: Fast, at: At) void {
    if (e.cpu().priv.a64.isa & c.featureBit(.jscvt) == 0) return e.handBack(at.k, at.pc);
    const input = srcLocal(e, vlo(f.n), cm.l_t + 4);
    const integer = cm.l_t;
    const flags = cm.l_t + 1;
    e.get(input);
    e.k64(0x7fff_ffff_ffff_ffff);
    e.op(W.i64_and);
    e.k64(@bitCast(@as(f64, 0x1p63)));
    e.op(W.i64_lt_u);
    fzClear(e);
    e.op(W.i32_and);
    e.op(W.i32_eqz);
    e.open(W.@"if", W.void_t);
    e.handBack(at.k, at.pc);
    e.close();

    pushF(e, input, true);
    e.op(Fo.i64_trunc_f64_s);
    e.tee(integer);
    e.op(W.i32_wrap);
    e.op(W.i64_ext_u);
    cm.set(e, xs(f.d));

    // Overflow takes priority over inexact. Rounding back to double is
    // exact here: any magnitude above 2^53 was integral to begin with.
    e.k64(c.FPSR_IOC);
    e.k64(c.FPSR_IXC);
    e.k64(0);
    e.get(integer);
    e.op(Fo.f64_convert_i64_s);
    pushF(e, input, true);
    e.op(Fo.f64_ne);
    e.op(W.select);
    e.get(integer);
    e.op(W.i32_wrap);
    e.op(W.i64_ext_s);
    e.get(integer);
    e.op(W.i64_ne);
    e.op(W.select);
    e.set(flags);
    orFpsr(e, flags);

    e.k64(c.Z);
    e.k64(0);
    e.get(flags);
    e.op(W.i64_eqz);
    e.get(input);
    e.k64(1 << 63); // -0 sets neither Z nor IXC
    e.op(W.i64_ne);
    e.op(W.i32_and);
    e.op(W.select);
    e.set(cm.l_nzcv);
    alu.exactNow(e);
}

/// Float to integer, rounded toward zero (Z), nearest with ties away (A)
/// or as `rnd` says (N, P, M), also from fixed point (`fbits`). NaN and
/// saturation set IOC. An in-range fraction sets IXC. Only a
/// subnormal flushed by FPCR.FZ needs the interpreter for IDC.
fn fpToInt(e: *Emit, f: Fast, at: At) void {
    // Zero-branch saturating `trunc_sat` (`0xfc 0x00..0x07`): matches ARMv8's
    // exact NaN->0 / min / max saturation in one native instruction. Exact in
    // strict mode at `fp_level == 2` (FZ=0 and IOC+IXC already set in FPSR) as
    // well as opt-in `CAP_FAST_FP` (`fp_level == 3`).
    if (e.x.fp_checked and e.x.fp_level >= 2) {
        if (f.kind == .cvtz and f.fbits == 0) {
            const dbl = f.h == 1;
            fp(e, f.n, dbl);
            const sub: u8 = (@as(u8, @intFromBool(f.q)) << 2) | (@as(u8, @intFromBool(dbl)) << 1) | @as(u8, @intFromBool(f.op == 1));
            e.op(0xfc);
            e.op(sub); // i32/i64.trunc_sat_f32/f64_{s,u}
            if (!f.q) e.op(W.i64_ext_u);
            if (f.vr) cm.setScalar(e, vlo(f.d)) else cm.set(e, xs(f.d));
            return;
        }
        if (f.kind == .cvtr) {
            const dbl = f.h == 1;
            fp(e, f.n, dbl);
            e.op(switch (f.rnd) {
                0 => if (dbl) Fo.f64_nearest else Fo.f32_nearest,
                1 => if (dbl) W.f64_ceil else Fo.f32_ceil,
                else => if (dbl) Fo.f64_floor else Fo.f32_floor,
            });
            const sub: u8 = (@as(u8, @intFromBool(f.q)) << 2) | (@as(u8, @intFromBool(dbl)) << 1) | @as(u8, @intFromBool(f.op == 1));
            e.op(0xfc);
            e.op(sub);
            if (!f.q) e.op(W.i64_ext_u);
            if (f.vr) cm.setScalar(e, vlo(f.d)) else cm.set(e, xs(f.d));
            return;
        }
        if (f.kind == .cvtz) {
            if (f.h == 1) fp(e, f.n, true) else {
                fp(e, f.n, false);
                e.op(Fo.f64_promote);
            }
            e.kf(@bitCast(@as(u64, 1023 + @as(u64, f.fbits)) << 52));
            e.op(Fo.f64_mul);
            const sub: u8 = (@as(u8, @intFromBool(f.q)) << 2) | 0x02 | @as(u8, @intFromBool(f.op == 1));
            e.op(0xfc);
            e.op(sub);
            if (!f.q) e.op(W.i64_ext_u);
            if (f.vr) cm.setScalar(e, vlo(f.d)) else cm.set(e, xs(f.d));
            return;
        }
        if (f.kind == .cvta and e.x.lm.active and e.x.lm.map[cm.l_irf64 + 2] != 0xffff) {
            const n_is_d = f.h == 1 and cm.isDOnly(e, f.n);
            const fx: u32 = if (n_is_d) cm.vloc(f.n) else cm.l_irf64;
            if (!n_is_d) {
                if (f.h == 1) fp(e, f.n, true) else {
                    fp(e, f.n, false);
                    e.op(Fo.f64_promote);
                }
                e.set(fx);
            }
            if (f.h == 0) {
                e.get(fx);
                e.kf(0.5);
                e.get(fx);
                e.op(Fo.f64_copysign);
                e.op(Fo.f64_add);
            } else {
                roundF64Loc(e, fx, 4, cm.l_irf64 + 2);
            }
            const sub: u8 = (@as(u8, @intFromBool(f.q)) << 2) | 0x02 | @as(u8, @intFromBool(f.op == 1));
            e.op(0xfc);
            e.op(sub);
            if (!f.q) e.op(W.i64_ext_u);
            if (f.vr) cm.setScalar(e, vlo(f.d)) else cm.set(e, xs(f.d));
            return;
        }
    }
    // Direct f32 path for `FCVTZS`/`FCVTZU` under `fp_checked` (fp_level == 1):
    // avoids `f64.promote_f32`, uses compact 5-byte `f32.const` bounds and MVP
    // `i32/i64.trunc_f32_{s,u}` (zero `0xfc` opcodes, exact IOC on saturation/NaN).
    if (e.x.fp_checked and f.kind == .cvtz and f.h == 0 and f.fbits == 0 and
        (cm.isSOnly(e, f.n) or (e.x.lm.active and e.x.lm.map[cm.l_irf32] != 0xffff)))
    {
        const n_is_s = cm.isSOnly(e, f.n);
        const fx: u32 = if (n_is_s) cm.vloc(f.n) else cm.l_irf32;
        if (!n_is_s) {
            fp(e, f.n, false);
            e.set(fx);
        }
        const lo_bits: u32, const hi_bits: u32, const lo_op: u8 = if (f.op == 1)
            .{ 0xbf80_0000, if (f.q) 0x5f80_0000 else 0x4f80_0000, Fo.f32_gt }
        else if (f.q)
            .{ 0xdf00_0000, 0x5f00_0000, Fo.f32_ge }
        else
            .{ 0xcf00_0000, 0x4f00_0000, Fo.f32_ge };
        const width: u6 = if (f.q) 63 else 31;
        const umax: u64 = if (f.q) ~@as(u64, 0) else 0xffff_ffff;
        const smin: u64 = if (f.op == 1) 0 else @as(u64, 1) << width;
        const smax: u64 = if (f.op == 1) umax else (@as(u64, 1) << width) - 1;
        e.get(fx);
        kf32(e, lo_bits);
        e.op(lo_op);
        e.get(fx);
        kf32(e, hi_bits);
        e.op(Fo.f32_lt);
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        e.k64(0);
        e.k64(smin);
        e.k64(smax);
        e.get(fx);
        f32zero(e);
        e.op(Fo.f32_lt);
        e.op(W.select);
        e.get(fx);
        e.get(fx);
        e.op(Fo.f32_ne);
        e.op(W.select);
        if (f.vr) cm.setScalar(e, vlo(f.d)) else cm.set(e, xs(f.d));
        e.ptrX();
        e.ptrX();
        e.mem(W.i32_load, 2, fpsr_off);
        e.k32(c.FPSR_IOC);
        e.op(W.i32_or);
        e.mem(W.i32_store, 2, fpsr_off);
        e.op(W.@"else");
        e.get(fx);
        if (!f.q) {
            e.op(if (f.op == 1) Fo.i32_trunc_f32_u else Fo.i32_trunc_f32_s);
            e.op(W.i64_ext_u);
        } else {
            e.op(if (f.op == 1) Fo.i64_trunc_f32_u else Fo.i64_trunc_f32_s);
        }
        if (f.vr) cm.setScalar(e, vlo(f.d)) else cm.set(e, xs(f.d));
        e.close();
        return;
    }
    // Native f64-local fast path (zero f64.reinterpret_i64 round-trips, zero
    // FPSR/trunc overhead under fp_checked!).
    if (e.x.lm.active and e.x.lm.map[cm.l_irf64 + 2] != 0xffff) {
        const n_is_d = f.h == 1 and f.fbits == 0 and !f.vr and cm.isDOnly(e, f.n);
        const fx: u32 = if (n_is_d) cm.vloc(f.n) else cm.l_irf64;
        const fr = if (f.kind != .cvtz) cm.l_irf64 + 1 else fx;
        const ftmp = cm.l_irf64 + 2;
        if (!n_is_d) {
            if (f.h == 1) {
                fp(e, f.n, true);
            } else {
                fp(e, f.n, false);
                e.op(Fo.f64_promote);
            }
            if (f.fbits != 0) {
                e.kf(@bitCast(@as(u64, 1023 + @as(u64, f.fbits)) << 52));
                e.op(Fo.f64_mul);
            }
            e.set(fx);
        }
        if (f.kind == .cvta and f.h == 0) {
            e.get(fx);
            e.kf(0.5);
            e.get(fx);
            e.op(Fo.f64_copysign);
            e.op(Fo.f64_add);
            e.op(Fo.f64_trunc);
            e.set(fr);
        } else if (f.kind != .cvtz) {
            roundF64Loc(e, fx, if (f.kind == .cvta) 4 else f.rnd, ftmp);
            e.set(fr);
        }
        const lo: f64, const hi: f64 = if (f.op == 1)
            .{ -1.0, if (f.q) 18446744073709551616.0 else 4294967296.0 }
        else if (f.q)
            .{ -9223372036854775808.0 - 2048.0, 9223372036854775808.0 }
        else
            .{ -2147483649.0, 2147483648.0 };
        const width: u6 = if (f.q) 63 else 31;
        const umax: u64 = if (f.q) ~@as(u64, 0) else 0xffff_ffff;
        const smin: u64 = if (f.op == 1) 0 else @as(u64, 1) << width;
        const smax: u64 = if (f.op == 1) umax else (@as(u64, 1) << width) - 1;
        if (!e.x.fp_checked) {
            fzClear(e);
            e.open(W.@"if", W.void_t);
        }
        e.get(fr);
        e.kf(lo);
        e.op(Fo.f64_gt);
        e.get(fr);
        e.kf(hi);
        e.op(Fo.f64_lt);
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        // Cold path: NaN or out-of-range saturation + FPSR.IOC.
        e.k64(0);
        e.k64(smin);
        e.k64(smax);
        e.get(fx);
        e.kf(0.0);
        e.op(Fo.f64_lt);
        e.op(W.select);
        e.get(fx);
        e.get(fx);
        e.op(Fo.f64_ne);
        e.op(W.select);
        if (f.vr) cm.setScalar(e, vlo(f.d)) else cm.set(e, xs(f.d));
        e.ptrX();
        e.ptrX();
        e.mem(W.i32_load, 2, fpsr_off);
        e.k32(c.FPSR_IOC);
        e.op(W.i32_or);
        e.mem(W.i32_store, 2, fpsr_off);
        e.op(W.@"else");
        // Hot path: in-range truncation.
        e.get(fr);
        if (!f.q) {
            e.op(if (f.op == 1) Fo.i32_trunc_f64_u else Fo.i32_trunc_f64_s);
            e.op(W.i64_ext_u);
        } else {
            e.op(if (f.op == 1) Fo.i64_trunc_f64_u else Fo.i64_trunc_f64_s);
        }
        if (f.vr) cm.setScalar(e, vlo(f.d)) else cm.set(e, xs(f.d));
        if (!e.x.fp_checked) {
            e.get(fx);
            e.op(Fo.f64_trunc);
            e.get(fx);
            e.op(Fo.f64_ne);
            orIxcIf(e);
        }
        e.close();
        if (!e.x.fp_checked) {
            e.op(W.@"else");
            fpSlow(e, f, at);
            e.close();
        }
        return;
    }
    const t0 = cm.l_t;
    const t1 = cm.l_t + 1;
    const t2 = cm.l_t + 2;
    const ln = srcLocal(e, vlo(f.n), cm.l_t + 4);
    if (f.h == 1) pushF(e, ln, true) else pushSD(e, ln);
    // Fixed point: * 2^fbits (fbits >= 1) is exact up to an overflow to an
    // infinity, which saturates as the value would.
    if (f.fbits != 0) {
        e.kf(@bitCast(@as(u64, 1023 + @as(u64, f.fbits)) << 52));
        e.op(Fo.f64_mul);
    }
    e.op(Fo.i64_reinterpret);
    e.set(t2);
    // For a binary32 source, adding a signed half in binary64 cannot move an
    // in-range value across the wrong integer. A binary64 source and the
    // other roundings use roundF64 (exact). Keep the source for IXC;
    // range-check the rounded value for IOC.
    const rounded = if (f.kind != .cvtz) cm.l_t + 3 else t2;
    if (f.kind == .cvta and f.h == 0) {
        pushF(e, t2, true);
        e.kf(0.5);
        pushF(e, t2, true);
        e.op(Fo.f64_copysign);
        e.op(Fo.f64_add);
        e.op(Fo.f64_trunc);
        popF(e, rounded, true);
    } else if (f.kind != .cvtz) {
        roundF64(e, t2, if (f.kind == .cvta) 4 else f.rnd, rounded);
        popF(e, rounded, true);
    }
    // The open interval whose values truncate into range (-2^63 - 2048 is
    // the double below -2^63; both bounds fail for a NaN).
    const lo: f64, const hi: f64 = if (f.op == 1)
        .{ -1.0, if (f.q) 18446744073709551616.0 else 4294967296.0 }
    else if (f.q)
        .{ -9223372036854775808.0 - 2048.0, 9223372036854775808.0 }
    else
        .{ -2147483649.0, 2147483648.0 };
    const width: u6 = if (f.q) 63 else 31;
    const umax: u64 = if (f.q) ~@as(u64, 0) else 0xffff_ffff;
    // saturated: NaN 0, negative min, positive max
    const smin: u64 = if (f.op == 1) 0 else @as(u64, 1) << width;
    const smax: u64 = if (f.op == 1) umax else (@as(u64, 1) << width) - 1;
    if (e.x.fp_checked) e.k32(1) else fzClear(e);
    e.open(W.@"if", W.void_t);
    pushF(e, rounded, true);
    e.kf(lo);
    e.op(Fo.f64_gt);
    pushF(e, rounded, true);
    e.kf(hi);
    e.op(Fo.f64_lt);
    e.op(W.i32_and);
    e.open(W.@"if", W.void_t);
    pushF(e, rounded, true);
    e.op(if (f.op == 1) Fo.i64_trunc_f64_u else Fo.i64_trunc_f64_s);
    if (!f.q) andMask(e, 0xffff_ffff);
    e.set(t0);
    // IXC if a fraction was cut off
    pushF(e, t2, true);
    e.op(Fo.f64_trunc);
    pushF(e, t2, true);
    e.op(Fo.f64_ne);
    e.op(W.i64_ext_u);
    e.k64(@ctz(c.FPSR_IXC));
    e.op(W.i64_shl);
    e.set(t1);
    e.op(W.@"else");
    e.k64(0);
    e.k64(smin);
    e.k64(smax);
    e.get(t2);
    e.k64(0);
    e.op(W.i64_lt_s); // the sign bit
    e.op(W.select);
    pushF(e, t2, true);
    pushF(e, t2, true);
    e.op(Fo.f64_ne); // NaN
    e.op(W.select);
    e.set(t0);
    e.k64(c.FPSR_IOC);
    e.set(t1);
    e.close();
    e.get(t0);
    if (f.vr) cm.setScalar(e, vlo(f.d)) else cm.set(e, xs(f.d));
    orFpsr(e, t1);
    e.op(W.@"else");
    fpSlow(e, f, at);
    e.close();
}

/// Push the native f64 local `l` rounded to an integral value (f64 scratch `tmp`).
fn roundF64Loc(e: *Emit, l: u32, rnd: u8, tmp: u32) void {
    e.get(l);
    switch (rnd) {
        0 => e.op(Fo.f64_nearest),
        1 => e.op(W.f64_ceil),
        2 => e.op(Fo.f64_floor),
        3 => e.op(Fo.f64_trunc),
        else => {
            e.op(Fo.f64_trunc);
            e.tee(tmp);
            e.kf(1.0);
            e.get(l);
            e.op(Fo.f64_copysign);
            e.op(Fo.f64_add);
            e.get(tmp);
            e.get(l);
            e.get(tmp);
            e.op(Fo.f64_sub);
            e.op(Fo.f64_abs);
            e.kf(0.5);
            e.op(W.f64_ge);
            e.op(W.select);
        },
    }
}

fn f32zero(e: *Emit) void {
    e.op(0x43); // f32.const 0
    e.ops(&.{ 0, 0, 0, 0 });
}

fn kf32(e: *Emit, bits_: u32) void {
    e.op(0x43); // f32.const
    e.ops(&.{ @truncate(bits_), @truncate(bits_ >> 8), @truncate(bits_ >> 16), @truncate(bits_ >> 24) });
}

/// Write the result in local l to Sd/Dd, its sign flipped for FNMUL (Arm's
/// FPNeg of the product, also of a NaN).
fn putRes(e: *Emit, f: Fast, l: u32) void {
    e.get(l);
    if (f.neg) {
        e.k64(if (f.h == 1) @as(u64, 1) << 63 else 1 << 31);
        e.op(W.i64_xor);
    }
    cm.setScalar(e, vlo(f.d));
}

/// Push the f64 in local l (raw bits) rounded to an integral value: rnd 0
/// to nearest with ties to even, 1 towards +inf, 2 towards -inf, 3 towards
/// zero, 4 to nearest with ties away (the truncation, one more away from
/// zero where the cut fraction, exact, is at least a half; local tmp holds
/// the truncation). Exact (IEEE roundToIntegral), a zero result keeps the
/// sign, infinities stay; a NaN gives some NaN (callers exclude it).
fn roundF64(e: *Emit, l: u32, rnd: u8, tmp: u32) void {
    pushF(e, l, true);
    switch (rnd) {
        0 => e.op(Fo.f64_nearest),
        1 => e.op(W.f64_ceil),
        2 => e.op(Fo.f64_floor),
        3 => e.op(Fo.f64_trunc),
        else => {
            e.op(Fo.f64_trunc);
            popF(e, tmp, true);
            pushF(e, tmp, true);
            e.kf(1.0);
            pushF(e, l, true);
            e.op(Fo.f64_copysign);
            e.op(Fo.f64_add);
            pushF(e, tmp, true);
            pushF(e, l, true);
            pushF(e, tmp, true);
            e.op(Fo.f64_sub);
            e.op(Fo.f64_abs);
            e.kf(0.5);
            e.op(W.f64_ge);
            e.op(W.select);
        },
    }
}

/// FRINTN, FRINTP, FRINTM, FRINTZ, FRINTA, FRINTX, FRINTI (S, D): the
/// value in binary64 (a single's is exact there) rounded by roundF64,
/// FRINTX and FRINTI by FPCR.RMode (all four roundings, one picked by a
/// select), narrowed back exactly. The fast path: the operand is not a NaN
/// (quieting, DN, IOC) and, with FPCR.FZ set, not a denormal (IDC, a
/// flushed zero). Then no flag arises but FRINTX's IXC (the result differs
/// from the operand), and wasm's result is Arm's. Locals: t0 the result,
/// t2 the operand as a double, t3 scratch, t4 the operand where Vn has no
/// local of its own, t7 FPCR and FPSR (FRINTX, FRINTI).
fn frint(e: *Emit, f: Fast, at: At) void {
    const dbl = f.h == 1;
    if (e.x.fp_checked and e.x.fp_level == 3) {
        if (f.rnd != 4) {
            const opc: u8 = switch (f.rnd) {
                0, 6, 7 => if (dbl) Fo.f64_nearest else Fo.f32_nearest,
                1 => if (dbl) W.f64_ceil else Fo.f32_ceil,
                2 => if (dbl) Fo.f64_floor else Fo.f32_floor,
                else => if (dbl) Fo.f64_trunc else Fo.f32_trunc,
            };
            if (dbl and cm.isDOnly(e, f.d)) {
                cm.getF64(e, f.n);
                e.op(opc);
                e.set(cm.vloc(f.d));
            } else if (!dbl and cm.isSOnly(e, f.d)) {
                cm.getF32(e, f.n);
                e.op(opc);
                e.set(cm.vloc(f.d));
            } else if (e.simd) {
                k128(e, 0, 0);
                if (dbl) cm.getF64(e, f.n) else cm.getF32(e, f.n);
                e.op(opc);
                e.vlane(if (dbl) cm.S.f64x2_replace_lane else cm.S.f32x4_replace_lane, 0);
                cm.setV(e, f.d);
            } else {
                fp(e, f.n, dbl);
                e.op(opc);
                if (dbl) e.op(Fo.i64_reinterpret) else {
                    e.op(Fo.i32_reinterpret);
                    e.op(W.i64_ext_u);
                }
                cm.setScalar(e, vlo(f.d));
            }
            return;
        }
        if (e.x.lm.active and e.x.lm.map[cm.l_irf64 + 2] != 0xffff) {
            const n_is_d = dbl and cm.isDOnly(e, f.n);
            const fx: u32 = if (n_is_d) cm.vloc(f.n) else cm.l_irf64;
            if (!n_is_d) {
                if (dbl) fp(e, f.n, true) else {
                    fp(e, f.n, false);
                    e.op(Fo.f64_promote);
                }
                e.set(fx);
            }
            if (dbl and cm.isDOnly(e, f.d)) {
                roundF64Loc(e, fx, 4, cm.l_irf64 + 2);
                e.set(cm.vloc(f.d));
            } else if (!dbl and cm.isSOnly(e, f.d)) {
                roundF64Loc(e, fx, 4, cm.l_irf64 + 2);
                e.op(Fo.f32_demote);
                e.set(cm.vloc(f.d));
            } else if (e.simd) {
                k128(e, 0, 0);
                roundF64Loc(e, fx, 4, cm.l_irf64 + 2);
                if (!dbl) e.op(Fo.f32_demote);
                e.vlane(if (dbl) cm.S.f64x2_replace_lane else cm.S.f32x4_replace_lane, 0);
                cm.setV(e, f.d);
            } else {
                roundF64Loc(e, fx, 4, cm.l_irf64 + 2);
                if (dbl) e.op(Fo.i64_reinterpret) else {
                    e.op(Fo.f32_demote);
                    e.op(Fo.i32_reinterpret);
                    e.op(W.i64_ext_u);
                }
                cm.setScalar(e, vlo(f.d));
            }
            return;
        }
    }
    // Direct f32 path for `FRINT[NPMZXI]` under `fp_checked` (FZ=0, RMode=0, IXC=1):
    // avoids `f64.promote_f32` + `f32.demote_f64` round-trip, checking only NaN.
    if (!dbl and e.x.fp_checked and f.rnd != 4 and
        (cm.isSOnly(e, f.n) or (e.x.lm.active and e.x.lm.map[cm.l_irf32] != 0xffff)))
    {
        const n_is_s = cm.isSOnly(e, f.n);
        const fx: u32 = if (n_is_s) cm.vloc(f.n) else cm.l_irf32;
        if (!n_is_s) {
            fp(e, f.n, false);
            e.set(fx);
        }
        e.get(fx);
        e.get(fx);
        e.op(Fo.f32_ne);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        fpSlow(e, f, at);
        e.op(W.@"else");
        const opc: u8 = switch (f.rnd) {
            0, 6, 7 => Fo.f32_nearest,
            1 => Fo.f32_ceil,
            2 => Fo.f32_floor,
            else => Fo.f32_trunc,
        };
        if (cm.isSOnly(e, f.d)) {
            e.get(fx);
            e.op(opc);
            e.set(cm.vloc(f.d));
        } else if (e.simd) {
            k128(e, 0, 0);
            e.get(fx);
            e.op(opc);
            e.vlane(cm.S.f32x4_replace_lane, 0);
            cm.setV(e, f.d);
        } else {
            e.get(fx);
            e.op(opc);
            e.op(Fo.i32_reinterpret);
            e.op(W.i64_ext_u);
            cm.setScalar(e, vlo(f.d));
        }
        e.close();
        return;
    }
    const t7 = cm.l_t + 7;
    const dyn = f.rnd >= 6;
    if (e.x.lm.active and e.x.lm.map[cm.l_irf64 + 2] != 0xffff) {
        const n_is_d = dbl and cm.isDOnly(e, f.n);
        const fx: u32 = if (n_is_d) cm.vloc(f.n) else cm.l_irf64;
        const fr = cm.l_irf64 + 1;
        const ftmp = cm.l_irf64 + 2;
        if (!n_is_d) {
            if (dbl) fp(e, f.n, true) else {
                fp(e, f.n, false);
                e.op(Fo.f64_promote);
            }
            e.set(fx);
        }
        if (dyn) {
            if (e.x.fp_checked) {
                // fp_checked => RMode == 0 (nearest) and FZ == 0.
                roundF64Loc(e, fx, 0, ftmp);
            } else {
                e.ptrX();
                e.mem(W.i64_load, 2, fpcr_off);
                e.set(t7);
                roundF64Loc(e, fx, 0, ftmp);
                roundF64Loc(e, fx, 1, ftmp);
                rmodeBitClear(e, t7, c.FPCR_RMODE_SHIFT);
                e.op(W.select);
                roundF64Loc(e, fx, 2, ftmp);
                roundF64Loc(e, fx, 3, ftmp);
                rmodeBitClear(e, t7, c.FPCR_RMODE_SHIFT);
                e.op(W.select);
                rmodeBitClear(e, t7, c.FPCR_RMODE_SHIFT + 1);
                e.op(W.select);
            }
        } else roundF64Loc(e, fx, f.rnd, ftmp);
        e.set(fr);
        if (e.x.fp_checked) {
            e.get(fx);
            e.get(fx);
            e.op(W.f64_ne);
        } else {
            e.get(fx);
            e.get(fx);
            e.op(W.f64_eq);
            if (dyn) {
                e.get(t7);
                e.op(W.i32_wrap);
                e.k32(@bitCast(c.FPCR_FZ));
                e.op(W.i32_and);
                e.op(W.i32_eqz);
            } else {
                fzClear(e);
            }
            e.op(W.i32_and);
            e.op(W.i32_eqz);
        }
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        fpSlow(e, f, at);
        e.op(W.@"else");
        if (f.rnd == 6 and !e.x.fp_checked) {
            e.get(fr);
            e.get(fx);
            e.op(W.f64_ne);
            orIxcIf(e);
        }
        if (dbl and cm.isDOnly(e, f.d)) {
            e.get(fr);
            e.set(cm.vloc(f.d));
        } else if (!dbl and cm.isSOnly(e, f.d)) {
            e.get(fr);
            e.op(Fo.f32_demote);
            e.set(cm.vloc(f.d));
        } else if (e.simd) {
            k128(e, 0, 0);
            e.get(fr);
            if (!dbl) e.op(Fo.f32_demote);
            e.vlane(if (dbl) cm.S.f64x2_replace_lane else cm.S.f32x4_replace_lane, 0);
            cm.setV(e, f.d);
        } else {
            e.get(fr);
            if (dbl) e.op(Fo.i64_reinterpret) else {
                e.op(Fo.f32_demote);
                e.op(Fo.i32_reinterpret);
                e.op(W.i64_ext_u);
            }
            cm.setScalar(e, vlo(f.d));
        }
        e.close();
        return;
    }
    const t0 = cm.l_t;
    const t2 = cm.l_t + 2;
    const t3 = cm.l_t + 3;
    const ln = srcLocal(e, vlo(f.n), cm.l_t + 4);
    if (dbl) pushF(e, ln, true) else pushSD(e, ln);
    e.op(Fo.i64_reinterpret);
    e.set(t2);
    if (dyn) {
        e.ptrX();
        e.mem(W.i64_load, 2, fpcr_off);
        e.set(t7);
        // RMode (FPCR bits 23..22): bit 22 picks ceil over nearest and
        // trunc over floor, bit 23 the second pair.
        roundF64(e, t2, 0, t3);
        roundF64(e, t2, 1, t3);
        rmodeBitClear(e, t7, c.FPCR_RMODE_SHIFT);
        e.op(W.select);
        roundF64(e, t2, 2, t3);
        roundF64(e, t2, 3, t3);
        rmodeBitClear(e, t7, c.FPCR_RMODE_SHIFT);
        e.op(W.select);
        rmodeBitClear(e, t7, c.FPCR_RMODE_SHIFT + 1);
        e.op(W.select);
    } else roundF64(e, t2, f.rnd, t3);
    if (!dbl) e.op(Fo.f32_demote);
    popF(e, t0, dbl);
    pushF(e, t2, true);
    pushF(e, t2, true);
    e.op(W.f64_eq);
    if (!e.x.fp_checked) {
        if (dyn) {
            e.get(t7);
            e.op(W.i32_wrap);
            e.k32(@bitCast(c.FPCR_FZ));
            e.op(W.i32_and);
            e.op(W.i32_eqz);
        } else {
            fzClear(e);
        }
        e.op(W.i32_and);
    }
    e.open(W.@"if", W.void_t);
    if (f.rnd == 6) { // FRINTX: IXC when the value changed
        if (dbl) pushF(e, t0, true) else pushSD(e, t0);
        pushF(e, t2, true);
        e.op(W.f64_ne);
        orIxcIf(e);
    }
    e.get(t0);
    cm.setScalar(e, vlo(f.d));
    e.op(W.@"else");
    fpSlow(e, f, at);
    e.close();
}

/// Push the i32 "bit `b` of the FPCR in local l (FPCR and FPSR) is clear".
fn rmodeBitClear(e: *Emit, l: u32, b: u6) void {
    e.get(l);
    e.k64(@as(u64, 1) << b);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
}

/// Push the i32 "FPSR.IXC is set" from FPCR and FPSR as loaded into local l.
fn ixcSet(e: *Emit, l: u32) void {
    e.get(l);
    e.k64(@as(u64, c.FPSR_IXC) << 32);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.op(W.i32_eqz);
}

/// Push the i32 "the biased exponent fields of the floats in locals la and
/// lb add up to at least 151 (single) or 1076 (double)": the units in the
/// last place of normal factors then multiply to at least the smallest
/// denormal (2^(ea - 150) * 2^(eb - 150) >= 2^-149, 2^(ea - 1075) * 2^(eb -
/// 1075) >= 2^-1074); a denormal or zero factor counts as exponent 0, less
/// than its own, so the test is conservative.
fn fineProduct(e: *Emit, la: u32, lb: u32, dbl: bool) void {
    if (la == lb) {
        e.get(la);
        e.k64(if (dbl) 52 else 23);
        e.op(W.i64_shr_u);
        e.k64(if (dbl) 0x7ff else 0xff);
        e.op(W.i64_and);
        e.k64(if (dbl) 538 else 76);
        e.op(W.i64_ge_u);
        return;
    }
    for ([_]u32{ la, lb }, 0..) |l, i| {
        e.get(l);
        e.k64(if (dbl) 52 else 23);
        e.op(W.i64_shr_u);
        e.k64(if (dbl) 0x7ff else 0xff);
        e.op(W.i64_and);
        if (i == 1) e.op(W.i64_add);
    }
    e.k64(if (dbl) 1076 else 151);
    e.op(W.i64_ge_u);
}

// ---- unit tests -----------------------------------------------------------------

const kt = @import("kindtest.zig");
const mach = @import("../machine.zig");

fn runParity(code_words: []const u32, init_regs: *const c.Regs) !c.Regs {
    const gpa = std.testing.allocator;
    var m1 = try mach.Machine.init(gpa);
    defer m1.deinit();
    var m2 = try mach.Machine.init(gpa);
    defer m2.deinit();

    inline for (.{ &m1, &m2 }) |m| {
        m.mapData(kt.data_va, 4);
        m.code(kt.code_va, code_words);
        // Trailing SVC #0 terminates execution cleanly.
        const svc_off = code_words.len * 4;
        std.mem.writeInt(u32, m.at(kt.code_va + svc_off)[0..4], 0xd400_0001, .little);
        m.regs = init_regs.*;
        m.regs.pc = kt.code_va;
        m.regs.sp = kt.data_va + 0x1800;
        m.regs.x[20] = kt.data_va + 0x200;
        m.regs.x[21] = kt.data_va + 0x800;
    }

    const ev1 = m1.run(10_000);
    const ev2 = m2.runRef(10_000);
    try std.testing.expectEqual(ev2, ev1);
    try std.testing.expectEqual(m2.cpu.icount, m1.cpu.icount);
    try std.testing.expectEqualSlices(u64, &m2.regs.x, &m1.regs.x);
    try std.testing.expectEqual(m2.regs.sp, m1.regs.sp);
    try std.testing.expectEqual(m2.regs.pc, m1.regs.pc);
    try std.testing.expectEqual(m2.regs.nzcv, m1.regs.nzcv);
    try std.testing.expectEqual(m2.regs.fpcr, m1.regs.fpcr);
    try std.testing.expectEqual(m2.regs.fpsr, m1.regs.fpsr);
    try std.testing.expectEqualSlices(u128, &m2.regs.v, &m1.regs.v);
    for (0..4) |p| {
        const va = kt.data_va + p * 4096;
        try std.testing.expectEqualSlices(u8, m2.at(va)[0..4096], m1.at(va)[0..4096]);
    }
    return m1.regs;
}

test "a64 jit: generic, MRS constant system registers" {
    const words = [_]u32{
        0xd53b_0020 | 0, // mrs x0, CTR_EL0
        0xd53b_e000 | 1, // mrs x1, CNTFRQ_EL0
        0xd53b_d060 | 2, // mrs x2, TPIDRRO_EL0
        0xd538_0000 | 3, // mrs x3, MIDR_EL1
        0xd538_00a0 | 4, // mrs x4, MPIDR_EL1
        0xd538_00c0 | 5, // mrs x5, REVIDR_EL1
        0xd53b_00e0 | 6, // mrs x6, DCZID_EL0
    };
    for (words) |w| {
        const f = decode(w) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(Kind.mrs_k, f.kind);
    }
    var init_r: c.Regs = .{};
    const r = try runParity(&words, &init_r);
    try std.testing.expectEqual(branch.ctr, r.x[0]);
    try std.testing.expectEqual(branch.cntfrq, r.x[1]);
    try std.testing.expectEqual(@as(u64, 0), r.x[2]);
    try std.testing.expectEqual(branch.midr, r.x[3]);
    try std.testing.expectEqual(branch.mpidr, r.x[4]);
    try std.testing.expectEqual(@as(u64, 0), r.x[5]);
    try std.testing.expectEqual(branch.dczid, r.x[6]);
}

test "a64 jit: generic, LDNP/STNP/LDPSW parity" {
    // Verify STNP/LDNP (W, X, S, D, Q) and LDPSW (offset, pre-index, post-index)
    // match the reference interpreter bit-for-bit.
    const prog = [_]u32{
        0x2800_0680, // stnp w0, w1, [x20, #0]
        0x2840_0e82, // ldnp w2, w3, [x20, #0]
        0xa801_1684, // stnp x4, x5, [x20, #16]
        0xa841_1e86, // ldnp x6, x7, [x20, #16]
        0x2c02_0680, // stnp s0, s1, [x20, #16] (scaled 4: imm7=4 -> +16)
        0x2c42_0e82, // ldnp s2, s3, [x20, #16]
        0x6c04_1684, // stnp d4, d5, [x20, #64] (scaled 8: imm7=8 -> +64)
        0x6c44_1e86, // ldnp d6, d7, [x20, #64]
        0xac04_2688, // stnp q8, q9, [x20, #128] (scaled 16: imm7=8 -> +128)
        0xac44_2e8a, // ldnp q10, q11, [x20, #128]
        // LDPSW: offset, pre-index, post-index with negative 32-bit words
        0x2800_06a0, // stnp w0, w1, [x21, #0]
        0x2801_06a0, // stnp w0, w1, [x21, #8]
        0x6940_26a8, // ldpsw x8, x9, [x21, #0]
        0x69c1_2eaa, // ldpsw x10, x11, [x21, #8]!
        0x68c1_36ac, // ldpsw x12, x13, [x21], #8
    };
    var init_r: c.Regs = .{};
    init_r.x[0] = 0x8000_0001; // negative i32 -> sign-extends to 0xffff_ffff_8000_0001
    init_r.x[1] = 0x7fff_fffe; // positive i32 -> sign-extends to 0x0000_0000_7fff_fffe
    init_r.x[4] = 0xdead_beef_cafe_babe;
    init_r.x[5] = 0x0123_4567_89ab_cdef;
    init_r.v[0] = 0xaaaa_bbbb_3f80_0000;
    init_r.v[1] = 0xcccc_dddd_bf80_0000;
    init_r.v[4] = 0x1111_2222_3333_4444_4009_21fb_5444_2d18;
    init_r.v[5] = 0x5555_6666_7777_8888_bff0_0000_0000_0000;
    init_r.v[8] = (@as(u128, 0x0102_0304_0506_0708) << 64) | 0x090a_0b0c_0d0e_0f10;
    init_r.v[9] = (@as(u128, 0xf1f2_f3f4_f5f6_f7f8) << 64) | 0xf9fa_fbfc_fdfe_ff00;
    const r = try runParity(&prog, &init_r);
    try std.testing.expectEqual(@as(u64, 0xffff_ffff_8000_0001), r.x[8]);
    try std.testing.expectEqual(@as(u64, 0x0000_0000_7fff_fffe), r.x[9]);
    try std.testing.expectEqual(r.x[8], r.x[10]);
    try std.testing.expectEqual(r.x[9], r.x[11]);
    try std.testing.expectEqual(r.x[8], r.x[12]);
    try std.testing.expectEqual(r.x[9], r.x[13]);
    try std.testing.expectEqual(@as(u64, 0x3f80_0000), @as(u64, @truncate(r.v[2])));
    try std.testing.expectEqual(@as(u128, 0x3f80_0000), r.v[2]);
    try std.testing.expectEqual(init_r.v[8], r.v[10]);
    try std.testing.expectEqual(init_r.v[9], r.v[11]);
}

test "a64 jit: generic, zero-guard FMOV/FABS/FNEG/FCSEL/CVTF on sNaN and non-default FPCR" {
    // Per ARMv8, FMOV (imm/reg/GPR<->FPR), FABS, FNEG, FCSEL never trap, never
    // modify FPSR, and never quiet/canonicalize NaNs regardless of FPCR.DN/FZ/RMode.
    // SCVTF/UCVTF Dd, Wn[, #fbits] are always exact (<=32 bits in f64) with zero flags.
    const prog = [_]u32{
        0x1e60_4001, // fmov d1, d0       (sNaN payload preserved)
        0x1e60_c002, // fabs d2, d0       (clears sign of -sNaN without quieting)
        0x1e61_4003, // fneg d3, d0       (flips sign of sNaN without quieting)
        0x1e61_0c04, // fcsel d4, d0, d1, eq
        0x1e62_1c05, // fcsel d5, d0, d2, ne
        0x1e70_1006, // fmov d6, #1.0
        0x9e66_0000, // fmov x0, d0
        0x9e67_0007, // fmov d7, x0
        0x1e20_4109, // fmov s9, s8       (single sNaN)
        0x1e20_c10a, // fabs s10, s8
        0x1e21_410b, // fneg s11, s8
        0x1e29_0d0c, // fcsel s12, s8, s9, eq
        0x1e26_0101, // fmov w1, s8
        0x1e27_002d, // fmov s13, w1
        0x1e62_004e, // scvtf d14, w2     (zero-guard 32->f64)
        0x1e63_006f, // ucvtf d15, w3     (zero-guard u32->f64)
        0x1e42_c050, // scvtf d16, w2, #16 (fixed-point 32->f64)
        0x1e43_a071, // ucvtf d17, w3, #24 (fixed-point u32->f64)
        0x1e62_03f2, // scvtf d18, wzr    (0 -> +0.0 even in RM mode!)
    };
    const fpcrs = [_]u32{
        0,
        c.FPCR_DN | c.FPCR_FZ | (0 << c.FPCR_RMODE_SHIFT),
        c.FPCR_DN | c.FPCR_FZ | (1 << c.FPCR_RMODE_SHIFT),
        c.FPCR_DN | c.FPCR_FZ | (2 << c.FPCR_RMODE_SHIFT),
        c.FPCR_DN | c.FPCR_FZ | (3 << c.FPCR_RMODE_SHIFT),
    };
    for (fpcrs) |fc| {
        var init_r: c.Regs = .{};
        init_r.fpcr = fc;
        init_r.fpsr = 0;
        init_r.nzcv = c.Z; // EQ holds
        init_r.v[0] = 0xfff0_0000_0000_1234; // negative double sNaN with payload
        init_r.v[8] = 0xff80_0567; // negative single sNaN with payload
        init_r.x[2] = 0x8000_0001; // negative i32 (-2147483647)
        init_r.x[3] = 0xffff_ffff; // max u32
        const r = try runParity(&prog, &init_r);
        try std.testing.expectEqual(@as(u32, 0), r.fpsr);
        try std.testing.expectEqual(@as(u128, 0xfff0_0000_0000_1234), r.v[1]);
        try std.testing.expectEqual(@as(u128, 0x7ff0_0000_0000_1234), r.v[2]);
        try std.testing.expectEqual(@as(u128, 0x7ff0_0000_0000_1234), r.v[3]);
        try std.testing.expectEqual(@as(u128, 0xff80_0567), r.v[9]);
        try std.testing.expectEqual(@as(u128, 0x7f80_0567), r.v[10]);
        try std.testing.expectEqual(@as(u128, 0x7f80_0567), r.v[11]);
        try std.testing.expectEqual(@as(u128, 0), r.v[18]); // +0.0 even under RM!
    }
}

fn genStrictBatch(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const vreg = struct {
        fn f(rr: std.Random) u32 {
            return rr.uintLessThan(u32, 8);
        }
    }.f;
    const x9: u32 = 9;
    switch (r.uintLessThan(u32, 16)) {
        0 => { // 2-op FMUL + FADD (strict fp_level == 1 2-op batching!)
            const dbl: u32 = r.uintLessThan(u32, 2) << 22;
            const d = vreg(r);
            out[0] = 0x1e20_0800 | dbl | (vreg(r) << 16) | (vreg(r) << 5) | d; // fmul
            out[1] = 0x1e20_2800 | dbl | (vreg(r) << 16) | (d << 5) | d; // fadd
            return 2;
        },
        1 => { // raytrace pattern: FSQRT + FMOV D, X + FIMM + FMADD + FCVTZS
            const d = vreg(r);
            const n = vreg(r);
            const a = (d + 1) & 7;
            out[0] = 0x1e61_c000 | (n << 5) | d; // fsqrt dD, dN
            out[1] = 0x9e67_0000 | (kt.anyReg(r) << 5) | n; // fmov dN, xR
            out[2] = 0x1e6c_1000 | a; // fmov dA, #0.5
            out[3] = 0x1f40_0000 | (n << 16) | (a << 10) | (d << 5) | d; // fmadd dD, dD, dN, dA
            out[4] = 0x1e78_0000 | (d << 5) | kt.dst(r); // fcvtzs wD, dD
            return 5;
        },
        2 => { // Bridged SCVTF + FADD + FCSEL + FMIN + FMUL
            const dbl: u32 = r.uintLessThan(u32, 2) << 22;
            const d0 = vreg(r);
            const d1 = (d0 + 1) & 7;
            out[0] = 0x1e22_0000 | dbl | (kt.anyReg(r) << 5) | d0; // scvtf s/d0, wR
            out[1] = 0x1e20_2800 | dbl | (vreg(r) << 16) | (d0 << 5) | d1; // fadd
            out[2] = 0x1e20_0c00 | dbl | (d0 << 16) | (r.uintLessThan(u32, 16) << 12) | (d1 << 5) | d0; // fcsel
            out[3] = 0x1e20_5800 | dbl | (vreg(r) << 16) | (d0 << 5) | d0; // fmin
            out[4] = 0x1e20_0800 | dbl | (d1 << 16) | (d0 << 5) | d0; // fmul
            return 5;
        },
        3 => { // Pure FMIN/FMAX clamping chain (emitRangeRun Case 1)
            const dbl: u32 = r.uintLessThan(u32, 2) << 22;
            const d = vreg(r);
            out[0] = 0x1e20_4800 | dbl | (vreg(r) << 16) | (r.uintLessThan(u32, 4) << 12) | (vreg(r) << 5) | d;
            out[1] = 0x1e20_4800 | dbl | (vreg(r) << 16) | (r.uintLessThan(u32, 4) << 12) | (d << 5) | d;
            out[2] = 0x1e20_4800 | dbl | (vreg(r) << 16) | (r.uintLessThan(u32, 4) << 12) | (d << 5) | d;
            return 3;
        },
        4 => { // Pure FCVT D, S widening chain (emitRangeRun Case 2)
            out[0] = 0x1e22_c000 | (0 << 5) | 4; // fcvt d4, s0
            out[1] = 0x1e22_c000 | (1 << 5) | 5; // fcvt d5, s1
            out[2] = 0x1e22_c000 | (2 << 5) | 6; // fcvt d6, s2
            return 3;
        },
        5 => { // 2-op mixed FCVT + FMIN/FMAX (emitRangeRun Case 3)
            const d = vreg(r);
            out[0] = 0x1e22_c000 | (vreg(r) << 5) | d; // fcvt dD, sN
            out[1] = 0x1e60_4800 | (vreg(r) << 16) | (r.uintLessThan(u32, 4) << 12) | (d << 5) | d; // fmax/min/nm
            return 2;
        },
        6 => { // Mixed v128 + scalar FP (forces v0..v1 to be v128 while v4..v7 are s_only/d_only)
            const dbl: u32 = r.uintLessThan(u32, 2) << 22;
            out[0] = if (dbl != 0) 0x4e61_d400 else 0x4e21_d400; // fadd v0.2d/4s, v0, v1
            out[1] = 0x1e20_2800 | dbl | (0 << 16) | (4 << 5) | 1; // fadd s/d1, s/d4, s/d0
            out[2] = 0x1e20_0800 | dbl | (5 << 16) | (1 << 5) | 4; // fmul s/d4, s/d1, s/d5
            out[3] = 0x1e20_2800 | dbl | (1 << 16) | (4 << 5) | 0; // fadd s/d0, s/d4, s/d1
            return 4;
        },
        7, 8 => { // Edge float values (NaN, sNaN, Inf, subnormals, +-0, huge/tiny)
            const vd = vreg(r);
            const dbl = r.boolean();
            const exps = [_]u32{ 0, 1, 2, 0x3fe, 0x3ff, 0x41e, 0x41f, 0x43e, 0x7fe, 0x7ff };
            const sexps = [_]u32{ 0, 1, 2, 0x7e, 0x7f, 0x9e, 0x9f, 0xfe, 0xff };
            const sign: u32 = r.uintLessThan(u32, 2) << 15;
            if (dbl) {
                const top = sign | (exps[r.uintLessThan(usize, exps.len)] << 4) | r.uintLessThan(u32, 16);
                out[0] = 0xd2e0_0000 | (top << 5) | x9;
                out[1] = 0xf280_0000 | (r.uintLessThan(u32, 4) << 5) | x9;
                out[2] = 0x9e67_0000 | (x9 << 5) | vd;
            } else {
                const top = sign | (sexps[r.uintLessThan(usize, sexps.len)] << 7) | r.uintLessThan(u32, 128);
                out[0] = 0x52a0_0000 | (top << 5) | x9;
                out[1] = 0x7280_0000 | (r.uintLessThan(u32, 4) << 5) | x9;
                out[2] = 0x1e27_0000 | (x9 << 5) | vd;
            }
            return 3;
        },
        9 => { // FCVTZS/FCVTZU/FCVTAS/FCVT[NPM][SU] (straight-line trunc_sat parity!)
            const sf: u32 = r.uintLessThan(u32, 2) << 31;
            const dbl: u32 = r.uintLessThan(u32, 2) << 22;
            const u: u32 = r.uintLessThan(u32, 2) << 16;
            const d = if (r.uintLessThan(u32, 8) == 0) 31 else kt.dst(r);
            out[0] = switch (r.uintLessThan(u32, 5)) {
                0 => 0x1e38_0000 | sf | dbl | u | (vreg(r) << 5) | d, // fcvtzs/u
                1 => 0x1e24_0000 | sf | dbl | u | (vreg(r) << 5) | d, // fcvtas/u
                2 => 0x1e20_0000 | sf | dbl | u | (vreg(r) << 5) | d, // fcvtns/u
                3 => 0x1e28_0000 | sf | dbl | u | (vreg(r) << 5) | d, // fcvtps/u
                else => 0x1e30_0000 | sf | dbl | u | (vreg(r) << 5) | d, // fcvtms/u
            };
            return 1;
        },
        10 => { // FCMP #0.0 & reg
            const dbl: u32 = r.uintLessThan(u32, 2) << 22;
            out[0] = 0x1e20_2000 | dbl | (vreg(r) << 16) | (vreg(r) << 5) | (r.uintLessThan(u32, 4) << 3);
            return 1;
        },
        11 => { // FPSR = IXC (enables fp_level == 1) or 0x9f (fp_level == 2) or 0
            const fs: u32 = switch (r.uintLessThan(u32, 3)) {
                0 => 0x10,
                1 => 0x9f,
                else => 0,
            };
            out[0] = 0xd280_0000 | (fs << 5) | x9;
            out[1] = 0xd51b_4420 | x9;
            return 2;
        },
        12 => { // FPCR default (mostly) or DN/FZ/RMode
            const fc: u32 = if (r.uintLessThan(u32, 3) != 0) 0 else (r.uintLessThan(u32, 8) << 6) | (r.uintLessThan(u32, 2) << 9);
            out[0] = 0xd2a0_0000 | (fc << 5) | x9;
            out[1] = 0xd51b_4400 | x9;
            return 2;
        },
        13 => { // Observe FPSR into a GPR then reset to IXC
            out[0] = 0xd53b_4420 | kt.dst(r);
            out[1] = 0xd280_0200 | x9; // movz x9, #0x10
            out[2] = 0xd51b_4420 | x9;
            return 3;
        },
        14 => { // FMA accumulator chain (tests scalarFmaDeadExtract in emitFpScalarRun!)
            const dbl: u32 = r.uintLessThan(u32, 2) << 22;
            out[0] = 0x1f00_0000 | dbl | (1 << 16) | (0 << 10) | (2 << 5) | 0; // fmadd d0, d2, d1, d0
            out[1] = 0x1f00_0000 | dbl | (3 << 16) | (0 << 10) | (4 << 5) | 0; // fmadd d0, d4, d3, d0
            out[2] = 0x1f00_0000 | dbl | (5 << 16) | (0 << 10) | (6 << 5) | 0; // fmadd d0, d6, d5, d0
            return 3;
        },
        else => { // SCVTF/UCVTF Dd, Wn[, #fbits]
            const u: u32 = r.uintLessThan(u32, 2) << 16;
            if (r.boolean()) {
                out[0] = 0x1e62_0000 | u | (kt.anyReg(r) << 5) | vreg(r);
            } else {
                const scale: u32 = 32 + r.uintLessThan(u32, 32);
                out[0] = 0x1e42_0000 | u | (scale << 10) | (kt.anyReg(r) << 5) | vreg(r);
            }
            return 1;
        },
    }
}

test "a64 jit: generic, widened strict-mode FP batching and trunc_sat parity" {
    try kt.kind(.generic, genStrictBatch, .{ .rounds = 300, .words = 48 });
    try kt.kind(.generic, genStrictBatch, .{ .seed = 2, .rounds = 300, .words = 48 });

    // Exhaustive f32 FCVTZS/FCVTZU (W/X) and FRINT[NPMZXI] boundary parity across
    // fp_level 0, 1 (IXC), and 2 (FPSR_CUMULATIVE) against reference interpreter.
    const f32_edges = [_]u32{
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // min subnormal
        0xbf7f_ffff, // -0.99999994 (largest f32 > -1.0)
        0xbf80_0000, // -1.0
        0x3fc0_0000, // +1.5
        0xc020_0000, // -2.5
        0x4eff_ffff, // 2^31 - 128 (largest f32 < 2^31)
        0x4f00_0000, // +2^31
        0xcf00_0000, // -2^31
        0xcf00_0001, // -2^31 - 256
        0x4f7f_ffff, // 2^32 - 256 (largest f32 < 2^32)
        0x4f80_0000, // +2^32
        0x5eff_ffff, // < +2^63
        0x5f00_0000, // +2^63
        0xdf00_0000, // -2^63
        0xdf00_0001, // < -2^63
        0x5f7f_ffff, // < +2^64
        0x5f80_0000, // +2^64
        0x7f80_0000, // +Inf
        0xff80_0000, // -Inf
        0x7fc0_1234, // qNaN
        0x7f80_0001, // sNaN
    };
    const prog = [_]u32{
        0x1e38_0000, // fcvtzs w0, s0
        0x1e39_0001, // fcvtzu w1, s0
        0x9e38_0002, // fcvtzs x2, s0
        0x9e39_0003, // fcvtzu x3, s0
        0x1e24_4001, // frintn s1, s0
        0x1e24_c002, // frintp s2, s0
        0x1e25_4003, // frintm s3, s0
        0x1e25_c004, // frintz s4, s0
        0x1e27_4005, // frintx s5, s0
        0x1e27_c006, // frinti s6, s0
    };
    const fpsr_modes = [_]u32{ 0, c.FPSR_IXC, c.FPSR_CUMULATIVE };
    for (fpsr_modes) |fpsr0| {
        for (f32_edges) |raw_bits| {
            var init_r: c.Regs = .{};
            init_r.fpsr = fpsr0;
            init_r.v[0] = raw_bits;
            _ = try runParity(&prog, &init_r);
        }
    }
}

test "a64 jit: generic, Wave 16 branchless FCMP/FCCMP, interleaved FMA, lvl2 FDIV, widening FCVT parity" {
    // 1. Branchless FCMP/FCMPE/FCCMP/FCCMPE at fp_level 0, 1, 2 across <, ==, >, unordered, +-0, qNaN, sNaN.
    const fcmp_prog = [_]u32{
        0x1e61_2000, // fcmp d0, d1
        0xd53b_4200, // mrs x0, nzcv
        0x1e61_2010, // fcmpe d0, d1
        0xd53b_4201, // mrs x1, nzcv
        0x1e60_2008, // fcmp d0, #0.0
        0xd53b_4202, // mrs x2, nzcv
        0x1e61_040a, // fccmp d0, d1, #0xa, eq
        0xd53b_4203, // mrs x3, nzcv
        0x1e61_1415, // fccmpe d0, d1, #0x5, ne
        0xd53b_4204, // mrs x4, nzcv
        0x1e23_2040, // fcmp s2, s3
        0xd53b_4205, // mrs x5, nzcv
        0x1e20_2048, // fcmp s2, #0.0
        0xd53b_4206, // mrs x6, nzcv
        0x1e23_044c, // fccmp s2, s3, #0xc, eq
        0xd53b_4207, // mrs x7, nzcv
    };
    const f64_vals = [_]u64{
        0x0000_0000_0000_0000, // +0.0
        0x8000_0000_0000_0000, // -0.0
        0x3ff0_0000_0000_0000, // +1.0
        0xbff0_0000_0000_0000, // -1.0
        0x7ff0_0000_0000_0000, // +Inf
        0xfff0_0000_0000_0000, // -Inf
        0x7ff8_0000_0000_1234, // qNaN
        0x7ff0_0000_0000_5678, // sNaN
    };
    for ([_]u32{ 0, c.FPSR_IXC, c.FPSR_CUMULATIVE }) |fpsr0| {
        for (f64_vals) |a| {
            for ([_]u64{ f64_vals[0], f64_vals[2], f64_vals[6], f64_vals[7] }) |b| {
                var init_r: c.Regs = .{};
                init_r.fpsr = fpsr0;
                init_r.v[0] = a;
                init_r.v[1] = b;
                init_r.v[2] = @as(u32, @truncate(a >> 32));
                init_r.v[3] = @as(u32, @truncate(b >> 32));
                _ = try runParity(&fcmp_prog, &init_r);
            }
        }
    }

    // 2. Interleaved 2-accumulator FMA + sq (f.n == f.m) + FDIV at lvl2 + widening FCVT D, S
    const chain_prog = [_]u32{
        0x1e22_c100, // fcvt d0, s8
        0x1e22_c121, // fcvt d1, s9
        0x1f43_0040, // fmadd d0, d2, d3, d0
        0x1f45_0481, // fmadd d1, d4, d5, d1
        0x1f42_0040, // fmadd d0, d2, d2, d0  (sq + interleaved q_dead!)
        0x1f44_0481, // fmadd d1, d4, d4, d1
        0x1e61_1800, // fdiv d0, d0, d1       (batched at lvl2!)
        0x1e62_2800, // fadd d0, d0, d2
    };
    const pairs = [_][4]u64{
        .{ 0x3f80_0000, 0x4000_0000, 0x3ff8_0000_0000_0000, 0x4004_0000_0000_0000 }, // normals
        .{ 0x0000_0001, 0x0000_0000, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000 }, // subnormal & zero -> 0/0 NaN
        .{ 0x7fc0_0001, 0x3f80_0000, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000 }, // NaN widen
        .{ 0x7f80_0000, 0x3f80_0000, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000 }, // +Inf widen
    };
    for ([_]u32{ 0, c.FPSR_IXC, c.FPSR_CUMULATIVE }) |fpsr0| {
        for ([_]u32{ 0, c.FPCR_FZ }) |fpcr0| {
            for (pairs) |p| {
                var init_r: c.Regs = .{};
                init_r.fpcr = fpcr0;
                init_r.fpsr = fpsr0;
                init_r.v[8] = p[0];
                init_r.v[9] = p[1];
                init_r.v[2] = p[2];
                init_r.v[3] = p[3];
                init_r.v[4] = p[2];
                init_r.v[5] = p[3];
                _ = try runParity(&chain_prog, &init_r);
            }
        }
    }
}
