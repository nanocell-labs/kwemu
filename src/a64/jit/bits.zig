// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! A64 JIT, bit-manipulation and multiply family (emit.zig; stream "ALU
//! and flags"). Semantics: opexec.zig. Every kind of the family is
//! translated, a few wasm i64 ops each with the op's shift counts and masks
//! as constants: ubfm/sbfm/bfm are shl/shr(_s)/shl (+ and), extr a
//! shr/shl/or; the variable shifts use wasm's own count masking (i64 ops for
//! X, i32 ops on the low halves for W, zero-extended); madd/maddl i64.mul;
//! umulh/smulh use wide multiplication when available, otherwise a 32x32
//! decomposition (`mulhu`, with a sign correction for smulh); udiv/sdiv guard
//! the zero divisor (result 0) and, for sdiv, MIN / -1 (wasm traps on both)
//! via a single unlikely `(d + 1) <=_u 1` guard, W forms on the low halves as
//! dp_reg.sdiv does; rev1: i64.clz/i32.clz, and byte/bit reversals via v128
//! `i8x16.shuffle`/`i8x16.swizzle` when `e.simd` is set (scalar mask-swap
//! fallback otherwise). None of them touches NZCV.

const std = @import("std");
const ops = @import("../ops.zig");
const jc = @import("../../emu/jitcore.zig");
const jit = @import("emit.zig");
const cm = @import("common.zig");
const Op = ops.Op;
const Use = jit.Use;
const Emit = jit.Emit;
const At = jit.At;
const W = jc.W;

pub const kinds = [_]ops.H{
    .ubfm, .sbfm, .bfm, .extr, .lslv, .lsrv, .asrv, .rorv, .madd, .maddl, .umulh, .smulh, .udiv, .sdiv, .rev1,
};

/// This family's part of the module's emission state (`e.x.bits`).
pub const Ext = struct {
    /// Index of the next op already emitted by `MUL`+`UMULH`/`SMULH` fusion
    /// (0xff = none).
    skip_k: u8 = 0xff,
};

const i32_sub: u8 = 0x6b; // not in jc.W
const i32_mul: u8 = 0x6c;
const i32_le_u: u8 = 0x4d;
const i32_ext8_s: u8 = 0xc0;
const i32_ext16_s: u8 = 0xc1;
const i64_ext8_s: u8 = 0xc2;
const i64_ext16_s: u8 = 0xc3;
const i64_ext32_s: u8 = 0xc4;

pub fn supported(o: Op) bool {
    return jit.family(o.h) == .bits;
}

pub fn usage(o: Op) Use {
    return switch (o.h) {
        .ubfm, .sbfm, .rev1 => .{ .read = cm.xbit(o.b), .write = cm.xbit(o.a) },
        .bfm => .{ .read = cm.xbit(o.a) | cm.xbit(o.b), .write = cm.xbit(o.a) },
        .madd, .maddl => .{ .read = cm.xbit(o.b) | cm.xbit(o.c) | cm.xbit(o.d), .write = cm.xbit(o.a) },
        else => cm.abc(o),
    };
}

const ones: u64 = std.math.maxInt(u64);

const rev16_mask = [16]u8{ 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14 };
const rev32_mask = [16]u8{ 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12 };
const rev64_mask = [16]u8{ 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8 };
// Nibble bit-reversal LUTs: low nibble pre-shifted << 4 (rev4_hi), high nibble unshifted (rev4_lo).
const rev4_lo = [16]u8{ 0x00, 0x08, 0x04, 0x0c, 0x02, 0x0a, 0x06, 0x0e, 0x01, 0x09, 0x05, 0x0d, 0x03, 0x0b, 0x07, 0x0f };
const rev4_hi = [16]u8{ 0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0, 0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70, 0xf0 };

fn vconst16(e: *Emit, bytes: [16]u8) void {
    e.vop(cm.S.v128_const);
    for (bytes) |b| e.op(b);
}
fn vshuffle(e: *Emit, idx: [16]u8) void {
    e.vop(cm.S.i8x16_shuffle);
    for (idx) |b| e.op(b);
}

fn shift(e: *Emit, opc: u8, n: u64) void {
    if (n == 0) return;
    e.k64(n);
    e.op(opc);
}
fn mask(e: *Emit, m: u64) void {
    if (m == ones) return;
    e.k64(m);
    e.op(W.i64_and);
}
/// Push the low half of slot as an i32 (0 directly for XZR).
fn lo32(e: *Emit, slot: u8) void {
    if (slot == ops.zr) return e.k32(0);
    cm.get(e, slot);
    e.op(W.i32_wrap);
}

/// x = ((x >> s) & m) | ((x & m) << s) on local l (one mask-swap step).
fn swap(e: *Emit, l: u32, s: u64, m: u64) void {
    e.get(l);
    e.k64(s);
    e.op(W.i64_shr_u);
    e.k64(m);
    e.op(W.i64_and);
    e.get(l);
    e.k64(m);
    e.op(W.i64_and);
    e.k64(s);
    e.op(W.i64_shl);
    e.op(W.i64_or);
    e.set(l);
}

/// Push the high 64 bits of the unsigned product of slots b and c (l_t +
/// 0..4).
fn mulhu(e: *Emit, b: u8, c: u8) void {
    const t0 = cm.l_t;
    const t1 = cm.l_t + 1;
    const t2 = cm.l_t + 2;
    const t3 = cm.l_t + 3;
    const t4 = cm.l_t + 4;
    const lo: u64 = 0xffff_ffff;
    cm.get(e, b);
    e.k64(lo);
    e.op(W.i64_and);
    e.set(t0);
    cm.get(e, b);
    e.k64(32);
    e.op(W.i64_shr_u);
    e.set(t1);
    cm.get(e, c);
    e.k64(lo);
    e.op(W.i64_and);
    e.set(t2);
    cm.get(e, c);
    e.k64(32);
    e.op(W.i64_shr_u);
    e.set(t3);
    // t4 = bhi*clo + (blo*clo >> 32)
    e.get(t1);
    e.get(t2);
    e.op(W.i64_mul);
    e.get(t0);
    e.get(t2);
    e.op(W.i64_mul);
    e.k64(32);
    e.op(W.i64_shr_u);
    e.op(W.i64_add);
    e.set(t4);
    // bhi*chi + (t4 >> 32) + ((blo*chi + (t4 & lo)) >> 32)
    e.get(t1);
    e.get(t3);
    e.op(W.i64_mul);
    e.get(t4);
    e.k64(32);
    e.op(W.i64_shr_u);
    e.op(W.i64_add);
    e.get(t0);
    e.get(t3);
    e.op(W.i64_mul);
    e.get(t4);
    e.k64(lo);
    e.op(W.i64_and);
    e.op(W.i64_add);
    e.k64(32);
    e.op(W.i64_shr_u);
    e.op(W.i64_add);
}

/// Signed-operand correction of mulhu: subtract (s >>a 63) & other.
fn mulCorr(e: *Emit, s: u8, other: u8) void {
    cm.get(e, s);
    e.k64(63);
    e.op(W.i64_shr_s);
    cm.get(e, other);
    e.op(W.i64_and);
    e.op(W.i64_sub);
}

fn sameMulPair(a: Op, b: Op) bool {
    return (a.b == b.b and a.c == b.c) or (a.b == b.c and a.c == b.b);
}

pub fn emit(e: *Emit, o: Op, at: At) void {
    if (at.k < 255 and e.x.bits.skip_k == @as(u8, @intCast(at.k))) {
        e.x.bits.skip_k = 0xff;
        return;
    }
    if (o.a == ops.zr) return;
    switch (o.h) {
        .ubfm => { // ((b << d) >> e) << f
            if (o.b == ops.zr) {
                e.k64(0);
                return cm.set(e, o.a);
            }
            // W-mode fast paths (`UXTB`/`UXTH`/`LSL W`/`LSR W`/`UBFX W`/`UBFIZ W`).
            if (o.d >= 32 and o.e >= 32 and o.d < 64 and o.e < 64) {
                if (o.f == 0) {
                    lo32(e, o.b);
                    if (o.d == o.e and o.d > 32) {
                        const m32: u32 = @as(u32, 0xffff_ffff) >> @intCast(o.d - 32);
                        e.k32(@bitCast(m32));
                        e.op(W.i32_and);
                    } else if (o.e > o.d and o.d > 32) {
                        e.k32(@intCast(o.e - o.d));
                        e.op(W.i32_shr_u);
                        const m32: u32 = @as(u32, 0xffff_ffff) >> @intCast(o.e - 32);
                        e.k32(@bitCast(m32));
                        e.op(W.i32_and);
                    } else {
                        if (o.d > 32) {
                            e.k32(@intCast(o.d - 32));
                            e.op(W.i32_shl);
                        }
                        if (o.e > 32) {
                            e.k32(@intCast(o.e - 32));
                            e.op(W.i32_shr_u);
                        }
                    }
                    e.op(W.i64_ext_u);
                    cm.set(e, o.a);
                    return;
                } else if (o.d == o.e and o.f < 32 and o.d >= 32 + o.f) {
                    lo32(e, o.b);
                    if (o.d > 32 + o.f) {
                        const m32: u32 = @as(u32, 0xffff_ffff) >> @intCast(o.d - 32);
                        e.k32(@bitCast(m32));
                        e.op(W.i32_and);
                    }
                    e.k32(@intCast(o.f));
                    e.op(W.i32_shl);
                    e.op(W.i64_ext_u);
                    cm.set(e, o.a);
                    return;
                }
            }
            cm.get(e, o.b);
            if (o.d == o.e and o.f == 0 and o.d > 0) {
                mask(e, ones >> @intCast(o.d));
            } else if (o.d == o.e and o.f > 0 and o.d >= o.f) {
                if (o.d > o.f) mask(e, ones >> @intCast(o.d));
                shift(e, W.i64_shl, o.f);
            } else if (o.e > o.d and o.d > 0 and o.f == 0) {
                shift(e, W.i64_shr_u, o.e - o.d);
                mask(e, ones >> @intCast(o.e));
            } else {
                shift(e, W.i64_shl, o.d);
                shift(e, W.i64_shr_u, o.e);
                shift(e, W.i64_shl, o.f);
            }
            cm.set(e, o.a);
        },
        .sbfm => { // (((b << d) >>a e) << f) & (~0 >> g)
            if (o.b == ops.zr) {
                e.k64(0);
                return cm.set(e, o.a);
            }
            // W-mode fast paths (`SXTB W`/`SXTH W`/`ASR W`/`SBFX W`/`SBFIZ W`).
            if (o.g == 32 and o.d >= 32 and o.e >= 32 and o.d < 64 and o.e < 64 and o.f < 32) {
                lo32(e, o.b);
                if (o.d == o.e and (o.d == 56 or o.d == 48)) {
                    e.op(if (o.d == 56) i32_ext8_s else i32_ext16_s);
                } else {
                    if (o.d > 32) {
                        e.k32(@intCast(o.d - 32));
                        e.op(W.i32_shl);
                    }
                    if (o.e > 32) {
                        e.k32(@intCast(o.e - 32));
                        e.op(W.i32_shr_s);
                    }
                }
                if (o.f > 0) {
                    e.k32(@intCast(o.f));
                    e.op(W.i32_shl);
                }
                e.op(W.i64_ext_u);
                cm.set(e, o.a);
                return;
            }
            cm.get(e, o.b);
            if (o.d == o.e and (o.d == 56 or o.d == 48 or o.d == 32)) {
                e.op(switch (o.d) {
                    56 => i64_ext8_s,
                    48 => i64_ext16_s,
                    else => i64_ext32_s,
                });
                shift(e, W.i64_shl, o.f);
            } else {
                shift(e, W.i64_shl, o.d);
                shift(e, W.i64_shr_s, o.e);
                shift(e, W.i64_shl, o.f);
            }
            mask(e, ones >> @intCast(o.g));
            cm.set(e, o.a);
        },
        .bfm => { // ((a & ~imm) | ((b << d) >> e) << f) & (~0 >> g)
            if (o.g == 32 and o.d >= 32 and o.e >= 32 and o.d < 64 and o.e < 64 and o.f < 32) {
                const keep: u32 = ~@as(u32, @truncate(o.imm));
                if (o.b == ops.zr) {
                    // BFC Wd, #lsb, #width: clears bits without touching source shifts or OR.
                    if (keep == 0) {
                        e.k64(0);
                    } else {
                        lo32(e, o.a);
                        if (keep != 0xffff_ffff) {
                            e.k32(@bitCast(keep));
                            e.op(W.i32_and);
                        }
                        e.op(W.i64_ext_u);
                    }
                    return cm.set(e, o.a);
                }
                if (keep != 0) {
                    lo32(e, o.a);
                    if (keep != 0xffff_ffff) {
                        e.k32(@bitCast(keep));
                        e.op(W.i32_and);
                    }
                }
                lo32(e, o.b);
                if (o.d == o.e and o.d > 32) {
                    const m32: u32 = @as(u32, 0xffff_ffff) >> @intCast(o.d - 32);
                    e.k32(@bitCast(m32));
                    e.op(W.i32_and);
                } else if (o.e > o.d and o.d > 32) {
                    e.k32(@intCast(o.e - o.d));
                    e.op(W.i32_shr_u);
                    const m32: u32 = @as(u32, 0xffff_ffff) >> @intCast(o.e - 32);
                    e.k32(@bitCast(m32));
                    e.op(W.i32_and);
                } else {
                    if (o.d > 32) {
                        e.k32(@intCast(o.d - 32));
                        e.op(W.i32_shl);
                    }
                    if (o.e > 32) {
                        e.k32(@intCast(o.e - 32));
                        e.op(W.i32_shr_u);
                    }
                }
                if (o.f > 0) {
                    e.k32(@intCast(o.f));
                    e.op(W.i32_shl);
                }
                if (keep != 0) e.op(W.i32_or);
                e.op(W.i64_ext_u);
                cm.set(e, o.a);
                return;
            }
            const keep64 = ~o.imm;
            if (o.b == ops.zr) {
                // BFC Xd, #lsb, #width: clears bits directly.
                if (keep64 == 0) {
                    e.k64(0);
                } else {
                    cm.get(e, o.a);
                    mask(e, keep64 & (ones >> @intCast(o.g)));
                }
                return cm.set(e, o.a);
            }
            if (keep64 != 0) {
                cm.get(e, o.a);
                mask(e, keep64);
            }
            cm.get(e, o.b);
            if (o.d == o.e and o.d > 0) {
                mask(e, ones >> @intCast(o.d));
            } else {
                shift(e, W.i64_shl, o.d);
                shift(e, W.i64_shr_u, o.e);
            }
            shift(e, W.i64_shl, o.f);
            if (keep64 != 0) e.op(W.i64_or);
            mask(e, ones >> @intCast(o.g));
            cm.set(e, o.a);
        },
        .extr => { // EXTR(b:c, d) at 64 (e = 0) or 32 bits, d in 1..63
            const lsb: u64 = o.d;
            if (o.b == o.c) {
                // ROR immediate alias -> single native rotate!
                if (o.e == 0) {
                    cm.get(e, o.b);
                    e.k64(lsb);
                    e.op(W.i64_rotr);
                } else {
                    lo32(e, o.b);
                    e.k32(@intCast(lsb));
                    e.op(W.i32_rotr);
                    e.op(W.i64_ext_u);
                }
                cm.set(e, o.a);
                return;
            }
            if (o.e == 0) {
                cm.get(e, o.c);
                shift(e, W.i64_shr_u, lsb);
                cm.get(e, o.b);
                shift(e, W.i64_shl, 64 - lsb);
                e.op(W.i64_or);
            } else {
                // Native 32-bit EXTR W: (w_c >> lsb) | (w_b << (32 - lsb)).
                lo32(e, o.c);
                e.k32(@intCast(lsb));
                e.op(W.i32_shr_u);
                lo32(e, o.b);
                e.k32(@intCast(32 - lsb));
                e.op(W.i32_shl);
                e.op(W.i32_or);
                e.op(W.i64_ext_u);
            }
            cm.set(e, o.a);
        },
        .lslv, .lsrv, .asrv, .rorv => {
            // wasm masks the count to 63 (i64) or 31 (i32), as A64 does
            if (o.d == 0) {
                cm.get(e, o.b);
                cm.get(e, o.c);
                e.op(switch (o.h) {
                    .lslv => W.i64_shl,
                    .lsrv => W.i64_shr_u,
                    .asrv => W.i64_shr_s,
                    else => W.i64_rotr,
                });
            } else {
                lo32(e, o.b);
                lo32(e, o.c);
                e.op(switch (o.h) {
                    .lslv => W.i32_shl,
                    .lsrv => W.i32_shr_u,
                    .asrv => W.i32_shr_s,
                    else => W.i32_rotr,
                });
                e.op(W.i64_ext_u);
            }
            cm.set(e, o.a);
        },
        .madd => { // d + b * c or d - b * c (e: SUB), & (~0 >> f)
            const sub = o.e != 0;
            if (o.b == ops.zr or o.c == ops.zr) {
                if (o.f == 32) {
                    lo32(e, o.d);
                    e.op(W.i64_ext_u);
                } else {
                    cm.get(e, o.d);
                    mask(e, ones >> @intCast(o.f));
                }
                return cm.set(e, o.a);
            }
            // Fuse adjacent `MUL Xlo, Xn, Xm` + `UMULH`/`SMULH Xhi, Xn, Xm` into 1 `i64.mul_wide_*`!
            if (e.wide_mul and o.f == 0 and o.d == ops.zr and !sub and !e.x.vec.seg.on and at.k + 1 < e.x.member.len and at.k + 1 < 255) {
                const nxt = e.x.member[at.k + 1];
                if ((nxt.h == .umulh or nxt.h == .smulh) and o.a != o.b and o.a != o.c and sameMulPair(o, nxt)) {
                    cm.get(e, o.b);
                    cm.get(e, o.c);
                    e.op(0xfc);
                    e.uleb(if (nxt.h == .smulh) 0x15 else 0x16);
                    if (nxt.a == o.a) {
                        cm.set(e, nxt.a);
                        e.op(W.drop);
                    } else {
                        cm.set(e, nxt.a);
                        cm.set(e, o.a);
                    }
                    e.x.bits.skip_k = @intCast(at.k + 1);
                    return;
                }
            }
            if (o.f == 32) {
                if (o.d == ops.zr and !sub) {
                    lo32(e, o.b);
                    lo32(e, o.c);
                    e.op(i32_mul);
                } else {
                    lo32(e, o.d);
                    lo32(e, o.b);
                    lo32(e, o.c);
                    e.op(i32_mul);
                    e.op(if (sub) i32_sub else W.i32_add);
                }
                e.op(W.i64_ext_u);
                cm.set(e, o.a);
                return;
            }
            if (o.d == ops.zr and !sub) {
                cm.get(e, o.b);
                cm.get(e, o.c);
                e.op(W.i64_mul);
            } else {
                cm.get(e, o.d);
                cm.get(e, o.b);
                cm.get(e, o.c);
                e.op(W.i64_mul);
                e.op(if (sub) W.i64_sub else W.i64_add);
            }
            mask(e, ones >> @intCast(o.f));
            cm.set(e, o.a);
        },
        .maddl => { // d +- ext(b) * ext(c): f = 1 sign, 0 zero extension of the low halves
            const sub = o.e != 0;
            if (o.b == ops.zr or o.c == ops.zr) {
                cm.get(e, o.d);
                return cm.set(e, o.a);
            }
            if (!(o.d == ops.zr and !sub)) cm.get(e, o.d);
            for ([_]u8{ o.b, o.c }) |s| {
                lo32(e, s);
                e.op(if (o.f != 0) W.i64_ext_s else W.i64_ext_u);
            }
            e.op(W.i64_mul);
            if (!(o.d == ops.zr and !sub)) e.op(if (sub) W.i64_sub else W.i64_add);
            cm.set(e, o.a);
        },
        .umulh, .smulh => {
            if (e.wide_mul) {
                // Fuse adjacent `UMULH`/`SMULH Xhi, Xn, Xm` + `MUL Xlo, Xn, Xm` into 1 `i64.mul_wide_*`!
                if (!e.x.vec.seg.on and at.k + 1 < e.x.member.len and at.k + 1 < 255) {
                    const nxt = e.x.member[at.k + 1];
                    if (nxt.h == .madd and nxt.f == 0 and nxt.d == ops.zr and nxt.e == 0 and o.a != o.b and o.a != o.c and sameMulPair(o, nxt)) {
                        cm.get(e, o.b);
                        cm.get(e, o.c);
                        e.op(0xfc);
                        e.uleb(if (o.h == .smulh) 0x15 else 0x16);
                        if (nxt.a == o.a) {
                            e.op(W.drop);
                            cm.set(e, nxt.a);
                        } else {
                            cm.set(e, o.a);
                            cm.set(e, nxt.a);
                        }
                        e.x.bits.skip_k = @intCast(at.k + 1);
                        return;
                    }
                }
                cm.get(e, o.b);
                cm.get(e, o.c);
                // i64.mul_wide_s/u pushes the low half first, then the high half.
                e.op(0xfc);
                e.uleb(if (o.h == .smulh) 0x15 else 0x16);
                cm.set(e, o.a);
                e.op(W.drop);
            } else {
                mulhu(e, o.b, o.c);
                if (o.h == .smulh) {
                    mulCorr(e, o.b, o.c);
                    mulCorr(e, o.c, o.b);
                }
                cm.set(e, o.a);
            }
        },
        .udiv => { // c == 0: 0 (d = w32: the low halves)
            if (o.b == ops.zr or o.c == ops.zr) {
                e.k64(0);
                return cm.set(e, o.a);
            }
            if (o.d == 32) {
                // Native 32-bit unsigned division (0 scratch locals).
                lo32(e, o.c);
                e.op(W.i32_eqz);
                e.hintUnlikely();
                e.open(W.@"if", W.i32_t);
                e.k32(0);
                e.op(W.@"else");
                lo32(e, o.b);
                lo32(e, o.c);
                e.op(W.i32_div_u);
                e.close();
                e.op(W.i64_ext_u);
                cm.set(e, o.a);
                return;
            }
            const t = cm.l_t;
            const m = ones >> @intCast(o.d);
            cm.get(e, o.c);
            mask(e, m);
            e.tee(t);
            e.op(W.i64_eqz);
            e.hintUnlikely();
            e.open(W.@"if", W.i64_t);
            e.k64(0);
            e.op(W.@"else");
            cm.get(e, o.b);
            mask(e, m);
            e.get(t);
            e.op(W.i64_div_u);
            e.close();
            cm.set(e, o.a);
        },
        .sdiv => sdiv(e, o),
        .rev1 => rev1(e, o),
        else => unreachable,
    }
}

/// SDIV (dp_reg.sdiv): towards zero, 0 for a zero divisor, -1 as a negation
/// (MIN / -1 = MIN; wasm's div_s traps on both). Single unlikely guard:
/// `(d + 1) <=_u 1` matches iff `d == 0` or `d == -1`; on the cold arm
/// `b * d` yields 0 for `d == 0` and wrapping `-b` for `d == -1`.
/// W: native 32-bit guard and division, zero-extended.
fn sdiv(e: *Emit, o: Op) void {
    if (o.b == ops.zr or o.c == ops.zr) {
        e.k64(0);
        return cm.set(e, o.a);
    }
    if (o.d == 0) {
        const t = cm.l_t;
        cm.get(e, o.c);
        e.tee(t);
        e.k64(1);
        e.op(W.i64_add);
        e.k64(1);
        e.op(W.i64_le_u);
        e.hintUnlikely();
        e.open(W.@"if", W.i64_t);
        // Cold arm (d == 0 or d == -1): 0 when d == 0, wrapping -b when d == -1.
        cm.get(e, o.b);
        e.get(t);
        e.op(W.i64_mul);
        e.op(W.@"else");
        cm.get(e, o.b);
        e.get(t);
        e.op(W.i64_div_s);
        e.close();
    } else {
        // Native 32-bit guard: (d32 + 1) <=_u 1 matches iff d32 == 0 or d32 == -1.
        lo32(e, o.c);
        e.k32(1);
        e.op(W.i32_add);
        e.k32(1);
        e.op(i32_le_u);
        e.hintUnlikely();
        e.open(W.@"if", W.i32_t);
        // Cold arm (d32 == 0 or d32 == -1): 0 when d32 == 0, wrapping -b32 when d32 == -1.
        lo32(e, o.b);
        lo32(e, o.c);
        e.op(i32_mul);
        e.op(W.@"else");
        lo32(e, o.b);
        lo32(e, o.c);
        e.op(W.i32_div_s);
        e.close();
        e.op(W.i64_ext_u);
    }
    cm.set(e, o.a);
}

/// RBIT (d = 0), REV16 (1), REV32 / REV W (2), REV X (3), CLZ (4), CLS (5);
/// e = w32.
fn rev1(e: *Emit, o: Op) void {
    const w = o.e != 0;
    if (o.b == ops.zr) {
        e.k64(switch (o.d) {
            0, 1, 2, 3 => 0,
            4 => if (w) 32 else 64,
            5 => if (w) 31 else 63,
            else => unreachable,
        });
        return cm.set(e, o.a);
    }
    const t = cm.l_t;
    switch (o.d) {
        0, 1, 2, 3 => {
            if (e.simd) {
                // Stack-only v128 lowering (zero v128 scratch locals required).
                if (o.d == 0) {
                    // RBIT X/W: bit-reverse every byte via dual nibble swizzle LUTs
                    // (low nibble pre-shifted << 4 in rev4_hi, high nibble in rev4_lo),
                    // then reverse bytes with i8x16.shuffle.
                    vconst16(e, rev4_hi);
                    cm.get(e, o.b);
                    e.vop(cm.S.i64x2_splat);
                    e.k32(0x0f);
                    e.vop(cm.S.i8x16_splat);
                    e.vop(cm.S.v128_and);
                    e.vop(cm.S.i8x16_swizzle);
                    vconst16(e, rev4_lo);
                    cm.get(e, o.b);
                    e.vop(cm.S.i64x2_splat);
                    e.k32(4);
                    e.vop(cm.S.i8x16_shr_u);
                    e.vop(cm.S.i8x16_swizzle);
                    e.vop(cm.S.v128_or);
                    // Second shuffle operand is unreferenced (all lane indices < 16);
                    // reusing splat(b) lets GVN/DCE fold it away with zero v128 locals.
                    cm.get(e, o.b);
                    e.vop(cm.S.i64x2_splat);
                    vshuffle(e, if (w) rev32_mask else rev64_mask);
                } else {
                    // REV16 / REV32 / REV X / REV W: single canonical NEON shuffle.
                    const m = switch (o.d) {
                        1 => rev16_mask,
                        2 => rev32_mask,
                        else => if (w) rev32_mask else rev64_mask,
                    };
                    cm.get(e, o.b);
                    e.vop(cm.S.i64x2_splat);
                    cm.get(e, o.b);
                    e.vop(cm.S.i64x2_splat);
                    vshuffle(e, m);
                }
                if (w) {
                    e.vlane(cm.S.i32x4_extract_lane, 0);
                    e.op(W.i64_ext_u);
                } else {
                    e.vlane(cm.S.i64x2_extract_lane, 0);
                }
            } else {
                cm.get(e, o.b);
                e.set(t);
                if (w) {
                    // 32-bit RBIT W / REV16 W / REV W: 32-bit masks already clear upper 32 bits,
                    // and halfword swap is a single i32.rotr 16.
                    if (o.d == 0) {
                        swap(e, t, 1, 0x5555_5555);
                        swap(e, t, 2, 0x3333_3333);
                        swap(e, t, 4, 0x0f0f_0f0f);
                    }
                    swap(e, t, 8, 0x00ff_00ff);
                    e.get(t);
                    if (o.d != 1) {
                        e.op(W.i32_wrap);
                        e.k32(16);
                        e.op(W.i32_rotr);
                        e.op(W.i64_ext_u);
                    }
                } else {
                    if (o.d == 0) {
                        swap(e, t, 1, 0x5555_5555_5555_5555);
                        swap(e, t, 2, 0x3333_3333_3333_3333);
                        swap(e, t, 4, 0x0f0f_0f0f_0f0f_0f0f);
                    }
                    swap(e, t, 8, 0x00ff_00ff_00ff_00ff);
                    if (o.d != 1) swap(e, t, 16, 0x0000_ffff_0000_ffff);
                    e.get(t);
                    if (o.d == 0 or o.d == 3) {
                        e.k64(32); // RBIT, REV: swap the words too
                        e.op(W.i64_rotr);
                    }
                }
            }
        },
        4 => { // CLZ
            if (w) {
                lo32(e, o.b);
                e.op(W.i32_clz);
                e.op(W.i64_ext_u);
            } else {
                cm.get(e, o.b);
                e.op(W.i64_clz);
            }
        },
        5 => { // CLS: clz((a ^ (a << 1)) | 1) in native 32-bit or 64-bit (0 scratch locals)
            if (w) {
                lo32(e, o.b);
                lo32(e, o.b);
                e.k32(1);
                e.op(W.i32_shl);
                e.op(W.i32_xor);
                e.k32(1);
                e.op(W.i32_or);
                e.op(W.i32_clz);
                e.op(W.i64_ext_u);
            } else {
                cm.get(e, o.b);
                cm.get(e, o.b);
                e.k64(1);
                e.op(W.i64_shl);
                e.op(W.i64_xor);
                e.k64(1);
                e.op(W.i64_or);
                e.op(W.i64_clz);
            }
        },
        else => unreachable,
    }
    cm.set(e, o.a);
}

pub fn beginMember(e: *Emit, o: []const Op) void {
    _ = o;
    e.x.bits = .{};
}

pub fn sync(e: *Emit) void {
    _ = e;
}

// ---- tests (kindtest.zig) -----------------------------------------------------------

const kt = @import("kindtest.zig");
const Rel = @import("alu.zig").Rel;

/// A bitfield field (immr, imms) value, edges often.
fn bf(r: std.Random, sf: u32) u32 {
    const top: u32 = if (sf != 0) 63 else 31;
    return switch (r.uintLessThan(u32, 4)) {
        0 => 0,
        1 => top,
        else => r.uintLessThan(u32, top + 1),
    };
}
/// SBFM (opc 0), BFM (1), UBFM (2) and their aliases.
fn bitfield(r: std.Random, n: u32, opc: u32) u32 {
    const sf = kt.sf(r);
    return 0x1300_0000 | sf | (opc << 29) | (sf >> 9) | (bf(r, sf) << 16) | (bf(r, sf) << 10) | (n << 5) | kt.dst(r);
}
fn wSbfm(r: std.Random, n: u32, m: u32) u32 {
    _ = m;
    return bitfield(r, n, 0);
}
fn wBfm(r: std.Random, n: u32, m: u32) u32 {
    _ = m;
    return bitfield(r, n, 1);
}
fn wUbfm(r: std.Random, n: u32, m: u32) u32 {
    _ = m;
    return bitfield(r, n, 2);
}
fn wExtr(r: std.Random, n: u32, m: u32) u32 { // EXTR, ROR (immediate) when n == m
    const sf = kt.sf(r);
    return 0x1380_0000 | sf | (sf >> 9) | (m << 16) | (bf(r, sf) << 10) | (n << 5) | kt.dst(r);
}
/// LSLV (0), LSRV (1), ASRV (2), RORV (3).
fn shiftv(r: std.Random, n: u32, m: u32, op: u32) u32 {
    return 0x1ac0_2000 | kt.sf(r) | (m << 16) | (op << 10) | (n << 5) | kt.dst(r);
}
fn wLslv(r: std.Random, n: u32, m: u32) u32 {
    return shiftv(r, n, m, 0);
}
fn wLsrv(r: std.Random, n: u32, m: u32) u32 {
    return shiftv(r, n, m, 1);
}
fn wAsrv(r: std.Random, n: u32, m: u32) u32 {
    return shiftv(r, n, m, 2);
}
fn wRorv(r: std.Random, n: u32, m: u32) u32 {
    return shiftv(r, n, m, 3);
}
fn wUdiv(r: std.Random, n: u32, m: u32) u32 {
    return 0x1ac0_0800 | kt.sf(r) | (m << 16) | (n << 5) | kt.dst(r);
}
fn wSdiv(r: std.Random, n: u32, m: u32) u32 {
    return 0x1ac0_0c00 | kt.sf(r) | (m << 16) | (n << 5) | kt.dst(r);
}
fn wMadd(r: std.Random, n: u32, m: u32) u32 { // MADD, MSUB (MUL, MNEG with Ra = XZR)
    return 0x1b00_0000 | kt.sf(r) | (m << 16) | (r.uintLessThan(u32, 2) << 15) | (kt.anyReg(r) << 10) | (n << 5) | kt.dst(r);
}
fn wMaddl(r: std.Random, n: u32, m: u32) u32 { // SMADDL, SMSUBL, UMADDL, UMSUBL (SMULL, UMULL, ...)
    return (if (r.boolean()) @as(u32, 0x9b20_0000) else 0x9ba0_0000) | (m << 16) | (r.uintLessThan(u32, 2) << 15) | (kt.anyReg(r) << 10) | (n << 5) | kt.dst(r);
}
fn wUmulh(r: std.Random, n: u32, m: u32) u32 {
    return 0x9bc0_7c00 | (m << 16) | (n << 5) | kt.dst(r);
}
fn wSmulh(r: std.Random, n: u32, m: u32) u32 {
    return 0x9b40_7c00 | (m << 16) | (n << 5) | kt.dst(r);
}
fn wRev1(r: std.Random, n: u32, m: u32) u32 { // RBIT, REV16, REV32, REV, CLZ, CLS
    _ = m;
    const sf = kt.sf(r);
    const opc = r.uintLessThan(u32, 6);
    return 0x5ac0_0000 | (if (opc == 3) 1 << 31 else sf) | (opc << 10) | (n << 5) | kt.dst(r);
}

test "a64 jit bits: ubfm" {
    try kt.kind(.ubfm, Rel(wUbfm), .{});
}
test "a64 jit bits: sbfm" {
    try kt.kind(.sbfm, Rel(wSbfm), .{});
}
test "a64 jit bits: bfm" {
    try kt.kind(.bfm, Rel(wBfm), .{});
}
test "a64 jit bits: extr" {
    try kt.kind(.extr, Rel(wExtr), .{});
}
test "a64 jit bits: lslv" {
    try kt.kind(.lslv, Rel(wLslv), .{});
}
test "a64 jit bits: lsrv" {
    try kt.kind(.lsrv, Rel(wLsrv), .{});
}
test "a64 jit bits: asrv" {
    try kt.kind(.asrv, Rel(wAsrv), .{});
}
test "a64 jit bits: rorv" {
    try kt.kind(.rorv, Rel(wRorv), .{});
}
test "a64 jit bits: madd" {
    try kt.kind(.madd, Rel(wMadd), .{});
}
test "a64 jit bits: maddl" {
    try kt.kind(.maddl, Rel(wMaddl), .{});
}
test "a64 jit bits: umulh" {
    try kt.kind(.umulh, Rel(wUmulh), .{});
}
test "a64 jit bits: smulh" {
    try kt.kind(.smulh, Rel(wSmulh), .{});
}
// Check the wide lowering even on hosts that cannot instantiate it.
test "a64 jit bits: emit signed and unsigned wide multiply" {
    if (!jc.enabled) return error.SkipZigTest;
    const mach = @import("../machine.zig");
    var m = try mach.Machine.init(std.testing.allocator);
    defer m.deinit();
    const buf = &m.cpu.priv.jit.buf;
    const block = std.mem.zeroes(@import("../../emu/kwemu.zig").Block);
    for ([_]ops.H{ .umulh, .smulh }, [_]u8{ 0x16, 0x15 }) |kind, opcode| {
        var e: Emit = .{ .buf = buf, .mem32 = false, .wide_mul = true };
        jit.emitOp(&e, .{ .h = kind, .a = 2, .b = 0, .c = 1 }, 0, 0, &block, false);
        try std.testing.expectEqualSlices(u8, &.{
            W.local_get, @intCast(cm.local(0)), W.local_get, @intCast(cm.local(1)),
            0xfc,        opcode,                W.local_set, @intCast(cm.local(2)),
            W.drop,
        }, buf[0..e.pos]);
    }
}

test "a64 jit bits: high multiply with and without wide Wasm instructions" {
    if (!jc.enabled) return error.SkipZigTest;
    const t = std.testing;
    const mach = @import("../machine.zig");
    var m = try mach.Machine.init(t.allocator);
    defer m.deinit();
    m.code(kt.code_va, &.{
        0x9bc1_7c02, // umulh x2, x0, x1
        0x1400_03ff, // b to the following page
    });
    m.code(kt.code_va + 4096, &.{
        0x9b41_7c00, // smulh x0, x0, x1 (overwrites one operand)
        0x1400_03ff, // b out of the region
    });

    const st = &m.cpu.priv.jit;
    const host_caps = st.caps;
    // A supporting host also exercises the fallback. An older host can only run it.
    const modes: []const bool = if (host_caps & jc.cap_wide_mul != 0) &.{ true, false } else &.{false};
    for (modes) |wide| {
        m.cpu.resetCache();
        st.caps = if (wide) host_caps else host_caps & ~jc.cap_wide_mul;
        st.max_bytes = 0;
        // Make the one-way branch target a region candidate before the first
        // block compiles. With cap_v2 the two members live in distinct functions.
        _ = try m.cpu.lookupIn(@import("../tier.zig").Blocks, kt.code_va + 4096);
        const compiles = st.compiles;
        const members = st.members_total;
        const entries = st.entries;
        const handbacks = st.handbacks;
        const min = 0x8000_0000_0000_0000;
        const max = std.math.maxInt(u64);
        const Case = struct { lhs: u64, rhs: u64, unsigned: u64, signed: u64 };
        const cases = [_]Case{
            .{ .lhs = max, .rhs = max, .unsigned = max - 1, .signed = 0 },
            .{ .lhs = min, .rhs = min, .unsigned = min >> 1, .signed = min >> 1 },
            .{ .lhs = max, .rhs = min - 1, .unsigned = min - 2, .signed = max },
            .{ .lhs = min, .rhs = 0, .unsigned = 0, .signed = 0 },
        };
        for (cases) |case| {
            m.regs.pc = kt.code_va;
            m.regs.x[0] = case.lhs;
            m.regs.x[1] = case.rhs;
            try t.expectEqual(@as(u32, mach.EV_BUDGET), m.run(4));
            try t.expectEqual(kt.code_va + 8192, m.regs.pc);
            try t.expectEqual(case.unsigned, m.regs.x[2]);
            try t.expectEqual(case.signed, m.regs.x[0]);
        }
        try t.expectEqual(compiles + 1, st.compiles);
        try t.expectEqual(members + 2, st.members_total);
        try t.expectEqual(entries + cases.len, st.entries);
        try t.expectEqual(handbacks, st.handbacks);
        // Both members share one module. Match each op through its wide-mul opcode, local.set and drop.
        const wasm = st.buf[0..st.max_bytes];
        const hasOp = struct {
            fn f(bytes: []const u8, op: u8) bool {
                var i: usize = 0;
                while (i + 4 < bytes.len) : (i += 1) {
                    if (bytes[i] == 0xfc and bytes[i + 1] == op and bytes[i + 2] == W.local_set and bytes[i + 4] == W.drop) return true;
                }
                return false;
            }
        }.f;
        try t.expectEqual(wide, hasOp(wasm, 0x16));
        try t.expectEqual(wide, hasOp(wasm, 0x15));
    }
}
test "a64 jit bits: udiv" {
    try kt.kind(.udiv, Rel(wUdiv), .{});
}
test "a64 jit bits: sdiv" {
    try kt.kind(.sdiv, Rel(wSdiv), .{});
}
test "a64 jit bits: rev1 (RBIT, REV16, REV32, REV, CLZ, CLS)" {
    try kt.kind(.rev1, Rel(wRev1), .{});
}

test "a64 jit bits: tight lowering for ROR, SXTB/H/W, LSL, MUL, UDIV W, REV W" {
    if (!jc.enabled) return error.SkipZigTest;
    const mach = @import("../machine.zig");
    var m = try mach.Machine.init(std.testing.allocator);
    defer m.deinit();
    const buf = &m.cpu.priv.jit.buf;
    const block = std.mem.zeroes(@import("../../emu/kwemu.zig").Block);

    // ROR X2, X1, #7 (extr with b == c) -> i64.rotr (1 op!)
    {
        var e: Emit = .{ .buf = buf, .mem32 = false };
        jit.emitOp(&e, .{ .h = .extr, .a = 2, .b = 1, .c = 1, .d = 7, .e = 0 }, 0, 0, &block, false);
        try std.testing.expectEqualSlices(u8, &.{
            W.local_get, @intCast(cm.local(1)), W.i64_const, 7, W.i64_rotr, W.local_set, @intCast(cm.local(2)),
        }, buf[0..e.pos]);
    }
    // ROR W2, W1, #13 (extr W with b == c) -> i32.rotr + i64.extend_i32_u
    {
        var e: Emit = .{ .buf = buf, .mem32 = false };
        jit.emitOp(&e, .{ .h = .extr, .a = 2, .b = 1, .c = 1, .d = 13, .e = 32 }, 0, 0, &block, false);
        try std.testing.expectEqualSlices(u8, &.{
            W.local_get, @intCast(cm.local(1)), W.i32_wrap, W.i32_const, 13, W.i32_rotr, W.i64_ext_u, W.local_set, @intCast(cm.local(2)),
        }, buf[0..e.pos]);
    }
    // SXTB/SXTH/SXTW X2, W1 -> i64.extend8/16/32_s
    for ([_]struct { d: u8, op: u8 }{ .{ .d = 56, .op = i64_ext8_s }, .{ .d = 48, .op = i64_ext16_s }, .{ .d = 32, .op = i64_ext32_s } }) |case| {
        var e: Emit = .{ .buf = buf, .mem32 = false };
        jit.emitOp(&e, .{ .h = .sbfm, .a = 2, .b = 1, .d = case.d, .e = case.d, .f = 0, .g = 0 }, 0, 0, &block, false);
        try std.testing.expectEqualSlices(u8, &.{
            W.local_get, @intCast(cm.local(1)), case.op, W.local_set, @intCast(cm.local(2)),
        }, buf[0..e.pos]);
    }
    // LSL X2, X1, #5 (ubfm d=e=f=5) -> single i64.shl!
    {
        var e: Emit = .{ .buf = buf, .mem32 = false };
        jit.emitOp(&e, .{ .h = .ubfm, .a = 2, .b = 1, .d = 5, .e = 5, .f = 5 }, 0, 0, &block, false);
        try std.testing.expectEqualSlices(u8, &.{
            W.local_get, @intCast(cm.local(1)), W.i64_const, 5, W.i64_shl, W.local_set, @intCast(cm.local(2)),
        }, buf[0..e.pos]);
    }
    // MUL X2, X0, X1 (madd with Ra=XZR, sub=0) -> skips `0 +`
    {
        var e: Emit = .{ .buf = buf, .mem32 = false };
        jit.emitOp(&e, .{ .h = .madd, .a = 2, .b = 0, .c = 1, .d = ops.zr, .e = 0, .f = 0 }, 0, 0, &block, false);
        try std.testing.expectEqualSlices(u8, &.{
            W.local_get, @intCast(cm.local(0)), W.local_get, @intCast(cm.local(1)), W.i64_mul, W.local_set, @intCast(cm.local(2)),
        }, buf[0..e.pos]);
    }
}

test "a64 jit bits: SIMD REV/REV32/REV16/RBIT and single-branch SDIV/UDIV bytecode" {
    if (!jc.enabled) return error.SkipZigTest;
    const t = std.testing;
    const mach = @import("../machine.zig");
    var m = try mach.Machine.init(t.allocator);
    defer m.deinit();
    const buf = &m.cpu.priv.jit.buf;
    const block = std.mem.zeroes(@import("../../emu/kwemu.zig").Block);

    const hasSub = struct {
        fn f(hay: []const u8, needle: []const u8) bool {
            return std.mem.indexOf(u8, hay, needle) != null;
        }
    }.f;

    // REV X / REV32 X / REV16 X / REV W / REV16 W: SIMD uses i8x16.shuffle (0xfd 0x0d), !simd emits no 0xfd.
    const rev_cases = [_]struct { d: u8, e: u8, mask: [16]u8 }{
        .{ .d = 3, .e = 0, .mask = rev64_mask }, // REV X
        .{ .d = 2, .e = 0, .mask = rev32_mask }, // REV32 X
        .{ .d = 1, .e = 0, .mask = rev16_mask }, // REV16 X
        .{ .d = 2, .e = 32, .mask = rev32_mask }, // REV W
        .{ .d = 1, .e = 32, .mask = rev16_mask }, // REV16 W
    };
    for (rev_cases) |case| {
        var es: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
        jit.emitOp(&es, .{ .h = .rev1, .a = 2, .b = 1, .d = case.d, .e = case.e }, 0, 0, &block, false);
        const simd_len = es.pos;
        var shuf: [18]u8 = undefined;
        shuf[0] = 0xfd;
        shuf[1] = cm.S.i8x16_shuffle;
        @memcpy(shuf[2..18], &case.mask);
        try t.expect(hasSub(buf[0..simd_len], &shuf));

        var en: Emit = .{ .buf = buf, .mem32 = false, .simd = false };
        jit.emitOp(&en, .{ .h = .rev1, .a = 2, .b = 1, .d = case.d, .e = case.e }, 0, 0, &block, false);
        try t.expect(!hasSub(buf[0..en.pos], &.{0xfd}));
        if (case.d >= 2 and case.e == 0) try t.expect(simd_len < en.pos);
    }

    // RBIT X / RBIT W: SIMD uses i8x16.swizzle (0xfd 0x0e) + i8x16.shuffle (0xfd 0x0d) and shrinks bytecode.
    for ([_]u8{ 0, 32 }) |wflag| {
        var es: Emit = .{ .buf = buf, .mem32 = false, .simd = true };
        jit.emitOp(&es, .{ .h = .rev1, .a = 2, .b = 1, .d = 0, .e = wflag }, 0, 0, &block, false);
        const simd_len = es.pos;
        try t.expect(hasSub(buf[0..simd_len], &.{ 0xfd, cm.S.i8x16_swizzle }));
        try t.expect(hasSub(buf[0..simd_len], &.{ 0xfd, cm.S.i8x16_shuffle }));

        var en: Emit = .{ .buf = buf, .mem32 = false, .simd = false };
        jit.emitOp(&en, .{ .h = .rev1, .a = 2, .b = 1, .d = 0, .e = wflag }, 0, 0, &block, false);
        try t.expect(!hasSub(buf[0..en.pos], &.{0xfd}));
        try t.expect(simd_len < en.pos);
    }

    // SDIV X / SDIV W: single unlikely (d + 1) <=_u 1 cold branch (one W.@"if", no nested if!).
    for ([_]u8{ 0, 32 }) |dflag| {
        var e: Emit = .{ .buf = buf, .mem32 = false, .body = 1, .pos = 1 };
        jit.emitOp(&e, .{ .h = .sdiv, .a = 2, .b = 0, .c = 1, .d = dflag }, 0, 0, &block, false);
        const code = buf[1..e.pos];
        if (dflag == 0) {
            try t.expect(hasSub(code, &.{ W.i64_const, 1, W.i64_add, W.i64_const, 1, W.i64_le_u, W.@"if" }));
        } else {
            try t.expect(hasSub(code, &.{ W.i32_const, 1, W.i32_add, W.i32_const, 1, i32_le_u, W.@"if" }));
        }
        var n_if: usize = 0;
        for (code) |b| {
            if (b == W.@"if") n_if += 1;
        }
        try t.expectEqual(@as(usize, 1), n_if);
        try t.expectEqual(@as(u16, 1), e.nhints);
        // Bit 15 == 0 means unlikely (0x00).
        const packed_h = std.mem.readInt(u16, buf[jc.buf_size - 2 ..][0..2], .little);
        try t.expectEqual(@as(u16, 0), packed_h >> 15);
    }

    // MUL + UMULH/SMULH pair fusion under wide_mul: emits 1 single i64.mul_wide_* (0 drops!).
    for ([_]ops.H{ .umulh, .smulh }, [_]u8{ 0x16, 0x15 }) |hi_h, opcode| {
        const pair_fwd = [_]Op{
            .{ .h = .madd, .a = 2, .b = 0, .c = 1, .d = ops.zr, .e = 0, .f = 0 },
            .{ .h = hi_h, .a = 3, .b = 1, .c = 0 }, // commuted operands!
        };
        var ef: Emit = .{ .buf = buf, .mem32 = false, .wide_mul = true };
        ef.x.member = &pair_fwd;
        beginMember(&ef, &pair_fwd);
        jit.emitOp(&ef, pair_fwd[0], 0, 0, &block, false);
        jit.emitOp(&ef, pair_fwd[1], 1, 4, &block, false);
        try t.expectEqualSlices(u8, &.{
            W.local_get, @intCast(cm.local(0)), W.local_get, @intCast(cm.local(1)),
            0xfc,        opcode,                W.local_set, @intCast(cm.local(3)),
            W.local_set, @intCast(cm.local(2)),
        }, buf[0..ef.pos]);

        const pair_rev = [_]Op{
            .{ .h = hi_h, .a = 3, .b = 0, .c = 1 },
            .{ .h = .madd, .a = 2, .b = 0, .c = 1, .d = ops.zr, .e = 0, .f = 0 },
        };
        var er: Emit = .{ .buf = buf, .mem32 = false, .wide_mul = true };
        er.x.member = &pair_rev;
        beginMember(&er, &pair_rev);
        jit.emitOp(&er, pair_rev[0], 0, 0, &block, false);
        jit.emitOp(&er, pair_rev[1], 1, 4, &block, false);
        try t.expectEqualSlices(u8, &.{
            W.local_get, @intCast(cm.local(0)), W.local_get, @intCast(cm.local(1)),
            0xfc,        opcode,                W.local_set, @intCast(cm.local(3)),
            W.local_set, @intCast(cm.local(2)),
        }, buf[0..er.pos]);
    }

    // BFC X2, #8, #8 (bfm with b == XZR) -> single i64.and (0 shifts, 0 or!).
    {
        var e: Emit = .{ .buf = buf, .mem32 = false };
        jit.emitOp(&e, .{ .h = .bfm, .a = 2, .b = ops.zr, .d = 56, .e = 56, .f = 8, .g = 0, .imm = 0xff00 }, 0, 0, &block, false);
        try t.expect(!hasSub(buf[0..e.pos], &.{W.i64_or}));
        try t.expect(hasSub(buf[0..e.pos], &.{W.i64_and}));
    }

    // UDIV X / UDIV W: emits an unlikely branch hint on the zero-divisor guard.
    for ([_]u8{ 0, 32 }) |dflag| {
        var e: Emit = .{ .buf = buf, .mem32 = false, .body = 1, .pos = 1 };
        jit.emitOp(&e, .{ .h = .udiv, .a = 2, .b = 0, .c = 1, .d = dflag }, 0, 0, &block, false);
        try t.expectEqual(@as(u16, 1), e.nhints);
        const packed_h = std.mem.readInt(u16, buf[jc.buf_size - 2 ..][0..2], .little);
        try t.expectEqual(@as(u16, 0), packed_h >> 15);
    }
}

test "a64 jit bits: REV/RBIT SIMD+nosimd and SDIV/UDIV edge-case execution" {
    const t = std.testing;
    const mach = @import("../machine.zig");
    var m = try mach.Machine.init(t.allocator);
    defer m.deinit();

    // Build a block that exercises all 7 REV/RBIT ops + SDIV/UDIV X/W, plus 17
    // simultaneously live multi-use i32 values (i32 values cannot coalesce into
    // i64 X locals, overflowing the 16-slot IR i32 temp pool) so emitBody falls
    // back to bits.zig (emitOp) and executes our SIMD/single-branch Wasm live!
    var prog: [64]u32 = undefined;
    var n: usize = 0;
    // 17 independent i32 values in w10..w26 derived from w0.
    for (0..17) |i| {
        const rd: u32 = 10 + @as(u32, @intCast(i));
        prog[n] = 0x1100_0000 | ((@as(u32, @intCast(i)) + 1) << 10) | (0 << 5) | rd; // add w_rd, w0, #(i+1)
        n += 1;
    }
    // Use each w10..w26 twice (eor + add into w27) so none treeify and all 17 stay live at once.
    for (0..17) |i| {
        const rm: u32 = 10 + @as(u32, @intCast(i));
        prog[n] = 0x4a00_037b | (rm << 16); // eor w27, w27, w_rm
        n += 1;
    }
    for (0..17) |i| {
        const rm: u32 = 10 + @as(u32, @intCast(i));
        prog[n] = 0x0b00_037b | (rm << 16); // add w27, w27, w_rm
        n += 1;
    }
    // Now the actual bits.zig ops under test (inputs x0, x1 -> outputs x2..x9, x28, x29, x30):
    prog[n] = 0xdac0_0c02; // rev   x2, x0
    n += 1;
    prog[n] = 0xdac0_0803; // rev32 x3, x0
    n += 1;
    prog[n] = 0xdac0_0404; // rev16 x4, x0
    n += 1;
    prog[n] = 0x5ac0_0805; // rev   w5, w0
    n += 1;
    prog[n] = 0x5ac0_0406; // rev16 w6, w0
    n += 1;
    prog[n] = 0xdac0_0007; // rbit  x7, x0
    n += 1;
    prog[n] = 0x5ac0_0008; // rbit  w8, w0
    n += 1;
    prog[n] = 0x9ac1_0c09; // sdiv  x9, x0, x1
    n += 1;
    prog[n] = 0x1ac1_0c1c; // sdiv  w28, w0, w1
    n += 1;
    prog[n] = 0x9ac1_081d; // udiv  x29, x0, x1
    n += 1;
    prog[n] = 0x1ac1_081e; // udiv  w30, w0, w1
    n += 1;
    prog[n] = 0xd400_0001; // svc #0
    n += 1;
    m.code(kt.code_va, prog[0..n]);

    const Case = struct { a: u64, b: u64 };
    const cases = [_]Case{
        .{ .a = 0x0123_4567_89ab_cdef, .b = 0 }, // div by 0
        .{ .a = 0x8000_0000_0000_0000, .b = ones }, // INT64_MIN / -1
        .{ .a = 0xdead_beef_8000_0000, .b = 0x1234_5678_ffff_ffff }, // INT32_MIN / -1 (dirty upper 32!)
        .{ .a = 0x8000_0000_0000_0001, .b = ones }, // (INT64_MIN + 1) / -1
        .{ .a = 0x0000_0000_0000_0000, .b = ones }, // 0 / -1
        .{ .a = ones, .b = ones }, // -1 / -1
        .{ .a = 0xf0e1_d2c3_b4a5_9687, .b = 7 }, // neg / pos
        .{ .a = 0x7fff_ffff_7fff_ffff, .b = @bitCast(@as(i64, -7)) }, // pos / neg
        .{ .a = 0x0000_0001_8000_0001, .b = 0x0000_0002_0000_0003 }, // normal +/+ with upper bits
        .{ .a = 0xffff_ffff_ffff_ff9c, .b = 0xffff_ffff_ffff_fff9 }, // -100 / -7
    };

    const runCases = struct {
        fn check(mach_ptr: *mach.Machine, list: []const Case, count: usize) !void {
            for (list) |c| {
                mach_ptr.regs.pc = kt.code_va;
                mach_ptr.regs.x[0] = c.a;
                mach_ptr.regs.x[1] = c.b;
                try t.expectEqual(@as(u32, mach.EV_SYSCALL), mach_ptr.run(count + 16));

                const a = c.a;
                const b = c.b;
                const a32: u32 = @truncate(a);
                const b32: u32 = @truncate(b);
                const rev32_64: u64 = (@as(u64, @byteSwap(@as(u32, @truncate(a >> 32)))) << 32) | @byteSwap(a32);
                const rev16_64: u64 = ((a & 0x00ff_00ff_00ff_00ff) << 8) | ((a >> 8) & 0x00ff_00ff_00ff_00ff);
                const rev16_32: u32 = ((a32 & 0x00ff_00ff) << 8) | ((a32 >> 8) & 0x00ff_00ff);

                const sa: i64 = @bitCast(a);
                const sb: i64 = @bitCast(b);
                const exp_sdiv64: u64 = if (sb == 0) 0 else if (sb == -1) @bitCast(@as(i64, 0) -% sa) else @bitCast(@divTrunc(sa, sb));
                const sa32: i32 = @bitCast(a32);
                const sb32: i32 = @bitCast(b32);
                const exp_sdiv32: u64 = @as(u32, @bitCast(if (sb32 == 0) @as(i32, 0) else if (sb32 == -1) @as(i32, 0) -% sa32 else @divTrunc(sa32, sb32)));
                const exp_udiv64: u64 = if (b == 0) 0 else a / b;
                const exp_udiv32: u64 = if (b32 == 0) 0 else a32 / b32;

                try t.expectEqual(@byteSwap(a), mach_ptr.regs.x[2]);
                try t.expectEqual(rev32_64, mach_ptr.regs.x[3]);
                try t.expectEqual(rev16_64, mach_ptr.regs.x[4]);
                try t.expectEqual(@as(u64, @byteSwap(a32)), mach_ptr.regs.x[5]);
                try t.expectEqual(@as(u64, rev16_32), mach_ptr.regs.x[6]);
                try t.expectEqual(@bitReverse(a), mach_ptr.regs.x[7]);
                try t.expectEqual(@as(u64, @bitReverse(a32)), mach_ptr.regs.x[8]);
                try t.expectEqual(exp_sdiv64, mach_ptr.regs.x[9]);
                try t.expectEqual(exp_sdiv32, mach_ptr.regs.x[28]);
                try t.expectEqual(exp_udiv64, mach_ptr.regs.x[29]);
                try t.expectEqual(exp_udiv32, mach_ptr.regs.x[30]);
            }
        }
    }.check;

    if (!jc.enabled) {
        try runCases(&m, &cases, n);
        return;
    }

    const st = &m.cpu.priv.jit;
    const host_caps = st.caps;
    const modes: []const bool = if (host_caps & jc.cap_simd != 0) &.{ true, false } else &.{false};
    for (modes) |use_simd| {
        m.cpu.resetCache();
        st.caps = if (use_simd) host_caps else host_caps & ~jc.cap_simd;
        st.max_bytes = 0;
        const compiles = st.compiles;
        try runCases(&m, &cases, n);
        try t.expect(st.compiles > compiles);
        const wasm = st.buf[0..st.max_bytes];
        const has_shuf = std.mem.indexOf(u8, wasm, &.{ 0xfd, cm.S.i8x16_shuffle }) != null;
        try t.expectEqual(use_simd, has_shuf);
        // Verify single-branch SDIV pattern is in the compiled module too.
        try t.expect(std.mem.indexOf(u8, wasm, &.{ W.i64_const, 1, W.i64_add, W.i64_const, 1, W.i64_le_u, W.@"if" }) != null);
    }
}
