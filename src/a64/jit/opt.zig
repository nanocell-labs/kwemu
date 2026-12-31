// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Linear optimization passes over the A64 Flat SSA IR (`ir.zig`).
//!
//! Runs in O(N) over a single member's `IrBuf` with zero heap allocation:
//!  1. `forward`: alias resolution, constant folding, algebraic simplification,
//!     known-zero bitmask (`zmask`) tracking, redundant `and 0xffffffff` /
//!     `zext32` elimination, and W-mode 64->32 narrowing (`add/sub/and/or/xor/mul`
//!     + `wrap32(zext32(x)) -> x`).
//!  2. `backward`: exact consumer counts (`uses`), dead code & dead flag
//!     elimination (`fl.dead`), and single-use stack treeification (`fl.tree`)
//!     for pure expressions with no intervening ordering hazard.

const std = @import("std");
const builtin = @import("builtin");
const O = @import("../ops.zig");
const cm = @import("common.zig");
const ir_mod = @import("ir.zig");
const IrBuf = ir_mod.IrBuf;
const Inst = ir_mod.Inst;
const Op = ir_mod.Op;
const Ty = ir_mod.Ty;
const Val = ir_mod.Val;
const Cmp = ir_mod.Cmp;
const no_val = ir_mod.no_val;
const max_inst = ir_mod.max_inst;

const verify_on = builtin.mode == .Debug or builtin.mode == .ReleaseSafe or builtin.is_test;

const u32_mask: u64 = 0xffff_ffff;
const u64_all: u64 = std.math.maxInt(u64);

const cond_masks: [16]u16 = blk: {
    @setEvalBranchQuota(100_000);
    var t: [16]u16 = undefined;
    for (0..16) |i| t[i] = O.condMask(@intCast(i));
    break :blk t;
};

fn condOf(mask: u16) ?u4 {
    for (cond_masks, 0..) |m, i| if (m == mask) return @intCast(i);
    return null;
}

fn evalFlags(buf: *const IrBuf, fv: Val) ?u64 {
    if (fv == no_val or fv >= buf.len) return null;
    const f = buf.insts[fv];
    switch (f.op) {
        .flags_exact => {
            const v = buf.constVal(f.a) orelse return null;
            return v & 0xf000_0000;
        },
        .flags_logic => {
            const ka = buf.constVal(f.a) orelse return null;
            if (f.fl.w32) {
                const a: u32 = @truncate(ka);
                const n: u64 = @as(u64, a >> 31) << 31;
                const z: u64 = @as(u64, @intFromBool(a == 0)) << 30;
                return n | z;
            } else {
                const n: u64 = (ka >> 63) << 31;
                const z: u64 = @as(u64, @intFromBool(ka == 0)) << 30;
                return n | z;
            }
        },
        .flags_sub, .flags_add => {
            const sub = f.op == .flags_sub;
            // `a - a` always yields R=0, N=0, Z=1, C=1, V=0 -> 0x6000_0000.
            if (sub and f.a == f.b) return 0x6000_0000;
            const ka = buf.constVal(f.a) orelse return null;
            const kb = buf.constVal(f.b) orelse return null;
            if (f.fl.w32) {
                const a: u32 = @truncate(ka);
                const b: u32 = @truncate(kb);
                const r: u32 = if (sub) a -% b else a +% b;
                const n: u64 = @as(u64, r >> 31) << 31;
                const z: u64 = @as(u64, @intFromBool(r == 0)) << 30;
                const c: u64 = @as(u64, @intFromBool(if (sub) a >= b else r < a)) << 29;
                const v: u64 = @as(u64, (if (sub) (a ^ b) & (a ^ r) else (a ^ r) & (b ^ r)) >> 31) << 28;
                return n | z | c | v;
            } else {
                const r: u64 = if (sub) ka -% kb else ka +% kb;
                const n: u64 = (r >> 63) << 31;
                const z: u64 = @as(u64, @intFromBool(r == 0)) << 30;
                const c: u64 = @as(u64, @intFromBool(if (sub) ka >= kb else r < ka)) << 29;
                const v: u64 = ((if (sub) (ka ^ kb) & (ka ^ r) else (ka ^ r) & (kb ^ r)) >> 63) << 28;
                return n | z | c | v;
            }
        },
        .flags_ccmp => {
            const kc = buf.constVal(f.a) orelse return null;
            if (@as(u32, @truncate(kc)) == 0) return @as(u64, f.aux) << 28;
            return evalFlags(buf, f.b);
        },
        else => return null,
    }
}

pub const OptConfig = struct {
    wide_mul: bool = false,
    for_wire: bool = false,
};

pub fn run(buf: *IrBuf) void {
    runWith(buf, .{});
}

pub fn runWith(buf: *IrBuf, cfg: OptConfig) void {
    if (buf.overflow or buf.len == 0) return;
    if (verify_on) verifyImpl(buf, false, false);
    forward(buf);
    gvnPass(buf);
    backwardImpl(buf, false, cfg);
    if (verify_on and !buf.overflow) verifyImpl(buf, true, !cfg.for_wire);
}

/// Comptime-specialized optimizer entry point for `KWIR` wire builds
/// (`-Dkwemu-jit-ir-only=true`): dead-strips Wasm stack treeification,
/// Wasm local coalescing, and tombstone liveness passes at compile time.
pub fn runWire(buf: *IrBuf) void {
    if (buf.overflow or buf.len == 0) return;
    if (verify_on) verifyImpl(buf, false, false);
    forward(buf);
    gvnPass(buf);
    backwardImpl(buf, true, .{ .for_wire = true });
    if (verify_on and !buf.overflow) verifyImpl(buf, true, false);
}

inline fn isCommutative(op: Op) bool {
    return IrBuf.isCommutative(op);
}

inline fn isGvnEligible(op: Op) bool {
    return IrBuf.isGvnEligible(op);
}

inline fn gvnHash(inst: Inst) u8 {
    const w0: u32 = (@as(u32, @intFromEnum(inst.op))) |
        (@as(u32, inst.aux) << 8) |
        (@as(u32, @intFromBool(inst.fl.w32)) << 16) |
        (@as(u32, inst.a) << 17);
    const w1: u32 = @as(u32, inst.b) | (@as(u32, inst.c) << 16);
    const w2: u32 = @as(u32, inst.aux16) ^ (@as(u32, inst.a) >> 15);
    var h: u32 = w0 *% 0x9e37_79b1;
    h = (h ^ w1) *% 0x85eb_ca6b;
    h ^= w2 *% 0xc2b2_ae35;
    return @truncate(h ^ (h >> 8) ^ (h >> 16) ^ (h >> 24));
}

fn gvnEqual(x: Inst, y: Inst) bool {
    return x.op == y.op and x.aux == y.aux and x.fl.w32 == y.fl.w32 and
        x.a == y.a and x.b == y.b and x.c == y.c and x.aux16 == y.aux16;
}

fn evalCmp32(cc: Cmp, a: u32, b: u32) i32 {
    const sa: i32 = @bitCast(a);
    const sb: i32 = @bitCast(b);
    const r = switch (cc) {
        .eq => a == b,
        .ne => a != b,
        .lt_s => sa < sb,
        .lt_u => a < b,
        .gt_s => sa > sb,
        .gt_u => a > b,
        .le_s => sa <= sb,
        .le_u => a <= b,
        .ge_s => sa >= sb,
        .ge_u => a >= b,
    };
    return @intFromBool(r);
}

fn evalCmp64(cc: Cmp, a: u64, b: u64) i32 {
    const sa: i64 = @bitCast(a);
    const sb: i64 = @bitCast(b);
    const r = switch (cc) {
        .eq => a == b,
        .ne => a != b,
        .lt_s => sa < sb,
        .lt_u => a < b,
        .gt_s => sa > sb,
        .gt_u => a > b,
        .le_s => sa <= sb,
        .le_u => a <= b,
        .ge_s => sa >= sb,
        .ge_u => a >= b,
    };
    return @intFromBool(r);
}

/// Forward pass:
///  - Resolves value aliases (`alias[v]`) produced by algebraic folding.
///  - Folds constants (`k32`/`k64`), identities, and `wrap32(zext32(x)) -> x`.
///  - Computes exact known-zero masks (`zmask[v]`) and eliminates redundant
///    `and64(x, 0xffffffff)` when `zmask[x] <= 0xffffffff`.
///  - Narrows `and64(bin64(a, b), 0xffffffff)` (and `wrap32(bin64(a, b))`) to
///    native `i32` ops so chains of A64 W-register arithmetic stay in `i32`.
inline fn canMutateConst(buf: *const IrBuf, v: Val) bool {
    if (v == no_val or buf.uses[v] != 1) return false;
    const op = buf.insts[v].op;
    return op == .k64 or op == .k32;
}

fn addZmask64(za: u64, zb: u64) u64 {
    const or_m = za | zb;
    if (or_m == 0) return 0;
    const tz: u6 = @intCast(@ctz(or_m));
    const low_keep: u64 = u64_all << tz;
    const sum_ov = @addWithOverflow(za, zb);
    if (sum_ov[1] == 0) {
        const top_keep: u64 = u64_all >> @intCast(@clz(sum_ov[0]));
        return top_keep & low_keep;
    }
    return low_keep;
}

fn subZmask64(za: u64, zb: u64) u64 {
    const or_m = za | zb;
    if (or_m == 0) return 0;
    return u64_all << @intCast(@ctz(or_m));
}

fn mulZmask64(za: u64, zb: u64) u64 {
    if (za == 0 or zb == 0) return 0;
    const tz_sum: u32 = @as(u32, @ctz(za)) + @as(u32, @ctz(zb));
    if (tz_sum >= 64) return 0;
    const low_keep: u64 = u64_all << @intCast(tz_sum);
    // Avoid `u128` multiply (which emits `__multi3` import on wasm64 freestanding):
    // `@clz(za) + @clz(zb) >= 64` guarantees `za * zb <= u64_all` with exact 64-bit mul!
    if (@as(u32, @clz(za)) + @as(u32, @clz(zb)) >= 64) {
        const prod: u64 = za *% zb;
        const top_keep: u64 = u64_all >> @intCast(@clz(prod));
        return top_keep & low_keep;
    }
    return low_keep;
}

fn addZmask32(za_in: u64, zb_in: u64) u64 {
    const za: u32 = @truncate(za_in);
    const zb: u32 = @truncate(zb_in);
    const or_m = za | zb;
    if (or_m == 0) return 0;
    const tz: u5 = @intCast(@ctz(or_m));
    const low_keep: u32 = @as(u32, 0xffff_ffff) << tz;
    const sum: u64 = @as(u64, za) + @as(u64, zb);
    if (sum <= u32_mask) {
        const top_keep: u32 = @as(u32, 0xffff_ffff) >> @intCast(@clz(@as(u32, @intCast(sum))));
        return top_keep & low_keep;
    }
    return low_keep;
}

fn subZmask32(za_in: u64, zb_in: u64) u64 {
    const or_m: u32 = @truncate(za_in | zb_in);
    if (or_m == 0) return 0;
    return @as(u32, 0xffff_ffff) << @intCast(@ctz(or_m));
}

fn mulZmask32(za_in: u64, zb_in: u64) u64 {
    const za: u32 = @truncate(za_in);
    const zb: u32 = @truncate(zb_in);
    if (za == 0 or zb == 0) return 0;
    const tz_sum: u32 = @as(u32, @ctz(za)) + @as(u32, @ctz(zb));
    if (tz_sum >= 32) return 0;
    const low_keep: u32 = @as(u32, 0xffff_ffff) << @intCast(tz_sum);
    const prod: u64 = @as(u64, za) * @as(u64, zb);
    if (prod <= u32_mask) {
        const top_keep: u32 = @as(u32, 0xffff_ffff) >> @intCast(@clz(@as(u32, @intCast(prod))));
        return top_keep & low_keep;
    }
    return low_keep;
}

inline fn isTrackedXSlot(slot: u8) bool {
    return slot < 32 or slot == O.tpidr_slot;
}

/// Returns the signed source width (8, 16, or 32) if `inst` is a sign-extending
/// 64-bit `mem_load` (`LDRSB X`, `LDRSH X`, `LDRSW X`), else 64.
inline fn memLoadSignedBits(inst: Inst) u8 {
    if (inst.op != .mem_load) return 64;
    if ((inst.aux16 & ir_mod.mem_signed) == 0 or (inst.aux16 & ir_mod.mem_w32_mask) != 0) return 64;
    return switch (inst.aux16 & ir_mod.mem_sz_mask) {
        0 => 8,
        1 => 16,
        2 => 32,
        else => 64,
    };
}

fn getOrReuseZero(buf: *IrBuf, fi: Val, w32: bool, zero32: *Val, zero64: *Val) ?Val {
    if (w32) {
        if (zero32.* != no_val and buf.insts[zero32.*].op == .k32 and IrBuf.k32Val(buf.insts[zero32.*]) == 0) {
            buf.uses[zero32.*] +|= 1;
            return zero32.*;
        }
        if (buf.uses[fi] == 1) {
            setK32(buf, fi, 0);
            zero32.* = fi;
            return fi;
        }
        return null;
    } else {
        if (zero64.* != no_val and buf.insts[zero64.*].op == .k64 and buf.immOf(buf.insts[zero64.*]) == 0) {
            buf.uses[zero64.*] +|= 1;
            return zero64.*;
        }
        if (buf.uses[fi] == 1 and buf.n_imm < ir_mod.max_imm) {
            setK64(buf, fi, 0);
            zero64.* = fi;
            return fi;
        }
        return null;
    }
}

fn canInvertBoolInPlace(buf: *const IrBuf, v: Val, depth: u8) bool {
    if (depth == 0 or v == no_val or buf.uses[v] != 1) return false;
    const inst = buf.insts[v];
    return switch (inst.op) {
        .cmp32, .cmp64 => true,
        .eqz32 => buf.zmask[inst.a] <= 1,
        .and32, .or32 => buf.zmask[inst.a] <= 1 and buf.zmask[inst.b] <= 1 and
            canInvertBoolInPlace(buf, inst.a, depth - 1) and
            canInvertBoolInPlace(buf, inst.b, depth - 1),
        else => false,
    };
}

fn invertBoolInPlace(buf: *IrBuf, v: Val) Val {
    const inst = &buf.insts[v];
    switch (inst.op) {
        .cmp32, .cmp64 => {
            inst.aux = @intFromEnum(@as(Cmp, @enumFromInt(inst.aux)).invert());
            return v;
        },
        .eqz32 => {
            const x = inst.a;
            inst.op = .nop;
            inst.fl = .{};
            return x;
        },
        .and32, .or32 => {
            const na = invertBoolInPlace(buf, inst.a);
            const nb = invertBoolInPlace(buf, inst.b);
            inst.op = if (inst.op == .and32) .or32 else .and32;
            inst.a = na;
            inst.b = nb;
            buf.zmask[v] = 1;
            return v;
        },
        else => unreachable,
    }
}

const InnerCond = union(enum) {
    none,
    konst: u1,
    val: Val,
};

/// Lower `test_cond(inner_fi, mask)` into reusable dead slot(s) `inner_fi`
/// (and optionally `aux_slot` for `flags_add` non-zero constant negation)
/// without allocating new IR indices. Preserves SSA order (`inner_fi < aux_slot < i`).
fn lowerInnerFlagsCond(
    buf: *IrBuf,
    inner_fi: Val,
    aux_slot: ?Val,
    mask: u16,
    zero32: *Val,
    zero64: *Val,
) InnerCond {
    if (mask == 0) return .{ .konst = 0 };
    if (mask == 0xffff) return .{ .konst = 1 };
    if (evalFlags(buf, inner_fi)) |nzcv| {
        return .{ .konst = @truncate((mask >> @intCast((nzcv >> 28) & 15)) & 1) };
    }
    const cc = condOf(mask) orelse return .none;
    const f = buf.insts[inner_fi];
    const sign_bit: u64 = if (f.fl.w32) 0x8000_0000 else (@as(u64, 1) << 63);
    switch (f.op) {
        .flags_sub => {
            const fb_k = buf.constVal(f.b);
            const fb_zero = if (f.fl.w32) (fb_k != null and @as(u32, @truncate(fb_k.?)) == 0) else (fb_k != null and fb_k.? == 0);
            const no_ovf = (buf.zmask[f.a] & sign_bit) == 0 and (buf.zmask[f.b] & sign_bit) == 0;
            if (fb_zero and (cc == 2 or cc == 3 or cc == 6 or cc == 7)) {
                return .{ .konst = @intFromBool(cc == 2 or cc == 7) };
            }
            if (no_ovf and (cc == 6 or cc == 7)) {
                return .{ .konst = @intFromBool(cc == 7) };
            }
            const mapped: ?Cmp = switch (cc) {
                0 => .eq,
                1 => .ne,
                2 => .ge_u,
                3 => .lt_u,
                4 => if (fb_zero or no_ovf) .lt_s else null,
                5 => if (fb_zero or no_ovf) .ge_s else null,
                8 => .gt_u,
                9 => .le_u,
                10 => .ge_s,
                11 => .lt_s,
                12 => .gt_s,
                13 => .le_s,
                else => null,
            };
            const mcc = mapped orelse return .none;
            buf.insts[inner_fi] = .{
                .op = if (f.fl.w32) .cmp32 else .cmp64,
                .ty = .i32,
                .aux = @intFromEnum(mcc),
                .a = f.a,
                .b = f.b,
            };
            buf.zmask[inner_fi] = 1;
            return .{ .val = inner_fi };
        },
        .flags_add => {
            const fb_k = buf.constVal(f.b);
            const fb_zero = if (f.fl.w32) (fb_k != null and @as(u32, @truncate(fb_k.?)) == 0) else (fb_k != null and fb_k.? == 0);
            if (fb_zero) {
                if (cc == 2 or cc == 6 or cc == 8) return .{ .konst = 0 };
                if (cc == 3 or cc == 7 or cc == 9) return .{ .konst = 1 };
                if (cc == 0) {
                    buf.insts[inner_fi] = .{
                        .op = if (f.fl.w32) .eqz32 else .eqz64,
                        .ty = .i32,
                        .a = f.a,
                    };
                    buf.zmask[inner_fi] = 1;
                    return .{ .val = inner_fi };
                }
                const mapped: ?Cmp = switch (cc) {
                    1 => .ne,
                    4, 11 => .lt_s,
                    5, 10 => .ge_s,
                    12 => .gt_s,
                    13 => .le_s,
                    else => null,
                };
                const mcc = mapped orelse return .none;
                buf.insts[inner_fi] = .{
                    .op = if (f.fl.w32) .cmp32 else .cmp64,
                    .ty = .i32,
                    .aux = @intFromEnum(mcc),
                    .a = f.a,
                    .b = f.b,
                };
                buf.zmask[inner_fi] = 1;
                return .{ .val = inner_fi };
            }
            const kv = fb_k orelse return .none;
            const is_min_s = if (f.fl.w32) (@as(u32, @truncate(kv)) == 0x8000_0000) else (kv == (@as(u64, 1) << 63));
            if (is_min_s and (cc == 10 or cc == 11 or cc == 12 or cc == 13)) {
                return .{ .konst = @intFromBool(cc == 11 or cc == 13) };
            }
            const cmp_slot = aux_slot orelse return .none;
            if (!f.fl.w32 and buf.n_imm >= ir_mod.max_imm) return .none;
            if (cc == 6 or cc == 7) {
                const pos_v = cc == 6;
                if (f.fl.w32) {
                    const ks: i32 = @bitCast(@as(u32, @truncate(kv)));
                    const bound: i32 = if (ks > 0) (std.math.maxInt(i32) - ks) else (std.math.minInt(i32) - ks);
                    const mcc: Cmp = if (ks > 0) (if (pos_v) .gt_s else .le_s) else (if (pos_v) .lt_s else .ge_s);
                    setK32(buf, inner_fi, @bitCast(bound));
                    buf.insts[cmp_slot] = .{ .op = .cmp32, .ty = .i32, .aux = @intFromEnum(mcc), .a = f.a, .b = inner_fi };
                } else {
                    const ks: i64 = @bitCast(kv);
                    const bound: i64 = if (ks > 0) (std.math.maxInt(i64) - ks) else (std.math.minInt(i64) - ks);
                    const mcc: Cmp = if (ks > 0) (if (pos_v) .gt_s else .le_s) else (if (pos_v) .lt_s else .ge_s);
                    setK64(buf, inner_fi, @bitCast(bound));
                    buf.insts[cmp_slot] = .{ .op = .cmp64, .ty = .i32, .aux = @intFromEnum(mcc), .a = f.a, .b = inner_fi };
                }
                buf.zmask[cmp_slot] = 1;
                return .{ .val = cmp_slot };
            }
            const mapped: ?Cmp = switch (cc) {
                0 => .eq,
                1 => .ne,
                2 => .ge_u,
                3 => .lt_u,
                8 => .gt_u,
                9 => .le_u,
                10 => .ge_s,
                11 => .lt_s,
                12 => .gt_s,
                13 => .le_s,
                else => null,
            };
            const mcc = mapped orelse return .none;
            if (f.fl.w32) {
                setK32(buf, inner_fi, 0 -% @as(u32, @truncate(kv)));
                buf.insts[cmp_slot] = .{ .op = .cmp32, .ty = .i32, .aux = @intFromEnum(mcc), .a = f.a, .b = inner_fi };
            } else {
                setK64(buf, inner_fi, 0 -% kv);
                buf.insts[cmp_slot] = .{ .op = .cmp64, .ty = .i32, .aux = @intFromEnum(mcc), .a = f.a, .b = inner_fi };
            }
            buf.zmask[cmp_slot] = 1;
            return .{ .val = cmp_slot };
        },
        .flags_logic => {
            if (cc == 2 or cc == 6 or cc == 8) return .{ .konst = 0 };
            if (cc == 3 or cc == 7 or cc == 9) return .{ .konst = 1 };
            const non_neg = (buf.zmask[f.a] & sign_bit) == 0;
            if (non_neg) {
                if (cc == 4 or cc == 11) return .{ .konst = 0 };
                if (cc == 5 or cc == 10) return .{ .konst = 1 };
            }
            if (cc == 0 or (non_neg and cc == 13)) {
                buf.insts[inner_fi] = .{ .op = if (f.fl.w32) .eqz32 else .eqz64, .ty = .i32, .a = f.a };
                buf.zmask[inner_fi] = 1;
                return .{ .val = inner_fi };
            }
            if ((cc == 1 or (non_neg and cc == 12)) and f.fl.w32 and (buf.zmask[f.a] & ~@as(u64, 1)) == 0) {
                buf.insts[inner_fi].op = .nop;
                buf.insts[inner_fi].fl = .{};
                return .{ .val = f.a };
            }
            const mapped: ?Cmp = switch (cc) {
                1 => .ne,
                4, 11 => .lt_s,
                5, 10 => .ge_s,
                12 => if (non_neg) .ne else .gt_s,
                13 => .le_s,
                else => null,
            };
            const mcc = mapped orelse return .none;
            const z_slot = aux_slot orelse return .none;
            const zv = getOrReuseZero(buf, z_slot, f.fl.w32, zero32, zero64) orelse return .none;
            buf.insts[inner_fi] = .{
                .op = if (f.fl.w32) .cmp32 else .cmp64,
                .ty = .i32,
                .aux = @intFromEnum(mcc),
                .a = f.a,
                .b = zv,
            };
            buf.zmask[inner_fi] = 1;
            return .{ .val = inner_fi };
        },
        else => return .none,
    }
}

const Interval = ir_mod.Interval;
const no_iv: u8 = ir_mod.no_iv;
const max_iv: usize = ir_mod.max_iv;

/// Bitmask of bits that can be 1 for any integer `x` in `[iv.lo, iv.hi]`.
/// All bit positions strictly above `MSB(lo ^ hi)` are identical across the entire
/// interval, so any bit that is 0 above `MSB(lo ^ hi)` is provably 0 for every `x`.
inline fn ivKnownMask(iv: Interval) u64 {
    const diff = iv.lo ^ iv.hi;
    const vary: u64 = if (diff == 0) 0 else (u64_all >> @intCast(@clz(diff)));
    return iv.hi | vary;
}

const IvTable = struct {
    s: *ir_mod.IvStorage,

    fn init(s: *ir_mod.IvStorage, n: usize) IvTable {
        for (0..n) |i| s.idx[i] = no_iv;
        s.len = 0;
        return .{ .s = s };
    }

    inline fn get(self: IvTable, buf: *const IrBuf, v: Val) Interval {
        if (buf.constVal(v)) |k| return .{ .lo = k, .hi = k };
        const slot = self.s.idx[v];
        if (slot != no_iv) return self.s.pool[slot];
        return .{ .lo = 0, .hi = buf.zmask[v] };
    }

    inline fn get32(self: IvTable, buf: *const IrBuf, v: Val) Interval {
        const iv = self.get(buf, v);
        return .{ .lo = @min(iv.lo, u32_mask), .hi = @min(iv.hi, u32_mask) };
    }

    /// Record interval `iv_in` for newly computed instruction `i`, tightening
    /// `buf.zmask[i]` from `ivKnownMask` (feeding `hi32_zero` / `known_u32`
    /// downstream to `lower.zig` / `mem.zig`). Returns true iff `i` folded to a
    /// compile-time constant (`lo == hi`).
    inline fn set(
        self: IvTable,
        buf: *IrBuf,
        i: usize,
        iv_in: Interval,
        fold_const: bool,
        zero32: *Val,
        zero64: *Val,
        any_k32: *Val,
        any_k64: *Val,
    ) bool {
        return self.setLoHi(buf, i, iv_in.lo, iv_in.hi, fold_const, zero32, zero64, any_k32, any_k64);
    }

    noinline fn setLoHi(
        self: IvTable,
        buf: *IrBuf,
        i: usize,
        lo_in: u64,
        hi_in: u64,
        fold_const: bool,
        zero32: *Val,
        zero64: *Val,
        any_k32: *Val,
        any_k64: *Val,
    ) bool {
        const is32 = buf.insts[i].ty == .i32;
        var zm = buf.zmask[i];
        if (is32) zm &= u32_mask;
        var iv: Interval = .{ .lo = lo_in, .hi = hi_in };
        if (is32) iv.hi = @min(iv.hi, u32_mask);
        iv.hi = @min(iv.hi, zm);
        if (iv.lo > iv.hi) {
            // Unreachable contradictory path: fall back to sound zmask bound.
            buf.zmask[i] = zm;
            self.s.idx[i] = no_iv;
            return false;
        }
        if (iv.lo == iv.hi) {
            if (fold_const and !buf.insts[i].fl.side_fx) {
                if (is32) {
                    const kv: u32 = @truncate(iv.lo);
                    setK32(buf, i, kv);
                    any_k32.* = @intCast(i);
                    if (kv == 0) zero32.* = @intCast(i);
                    self.s.idx[i] = no_iv;
                    return true;
                } else if (buf.insts[i].ty == .i64 and buf.n_imm < ir_mod.max_imm) {
                    setK64(buf, i, iv.lo);
                    any_k64.* = @intCast(i);
                    if (iv.lo == 0) zero64.* = @intCast(i);
                    self.s.idx[i] = no_iv;
                    return true;
                }
            }
            buf.zmask[i] = iv.lo;
            self.s.idx[i] = no_iv;
            return false;
        }
        zm &= ivKnownMask(iv);
        if (is32) zm &= u32_mask;
        buf.zmask[i] = zm;
        iv.hi = @min(iv.hi, zm);
        if (iv.lo > iv.hi) {
            self.s.idx[i] = no_iv;
            return false;
        }
        if (iv.lo > 0 or iv.hi < zm) {
            if (self.s.len < max_iv) {
                const slot = self.s.len;
                self.s.pool[slot] = iv;
                self.s.idx[i] = slot;
                self.s.len += 1;
                return false;
            }
        }
        self.s.idx[i] = no_iv;
        return false;
    }

    /// Refine an already-defined SSA value `v` on the fallthrough of a dominating
    /// `side_exit`. SOUNDNESS: NEVER tightens `buf.zmask[v]` (which may be read
    /// at uses of `v` BEFORE the `side_exit`) and NEVER mutates an existing pool
    /// entry (append-only so aliased values stay independent).
    inline fn refine(self: IvTable, buf: *const IrBuf, v: Val, bound: Interval) void {
        self.refineLoHi(buf, v, bound.lo, bound.hi);
    }

    noinline fn refineLoHi(self: IvTable, buf: *const IrBuf, v: Val, b_lo: u64, b_hi: u64) void {
        if (v == no_val or buf.constVal(v) != null) return;
        const cur = self.get(buf, v);
        const lo = @max(cur.lo, b_lo);
        const hi = @min(cur.hi, b_hi);
        if (lo > hi) return;
        if (lo == cur.lo and hi == cur.hi) return;
        if (self.s.len < max_iv) {
            const slot = self.s.len;
            self.s.pool[slot] = .{ .lo = lo, .hi = hi };
            self.s.idx[v] = slot;
            self.s.len += 1;
        }
    }
};

inline fn ivAdd64(a: Interval, b: Interval) Interval {
    const lo_ov = @addWithOverflow(a.lo, b.lo);
    const hi_ov = @addWithOverflow(a.hi, b.hi);
    if (lo_ov[1] == hi_ov[1]) return .{ .lo = lo_ov[0], .hi = hi_ov[0] };
    return .{ .lo = 0, .hi = u64_all };
}

inline fn ivAdd32(a: Interval, b: Interval) Interval {
    const lo_s: u64 = a.lo + b.lo;
    const hi_s: u64 = a.hi + b.hi;
    if (hi_s <= u32_mask) return .{ .lo = lo_s, .hi = hi_s };
    if (lo_s > u32_mask) return .{ .lo = lo_s & u32_mask, .hi = hi_s & u32_mask };
    return .{ .lo = 0, .hi = u32_mask };
}

inline fn ivSub64(a: Interval, b: Interval) Interval {
    if (a.lo >= b.hi) return .{ .lo = a.lo - b.hi, .hi = a.hi - b.lo };
    if (a.hi < b.lo) return .{ .lo = a.lo -% b.hi, .hi = a.hi -% b.lo };
    return .{ .lo = 0, .hi = u64_all };
}

inline fn ivSub32(a: Interval, b: Interval) Interval {
    if (a.lo >= b.hi) return .{ .lo = a.lo - b.hi, .hi = a.hi - b.lo };
    if (a.hi < b.lo) {
        const lo32: u32 = @as(u32, @truncate(a.lo)) -% @as(u32, @truncate(b.hi));
        const hi32: u32 = @as(u32, @truncate(a.hi)) -% @as(u32, @truncate(b.lo));
        return .{ .lo = lo32, .hi = hi32 };
    }
    return .{ .lo = 0, .hi = u32_mask };
}

inline fn ivMul64(a: Interval, b: Interval) Interval {
    if (a.hi == 0 or b.hi == 0) return .{ .lo = 0, .hi = 0 };
    // Avoid `u128` multiply (no `__multi3` import on wasm64 freestanding).
    if (@as(u32, @clz(a.hi)) + @as(u32, @clz(b.hi)) >= 64) {
        return .{ .lo = a.lo *% b.lo, .hi = a.hi *% b.hi };
    }
    return .{ .lo = 0, .hi = u64_all };
}

inline fn ivMul32(a: Interval, b: Interval) Interval {
    const hi_p: u64 = a.hi * b.hi;
    if (hi_p <= u32_mask) return .{ .lo = a.lo * b.lo, .hi = hi_p };
    return .{ .lo = 0, .hi = u32_mask };
}

inline fn ivAnd(a: Interval, b: Interval, zm: u64) Interval {
    return .{ .lo = 0, .hi = @min(@min(a.hi, b.hi), zm) };
}

inline fn ivOr(a: Interval, b: Interval, zm: u64) Interval {
    return .{ .lo = @max(a.lo, b.lo), .hi = @min(zm, a.hi +| b.hi) };
}

inline fn ivXor(a: Interval, b: Interval, zm: u64) Interval {
    const hi = @min(zm, a.hi +| b.hi);
    const lo: u64 = if (hi >= 1 and (a.hi < b.lo or b.hi < a.lo)) 1 else 0;
    return .{ .lo = lo, .hi = hi };
}

inline fn ivShl64(a: Interval, b: Interval) Interval {
    if (b.lo == b.hi) {
        const sh: u6 = @intCast(b.lo & 63);
        if (a.hi <= (u64_all >> sh)) return .{ .lo = a.lo << sh, .hi = a.hi << sh };
        return .{ .lo = 0, .hi = u64_all };
    }
    if (b.hi < 64) {
        const sh_hi: u6 = @intCast(b.hi);
        if (a.hi <= (u64_all >> sh_hi)) {
            return .{ .lo = a.lo << @intCast(b.lo), .hi = a.hi << sh_hi };
        }
    }
    return .{ .lo = 0, .hi = u64_all };
}

inline fn ivShl32(a: Interval, b: Interval) Interval {
    if (b.lo == b.hi) {
        const sh: u5 = @intCast(b.lo & 31);
        if (a.hi <= (u32_mask >> sh)) return .{ .lo = a.lo << sh, .hi = a.hi << sh };
        return .{ .lo = 0, .hi = u32_mask };
    }
    if (b.hi < 32) {
        const sh_hi: u5 = @intCast(b.hi);
        if (a.hi <= (u32_mask >> sh_hi)) {
            return .{ .lo = a.lo << @intCast(b.lo), .hi = a.hi << sh_hi };
        }
    }
    return .{ .lo = 0, .hi = u32_mask };
}

inline fn ivShrU64(a: Interval, b: Interval) Interval {
    if (b.lo == b.hi) {
        const sh: u6 = @intCast(b.lo & 63);
        return .{ .lo = a.lo >> sh, .hi = a.hi >> sh };
    }
    if (b.hi < 64) return .{ .lo = a.lo >> @intCast(b.hi), .hi = a.hi >> @intCast(b.lo) };
    return .{ .lo = 0, .hi = a.hi };
}

inline fn ivShrU32(a: Interval, b: Interval) Interval {
    if (b.lo == b.hi) {
        const sh: u5 = @intCast(b.lo & 31);
        return .{ .lo = a.lo >> sh, .hi = a.hi >> sh };
    }
    if (b.hi < 32) return .{ .lo = a.lo >> @intCast(b.hi), .hi = a.hi >> @intCast(b.lo) };
    return .{ .lo = 0, .hi = a.hi };
}

inline fn ivShrS64(a: Interval, b: Interval) Interval {
    const smin: u64 = @as(u64, 1) << 63;
    if (a.hi < smin) return ivShrU64(a, b);
    if (a.lo >= smin and b.lo == b.hi) {
        const sh: u6 = @intCast(b.lo & 63);
        const lo_s: i64 = @bitCast(a.lo);
        const hi_s: i64 = @bitCast(a.hi);
        return .{ .lo = @bitCast(lo_s >> sh), .hi = @bitCast(hi_s >> sh) };
    }
    return .{ .lo = 0, .hi = u64_all };
}

inline fn ivShrS32(a: Interval, b: Interval) Interval {
    if (a.hi < 0x8000_0000) return ivShrU32(a, b);
    if (a.lo >= 0x8000_0000 and b.lo == b.hi) {
        const sh: u5 = @intCast(b.lo & 31);
        const lo_s: i32 = @bitCast(@as(u32, @truncate(a.lo)));
        const hi_s: i32 = @bitCast(@as(u32, @truncate(a.hi)));
        return .{ .lo = @as(u32, @bitCast(lo_s >> sh)), .hi = @as(u32, @bitCast(hi_s >> sh)) };
    }
    return .{ .lo = 0, .hi = u32_mask };
}

inline fn ivUdiv(a: Interval, b: Interval) Interval {
    if (b.lo >= 1) return .{ .lo = a.lo / b.hi, .hi = a.hi / b.lo };
    return .{ .lo = 0, .hi = a.hi };
}

inline fn ivSdiv(a: Interval, b: Interval, w32: bool) Interval {
    const smax: u64 = if (w32) 0x7fff_ffff else 0x7fff_ffff_ffff_ffff;
    if (a.hi <= smax and b.lo >= 1 and b.hi <= smax) {
        return .{ .lo = a.lo / b.hi, .hi = a.hi / b.lo };
    }
    return .{ .lo = 0, .hi = if (w32) u32_mask else u64_all };
}

inline fn ivClz32(a: Interval) Interval {
    return .{ .lo = @clz(@as(u32, @truncate(a.hi))), .hi = @clz(@as(u32, @truncate(a.lo))) };
}

inline fn ivClz64(a: Interval) Interval {
    return .{ .lo = @clz(a.hi), .hi = @clz(a.lo) };
}

inline fn ivCtz32(a: Interval, zm_a: u64) Interval {
    const zm32: u32 = @truncate(zm_a);
    const lo: u64 = if (a.lo == a.hi) @ctz(@as(u32, @truncate(a.lo))) else @ctz(zm32);
    const hi: u64 = if (a.lo == 0) 32 else (31 - @as(u64, @clz(@as(u32, @truncate(a.hi)))));
    return .{ .lo = @min(lo, hi), .hi = hi };
}

inline fn ivCtz64(a: Interval, zm_a: u64) Interval {
    const lo: u64 = if (a.lo == a.hi) @ctz(a.lo) else @ctz(zm_a);
    const hi: u64 = if (a.lo == 0) 64 else (63 - @as(u64, @clz(a.hi)));
    return .{ .lo = @min(lo, hi), .hi = hi };
}

inline fn ivSel(a: Interval, b: Interval) Interval {
    return .{ .lo = @min(a.lo, b.lo), .hi = @max(a.hi, b.hi) };
}

inline fn ivWrap32(a: Interval, zm_a: u64) Interval {
    if ((a.lo >> 32) == (a.hi >> 32)) {
        return .{ .lo = @as(u32, @truncate(a.lo)), .hi = @as(u32, @truncate(a.hi)) };
    }
    return .{ .lo = 0, .hi = zm_a & u32_mask };
}

fn ivSext(a: Interval, zm_a: u64, comptime bits: u6) Interval {
    const mask: u64 = (@as(u64, 1) << bits) - 1;
    const sign: u64 = @as(u64, 1) << (bits - 1);
    const hi_ones: u64 = ~mask;
    if ((a.lo >> bits) == (a.hi >> bits)) {
        const lo_low = a.lo & mask;
        const hi_low = a.hi & mask;
        if (hi_low < sign) return .{ .lo = lo_low, .hi = hi_low };
        if (lo_low >= sign) return .{ .lo = lo_low | hi_ones, .hi = hi_low | hi_ones };
        return .{ .lo = 0, .hi = u64_all };
    }
    if ((zm_a & sign) == 0) return .{ .lo = 0, .hi = zm_a & (sign - 1) };
    return .{ .lo = 0, .hi = u64_all };
}

inline fn evalCmpInterval(cc: Cmp, a: Interval, b: Interval, w32: bool) ?u1 {
    return evalCmpIntervalLoHi(cc, a.lo, a.hi, b.lo, b.hi, w32);
}

noinline fn evalCmpIntervalLoHi(cc: Cmp, a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64, w32: bool) ?u1 {
    const a: Interval = .{ .lo = a_lo, .hi = a_hi };
    const b: Interval = .{ .lo = b_lo, .hi = b_hi };
    switch (cc) {
        .eq => {
            if (a.hi < b.lo or b.hi < a.lo) return 0;
            if (a.lo == a.hi and b.lo == b.hi and a.lo == b.lo) return 1;
            return null;
        },
        .ne => {
            if (a.hi < b.lo or b.hi < a.lo) return 1;
            if (a.lo == a.hi and b.lo == b.hi and a.lo == b.lo) return 0;
            return null;
        },
        .lt_u => {
            if (a.hi < b.lo) return 1;
            if (a.lo >= b.hi) return 0;
            return null;
        },
        .ge_u => {
            if (a.lo >= b.hi) return 1;
            if (a.hi < b.lo) return 0;
            return null;
        },
        .gt_u => {
            if (a.lo > b.hi) return 1;
            if (a.hi <= b.lo) return 0;
            return null;
        },
        .le_u => {
            if (a.hi <= b.lo) return 1;
            if (a.lo > b.hi) return 0;
            return null;
        },
        .lt_s, .ge_s, .gt_s, .le_s => {
            const smax: u64 = if (w32) 0x7fff_ffff else 0x7fff_ffff_ffff_ffff;
            const smin: u64 = smax + 1;
            const s_lo_min: i64 = if (w32) std.math.minInt(i32) else std.math.minInt(i64);
            const s_hi_max: i64 = if (w32) std.math.maxInt(i32) else std.math.maxInt(i64);
            const a_same = a.hi <= smax or a.lo >= smin;
            const b_same = b.hi <= smax or b.lo >= smin;
            const sa_lo: i64 = if (a_same) (if (w32) @as(i64, @as(i32, @bitCast(@as(u32, @truncate(a.lo))))) else @bitCast(a.lo)) else s_lo_min;
            const sa_hi: i64 = if (a_same) (if (w32) @as(i64, @as(i32, @bitCast(@as(u32, @truncate(a.hi))))) else @bitCast(a.hi)) else s_hi_max;
            const sb_lo: i64 = if (b_same) (if (w32) @as(i64, @as(i32, @bitCast(@as(u32, @truncate(b.lo))))) else @bitCast(b.lo)) else s_lo_min;
            const sb_hi: i64 = if (b_same) (if (w32) @as(i64, @as(i32, @bitCast(@as(u32, @truncate(b.hi))))) else @bitCast(b.hi)) else s_hi_max;
            return switch (cc) {
                .lt_s => if (sa_hi < sb_lo) 1 else if (sa_lo >= sb_hi) 0 else null,
                .ge_s => if (sa_lo >= sb_hi) 1 else if (sa_hi < sb_lo) 0 else null,
                .gt_s => if (sa_lo > sb_hi) 1 else if (sa_hi <= sb_lo) 0 else null,
                .le_s => if (sa_hi <= sb_lo) 1 else if (sa_lo > sb_hi) 0 else null,
                else => unreachable,
            };
        },
    }
}

fn refineVal(ivs: *IvTable, buf: *const IrBuf, v: Val, bound: Interval, w32: bool) void {
    if (v == no_val or buf.constVal(v) != null) return;
    const lim: u64 = if (w32) u32_mask else u64_all;
    const bnd: Interval = .{ .lo = @min(bound.lo, lim), .hi = @min(bound.hi, lim) };
    if (bnd.lo > bnd.hi) return;
    ivs.refine(buf, v, bnd);
    const cur = ivs.get(buf, v);
    const inst = buf.insts[v];
    switch (inst.op) {
        .zext32 => {
            if (cur.hi <= u32_mask) ivs.refine(buf, inst.a, cur);
        },
        .wrap32 => {
            if (ivs.get(buf, inst.a).hi <= u32_mask) ivs.refine(buf, inst.a, cur);
        },
        .sub64 => {
            if (buf.constVal(inst.b)) |k| {
                if (cur.hi <= u64_all - k) {
                    ivs.refine(buf, inst.a, .{ .lo = cur.lo + k, .hi = cur.hi + k });
                }
            }
        },
        .add64 => {
            if (buf.constVal(inst.b)) |k| {
                if (cur.lo >= k) {
                    ivs.refine(buf, inst.a, .{ .lo = cur.lo - k, .hi = cur.hi - k });
                } else {
                    const neg_k = 0 -% k;
                    if (cur.hi <= u64_all - neg_k) {
                        ivs.refine(buf, inst.a, .{ .lo = cur.lo + neg_k, .hi = cur.hi + neg_k });
                    }
                }
            }
        },
        .sub32 => {
            if (buf.constVal(inst.b)) |kv| {
                const k: u64 = @as(u32, @truncate(kv));
                if (cur.hi <= u32_mask - k) {
                    const nb: Interval = .{ .lo = cur.lo + k, .hi = cur.hi + k };
                    ivs.refine(buf, inst.a, nb);
                    const sa = buf.insts[inst.a];
                    if (sa.op == .wrap32 and ivs.get(buf, sa.a).hi <= u32_mask) ivs.refine(buf, sa.a, nb);
                }
            }
        },
        .add32 => {
            if (buf.constVal(inst.b)) |kv| {
                const k: u64 = @as(u32, @truncate(kv));
                if (cur.lo >= k) {
                    const nb: Interval = .{ .lo = cur.lo - k, .hi = cur.hi - k };
                    ivs.refine(buf, inst.a, nb);
                    const sa = buf.insts[inst.a];
                    if (sa.op == .wrap32 and ivs.get(buf, sa.a).hi <= u32_mask) ivs.refine(buf, sa.a, nb);
                } else {
                    const neg_k: u64 = @as(u32, 0) -% @as(u32, @truncate(kv));
                    if (cur.hi <= u32_mask - neg_k) {
                        const nb: Interval = .{ .lo = cur.lo + neg_k, .hi = cur.hi + neg_k };
                        ivs.refine(buf, inst.a, nb);
                        const sa = buf.insts[inst.a];
                        if (sa.op == .wrap32 and ivs.get(buf, sa.a).hi <= u32_mask) ivs.refine(buf, sa.a, nb);
                    }
                }
            }
        },
        else => {},
    }
}

fn refineCmpFalse(ivs: *IvTable, buf: *const IrBuf, cc: Cmp, a: Val, b: Val, w32: bool) void {
    const lim: u64 = if (w32) u32_mask else u64_all;
    const smax: u64 = if (w32) 0x7fff_ffff else 0x7fff_ffff_ffff_ffff;
    const smin: u64 = smax + 1;
    const ia = if (w32) ivs.get32(buf, a) else ivs.get(buf, a);
    const ib = if (w32) ivs.get32(buf, b) else ivs.get(buf, b);
    const inv = cc.invert();
    switch (inv) {
        .eq => {
            refineVal(ivs, buf, a, ib, w32);
            refineVal(ivs, buf, b, ia, w32);
        },
        .ne => {
            if (ib.lo == ib.hi) {
                if (ib.lo == ia.lo and ia.lo < lim) refineVal(ivs, buf, a, .{ .lo = ia.lo + 1, .hi = lim }, w32);
                if (ib.lo == ia.hi and ia.hi > 0) refineVal(ivs, buf, a, .{ .lo = 0, .hi = ia.hi - 1 }, w32);
            }
        },
        .lt_u => {
            if (ib.hi > 0) refineVal(ivs, buf, a, .{ .lo = 0, .hi = ib.hi - 1 }, w32);
            if (ia.lo < lim) refineVal(ivs, buf, b, .{ .lo = ia.lo + 1, .hi = lim }, w32);
        },
        .le_u => {
            refineVal(ivs, buf, a, .{ .lo = 0, .hi = ib.hi }, w32);
            refineVal(ivs, buf, b, .{ .lo = ia.lo, .hi = lim }, w32);
        },
        .gt_u => {
            if (ib.lo < lim) refineVal(ivs, buf, a, .{ .lo = ib.lo + 1, .hi = lim }, w32);
            if (ia.hi > 0) refineVal(ivs, buf, b, .{ .lo = 0, .hi = ia.hi - 1 }, w32);
        },
        .ge_u => {
            refineVal(ivs, buf, a, .{ .lo = ib.lo, .hi = lim }, w32);
            refineVal(ivs, buf, b, .{ .lo = 0, .hi = ia.hi }, w32);
        },
        .ge_s => {
            if (ib.lo == ib.hi and ib.lo <= smax) {
                refineVal(ivs, buf, a, .{ .lo = ib.lo, .hi = smax }, w32);
            }
        },
        .gt_s => {
            if (ib.lo == ib.hi and ib.lo < smax) {
                refineVal(ivs, buf, a, .{ .lo = ib.lo + 1, .hi = smax }, w32);
            }
        },
        .le_s => {
            if (ib.lo == ib.hi) {
                if (ib.lo <= smax and ia.hi <= smax) {
                    refineVal(ivs, buf, a, .{ .lo = 0, .hi = ib.lo }, w32);
                } else if (ib.lo >= smin) {
                    refineVal(ivs, buf, a, .{ .lo = smin, .hi = ib.lo }, w32);
                }
            }
        },
        .lt_s => {
            if (ib.lo == ib.hi) {
                if (ib.lo == 0) {
                    refineVal(ivs, buf, a, .{ .lo = smin, .hi = lim }, w32);
                } else if (ib.lo <= smax and ia.hi <= smax) {
                    refineVal(ivs, buf, a, .{ .lo = 0, .hi = ib.lo - 1 }, w32);
                } else if (ib.lo > smin) {
                    refineVal(ivs, buf, a, .{ .lo = smin, .hi = ib.lo - 1 }, w32);
                }
            }
        },
    }
}

/// On fallthrough of `side_exit(cond)`, `cond == 0` is guaranteed for every
/// subsequent instruction in this straight-line `IrBuf`.
noinline fn refineSideExitFalse(ivs: *IvTable, buf: *const IrBuf, cond: Val, depth: u8) void {
    if (depth == 0 or cond == no_val) return;
    const inst = buf.insts[cond];
    if (inst.fl.dead or inst.op == .nop) return;
    switch (inst.op) {
        .cmp32 => refineCmpFalse(ivs, buf, @enumFromInt(inst.aux), inst.a, inst.b, true),
        .cmp64 => refineCmpFalse(ivs, buf, @enumFromInt(inst.aux), inst.a, inst.b, false),
        .eqz32 => refineVal(ivs, buf, inst.a, .{ .lo = 1, .hi = u32_mask }, true),
        .eqz64 => refineVal(ivs, buf, inst.a, .{ .lo = 1, .hi = u64_all }, false),
        .or32 => {
            refineSideExitFalse(ivs, buf, inst.a, depth - 1);
            refineSideExitFalse(ivs, buf, inst.b, depth - 1);
        },
        else => refineVal(ivs, buf, cond, .{ .lo = 0, .hi = 0 }, true),
    }
}

/// Rewrite `flags_sub(x, x)` (whose result is always 0 and NZCV is always
/// `0x6000_0000`) to `flags_sub(k, k)` using any dominating constant so
/// `lower.zig` emits a single `i64.const 0x6000_0000` instead of dynamic NZCV
/// bit-twiddles (and drops the spurious uses of `x`).
fn tryFoldFlagsSubSelf(buf: *IrBuf, i: usize, any_k32: Val, any_k64: Val, update_uses: bool) bool {
    const inst = &buf.insts[i];
    if (inst.op != .flags_sub or inst.a != inst.b or buf.constVal(inst.a) != null) return false;
    if (any_k32 != no_val and buf.insts[any_k32].op == .k32) {
        inst.fl.w32 = true;
        inst.a = any_k32;
        inst.b = any_k32;
        if (update_uses) buf.uses[any_k32] +|= 2;
        return true;
    }
    if (any_k64 != no_val and buf.insts[any_k64].op == .k64) {
        inst.fl.w32 = false;
        inst.a = any_k64;
        inst.b = any_k64;
        if (update_uses) buf.uses[any_k64] +|= 2;
        return true;
    }
    return false;
}

const FwdState = struct {
    buf: *IrBuf,
    ivs: IvTable,
    zero32: Val = no_val,
    zero64: Val = no_val,
    any_k32: Val = no_val,
    any_k64: Val = no_val,
};

noinline fn fwdPreLowerTestCond(st: *FwdState, i: usize) bool {
    const buf = st.buf;
    const alias = &buf.loc;
    const inst = &buf.insts[i];
    if (evalFlags(buf, inst.a)) |nzcv| {
        const bit: u32 = (inst.aux16 >> @intCast((nzcv >> 28) & 15)) & 1;
        setK32(buf, i, bit);
        if (bit == 0) st.zero32 = @intCast(i);
        return true;
    }
    // Unwrap `flags_ccmp` when its outer condition is statically known.
    var ccmp_const_folded = false;
    while (buf.insts[inst.a].op == .flags_ccmp) {
        const cf = buf.insts[inst.a];
        if (buf.constVal(cf.a)) |kc| {
            if (@as(u32, @truncate(kc)) != 0) {
                inst.a = cf.b;
                buf.uses[inst.a] +|= 1;
                continue;
            }
            const bit: u32 = (inst.aux16 >> @intCast(cf.aux)) & 1;
            setK32(buf, i, bit);
            if (bit == 0) st.zero32 = @intCast(i);
            ccmp_const_folded = true;
        }
        break;
    }
    if (ccmp_const_folded) return true;
    // Multi-step `CMP + CCMP* + B.cond / CSEL` branchless boolean chain folding:
    // fold dead `flags_ccmp(outer, inner_f, def)` consumed by `test_cond(..., mask)`
    // into pure `and32(outer, inner_cond)` (def_bit == 0) or
    // `or32(!outer, inner_cond)` (def_bit == 1, inverting `outer` in place via
    // De Morgan when single-use), eliminating all intermediate `flags_ccmp`!
    {
        const fi_cc = inst.a;
        const cf = buf.insts[fi_cc];
        if (cf.op == .flags_ccmp and buf.uses[fi_cc] == 1 and buf.uses[cf.b] == 1 and buf.zmask[cf.a] <= 1) {
            const outer = cf.a;
            const inner_fi = cf.b;
            const def_bit: u1 = @truncate((inst.aux16 >> @intCast(cf.aux)) & 1);
            const can_inv_outer = def_bit == 1 and canInvertBoolInPlace(buf, outer, 8);
            const aux_slot: ?Val = if (def_bit == 0 or can_inv_outer) fi_cc else null;
            switch (lowerInnerFlagsCond(buf, inner_fi, aux_slot, inst.aux16, &st.zero32, &st.zero64)) {
                .none => {},
                .konst => |ik| {
                    buf.insts[fi_cc].op = .nop;
                    buf.insts[fi_cc].fl = .{};
                    buf.insts[inner_fi].op = .nop;
                    buf.insts[inner_fi].fl = .{};
                    if (def_bit == 0) {
                        if (ik == 0) {
                            setK32(buf, i, 0);
                            st.zero32 = @intCast(i);
                        } else {
                            alias[i] = outer;
                            inst.op = .nop;
                            buf.zmask[i] = 1;
                        }
                    } else {
                        if (ik == 1) {
                            setK32(buf, i, 1);
                        } else if (can_inv_outer) {
                            const inv_o = invertBoolInPlace(buf, outer);
                            alias[i] = inv_o;
                            inst.op = .nop;
                            buf.zmask[i] = 1;
                        } else {
                            inst.op = .eqz32;
                            inst.aux = 0;
                            inst.aux16 = 0;
                            inst.a = outer;
                            inst.b = no_val;
                            buf.zmask[i] = 1;
                        }
                    }
                    return true;
                },
                .val => |inner_v| {
                    // `outer` and `inner_v` transfer 1-for-1 from the retired
                    // `fi_cc` (`flags_ccmp`) to `i`, preserving exact single-use
                    // counts so downstream steps can De Morgan-invert in place.
                    if (def_bit == 0) {
                        if (inner_v != fi_cc) {
                            buf.insts[fi_cc].op = .nop;
                            buf.insts[fi_cc].fl = .{};
                        }
                        inst.op = .and32;
                        inst.aux = 0;
                        inst.aux16 = 0;
                        inst.a = outer;
                        inst.b = inner_v;
                        buf.zmask[i] = 1;
                    } else if (can_inv_outer) {
                        if (inner_v != fi_cc) {
                            buf.insts[fi_cc].op = .nop;
                            buf.insts[fi_cc].fl = .{};
                        }
                        const inv_o = invertBoolInPlace(buf, outer);
                        inst.op = .or32;
                        inst.aux = 0;
                        inst.aux16 = 0;
                        inst.a = inv_o;
                        inst.b = inner_v;
                        buf.zmask[i] = 1;
                    } else {
                        buf.insts[fi_cc] = .{ .op = .eqz32, .ty = .i32, .a = outer };
                        buf.zmask[fi_cc] = 1;
                        inst.op = .or32;
                        inst.aux = 0;
                        inst.aux16 = 0;
                        inst.a = fi_cc;
                        inst.b = inner_v;
                        buf.zmask[i] = 1;
                    }
                    return true;
                },
            }
        }
    }
    const fi = inst.a;
    const f = buf.insts[fi];
    if (condOf(inst.aux16)) |cc| {
        const sign_bit: u64 = if (f.fl.w32) 0x8000_0000 else (@as(u64, 1) << 63);
        switch (f.op) {
            .flags_sub => {
                const fb_k = buf.constVal(f.b);
                const fb_zero = if (f.fl.w32) (fb_k != null and @as(u32, @truncate(fb_k.?)) == 0) else (fb_k != null and fb_k.? == 0);
                const no_ovf = (buf.zmask[f.a] & sign_bit) == 0 and (buf.zmask[f.b] & sign_bit) == 0;
                if (fb_zero and (cc == 2 or cc == 3 or cc == 6 or cc == 7)) {
                    const bit: u32 = @intFromBool(cc == 2 or cc == 7);
                    setK32(buf, i, bit);
                    if (bit == 0) st.zero32 = @intCast(i);
                    return true;
                }
                if (no_ovf and (cc == 6 or cc == 7)) {
                    const bit: u32 = @intFromBool(cc == 7);
                    setK32(buf, i, bit);
                    if (bit == 0) st.zero32 = @intCast(i);
                    return true;
                }
                const mapped: ?Cmp = switch (cc) {
                    0 => .eq,
                    1 => .ne,
                    2 => .ge_u,
                    3 => .lt_u,
                    4 => if (fb_zero or no_ovf) .lt_s else null,
                    5 => if (fb_zero or no_ovf) .ge_s else null,
                    8 => .gt_u,
                    9 => .le_u,
                    10 => .ge_s,
                    11 => .lt_s,
                    12 => .gt_s,
                    13 => .le_s,
                    else => null,
                };
                if (mapped) |mcc| {
                    inst.op = if (f.fl.w32) .cmp32 else .cmp64;
                    inst.aux = @intFromEnum(mcc);
                    inst.aux16 = 0;
                    inst.a = f.a;
                    inst.b = f.b;
                    buf.uses[inst.a] +|= 1;
                    buf.uses[inst.b] +|= 1;
                }
            },
            .flags_logic => {
                if (cc == 2 or cc == 6 or cc == 8) {
                    setK32(buf, i, 0);
                    st.zero32 = @intCast(i);
                    return true;
                }
                if (cc == 3 or cc == 7 or cc == 9) {
                    setK32(buf, i, 1);
                    return true;
                }
                const non_neg = (buf.zmask[f.a] & sign_bit) == 0;
                if (non_neg) {
                    if (cc == 4 or cc == 11) {
                        setK32(buf, i, 0);
                        st.zero32 = @intCast(i);
                        return true;
                    }
                    if (cc == 5 or cc == 10) {
                        setK32(buf, i, 1);
                        return true;
                    }
                }
                if (cc == 0 or (non_neg and cc == 13)) {
                    inst.op = if (f.fl.w32) .eqz32 else .eqz64;
                    inst.aux = 0;
                    inst.aux16 = 0;
                    inst.a = f.a;
                    inst.b = no_val;
                    buf.uses[inst.a] +|= 1;
                } else if ((cc == 1 or (non_neg and cc == 12)) and f.fl.w32 and (buf.zmask[f.a] & ~@as(u64, 1)) == 0) {
                    alias[i] = f.a;
                    inst.op = .nop;
                    buf.zmask[i] = 1;
                    return true;
                } else {
                    const mapped: ?Cmp = switch (cc) {
                        1 => .ne,
                        4, 11 => .lt_s,
                        5, 10 => .ge_s,
                        12 => if (non_neg) .ne else .gt_s,
                        13 => .le_s,
                        else => null,
                    };
                    if (mapped) |mcc| {
                        if (getOrReuseZero(buf, fi, f.fl.w32, &st.zero32, &st.zero64)) |zv| {
                            inst.op = if (f.fl.w32) .cmp32 else .cmp64;
                            inst.aux = @intFromEnum(mcc);
                            inst.aux16 = 0;
                            inst.a = f.a;
                            inst.b = zv;
                            buf.uses[inst.a] +|= 1;
                        }
                    }
                }
            },
            .flags_add => {
                const fb_k = buf.constVal(f.b);
                const fb_zero = if (f.fl.w32) (fb_k != null and @as(u32, @truncate(fb_k.?)) == 0) else (fb_k != null and fb_k.? == 0);
                if (fb_zero) {
                    if (cc == 2 or cc == 6 or cc == 8) {
                        setK32(buf, i, 0);
                        st.zero32 = @intCast(i);
                        return true;
                    }
                    if (cc == 3 or cc == 7 or cc == 9) {
                        setK32(buf, i, 1);
                        return true;
                    }
                    if (cc == 0) {
                        inst.op = if (f.fl.w32) .eqz32 else .eqz64;
                        inst.aux = 0;
                        inst.aux16 = 0;
                        inst.a = f.a;
                        inst.b = no_val;
                        buf.uses[inst.a] +|= 1;
                    } else {
                        const mapped: ?Cmp = switch (cc) {
                            1 => .ne,
                            4, 11 => .lt_s,
                            5, 10 => .ge_s,
                            12 => .gt_s,
                            13 => .le_s,
                            else => null,
                        };
                        if (mapped) |mcc| {
                            inst.op = if (f.fl.w32) .cmp32 else .cmp64;
                            inst.aux = @intFromEnum(mcc);
                            inst.aux16 = 0;
                            inst.a = f.a;
                            inst.b = f.b;
                            buf.uses[inst.a] +|= 1;
                            buf.uses[inst.b] +|= 1;
                        }
                    }
                } else if (fb_k) |kv| {
                    // Non-zero constant `CMN a, #k` / `ADDS dst, a, #k`:
                    // lower EQ/NE/CS/CC/VS/VC/HI/LS/GE/LT/GT/LE directly to 1 Wasm compare!
                    const is_min_s = if (f.fl.w32) (@as(u32, @truncate(kv)) == 0x8000_0000) else (kv == (@as(u64, 1) << 63));
                    if (is_min_s and (cc == 10 or cc == 11 or cc == 12 or cc == 13)) {
                        const bit: u32 = @intFromBool(cc == 11 or cc == 13);
                        setK32(buf, i, bit);
                        if (bit == 0) st.zero32 = @intCast(i);
                        return true;
                    }
                    if (buf.uses[fi] == 1 and (f.fl.w32 or buf.n_imm < ir_mod.max_imm)) {
                        if (cc == 6 or cc == 7) {
                            const pos_v = cc == 6;
                            if (f.fl.w32) {
                                const ks: i32 = @bitCast(@as(u32, @truncate(kv)));
                                const bound: i32 = if (ks > 0) (std.math.maxInt(i32) - ks) else (std.math.minInt(i32) - ks);
                                const mcc: Cmp = if (ks > 0) (if (pos_v) .gt_s else .le_s) else (if (pos_v) .lt_s else .ge_s);
                                setK32(buf, fi, @bitCast(bound));
                                inst.op = .cmp32;
                                inst.aux = @intFromEnum(mcc);
                                inst.aux16 = 0;
                                inst.a = f.a;
                                inst.b = fi;
                                buf.uses[inst.a] +|= 1;
                            } else {
                                const ks: i64 = @bitCast(kv);
                                const bound: i64 = if (ks > 0) (std.math.maxInt(i64) - ks) else (std.math.minInt(i64) - ks);
                                const mcc: Cmp = if (ks > 0) (if (pos_v) .gt_s else .le_s) else (if (pos_v) .lt_s else .ge_s);
                                setK64(buf, fi, @bitCast(bound));
                                inst.op = .cmp64;
                                inst.aux = @intFromEnum(mcc);
                                inst.aux16 = 0;
                                inst.a = f.a;
                                inst.b = fi;
                                buf.uses[inst.a] +|= 1;
                            }
                        } else {
                            const mapped: ?Cmp = switch (cc) {
                                0 => .eq,
                                1 => .ne,
                                2 => .ge_u,
                                3 => .lt_u,
                                8 => .gt_u,
                                9 => .le_u,
                                10 => .ge_s,
                                11 => .lt_s,
                                12 => .gt_s,
                                13 => .le_s,
                                else => null,
                            };
                            if (mapped) |mcc| {
                                if (f.fl.w32) {
                                    setK32(buf, fi, 0 -% @as(u32, @truncate(kv)));
                                    inst.op = .cmp32;
                                } else {
                                    setK64(buf, fi, 0 -% kv);
                                    inst.op = .cmp64;
                                }
                                inst.aux = @intFromEnum(mcc);
                                inst.aux16 = 0;
                                inst.a = f.a;
                                inst.b = fi;
                                buf.uses[inst.a] +|= 1;
                            }
                        }
                    }
                }
            },
            else => {},
        }
    }
    return false;
}

noinline fn fwdExtWrap(st: *FwdState, i: usize, ka: ?u64) void {
    const buf = st.buf;
    const alias = &buf.loc;
    const inst = &buf.insts[i];
    switch (inst.op) {
        .wrap32 => {
            if (ka) |v| {
                const kv: u32 = @truncate(v);
                setK32(buf, i, kv);
                st.any_k32 = @intCast(i);
                if (kv == 0) st.zero32 = @intCast(i);
            } else {
                const src = buf.insts[inst.a];
                if (src.op == .zext32 or src.op == .sext32) {
                    alias[i] = src.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[src.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                    return;
                }
                // wrap32(and64(x, m)) when m has all low 32 bits set -> wrap32(x)
                // wrap32(or64/xor64/add64/sub64(x, k)) when low 32 bits of k are 0 -> wrap32(x)
                // wrap32(sext32_64(x)) -> wrap32(x)
                const orig_a = inst.a;
                if (src.op == .and64) {
                    if (buf.constVal(src.b)) |m| {
                        if ((m & u32_mask) == u32_mask) {
                            inst.a = src.a;
                            buf.uses[inst.a] +|= 1;
                        }
                    }
                } else if (src.op == .or64 or src.op == .xor64 or src.op == .add64 or src.op == .sub64) {
                    if (buf.constVal(src.b)) |k| {
                        if ((k & u32_mask) == 0) {
                            inst.a = src.a;
                            buf.uses[inst.a] +|= 1;
                        }
                    }
                } else if (src.op == .sext32_64) {
                    inst.a = src.a;
                    buf.uses[inst.a] +|= 1;
                }
                const s2 = buf.insts[inst.a];
                if (s2.op == .zext32 or s2.op == .sext32) {
                    alias[i] = s2.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[s2.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[s2.a];
                    return;
                }
                // Narrow wrap32(bin64(ext32(x), ext32(y) or k64)) -> bin32!
                if (s2.op == .add64 or s2.op == .sub64 or s2.op == .mul64 or s2.op == .and64 or s2.op == .or64 or s2.op == .xor64) {
                    const narrow_op: Op = switch (s2.op) {
                        .add64 => .add32,
                        .sub64 => .sub32,
                        .mul64 => .mul32,
                        .and64 => .and32,
                        .or64 => .or32,
                        .xor64 => .xor32,
                        else => unreachable,
                    };
                    const sa = buf.insts[s2.a];
                    const sb = buf.insts[s2.b];
                    if ((sa.op == .zext32 or sa.op == .sext32) and (sb.op == .zext32 or sb.op == .sext32)) {
                        inst.op = narrow_op;
                        inst.a = sa.a;
                        inst.b = sb.a;
                        buf.uses[inst.a] +|= 1;
                        buf.uses[inst.b] +|= 1;
                        const zm_n = switch (narrow_op) {
                            .add32 => addZmask32(buf.zmask[inst.a], buf.zmask[inst.b]),
                            .sub32 => subZmask32(buf.zmask[inst.a], buf.zmask[inst.b]),
                            .mul32 => mulZmask32(buf.zmask[inst.a], buf.zmask[inst.b]),
                            .and32 => (buf.zmask[inst.a] & buf.zmask[inst.b]) & u32_mask,
                            .or32, .xor32 => (buf.zmask[inst.a] | buf.zmask[inst.b]) & u32_mask,
                            else => u32_mask,
                        };
                        buf.zmask[i] = zm_n;
                        const iva = st.ivs.get32(buf, inst.a);
                        const ivb = st.ivs.get32(buf, inst.b);
                        const iv_n = switch (narrow_op) {
                            .add32 => ivAdd32(iva, ivb),
                            .sub32 => ivSub32(iva, ivb),
                            .mul32 => ivMul32(iva, ivb),
                            .and32 => ivAnd(iva, ivb, zm_n),
                            .or32 => ivOr(iva, ivb, zm_n),
                            .xor32 => ivXor(iva, ivb, zm_n),
                            else => unreachable,
                        };
                        _ = st.ivs.set(buf, i, iv_n, true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                        return;
                    }
                    if (inst.a == orig_a and (sa.op == .zext32 or sa.op == .sext32) and buf.uses[inst.a] == 1 and canMutateConst(buf, s2.b)) {
                        if (buf.constVal(s2.b)) |kv| {
                            buf.insts[inst.a].op = .nop;
                            setK32(buf, s2.b, @truncate(kv));
                            inst.op = narrow_op;
                            inst.a = sa.a;
                            inst.b = s2.b;
                            buf.uses[inst.a] +|= 1;
                            const zm_n = switch (narrow_op) {
                                .add32 => addZmask32(buf.zmask[inst.a], buf.zmask[inst.b]),
                                .sub32 => subZmask32(buf.zmask[inst.a], buf.zmask[inst.b]),
                                .mul32 => mulZmask32(buf.zmask[inst.a], buf.zmask[inst.b]),
                                .and32 => (buf.zmask[inst.a] & buf.zmask[inst.b]) & u32_mask,
                                .or32, .xor32 => (buf.zmask[inst.a] | buf.zmask[inst.b]) & u32_mask,
                                else => u32_mask,
                            };
                            buf.zmask[i] = zm_n;
                            const iva = st.ivs.get32(buf, inst.a);
                            const ivb = st.ivs.get32(buf, inst.b);
                            const iv_n = switch (narrow_op) {
                                .add32 => ivAdd32(iva, ivb),
                                .sub32 => ivSub32(iva, ivb),
                                .mul32 => ivMul32(iva, ivb),
                                .and32 => ivAnd(iva, ivb, zm_n),
                                .or32 => ivOr(iva, ivb, zm_n),
                                .xor32 => ivXor(iva, ivb, zm_n),
                                else => unreachable,
                            };
                            _ = st.ivs.set(buf, i, iv_n, true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                            return;
                        }
                    }
                } else if (s2.op == .sel64) {
                    const sa = buf.insts[s2.a];
                    const sb = buf.insts[s2.b];
                    if ((sa.op == .zext32 or sa.op == .sext32) and (sb.op == .zext32 or sb.op == .sext32)) {
                        inst.op = .sel32;
                        inst.a = sa.a;
                        inst.b = sb.a;
                        inst.c = s2.c;
                        buf.uses[inst.a] +|= 1;
                        buf.uses[inst.b] +|= 1;
                        buf.uses[inst.c] +|= 1;
                        buf.zmask[i] = (buf.zmask[inst.a] | buf.zmask[inst.b]) & u32_mask;
                        _ = st.ivs.set(buf, i, ivSel(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                        return;
                    }
                } else if (inst.a == orig_a and (s2.op == .shl64 or s2.op == .shr_u64 or s2.op == .shr_s64) and buf.uses[inst.a] == 1 and canMutateConst(buf, s2.b)) {
                    const sa = buf.insts[s2.a];
                    const ok_ext = switch (s2.op) {
                        .shl64 => sa.op == .zext32 or sa.op == .sext32,
                        .shr_u64 => sa.op == .zext32,
                        .shr_s64 => sa.op == .sext32,
                        else => false,
                    };
                    if (ok_ext) {
                        if (buf.constVal(s2.b)) |kv| if ((kv & 63) < 32) {
                            const sh: u5 = @intCast(kv & 31);
                            buf.insts[inst.a].op = .nop;
                            setK32(buf, s2.b, sh);
                            inst.op = switch (s2.op) {
                                .shl64 => .shl32,
                                .shr_u64 => .shr_u32,
                                .shr_s64 => .shr_s32,
                                else => unreachable,
                            };
                            inst.a = sa.a;
                            inst.b = s2.b;
                            buf.uses[inst.a] +|= 1;
                            buf.zmask[i] = switch (inst.op) {
                                .shl32 => (@as(u32, @truncate(buf.zmask[inst.a])) << sh),
                                .shr_u32 => (@as(u32, @truncate(buf.zmask[inst.a])) >> sh),
                                else => u32_mask,
                            };
                            const iva = st.ivs.get32(buf, inst.a);
                            const ivb = st.ivs.get32(buf, inst.b);
                            const iv_s = switch (inst.op) {
                                .shl32 => ivShl32(iva, ivb),
                                .shr_u32 => ivShrU32(iva, ivb),
                                else => ivShrS32(iva, ivb),
                            };
                            _ = st.ivs.set(buf, i, iv_s, true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                            return;
                        };
                    }
                }
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                _ = st.ivs.set(buf, i, ivWrap32(st.ivs.get(buf, inst.a), buf.zmask[inst.a]), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            }
        },
        .zext32 => {
            if (ka) |v| {
                const kv = v & u32_mask;
                setK64(buf, i, kv);
                st.any_k64 = @intCast(i);
                if (kv == 0) st.zero64 = @intCast(i);
            } else {
                const src = buf.insts[inst.a];
                // zext32(wrap32(x)) -> x when x is already zero-extended <= 32 bits!
                if (src.op == .wrap32 and (buf.zmask[src.a] <= u32_mask or st.ivs.get(buf, src.a).hi <= u32_mask)) {
                    alias[i] = src.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[src.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                    return;
                }
                // zext32(sel32(wrap32(a), wrap32(b), c)) -> sel64(a, b, c) when a, b <= u32_mask!
                if (src.op == .sel32) {
                    const sa = buf.insts[src.a];
                    const sb = buf.insts[src.b];
                    if (sa.op == .wrap32 and sb.op == .wrap32 and buf.zmask[sa.a] <= u32_mask and buf.zmask[sb.a] <= u32_mask) {
                        inst.op = .sel64;
                        inst.a = sa.a;
                        inst.b = sb.a;
                        inst.c = src.c;
                        buf.uses[inst.a] +|= 1;
                        buf.uses[inst.b] +|= 1;
                        buf.uses[inst.c] +|= 1;
                        buf.zmask[i] = buf.zmask[inst.a] | buf.zmask[inst.b];
                        _ = st.ivs.set(buf, i, ivSel(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                        return;
                    }
                }
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                _ = st.ivs.set(buf, i, st.ivs.get32(buf, inst.a), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            }
        },
        .sext32 => {
            if (ka) |v| {
                const s: i32 = @bitCast(@as(u32, @truncate(v)));
                const kv: u64 = @bitCast(@as(i64, s));
                setK64(buf, i, kv);
                st.any_k64 = @intCast(i);
                if (kv == 0) st.zero64 = @intCast(i);
            } else {
                const src = buf.insts[inst.a];
                const ia = st.ivs.get32(buf, inst.a);
                if (src.op == .wrap32) {
                    if (buf.zmask[src.a] <= 0x7fff_ffff or st.ivs.get(buf, src.a).hi <= 0x7fff_ffff or memLoadSignedBits(buf.insts[src.a]) <= 32) {
                        alias[i] = src.a;
                        inst.op = .nop;
                        buf.zmask[i] = buf.zmask[src.a];
                        st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                        return;
                    }
                    if (ia.hi <= 0x7fff_ffff or (buf.zmask[inst.a] & 0x8000_0000) == 0) {
                        inst.op = .zext32;
                        buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                        _ = st.ivs.set(buf, i, ia, true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                        return;
                    }
                    inst.op = .sext32_64;
                    inst.a = src.a;
                    buf.uses[inst.a] +|= 1;
                    buf.zmask[i] = u64_all;
                    _ = st.ivs.set(buf, i, ivSext(st.ivs.get(buf, inst.a), buf.zmask[inst.a], 32), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                    return;
                }
                if (ia.hi <= 0x7fff_ffff or (buf.zmask[inst.a] & 0x8000_0000) == 0) {
                    inst.op = .zext32;
                    buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                    _ = st.ivs.set(buf, i, ia, true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                } else {
                    buf.zmask[i] = u64_all;
                    _ = st.ivs.set(buf, i, ivSext(ia, buf.zmask[inst.a], 32), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                }
            }
        },
        .sext8_64 => {
            if (ka) |v| {
                const s: i8 = @bitCast(@as(u8, @truncate(v)));
                const kv: u64 = @bitCast(@as(i64, s));
                setK64(buf, i, kv);
                st.any_k64 = @intCast(i);
                if (kv == 0) st.zero64 = @intCast(i);
            } else if ((buf.zmask[inst.a] & ~@as(u64, 0x7f)) == 0 or st.ivs.get(buf, inst.a).hi <= 0x7f) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            } else {
                const src = buf.insts[inst.a];
                if (src.op == .and64) {
                    if (buf.constVal(src.b)) |m| if ((m & 0xff) == 0xff) {
                        inst.a = src.a;
                        if ((buf.zmask[inst.a] & ~@as(u64, 0x7f)) == 0 or st.ivs.get(buf, inst.a).hi <= 0x7f) {
                            alias[i] = inst.a;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[inst.a];
                            st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                            return;
                        }
                    };
                } else if (src.op == .sext8_64 or memLoadSignedBits(src) <= 8) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
                buf.zmask[i] = if (buf.zmask[inst.a] & 0x80 == 0) buf.zmask[inst.a] & 0xff else u64_all;
                _ = st.ivs.set(buf, i, ivSext(st.ivs.get(buf, inst.a), buf.zmask[inst.a], 8), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            }
        },
        .sext16_64 => {
            if (ka) |v| {
                const s: i16 = @bitCast(@as(u16, @truncate(v)));
                const kv: u64 = @bitCast(@as(i64, s));
                setK64(buf, i, kv);
                st.any_k64 = @intCast(i);
                if (kv == 0) st.zero64 = @intCast(i);
            } else if ((buf.zmask[inst.a] & ~@as(u64, 0x7fff)) == 0 or st.ivs.get(buf, inst.a).hi <= 0x7fff) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            } else {
                const src = buf.insts[inst.a];
                if (src.op == .and64) {
                    if (buf.constVal(src.b)) |m| if ((m & 0xffff) == 0xffff) {
                        inst.a = src.a;
                        if ((buf.zmask[inst.a] & ~@as(u64, 0x7fff)) == 0 or st.ivs.get(buf, inst.a).hi <= 0x7fff) {
                            alias[i] = inst.a;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[inst.a];
                            st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                            return;
                        }
                    };
                } else if (src.op == .sext16_64 or src.op == .sext8_64 or memLoadSignedBits(src) <= 16) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
                buf.zmask[i] = if (buf.zmask[inst.a] & 0x8000 == 0) buf.zmask[inst.a] & 0xffff else u64_all;
                _ = st.ivs.set(buf, i, ivSext(st.ivs.get(buf, inst.a), buf.zmask[inst.a], 16), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            }
        },
        .sext32_64 => {
            if (ka) |v| {
                const s: i32 = @bitCast(@as(u32, @truncate(v)));
                const kv: u64 = @bitCast(@as(i64, s));
                setK64(buf, i, kv);
                st.any_k64 = @intCast(i);
                if (kv == 0) st.zero64 = @intCast(i);
            } else if ((buf.zmask[inst.a] & ~@as(u64, 0x7fff_ffff)) == 0 or st.ivs.get(buf, inst.a).hi <= 0x7fff_ffff) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            } else {
                const src = buf.insts[inst.a];
                if (src.op == .and64) {
                    if (buf.constVal(src.b)) |m| if ((m & u32_mask) == u32_mask) {
                        inst.a = src.a;
                        if ((buf.zmask[inst.a] & ~@as(u64, 0x7fff_ffff)) == 0 or st.ivs.get(buf, inst.a).hi <= 0x7fff_ffff) {
                            alias[i] = inst.a;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[inst.a];
                            st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                            return;
                        }
                    };
                } else if (src.op == .zext32) {
                    const ia32 = st.ivs.get32(buf, src.a);
                    if (ia32.hi <= 0x7fff_ffff or (buf.zmask[src.a] & 0x8000_0000) == 0) {
                        alias[i] = inst.a;
                        inst.op = .nop;
                        buf.zmask[i] = buf.zmask[inst.a];
                        st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                        return;
                    }
                    inst.op = .sext32;
                    inst.a = src.a;
                } else if (src.op == .sext32 or src.op == .sext32_64 or src.op == .sext16_64 or src.op == .sext8_64 or memLoadSignedBits(src) <= 32) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
                buf.zmask[i] = if (buf.zmask[inst.a] & 0x8000_0000 == 0) buf.zmask[inst.a] & u32_mask else u64_all;
                const iv_sx = if (inst.op == .sext32)
                    ivSext(st.ivs.get32(buf, inst.a), buf.zmask[inst.a], 32)
                else
                    ivSext(st.ivs.get(buf, inst.a), buf.zmask[inst.a], 32);
                _ = st.ivs.set(buf, i, iv_sx, true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            }
        },
        else => unreachable,
    }
}

noinline fn fwdAddMulBit64(st: *FwdState, i: usize, ka: ?u64, kb: ?u64) void {
    const buf = st.buf;
    const alias = &buf.loc;
    const inst = &buf.insts[i];
    switch (inst.op) {
        .add64 => {
            if (ka != null and kb != null) {
                const r = ka.? +% kb.?;
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            } else if (kb != null and kb.? == 0) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            } else if (ka != null and ka.? == 0) {
                alias[i] = inst.b;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.b];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.b];
                return;
            } else if (kb != null) {
                // Fold `add64(pc_rel(d1), k2) -> pc_rel(d1 + k2)` (ADRP+ADD!).
                const src = buf.insts[inst.a];
                if (src.op == .pc_rel) {
                    const idx = buf.addImm(buf.immOf(src) +% kb.?);
                    if (!buf.overflow) {
                        inst.op = .pc_rel;
                        inst.a = 0;
                        inst.b = 0;
                        inst.aux16 = idx;
                        buf.zmask[i] = u64_all;
                        return;
                    }
                }
                // Fold / cancel chained add/sub constants: (x + k1) + k2 -> x + (k1 + k2)
                if (src.op == .add64 or src.op == .sub64) {
                    if (buf.constVal(src.b)) |k1| {
                        const comb = if (src.op == .add64) k1 +% kb.? else kb.? -% k1;
                        if (comb == 0) {
                            alias[i] = src.a;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[src.a];
                            st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                            return;
                        } else if (canMutateConst(buf, inst.b)) {
                            setK64(buf, inst.b, comb);
                            inst.a = src.a;
                        }
                    }
                }
            } else if (ka != null) {
                const src = buf.insts[inst.b];
                if (src.op == .pc_rel) {
                    const idx = buf.addImm(buf.immOf(src) +% ka.?);
                    if (!buf.overflow) {
                        inst.op = .pc_rel;
                        inst.a = 0;
                        inst.b = 0;
                        inst.aux16 = idx;
                        buf.zmask[i] = u64_all;
                        return;
                    }
                }
            } else {
                // add64(x, sub64(0, y)) -> sub64(x, y); add64(sub64(x, y), y) -> x
                const sa = buf.insts[inst.a];
                const sb = buf.insts[inst.b];
                if (sa.op == .sub64 and sa.b == inst.b) {
                    alias[i] = sa.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[sa.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[sa.a];
                    return;
                }
                if (sb.op == .sub64 and sb.b == inst.a) {
                    alias[i] = sb.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[sb.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[sb.a];
                    return;
                }
                if (sb.op == .sub64 and buf.constVal(sb.a) == 0) {
                    inst.op = .sub64;
                    inst.b = sb.b;
                    buf.uses[inst.b] +|= 1;
                    buf.zmask[i] = subZmask64(buf.zmask[inst.a], buf.zmask[inst.b]);
                    _ = st.ivs.set(buf, i, ivSub64(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                    return;
                }
            }
            const zm_add64 = addZmask64(buf.zmask[inst.a], buf.zmask[inst.b]);
            if (zm_add64 == 0) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
            buf.zmask[i] = zm_add64;
            _ = st.ivs.set(buf, i, ivAdd64(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
        },
        .sub64 => {
            if (ka != null and kb != null) {
                const r = ka.? -% kb.?;
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            }
            if (kb != null and kb.? == 0) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (inst.a == inst.b) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
            {
                const sa0 = buf.insts[inst.a];
                const sb0 = buf.insts[inst.b];
                if (sa0.op == .pc_rel) {
                    if (kb != null) {
                        const idx = buf.addImm(buf.immOf(sa0) -% kb.?);
                        if (!buf.overflow) {
                            inst.op = .pc_rel;
                            inst.a = 0;
                            inst.b = 0;
                            inst.aux16 = idx;
                            buf.zmask[i] = u64_all;
                            return;
                        }
                    } else if (sb0.op == .pc_rel) {
                        const r = buf.immOf(sa0) -% buf.immOf(sb0);
                        setK64(buf, i, r);
                        st.any_k64 = @intCast(i);
                        if (r == 0) st.zero64 = @intCast(i);
                        return;
                    }
                }
            }
            // sub64(add64(x, y), y) -> x; sub64(add64(x, y), x) -> y
            // sub64(0, sub64(a, b)) -> sub64(b, a); sub64(x, sub64(0, y)) -> add64(x, y)
            {
                const sa = buf.insts[inst.a];
                if (sa.op == .add64) {
                    if (sa.b == inst.b) {
                        alias[i] = sa.a;
                        inst.op = .nop;
                        buf.zmask[i] = buf.zmask[sa.a];
                        st.ivs.s.idx[i] = st.ivs.s.idx[sa.a];
                        return;
                    }
                    if (sa.a == inst.b) {
                        alias[i] = sa.b;
                        inst.op = .nop;
                        buf.zmask[i] = buf.zmask[sa.b];
                        st.ivs.s.idx[i] = st.ivs.s.idx[sa.b];
                        return;
                    }
                }
                const sb = buf.insts[inst.b];
                if (sb.op == .sub64) {
                    if (ka != null and ka.? == 0) {
                        if (buf.constVal(sb.a) == 0) {
                            alias[i] = sb.b;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[sb.b];
                            st.ivs.s.idx[i] = st.ivs.s.idx[sb.b];
                            return;
                        }
                        inst.a = sb.b;
                        inst.b = sb.a;
                        buf.uses[inst.a] +|= 1;
                        buf.uses[inst.b] +|= 1;
                        buf.zmask[i] = subZmask64(buf.zmask[inst.a], buf.zmask[inst.b]);
                        _ = st.ivs.set(buf, i, ivSub64(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                        return;
                    }
                    if (buf.constVal(sb.a) == 0) {
                        inst.op = .add64;
                        inst.b = sb.b;
                        buf.uses[inst.b] +|= 1;
                        buf.zmask[i] = addZmask64(buf.zmask[inst.a], buf.zmask[inst.b]);
                        _ = st.ivs.set(buf, i, ivAdd64(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                        return;
                    }
                }
            }
            if (kb != null) {
                const src = buf.insts[inst.a];
                if (src.op == .add64 or src.op == .sub64) {
                    if (buf.constVal(src.b)) |k1| {
                        if (src.op == .add64) {
                            const comb = k1 -% kb.?;
                            if (comb == 0) {
                                alias[i] = src.a;
                                inst.op = .nop;
                                buf.zmask[i] = buf.zmask[src.a];
                                st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                                return;
                            } else if (canMutateConst(buf, inst.b)) {
                                inst.op = .add64;
                                setK64(buf, inst.b, comb);
                                inst.a = src.a;
                                buf.zmask[i] = addZmask64(buf.zmask[inst.a], comb);
                                _ = st.ivs.set(buf, i, ivAdd64(st.ivs.get(buf, inst.a), .{ .lo = comb, .hi = comb }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                                return;
                            }
                        } else {
                            const comb = k1 +% kb.?;
                            if (comb == 0) {
                                alias[i] = src.a;
                                inst.op = .nop;
                                buf.zmask[i] = buf.zmask[src.a];
                                st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                                return;
                            } else if (canMutateConst(buf, inst.b)) {
                                setK64(buf, inst.b, comb);
                                inst.a = src.a;
                            }
                        }
                    }
                }
            }
            buf.zmask[i] = subZmask64(buf.zmask[inst.a], buf.zmask[inst.b]);
            _ = st.ivs.set(buf, i, ivSub64(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
        },
        .mul64 => {
            if (ka != null and kb != null) {
                const r = ka.? *% kb.?;
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            }
            if ((ka != null and ka.? == 0) or (kb != null and kb.? == 0)) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
            if (kb != null and kb.? == 1) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (kb != null and kb.? > 1 and (kb.? & (kb.? - 1)) == 0 and canMutateConst(buf, inst.b)) {
                const sh: u6 = @intCast(@ctz(kb.?));
                inst.op = .shl64;
                setK64(buf, inst.b, sh);
                buf.zmask[i] = buf.zmask[inst.a] << sh;
                _ = st.ivs.set(buf, i, ivShl64(st.ivs.get(buf, inst.a), .{ .lo = sh, .hi = sh }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                return;
            }
            const zm_mul64 = mulZmask64(buf.zmask[inst.a], buf.zmask[inst.b]);
            if (zm_mul64 == 0) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
            buf.zmask[i] = zm_mul64;
            _ = st.ivs.set(buf, i, ivMul64(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
        },
        .mulhu64 => {
            if (st.ivs.get(buf, inst.a).hi <= u32_mask and st.ivs.get(buf, inst.b).hi <= u32_mask) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
        },
        .and64 => {
            if (ka != null and kb != null) {
                const r = ka.? & kb.?;
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            }
            if ((ka != null and ka.? == 0) or (kb != null and kb.? == 0)) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
            if (kb != null and (buf.zmask[inst.a] & ~kb.?) == 0) {
                // Every bit cleared by mask `kb` is ALREADY known zero in `a`!
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (ka != null and (buf.zmask[inst.b] & ~ka.?) == 0) {
                alias[i] = inst.b;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.b];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.b];
                return;
            }
            if (inst.a == inst.b) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (kb != null) {
                const src = buf.insts[inst.a];
                // Strip redundant sign-extension masked off by `kb`!
                if ((src.op == .sext32_64 and kb.? <= u32_mask) or
                    (src.op == .sext16_64 and kb.? <= 0xffff) or
                    (src.op == .sext8_64 and kb.? <= 0xff))
                {
                    inst.a = src.a;
                    buf.uses[inst.a] +|= 1;
                    if ((buf.zmask[inst.a] & ~kb.?) == 0) {
                        alias[i] = inst.a;
                        inst.op = .nop;
                        buf.zmask[i] = buf.zmask[inst.a];
                        st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                        return;
                    }
                } else if (src.op == .sext32 and kb.? == u32_mask) {
                    inst.op = .zext32;
                    inst.a = src.a;
                    inst.b = no_val;
                    buf.uses[inst.a] +|= 1;
                    buf.zmask[i] = buf.zmask[src.a] & u32_mask;
                    _ = st.ivs.set(buf, i, st.ivs.get32(buf, src.a), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                    return;
                } else if (src.op == .shl64 and buf.uses[inst.a] == 1) {
                    // Strip redundant sext/and under `and64(shl64(inner, sh), kb)` when `(kb >> sh)` masks off high bits!
                    if (buf.constVal(src.b)) |shv| {
                        const sh: u6 = @intCast(shv & 63);
                        const um: u64 = kb.? >> sh;
                        const inner = buf.insts[src.a];
                        const drop_inner = (inner.op == .sext8_64 and um <= 0xff) or
                            (inner.op == .sext16_64 and um <= 0xffff) or
                            (inner.op == .sext32_64 and um <= u32_mask) or
                            (inner.op == .and64 and if (buf.constVal(inner.b)) |m1| (um & ~m1) == 0 else false);
                        if (drop_inner) {
                            buf.insts[inst.a].a = inner.a;
                            buf.uses[inner.a] +|= 1;
                            buf.zmask[inst.a] = buf.zmask[inner.a] << sh;
                            st.ivs.s.idx[inst.a] = no_iv;
                            if ((buf.zmask[inst.a] & ~kb.?) == 0) {
                                alias[i] = inst.a;
                                inst.op = .nop;
                                buf.zmask[i] = buf.zmask[inst.a];
                                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                                return;
                            }
                        }
                    }
                } else if (src.op == .and64) {
                    if (buf.constVal(src.b)) |k1| {
                        const m = k1 & kb.?;
                        if (m == 0) {
                            setK64(buf, i, 0);
                            st.any_k64 = @intCast(i);
                            st.zero64 = @intCast(i);
                            return;
                        }
                        if ((buf.zmask[src.a] & ~m) == 0) {
                            alias[i] = src.a;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[src.a];
                            st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                            return;
                        } else if (canMutateConst(buf, inst.b)) {
                            setK64(buf, inst.b, m);
                            inst.a = src.a;
                        }
                    }
                }
            }
            const zm = buf.zmask[inst.a] & buf.zmask[inst.b];
            if (zm == 0) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
            buf.zmask[i] = zm;
            _ = st.ivs.set(buf, i, ivAnd(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b), zm), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .or64 => {
            if (ka != null and kb != null) {
                const r = ka.? | kb.?;
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            }
            if ((ka != null and ka.? == u64_all) or (kb != null and kb.? == u64_all)) {
                setK64(buf, i, u64_all);
                st.any_k64 = @intCast(i);
                return;
            }
            if (kb != null and kb.? == 0) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (ka != null and ka.? == 0) {
                alias[i] = inst.b;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.b];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.b];
                return;
            }
            if (inst.a == inst.b) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (kb != null and canMutateConst(buf, inst.b)) {
                const src = buf.insts[inst.a];
                if (src.op == .or64) {
                    if (buf.constVal(src.b)) |k1| {
                        setK64(buf, inst.b, k1 | kb.?);
                        inst.a = src.a;
                    }
                }
            }
            const zm = buf.zmask[inst.a] | buf.zmask[inst.b];
            buf.zmask[i] = zm;
            _ = st.ivs.set(buf, i, ivOr(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b), zm), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .xor64 => {
            if (ka != null and kb != null) {
                const r = ka.? ^ kb.?;
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            }
            if (kb != null and kb.? == 0) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (inst.a == inst.b) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
            if (kb != null) {
                const src = buf.insts[inst.a];
                if (src.op == .xor64) {
                    if (buf.constVal(src.b)) |k1| {
                        const m = k1 ^ kb.?;
                        if (m == 0) {
                            alias[i] = src.a;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[src.a];
                            st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                            return;
                        } else if (canMutateConst(buf, inst.b)) {
                            setK64(buf, inst.b, m);
                            inst.a = src.a;
                        }
                    }
                }
            }
            const zm = buf.zmask[inst.a] | buf.zmask[inst.b];
            buf.zmask[i] = zm;
            _ = st.ivs.set(buf, i, ivXor(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b), zm), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        else => unreachable,
    }
}

noinline fn fwdShiftDiv64(st: *FwdState, i: usize, ka: ?u64, kb: ?u64) void {
    const buf = st.buf;
    const alias = &buf.loc;
    const inst = &buf.insts[i];
    switch (inst.op) {
        .shl64 => {
            if (ka != null and kb != null) {
                const r = ka.? << @intCast(kb.? & 63);
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            }
            if (kb != null) {
                var sh: u6 = @intCast(kb.? & 63);
                if (sh == 0) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
                const src = buf.insts[inst.a];
                if (src.op == .and64) {
                    if (buf.constVal(src.b)) |m| if ((m << sh) == (u64_all << sh)) {
                        inst.a = src.a;
                        buf.uses[inst.a] +|= 1;
                    };
                } else if (src.op == .shr_u64) {
                    // shl64(shr_u64(x, s), s) -> and64(x, ~0 << s) (or x if low s bits already 0!)
                    if (buf.constVal(src.b)) |k1| {
                        if ((k1 & 63) == sh) {
                            const mask = u64_all << sh;
                            if ((buf.zmask[src.a] & ~mask) == 0) {
                                alias[i] = src.a;
                                inst.op = .nop;
                                buf.zmask[i] = buf.zmask[src.a];
                                st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                                return;
                            } else if (canMutateConst(buf, inst.b) and buf.n_imm < ir_mod.max_imm) {
                                inst.op = .and64;
                                inst.a = src.a;
                                buf.uses[inst.a] +|= 1;
                                setK64(buf, inst.b, mask);
                                const zm_a = buf.zmask[src.a] & mask;
                                buf.zmask[i] = zm_a;
                                _ = st.ivs.set(buf, i, ivAnd(st.ivs.get(buf, src.a), .{ .lo = mask, .hi = mask }, zm_a), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                                return;
                            }
                        }
                    }
                } else if (src.op == .shl64) {
                    if (buf.constVal(src.b)) |k1| {
                        const tot: u32 = @as(u32, @intCast(k1 & 63)) + sh;
                        if (tot >= 64) {
                            setK64(buf, i, 0);
                            st.any_k64 = @intCast(i);
                            st.zero64 = @intCast(i);
                            return;
                        } else if (canMutateConst(buf, inst.b)) {
                            sh = @intCast(tot);
                            setK64(buf, inst.b, sh);
                            inst.a = src.a;
                        }
                    }
                }
                const zm = buf.zmask[inst.a] << sh;
                if (zm == 0) {
                    setK64(buf, i, 0);
                    st.any_k64 = @intCast(i);
                    st.zero64 = @intCast(i);
                    return;
                }
                buf.zmask[i] = zm;
                _ = st.ivs.set(buf, i, ivShl64(st.ivs.get(buf, inst.a), .{ .lo = sh, .hi = sh }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                return;
            }
            if (ka != null and ka.? == 0) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
            _ = st.ivs.set(buf, i, ivShl64(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
        },
        .shr_u64 => {
            if (ka != null and kb != null) {
                const r = ka.? >> @intCast(kb.? & 63);
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            }
            if (kb != null) {
                var sh: u6 = @intCast(kb.? & 63);
                if (sh == 0) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
                const src = buf.insts[inst.a];
                if (src.op == .and64) {
                    if (buf.constVal(src.b)) |m| if (((buf.zmask[src.a] & ~m) >> sh) == 0) {
                        inst.a = src.a;
                        buf.uses[inst.a] +|= 1;
                    };
                } else if (src.op == .shr_u64) {
                    if (buf.constVal(src.b)) |k1| {
                        const tot: u32 = @as(u32, @intCast(k1 & 63)) + sh;
                        if (tot >= 64) {
                            setK64(buf, i, 0);
                            st.any_k64 = @intCast(i);
                            st.zero64 = @intCast(i);
                            return;
                        } else if (canMutateConst(buf, inst.b)) {
                            sh = @intCast(tot);
                            setK64(buf, inst.b, sh);
                            inst.a = src.a;
                        }
                    }
                } else if (src.op == .shl64) {
                    if (buf.constVal(src.b)) |k1| {
                        if ((k1 & 63) == sh) {
                            const mask = u64_all >> sh;
                            if ((buf.zmask[src.a] & ~mask) == 0) {
                                alias[i] = src.a;
                                inst.op = .nop;
                                buf.zmask[i] = buf.zmask[src.a];
                                st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                                return;
                            } else if (canMutateConst(buf, inst.b)) {
                                inst.op = .and64;
                                inst.a = src.a;
                                setK64(buf, inst.b, mask);
                                const zm_a = buf.zmask[src.a] & mask;
                                buf.zmask[i] = zm_a;
                                _ = st.ivs.set(buf, i, ivAnd(st.ivs.get(buf, src.a), .{ .lo = mask, .hi = mask }, zm_a), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                                return;
                            }
                        }
                    }
                }
                const zm = buf.zmask[inst.a] >> sh;
                if (zm == 0) {
                    setK64(buf, i, 0);
                    st.any_k64 = @intCast(i);
                    st.zero64 = @intCast(i);
                    return;
                }
                buf.zmask[i] = zm;
                _ = st.ivs.set(buf, i, ivShrU64(st.ivs.get(buf, inst.a), .{ .lo = sh, .hi = sh }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                return;
            }
            if (ka != null and ka.? == 0) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
            _ = st.ivs.set(buf, i, ivShrU64(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
        },
        .shr_s64 => {
            if (ka != null and kb != null) {
                const sa: i64 = @bitCast(ka.?);
                const r: u64 = @bitCast(sa >> @intCast(kb.? & 63));
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            }
            if (kb != null) {
                const sh: u6 = @intCast(kb.? & 63);
                if (sh == 0) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
                if (buf.zmask[inst.a] >> 63 == 0 or st.ivs.get(buf, inst.a).hi <= 0x7fff_ffff_ffff_ffff) {
                    inst.op = .shr_u64;
                    buf.zmask[i] = buf.zmask[inst.a] >> sh;
                    _ = st.ivs.set(buf, i, ivShrU64(st.ivs.get(buf, inst.a), .{ .lo = sh, .hi = sh }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                    return;
                }
                const src = buf.insts[inst.a];
                if (src.op == .shl64) {
                    if (buf.constVal(src.b)) |k1| if ((k1 & 63) == sh) {
                        if (sh < 63 and (buf.zmask[src.a] <= (u64_all >> @intCast(sh + 1)) or st.ivs.get(buf, src.a).hi <= (u64_all >> @intCast(sh + 1)))) {
                            alias[i] = src.a;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[src.a];
                            st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                            return;
                        }
                        if (sh == 56 or sh == 48 or sh == 32) {
                            inst.op = switch (sh) {
                                56 => .sext8_64,
                                48 => .sext16_64,
                                else => .sext32_64,
                            };
                            inst.a = src.a;
                            inst.b = no_val;
                            buf.uses[inst.a] +|= 1;
                            const sbit: u64 = switch (sh) {
                                56 => 0x80,
                                48 => 0x8000,
                                else => 0x8000_0000,
                            };
                            buf.zmask[i] = if (buf.zmask[inst.a] & sbit == 0) buf.zmask[inst.a] & ((sbit << 1) - 1) else u64_all;
                            const iv_sx = switch (sh) {
                                56 => ivSext(st.ivs.get(buf, inst.a), buf.zmask[inst.a], 8),
                                48 => ivSext(st.ivs.get(buf, inst.a), buf.zmask[inst.a], 16),
                                else => ivSext(st.ivs.get(buf, inst.a), buf.zmask[inst.a], 32),
                            };
                            _ = st.ivs.set(buf, i, iv_sx, true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                            return;
                        }
                    };
                } else if (src.op == .shr_s64 and canMutateConst(buf, inst.b)) {
                    if (buf.constVal(src.b)) |k1| {
                        const tot: u32 = @min(@as(u32, @intCast(k1 & 63)) + sh, 63);
                        setK64(buf, inst.b, tot);
                        inst.a = src.a;
                        buf.uses[inst.a] +|= 1;
                    }
                }
            }
            _ = st.ivs.set(buf, i, ivShrS64(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
        },
        .rotr64 => {
            if (ka != null and kb != null) {
                const r = std.math.rotr(u64, ka.?, @as(u6, @intCast(kb.? & 63)));
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            }
            if (kb != null and (kb.? & 63) == 0) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
        },
        .udiv64 => {
            if (kb) |d| {
                if (d == 0) {
                    setK64(buf, i, 0);
                    st.any_k64 = @intCast(i);
                    st.zero64 = @intCast(i);
                    return;
                }
                if (ka) |a| {
                    const r = a / d;
                    setK64(buf, i, r);
                    st.any_k64 = @intCast(i);
                    if (r == 0) st.zero64 = @intCast(i);
                    return;
                }
                if (d == 1) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
                if ((d & (d - 1)) == 0 and canMutateConst(buf, inst.b)) {
                    const sh: u6 = @intCast(@ctz(d));
                    inst.op = .shr_u64;
                    setK64(buf, inst.b, sh);
                    buf.zmask[i] = buf.zmask[inst.a] >> sh;
                    _ = st.ivs.set(buf, i, ivShrU64(st.ivs.get(buf, inst.a), .{ .lo = sh, .hi = sh }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                    return;
                }
            }
            if (ka != null and ka.? == 0) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
            _ = st.ivs.set(buf, i, ivUdiv(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
        },
        .sdiv64 => {
            if (kb) |d| {
                if (d == 0) {
                    setK64(buf, i, 0);
                    st.any_k64 = @intCast(i);
                    st.zero64 = @intCast(i);
                    return;
                }
                if (ka) |a| {
                    const sa: i64 = @bitCast(a);
                    const sd: i64 = @bitCast(d);
                    const res: u64 = if (sd == -1) 0 -% a else @bitCast(@divTrunc(sa, sd));
                    setK64(buf, i, res);
                    st.any_k64 = @intCast(i);
                    if (res == 0) st.zero64 = @intCast(i);
                    return;
                }
                if (d == 1) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a];
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
            }
            if (ka != null and ka.? == 0) {
                setK64(buf, i, 0);
                st.any_k64 = @intCast(i);
                st.zero64 = @intCast(i);
                return;
            }
            _ = st.ivs.set(buf, i, ivSdiv(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b), false), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
        },
        else => unreachable,
    }
}

noinline fn fwdAddMulBit32(st: *FwdState, i: usize, ka: ?u64, kb: ?u64) void {
    const buf = st.buf;
    const alias = &buf.loc;
    const inst = &buf.insts[i];
    switch (inst.op) {
        .add32 => {
            if (ka != null and kb != null) {
                const r: u32 = @as(u32, @truncate(ka.?)) +% @as(u32, @truncate(kb.?));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if (kb != null and @as(u32, @truncate(kb.?)) == 0) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (ka != null and @as(u32, @truncate(ka.?)) == 0) {
                alias[i] = inst.b;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.b] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.b];
                return;
            }
            if (kb != null) {
                const src = buf.insts[inst.a];
                if (src.op == .add32 or src.op == .sub32) {
                    if (buf.constVal(src.b)) |k1| {
                        const comb: u32 = if (src.op == .add32) @as(u32, @truncate(k1)) +% @as(u32, @truncate(kb.?)) else @as(u32, @truncate(kb.?)) -% @as(u32, @truncate(k1));
                        if (comb == 0) {
                            alias[i] = src.a;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[src.a] & u32_mask;
                            st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                            return;
                        } else if (canMutateConst(buf, inst.b)) {
                            setK32(buf, inst.b, comb);
                            inst.a = src.a;
                        }
                    }
                }
            } else {
                const sa = buf.insts[inst.a];
                const sb = buf.insts[inst.b];
                if (sa.op == .sub32 and sa.b == inst.b) {
                    alias[i] = sa.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[sa.a] & u32_mask;
                    st.ivs.s.idx[i] = st.ivs.s.idx[sa.a];
                    return;
                }
                if (sb.op == .sub32 and sb.b == inst.a) {
                    alias[i] = sb.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[sb.a] & u32_mask;
                    st.ivs.s.idx[i] = st.ivs.s.idx[sb.a];
                    return;
                }
                if (sb.op == .sub32 and buf.constVal(sb.a) != null and @as(u32, @truncate(buf.constVal(sb.a).?)) == 0) {
                    inst.op = .sub32;
                    inst.b = sb.b;
                    buf.uses[inst.b] +|= 1;
                    buf.zmask[i] = subZmask32(buf.zmask[inst.a], buf.zmask[inst.b]);
                    _ = st.ivs.set(buf, i, ivSub32(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                    return;
                }
            }
            const zm_add32 = addZmask32(buf.zmask[inst.a], buf.zmask[inst.b]);
            if (zm_add32 == 0) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            buf.zmask[i] = zm_add32;
            _ = st.ivs.set(buf, i, ivAdd32(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .sub32 => {
            if (ka != null and kb != null) {
                const r: u32 = @as(u32, @truncate(ka.?)) -% @as(u32, @truncate(kb.?));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if (kb != null and @as(u32, @truncate(kb.?)) == 0) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (inst.a == inst.b) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            {
                const sa = buf.insts[inst.a];
                if (sa.op == .add32) {
                    if (sa.b == inst.b) {
                        alias[i] = sa.a;
                        inst.op = .nop;
                        buf.zmask[i] = buf.zmask[sa.a] & u32_mask;
                        st.ivs.s.idx[i] = st.ivs.s.idx[sa.a];
                        return;
                    }
                    if (sa.a == inst.b) {
                        alias[i] = sa.b;
                        inst.op = .nop;
                        buf.zmask[i] = buf.zmask[sa.b] & u32_mask;
                        st.ivs.s.idx[i] = st.ivs.s.idx[sa.b];
                        return;
                    }
                }
                const sb = buf.insts[inst.b];
                if (sb.op == .sub32) {
                    const sba_zero = buf.constVal(sb.a) != null and @as(u32, @truncate(buf.constVal(sb.a).?)) == 0;
                    if (ka != null and @as(u32, @truncate(ka.?)) == 0) {
                        if (sba_zero) {
                            alias[i] = sb.b;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[sb.b] & u32_mask;
                            st.ivs.s.idx[i] = st.ivs.s.idx[sb.b];
                            return;
                        }
                        inst.a = sb.b;
                        inst.b = sb.a;
                        buf.uses[inst.a] +|= 1;
                        buf.uses[inst.b] +|= 1;
                        buf.zmask[i] = subZmask32(buf.zmask[inst.a], buf.zmask[inst.b]);
                        _ = st.ivs.set(buf, i, ivSub32(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                        return;
                    }
                    if (sba_zero) {
                        inst.op = .add32;
                        inst.b = sb.b;
                        buf.uses[inst.b] +|= 1;
                        buf.zmask[i] = addZmask32(buf.zmask[inst.a], buf.zmask[inst.b]);
                        _ = st.ivs.set(buf, i, ivAdd32(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                        return;
                    }
                }
            }
            if (kb != null) {
                const src = buf.insts[inst.a];
                if (src.op == .add32 or src.op == .sub32) {
                    if (buf.constVal(src.b)) |k1| {
                        if (src.op == .add32) {
                            const comb: u32 = @as(u32, @truncate(k1)) -% @as(u32, @truncate(kb.?));
                            if (comb == 0) {
                                alias[i] = src.a;
                                inst.op = .nop;
                                buf.zmask[i] = buf.zmask[src.a] & u32_mask;
                                st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                                return;
                            } else if (canMutateConst(buf, inst.b)) {
                                inst.op = .add32;
                                setK32(buf, inst.b, comb);
                                inst.a = src.a;
                                buf.zmask[i] = addZmask32(buf.zmask[inst.a], comb);
                                _ = st.ivs.set(buf, i, ivAdd32(st.ivs.get32(buf, inst.a), .{ .lo = comb, .hi = comb }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                                return;
                            }
                        } else {
                            const comb: u32 = @as(u32, @truncate(k1)) +% @as(u32, @truncate(kb.?));
                            if (comb == 0) {
                                alias[i] = src.a;
                                inst.op = .nop;
                                buf.zmask[i] = buf.zmask[src.a] & u32_mask;
                                st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                                return;
                            } else if (canMutateConst(buf, inst.b)) {
                                setK32(buf, inst.b, comb);
                                inst.a = src.a;
                            }
                        }
                    }
                }
            }
            buf.zmask[i] = subZmask32(buf.zmask[inst.a], buf.zmask[inst.b]);
            _ = st.ivs.set(buf, i, ivSub32(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .mul32 => {
            if (ka != null and kb != null) {
                const r: u32 = @as(u32, @truncate(ka.?)) *% @as(u32, @truncate(kb.?));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if ((ka != null and @as(u32, @truncate(ka.?)) == 0) or (kb != null and @as(u32, @truncate(kb.?)) == 0)) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            if (kb != null and @as(u32, @truncate(kb.?)) == 1) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (kb != null and canMutateConst(buf, inst.b)) {
                const kv: u32 = @truncate(kb.?);
                if (kv > 1 and (kv & (kv - 1)) == 0) {
                    const sh: u5 = @intCast(@ctz(kv));
                    inst.op = .shl32;
                    setK32(buf, inst.b, sh);
                    buf.zmask[i] = (@as(u32, @truncate(buf.zmask[inst.a])) << sh);
                    _ = st.ivs.set(buf, i, ivShl32(st.ivs.get32(buf, inst.a), .{ .lo = sh, .hi = sh }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                    return;
                }
            }
            const zm_mul32 = mulZmask32(buf.zmask[inst.a], buf.zmask[inst.b]);
            if (zm_mul32 == 0) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            buf.zmask[i] = zm_mul32;
            _ = st.ivs.set(buf, i, ivMul32(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .and32 => {
            if (ka != null and kb != null) {
                const r: u32 = @as(u32, @truncate(ka.?)) & @as(u32, @truncate(kb.?));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if ((ka != null and @as(u32, @truncate(ka.?)) == 0) or (kb != null and @as(u32, @truncate(kb.?)) == 0)) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            if (kb != null and ((buf.zmask[inst.a] & u32_mask) & ~@as(u64, @as(u32, @truncate(kb.?)))) == 0) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (inst.a == inst.b) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (kb != null) {
                const src = buf.insts[inst.a];
                if (src.op == .and32) {
                    if (buf.constVal(src.b)) |k1| {
                        const m: u32 = @as(u32, @truncate(k1)) & @as(u32, @truncate(kb.?));
                        if (m == 0) {
                            setK32(buf, i, 0);
                            st.any_k32 = @intCast(i);
                            st.zero32 = @intCast(i);
                            return;
                        }
                        if (((buf.zmask[src.a] & u32_mask) & ~@as(u64, m)) == 0) {
                            alias[i] = src.a;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[src.a] & u32_mask;
                            st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                            return;
                        } else if (canMutateConst(buf, inst.b)) {
                            setK32(buf, inst.b, m);
                            inst.a = src.a;
                        }
                    }
                }
            }
            const zm = (buf.zmask[inst.a] & buf.zmask[inst.b]) & u32_mask;
            if (zm == 0) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            buf.zmask[i] = zm;
            _ = st.ivs.set(buf, i, ivAnd(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b), zm), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .or32 => {
            if (ka != null and kb != null) {
                const r: u32 = @as(u32, @truncate(ka.?)) | @as(u32, @truncate(kb.?));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if ((ka != null and @as(u32, @truncate(ka.?)) == 0xffff_ffff) or (kb != null and @as(u32, @truncate(kb.?)) == 0xffff_ffff)) {
                setK32(buf, i, 0xffff_ffff);
                st.any_k32 = @intCast(i);
                return;
            }
            if (kb != null and @as(u32, @truncate(kb.?)) == 0) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (inst.a == inst.b) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (kb != null and canMutateConst(buf, inst.b)) {
                const src = buf.insts[inst.a];
                if (src.op == .or32) {
                    if (buf.constVal(src.b)) |k1| {
                        setK32(buf, inst.b, @as(u32, @truncate(k1)) | @as(u32, @truncate(kb.?)));
                        inst.a = src.a;
                    }
                }
            }
            const zm = (buf.zmask[inst.a] | buf.zmask[inst.b]) & u32_mask;
            buf.zmask[i] = zm;
            _ = st.ivs.set(buf, i, ivOr(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b), zm), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .xor32 => {
            if (ka != null and kb != null) {
                const r: u32 = @as(u32, @truncate(ka.?)) ^ @as(u32, @truncate(kb.?));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if (kb != null and @as(u32, @truncate(kb.?)) == 0) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (inst.a == inst.b) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            if (kb != null) {
                const src = buf.insts[inst.a];
                if (src.op == .xor32) {
                    if (buf.constVal(src.b)) |k1| {
                        const m: u32 = @as(u32, @truncate(k1)) ^ @as(u32, @truncate(kb.?));
                        if (m == 0) {
                            alias[i] = src.a;
                            inst.op = .nop;
                            buf.zmask[i] = buf.zmask[src.a] & u32_mask;
                            st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                            return;
                        } else if (canMutateConst(buf, inst.b)) {
                            setK32(buf, inst.b, m);
                            inst.a = src.a;
                        }
                    }
                }
            }
            const zm = (buf.zmask[inst.a] | buf.zmask[inst.b]) & u32_mask;
            buf.zmask[i] = zm;
            _ = st.ivs.set(buf, i, ivXor(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b), zm), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        else => unreachable,
    }
}

noinline fn fwdShiftDivBitcnt32(st: *FwdState, i: usize, ka: ?u64, kb: ?u64) void {
    const buf = st.buf;
    const alias = &buf.loc;
    const inst = &buf.insts[i];
    switch (inst.op) {
        .shl32 => {
            if (ka != null and kb != null) {
                const r: u32 = @as(u32, @truncate(ka.?)) << @intCast(kb.? & 31);
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if (kb != null) {
                var sh: u5 = @intCast(kb.? & 31);
                if (sh == 0) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
                const src = buf.insts[inst.a];
                if (src.op == .and32) {
                    if (buf.constVal(src.b)) |m| if ((@as(u32, @truncate(m)) << sh) == (@as(u32, 0xffff_ffff) << sh)) {
                        inst.a = src.a;
                        buf.uses[inst.a] +|= 1;
                    };
                } else if (src.op == .shr_u32) {
                    // shl32(shr_u32(x, s), s) -> and32(x, ~0 << s) (or x if low s bits already 0!)
                    if (buf.constVal(src.b)) |k1| {
                        if ((k1 & 31) == sh) {
                            const mask: u32 = @as(u32, 0xffff_ffff) << sh;
                            if (((buf.zmask[src.a] & u32_mask) & ~@as(u64, mask)) == 0) {
                                alias[i] = src.a;
                                inst.op = .nop;
                                buf.zmask[i] = buf.zmask[src.a] & u32_mask;
                                st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                                return;
                            } else if (canMutateConst(buf, inst.b)) {
                                inst.op = .and32;
                                inst.a = src.a;
                                buf.uses[inst.a] +|= 1;
                                setK32(buf, inst.b, mask);
                                const zm_a = buf.zmask[src.a] & mask;
                                buf.zmask[i] = zm_a;
                                _ = st.ivs.set(buf, i, ivAnd(st.ivs.get32(buf, src.a), .{ .lo = mask, .hi = mask }, zm_a), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                                return;
                            }
                        }
                    }
                } else if (src.op == .shl32) {
                    if (buf.constVal(src.b)) |k1| {
                        const tot: u32 = @as(u32, @intCast(k1 & 31)) + sh;
                        if (tot >= 32) {
                            setK32(buf, i, 0);
                            st.any_k32 = @intCast(i);
                            st.zero32 = @intCast(i);
                            return;
                        } else if (canMutateConst(buf, inst.b)) {
                            sh = @intCast(tot);
                            setK32(buf, inst.b, sh);
                            inst.a = src.a;
                        }
                    }
                }
                const zm: u32 = (@as(u32, @truncate(buf.zmask[inst.a])) << sh);
                if (zm == 0) {
                    setK32(buf, i, 0);
                    st.any_k32 = @intCast(i);
                    st.zero32 = @intCast(i);
                    return;
                }
                buf.zmask[i] = zm;
                _ = st.ivs.set(buf, i, ivShl32(st.ivs.get32(buf, inst.a), .{ .lo = sh, .hi = sh }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                return;
            }
            if (ka != null and @as(u32, @truncate(ka.?)) == 0) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            buf.zmask[i] = u32_mask;
            _ = st.ivs.set(buf, i, ivShl32(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .shr_u32 => {
            if (ka != null and kb != null) {
                const r: u32 = @as(u32, @truncate(ka.?)) >> @intCast(kb.? & 31);
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if (kb != null) {
                var sh: u5 = @intCast(kb.? & 31);
                if (sh == 0) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
                const src = buf.insts[inst.a];
                if (src.op == .and32) {
                    if (buf.constVal(src.b)) |m| if (((@as(u32, @truncate(buf.zmask[src.a])) & ~@as(u32, @truncate(m))) >> sh) == 0) {
                        inst.a = src.a;
                        buf.uses[inst.a] +|= 1;
                    };
                } else if (src.op == .shr_u32) {
                    if (buf.constVal(src.b)) |k1| {
                        const tot: u32 = @as(u32, @intCast(k1 & 31)) + sh;
                        if (tot >= 32) {
                            setK32(buf, i, 0);
                            st.any_k32 = @intCast(i);
                            st.zero32 = @intCast(i);
                            return;
                        } else if (canMutateConst(buf, inst.b)) {
                            sh = @intCast(tot);
                            setK32(buf, inst.b, sh);
                            inst.a = src.a;
                        }
                    }
                } else if (src.op == .shl32) {
                    if (buf.constVal(src.b)) |k1| {
                        if ((k1 & 31) == sh) {
                            const mask: u32 = @as(u32, 0xffff_ffff) >> sh;
                            if (((buf.zmask[src.a] & u32_mask) & ~@as(u64, mask)) == 0) {
                                alias[i] = src.a;
                                inst.op = .nop;
                                buf.zmask[i] = buf.zmask[src.a] & u32_mask;
                                st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                                return;
                            } else if (canMutateConst(buf, inst.b)) {
                                inst.op = .and32;
                                inst.a = src.a;
                                setK32(buf, inst.b, mask);
                                const zm_a = buf.zmask[src.a] & mask;
                                buf.zmask[i] = zm_a;
                                _ = st.ivs.set(buf, i, ivAnd(st.ivs.get32(buf, src.a), .{ .lo = mask, .hi = mask }, zm_a), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                                return;
                            }
                        }
                    }
                }
                const zm: u32 = (@as(u32, @truncate(buf.zmask[inst.a])) >> sh);
                if (zm == 0) {
                    setK32(buf, i, 0);
                    st.any_k32 = @intCast(i);
                    st.zero32 = @intCast(i);
                    return;
                }
                buf.zmask[i] = zm;
                _ = st.ivs.set(buf, i, ivShrU32(st.ivs.get32(buf, inst.a), .{ .lo = sh, .hi = sh }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                return;
            }
            if (ka != null and @as(u32, @truncate(ka.?)) == 0) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            buf.zmask[i] = u32_mask;
            _ = st.ivs.set(buf, i, ivShrU32(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .shr_s32 => {
            if (ka != null and kb != null) {
                const sa: i32 = @bitCast(@as(u32, @truncate(ka.?)));
                const r: u32 = @bitCast(sa >> @intCast(kb.? & 31));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if (kb != null) {
                const sh: u5 = @intCast(kb.? & 31);
                if (sh == 0) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
                if (buf.zmask[inst.a] & 0x8000_0000 == 0 or st.ivs.get32(buf, inst.a).hi <= 0x7fff_ffff) {
                    inst.op = .shr_u32;
                    buf.zmask[i] = (@as(u32, @truncate(buf.zmask[inst.a])) >> sh);
                    _ = st.ivs.set(buf, i, ivShrU32(st.ivs.get32(buf, inst.a), .{ .lo = sh, .hi = sh }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                    return;
                }
                const src = buf.insts[inst.a];
                if (src.op == .shl32) {
                    if (buf.constVal(src.b)) |k1| if ((k1 & 31) == sh) {
                        if (sh < 31) {
                            const lim32 = @as(u32, 0xffff_ffff) >> @intCast(sh + 1);
                            if ((buf.zmask[src.a] & u32_mask) <= lim32 or st.ivs.get32(buf, src.a).hi <= lim32) {
                                alias[i] = src.a;
                                inst.op = .nop;
                                buf.zmask[i] = buf.zmask[src.a] & u32_mask;
                                st.ivs.s.idx[i] = st.ivs.s.idx[src.a];
                                return;
                            }
                        }
                    };
                } else if (src.op == .shr_s32 and canMutateConst(buf, inst.b)) {
                    if (buf.constVal(src.b)) |k1| {
                        const tot: u32 = @min(@as(u32, @intCast(k1 & 31)) + sh, 31);
                        setK32(buf, inst.b, tot);
                        inst.a = src.a;
                        buf.uses[inst.a] +|= 1;
                    }
                }
            }
            buf.zmask[i] = u32_mask;
            _ = st.ivs.set(buf, i, ivShrS32(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .rotr32 => {
            if (ka != null and kb != null) {
                const r = std.math.rotr(u32, @as(u32, @truncate(ka.?)), @as(u5, @intCast(kb.? & 31)));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if (kb != null and (kb.? & 31) == 0) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            buf.zmask[i] = u32_mask;
            return;
        },
        .udiv32 => {
            if (kb) |dv| {
                const d: u32 = @truncate(dv);
                if (d == 0) {
                    setK32(buf, i, 0);
                    st.any_k32 = @intCast(i);
                    st.zero32 = @intCast(i);
                    return;
                }
                if (ka) |av| {
                    const r = @as(u32, @truncate(av)) / d;
                    setK32(buf, i, r);
                    st.any_k32 = @intCast(i);
                    if (r == 0) st.zero32 = @intCast(i);
                    return;
                }
                if (d == 1) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
                if ((d & (d - 1)) == 0 and canMutateConst(buf, inst.b)) {
                    const sh: u5 = @intCast(@ctz(d));
                    inst.op = .shr_u32;
                    setK32(buf, inst.b, sh);
                    buf.zmask[i] = (@as(u32, @truncate(buf.zmask[inst.a])) >> sh);
                    _ = st.ivs.set(buf, i, ivShrU32(st.ivs.get32(buf, inst.a), .{ .lo = sh, .hi = sh }), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                    return;
                }
            }
            if (ka != null and @as(u32, @truncate(ka.?)) == 0) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            buf.zmask[i] = u32_mask;
            _ = st.ivs.set(buf, i, ivUdiv(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .sdiv32 => {
            if (kb) |dv| {
                const d: u32 = @truncate(dv);
                if (d == 0) {
                    setK32(buf, i, 0);
                    st.any_k32 = @intCast(i);
                    st.zero32 = @intCast(i);
                    return;
                }
                if (ka) |av| {
                    const a: u32 = @truncate(av);
                    const sa: i32 = @bitCast(a);
                    const sd: i32 = @bitCast(d);
                    const res: u32 = if (sd == -1) 0 -% a else @bitCast(@divTrunc(sa, sd));
                    setK32(buf, i, res);
                    st.any_k32 = @intCast(i);
                    if (res == 0) st.zero32 = @intCast(i);
                    return;
                }
                if (d == 1) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                    st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                    return;
                }
            }
            if (ka != null and @as(u32, @truncate(ka.?)) == 0) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            buf.zmask[i] = u32_mask;
            _ = st.ivs.set(buf, i, ivSdiv(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b), true), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .clz32 => {
            if (ka) |v| {
                const r: u32 = @clz(@as(u32, @truncate(v)));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            buf.zmask[i] = 0x3f;
            _ = st.ivs.set(buf, i, ivClz32(st.ivs.get32(buf, inst.a)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .ctz32 => {
            if (ka) |v| {
                const r: u32 = @ctz(@as(u32, @truncate(v)));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            buf.zmask[i] = 0x3f;
            _ = st.ivs.set(buf, i, ivCtz32(st.ivs.get32(buf, inst.a), buf.zmask[inst.a]), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .clz64 => {
            if (ka) |v| {
                const r: u64 = @clz(v);
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            }
            // AArch64 `RBIT Xd, Xn; CLZ Xm, Xd` -> single native Wasm `i64.ctz`!
            const src = buf.insts[inst.a];
            if (src.op == .rev1 and src.aux == 0 and !src.fl.w32) {
                inst.op = .ctz64;
                inst.a = src.a;
                buf.zmask[i] = 0x7f;
                _ = st.ivs.set(buf, i, ivCtz64(st.ivs.get(buf, inst.a), buf.zmask[inst.a]), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
                return;
            }
            buf.zmask[i] = 0x7f;
            _ = st.ivs.set(buf, i, ivClz64(st.ivs.get(buf, inst.a)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .ctz64 => {
            if (ka) |v| {
                const r: u64 = @ctz(v);
                setK64(buf, i, r);
                st.any_k64 = @intCast(i);
                if (r == 0) st.zero64 = @intCast(i);
                return;
            }
            buf.zmask[i] = 0x7f;
            _ = st.ivs.set(buf, i, ivCtz64(st.ivs.get(buf, inst.a), buf.zmask[inst.a]), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .eqz32 => {
            const ia = st.ivs.get32(buf, inst.a);
            if (ia.lo >= 1) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            if (ia.hi == 0) {
                setK32(buf, i, 1);
                st.any_k32 = @intCast(i);
                return;
            }
            foldEqz32(buf, alias, &st.ivs, i);
            if (buf.insts[i].op == .k32) {
                st.any_k32 = @intCast(i);
                if (IrBuf.k32Val(buf.insts[i]) == 0) st.zero32 = @intCast(i);
            }
            return;
        },
        else => unreachable,
    }
}

noinline fn fwdEqz64Cmp32(st: *FwdState, i: usize, ka: ?u64, kb: ?u64) void {
    const buf = st.buf;
    const alias = &buf.loc;
    const inst = &buf.insts[i];
    switch (inst.op) {
        .eqz64 => {
            if (ka) |v| {
                const bit: u32 = @intFromBool(v == 0);
                setK32(buf, i, bit);
                st.any_k32 = @intCast(i);
                if (bit == 0) st.zero32 = @intCast(i);
                return;
            }
            const ia = st.ivs.get(buf, inst.a);
            if (ia.lo >= 1) {
                setK32(buf, i, 0);
                st.any_k32 = @intCast(i);
                st.zero32 = @intCast(i);
                return;
            }
            if (ia.hi == 0) {
                setK32(buf, i, 1);
                st.any_k32 = @intCast(i);
                return;
            }
            // eqz64(zext32(x)) / eqz64(sext32(x)) -> eqz32(x) (and immediately run foldEqz32!)
            const src = buf.insts[inst.a];
            if (src.op == .zext32 or src.op == .sext32) {
                inst.op = .eqz32;
                inst.a = src.a;
                buf.uses[inst.a] +|= 1;
                foldEqz32(buf, alias, &st.ivs, i);
                return;
            }
            // eqz64(sub64(0, x)) -> eqz64(x); eqz64(sub64(a, b)) / eqz64(xor64(a, b)) -> cmp64(eq, a, b)
            if (src.op == .sub64) {
                if (buf.constVal(src.a) == 0) {
                    inst.a = src.b;
                    buf.uses[inst.a] +|= 1;
                    buf.zmask[i] = 1;
                    return;
                }
                inst.op = .cmp64;
                inst.aux = @intFromEnum(Cmp.eq);
                inst.a = src.a;
                inst.b = src.b;
                buf.uses[inst.a] +|= 1;
                buf.uses[inst.b] +|= 1;
                buf.zmask[i] = 1;
                return;
            }
            if (src.op == .xor64) {
                inst.op = .cmp64;
                inst.aux = @intFromEnum(Cmp.eq);
                inst.a = src.a;
                inst.b = src.b;
                buf.uses[inst.a] +|= 1;
                buf.uses[inst.b] +|= 1;
                buf.zmask[i] = 1;
                return;
            }
            if (src.op == .add64 and buf.uses[inst.a] == 1 and canMutateConst(buf, src.b) and buf.n_imm < ir_mod.max_imm) {
                if (buf.constVal(src.b)) |kv| {
                    buf.insts[inst.a].op = .nop;
                    setK64(buf, src.b, 0 -% kv);
                    inst.op = .cmp64;
                    inst.aux = @intFromEnum(Cmp.eq);
                    inst.a = src.a;
                    inst.b = src.b;
                    buf.uses[inst.a] +|= 1;
                    buf.zmask[i] = 1;
                    return;
                }
            }
            // eqz64(and64(shr_u64(x, s), m)) -> eqz64(and64(x, m << s)) (or cmp64(.ge_s, x, 0) / k32(1))
            // eqz64(and64(x, 1 << 63)) -> cmp64(.ge_s, x, 0)
            if (src.op == .and64 and buf.uses[inst.a] == 1 and canMutateConst(buf, src.b) and buf.n_imm < ir_mod.max_imm) {
                if (buf.constVal(src.b)) |mv| {
                    const inner = buf.insts[src.a];
                    if (inner.op == .shr_u64) {
                        if (buf.constVal(inner.b)) |sv| {
                            const s: u6 = @intCast(sv & 63);
                            const sm: u64 = mv << s;
                            if (sm == 0) {
                                setK32(buf, i, 1);
                                st.any_k32 = @intCast(i);
                                return;
                            } else if (sm == (@as(u64, 1) << 63)) {
                                buf.insts[inst.a].op = .nop;
                                setK64(buf, src.b, 0);
                                st.zero64 = src.b;
                                inst.op = .cmp64;
                                inst.aux = @intFromEnum(Cmp.ge_s);
                                inst.a = inner.a;
                                inst.b = src.b;
                                buf.uses[inst.a] +|= 1;
                                buf.zmask[i] = 1;
                                return;
                            } else {
                                setK64(buf, src.b, sm);
                                buf.insts[inst.a].a = inner.a;
                                buf.uses[inner.a] +|= 1;
                                buf.zmask[inst.a] = buf.zmask[inner.a] & sm;
                                st.ivs.s.idx[inst.a] = no_iv;
                                if (buf.zmask[inst.a] == 0) {
                                    setK32(buf, i, 1);
                                    st.any_k32 = @intCast(i);
                                    return;
                                }
                            }
                        }
                    } else if (mv == (@as(u64, 1) << 63)) {
                        buf.insts[inst.a].op = .nop;
                        setK64(buf, src.b, 0);
                        st.zero64 = src.b;
                        inst.op = .cmp64;
                        inst.aux = @intFromEnum(Cmp.ge_s);
                        inst.a = src.a;
                        inst.b = src.b;
                        buf.uses[inst.a] +|= 1;
                        buf.zmask[i] = 1;
                        return;
                    }
                }
            }
            // eqz64(shr_u64(x, s)) -> cmp64(.ge_s, x, 0) (s==63) or cmp64(.lt_u, x, 1 << s)
            if (src.op == .shr_u64 and buf.uses[inst.a] == 1 and canMutateConst(buf, src.b) and buf.n_imm < ir_mod.max_imm) {
                if (buf.constVal(src.b)) |sv| {
                    const s: u6 = @intCast(sv & 63);
                    buf.insts[inst.a].op = .nop;
                    if (s == 63) {
                        setK64(buf, src.b, 0);
                        st.zero64 = src.b;
                        inst.aux = @intFromEnum(Cmp.ge_s);
                    } else {
                        setK64(buf, src.b, @as(u64, 1) << s);
                        inst.aux = @intFromEnum(Cmp.lt_u);
                    }
                    inst.op = .cmp64;
                    inst.a = src.a;
                    inst.b = src.b;
                    buf.uses[inst.a] +|= 1;
                    buf.zmask[i] = 1;
                    return;
                }
            }
            buf.zmask[i] = 1;
            return;
        },
        .cmp32 => {
            if (ka != null and kb != null) {
                const r: u32 = @bitCast(evalCmp32(@enumFromInt(inst.aux), @truncate(ka.?), @truncate(kb.?)));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            var cc32: Cmp = @enumFromInt(inst.aux);
            // Reflexive comparison: `x cc x` is compile-time constant!
            if (inst.a == inst.b) {
                const eq_true = switch (cc32) {
                    .eq, .le_s, .le_u, .ge_s, .ge_u => true,
                    else => false,
                };
                const r: u32 = @intFromBool(eq_true);
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if (evalCmpInterval(cc32, st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b), true)) |bit| {
                setK32(buf, i, bit);
                st.any_k32 = @intCast(i);
                if (bit == 0) st.zero32 = @intCast(i);
                return;
            }
            if (kb) |kv| {
                const k32: u32 = @truncate(kv);
                const zm32: u32 = @truncate(buf.zmask[inst.a]);
                // Exact zmask constant-compare folds!
                if (cc32 == .eq and (k32 & ~zm32) != 0) {
                    setK32(buf, i, 0);
                    st.any_k32 = @intCast(i);
                    st.zero32 = @intCast(i);
                    return;
                }
                if (cc32 == .ne and (k32 & ~zm32) != 0) {
                    setK32(buf, i, 1);
                    st.any_k32 = @intCast(i);
                    return;
                }
                if (cc32 == .lt_u and (k32 == 0 or zm32 < k32)) {
                    const r: u32 = @intFromBool(k32 != 0);
                    setK32(buf, i, r);
                    st.any_k32 = @intCast(i);
                    if (r == 0) st.zero32 = @intCast(i);
                    return;
                }
                if (cc32 == .ge_u and (k32 == 0 or zm32 < k32)) {
                    const r: u32 = @intFromBool(k32 == 0);
                    setK32(buf, i, r);
                    st.any_k32 = @intCast(i);
                    if (r == 0) st.zero32 = @intCast(i);
                    return;
                }
                if (cc32 == .gt_u and zm32 <= k32) {
                    setK32(buf, i, 0);
                    st.any_k32 = @intCast(i);
                    st.zero32 = @intCast(i);
                    return;
                }
                if (cc32 == .le_u and zm32 <= k32) {
                    setK32(buf, i, 1);
                    st.any_k32 = @intCast(i);
                    return;
                }
                if (cc32 == .gt_u and k32 == 0) {
                    cc32 = .ne;
                    inst.aux = @intFromEnum(Cmp.ne);
                }
                if ((cc32 == .eq and k32 == 0) or (cc32 == .le_u and k32 == 0) or (cc32 == .lt_u and k32 == 1)) {
                    inst.op = .eqz32;
                    inst.b = no_val;
                    inst.aux = 0;
                    foldEqz32(buf, alias, &st.ivs, i);
                    return;
                }
                if (cc32 == .ge_u and k32 == 1 and canMutateConst(buf, inst.b)) {
                    setK32(buf, inst.b, 0);
                    cc32 = .ne;
                    inst.aux = @intFromEnum(Cmp.ne);
                }
                // Boolean operand (0/1) folds!
                if ((zm32 & ~@as(u32, 1)) == 0) {
                    if ((cc32 == .ne and k32 == 0) or (cc32 == .eq and k32 == 1) or (cc32 == .ge_u and k32 == 1)) {
                        alias[i] = inst.a;
                        inst.op = .nop;
                        buf.zmask[i] = 1;
                        st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                        return;
                    }
                    if (cc32 == .ne and k32 == 1) {
                        inst.op = .eqz32;
                        inst.b = no_val;
                        inst.aux = 0;
                        foldEqz32(buf, alias, &st.ivs, i);
                        return;
                    }
                }
            }
            // cmp32(ne, sub32/xor32/and32(shr_u32)/shr_u32, 0) & cmp32(eq/ne, add32/sub32/xor32(x, k1), k2)
            if (cc32 == .ne and kb != null and @as(u32, @truncate(kb.?)) == 0) {
                const sa = buf.insts[inst.a];
                if (sa.op == .sub32) {
                    if (buf.constVal(sa.a) != null and @as(u32, @truncate(buf.constVal(sa.a).?)) == 0) {
                        inst.a = sa.b;
                        buf.uses[inst.a] +|= 1;
                        buf.zmask[i] = 1;
                        return;
                    }
                    inst.a = sa.a;
                    inst.b = sa.b;
                    buf.uses[inst.a] +|= 1;
                    buf.uses[inst.b] +|= 1;
                    buf.zmask[i] = 1;
                    return;
                } else if (sa.op == .xor32) {
                    inst.a = sa.a;
                    inst.b = sa.b;
                    buf.uses[inst.a] +|= 1;
                    buf.uses[inst.b] +|= 1;
                    buf.zmask[i] = 1;
                    return;
                } else if (sa.op == .and32 and buf.uses[inst.a] == 1 and canMutateConst(buf, sa.b)) {
                    if (buf.constVal(sa.b)) |mv| {
                        const m32: u32 = @truncate(mv);
                        const inner = buf.insts[sa.a];
                        if (inner.op == .shr_u32) {
                            if (buf.constVal(inner.b)) |sv| {
                                const s: u5 = @intCast(sv & 31);
                                const sm: u32 = m32 << s;
                                if (sm == 0) {
                                    setK32(buf, i, 0);
                                    st.any_k32 = @intCast(i);
                                    st.zero32 = @intCast(i);
                                    return;
                                } else if (sm == 0x8000_0000) {
                                    buf.insts[inst.a].op = .nop;
                                    inst.aux = @intFromEnum(Cmp.lt_s);
                                    inst.a = inner.a;
                                    buf.uses[inst.a] +|= 1;
                                    buf.zmask[i] = 1;
                                    return;
                                } else {
                                    setK32(buf, sa.b, sm);
                                    buf.insts[inst.a].a = inner.a;
                                    buf.uses[inner.a] +|= 1;
                                    buf.zmask[inst.a] = (buf.zmask[inner.a] & sm) & u32_mask;
                                    st.ivs.s.idx[inst.a] = no_iv;
                                    if (buf.zmask[inst.a] == 0) {
                                        setK32(buf, i, 0);
                                        st.any_k32 = @intCast(i);
                                        st.zero32 = @intCast(i);
                                        return;
                                    }
                                }
                            }
                        } else if (m32 == 0x8000_0000) {
                            buf.insts[inst.a].op = .nop;
                            inst.aux = @intFromEnum(Cmp.lt_s);
                            inst.a = sa.a;
                            buf.uses[inst.a] +|= 1;
                            buf.zmask[i] = 1;
                            return;
                        }
                    }
                } else if (sa.op == .shr_u32 and canMutateConst(buf, inst.b)) {
                    if (buf.constVal(sa.b)) |sv| {
                        const s: u5 = @intCast(sv & 31);
                        inst.a = sa.a;
                        buf.uses[inst.a] +|= 1;
                        if (s == 31) {
                            inst.aux = @intFromEnum(Cmp.lt_s);
                        } else {
                            inst.aux = @intFromEnum(Cmp.ge_u);
                            setK32(buf, inst.b, @as(u32, 1) << s);
                        }
                        buf.zmask[i] = 1;
                        return;
                    }
                }
            }
            if ((cc32 == .eq or cc32 == .ne) and kb != null and canMutateConst(buf, inst.b)) {
                const sa = buf.insts[inst.a];
                if (sa.op == .add32 or sa.op == .sub32 or sa.op == .xor32) {
                    if (buf.constVal(sa.b)) |k1| {
                        const k2u: u32 = @truncate(kb.?);
                        const k1u: u32 = @truncate(k1);
                        const nk: u32 = switch (sa.op) {
                            .add32 => k2u -% k1u,
                            .sub32 => k2u +% k1u,
                            else => k2u ^ k1u,
                        };
                        inst.a = sa.a;
                        buf.uses[inst.a] +|= 1;
                        if (nk == 0 and cc32 == .eq) {
                            inst.op = .eqz32;
                            inst.b = no_val;
                            inst.aux = 0;
                            foldEqz32(buf, alias, &st.ivs, i);
                        } else {
                            setK32(buf, inst.b, nk);
                            buf.zmask[i] = 1;
                        }
                        return;
                    }
                }
            }
            // cmp32(cc, wrap32(ax), wrap32(bx) or k32) -> cmp64(cc, ax, bx/k64) when already zero-extended!
            // Skip `ne 0` (pushCond drops `i32.const 0; i32.ne` to 2 ops vs 3 ops for `i64.ne 0`).
            {
                const sa = buf.insts[inst.a];
                const sb = buf.insts[inst.b];
                const lim: u64 = switch (cc32) {
                    .eq, .ne, .lt_u, .le_u, .gt_u, .ge_u => u32_mask,
                    .lt_s, .le_s, .gt_s, .ge_s => 0x7fff_ffff,
                };
                if (sa.op == .wrap32 and sb.op == .wrap32 and buf.zmask[sa.a] <= lim and buf.zmask[sb.a] <= lim) {
                    inst.op = .cmp64;
                    inst.a = sa.a;
                    inst.b = sb.a;
                    buf.uses[inst.a] +|= 1;
                    buf.uses[inst.b] +|= 1;
                } else if (sa.op == .wrap32 and kb != null and !(cc32 == .ne and @as(u32, @truncate(kb.?)) == 0) and buf.zmask[sa.a] <= lim and (@as(u32, @truncate(kb.?)) <= lim) and canMutateConst(buf, inst.b) and buf.n_imm < ir_mod.max_imm) {
                    setK64(buf, inst.b, @as(u32, @truncate(kb.?)));
                    inst.op = .cmp64;
                    inst.a = sa.a;
                    buf.uses[inst.a] +|= 1;
                }
            }
            buf.zmask[i] = 1;
            return;
        },
        else => unreachable,
    }
}

noinline fn fwdCmp64(st: *FwdState, i: usize, ka: ?u64, kb: ?u64) void {
    const buf = st.buf;
    const alias = &buf.loc;
    const inst = &buf.insts[i];
    switch (inst.op) {
        .cmp64 => {
            if (ka != null and kb != null) {
                const r: u32 = @bitCast(evalCmp64(@enumFromInt(inst.aux), ka.?, kb.?));
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            var cc: Cmp = @enumFromInt(inst.aux);
            if (inst.a == inst.b) {
                const eq_true = switch (cc) {
                    .eq, .le_s, .le_u, .ge_s, .ge_u => true,
                    else => false,
                };
                const r: u32 = @intFromBool(eq_true);
                setK32(buf, i, r);
                st.any_k32 = @intCast(i);
                if (r == 0) st.zero32 = @intCast(i);
                return;
            }
            if (evalCmpInterval(cc, st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b), false)) |bit| {
                setK32(buf, i, bit);
                st.any_k32 = @intCast(i);
                if (bit == 0) st.zero32 = @intCast(i);
                return;
            }
            const sa = buf.insts[inst.a];
            if (kb) |kv| {
                const zma = buf.zmask[inst.a];
                if (cc == .eq and (kv & ~zma) != 0) {
                    setK32(buf, i, 0);
                    st.any_k32 = @intCast(i);
                    st.zero32 = @intCast(i);
                    return;
                }
                if (cc == .ne and (kv & ~zma) != 0) {
                    setK32(buf, i, 1);
                    st.any_k32 = @intCast(i);
                    return;
                }
                if (cc == .lt_u and (kv == 0 or zma < kv)) {
                    const r: u32 = @intFromBool(kv != 0);
                    setK32(buf, i, r);
                    st.any_k32 = @intCast(i);
                    if (r == 0) st.zero32 = @intCast(i);
                    return;
                }
                if (cc == .ge_u and (kv == 0 or zma < kv)) {
                    const r: u32 = @intFromBool(kv == 0);
                    setK32(buf, i, r);
                    st.any_k32 = @intCast(i);
                    if (r == 0) st.zero32 = @intCast(i);
                    return;
                }
                if (cc == .gt_u and zma <= kv) {
                    setK32(buf, i, 0);
                    st.any_k32 = @intCast(i);
                    st.zero32 = @intCast(i);
                    return;
                }
                if (cc == .le_u and zma <= kv) {
                    setK32(buf, i, 1);
                    st.any_k32 = @intCast(i);
                    return;
                }
                if (cc == .gt_u and kv == 0) {
                    cc = .ne;
                    inst.aux = @intFromEnum(Cmp.ne);
                }
                // cmp64(eq/le_u 0 or lt_u 1) -> eqz64(x) (or eqz32(a) when x = zext32/sext32(a))
                if ((cc == .eq and kv == 0) or (cc == .le_u and kv == 0) or (cc == .lt_u and kv == 1)) {
                    if (sa.op == .zext32 or sa.op == .sext32) {
                        inst.op = .eqz32;
                        inst.a = sa.a;
                        inst.b = no_val;
                        inst.aux = 0;
                        buf.uses[inst.a] +|= 1;
                        foldEqz32(buf, alias, &st.ivs, i);
                    } else {
                        inst.op = .eqz64;
                        inst.b = no_val;
                        inst.aux = 0;
                        buf.zmask[i] = 1;
                    }
                    return;
                }
                if (cc == .ge_u and kv == 1 and canMutateConst(buf, inst.b)) {
                    setK64(buf, inst.b, 0);
                    cc = .ne;
                    inst.aux = @intFromEnum(Cmp.ne);
                }
            }
            // cmp64(ne, sub64/xor64/and64(shr_u64)/shr_u64, 0) & cmp64(eq/ne, add64/sub64/xor64(x, k1), k2)
            if (cc == .ne and kb != null and kb.? == 0) {
                if (sa.op == .sub64) {
                    if (buf.constVal(sa.a) == 0) {
                        inst.a = sa.b;
                        buf.uses[inst.a] +|= 1;
                        buf.zmask[i] = 1;
                        return;
                    }
                    inst.a = sa.a;
                    inst.b = sa.b;
                    buf.uses[inst.a] +|= 1;
                    buf.uses[inst.b] +|= 1;
                    buf.zmask[i] = 1;
                    return;
                } else if (sa.op == .xor64) {
                    inst.a = sa.a;
                    inst.b = sa.b;
                    buf.uses[inst.a] +|= 1;
                    buf.uses[inst.b] +|= 1;
                    buf.zmask[i] = 1;
                    return;
                } else if (sa.op == .and64 and buf.uses[inst.a] == 1 and canMutateConst(buf, sa.b) and buf.n_imm < ir_mod.max_imm) {
                    if (buf.constVal(sa.b)) |mv| {
                        const inner = buf.insts[sa.a];
                        if (inner.op == .shr_u64) {
                            if (buf.constVal(inner.b)) |sv| {
                                const s: u6 = @intCast(sv & 63);
                                const sm: u64 = mv << s;
                                if (sm == 0) {
                                    setK32(buf, i, 0);
                                    st.any_k32 = @intCast(i);
                                    st.zero32 = @intCast(i);
                                    return;
                                } else if (sm == (@as(u64, 1) << 63)) {
                                    buf.insts[inst.a].op = .nop;
                                    inst.aux = @intFromEnum(Cmp.lt_s);
                                    inst.a = inner.a;
                                    buf.uses[inst.a] +|= 1;
                                    buf.zmask[i] = 1;
                                    return;
                                } else {
                                    setK64(buf, sa.b, sm);
                                    buf.insts[inst.a].a = inner.a;
                                    buf.uses[inner.a] +|= 1;
                                    buf.zmask[inst.a] = buf.zmask[inner.a] & sm;
                                    st.ivs.s.idx[inst.a] = no_iv;
                                    if (buf.zmask[inst.a] == 0) {
                                        setK32(buf, i, 0);
                                        st.any_k32 = @intCast(i);
                                        st.zero32 = @intCast(i);
                                        return;
                                    }
                                }
                            }
                        } else if (mv == (@as(u64, 1) << 63)) {
                            buf.insts[inst.a].op = .nop;
                            inst.aux = @intFromEnum(Cmp.lt_s);
                            inst.a = sa.a;
                            buf.uses[inst.a] +|= 1;
                            buf.zmask[i] = 1;
                            return;
                        }
                    }
                } else if (sa.op == .shr_u64 and canMutateConst(buf, inst.b) and buf.n_imm < ir_mod.max_imm) {
                    if (buf.constVal(sa.b)) |sv| {
                        const s: u6 = @intCast(sv & 63);
                        inst.a = sa.a;
                        buf.uses[inst.a] +|= 1;
                        if (s == 63) {
                            inst.aux = @intFromEnum(Cmp.lt_s);
                        } else {
                            inst.aux = @intFromEnum(Cmp.ge_u);
                            setK64(buf, inst.b, @as(u64, 1) << s);
                        }
                        buf.zmask[i] = 1;
                        return;
                    }
                }
            }
            if ((cc == .eq or cc == .ne) and kb != null and canMutateConst(buf, inst.b) and buf.n_imm < ir_mod.max_imm) {
                if (sa.op == .add64 or sa.op == .sub64 or sa.op == .xor64) {
                    if (buf.constVal(sa.b)) |k1| {
                        const nk = switch (sa.op) {
                            .add64 => kb.? -% k1,
                            .sub64 => kb.? +% k1,
                            else => kb.? ^ k1,
                        };
                        inst.a = sa.a;
                        buf.uses[inst.a] +|= 1;
                        if (nk == 0 and cc == .eq) {
                            inst.op = .eqz64;
                            inst.b = no_val;
                            inst.aux = 0;
                        } else {
                            setK64(buf, inst.b, nk);
                        }
                        buf.zmask[i] = 1;
                        return;
                    }
                }
            }
            // cmp64(eq/ne/unsigned, zext32(a), zext32(b) or k64<=u32_mask) -> cmp32
            const sb = buf.insts[inst.b];
            if (sa.op == .zext32 and sb.op == .zext32) {
                switch (cc) {
                    .eq, .ne, .lt_u, .le_u, .gt_u, .ge_u => {
                        inst.op = .cmp32;
                        inst.a = sa.a;
                        inst.b = sb.a;
                        buf.uses[inst.a] +|= 1;
                        buf.uses[inst.b] +|= 1;
                    },
                    else => {},
                }
            } else if (sa.op == .zext32 and kb != null and kb.? <= u32_mask and canMutateConst(buf, inst.b)) {
                switch (cc) {
                    .eq, .ne, .lt_u, .le_u, .gt_u, .ge_u => {
                        const k32: u32 = @truncate(kb.?);
                        const zm32: u32 = @truncate(buf.zmask[sa.a]);
                        if ((zm32 & ~@as(u32, 1)) == 0 and ((cc == .ne and k32 == 0) or (cc == .eq and k32 == 1))) {
                            alias[i] = sa.a;
                            inst.op = .nop;
                            buf.zmask[i] = 1;
                            st.ivs.s.idx[i] = st.ivs.s.idx[sa.a];
                            return;
                        }
                        setK32(buf, inst.b, k32);
                        inst.op = .cmp32;
                        inst.a = sa.a;
                        buf.uses[inst.a] +|= 1;
                    },
                    else => {},
                }
            } else if (sa.op == .sext32 and sb.op == .sext32) {
                switch (cc) {
                    .eq, .ne, .lt_s, .le_s, .gt_s, .ge_s => {
                        inst.op = .cmp32;
                        inst.a = sa.a;
                        inst.b = sb.a;
                        buf.uses[inst.a] +|= 1;
                        buf.uses[inst.b] +|= 1;
                    },
                    else => {},
                }
            } else if (sa.op == .sext32 and kb != null and canMutateConst(buf, inst.b)) {
                const ks: i64 = @bitCast(kb.?);
                if (ks >= std.math.minInt(i32) and ks <= std.math.maxInt(i32)) {
                    switch (cc) {
                        .eq, .ne, .lt_s, .le_s, .gt_s, .ge_s => {
                            setK32(buf, inst.b, @truncate(kb.?));
                            inst.op = .cmp32;
                            inst.a = sa.a;
                            buf.uses[inst.a] +|= 1;
                        },
                        else => {},
                    }
                }
            }
            buf.zmask[i] = 1;
            return;
        },
        else => unreachable,
    }
}

noinline fn fwdSelMisc(st: *FwdState, i: usize, ka: ?u64, kb: ?u64) void {
    const buf = st.buf;
    const alias = &buf.loc;
    const inst = &buf.insts[i];
    _ = kb;
    switch (inst.op) {
        .sel32 => {
            if (inst.a == inst.b) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (buf.constVal(inst.c)) |kc| {
                const pick = if (@as(u32, @truncate(kc)) != 0) inst.a else inst.b;
                alias[i] = pick;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[pick] & u32_mask;
                st.ivs.s.idx[i] = st.ivs.s.idx[pick];
                return;
            }
            // sel32(a, b, eqz32(x)) -> sel32(b, a, x) (drops i32.eqz!)
            if (buf.insts[inst.c].op == .eqz32) {
                const tmp = inst.a;
                inst.a = inst.b;
                inst.b = tmp;
                inst.c = buf.insts[inst.c].a;
                buf.uses[inst.c] +|= 1;
            }
            // sel32(1, 0, c) -> c; sel32(0, 1, c) -> eqz32(c) (folded!);
            // sel32(-1, 0, c) -> sub32(0, c); sel32(0, -1, c) -> add32(c, -1) when c is boolean (0/1)
            if ((buf.zmask[inst.c] & ~@as(u64, 1)) == 0) {
                const cka = buf.constVal(inst.a);
                const ckb = buf.constVal(inst.b);
                if (cka != null and ckb != null) {
                    const va: u32 = @truncate(cka.?);
                    const vb: u32 = @truncate(ckb.?);
                    if (va == 1 and vb == 0) {
                        alias[i] = inst.c;
                        inst.op = .nop;
                        buf.zmask[i] = 1;
                        st.ivs.s.idx[i] = st.ivs.s.idx[inst.c];
                        return;
                    }
                    if (va == 0 and vb == 1) {
                        inst.op = .eqz32;
                        inst.a = inst.c;
                        inst.b = no_val;
                        inst.c = no_val;
                        foldEqz32(buf, alias, &st.ivs, i);
                        return;
                    }
                    if (va == 0xffff_ffff and vb == 0) {
                        inst.op = .sub32;
                        inst.a = inst.b;
                        inst.b = inst.c;
                        inst.c = no_val;
                        buf.zmask[i] = u32_mask;
                        return;
                    }
                    if (va == 0 and vb == 0xffff_ffff) {
                        inst.op = .add32;
                        inst.a = inst.c;
                        inst.c = no_val;
                        buf.zmask[i] = u32_mask;
                        return;
                    }
                }
            }
            buf.zmask[i] = (buf.zmask[inst.a] | buf.zmask[inst.b]) & u32_mask;
            _ = st.ivs.set(buf, i, ivSel(st.ivs.get32(buf, inst.a), st.ivs.get32(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .sel64 => {
            if (inst.a == inst.b) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                st.ivs.s.idx[i] = st.ivs.s.idx[inst.a];
                return;
            }
            if (buf.constVal(inst.c)) |kc| {
                const pick = if (@as(u32, @truncate(kc)) != 0) inst.a else inst.b;
                alias[i] = pick;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[pick];
                st.ivs.s.idx[i] = st.ivs.s.idx[pick];
                return;
            }
            // sel64(a, b, eqz32(x)) -> sel64(b, a, x) (drops i32.eqz!)
            if (buf.insts[inst.c].op == .eqz32) {
                const tmp = inst.a;
                inst.a = inst.b;
                inst.b = tmp;
                inst.c = buf.insts[inst.c].a;
                buf.uses[inst.c] +|= 1;
            }
            // sel64(1, 0, c) -> zext32(c); sel64(0, 1, single_use_cmp/tc) -> zext32(inverted) when c is 0/1
            if ((buf.zmask[inst.c] & ~@as(u64, 1)) == 0) {
                const cka = buf.constVal(inst.a);
                const ckb = buf.constVal(inst.b);
                if (cka != null and ckb != null) {
                    if (cka.? == 1 and ckb.? == 0) {
                        inst.op = .zext32;
                        inst.a = inst.c;
                        inst.b = no_val;
                        inst.c = no_val;
                        buf.zmask[i] = 1;
                        return;
                    }
                    if (cka.? == 0 and ckb.? == 1 and buf.uses[inst.c] == 1) {
                        const ci = &buf.insts[inst.c];
                        if (ci.op == .cmp32 or ci.op == .cmp64) {
                            ci.aux = @intFromEnum(@as(Cmp, @enumFromInt(ci.aux)).invert());
                            inst.op = .zext32;
                            inst.a = inst.c;
                            inst.b = no_val;
                            inst.c = no_val;
                            buf.zmask[i] = 1;
                            return;
                        } else if (ci.op == .test_cond) {
                            ci.aux16 = ~ci.aux16;
                            inst.op = .zext32;
                            inst.a = inst.c;
                            inst.b = no_val;
                            inst.c = no_val;
                            buf.zmask[i] = 1;
                            return;
                        }
                    }
                }
            }
            buf.zmask[i] = buf.zmask[inst.a] | buf.zmask[inst.b];
            _ = st.ivs.set(buf, i, ivSel(st.ivs.get(buf, inst.a), st.ivs.get(buf, inst.b)), true, &st.zero32, &st.zero64, &st.any_k32, &st.any_k64);
            return;
        },
        .flags_sub => {
            _ = tryFoldFlagsSubSelf(buf, i, st.any_k32, st.any_k64, true);
            return;
        },
        .flags_ccmp => {
            if (ka) |kc| {
                if (@as(u32, @truncate(kc)) != 0) {
                    alias[i] = inst.b;
                    inst.op = .nop;
                    return;
                }
            }
            return;
        },
        .rev1 => {
            buf.zmask[i] = if (inst.fl.w32) u32_mask else u64_all;
            return;
        },
        .test_cond => {
            if (evalFlags(buf, inst.a)) |nzcv| {
                const bit: u32 = (inst.aux16 >> @intCast((nzcv >> 28) & 15)) & 1;
                setK32(buf, i, bit);
                st.any_k32 = @intCast(i);
                if (bit == 0) st.zero32 = @intCast(i);
                return;
            }
            buf.zmask[i] = 1;
            return;
        },
        .pack_nzcv => {
            if (evalFlags(buf, inst.a)) |nzcv| {
                setK64(buf, i, nzcv);
                st.any_k64 = @intCast(i);
                if (nzcv == 0) st.zero64 = @intCast(i);
                return;
            }
            while (buf.insts[inst.a].op == .flags_ccmp) {
                const cf = buf.insts[inst.a];
                if (buf.constVal(cf.a)) |kc| {
                    if (@as(u32, @truncate(kc)) != 0) {
                        inst.a = cf.b;
                        buf.uses[inst.a] +|= 1;
                        continue;
                    }
                }
                break;
            }
            buf.zmask[i] = 0xf000_0000;
            return;
        },
        .refund_jl => {
            if (ka) |kc| {
                if (@as(u32, @truncate(kc)) == 0) {
                    inst.op = .nop;
                    inst.fl.side_fx = false;
                    inst.fl.dead = true;
                    return;
                }
            }
            return;
        },
        else => unreachable,
    }
}

fn forward(buf: *IrBuf) void {
    const n: usize = buf.len;
    // Reuse `buf.loc` as the alias map during the forward pass (zero extra stack!).
    // Pre-count references into `buf.uses` (overwritten by `backward`) so we can
    // safely mutate single-use k64/k32 operands in place while preserving dominance.
    const alias = &buf.loc;
    for (0..n) |i| {
        alias[i] = @intCast(i);
        buf.zmask[i] = u64_all;
        buf.uses[i] = 0;
    }
    for (0..n) |i| {
        const inst = buf.insts[i];
        if (inst.fl.dead or inst.op == .nop) continue;
        if (IrBuf.hasA(inst.op) and inst.a != no_val) buf.uses[inst.a] +|= 1;
        if (IrBuf.hasB(inst.op) and inst.b != no_val) buf.uses[inst.b] +|= 1;
        if (IrBuf.hasC(inst.op) and inst.c != no_val) buf.uses[inst.c] +|= 1;
    }

    var st: FwdState = .{
        .buf = buf,
        .ivs = IvTable.init(&buf.iv, n),
    };

    // Track in-block architectural X/SP/TPIDR slot values for `set_x -> get_x`
    // forwarding (e.g. ADRP+ADD constant VA propagation) and redundant `set_x` removal.
    var slot_val: [36]Val = @splat(no_val);

    for (0..n) |i| {
        var inst = &buf.insts[i];
        if (inst.fl.dead or inst.op == .nop) continue;

        // 1. Follow aliases for operand inputs (single op_info byte load).
        const info0 = IrBuf.op_info[@intFromEnum(inst.op)];
        if ((info0 & IrBuf.op_has_a) != 0 and inst.a != no_val) {
            const na = alias[inst.a];
            if (na != inst.a) {
                buf.uses[na] +|= 1;
                inst.a = na;
            }
        }
        if ((info0 & IrBuf.op_has_b) != 0 and inst.b != no_val) {
            const nb = alias[inst.b];
            if (nb != inst.b) {
                buf.uses[nb] +|= 1;
                inst.b = nb;
            }
        }
        if ((info0 & IrBuf.op_has_c) != 0 and inst.c != no_val) {
            const nc = alias[inst.c];
            if (nc != inst.c) {
                buf.uses[nc] +|= 1;
                inst.c = nc;
            }
        }

        // Pre-lower `test_cond` over lazy flags (`flags_sub`, `flags_logic`, `flags_add`,
        // `flags_ccmp`) directly into native `cmp32`/`cmp64`/`eqz32`/`eqz64` so all
        // compare/zmask/GVN/treeification passes immediately optimize `CMP`/`CMN`/`TST`
        // consumers and drop `forbid_expr_tree` when flags die!
        if (inst.op == .test_cond) {
            if (fwdPreLowerTestCond(&st, i)) continue;
        }

        const info = IrBuf.op_info[@intFromEnum(inst.op)];
        var ka = if ((info & IrBuf.op_has_a) != 0) buf.constVal(inst.a) else null;
        var kb = if ((info & IrBuf.op_has_b) != 0) buf.constVal(inst.b) else null;

        // Canonicalize commutative binary ops so constants land in `b` and GVN matches `a op b == b op a`.
        if ((info & IrBuf.op_comm) != 0) {
            const a_const = ka != null;
            const b_const = kb != null;
            if ((a_const and !b_const) or (a_const == b_const and inst.a > inst.b)) {
                const tmp = inst.a;
                inst.a = inst.b;
                inst.b = tmp;
                const tk = ka;
                ka = kb;
                kb = tk;
            }
        }

        // Canonicalize `cmp32`/`cmp64` so a single constant operand always lands in `b`.
        if ((inst.op == .cmp32 or inst.op == .cmp64) and ka != null and kb == null) {
            const tmp = inst.a;
            inst.a = inst.b;
            inst.b = tmp;
            kb = ka;
            ka = null;
            inst.aux = @intFromEnum(@as(Cmp, @enumFromInt(inst.aux)).swap());
        }

        // 2. Simplify & constant-fold.

        switch (inst.op) {
            .get_x => {
                if (isTrackedXSlot(inst.aux) and slot_val[inst.aux] != no_val) {
                    const prev = slot_val[inst.aux];
                    alias[i] = prev;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[prev];
                    st.ivs.s.idx[i] = st.ivs.s.idx[prev];
                    continue;
                }
                buf.zmask[i] = switch (inst.aux16) {
                    8 => 0xff,
                    16 => 0xffff,
                    32 => u32_mask,
                    else => if (inst.fl.w32) u32_mask else u64_all,
                };
                if (isTrackedXSlot(inst.aux)) slot_val[inst.aux] = @intCast(i);
                continue;
            },
            .set_x => {
                if (!inst.fl.sub and isTrackedXSlot(inst.aux)) {
                    if (slot_val[inst.aux] == inst.a) {
                        inst.op = .nop;
                        inst.fl.side_fx = false;
                        inst.fl.dead = true;
                        continue;
                    }
                    slot_val[inst.aux] = inst.a;
                }
                continue;
            },
            .mem_load => {
                const sz = inst.aux16 & ir_mod.mem_sz_mask;
                const is_signed = (inst.aux16 & ir_mod.mem_signed) != 0;
                const is_w32m = (inst.aux16 & ir_mod.mem_w32_mask) != 0;
                buf.zmask[i] = if (is_signed)
                    (if (is_w32m) u32_mask else u64_all)
                else switch (sz) {
                    0 => 0xff,
                    1 => 0xffff,
                    2 => u32_mask,
                    else => u64_all,
                };
                continue;
            },
            .vextract_lane => {
                const elem = inst.aux & 3;
                buf.zmask[i] = if (inst.fl.signed)
                    (if (inst.fl.w32) u32_mask else u64_all)
                else switch (elem) {
                    0 => 0xff,
                    1 => 0xffff,
                    2 => u32_mask,
                    else => u64_all,
                };
                continue;
            },
            .mem_store => {
                if (!inst.fl.w32 and (inst.aux16 & ir_mod.mem_sz_mask) <= 2) {
                    const sb = buf.insts[inst.b];
                    if ((sb.op == .zext32 or sb.op == .sext32) and buf.uses[inst.b] == 1) {
                        inst.fl.w32 = true;
                        inst.b = sb.a;
                        buf.uses[inst.b] +|= 1;
                    }
                }
                continue;
            },
            .legacy_op => {
                if (inst.fl.clobber_all) {
                    for (0..36) |s| slot_val[s] = no_val;
                } else {
                    var wm = buf.op_wmask[inst.aux];
                    while (wm != 0) : (wm &= wm - 1) {
                        slot_val[@intCast(@ctz(wm))] = no_val;
                    }
                    if (inst.fl.signed) slot_val[O.tpidr_slot] = no_val;
                }
                continue;
            },
            .k32 => {
                const kv: u32 = @bitCast(IrBuf.k32Val(inst.*));
                buf.zmask[i] = kv;
                st.any_k32 = @intCast(i);
                if (kv == 0) st.zero32 = @intCast(i);
            },
            .k64 => {
                const kv = buf.immOf(inst.*);
                buf.zmask[i] = kv;
                st.any_k64 = @intCast(i);
                if (kv == 0) st.zero64 = @intCast(i);
            },
            .pc_rel => {
                buf.zmask[i] = u64_all;
            },
            .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64 => fwdExtWrap(&st, i, ka),
            .add64, .sub64, .mul64, .mulhu64, .and64, .or64, .xor64 => fwdAddMulBit64(&st, i, ka, kb),
            .shl64, .shr_u64, .shr_s64, .rotr64, .udiv64, .sdiv64 => fwdShiftDiv64(&st, i, ka, kb),
            .add32, .sub32, .mul32, .and32, .or32, .xor32 => fwdAddMulBit32(&st, i, ka, kb),
            .shl32, .shr_u32, .shr_s32, .rotr32, .udiv32, .sdiv32, .clz32, .ctz32, .clz64, .ctz64, .eqz32 => fwdShiftDivBitcnt32(&st, i, ka, kb),
            .eqz64, .cmp32 => fwdEqz64Cmp32(&st, i, ka, kb),
            .cmp64 => fwdCmp64(&st, i, ka, kb),
            .sel32, .sel64, .flags_sub, .flags_ccmp, .rev1, .test_cond, .pack_nzcv, .refund_jl => fwdSelMisc(&st, i, ka, kb),
            .side_exit => {
                if (ka) |kc| {
                    if (@as(u32, @truncate(kc)) == 0) {
                        // Never taken: eliminate side exit and any deferred cold set_x(fl.sub) right before it!
                        inst.op = .nop;
                        inst.fl.side_fx = false;
                        inst.fl.dead = true;
                        var p: usize = i;
                        while (p > 0) {
                            p -= 1;
                            if (buf.insts[p].op == .nop or buf.insts[p].fl.dead) continue;
                            if (buf.insts[p].op == .set_x and buf.insts[p].fl.sub) {
                                buf.insts[p].op = .nop;
                                buf.insts[p].fl.side_fx = false;
                                buf.insts[p].fl.dead = true;
                                continue;
                            }
                            break;
                        }
                        continue;
                    }
                    // Always taken: everything after this side exit is unreachable!
                    for (i + 1 .. n) |j| {
                        buf.insts[j].op = .nop;
                        buf.insts[j].fl.side_fx = false;
                        buf.insts[j].fl.dead = true;
                    }
                    break;
                } else {
                    // Dominating guard: on fallthrough (`i+1..n`), `inst.a == 0` holds!
                    refineSideExitFalse(&st.ivs, buf, inst.a, 4);
                }
            },
            else => {},
        }
    }
}

fn foldEqz32(buf: *IrBuf, alias: *[max_inst]u16, ivs: *IvTable, i: usize) void {
    var inst = &buf.insts[i];
    if (buf.constVal(inst.a)) |v| {
        setK32(buf, i, @intFromBool(@as(u32, @truncate(v)) == 0));
        return;
    }
    const ia = ivs.get32(buf, inst.a);
    if (ia.lo >= 1) {
        setK32(buf, i, 0);
        return;
    }
    if (ia.hi == 0) {
        setK32(buf, i, 1);
        return;
    }
    const src = buf.insts[inst.a];
    // eqz32(wrap32(x)) -> eqz64(x) when x is already zero-extended <= 32 bits!
    if (src.op == .wrap32 and buf.zmask[src.a] <= u32_mask) {
        inst.op = .eqz64;
        inst.a = src.a;
        buf.uses[inst.a] +|= 1;
        buf.zmask[i] = 1;
        return;
    }
    // eqz32(sub32(0, x)) -> eqz32(x); eqz32(sub32(a, b)) / eqz32(xor32(a, b)) -> cmp32(eq, a, b)
    if (src.op == .sub32) {
        if (buf.constVal(src.a) != null and @as(u32, @truncate(buf.constVal(src.a).?)) == 0) {
            inst.a = src.b;
            buf.uses[inst.a] +|= 1;
            buf.zmask[i] = 1;
            return;
        }
        inst.op = .cmp32;
        inst.aux = @intFromEnum(Cmp.eq);
        inst.a = src.a;
        inst.b = src.b;
        buf.uses[inst.a] +|= 1;
        buf.uses[inst.b] +|= 1;
        buf.zmask[i] = 1;
        return;
    }
    if (src.op == .xor32) {
        inst.op = .cmp32;
        inst.aux = @intFromEnum(Cmp.eq);
        inst.a = src.a;
        inst.b = src.b;
        buf.uses[inst.a] +|= 1;
        buf.uses[inst.b] +|= 1;
        buf.zmask[i] = 1;
        return;
    }
    if (src.op == .add32 and buf.uses[inst.a] == 1 and canMutateConst(buf, src.b)) {
        if (buf.constVal(src.b)) |kv| {
            buf.insts[inst.a].op = .nop;
            setK32(buf, src.b, 0 -% @as(u32, @truncate(kv)));
            inst.op = .cmp32;
            inst.aux = @intFromEnum(Cmp.eq);
            inst.a = src.a;
            inst.b = src.b;
            buf.uses[inst.a] +|= 1;
            buf.zmask[i] = 1;
            return;
        }
    }
    // eqz32(and32(shr_u32(x, s), m)) -> eqz32(and32(x, m << s)) (or cmp32(.ge_s, x, 0) / k32(1))
    // eqz32(and32(x, 0x8000_0000)) -> cmp32(.ge_s, x, 0)
    if (src.op == .and32 and buf.uses[inst.a] == 1 and canMutateConst(buf, src.b)) {
        if (buf.constVal(src.b)) |mv| {
            const m32: u32 = @truncate(mv);
            const inner = buf.insts[src.a];
            if (inner.op == .shr_u32) {
                if (buf.constVal(inner.b)) |sv| {
                    const s: u5 = @intCast(sv & 31);
                    const sm: u32 = m32 << s;
                    if (sm == 0) {
                        setK32(buf, i, 1);
                        return;
                    } else if (sm == 0x8000_0000) {
                        buf.insts[inst.a].op = .nop;
                        setK32(buf, src.b, 0);
                        inst.op = .cmp32;
                        inst.aux = @intFromEnum(Cmp.ge_s);
                        inst.a = inner.a;
                        inst.b = src.b;
                        buf.uses[inst.a] +|= 1;
                        buf.zmask[i] = 1;
                        return;
                    } else {
                        setK32(buf, src.b, sm);
                        buf.insts[inst.a].a = inner.a;
                        buf.uses[inner.a] +|= 1;
                        buf.zmask[inst.a] = (buf.zmask[inner.a] & sm) & u32_mask;
                        ivs.s.idx[inst.a] = no_iv;
                        if (buf.zmask[inst.a] == 0) {
                            setK32(buf, i, 1);
                            return;
                        }
                    }
                }
            } else if (m32 == 0x8000_0000) {
                buf.insts[inst.a].op = .nop;
                setK32(buf, src.b, 0);
                inst.op = .cmp32;
                inst.aux = @intFromEnum(Cmp.ge_s);
                inst.a = src.a;
                inst.b = src.b;
                buf.uses[inst.a] +|= 1;
                buf.zmask[i] = 1;
                return;
            }
        }
    }
    // eqz32(shr_u32(x, s)) -> cmp32(.ge_s, x, 0) (s==31) or cmp32(.lt_u, x, 1 << s)
    if (src.op == .shr_u32 and buf.uses[inst.a] == 1 and canMutateConst(buf, src.b)) {
        if (buf.constVal(src.b)) |sv| {
            const s: u5 = @intCast(sv & 31);
            buf.insts[inst.a].op = .nop;
            if (s == 31) {
                setK32(buf, src.b, 0);
                inst.aux = @intFromEnum(Cmp.ge_s);
            } else {
                setK32(buf, src.b, @as(u32, 1) << s);
                inst.aux = @intFromEnum(Cmp.lt_u);
            }
            inst.op = .cmp32;
            inst.a = src.a;
            inst.b = src.b;
            buf.uses[inst.a] +|= 1;
            buf.zmask[i] = 1;
            return;
        }
    }
    // eqz32(eqz32(x)) -> x when x is already boolean (0 or 1)!
    if (src.op == .eqz32 and (buf.zmask[src.a] & ~@as(u64, 1)) == 0) {
        alias[i] = src.a;
        inst.op = .nop;
        buf.zmask[i] = 1;
        return;
    }
    // eqz32(cmp32/cmp64(cc, a, b)) -> cmp32/cmp64(cc.invert(), a, b)
    if (src.op == .cmp32 or src.op == .cmp64) {
        inst.op = src.op;
        inst.aux = @intFromEnum(@as(Cmp, @enumFromInt(src.aux)).invert());
        inst.a = src.a;
        inst.b = src.b;
        buf.uses[inst.a] +|= 1;
        buf.uses[inst.b] +|= 1;
        buf.zmask[i] = 1;
        return;
    }
    // eqz32(test_cond(flags, mask)) -> test_cond(flags, ~mask)
    if (src.op == .test_cond) {
        const inv_mask: u16 = ~src.aux16;
        if (inv_mask == 0) {
            setK32(buf, i, 0);
            return;
        }
        inst.op = .test_cond;
        inst.a = src.a;
        inst.aux16 = inv_mask;
        buf.uses[inst.a] +|= 1;
        buf.zmask[i] = 1;
        return;
    }
    buf.zmask[i] = 1;
}

fn setK32(buf: *IrBuf, i: usize, v: u32) void {
    buf.insts[i] = .{
        .op = .k32,
        .ty = .i32,
        .a = @truncate(v),
        .b = @truncate(v >> 16),
    };
    buf.zmask[i] = v;
}

fn setK64(buf: *IrBuf, i: usize, v: u64) void {
    const idx = buf.addImm(v);
    buf.insts[i] = .{
        .op = .k64,
        .ty = .i64,
        .aux16 = idx,
    };
    buf.zmask[i] = v;
}

/// Linear Global Value Numbering / CSE pass over pure SSA instructions.
/// Uses a 256-slot direct-mapped table with a 4x64-bit occupancy bitmap
/// (zero heap allocation, zero `memset` import).
fn gvnPass(buf: *IrBuf) void {
    const n: usize = buf.len;
    if (n <= 1) return;
    const alias = &buf.loc;
    for (0..n) |i| alias[i] = @intCast(i);

    var gvn_val: [256]Val = undefined;
    var gvn_seen: [4]u64 = .{ 0, 0, 0, 0 };
    var any_k32: Val = no_val;
    var any_k64: Val = no_val;
    // Only reuse slots that were ALREADY `.nop`/`.dead` before `gvnPass` (zero live
    // refs anywhere in `buf`); never reuse a slot newly aliased inside `gvnPass`,
    // since later instructions still remap through `alias[slot]`.
    var any_nop: Val = no_val;

    for (0..n) |i| {
        var inst = &buf.insts[i];
        if (inst.fl.dead or inst.op == .nop) {
            if (any_nop == no_val) any_nop = @intCast(i);
            continue;
        }

        if (IrBuf.hasA(inst.op) and inst.a != no_val) inst.a = alias[inst.a];
        if (IrBuf.hasB(inst.op) and inst.b != no_val) inst.b = alias[inst.b];
        if (IrBuf.hasC(inst.op) and inst.c != no_val) inst.c = alias[inst.c];

        if (isCommutative(inst.op)) {
            const a_const = buf.constVal(inst.a) != null;
            const b_const = buf.constVal(inst.b) != null;
            if ((a_const and !b_const) or (a_const == b_const and inst.a > inst.b)) {
                const tmp = inst.a;
                inst.a = inst.b;
                inst.b = tmp;
            }
        }

        // Catch newly identical or constant operands exposed by GVN aliasing!
        switch (inst.op) {
            .sub64, .xor64 => if (inst.a == inst.b) setK64(buf, i, 0),
            .sub32, .xor32 => if (inst.a == inst.b) setK32(buf, i, 0),
            .and64, .or64 => if (inst.a == inst.b) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a];
                continue;
            },
            .and32, .or32 => if (inst.a == inst.b) {
                alias[i] = inst.a;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[inst.a] & u32_mask;
                continue;
            },
            .sel32, .sel64 => {
                if (inst.a == inst.b) {
                    alias[i] = inst.a;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[inst.a];
                    continue;
                }
                if (buf.constVal(inst.c)) |kc| {
                    const pick = if (@as(u32, @truncate(kc)) != 0) inst.a else inst.b;
                    alias[i] = pick;
                    inst.op = .nop;
                    buf.zmask[i] = buf.zmask[pick];
                    continue;
                }
            },
            .cmp32 => {
                const cc: Cmp = @enumFromInt(inst.aux);
                if (inst.a == inst.b) {
                    const eq_true = switch (cc) {
                        .eq, .le_s, .le_u, .ge_s, .ge_u => true,
                        else => false,
                    };
                    setK32(buf, i, @intFromBool(eq_true));
                } else if (buf.constVal(inst.a)) |ka| {
                    if (buf.constVal(inst.b)) |kb| {
                        setK32(buf, i, @bitCast(evalCmp32(cc, @truncate(ka), @truncate(kb))));
                    }
                }
            },
            .cmp64 => {
                const cc: Cmp = @enumFromInt(inst.aux);
                if (inst.a == inst.b) {
                    const eq_true = switch (cc) {
                        .eq, .le_s, .le_u, .ge_s, .ge_u => true,
                        else => false,
                    };
                    setK32(buf, i, @intFromBool(eq_true));
                } else if (buf.constVal(inst.a)) |ka| {
                    if (buf.constVal(inst.b)) |kb| {
                        setK32(buf, i, @bitCast(evalCmp64(cc, ka, kb)));
                    }
                }
            },
            .eqz32 => if (buf.constVal(inst.a)) |ka| {
                setK32(buf, i, @intFromBool(@as(u32, @truncate(ka)) == 0));
            },
            .eqz64 => if (buf.constVal(inst.a)) |ka| {
                setK32(buf, i, @intFromBool(ka == 0));
            },
            .wrap32 => if (buf.constVal(inst.a)) |ka| {
                setK32(buf, i, @truncate(ka));
            },
            .zext32 => if (buf.constVal(inst.a)) |ka| {
                if (buf.n_imm < ir_mod.max_imm) setK64(buf, i, ka & u32_mask);
            },
            .sext32 => if (buf.constVal(inst.a)) |ka| {
                if (buf.n_imm < ir_mod.max_imm) {
                    const s: i32 = @bitCast(@as(u32, @truncate(ka)));
                    setK64(buf, i, @bitCast(@as(i64, s)));
                }
            },
            .flags_sub => if (inst.a == inst.b and buf.constVal(inst.a) == null) {
                if (!tryFoldFlagsSubSelf(buf, i, any_k32, any_k64, false) and any_nop != no_val) {
                    setK32(buf, any_nop, 0);
                    any_k32 = any_nop;
                    any_nop = no_val;
                    _ = tryFoldFlagsSubSelf(buf, i, any_k32, any_k64, false);
                }
            },
            .flags_ccmp => if (buf.constVal(inst.a)) |kc| {
                if (@as(u32, @truncate(kc)) != 0) {
                    alias[i] = inst.b;
                    inst.op = .nop;
                    continue;
                }
            },
            .test_cond => if (evalFlags(buf, inst.a)) |nzcv| {
                const bit: u32 = (inst.aux16 >> @intCast((nzcv >> 28) & 15)) & 1;
                setK32(buf, i, bit);
            },
            .pack_nzcv => if (evalFlags(buf, inst.a)) |nzcv| {
                setK64(buf, i, nzcv);
            },
            .refund_jl => if (buf.constVal(inst.a)) |kc| {
                if (@as(u32, @truncate(kc)) == 0) {
                    inst.op = .nop;
                    inst.fl.side_fx = false;
                    inst.fl.dead = true;
                    continue;
                }
            },
            .side_exit => if (buf.constVal(inst.a)) |kc| {
                if (@as(u32, @truncate(kc)) == 0) {
                    inst.op = .nop;
                    inst.fl.side_fx = false;
                    inst.fl.dead = true;
                    var p: usize = i;
                    while (p > 0) {
                        p -= 1;
                        if (buf.insts[p].op == .nop or buf.insts[p].fl.dead) continue;
                        if (buf.insts[p].op == .set_x and buf.insts[p].fl.sub) {
                            buf.insts[p].op = .nop;
                            buf.insts[p].fl.side_fx = false;
                            buf.insts[p].fl.dead = true;
                            continue;
                        }
                        break;
                    }
                    continue;
                }
                for (i + 1 .. n) |j| {
                    buf.insts[j].op = .nop;
                    buf.insts[j].fl.side_fx = false;
                    buf.insts[j].fl.dead = true;
                }
                break;
            },
            else => {},
        }

        if (!isGvnEligible(inst.op)) continue;
        const h = gvnHash(inst.*);
        const w = h >> 6;
        const bit = @as(u64, 1) << @intCast(h & 63);
        if (gvn_seen[w] & bit != 0) {
            const prev = gvn_val[h];
            if (gvnEqual(buf.insts[prev], inst.*)) {
                alias[i] = prev;
                inst.op = .nop;
                buf.zmask[i] = buf.zmask[prev];
                continue;
            }
        }
        gvn_seen[w] |= bit;
        gvn_val[h] = @intCast(i);
        if (inst.op == .k32) any_k32 = @intCast(i) else if (inst.op == .k64) any_k64 = @intCast(i);
    }
}

/// Backward pass:
///  - Computes exact consumer counts (`buf.uses[v]`) and marks dead pure
///    instructions (`fl.dead = true`).
///  - Marks pure single-use values as `fl.tree = true` when emitting them
///    inline at their sole consumer cannot cross an ordering hazard (e.g. a
///    `get_x` read cannot cross a `set_x` / `legacy_op` / exit that writes that
///    slot; a `get_nzcv` cannot cross `set_nzcv` / `legacy_op`).
fn backwardImpl(buf: *IrBuf, comptime wire_only: bool, cfg: OptConfig) void {
    const for_wire = wire_only or cfg.for_wire;
    const n: usize = buf.len;
    for (0..n) |i| {
        buf.uses[i] = 0;
        if (comptime !wire_only) buf.loc[i] = ir_mod.loc_none;
        if (!for_wire) buf.tomb[i] = .{};
        buf.insts[i].fl.tree = false;
    }

    // Track single consumer and whether any consumer forbids non-get_x treeification
    // (Wasm operand-stack passes only; skipped in `for_wire` mode).
    var forbid_expr_tree: if (wire_only) void else [max_inst]bool = undefined;
    var eff_end: if (wire_only) void else [max_inst]Val = undefined;
    if (comptime !wire_only) {
        if (!for_wire) {
            for (0..n) |i| {
                forbid_expr_tree[i] = false;
                eff_end[i] = @intCast(i);
            }
        }
    }

    // Exact backward architectural liveness for dead `set_x` / `set_nzcv` store
    // elimination (preserves 100% fault-time, side-exit, and hand-back visibility!).
    var slot_live: u64 = u64_all;
    var nzcv_live: bool = true;

    var i: usize = n;
    while (i > 0) {
        i -= 1;
        var inst = &buf.insts[i];
        if (inst.op == .nop) {
            inst.fl.dead = true;
            continue;
        }
        // Eliminate redundant self-copy `set_x(s, get_x(s))` AND dead `set_x` overwritten
        // before any read, side-exit, faulting/exiting legacy_op, or terminator!
        if (inst.op == .set_x and inst.a != no_val) {
            const src = buf.insts[inst.a];
            if (src.op == .get_x and src.aux == inst.aux and safeToSink(buf, inst.a, i)) {
                inst.op = .nop;
                inst.fl.side_fx = false;
                inst.fl.dead = true;
                continue;
            }
            if (!inst.fl.sub and inst.aux < 64) {
                const bit = @as(u64, 1) << @intCast(inst.aux);
                if ((slot_live & bit) == 0) {
                    inst.op = .nop;
                    inst.fl.side_fx = false;
                    inst.fl.dead = true;
                    continue;
                }
                slot_live &= ~bit;
            }
        } else if (inst.op == .set_nzcv) {
            if (!nzcv_live) {
                inst.op = .nop;
                inst.fl.side_fx = false;
                inst.fl.dead = true;
                continue;
            }
            nzcv_live = false;
        }
        if (!inst.fl.side_fx and buf.uses[i] == 0) {
            inst.fl.dead = true;
            continue;
        }
        inst.fl.dead = false;
        // Update architectural liveness for this live instruction.
        switch (inst.op) {
            .get_x => if (inst.aux < 64) {
                slot_live |= @as(u64, 1) << @intCast(inst.aux);
            },
            .get_nzcv => {
                nzcv_live = true;
            },
            .side_exit, .term_goto, .term_cond, .term_indirect, .term_svc => {
                slot_live = u64_all;
                nzcv_live = true;
            },
            .mem_load, .mem_store, .mem_load_v, .mem_store_v, .atomic_load, .atomic_store, .atomic_rmw, .atomic_cas => {
                if (!inst.fl.sub) {
                    slot_live = u64_all;
                    nzcv_live = true;
                }
            },
            .fadd, .fsub, .fmul, .fdiv, .fsqrt, .fma, .fcvt, .fcvt_from_int, .fcvt_to_int,
            .vfp_bin, .vfp_fma, .vfp_un => {
                if (inst.fl.side_fx) {
                    slot_live = u64_all;
                    nzcv_live = true;
                }
            },
            .flags_fcmp => {
                if (inst.fl.side_fx) {
                    slot_live = u64_all;
                }
            },
            .legacy_op => {
                if (wire_only or !inst.fl.w32 or inst.fl.clobber_all) {
                    slot_live = u64_all;
                    nzcv_live = true;
                } else {
                    slot_live &= ~@as(u64, buf.op_wmask[inst.aux]);
                    if (inst.fl.signed) slot_live &= ~(@as(u64, 1) << O.tpidr_slot);
                    slot_live |= @as(u64, buf.op_rmask[inst.aux]) | (@as(u64, 1) << O.tpidr_slot);
                    if (inst.fl.sub) nzcv_live = false else nzcv_live = true;
                }
            },
            else => {},
        }
        var forbid_a = false;
        var forbid_b = false;
        var forbid_c = false;
        if (comptime !wire_only) {
            if (!for_wire) {
                if (inst.ty == .flags or inst.op == .rev1) {
                    forbid_a = true;
                    forbid_b = true;
                    forbid_c = true;
                } else switch (inst.op) {
                    .udiv32, .udiv64 => {
                        // When unsafe, `lower.zig` holds divisor `b` in `l_e32`/`l_t` while
                        // evaluating dividend `a`, so forbid treeifying both unless known non-zero const.
                        const kb = buf.constVal(inst.b);
                        const safe_b = if (kb) |k| (if (inst.op == .udiv32) @as(u32, @truncate(k)) != 0 else k != 0) else false;
                        if (!safe_b) {
                            forbid_a = true;
                            forbid_b = true;
                        }
                    },
                    .sdiv32, .sdiv64 => {
                        const kb = buf.constVal(inst.b);
                        const safe_b = if (kb) |k|
                            (if (inst.op == .sdiv32)
                                (@as(u32, @truncate(k)) != 0 and @as(u32, @truncate(k)) != 0xffff_ffff)
                            else
                                (k != 0 and k != u64_all))
                        else
                            false;
                        if (!safe_b) {
                            forbid_a = true;
                            forbid_b = true;
                        }
                    },
                    .mulhu64, .mulhs64 => {
                        if (!cfg.wide_mul) {
                            forbid_a = true;
                            forbid_b = true;
                        }
                    },
                    else => {},
                }
            }
        }
        if (IrBuf.hasA(inst.op) and inst.a != no_val) {
            buf.uses[inst.a] +|= 1;
            if (comptime !wire_only) {
                if (forbid_a) forbid_expr_tree[inst.a] = true;
            }
        }
        if (IrBuf.hasB(inst.op) and inst.b != no_val) {
            buf.uses[inst.b] +|= 1;
            if (comptime !wire_only) {
                if (forbid_b) forbid_expr_tree[inst.b] = true;
            }
        }
        if (IrBuf.hasC(inst.op) and inst.c != no_val) {
            buf.uses[inst.c] +|= 1;
            if (comptime !wire_only) {
                if (forbid_c) forbid_expr_tree[inst.c] = true;
            }
        }
    }

    // Post-DSE native 32-bit narrowing for lifted `mem_load` / `mem_store`:
    //  - `wrap32(mem_load(size <= 4))` when `mem_load` has exact `uses == 1`:
    //    emit native `i32.load{8,16,32}` and eliminate `wrap32`!
    //  - `mem_store(size <= 4, va, zext32/sext32(v32))` when ext has exact `uses == 1`:
    //    emit native `i32.store{8,16,32}` and eliminate `zext32`/`sext32`!
    for (0..n) |k| {
        const wi = &buf.insts[k];
        if (wi.fl.dead) continue;
        if (wi.op == .wrap32) {
            const ld_v = wi.a;
            if (ld_v == no_val or buf.uses[ld_v] != 1) continue;
            const ldi = &buf.insts[ld_v];
            if (ldi.fl.dead or ldi.op != .mem_load or ldi.fl.w32) continue;
            if ((ldi.aux16 & ir_mod.mem_sz_mask) > 2) continue;
            ldi.ty = .i32;
            ldi.fl.w32 = true;
            buf.zmask[ld_v] &= u32_mask;
            for (k + 1 .. n) |u| {
                const ui = &buf.insts[u];
                if (ui.fl.dead or ui.op == .nop) continue;
                if (IrBuf.hasA(ui.op) and ui.a == k) ui.a = ld_v;
                if (IrBuf.hasB(ui.op) and ui.b == k) ui.b = ld_v;
                if (IrBuf.hasC(ui.op) and ui.c == k) ui.c = ld_v;
            }
            buf.uses[ld_v] = buf.uses[k];
            if (comptime !wire_only) {
                if (!for_wire) forbid_expr_tree[ld_v] = forbid_expr_tree[ld_v] or forbid_expr_tree[k];
            }
            buf.uses[k] = 0;
            wi.op = .nop;
            wi.fl.dead = true;
        } else if (wi.op == .mem_store and !wi.fl.w32 and (wi.aux16 & ir_mod.mem_sz_mask) <= 2) {
            const bv = wi.b;
            if (bv == no_val or buf.uses[bv] != 1) continue;
            const bi = &buf.insts[bv];
            if (!bi.fl.dead and (bi.op == .zext32 or bi.op == .sext32)) {
                wi.fl.w32 = true;
                wi.b = bi.a;
                buf.uses[bv] = 0;
                bi.op = .nop;
                bi.fl.dead = true;
            }
        }
    }

    // Wire serialization (`KWIR` v1) targets register-based backends (Cranelift):
    // skip Wasm-only stack treeification, local coalescing, and tombstone passes.
    if (comptime wire_only) return;
    if (cfg.for_wire) return;

    // Reverse-order treeification with exact transitive `eff_end` propagation
    // and O(1) clobber-frontier tracking (replaces O(N^2) `safeToSink` scans):
    //  - Constants (`k32`, `k64`) are ALWAYS treeified (rematerialised inline).
    //  - Lazy flags (`ty == .flags`) are ALWAYS treeified and propagate their
    //    furthest consumer (`eff_end`) back to their operands so `get_x`/`get_nzcv`
    //    leaves never sink past a clobbering `set_x`/`set_nzcv`/`legacy_op`.
    //  - Pure single-use values are treeified iff safe to sink to `eff_end[k]`.
    const sentinel: Val = @intCast(n);
    var next_clobber_all: Val = sentinel;
    var next_clobber_nzcv: Val = sentinel;
    var next_clobber_other: Val = sentinel;
    var next_clobber_x: [36]Val = @splat(sentinel);
    var max_tree_get_end: [36]Val = @splat(0);

    i = n;
    while (i > 0) {
        i -= 1;
        const inst = &buf.insts[i];
        if (inst.fl.dead) continue;

        if (inst.op == .k32 or inst.op == .k64) {
            inst.fl.tree = true;
            continue;
        }
        if (inst.op == .pc_rel and (buf.immOf(inst.*) == 0 or buf.uses[i] == 1)) {
            inst.fl.tree = true;
            continue;
        }
        if (inst.ty == .flags) {
            inst.fl.tree = true;
        } else if (inst.op == .get_x) {
            // `get_x` is already in a Wasm local (`cm.local(slot)`): treeifying
            // even for `uses > 1` eliminates redundant `local.set $tmp (local.get $xN)`
            // copies whenever `slot` is not clobbered before `eff_end[i]`!
            const blk_at: Val = if (inst.aux < 32 or inst.aux == O.tpidr_slot)
                @min(next_clobber_all, next_clobber_x[inst.aux])
            else
                @min(next_clobber_all, next_clobber_other);
            if (eff_end[i] <= blk_at) {
                inst.fl.tree = true;
                if (inst.aux < 36 and eff_end[i] > max_tree_get_end[inst.aux]) {
                    max_tree_get_end[inst.aux] = eff_end[i];
                }
            }
        } else if (inst.op == .mem_load and buf.uses[i] == 1 and !forbid_expr_tree[i]) {
            if (safeToSinkMemLoad(buf, i, eff_end[i])) {
                inst.fl.tree = true;
            }
        } else if (!inst.fl.side_fx and buf.uses[i] == 1) {
            const wrap_get_ok = inst.op == .wrap32 and buf.insts[inst.a].op == .get_x;
            const allow = !forbid_expr_tree[i] or wrap_get_ok;
            const blk_at: Val = if (inst.op == .get_nzcv)
                @min(next_clobber_all, next_clobber_nzcv)
            else
                next_clobber_all;
            if (allow and eff_end[i] <= blk_at) {
                inst.fl.tree = true;
            }
        }

        const eval_at: Val = if (inst.fl.tree) eff_end[i] else @intCast(i);
        const info = IrBuf.op_info[@intFromEnum(inst.op)];
        if ((info & IrBuf.op_has_a) != 0 and inst.a != no_val) {
            if (eval_at > eff_end[inst.a]) eff_end[inst.a] = eval_at;
        }
        if ((info & IrBuf.op_has_b) != 0 and inst.b != no_val) {
            if (eval_at > eff_end[inst.b]) eff_end[inst.b] = eval_at;
        }
        if ((info & IrBuf.op_has_c) != 0 and inst.c != no_val) {
            if (eval_at > eff_end[inst.c]) eff_end[inst.c] = eval_at;
        }

        if (inst.fl.side_fx) {
            const iv: Val = @intCast(i);
            switch (inst.op) {
                .set_x => {
                    if (inst.aux < 36) next_clobber_x[inst.aux] = iv else next_clobber_other = iv;
                },
                .set_nzcv => next_clobber_nzcv = iv,
                .side_exit, .refund_jl, .mem_load, .mem_store => {},
                .legacy_op => {
                    if (inst.fl.clobber_all) {
                        next_clobber_all = iv;
                    } else {
                        next_clobber_other = iv;
                        var wm = buf.op_wmask[inst.aux];
                        while (wm != 0) : (wm &= wm - 1) {
                            next_clobber_x[@intCast(@ctz(wm))] = iv;
                        }
                        if (inst.fl.signed) next_clobber_x[O.tpidr_slot] = iv;
                        if (inst.fl.sub) next_clobber_nzcv = iv;
                    }
                },
                else => next_clobber_all = iv,
            }
        }
    }

    // Now that every `get_x` has its exact `fl.tree` and `eff_end`, rematerialise
    // 2-use `wrap32(get_x(s))` inline (4 ops, 6 B, 0 i32 temp locals vs 4-5 ops,
    // 8-10 B + 1 i32 local slot, AND preserves `peekShl32`'s zero-extend skip!)
    // whenever `get_x(s)` stays treeified across `eff_end[i]`!
    for (0..n) |k| {
        const wi = &buf.insts[k];
        if (wi.fl.dead or wi.fl.tree or wi.op != .wrap32 or buf.uses[k] != 2) continue;
        const src_g = wi.a;
        if (src_g == no_val) continue;
        const gi = buf.insts[src_g];
        if (gi.fl.dead or !gi.fl.tree or gi.op != .get_x) continue;
        const new_end = @max(eff_end[src_g], eff_end[k]);
        if (safeToSink(buf, src_g, new_end) and safeToSink(buf, k, eff_end[k])) {
            wi.fl.tree = true;
            eff_end[src_g] = new_end;
            if (gi.aux < 36 and new_end > max_tree_get_end[gi.aux]) {
                max_tree_get_end[gi.aux] = new_end;
            }
        }
    }

    // Guest-register destination coalescing:
    // If a multi-use i64 SSA value `v` (not treeified) is written to guest slot `s`
    // by `set_x(s, v)` (including cold-arm deferred `fl.sub = true` writes), store
    // `v` directly in `cm.local(s)` when safe, turning the `set_x` into a zero-cost
    // no-op on both hot and cold paths and saving a temp local + copy!
    var slot_busy_until: [36]Val = @splat(0);
    for (0..n) |set_idx| {
        const si = buf.insts[set_idx];
        if (si.fl.dead or si.op != .set_x) continue;
        const s = si.aux;
        if (s >= 32 and s != O.tpidr_slot) continue;
        const v = si.a;
        if (v == no_val or buf.loc[v] != ir_mod.loc_none) continue;
        const vi = buf.insts[v];
        if (vi.fl.dead or vi.fl.tree or (vi.fl.side_fx and vi.op != .mem_load) or vi.ty != .i64 or vi.op == .k64 or (vi.op == .get_x and vi.aux == s)) continue;
        if (v < slot_busy_until[s]) continue;
        const end_v = eff_end[v];

        // 1. Between `v` and `set_idx`: no exit, no clobber/read of `s` (pure non-exiting
        //    `legacy_op`s and non-faulting `mem_load`/`mem_store` are transparent!).
        var ok = true;
        for (v + 1 .. set_idx) |j| {
            const m = buf.insts[j];
            if (m.fl.dead) continue;
            if (m.op == .get_x and m.aux == s) {
                ok = false;
                break;
            }
            if (!m.fl.side_fx) continue;
            if (m.op == .set_x) {
                if (m.aux == s) {
                    ok = false;
                    break;
                }
            } else if ((m.op == .mem_load or m.op == .mem_store) and m.fl.sub) {
                // Non-faulting lifted memory op never exits and never writes cm.local(s).
            } else if (m.op == .legacy_op and m.fl.w32 and !m.fl.clobber_all and s < 32) {
                if (((buf.op_rmask[m.aux] | buf.op_wmask[m.aux]) & (@as(u32, 1) << @intCast(s))) != 0) {
                    ok = false;
                    break;
                }
            } else if (m.op != .set_nzcv) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;

        // 2. No earlier treeified `get_x(s)` reading old `s` is sunk past `v` (O(1) fast-skip).
        if (max_tree_get_end[s] > v) {
            for (0..v) |k| {
                const m = buf.insts[k];
                if (!m.fl.dead and m.fl.tree and m.op == .get_x and m.aux == s and eff_end[k] > v) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
        }

        // 3. Between `set_idx` and `end_v`: `cm.local(s)` must not be overwritten.
        if (end_v > set_idx) {
            for (set_idx + 1 .. end_v + 1) |j| {
                const m = buf.insts[j];
                if (m.fl.dead or !m.fl.side_fx) continue;
                if (m.op == .legacy_op) {
                    if (m.fl.clobber_all) {
                        ok = false;
                        break;
                    }
                    const clobbers_s = if (s < 32)
                        (buf.op_wmask[m.aux] & (@as(u32, 1) << @intCast(s))) != 0
                    else if (s == O.tpidr_slot)
                        m.fl.signed
                    else
                        true;
                    if (clobbers_s) {
                        ok = false;
                        break;
                    }
                }
                if (m.op == .set_x and m.aux == s and j < end_v) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) continue;

        // 4. For a cold-arm deferred `set_x(s, v, fl.sub = true)`, coalescing writes
        //    `cm.local(s)` unconditionally on the hot path before the following `side_exit`.
        //    This is ONLY sound if `s` is unconditionally overwritten on the hot path
        //    after that `side_exit` before any read of `s`, any subsequent exit/fault,
        //    or block end (note: `forward()` may have folded away a hot-path restore
        //    `set_x(s, old_v)`!).
        if (si.fl.sub) {
            var exit_idx: usize = set_idx + 1;
            while (exit_idx < n) : (exit_idx += 1) {
                const m = buf.insts[exit_idx];
                if (m.fl.dead or m.op == .nop) continue;
                if (m.op == .set_x and m.fl.sub) continue;
                break;
            }
            if (exit_idx >= n or buf.insts[exit_idx].op != .side_exit) {
                ok = false;
            } else {
                var overwritten = false;
                for (exit_idx + 1 .. n) |j| {
                    const m = buf.insts[j];
                    if (m.fl.dead or m.op == .nop) continue;
                    if (m.op == .get_x and m.aux == s) {
                        ok = false;
                        break;
                    }
                    if (!m.fl.side_fx) continue;
                    if (m.op == .set_x) {
                        if (m.aux == s and !m.fl.sub) {
                            overwritten = true;
                            break;
                        }
                    } else if (m.op == .mem_load or m.op == .mem_store) {
                        if (!m.fl.sub) {
                            ok = false;
                            break;
                        }
                    } else if (m.op == .legacy_op) {
                        if (!m.fl.w32 or m.fl.clobber_all or s >= 32) {
                            ok = false;
                            break;
                        }
                        const bit = @as(u32, 1) << @intCast(s);
                        if ((buf.op_rmask[m.aux] & bit) != 0) {
                            ok = false;
                            break;
                        }
                        if ((buf.op_wmask[m.aux] & bit) != 0) {
                            overwritten = true;
                            break;
                        }
                    } else if (m.op != .set_nzcv and m.op != .refund_jl) {
                        ok = false;
                        break;
                    }
                }
                if (!overwritten) ok = false;
            }
        }
        if (!ok) continue;

        buf.loc[v] = @intCast(cm.local(s));
        slot_busy_until[s] = @max(end_v, @as(Val, @intCast(set_idx)));
    }

    // Compute exact O(N) Zig `Liveness.zig`-style `tomb_bits` in reverse
    // lowering execution order (zero heap allocation, 64-byte stack bitset).
    computeTombBits(buf);
}

inline fn bitTestAndSet(bits: *[max_inst / 64]u64, v: Val) bool {
    const w: usize = v >> 6;
    const m: u64 = @as(u64, 1) << @intCast(v & 63);
    if ((bits[w] & m) != 0) return false;
    bits[w] |= m;
    return true;
}

inline fn bitTest(bits: *const [max_inst / 64]u64, v: Val) bool {
    return (bits[v >> 6] & (@as(u64, 1) << @intCast(v & 63))) != 0;
}

fn markTombOperands(buf: *IrBuf, seen: *[max_inst / 64]u64, v: Val) void {
    const inst = buf.insts[v];
    // For unsafe `udiv`/`sdiv`, `b` is evaluated before `a` in `lower.zig`;
    // for all other ops, operands evaluate in `a`, `b`, `c` order (reverse: `c`, `b`, `a`).
    if (inst.op == .udiv32 or inst.op == .sdiv32 or inst.op == .udiv64 or inst.op == .sdiv64) {
        if (inst.a != no_val and bitTestAndSet(seen, inst.a)) {
            buf.tomb[v].dead_a = true;
            if (buf.insts[inst.a].fl.tree) markTombOperands(buf, seen, inst.a);
        }
        if (inst.b != no_val and bitTestAndSet(seen, inst.b)) {
            buf.tomb[v].dead_b = true;
            if (buf.insts[inst.b].fl.tree) markTombOperands(buf, seen, inst.b);
        }
        return;
    }
    if (IrBuf.hasC(inst.op) and inst.c != no_val) {
        if (bitTestAndSet(seen, inst.c)) {
            buf.tomb[v].dead_c = true;
            if (buf.insts[inst.c].fl.tree) markTombOperands(buf, seen, inst.c);
        }
    }
    if (IrBuf.hasB(inst.op) and inst.b != no_val) {
        if (bitTestAndSet(seen, inst.b)) {
            buf.tomb[v].dead_b = true;
            if (buf.insts[inst.b].fl.tree) markTombOperands(buf, seen, inst.b);
        }
    }
    if (IrBuf.hasA(inst.op) and inst.a != no_val) {
        if (bitTestAndSet(seen, inst.a)) {
            buf.tomb[v].dead_a = true;
            if (buf.insts[inst.a].fl.tree) markTombOperands(buf, seen, inst.a);
        }
    }
}

fn computeTombBits(buf: *IrBuf) void {
    const n: usize = buf.len;
    var seen: [max_inst / 64]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };

    var idx: usize = n;
    while (idx > 0) {
        idx -= 1;
        const inst = buf.insts[idx];
        if (inst.fl.dead or inst.op == .nop or inst.fl.tree) continue;
        if (inst.op == .set_x and inst.fl.sub) continue; // emitted inside following side_exit

        if (inst.op == .side_exit) {
            // Exact reverse lowering order of side_exit: flags `b`, then deferred
            // cold-arm `set_x` (reverse), then condition `a`.
            if (inst.b != no_val and bitTestAndSet(&seen, inst.b)) {
                buf.tomb[idx].dead_b = true;
                if (buf.insts[inst.b].fl.tree) markTombOperands(buf, &seen, inst.b);
            }
            var first_sub: usize = idx;
            while (first_sub > 0) {
                const prev = buf.insts[first_sub - 1];
                if (prev.fl.dead or prev.op == .nop) {
                    first_sub -= 1;
                    continue;
                }
                if (prev.op == .set_x and prev.fl.sub) {
                    first_sub -= 1;
                    continue;
                }
                break;
            }
            var sj: usize = idx;
            while (sj > first_sub) {
                sj -= 1;
                const si = buf.insts[sj];
                if (si.fl.dead or si.op == .nop) continue;
                if (si.a != no_val and bitTestAndSet(&seen, si.a)) {
                    buf.tomb[sj].dead_a = true;
                    if (buf.insts[si.a].fl.tree) markTombOperands(buf, &seen, si.a);
                }
            }
            if (inst.a != no_val and bitTestAndSet(&seen, inst.a)) {
                buf.tomb[idx].dead_a = true;
                if (buf.insts[inst.a].fl.tree) markTombOperands(buf, &seen, inst.a);
            }
        } else {
            markTombOperands(buf, &seen, @intCast(idx));
        }
    }

    for (0..n) |k| {
        const inst = buf.insts[k];
        if (!inst.fl.dead and inst.op != .nop) {
            buf.tomb[k].self_dead = (!inst.fl.side_fx and buf.uses[k] == 0) or (inst.fl.tree and buf.uses[k] == 1);
        }
    }
}

/// Returns true iff a single-use `mem_load` at `def` can be emitted inline
/// at its sole non-tree consumer `use` with 100% identical fault & memory order.
fn safeToSinkMemLoad(buf: *const IrBuf, def: usize, use: usize) bool {
    if (use <= def or use >= buf.len) return false;
    const di = buf.insts[def];
    if (di.b != no_val) return false; // keep lazy-flag loads anchored
    const consumer = buf.insts[use];
    if (di.fl.sub) {
        // Non-faulting lifted `mem_load` (`use`/`hoist_use`/`rg_hoist_use`/`iv_use`):
        // never faults, never writes memory or guest locals. Safe to sink across
        // pure ops, `set_x`, `set_nzcv`, `refund_jl`, and other non-faulting `mem_load`s
        // (never across `mem_store`, faulting `mem_load`, `legacy_op`, pair ops, or CF).
        if ((di.aux16 & (ir_mod.mem_pair_lo | ir_mod.mem_pair_hi)) != 0) return false;
        switch (consumer.op) {
            .mem_load, .mem_store, .legacy_op, .term_goto => return false,
            .set_x => if (consumer.fl.sub) return false,
            else => {},
        }
        for (def + 1 .. use) |j| {
            const mid = buf.insts[j];
            if (mid.fl.dead or mid.op == .nop) continue;
            if (!mid.fl.side_fx) continue;
            switch (mid.op) {
                .set_x, .set_nzcv, .refund_jl => {},
                .mem_load => if (!mid.fl.sub or (mid.aux16 & (ir_mod.mem_pair_lo | ir_mod.mem_pair_hi)) != 0) return false,
                else => return false,
            }
        }
        return true;
    }
    if ((di.aux16 & (ir_mod.mem_pair_lo | ir_mod.mem_pair_hi)) != 0) return false;
    switch (consumer.op) {
        .mem_load, .mem_store, .legacy_op, .term_cond, .term_goto, .term_indirect => return false,
        .side_exit => {
            if (buf.constVal(consumer.a)) |kc| if (@as(u32, @truncate(kc)) != 0) return false;
        },
        .set_x => if (consumer.fl.sub) return false,
        else => {},
    }
    for (def + 1 .. use) |j| {
        const mid = buf.insts[j];
        if (mid.fl.dead or mid.op == .nop) continue;
        if (mid.fl.side_fx or !mid.fl.tree) return false;
    }
    return true;
}

/// Returns true iff moving evaluation of pure instruction `def` down to `use`
/// preserves exact semantics (no intervening state clobber or legacy barrier).
fn safeToSink(buf: *const IrBuf, def: usize, use: usize) bool {
    if (def + 1 >= use) return true;
    const inst = buf.insts[def];
    for (def + 1 .. use) |j| {
        const mid = buf.insts[j];
        if (mid.fl.dead or !mid.fl.side_fx) continue;
        switch (mid.op) {
            .set_x => {
                if (inst.op == .get_x and inst.aux == mid.aux) return false;
            },
            .set_nzcv => {
                if (inst.op == .get_nzcv) return false;
            },
            .side_exit, .refund_jl, .mem_load, .mem_store => {}, // does not clobber architectural locals
            .legacy_op => {
                if (mid.fl.clobber_all) return false;
                if (inst.op == .get_x) {
                    if (inst.aux < 32) {
                        if ((buf.op_wmask[mid.aux] & (@as(u32, 1) << @intCast(inst.aux))) != 0) return false;
                    } else if (inst.aux == O.tpidr_slot) {
                        if (mid.fl.signed) return false;
                    } else {
                        return false;
                    }
                } else if (inst.op == .get_nzcv) {
                    if (mid.fl.sub) return false;
                }
            },
            else => return false, // term_*: never sink across
        }
    }
    return true;
}

/// Strict SSA, type-safety, liveness, and coalescing verifier for `IrBuf`.
/// Runs automatically in Debug, ReleaseSafe, and `zig build test` (all 1,785
/// JIT unit tests + 300-program JIT fuzzer) with zero overhead in ReleaseFast.
pub fn verify(buf: *const IrBuf, after_opt: bool) void {
    verifyImpl(buf, after_opt, true);
}

fn verifyImpl(buf: *const IrBuf, after_opt: bool, check_tomb: bool) void {
    const n: usize = buf.len;
    std.debug.assert(n <= max_inst);
    std.debug.assert(buf.n_imm <= ir_mod.max_imm);

    var actual_uses: [max_inst]u16 = undefined;
    for (0..n) |i| actual_uses[i] = 0;

    for (0..n) |i| {
        const inst = buf.insts[i];
        if (inst.fl.dead or inst.op == .nop) {
            if (after_opt) std.debug.assert(!inst.fl.tree);
            continue;
        }
        // Check operand dominance (`op < i`) and liveness.
        if (IrBuf.hasA(inst.op) and inst.a != no_val) {
            std.debug.assert(inst.a < i);
            const oa = buf.insts[inst.a];
            std.debug.assert(!oa.fl.dead and oa.op != .nop);
            actual_uses[inst.a] +|= 1;
        }
        if (IrBuf.hasB(inst.op) and inst.b != no_val) {
            std.debug.assert(inst.b < i);
            const ob = buf.insts[inst.b];
            std.debug.assert(!ob.fl.dead and ob.op != .nop);
            actual_uses[inst.b] +|= 1;
        }
        if (IrBuf.hasC(inst.op) and inst.c != no_val) {
            std.debug.assert(inst.c < i);
            const oc = buf.insts[inst.c];
            std.debug.assert(!oc.fl.dead and oc.op != .nop);
            actual_uses[inst.c] +|= 1;
        }

        // Exact result and operand type soundness.
        switch (inst.op) {
            .nop => unreachable,
            .k32 => std.debug.assert(inst.ty == .i32),
            .k64, .pc_rel => {
                std.debug.assert(inst.ty == .i64);
                std.debug.assert(inst.aux16 < buf.n_imm);
            },
            .get_x, .get_nzcv => std.debug.assert(inst.ty == .i64),
            .set_x, .set_nzcv => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx);
                std.debug.assert(buf.insts[inst.a].ty == .i64);
            },
            .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .udiv32, .sdiv32 => {
                std.debug.assert(inst.ty == .i32);
                std.debug.assert(buf.insts[inst.a].ty == .i32 and buf.insts[inst.b].ty == .i32);
            },
            .clz32, .ctz32, .eqz32 => {
                std.debug.assert(inst.ty == .i32);
                std.debug.assert(buf.insts[inst.a].ty == .i32);
            },
            .cmp32 => {
                std.debug.assert(inst.ty == .i32);
                std.debug.assert(buf.insts[inst.a].ty == .i32 and buf.insts[inst.b].ty == .i32);
            },
            .sel32 => {
                std.debug.assert(inst.ty == .i32);
                std.debug.assert(buf.insts[inst.a].ty == .i32 and buf.insts[inst.b].ty == .i32 and buf.insts[inst.c].ty == .i32);
            },
            .add64, .sub64, .mul64, .mulhu64, .mulhs64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .udiv64, .sdiv64 => {
                std.debug.assert(inst.ty == .i64);
                std.debug.assert(buf.insts[inst.a].ty == .i64 and buf.insts[inst.b].ty == .i64);
            },
            .clz64, .ctz64, .rev1, .sext8_64, .sext16_64, .sext32_64 => {
                std.debug.assert(inst.ty == .i64);
                std.debug.assert(buf.insts[inst.a].ty == .i64);
            },
            .eqz64 => {
                std.debug.assert(inst.ty == .i32);
                std.debug.assert(buf.insts[inst.a].ty == .i64);
            },
            .cmp64 => {
                std.debug.assert(inst.ty == .i32);
                std.debug.assert(buf.insts[inst.a].ty == .i64 and buf.insts[inst.b].ty == .i64);
            },
            .sel64 => {
                std.debug.assert(inst.ty == .i64);
                std.debug.assert(buf.insts[inst.a].ty == .i64 and buf.insts[inst.b].ty == .i64 and buf.insts[inst.c].ty == .i32);
            },
            .wrap32 => {
                std.debug.assert(inst.ty == .i32 and buf.insts[inst.a].ty == .i64);
            },
            .zext32, .sext32 => {
                std.debug.assert(inst.ty == .i64 and buf.insts[inst.a].ty == .i32);
            },
            .flags_sub, .flags_add => {
                const want: Ty = if (inst.fl.w32) .i32 else .i64;
                std.debug.assert(inst.ty == .flags);
                std.debug.assert(buf.insts[inst.a].ty == want and buf.insts[inst.b].ty == want);
            },
            .flags_logic => {
                const want: Ty = if (inst.fl.w32) .i32 else .i64;
                std.debug.assert(inst.ty == .flags and buf.insts[inst.a].ty == want);
            },
            .flags_exact => {
                std.debug.assert(inst.ty == .flags and buf.insts[inst.a].ty == .i64);
            },
            .flags_ccmp => {
                std.debug.assert(inst.ty == .flags and buf.insts[inst.a].ty == .i32 and buf.insts[inst.b].ty == .flags);
            },
            .test_cond => {
                std.debug.assert(inst.ty == .i32 and buf.insts[inst.a].ty == .flags);
            },
            .pack_nzcv => {
                std.debug.assert(inst.ty == .i64 and buf.insts[inst.a].ty == .flags);
            },
            .mem_load => {
                std.debug.assert(inst.fl.side_fx);
                std.debug.assert(inst.ty == if (inst.fl.w32) Ty.i32 else Ty.i64);
                if (inst.a != no_val) std.debug.assert(buf.insts[inst.a].ty == .i64);
                if (inst.b != no_val) std.debug.assert(buf.insts[inst.b].ty == .flags);
            },
            .mem_store => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx);
                if (inst.a != no_val) std.debug.assert(buf.insts[inst.a].ty == .i64);
                std.debug.assert(buf.insts[inst.b].ty == if (inst.fl.w32) Ty.i32 else Ty.i64);
                if (inst.c != no_val) std.debug.assert(buf.insts[inst.c].ty == .flags);
            },
            .legacy_op => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx);
                if (inst.b != no_val) std.debug.assert(buf.insts[inst.b].ty == .flags);
            },
            .refund_jl => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx);
                std.debug.assert(buf.insts[inst.a].ty == .i32);
            },
            .side_exit, .term_cond => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx);
                std.debug.assert(buf.insts[inst.a].ty == .i32);
                if (inst.b != no_val) std.debug.assert(buf.insts[inst.b].ty == .flags);
                std.debug.assert(inst.aux16 < buf.n_imm);
            },
            .term_goto => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx);
                if (inst.b != no_val) std.debug.assert(buf.insts[inst.b].ty == .flags);
                std.debug.assert(inst.aux16 < buf.n_imm);
            },
            .term_indirect => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx);
                std.debug.assert(buf.insts[inst.a].ty == .i64);
                if (inst.b != no_val) std.debug.assert(buf.insts[inst.b].ty == .flags);
            },
            // ---- Wave 1: V-register state, V-memory, SVC, and Scalar FP ----
            .get_v => std.debug.assert(inst.ty == .v128 and inst.aux < 32),
            .set_v => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx and inst.aux < 32);
                std.debug.assert(buf.insts[inst.a].ty == .v128);
            },
            .get_f32 => std.debug.assert(inst.ty == .f32 and inst.aux < 32),
            .set_f32 => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx and inst.aux < 32);
                std.debug.assert(buf.insts[inst.a].ty == .f32);
            },
            .get_f64 => std.debug.assert(inst.ty == .f64 and inst.aux < 32),
            .set_f64 => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx and inst.aux < 32);
                std.debug.assert(buf.insts[inst.a].ty == .f64);
            },
            .mem_load_v => {
                std.debug.assert(inst.ty == .v128 and inst.fl.side_fx);
                if (inst.a != no_val) std.debug.assert(buf.insts[inst.a].ty == .i64);
                if (inst.b != no_val) std.debug.assert(buf.insts[inst.b].ty == .flags);
            },
            .mem_store_v => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx);
                if (inst.a != no_val) std.debug.assert(buf.insts[inst.a].ty == .i64);
                std.debug.assert(buf.insts[inst.b].ty == .v128);
                if (inst.c != no_val) std.debug.assert(buf.insts[inst.c].ty == .flags);
            },
            .term_svc => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx);
                if (inst.b != no_val) std.debug.assert(buf.insts[inst.b].ty == .flags);
            },
            .bitcast_i_f => {
                std.debug.assert(inst.ty == (if (inst.fl.w32) Ty.f32 else Ty.f64));
                std.debug.assert(buf.insts[inst.a].ty == (if (inst.fl.w32) Ty.i32 else Ty.i64));
            },
            .bitcast_f_i => {
                std.debug.assert(inst.ty == (if (inst.fl.w32) Ty.i32 else Ty.i64));
                std.debug.assert(buf.insts[inst.a].ty == (if (inst.fl.w32) Ty.f32 else Ty.f64));
            },
            .fadd, .fsub, .fmul, .fdiv => {
                const want: Ty = if (inst.fl.w32) .f32 else .f64;
                std.debug.assert(inst.ty == want and buf.insts[inst.a].ty == want and buf.insts[inst.b].ty == want);
            },
            .fsqrt, .fabs, .fneg => {
                const want: Ty = if (inst.fl.w32) .f32 else .f64;
                std.debug.assert(inst.ty == want and buf.insts[inst.a].ty == want);
            },
            .fma => {
                const want: Ty = if (inst.fl.w32) .f32 else .f64;
                std.debug.assert(inst.ty == want and buf.insts[inst.a].ty == want and buf.insts[inst.b].ty == want and buf.insts[inst.c].ty == want);
            },
            .fsel => {
                const want: Ty = if (inst.fl.w32) .f32 else .f64;
                std.debug.assert(inst.ty == want and buf.insts[inst.a].ty == want and buf.insts[inst.b].ty == want and buf.insts[inst.c].ty == .i32);
            },
            .fcvt => {
                std.debug.assert(inst.ty == (if (inst.fl.w32) Ty.f32 else Ty.f64));
                std.debug.assert(buf.insts[inst.a].ty == (if (inst.fl.w32) Ty.f64 else Ty.f32));
            },
            .fcvt_from_int => {
                std.debug.assert(inst.ty == (if (inst.fl.w32) Ty.f32 else Ty.f64));
                std.debug.assert(buf.insts[inst.a].ty == .i64);
            },
            .fcvt_to_int => {
                std.debug.assert(inst.ty == .i64);
                std.debug.assert(buf.insts[inst.a].ty == (if (inst.fl.w32) Ty.f32 else Ty.f64));
            },
            .flags_fcmp => {
                const want: Ty = if (inst.fl.w32) .f32 else .f64;
                std.debug.assert(inst.ty == .flags and buf.insts[inst.a].ty == want and buf.insts[inst.b].ty == want);
            },
            // ---- Wave 2 & 2B: AdvSIMD `v128` ----
            .vconst_splat64 => {
                std.debug.assert(inst.ty == .v128 and inst.aux16 < buf.n_imm);
            },
            .vconst128 => {
                std.debug.assert(inst.ty == .v128 and @as(usize, inst.aux16) + 1 < buf.n_imm);
            },
            .vdup_x => std.debug.assert(inst.ty == .v128 and buf.insts[inst.a].ty == .i64),
            .vextract64, .vextract_lane => std.debug.assert(inst.ty == .i64 and buf.insts[inst.a].ty == .v128),
            .vins64, .vins_lane => std.debug.assert(inst.ty == .v128 and buf.insts[inst.a].ty == .v128 and buf.insts[inst.b].ty == .i64),
            .vbit_bin, .vint_bin, .vfp_bin, .vswizzle, .vextmul, .vshl_reg => {
                std.debug.assert(inst.ty == .v128 and buf.insts[inst.a].ty == .v128 and buf.insts[inst.b].ty == .v128);
            },
            .vshuffle => {
                std.debug.assert(inst.ty == .v128 and buf.insts[inst.a].ty == .v128 and buf.insts[inst.b].ty == .v128);
                std.debug.assert(@as(usize, inst.aux16) + 1 < buf.n_imm);
            },
            .vbsl, .vdot, .vfp_fma => {
                std.debug.assert(inst.ty == .v128 and buf.insts[inst.a].ty == .v128 and buf.insts[inst.b].ty == .v128 and buf.insts[inst.c].ty == .v128);
            },
            .vnot, .vzero_hi, .vshift_imm, .vint_un, .vwiden, .vextadd_p, .vacross => {
                std.debug.assert(inst.ty == .v128 and buf.insts[inst.a].ty == .v128);
            },
            .vq_bin => {
                std.debug.assert(inst.ty == .v128 and inst.fl.side_fx);
                std.debug.assert(buf.insts[inst.a].ty == .v128 and buf.insts[inst.b].ty == .v128);
                if (inst.c != no_val) std.debug.assert(buf.insts[inst.c].ty == .v128);
            },
            .vq_un => {
                std.debug.assert(inst.ty == .v128 and inst.fl.side_fx and buf.insts[inst.a].ty == .v128);
            },
            .vq_narrow => {
                std.debug.assert(inst.ty == .v128 and inst.fl.side_fx and buf.insts[inst.a].ty == .v128);
                if (inst.b != no_val) std.debug.assert(buf.insts[inst.b].ty == .v128);
            },
            .vfp_un => {
                std.debug.assert(inst.ty == .v128 and buf.insts[inst.a].ty == .v128);
                if (inst.b != no_val) std.debug.assert(buf.insts[inst.b].ty == .v128);
            },
            .vsha256 => {
                std.debug.assert(inst.ty == .v128 and !inst.fl.side_fx and inst.aux <= 3);
                std.debug.assert(buf.insts[inst.a].ty == .v128 and buf.insts[inst.b].ty == .v128);
                if (inst.aux == 2) {
                    std.debug.assert(inst.c == no_val);
                } else {
                    std.debug.assert(inst.c != no_val and buf.insts[inst.c].ty == .v128);
                }
            },
            // ---- Wave 3: LSE Atomics ----
            .atomic_load => {
                std.debug.assert(inst.ty == .i64 and inst.fl.side_fx and buf.insts[inst.a].ty == .i64);
                if (inst.b != no_val) std.debug.assert(buf.insts[inst.b].ty == .flags);
            },
            .atomic_store => {
                std.debug.assert(inst.ty == .void and inst.fl.side_fx and buf.insts[inst.a].ty == .i64 and buf.insts[inst.b].ty == .i64);
                if (inst.c != no_val) std.debug.assert(buf.insts[inst.c].ty == .flags);
            },
            .atomic_rmw => {
                std.debug.assert(inst.ty == .i64 and inst.fl.side_fx and buf.insts[inst.a].ty == .i64 and buf.insts[inst.b].ty == .i64);
                if (inst.c != no_val) std.debug.assert(buf.insts[inst.c].ty == .flags);
            },
            .atomic_cas => {
                std.debug.assert(inst.ty == .i64 and inst.fl.side_fx and buf.insts[inst.a].ty == .i64 and buf.insts[inst.b].ty == .i64 and buf.insts[inst.c].ty == .i64);
            },
        }

        if (after_opt and buf.loc[i] != ir_mod.loc_none) {
            std.debug.assert(!inst.fl.tree and inst.ty == .i64 and buf.loc[i] < cm.max_vloc);
        }
    }

    if (after_opt) {
        for (0..n) |i| {
            const inst = buf.insts[i];
            if (!inst.fl.dead and inst.op != .nop) {
                std.debug.assert(actual_uses[i] == buf.uses[i]);
            }
        }
        if (check_tomb) verifyTombBits(buf);
    }
}

fn verifyTombVisit(buf: *const IrBuf, killed: *[max_inst / 64]u64, v: Val) void {
    const inst = buf.insts[v];
    const tb = buf.tomb[v];
    if (inst.op == .udiv32 or inst.op == .sdiv32 or inst.op == .udiv64 or inst.op == .sdiv64) {
        if (inst.b != no_val) {
            std.debug.assert(!bitTest(killed, inst.b));
            if (buf.insts[inst.b].fl.tree and tb.dead_b) verifyTombVisit(buf, killed, inst.b);
            if (tb.dead_b) std.debug.assert(bitTestAndSet(killed, inst.b));
        }
        if (inst.a != no_val) {
            std.debug.assert(!bitTest(killed, inst.a));
            if (buf.insts[inst.a].fl.tree and tb.dead_a) verifyTombVisit(buf, killed, inst.a);
            if (tb.dead_a) std.debug.assert(bitTestAndSet(killed, inst.a));
        }
        return;
    }
    if (IrBuf.hasA(inst.op) and inst.a != no_val) {
        std.debug.assert(!bitTest(killed, inst.a));
        if (buf.insts[inst.a].fl.tree and tb.dead_a) verifyTombVisit(buf, killed, inst.a);
        if (tb.dead_a) std.debug.assert(bitTestAndSet(killed, inst.a));
    }
    if (IrBuf.hasB(inst.op) and inst.b != no_val) {
        std.debug.assert(!bitTest(killed, inst.b));
        if (buf.insts[inst.b].fl.tree and tb.dead_b) verifyTombVisit(buf, killed, inst.b);
        if (tb.dead_b) std.debug.assert(bitTestAndSet(killed, inst.b));
    }
    if (IrBuf.hasC(inst.op) and inst.c != no_val) {
        std.debug.assert(!bitTest(killed, inst.c));
        if (buf.insts[inst.c].fl.tree and tb.dead_c) verifyTombVisit(buf, killed, inst.c);
        if (tb.dead_c) std.debug.assert(bitTestAndSet(killed, inst.c));
    }
}

fn verifyTombBits(buf: *const IrBuf) void {
    const n: usize = buf.len;
    var killed: [max_inst / 64]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    for (0..n) |i| {
        const inst = buf.insts[i];
        if (inst.fl.dead or inst.op == .nop or inst.fl.tree) continue;
        if (inst.op == .set_x and inst.fl.sub) continue;
        if (inst.op == .side_exit) {
            const tb = buf.tomb[i];
            if (inst.a != no_val) {
                std.debug.assert(!bitTest(&killed, inst.a));
                if (buf.insts[inst.a].fl.tree and tb.dead_a) verifyTombVisit(buf, &killed, inst.a);
                if (tb.dead_a) std.debug.assert(bitTestAndSet(&killed, inst.a));
            }
            var first_sub: usize = i;
            while (first_sub > 0) {
                const prev = buf.insts[first_sub - 1];
                if (prev.fl.dead or prev.op == .nop) {
                    first_sub -= 1;
                    continue;
                }
                if (prev.op == .set_x and prev.fl.sub) {
                    first_sub -= 1;
                    continue;
                }
                break;
            }
            for (first_sub..i) |sj| {
                const si = buf.insts[sj];
                if (si.fl.dead or si.op == .nop) continue;
                const stb = buf.tomb[sj];
                if (si.a != no_val) {
                    std.debug.assert(!bitTest(&killed, si.a));
                    if (buf.insts[si.a].fl.tree and stb.dead_a) verifyTombVisit(buf, &killed, si.a);
                    if (stb.dead_a) std.debug.assert(bitTestAndSet(&killed, si.a));
                }
            }
            if (inst.b != no_val) {
                std.debug.assert(!bitTest(&killed, inst.b));
                if (buf.insts[inst.b].fl.tree and tb.dead_b) verifyTombVisit(buf, &killed, inst.b);
                if (tb.dead_b) std.debug.assert(bitTestAndSet(&killed, inst.b));
            }
        } else {
            verifyTombVisit(buf, &killed, @intCast(i));
        }
    }
    for (0..n) |i| {
        const inst = buf.insts[i];
        if (!inst.fl.dead and inst.op != .nop and !inst.fl.tree and buf.uses[i] > 0) {
            std.debug.assert(bitTest(&killed, @intCast(i)));
        }
    }
}

test "a64 jit ir opt: constant folding, zmask, GVN, and dead-branch pruning" {
    var buf: IrBuf = .{};
    buf.reset();
    // 1. zmask + redundant mask elimination: zext32(add32(wrap32(x0), 1)) & 0xffffffff -> zext32(...)
    const x0 = buf.getX(0);
    const w0 = buf.un(.wrap32, .i32, x0);
    const k1 = buf.k32(1);
    const s32 = buf.bin(.add32, .i32, w0, k1);
    const z64 = buf.un(.zext32, .i64, s32);
    const m32 = buf.k64(u32_mask);
    const masked = buf.bin(.and64, .i64, z64, m32);
    // 2. GVN: identical `sext32_64(and64(x0, u32_mask))` and `sext32_64(x0)` deduplicate!
    const a1 = buf.bin(.and64, .i64, x0, m32);
    const sx1 = buf.un(.sext32_64, .i64, a1);
    const sx2 = buf.un(.sext32_64, .i64, x0);
    const sum = buf.bin(.add64, .i64, sx1, sx2);
    _ = buf.setX(1, masked);
    _ = buf.setX(2, sum);
    // 3. Constant flags + always-taken side_exit prunes unreachable tail!
    const f_const = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = buf.k64(4), .b = buf.k64(192) });
    const c_ne = buf.append(.{ .op = .test_cond, .ty = .i32, .a = f_const, .aux16 = O.condMask(1) });
    const se = buf.append(.{ .op = .side_exit, .ty = .void, .fl = .{ .side_fx = true }, .a = c_ne, .b = f_const, .aux16 = buf.addImm(0x1000) });
    const dead_set = buf.setX(3, buf.k64(0xdead));

    run(&buf);
    // Redundant mask eliminated: setX(1) points directly to z64!
    try std.testing.expectEqual(Op.nop, buf.insts[masked].op);
    // GVN merged sx2 into sx1!
    try std.testing.expectEqual(Op.nop, buf.insts[sx2].op);
    try std.testing.expectEqual(buf.insts[sum].a, buf.insts[sum].b);
    // Constant test_cond folded to 1 (and GVN-merged with earlier k32(1)), and unreachable setX(3) was pruned!
    try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[se].a));
    try std.testing.expect(buf.insts[dead_set].fl.dead);
}

test "a64 jit ir opt: treeification hazard across set_x for lazy flags" {
    var buf: IrBuf = .{};
    buf.reset();
    // cmp x5, #0; mov x5, #1; b.eq target -> get_x(5) MUST NOT be treeified past set_x(5, 1)!
    const x5 = buf.getX(5);
    const k0 = buf.k64(0);
    const fl = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = x5, .b = k0 });
    _ = buf.setX(5, buf.k64(1));
    const c_eq = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl, .aux16 = O.condMask(0) });
    _ = buf.append(.{ .op = .term_cond, .ty = .void, .fl = .{ .side_fx = true }, .a = c_eq, .b = fl, .aux16 = buf.addImm(0x2000) });

    run(&buf);
    try std.testing.expect(!buf.insts[x5].fl.tree);
}

test "a64 jit ir opt: v3 chained const folds, shift-mask, mul->shl, cmp32, wrap32, and rbit+clz->ctz" {
    var buf: IrBuf = .{};
    buf.reset();
    const x0 = buf.getX(0);
    const w0 = buf.un(.wrap32, .i32, x0);

    // 1. Chained add64: (x0 + 10) + 22 -> x0 + 32
    const a1 = buf.bin(.add64, .i64, x0, buf.k64(10));
    const a2 = buf.bin(.add64, .i64, a1, buf.k64(22));
    _ = buf.setX(1, a2);

    // 2. Shift pair -> mask: (x0 << 48) >>u 48 -> x0 & 0xffff
    const sh1 = buf.bin(.shl64, .i64, x0, buf.k64(48));
    const sh2 = buf.bin(.shr_u64, .i64, sh1, buf.k64(48));
    _ = buf.setX(2, sh2);

    // 3. mul64 by power of 2 -> shl64
    const m1 = buf.bin(.mul64, .i64, x0, buf.k64(8));
    _ = buf.setX(3, m1);

    // 4. cmp64(lt_u, zext32(w0), 100) -> cmp32(lt_u, w0, 100)
    const zx = buf.un(.zext32, .i64, w0);
    const cmp = buf.cmp64(.lt_u, zx, buf.k64(100));
    _ = buf.setX(4, buf.un(.zext32, .i64, cmp));

    // 5. wrap32(add64(zext32(w0), 7)) -> add32(w0, 7)
    const zx2 = buf.un(.zext32, .i64, w0);
    const add64_w = buf.bin(.add64, .i64, zx2, buf.k64(7));
    const wr = buf.un(.wrap32, .i32, add64_w);
    _ = buf.setX(5, buf.un(.zext32, .i64, wr));

    // 6. clz64(rev1(aux=0, !w32, x0)) -> ctz64(x0)
    const rb = buf.append(.{ .op = .rev1, .ty = .i64, .aux = 0, .a = x0 });
    const cz = buf.un(.clz64, .i64, rb);
    _ = buf.setX(6, cz);

    run(&buf);

    try std.testing.expectEqual(Op.add64, buf.insts[a2].op);
    try std.testing.expectEqual(@as(?u64, 32), buf.constVal(buf.insts[a2].b));
    try std.testing.expect(buf.insts[a1].fl.dead);

    try std.testing.expectEqual(Op.and64, buf.insts[sh2].op);
    try std.testing.expectEqual(@as(?u64, 0xffff), buf.constVal(buf.insts[sh2].b));
    try std.testing.expect(buf.insts[sh1].fl.dead);

    try std.testing.expectEqual(Op.shl64, buf.insts[m1].op);
    try std.testing.expectEqual(@as(?u64, 3), buf.constVal(buf.insts[m1].b));

    try std.testing.expectEqual(Op.cmp32, buf.insts[cmp].op);
    try std.testing.expectEqual(Op.add32, buf.insts[wr].op);
    try std.testing.expectEqual(Op.ctz64, buf.insts[cz].op);
    try std.testing.expect(buf.insts[rb].fl.dead);
}

test "a64 jit ir opt: v4 post-load narrow zmask, zext32/sext32(wrap32), and flags wrap32 treeification" {
    var buf: IrBuf = .{};
    buf.reset();
    // Simulate post-LDRB (8-bit zero-extended) get_x(0)
    const x0 = buf.getX(0);
    buf.insts[x0].fl.w32 = true;
    buf.insts[x0].aux16 = 8;
    // 1. and64(x0, 0xff) -> eliminated!
    const m8 = buf.bin(.and64, .i64, x0, buf.k64(0xff));
    _ = buf.setX(1, m8);
    // 2. zext32(wrap32(x0)) -> eliminated!
    const w0 = buf.un(.wrap32, .i32, x0);
    const zx = buf.un(.zext32, .i64, w0);
    _ = buf.setX(2, zx);
    // 3. sext32(wrap32(x0)) -> eliminated (bit 31 known 0)!
    const w0b = buf.un(.wrap32, .i32, x0);
    const sx = buf.un(.sext32, .i64, w0b);
    _ = buf.setX(3, sx);
    // 4. wrap32(get_x(4)) feeding flags_sub -> treeified into flags (no i32 temp local)!
    const x4 = buf.getX(4);
    const w4 = buf.un(.wrap32, .i32, x4);
    const fl = buf.append(.{ .op = .flags_sub, .ty = .flags, .fl = .{ .w32 = true }, .a = w4, .b = buf.k32(7) });
    const c_eq = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl, .aux16 = O.condMask(0) });
    _ = buf.append(.{ .op = .term_cond, .ty = .void, .fl = .{ .side_fx = true }, .a = c_eq, .b = fl, .aux16 = buf.addImm(0x2000) });

    run(&buf);
    try std.testing.expectEqual(Op.nop, buf.insts[m8].op);
    try std.testing.expectEqual(Op.nop, buf.insts[zx].op);
    try std.testing.expectEqual(Op.nop, buf.insts[sx].op);
    try std.testing.expect(buf.insts[w4].fl.tree);
    try std.testing.expect(buf.insts[x4].fl.tree);
}

test "a64 jit ir opt: v5 eqz32/cmp32 zero-wrap, shl(and) mask drop, and dead self-set_x" {
    var buf: IrBuf = .{};
    buf.reset();
    const x0 = buf.getX(0);
    buf.insts[x0].fl.w32 = true;
    buf.insts[x0].aux16 = 8;
    const x1 = buf.getX(1);
    buf.insts[x1].fl.w32 = true;
    buf.insts[x1].aux16 = 16;

    // 1. eqz32(wrap32(x0)) -> eqz64(x0)
    const ez = buf.un(.eqz32, .i32, buf.un(.wrap32, .i32, x0));
    _ = buf.setX(2, buf.un(.zext32, .i64, ez));
    // 2. cmp32(lt_s, wrap32(x0), wrap32(x1)) -> cmp64(lt_s, x0, x1)
    const cmp = buf.cmp32(.lt_s, buf.un(.wrap32, .i32, x0), buf.un(.wrap32, .i32, x1));
    _ = buf.setX(3, buf.un(.zext32, .i64, cmp));
    // 3. shl64(and64(x4, ~0 >> 3), 3) -> shl64(x4, 3)
    const x4 = buf.getX(4);
    const m = buf.bin(.and64, .i64, x4, buf.k64(u64_all >> 3));
    const sh = buf.bin(.shl64, .i64, m, buf.k64(3));
    _ = buf.setX(5, sh);
    // 4. Dead self-copy set_x(0, x0) -> nop!
    const self_set = buf.setX(0, x0);

    run(&buf);
    try std.testing.expectEqual(Op.eqz64, buf.insts[ez].op);
    try std.testing.expectEqual(Op.cmp64, buf.insts[cmp].op);
    try std.testing.expectEqual(x4, buf.insts[sh].a);
    try std.testing.expect(buf.insts[m].fl.dead);
    try std.testing.expect(buf.insts[self_set].fl.dead);
}

test "a64 jit ir opt: v6 eqz(add/sub), cmp(add/sub, k), sel(1/0, c), and sel(eqz)" {
    var buf: IrBuf = .{};
    buf.reset();
    const x0 = buf.getX(0);
    const w0 = buf.un(.wrap32, .i32, x0);

    // 1. eqz32(sub32(w0, 5)) -> cmp32(eq, w0, 5)
    const sub1 = buf.bin(.sub32, .i32, w0, buf.k32(5));
    const ez1 = buf.un(.eqz32, .i32, sub1);
    _ = buf.setX(1, buf.un(.zext32, .i64, ez1));

    // 2. cmp64(eq, add64(x0, 10), 10) -> eqz64(x0)
    const add1 = buf.bin(.add64, .i64, x0, buf.k64(10));
    const cmp1 = buf.cmp64(.eq, add1, buf.k64(10));
    const zx2 = buf.un(.zext32, .i64, cmp1);
    _ = buf.setX(2, zx2);

    // 3. sel32(a, b, eqz32(w0)) -> sel32(b, a, w0)
    const ka = buf.k32(11);
    const kb = buf.k32(22);
    const ez_c = buf.un(.eqz32, .i32, w0);
    const sel1 = buf.tri(.sel32, .i32, ka, kb, ez_c);
    _ = buf.setX(3, buf.un(.zext32, .i64, sel1));

    // 4. sel64(1, 0, cmp1) -> zext32(cmp1) (and GVN-merged with zx2!)
    const sel2 = buf.tri(.sel64, .i64, buf.k64(1), buf.k64(0), cmp1);
    const set4 = buf.setX(4, sel2);

    run(&buf);
    try std.testing.expectEqual(Op.cmp32, buf.insts[ez1].op);
    try std.testing.expect(buf.insts[sub1].fl.dead);
    try std.testing.expectEqual(Op.eqz64, buf.insts[cmp1].op);
    try std.testing.expect(buf.insts[add1].fl.dead);
    try std.testing.expectEqual(w0, buf.insts[sel1].c);
    try std.testing.expect(buf.insts[ez_c].fl.dead);
    try std.testing.expectEqual(Op.nop, buf.insts[sel2].op);
    try std.testing.expectEqual(zx2, buf.insts[set4].a);
}

test "a64 jit ir opt: v7 cold set_x coalescing, wrap32 multi-use flags, div folds, and narrow shifts" {
    var buf: IrBuf = .{};
    buf.reset();

    // 1. Multi-use get_x(0) feeding wrap32 -> flags_sub AND later add64: wrap32 still treeifies!
    const x0 = buf.getX(0);
    const w0 = buf.un(.wrap32, .i32, x0);
    const fl = buf.append(.{ .op = .flags_sub, .ty = .flags, .fl = .{ .w32 = true }, .a = w0, .b = buf.k32(3) });
    const tc = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl, .aux16 = 0x000f });
    const sum = buf.bin(.add64, .i64, x0, buf.k64(7));
    // Cold deferred set_x(fl.sub = true) for multi-use `sum` coalesces directly into X1
    // ONLY when X1 is unconditionally overwritten on the hot path after `side_exit`!
    _ = buf.append(.{ .op = .set_x, .ty = .void, .fl = .{ .side_fx = true, .sub = true }, .aux = 1, .a = sum });
    _ = buf.append(.{ .op = .side_exit, .ty = .void, .fl = .{ .side_fx = true }, .aux = 0, .aux16 = buf.addImm(0x10040), .a = tc, .b = fl });
    _ = buf.setX(2, buf.bin(.xor64, .i64, sum, buf.k64(1)));
    _ = buf.setX(1, buf.k64(99));

    // 2. udiv32(w, 8) -> shr_u32(w, 3); sdiv32(-100, 7) -> -14; udiv64(x, 0) -> 0
    const w3 = buf.un(.wrap32, .i32, buf.getX(3));
    const ud = buf.bin(.udiv32, .i32, w3, buf.k32(8));
    _ = buf.setX(4, buf.un(.zext32, .i64, ud));
    const sd = buf.bin(.sdiv32, .i32, buf.k32(-100), buf.k32(7));
    _ = buf.setX(5, buf.un(.zext32, .i64, sd));
    const dz = buf.bin(.udiv64, .i64, buf.getX(6), buf.k64(0));
    const set6 = buf.setX(6, dz);

    // 3. cmp32(eq, wrap32(narrow_x7), 5) -> cmp64(eq, narrow_x7, 5)
    const x7 = buf.append(.{ .op = .get_x, .ty = .i64, .aux = 7, .aux16 = 8 });
    const w7 = buf.un(.wrap32, .i32, x7);
    const c7 = buf.cmp32(.eq, w7, buf.k32(5));
    _ = buf.setX(8, buf.un(.zext32, .i64, c7));

    // 4. wrap32(shl64(zext32(w3), 4)) -> shl32(w3, 4)
    const sh = buf.un(.wrap32, .i32, buf.bin(.shl64, .i64, buf.un(.zext32, .i64, w3), buf.k64(4)));
    _ = buf.setX(9, buf.un(.zext32, .i64, sh));

    run(&buf);
    try std.testing.expect(buf.insts[w0].fl.tree);
    try std.testing.expectEqual(@as(u16, @intCast(cm.local(1))), buf.loc[sum]);
    try std.testing.expectEqual(Op.shr_u32, buf.insts[ud].op);
    try std.testing.expectEqual(@as(?u64, @as(u32, @bitCast(@as(i32, -14)))), buf.constVal(sd));
    try std.testing.expectEqual(@as(?u64, 0), buf.constVal(buf.insts[set6].a));
    try std.testing.expectEqual(Op.cmp64, buf.insts[c7].op);
    try std.testing.expectEqual(Op.shl32, buf.insts[sh].op);
}

test "a64 jit ir opt: v8 test_cond lowering, zmask compare folds, pure legacy coalescing, and 2-use wrap32" {
    var buf: IrBuf = .{};
    buf.reset();

    // 1. TST + B.EQ (`test_cond(flags_logic(and32(w, 0xff)), EQ)`) lowers to `eqz32`,
    //    making `flags_logic` dead so `and32` treeifies with ZERO temp locals!
    const x0 = buf.getX(0);
    const w0 = buf.un(.wrap32, .i32, x0);
    const m0 = buf.bin(.and32, .i32, w0, buf.k32(0xff));
    const fl_tst = buf.append(.{ .op = .flags_logic, .ty = .flags, .fl = .{ .w32 = true }, .a = m0 });
    const tc_eq = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl_tst, .aux16 = O.condMask(0) });
    _ = buf.setX(1, buf.un(.zext32, .i64, tc_eq));

    // 2. CMP Xn, #k where Xn is 8-bit zmask and k=300 -> EQ folds to 0, LT_U folds to 1!
    const x2 = buf.append(.{ .op = .get_x, .ty = .i64, .aux = 2, .aux16 = 8 });
    const fl_cmp = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = x2, .b = buf.k64(300) });
    const tc_imp_eq = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl_cmp, .aux16 = O.condMask(0) });
    const tc_imp_lo = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl_cmp, .aux16 = O.condMask(3) });
    _ = buf.setX(3, buf.un(.zext32, .i64, tc_imp_eq));
    _ = buf.setX(4, buf.un(.zext32, .i64, tc_imp_lo));

    // 3. Coalescing across pure non-reading/non-writing legacy_op (e.g. pure SIMD CNT/ADDV)
    const v5 = buf.bin(.xor64, .i64, x0, buf.k64(0x55));
    buf.op_rmask[0] = 0;
    buf.op_wmask[0] = 0;
    _ = buf.append(.{ .op = .legacy_op, .ty = .void, .fl = .{ .side_fx = true, .w32 = true }, .aux = 0 });
    _ = buf.setX(5, v5);
    _ = buf.setX(6, buf.bin(.add64, .i64, v5, buf.k64(1)));

    // 4. 2-use wrap32(get_x(7)) treeifies with zero i32 temp locals when x7 is never clobbered
    const x7 = buf.getX(7);
    const w7 = buf.un(.wrap32, .i32, x7);
    const s7a = buf.bin(.add32, .i32, w7, buf.k32(1));
    const s7b = buf.bin(.xor32, .i32, w7, buf.k32(3));
    _ = buf.setX(8, buf.un(.zext32, .i64, buf.bin(.or32, .i32, s7a, s7b)));

    // 5. and64(sext32_64(x0), 0xffff) drops redundant sext32_64!
    const sx = buf.un(.sext32_64, .i64, x0);
    const am = buf.bin(.and64, .i64, sx, buf.k64(0xffff));
    _ = buf.setX(9, am);

    run(&buf);
    try std.testing.expect(buf.insts[fl_tst].fl.dead);
    try std.testing.expect(buf.insts[m0].fl.tree);
    try std.testing.expectEqual(Op.eqz32, buf.insts[tc_eq].op);
    try std.testing.expectEqual(@as(?u64, 0), buf.constVal(tc_imp_eq));
    try std.testing.expectEqual(@as(?u64, 1), buf.constVal(tc_imp_lo));
    try std.testing.expectEqual(@as(u16, @intCast(cm.local(5))), buf.loc[v5]);
    try std.testing.expect(buf.insts[w7].fl.tree);
    try std.testing.expect(buf.insts[sx].fl.dead);
    try std.testing.expectEqual(x0, buf.insts[am].a);
}

test "a64 jit ir opt: v9 ADRP+ADD const VA forwarding, dead set_x DSE, and fault-visibility preservation" {
    var buf: IrBuf = .{};
    buf.reset();

    // 1. ADRP x1, #0x1000_0000; ADD x1, x1, #0x140 -> folds to k64(0x1000_0140) and kills first set_x(1)!
    const page = buf.k64(0x1000_0000);
    const set_adrp = buf.setX(1, page);
    const g1 = buf.getX(1);
    const va = buf.bin(.add64, .i64, g1, buf.k64(0x140));
    const set_va = buf.setX(1, va);

    // 2. set_x(2, ...) before a potentially faulting legacy_op (fl.w32 = false) MUST survive!
    const set2_before_fault = buf.setX(2, buf.k64(0x2222));
    buf.op_rmask[0] = 0;
    buf.op_wmask[0] = 0;
    _ = buf.append(.{ .op = .legacy_op, .ty = .void, .fl = .{ .side_fx = true }, .aux = 0 });
    const set2_after_fault = buf.setX(2, buf.k64(0x3333));

    // 3. set_x(3, ...) before a pure non-reading legacy_op (fl.w32 = true) + overwrite -> DSE'd!
    const set3_dead = buf.setX(3, buf.k64(0x4444));
    buf.op_rmask[1] = 0;
    buf.op_wmask[1] = 0;
    _ = buf.append(.{ .op = .legacy_op, .ty = .void, .fl = .{ .side_fx = true, .w32 = true }, .aux = 1 });
    const set3_live = buf.setX(3, buf.k64(0x5555));

    // 4. set_x(4, ...) before a folded-never-taken side_exit + overwrite -> DSE'd!
    const set4_dead = buf.setX(4, buf.k64(0x6666));
    _ = buf.append(.{ .op = .side_exit, .ty = .void, .fl = .{ .side_fx = true }, .a = buf.k32(0), .aux16 = buf.addImm(0x9000) });
    const set4_live = buf.setX(4, buf.k64(0x7777));

    // 5. set_x(5, ...) before a live side_exit MUST survive!
    const x6 = buf.getX(6);
    const set5_before_exit = buf.setX(5, buf.k64(0x8888));
    _ = buf.append(.{ .op = .side_exit, .ty = .void, .fl = .{ .side_fx = true }, .a = buf.un(.eqz64, .i32, x6), .aux16 = buf.addImm(0x9004) });
    const set5_after_exit = buf.setX(5, buf.k64(0x9999));

    run(&buf);

    try std.testing.expect(buf.insts[set_adrp].fl.dead);
    try std.testing.expectEqual(@as(?u64, 0x1000_0140), buf.constVal(buf.insts[set_va].a));
    try std.testing.expect(!buf.insts[set2_before_fault].fl.dead);
    try std.testing.expect(!buf.insts[set2_after_fault].fl.dead);
    try std.testing.expect(buf.insts[set3_dead].fl.dead);
    try std.testing.expect(!buf.insts[set3_live].fl.dead);
    try std.testing.expect(buf.insts[set4_dead].fl.dead);
    try std.testing.expect(!buf.insts[set4_live].fl.dead);
    try std.testing.expect(!buf.insts[set5_before_exit].fl.dead);
    try std.testing.expect(!buf.insts[set5_after_exit].fl.dead);
}

test "a64 jit ir opt: v9 fused test_cond (TST NE, CMN flags_add, flags_ccmp unwrap) and CSETM/sel" {
    var buf: IrBuf = .{};
    buf.reset();

    const x0 = buf.getX(0);
    const w0 = buf.un(.wrap32, .i32, x0);
    const x1 = buf.getX(1);

    // 1. TST w0, #0x30 + B.NE -> cmp32(.ne, and32, 0), flags_logic reused as k32(0), and32 treeifies!
    const m0 = buf.bin(.and32, .i32, w0, buf.k32(0x30));
    const fl_tst = buf.append(.{ .op = .flags_logic, .ty = .flags, .fl = .{ .w32 = true }, .a = m0 });
    const tc_ne = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl_tst, .aux16 = O.condMask(1) });
    _ = buf.setX(2, buf.un(.zext32, .i64, tc_ne));

    // 2. CMN w0, #1 + GE (w0 + 1 >= 0 <=> w0 >=s -1) -> single cmp32(.ge_s, w0, -1)!
    const fl_cmn = buf.append(.{ .op = .flags_add, .ty = .flags, .fl = .{ .w32 = true }, .a = w0, .b = buf.k32(1) });
    const tc_ge = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl_cmn, .aux16 = O.condMask(10) });
    _ = buf.setX(3, buf.un(.zext32, .i64, tc_ge));

    // 3. CMN x0, #5 + HI -> single cmp64(.gt_u, x0, -5)!
    const fl_cmn64 = buf.append(.{ .op = .flags_add, .ty = .flags, .a = x0, .b = buf.k64(5) });
    const tc_hi = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl_cmn64, .aux16 = O.condMask(8) });
    _ = buf.setX(4, buf.un(.zext32, .i64, tc_hi));

    // 4. flags_ccmp(k32(1), flags_sub(x0, x1), def) -> unwraps to cmp64(.lt_s, x0, x1)!
    const fl_sub = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = x0, .b = x1 });
    const fl_cc = buf.append(.{ .op = .flags_ccmp, .ty = .flags, .aux = 0, .a = buf.k32(1), .b = fl_sub });
    const tc_lt = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl_cc, .aux16 = O.condMask(11) });
    _ = buf.setX(5, buf.un(.zext32, .i64, tc_lt));

    // 5. CSETM W: sel32(0, -1, cmp) -> add32(cmp, -1); sel64(0, 1, cmp) -> zext32(inverted cmp)!
    const c_eq = buf.cmp32(.eq, w0, buf.k32(9));
    const csetm = buf.tri(.sel32, .i32, buf.k32(0), buf.k32(-1), c_eq);
    _ = buf.setX(6, buf.un(.zext32, .i64, csetm));
    const c_gt = buf.cmp64(.gt_s, x0, x1);
    const sel_inv = buf.tri(.sel64, .i64, buf.k64(0), buf.k64(1), c_gt);
    _ = buf.setX(7, sel_inv);

    run(&buf);

    try std.testing.expectEqual(Op.cmp32, buf.insts[tc_ne].op);
    try std.testing.expect(buf.insts[m0].fl.tree);
    try std.testing.expectEqual(Op.cmp32, buf.insts[tc_ge].op);
    try std.testing.expectEqual(@as(?u64, 0xffff_ffff), buf.constVal(buf.insts[tc_ge].b));
    try std.testing.expectEqual(Op.cmp64, buf.insts[tc_hi].op);
    try std.testing.expectEqual(@as(?u64, 0 -% @as(u64, 5)), buf.constVal(buf.insts[tc_hi].b));
    try std.testing.expectEqual(Op.cmp64, buf.insts[tc_lt].op);
    try std.testing.expect(buf.insts[fl_cc].fl.dead);
    try std.testing.expectEqual(Op.add32, buf.insts[csetm].op);
    try std.testing.expectEqual(Op.zext32, buf.insts[sel_inv].op);
    try std.testing.expectEqual(@as(u8, @intFromEnum(Cmp.le_s)), buf.insts[c_gt].aux);
}

test "a64 jit ir opt: v9 shift-mask bit tests, sext under and+shl, zmask arithmetic, and cancellations" {
    var buf: IrBuf = .{};
    buf.reset();

    const x0 = buf.getX(0);
    const x1 = buf.getX(1);
    const w0 = buf.un(.wrap32, .i32, x0);

    // 1. and64(shl64(sext16_64(x0), 4), 0xffff0) strips redundant sext16_64!
    const sx16 = buf.un(.sext16_64, .i64, x0);
    const sh4 = buf.bin(.shl64, .i64, sx16, buf.k64(4));
    const am = buf.bin(.and64, .i64, sh4, buf.k64(0xffff0));
    _ = buf.setX(2, am);

    // 2. shl64(shr_u64(x0, 3), 3) -> and64(x0, ~7)!
    const sr3 = buf.bin(.shr_u64, .i64, x0, buf.k64(3));
    const sl3 = buf.bin(.shl64, .i64, sr3, buf.k64(3));
    _ = buf.setX(3, sl3);

    // 3. shr_u64(and64(x0, ~0xff), 8) -> shr_u64(x0, 8) (drops dead mask)!
    const m_hi = buf.bin(.and64, .i64, x0, buf.k64(~@as(u64, 0xff)));
    const sr8 = buf.bin(.shr_u64, .i64, m_hi, buf.k64(8));
    _ = buf.setX(4, sr8);

    // 4. shr_s64(shl64(x1, 48), 48) -> sext16_64(x1)!
    const sl48 = buf.bin(.shl64, .i64, x1, buf.k64(48));
    const sa48 = buf.bin(.shr_s64, .i64, sl48, buf.k64(48));
    _ = buf.setX(5, sa48);

    // 5. eqz32(and32(shr_u32(w0, 12), 1)) -> eqz32(and32(w0, 1 << 12)) (drops shr_u32!)
    const sr12 = buf.bin(.shr_u32, .i32, w0, buf.k32(12));
    const bt12 = buf.bin(.and32, .i32, sr12, buf.k32(1));
    const ez12 = buf.un(.eqz32, .i32, bt12);
    _ = buf.setX(6, buf.un(.zext32, .i64, ez12));

    // 6. eqz64(and64(x0, 1 << 63)) -> cmp64(.ge_s, x0, 0)!
    const msb = buf.bin(.and64, .i64, x0, buf.k64(@as(u64, 1) << 63));
    const ez_msb = buf.un(.eqz64, .i32, msb);
    _ = buf.setX(7, buf.un(.zext32, .i64, ez_msb));

    // 7. eqz32(shr_u32(w0, 4)) -> cmp32(.lt_u, w0, 16)!
    const sr4 = buf.bin(.shr_u32, .i32, w0, buf.k32(4));
    const ez4 = buf.un(.eqz32, .i32, sr4);
    _ = buf.setX(8, buf.un(.zext32, .i64, ez4));

    // 8. cmp64(.ne, xor64(x0, x1), 0) -> cmp64(.ne, x0, x1)!
    const xr = buf.bin(.xor64, .i64, x0, x1);
    const c_xr = buf.cmp64(.ne, xr, buf.k64(0));
    _ = buf.setX(9, buf.un(.zext32, .i64, c_xr));

    // 9. add64(sub64(x0, x1), x1) -> x0!
    const diff = buf.bin(.sub64, .i64, x0, x1);
    const back = buf.bin(.add64, .i64, diff, x1);
    const set10 = buf.setX(10, back);

    // 10. Tighter zmask on add64(ldrb_x11, 1) -> 0x1ff eliminates sext32_64!
    const x11 = buf.append(.{ .op = .get_x, .ty = .i64, .aux = 11, .aux16 = 8 });
    const a11 = buf.bin(.add64, .i64, x11, buf.k64(1));
    const sx11 = buf.un(.sext32_64, .i64, a11);
    const set12 = buf.setX(12, sx11);

    run(&buf);

    try std.testing.expect(buf.insts[sx16].fl.dead);
    try std.testing.expectEqual(x0, buf.insts[sh4].a);
    try std.testing.expectEqual(Op.and64, buf.insts[sl3].op);
    try std.testing.expectEqual(@as(?u64, ~@as(u64, 7)), buf.constVal(buf.insts[sl3].b));
    try std.testing.expect(buf.insts[m_hi].fl.dead);
    try std.testing.expectEqual(x0, buf.insts[sr8].a);
    try std.testing.expectEqual(Op.sext16_64, buf.insts[sa48].op);
    try std.testing.expect(buf.insts[sr12].fl.dead);
    try std.testing.expectEqual(@as(?u64, 1 << 12), buf.constVal(buf.insts[bt12].b));
    try std.testing.expectEqual(Op.cmp64, buf.insts[ez_msb].op);
    try std.testing.expectEqual(@as(u8, @intFromEnum(Cmp.ge_s)), buf.insts[ez_msb].aux);
    try std.testing.expectEqual(Op.cmp32, buf.insts[ez4].op);
    try std.testing.expectEqual(@as(?u64, 16), buf.constVal(buf.insts[ez4].b));
    try std.testing.expect(buf.insts[xr].fl.dead);
    try std.testing.expectEqual(x0, buf.insts[set10].a);
    try std.testing.expect(buf.insts[sx11].fl.dead);
    try std.testing.expectEqual(a11, buf.insts[set12].a);
}

test "a64 jit ir opt: mem_load/mem_store zmask, sext drop, i32 narrowing, coalescing, and fault visibility" {
    var buf: IrBuf = .{};
    buf.reset();

    const base = buf.getX(0);

    // 1. Unsigned 8-bit mem_load -> exact zmask 0xff eliminates and64(..., 0xff),
    //    coalesces into cm.local(1), and preserves zmask across a subsequent mem_store!
    const ld8 = buf.append(.{ .op = .mem_load, .ty = .i64, .fl = .{ .side_fx = true }, .aux = 0, .a = base, .aux16 = 0 });
    _ = buf.setX(1, ld8);
    _ = buf.append(.{ .op = .mem_store, .ty = .void, .fl = .{ .side_fx = true }, .aux = 1, .a = buf.bin(.add64, .i64, base, buf.k64(8)), .b = buf.k64(0x1234), .aux16 = 2 });
    const g1 = buf.getX(1);
    const m8 = buf.bin(.and64, .i64, g1, buf.k64(0xff));
    const set2 = buf.setX(2, m8);

    // 2. Signed 32-bit mem_load (LDRSW X) eliminates redundant sext32_64!
    const ldsw = buf.append(.{ .op = .mem_load, .ty = .i64, .fl = .{ .side_fx = true }, .aux = 2, .a = base, .aux16 = 2 | ir_mod.mem_signed });
    const sx32 = buf.un(.sext32_64, .i64, ldsw);
    const set3 = buf.setX(3, sx32);

    // 3. Scratch 32-bit mem_load + add32 + non-faulting mem_store -> narrows BOTH load & store to native i32!
    const ld32_scratch = buf.append(.{ .op = .mem_load, .ty = .i64, .fl = .{ .side_fx = true, .sub = true }, .aux = 3, .a = base, .aux16 = 2 });
    const set4_dead = buf.setX(4, ld32_scratch);
    const w4 = buf.un(.wrap32, .i32, ld32_scratch);
    const inc4 = buf.bin(.add32, .i32, w4, buf.k32(1));
    const zx4 = buf.un(.zext32, .i64, inc4);
    const st32_nf = buf.append(.{ .op = .mem_store, .ty = .void, .fl = .{ .side_fx = true, .sub = true }, .aux = 4, .a = base, .b = zx4, .aux16 = 2 });
    // Overwrite x4 after non-faulting store -> set4_dead is DSE'd!
    const set4_live = buf.setX(4, buf.k64(99));

    // 3b. Single-use mem_load feeding add32 -> set_x narrows to i32 AND treeifies directly into set_x!
    const ld32_tree = buf.append(.{ .op = .mem_load, .ty = .i64, .fl = .{ .side_fx = true }, .aux = 5, .a = base, .aux16 = 2 });
    const w6 = buf.un(.wrap32, .i32, ld32_tree);
    const inc6 = buf.bin(.add32, .i32, w6, buf.k32(7));
    _ = buf.setX(6, buf.un(.zext32, .i64, inc6));

    // 4. set_x BEFORE a potentially faulting mem_load (!fl.sub) MUST survive for exact fault-time visibility!
    const set5_before_fault = buf.setX(5, buf.k64(0x5555));
    const ld_fault = buf.append(.{ .op = .mem_load, .ty = .i64, .fl = .{ .side_fx = true }, .aux = 6, .a = base, .aux16 = 3 });
    _ = buf.setX(5, ld_fault);

    run(&buf);

    // (1) Redundant & 0xff eliminated, ld8 coalesced into cm.local(1)!
    try std.testing.expectEqual(Op.nop, buf.insts[m8].op);
    try std.testing.expectEqual(ld8, buf.insts[set2].a);
    try std.testing.expectEqual(@as(u16, @intCast(cm.local(1))), buf.loc[ld8]);

    // (2) Redundant sext32_64 after LDRSW X eliminated!
    try std.testing.expectEqual(Op.nop, buf.insts[sx32].op);
    try std.testing.expectEqual(ldsw, buf.insts[set3].a);

    // (3) Dead set4 eliminated across no_fault store; ld32 narrowed to .i32 (kept out of tree into st32_nf so its address/host scratch cannot clobber the store's cached host pointer!); st32 narrowed to .i32!
    try std.testing.expect(buf.insts[set4_dead].fl.dead);
    try std.testing.expect(!buf.insts[set4_live].fl.dead);
    try std.testing.expectEqual(Ty.i32, buf.insts[ld32_scratch].ty);
    try std.testing.expect(buf.insts[ld32_scratch].fl.w32);
    try std.testing.expect(!buf.insts[ld32_scratch].fl.tree);
    try std.testing.expect(buf.insts[w4].fl.dead);
    try std.testing.expect(buf.insts[st32_nf].fl.w32);
    try std.testing.expect(buf.insts[zx4].fl.dead);

    // (3b) Single-use mem_load feeding add32 -> set_x narrows to .i32 AND treeifies!
    try std.testing.expectEqual(Ty.i32, buf.insts[ld32_tree].ty);
    try std.testing.expect(buf.insts[ld32_tree].fl.w32);
    try std.testing.expect(buf.insts[ld32_tree].fl.tree);

    // (4) Fault-time architectural register visibility preserved!
    try std.testing.expect(!buf.insts[set5_before_fault].fl.dead);
}

test "a64 jit mem ssa: local.tee emission, zmask preservation across ldr/str, and exact fault-time visibility" {
    const mach = @import("../machine.zig");
    const Machine = mach.Machine;
    const t = std.testing;

    // Program 1: ADD x1, x0, #8; LDR x2, [x1]; ADD x3, x2, #1;
    //            LDRB w4, [x1, #8]; AND w4, w4, #0xff; STR w4, [x1, #16];
    //            LDRSW x5, [x1, #24]; SXTW x5, w5; ADD x6, x0, #32; STR x6, [x1, #32]; SVC
    const prog1 = [_]u32{
        0x9100_2001, // add x1, x0, #8
        0xf940_0022, // ldr x2, [x1]
        0x9100_0443, // add x3, x2, #1
        0x3940_2024, // ldrb w4, [x1, #8]
        0x1200_1c84, // and w4, w4, #0xff
        0xb900_1024, // str w4, [x1, #16]
        0xb980_1825, // ldrsw x5, [x1, #24]
        0x9340_7ca5, // sxtw x5, w5
        0x9100_8006, // add x6, x0, #32
        0xf900_1026, // str x6, [x1, #32]
        mach.svc0,
    };
    {
        var m1 = try Machine.init(t.allocator);
        defer m1.deinit();
        m1.mapData(0x40000, 1);
        std.mem.writeInt(u64, m1.at(0x40008)[0..8], 0x1122_3344_5566_7788, .little);
        std.mem.writeInt(u64, m1.at(0x40010)[0..8], 0xdead_beef_0000_00ab, .little);
        std.mem.writeInt(u64, m1.at(0x40020)[0..8], 0x0000_0000_8000_1234, .little); // negative 32-bit for LDRSW
        m1.regs.x[0] = 0x40000;
        m1.code(0x10000, &prog1);
        // Run twice (compile + execute compiled path)
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m1.run(100));
        try t.expectEqual(@as(u64, 0x40008), m1.regs.x[1]);
        try t.expectEqual(@as(u64, 0x1122_3344_5566_7788), m1.regs.x[2]);
        try t.expectEqual(@as(u64, 0x1122_3344_5566_7789), m1.regs.x[3]);
        try t.expectEqual(@as(u64, 0xab), m1.regs.x[4]);
        try t.expectEqual(@as(u64, 0xffff_ffff_8000_1234), m1.regs.x[5]);
        try t.expectEqual(@as(u64, 0x40020), m1.regs.x[6]);
        try t.expectEqual(@as(u32, 0xab), std.mem.readInt(u32, m1.at(0x40018)[0..4], .little));
        try t.expectEqual(@as(u64, 0x40020), std.mem.readInt(u64, m1.at(0x40028)[0..8], .little));

        // Verify emitted Wasm bytecode: `local.tee` (0x22) emitted on ADD->LDR->ADD chain
        // AND redundant `i64.extend32_s` (0xc4) after `LDRSW` completely eliminated!
        const jc = @import("../../emu/jitcore.zig");
        if (jc.enabled) {
            const st = &m1.cpu.priv.jit;
            try t.expect(st.compiles >= 1);
            try t.expect(st.max_bytes > 0);
            const wasm = st.buf[0..st.max_bytes];
            // Verify at least 2 `local.tee` ops (x1 -> ldr addr, x2 -> add, plus TLB/perm tees)
            var n_tee: usize = 0;
            for (wasm) |b| {
                if (b == jc.W.local_tee) n_tee += 1;
            }
            try t.expect(n_tee >= 2);
            // Verify `i64.extend32_s` (0xc4) was eliminated after `LDRSW x5`!
            try t.expect(std.mem.indexOfScalar(u8, wasm, 0xc4) == null);
        }
    }

    // Program 2: Exact fault-time architectural register visibility on unmapped page!
    // Valid LDR/STR on mapped page, SSA arithmetic updates x1/x2/x3/NZCV, then
    // faulting LDR on unmapped page 0x90000 — x1/x2/x3/NZCV must be 100% exact at fault
    // and x4 (destination of faulting LDR) must remain UNMODIFIED!
    const prog2 = [_]u32{
        0xd280_1541, // movz x1, #0xaa
        0xf900_0001, // str x1, [x0]            (valid store on 0x40000)
        0x9100_0422, // add x2, x1, #1          (SSA forwarded: 0xab)
        0xf100_045f, // cmp x2, #1              (lazy flags: N=0,Z=0,C=1,V=0 -> 0x2000_0000)
        0x9100_0843, // add x3, x2, #2          (0xad)
        0xf940_00e4, // ldr x4, [x7]            (FAULTS on unmapped 0x90000!)
        0xd280_0021, // movz x1, #1             (must NOT run, must NOT DSE x1=0xaa!)
        mach.svc0,
    };
    var m2 = try Machine.init(t.allocator);
    defer m2.deinit();
    m2.mapData(0x40000, 1);
    m2.regs.x[0] = 0x40000;
    m2.regs.x[4] = 0xCAFE_BABE;
    m2.regs.x[7] = 0x90000; // unmapped!
    m2.code(0x10000, &prog2);
    // Warm up once with mapped x7 so block compiles, then fault on unmapped x7!
    m2.regs.x[7] = 0x40000;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m2.run(100));
    // Re-run compiled block with unmapped x7 = 0x90000!
    m2.regs.pc = 0x10000;
    m2.regs.x[0] = 0x40000;
    m2.regs.x[1] = 0;
    m2.regs.x[2] = 0;
    m2.regs.x[3] = 0;
    m2.regs.x[4] = 0xCAFE_BABE;
    m2.regs.x[7] = 0x90000;
    m2.regs.nzcv = 0;
    try t.expectEqual(@as(u32, mach.EV_FAULT), m2.run(100));
    try t.expectEqual(@as(u64, 0x10014), m2.regs.pc); // exact PC of faulting LDR
    try t.expectEqual(@as(u64, 0xaa), m2.regs.x[1]);
    try t.expectEqual(@as(u64, 0xab), m2.regs.x[2]);
    try t.expectEqual(@as(u64, 0xad), m2.regs.x[3]);
    try t.expectEqual(@as(u64, 0xCAFE_BABE), m2.regs.x[4]); // destination untouched on fault!
    try t.expectEqual(@as(u32, 0x2000_0000), m2.regs.nzcv); // exact C=1 flag on fault!
}

test "a64 jit ir opt: tomb_bits last-use liveness, non-faulting mem_load treeification, and wide_mul" {
    var buf: IrBuf = .{};
    buf.reset();
    const x0 = buf.getX(0);
    const x1 = buf.getX(1);
    // Multi-use value `v1 = x0 + x1` used twice -> dead ONLY at its second consumer!
    const v1 = buf.bin(.add64, .i64, x0, x1);
    const v2 = buf.bin(.mul64, .i64, v1, buf.k64(3));
    const v3 = buf.bin(.xor64, .i64, v1, buf.k64(7));
    // Non-faulting mem_load (`fl.sub = true`) consumed across set_x by add64!
    const ld = buf.append(.{
        .op = .mem_load,
        .ty = .i64,
        .fl = .{ .side_fx = true, .sub = true },
        .aux = 0,
        .a = x0,
        .aux16 = 3,
    });
    _ = buf.setX(2, v2);
    const v4 = buf.bin(.add64, .i64, ld, v3);
    // wide_mul: single-use operands treeify when wide_mul=true!
    const w_a = buf.bin(.add64, .i64, x0, buf.k64(5));
    const mh = buf.bin(.mulhu64, .i64, w_a, v4);
    _ = buf.setX(3, mh);

    runWith(&buf, .{ .wide_mul = true });

    // `v1` is non-tree (2 uses: v2 and v3), so `tomb[v2].dead_a == false` and `tomb[v3].dead_a == true`!
    try std.testing.expect(!buf.insts[v1].fl.tree);
    try std.testing.expect(!buf.tomb[v2].dead_a);
    try std.testing.expect(buf.tomb[v3].dead_a);
    // Non-faulting `mem_load` treeified across `set_x(2, v2)` straight into `v4`!
    try std.testing.expect(buf.insts[ld].fl.tree);
    // `w_a` treeified into `mulhu64` when `wide_mul = true`!
    try std.testing.expect(buf.insts[w_a].fl.tree);
}

test "a64 jit w17: LDP/STP SSA lifting, writeback/Rt2 ordering, SSA zero-pair, and exact fault visibility" {
    const mach = @import("../machine.zig");
    const Machine = mach.Machine;
    const t = std.testing;

    // 1. Pre-index STP, signed-offset LDP64, post-index LDP64, LDP32 zmask, LDPSW,
    //    Rt == Rt2 (Rt2 wins), and SSA-folded zero-pair STP (MOV x9, #0; STP x9, xzr, [x0, #32])!
    const prog1 = [_]u32{
        0xa9bf_0c01, // stp x1, x3, [x0, #-16]!    (x0 -= 16; [x0]=x1, [x0+8]=x3)
        0xd280_0009, // movz x9, #0
        0xa902_7c09, // stp x9, xzr, [x0, #32]     (SSA zero-pair store at [x0+32..x0+48])
        0xa940_1404, // ldp x4, x5, [x0]           (x4=x1, x5=x3)
        0x2941_1c06, // ldp w6, w7, [x0, #8]       (w6=lo32(x3), w7=hi32(x3), zero-extended)
        0x6941_2008, // ldpsw x8, x8, [x0, #8]     (Rt==Rt2: x8 = sext32(hi32(x3)))
        0xa8c1_2c0a, // ldp x10, x11, [x0], #16    (post-index: x10=x1, x11=x3, x0 += 16)
        mach.svc0,
    };
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x40000, 1);
        // Pre-fill [0x40120..0x40130] with non-zero bytes to prove zero-pair STP zeroes all 16 bytes.
        std.mem.writeInt(u64, m.at(0x40120)[0..8], 0xdead_beef_cafe_babe, .little);
        std.mem.writeInt(u64, m.at(0x40128)[0..8], 0x1111_2222_3333_4444, .little);
        m.regs.x[0] = 0x40110;
        m.regs.x[1] = 0x1122_3344_5566_7788;
        m.regs.x[3] = 0x8000_0005_0000_0007; // lo32 = 7, hi32 = 0x80000005 (negative i32!)
        m.code(0x10000, &prog1);
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        try t.expectEqual(@as(u64, 0x40110), m.regs.x[0]);
        try t.expectEqual(@as(u64, 0x1122_3344_5566_7788), m.regs.x[4]);
        try t.expectEqual(@as(u64, 0x8000_0005_0000_0007), m.regs.x[5]);
        try t.expectEqual(@as(u64, 0x0000_0007), m.regs.x[6]);
        try t.expectEqual(@as(u64, 0x8000_0005), m.regs.x[7]);
        try t.expectEqual(@as(u64, 0xffff_ffff_8000_0005), m.regs.x[8]);
        try t.expectEqual(@as(u64, 0x1122_3344_5566_7788), m.regs.x[10]);
        try t.expectEqual(@as(u64, 0x8000_0005_0000_0007), m.regs.x[11]);
        try t.expectEqual(@as(u64, 0), std.mem.readInt(u64, m.at(0x40120)[0..8], .little));
        try t.expectEqual(@as(u64, 0), std.mem.readInt(u64, m.at(0x40128)[0..8], .little));
    }

    // 2. Exact fault-time architectural visibility on faulting LDP64_w (unmapped page):
    //    x1/x2 updated before LDP must be visible, while x4/x5/x7 (base) stay untouched!
    const prog2 = [_]u32{
        0xd280_1101, // movz x1, #0x88
        0x9100_0422, // add x2, x1, #1
        0xa8c1_14e4, // ldp x4, x5, [x7], #16  (FAULTS when x7 = 0x90000!)
        0xd280_0021, // movz x1, #1
        mach.svc0,
    };
    var m2 = try Machine.init(t.allocator);
    defer m2.deinit();
    m2.mapData(0x40000, 1);
    m2.code(0x10000, &prog2);
    // Warm up with mapped x7 so JIT compiles the block
    m2.regs.x[7] = 0x40000;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m2.run(100));
    // Re-enter compiled block with unmapped x7 = 0x90000
    m2.regs.pc = 0x10000;
    m2.regs.x[1] = 0;
    m2.regs.x[2] = 0;
    m2.regs.x[4] = 0xAAAA;
    m2.regs.x[5] = 0xBBBB;
    m2.regs.x[7] = 0x90000;
    try t.expectEqual(@as(u32, mach.EV_FAULT), m2.run(100));
    try t.expectEqual(@as(u64, 0x10008), m2.regs.pc);
    try t.expectEqual(@as(u64, 0x88), m2.regs.x[1]);
    try t.expectEqual(@as(u64, 0x89), m2.regs.x[2]);
    try t.expectEqual(@as(u64, 0xAAAA), m2.regs.x[4]);
    try t.expectEqual(@as(u64, 0xBBBB), m2.regs.x[5]);
    try t.expectEqual(@as(u64, 0x90000), m2.regs.x[7]); // writeback NOT applied on fault!
}

test "a64 jit w17: short diamond if-conversion to branchless select with exact instret" {
    const mach = @import("../machine.zig");
    const Machine = mach.Machine;
    const t = std.testing;

    // Superblock with two short diamonds:
    //   0x10000: cmp x0, #5
    //   0x10004: b.ge +12 (-> 0x10010)    ;; skips 2 insns when x0 >= 5
    //   0x10008: add x1, x1, #10
    //   0x1000c: add x2, x2, #20
    //   0x10010: cbz x3, +8 (-> 0x10018)  ;; skips 1 insn when x3 == 0
    //   0x10014: add x1, x1, #1
    //   0x10018: svc #0
    const prog = [_]u32{
        0xf100_141f, // cmp x0, #5
        0x5400_006a, // b.ge .+12
        0x9100_2821, // add x1, x1, #10
        0x9100_5042, // add x2, x2, #20
        0xb400_0043, // cbz x3, .+8
        0x9100_0421, // add x1, x1, #1
        mach.svc0,
    };
    const cases = [_]struct { x0: u64, x3: u64, exp1: u64, exp2: u64, exp_ic: u64 }{
        .{ .x0 = 3, .x3 = 1, .exp1 = 11, .exp2 = 20, .exp_ic = 7 }, // neither skipped
        .{ .x0 = 5, .x3 = 1, .exp1 = 1, .exp2 = 0, .exp_ic = 5 }, // first skipped (-2)
        .{ .x0 = 3, .x3 = 0, .exp1 = 10, .exp2 = 20, .exp_ic = 6 }, // second skipped (-1)
        .{ .x0 = 9, .x3 = 0, .exp1 = 0, .exp2 = 0, .exp_ic = 4 }, // both skipped (-3)
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x10000, &prog);
    for (cases) |tc| {
        m.regs.pc = 0x10000;
        m.regs.x[0] = tc.x0;
        m.regs.x[1] = 0;
        m.regs.x[2] = 0;
        m.regs.x[3] = tc.x3;
        const ic0 = m.cpu.icount;
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        try t.expectEqual(tc.exp1, m.regs.x[1]);
        try t.expectEqual(tc.exp2, m.regs.x[2]);
        try t.expectEqual(tc.exp_ic, m.cpu.icount - ic0);
    }
    const jc = @import("../../emu/jitcore.zig");
    if (jc.enabled) {
        const st = &m.cpu.priv.jit;
        try t.expect(st.compiles >= 1);
        const wasm = st.buf[0..st.max_bytes];
        // Branchless Wasm `select` (0x1b) emitted for the if-converted diamonds!
        try t.expect(std.mem.indexOfScalar(u8, wasm, jc.W.select) != null);
    }
}

test "a64 jit w17: SIMD self-loop loop_lazy parity with CNT + CMP + UADALP + B.NE" {
    const mach = @import("../machine.zig");
    const Machine = mach.Machine;
    const t = std.testing;

    // Exact mem_scan_simd inner loop pattern:
    //   loop:
    //     ldr q1, [x19, x8]
    //     add x8, x8, #16
    //     cnt v1.16b, v1.16b
    //     cmp x8, #128
    //     uadalp v0.8h, v1.16b
    //     b.ne loop
    //   svc #0
    const prog = [_]u32{
        0x3ce8_6a61, // ldr q1, [x19, x8]
        0x9100_4108, // add x8, x8, #16
        0x4e20_5821, // cnt v1.16b, v1.16b
        0xf102_011f, // cmp x8, #128
        0x6e20_6820, // uadalp v0.8h, v1.16b
        0x54ff_ff61, // b.ne .-20
        mach.svc0,
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x40000, 1);
    for (0..128) |idx| m.at(0x40000)[idx] = 0x55; // 4 set bits per byte -> 8 bits per 2 bytes -> 64 per u16 lane over 8 iters!
    m.code(0x10000, &prog);
    // Run 1: full loop to SVC (compiles and runs)
    const exp_v: u128 = (@as(u128, 0x0040_0040_0040_0040) << 64) | 0x0040_0040_0040_0040;
    m.regs.x[19] = 0x40000;
    m.regs.x[8] = 0;
    m.regs.v[0] = 0;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
    try t.expectEqual(@as(u64, 128), m.regs.x[8]);
    // Z=1, C=1 after x8 == 128 (`0x6000_0000`)!
    try t.expectEqual(@as(u32, 0x6000_0000), m.regs.nzcv);
    try t.expectEqual(exp_v, m.regs.v[0]);

    // Run 2: mid-loop budget stop (budget = 18 -> 3 iterations = 48 bytes), verify exact NZCV (`N=1`, `0x8000_0000`)!
    m.regs.pc = 0x10000;
    m.regs.x[8] = 0;
    m.regs.v[0] = 0;
    m.regs.nzcv = 0;
    try t.expectEqual(@as(u32, mach.EV_BUDGET), m.run(18));
    try t.expectEqual(@as(u64, 48), m.regs.x[8]);
    try t.expectEqual(@as(u32, 0x8000_0000), m.regs.nzcv); // 48 - 128 = -80 -> N=1, Z=0, C=0, V=0!
    // Finish remaining 5 iterations + svc
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
    try t.expectEqual(@as(u64, 128), m.regs.x[8]);
    try t.expectEqual(@as(u32, 0x6000_0000), m.regs.nzcv);
    try t.expectEqual(exp_v, m.regs.v[0]);
}

test "a64 jit w18: LocalMap v128 Reg-ABI layout, gemm_lu FMLA+LDP loop_lazy, and cross-cluster v0..v7 parity" {
    const locals_mod = @import("locals.zig");
    const mach = @import("../machine.zig");
    const Machine = mach.Machine;
    const t = std.testing;

    // 1. LocalMap with KV = 0 keeps exact identity params 0..3 and core locals 4..7.
    var lm: locals_mod.LocalMap = .{};
    lm.v2_param_vmask = 0;
    lm.v2_force_v128 = 0;
    lm.build(.{ .read = 1, .write = 1, .vread = 0b101, .vwrite = 0b101 }, .{
        .mem32 = true,
        .simd = true,
        .need_flags = false,
        .need_tpidr = false,
        .has_self_loop = false,
        .fp_level = 0,
        .fp_has_vec = false,
    });
    try t.expectEqual(@as(u32, 4), lm.resolve(cm.l_npc));
    try t.expectEqual(@as(u32, 5), lm.resolve(cm.l_code));
    try t.expectEqual(@as(u32, 6), lm.resolve(cm.l_va));
    try t.expectEqual(@as(u32, 7), lm.resolve(cm.l_e));

    // 2. LocalMap with KV = 3 (`v0, v2, v5` -> mask 0b0010_0101) maps them to params 4, 5, 6
    //    and shifts core locals `l_npc..l_e` to 7..10, while excluding them from Group 4 locals.
    lm.v2_param_vmask = 0b0010_0101;
    lm.v2_force_v128 = 0b0010_0101;
    lm.build(.{ .read = 1, .write = 1, .vread = 0b0011_0101, .vwrite = 0b0010_0101 }, .{
        .mem32 = true,
        .simd = true,
        .need_flags = false,
        .need_tpidr = false,
        .has_self_loop = false,
        .fp_level = 0,
        .fp_has_vec = false,
        .d_only = 0b0000_0101, // v0, v2 forced out of d_only into v128 params!
        .n_q = 0,
    });
    try t.expectEqual(@as(u32, 4), lm.resolve(cm.vloc(0)));
    try t.expectEqual(@as(u32, 5), lm.resolve(cm.vloc(2)));
    try t.expectEqual(@as(u32, 6), lm.resolve(cm.vloc(5)));
    try t.expectEqual(@as(u32, 7), lm.resolve(cm.l_npc));
    try t.expectEqual(@as(u32, 8), lm.resolve(cm.l_code));
    try t.expectEqual(@as(u32, 9), lm.resolve(cm.l_va));
    try t.expectEqual(@as(u32, 10), lm.resolve(cm.l_e));
    // v4 (not in param_vmask) is still allocated in Group 4, and d_only was cleared!
    try t.expectEqual(@as(u16, 0), lm.n_f64);
    try t.expect(lm.resolve(cm.vloc(4)) >= 11);

    // 3. Exact gemm_lu inner-loop pattern (`ldp q17,q18; ldr d16; add x30; cmp x30,#32; fmla; ldp; b.ne`):
    //    verifies exact V2 accumulator & NZCV on full run AND mid-loop budget stop!
    const gemm_prog = [_]u32{
        0xad40_49f1, // ldp q17, q18, [x15]
        0xfc7e_6910, // ldr d16, [x8, x30]
        0x9100_23de, // add x30, x30, #8
        0xf100_83df, // cmp x30, #32
        0x4fd0_1222, // fmla v2.2d, v17.2d, v16.d[0]
        0x4fd0_1243, // fmla v3.2d, v18.2d, v16.d[0]
        0x54ff_ff41, // b.ne .-24
        mach.svc0,
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x40000, 1);
    m.mapData(0x41000, 1);
    const f2: u64 = @bitCast(@as(f64, 2.0));
    const f3: u64 = @bitCast(@as(f64, 3.0));
    const f5: u64 = @bitCast(@as(f64, 5.0));
    // q17 = {2.0, 3.0}, q18 = {3.0, 5.0}, d16[0..4] = {2.0, 2.0, 2.0, 2.0}
    const qmem = m.at(0x40000);
    std.mem.writeInt(u64, qmem[0..8], f2, .little);
    std.mem.writeInt(u64, qmem[8..16], f3, .little);
    std.mem.writeInt(u64, qmem[16..24], f3, .little);
    std.mem.writeInt(u64, qmem[24..32], f5, .little);
    const amem = m.at(0x41000);
    for (0..4) |k| std.mem.writeInt(u64, amem[k * 8 ..][0..8], f2, .little);
    m.code(0x10000, &gemm_prog);

    m.regs.x[15] = 0x40000;
    m.regs.x[8] = 0x41000;
    m.regs.x[30] = 0;
    m.regs.v[2] = 0;
    m.regs.v[3] = 0;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
    try t.expectEqual(@as(u64, 32), m.regs.x[30]);
    try t.expectEqual(@as(u32, 0x6000_0000), m.regs.nzcv);
    const exp_v2_lo: u64 = @bitCast(@as(f64, 16.0)); // 4 * (2*2)
    const exp_v2_hi: u64 = @bitCast(@as(f64, 24.0)); // 4 * (3*2)
    const exp_v3_lo: u64 = @bitCast(@as(f64, 24.0)); // 4 * (3*2)
    const exp_v3_hi: u64 = @bitCast(@as(f64, 40.0)); // 4 * (5*2)
    try t.expectEqual((@as(u128, exp_v2_hi) << 64) | exp_v2_lo, m.regs.v[2]);
    try t.expectEqual((@as(u128, exp_v3_hi) << 64) | exp_v3_lo, m.regs.v[3]);

    // Mid-loop budget stop after 2 iterations (14 insns -> x30 == 16, N=1 -> 0x8000_0000)!
    m.regs.pc = 0x10000;
    m.regs.x[30] = 0;
    m.regs.v[2] = 0;
    m.regs.v[3] = 0;
    m.regs.nzcv = 0;
    try t.expectEqual(@as(u32, mach.EV_BUDGET), m.run(14));
    try t.expectEqual(@as(u64, 16), m.regs.x[30]);
    try t.expectEqual(@as(u32, 0x8000_0000), m.regs.nzcv);
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
    try t.expectEqual((@as(u128, exp_v2_hi) << 64) | exp_v2_lo, m.regs.v[2]);
    try t.expectEqual((@as(u128, exp_v3_hi) << 64) | exp_v3_lo, m.regs.v[3]);
}

test "a64 jit ir opt: cold deferred set_x must not coalesce when hot-path overwrite folds away" {
    var buf: IrBuf = .{};
    buf.reset();

    // Hot path reads X1 (`old_x1`), computes multi-use `sum`, defers `set_x(1, sum, fl.sub = true)`
    // before `side_exit`, then restores `set_x(1, old_x1)` on the hot path.
    // `forward()` folds `set_x(1, old_x1)` away as redundant (since cold `fl.sub = true` does not
    // run on the hot path). `backward()` MUST NOT coalesce `sum` into `cm.local(1)`, or the hot
    // path would clobber X1 with `sum` instead of preserving `old_x1`!
    const x0 = buf.getX(0);
    const old_x1 = buf.getX(1);
    const w0 = buf.un(.wrap32, .i32, x0);
    const fl = buf.append(.{ .op = .flags_sub, .ty = .flags, .fl = .{ .w32 = true }, .a = w0, .b = buf.k32(3) });
    const tc = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl, .aux16 = 0x000f });
    const sum = buf.bin(.add64, .i64, x0, buf.k64(7));
    _ = buf.append(.{ .op = .set_x, .ty = .void, .fl = .{ .side_fx = true, .sub = true }, .aux = 1, .a = sum });
    _ = buf.append(.{ .op = .side_exit, .ty = .void, .fl = .{ .side_fx = true }, .aux = 0, .aux16 = buf.addImm(0x10040), .a = tc, .b = fl });
    _ = buf.setX(2, buf.bin(.xor64, .i64, sum, buf.k64(1)));
    _ = buf.setX(1, old_x1);

    run(&buf);
    try std.testing.expect(buf.loc[sum] != @as(u16, @intCast(cm.local(1))));
}

test "a64 jit ir opt: multi-step CMP + CCMP + CCMP boolean chain folds to branchless and32/or32" {
    const eq_m = cond_masks[0];
    const ne_m = cond_masks[1];

    // 1) `if (x0 == 1 && x1 == 2 && x2 == 3)`:
    //    cmp x0, #1; ccmp x1, #2, #0, eq; ccmp x2, #3, #0, eq; cset x3, eq
    {
        var buf: IrBuf = .{};
        buf.reset();
        const x0 = buf.getX(0);
        const x1 = buf.getX(1);
        const x2 = buf.getX(2);
        const f0 = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = x0, .b = buf.k64(1) });
        const c0 = buf.append(.{ .op = .test_cond, .ty = .i32, .a = f0, .aux16 = eq_m });
        const f1_in = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = x1, .b = buf.k64(2) });
        const f1 = buf.append(.{ .op = .flags_ccmp, .ty = .flags, .aux = 0, .a = c0, .b = f1_in });
        const c1 = buf.append(.{ .op = .test_cond, .ty = .i32, .a = f1, .aux16 = eq_m });
        const f2_in = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = x2, .b = buf.k64(3) });
        const f2 = buf.append(.{ .op = .flags_ccmp, .ty = .flags, .aux = 0, .a = c1, .b = f2_in });
        const c2 = buf.append(.{ .op = .test_cond, .ty = .i32, .a = f2, .aux16 = eq_m });
        _ = buf.setX(3, buf.un(.zext32, .i64, c2));
        run(&buf);

        var n_and: usize = 0;
        var n_cmp: usize = 0;
        for (buf.insts[0..buf.len]) |in| {
            if (in.fl.dead or in.op == .nop) continue;
            try std.testing.expect(in.op != .flags_ccmp);
            try std.testing.expect(in.op != .flags_sub);
            try std.testing.expect(in.op != .test_cond);
            if (in.op == .and32) n_and += 1;
            if (in.op == .cmp64) n_cmp += 1;
        }
        try std.testing.expectEqual(@as(usize, 2), n_and);
        try std.testing.expectEqual(@as(usize, 3), n_cmp);
    }

    // 2) `if (x0 == 1 || x1 == 2 || x2 == 3)`:
    //    cmp x0, #1; ccmp x1, #2, #4, ne; ccmp x2, #3, #4, ne; cset x3, eq
    //    De Morgan inverts `and32(ne, ne)` in place to `or32(eq, eq)`, yielding
    //    `or32(or32(x0 == 1, x1 == 2), x2 == 3)` with ZERO `eqz32` and ZERO `flags_ccmp`!
    {
        var buf: IrBuf = .{};
        buf.reset();
        const x0 = buf.getX(0);
        const x1 = buf.getX(1);
        const x2 = buf.getX(2);
        const f0 = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = x0, .b = buf.k64(1) });
        const c0 = buf.append(.{ .op = .test_cond, .ty = .i32, .a = f0, .aux16 = ne_m });
        const f1_in = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = x1, .b = buf.k64(2) });
        const f1 = buf.append(.{ .op = .flags_ccmp, .ty = .flags, .aux = 4, .a = c0, .b = f1_in });
        const c1 = buf.append(.{ .op = .test_cond, .ty = .i32, .a = f1, .aux16 = ne_m });
        const f2_in = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = x2, .b = buf.k64(3) });
        const f2 = buf.append(.{ .op = .flags_ccmp, .ty = .flags, .aux = 4, .a = c1, .b = f2_in });
        const c2 = buf.append(.{ .op = .test_cond, .ty = .i32, .a = f2, .aux16 = eq_m });
        _ = buf.setX(3, buf.un(.zext32, .i64, c2));
        run(&buf);

        var n_or: usize = 0;
        var n_cmp: usize = 0;
        for (buf.insts[0..buf.len]) |in| {
            if (in.fl.dead or in.op == .nop) continue;
            try std.testing.expect(in.op != .flags_ccmp);
            try std.testing.expect(in.op != .flags_sub);
            try std.testing.expect(in.op != .test_cond);
            try std.testing.expect(in.op != .eqz32);
            if (in.op == .or32) n_or += 1;
            if (in.op == .cmp64) n_cmp += 1;
        }
        try std.testing.expectEqual(@as(usize, 2), n_or);
        try std.testing.expectEqual(@as(usize, 3), n_cmp);
    }
}

test "a64 jit ir opt: interval lattice sext32->zext32, slot_5007 hi32_zero, and negative i32 soundness" {
    // 1. sext32(clz32(w0) << 2) and sext32((w0 & 0x3f) + 8) -> rewritten to zext32 with zmask <= 0x7fff_ffff,
    //    while sext32(w0 | 0x8000_0000) and sext32(0x8000_0000) preserve sign extension!
    {
        var buf: IrBuf = .{};
        buf.reset();
        const x0 = buf.getX(0);
        const w0 = buf.un(.wrap32, .i32, x0);

        const clz = buf.un(.clz32, .i32, w0); // [0, 32]
        const clz_sh = buf.bin(.shl32, .i32, clz, buf.k32(2)); // [0, 128]
        const sx_clz = buf.un(.sext32, .i64, clz_sh);
        _ = buf.setX(1, sx_clz);

        const m3f = buf.bin(.and32, .i32, w0, buf.k32(0x3f)); // [0, 63]
        const plus8 = buf.bin(.add32, .i32, m3f, buf.k32(8)); // [8, 71]
        const sx_add = buf.un(.sext32, .i64, plus8);
        _ = buf.setX(2, sx_add);

        // Negative constant sext32(0x8000_0000) -> 0xffff_ffff_8000_0000
        const sx_neg_k = buf.un(.sext32, .i64, buf.k32(@bitCast(@as(u32, 0x8000_0000))));
        const set3 = buf.setX(3, sx_neg_k);

        // Guaranteed-negative dynamic sext32(w0 | 0x8000_0000) MUST remain sext32!
        const neg_dyn = buf.bin(.or32, .i32, w0, buf.k32(@bitCast(@as(u32, 0x8000_0000))));
        const sx_neg_dyn = buf.un(.sext32, .i64, neg_dyn);
        _ = buf.setX(4, sx_neg_dyn);

        // Unconstrained sext32(w0) MUST remain sext32 (or sext32_64)!
        const sx_uncon = buf.un(.sext32, .i64, w0);
        _ = buf.setX(5, sx_uncon);

        run(&buf);

        try std.testing.expectEqual(Op.zext32, buf.insts[sx_clz].op);
        try std.testing.expect(buf.zmask[sx_clz] <= 0xff);
        try std.testing.expectEqual(Op.zext32, buf.insts[sx_add].op);
        try std.testing.expect(buf.zmask[sx_add] <= 0x7f);
        try std.testing.expectEqual(@as(?u64, 0xffff_ffff_8000_0000), buf.constVal(buf.insts[set3].a));
        try std.testing.expectEqual(Op.sext32, buf.insts[sx_neg_dyn].op);
        try std.testing.expect(buf.insts[sx_uncon].op == .sext32 or buf.insts[sx_uncon].op == .sext32_64);
    }

    // 2. Full slot_5007 pipeline with dominating side_exit guards:
    //    guard size in [160, 131052] -> q = ((size + 3) >> 4) + 1 in [11, 8191]
    //    -> w = q >> 1 in [5, 4095] -> b = 31 - clz32(w) in [2, 11]
    //    -> idx = (b << 2) + (w & 3) in [8, 47]
    //    -> va = 0x0041_2000 + (sext32_64(zext32(idx)) << 3)
    //    Proves: sext32_64 eliminated, zmask[va] <= u32_mask (hi32_zero!),
    //    and redundant bounds check `idx < 48` folds to 1!
    {
        var buf: IrBuf = .{};
        buf.reset();
        const size = buf.getX(0);
        // Use size BEFORE side_exit to prove buf.zmask[size] stays u64_all (soundness!).
        const pre_use = buf.bin(.add64, .i64, size, buf.k64(0x1000));
        _ = buf.setX(9, pre_use);

        const c_lo = buf.cmp64(.lt_u, size, buf.k64(160));
        _ = buf.append(.{ .op = .side_exit, .ty = .void, .fl = .{ .side_fx = true }, .a = c_lo, .aux16 = buf.addImm(0x2000) });
        const c_hi = buf.cmp64(.gt_u, size, buf.k64(131052));
        _ = buf.append(.{ .op = .side_exit, .ty = .void, .fl = .{ .side_fx = true }, .a = c_hi, .aux16 = buf.addImm(0x2004) });

        const q = buf.bin(.add64, .i64, buf.bin(.shr_u64, .i64, buf.bin(.add64, .i64, size, buf.k64(3)), buf.k64(4)), buf.k64(1));
        const w = buf.bin(.shr_u64, .i64, q, buf.k64(1));
        const w32 = buf.un(.wrap32, .i32, w);
        const clz = buf.un(.clz32, .i32, w32); // [20, 29]
        const b = buf.bin(.sub32, .i32, buf.k32(31), clz); // [2, 11] — NO underflow!
        const b_sh = buf.bin(.shl32, .i32, b, buf.k32(2)); // [8, 44]
        const lo2 = buf.bin(.and32, .i32, w32, buf.k32(3)); // [0, 3]
        const idx32 = buf.bin(.add32, .i32, b_sh, lo2); // [8, 47]
        const idx_lt48 = buf.cmp32(.lt_u, idx32, buf.k32(48)); // folds to 1!
        const idx_ge8 = buf.cmp32(.ge_u, idx32, buf.k32(8)); // folds to 1!
        const idx64 = buf.un(.zext32, .i64, idx32);
        const sx = buf.un(.sext32_64, .i64, idx64); // eliminated!
        const off = buf.bin(.shl64, .i64, sx, buf.k64(3)); // [64, 376]
        const va = buf.bin(.add64, .i64, buf.k64(0x0041_2000), off);
        const s1 = buf.setX(1, va);
        const s2 = buf.setX(2, buf.un(.zext32, .i64, idx_lt48));
        const s3 = buf.setX(3, buf.un(.zext32, .i64, idx_ge8));

        run(&buf);

        // Pre-side_exit zmask of `size` MUST remain u64_all!
        try std.testing.expectEqual(u64_all, buf.zmask[size]);
        // `sext32_64` eliminated completely; `va` has hi32_zero (`zmask <= u32_mask`)!
        try std.testing.expectEqual(Op.nop, buf.insts[sx].op);
        try std.testing.expect(buf.zmask[idx32] <= 0x3f);
        try std.testing.expect(buf.zmask[va] <= u32_mask);
        try std.testing.expectEqual(va, buf.insts[s1].a);
        try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[s2].a));
        try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[s3].a));
    }

    // 3. Clang-style unsigned range check `(unsigned)(x - 160) > 130892` + signed bounds check
    {
        var buf: IrBuf = .{};
        buf.reset();
        const x0 = buf.getX(0);
        const diff = buf.bin(.sub64, .i64, x0, buf.k64(160));
        const oob = buf.cmp64(.gt_u, diff, buf.k64(130892));
        _ = buf.append(.{ .op = .side_exit, .ty = .void, .fl = .{ .side_fx = true }, .a = oob, .aux16 = buf.addImm(0x3000) });
        const chk_lo = buf.cmp64(.ge_u, x0, buf.k64(160));
        const chk_hi = buf.cmp64(.le_u, x0, buf.k64(131052));
        const sx = buf.un(.sext32_64, .i64, x0);
        _ = buf.setX(1, sx);
        const s2 = buf.setX(2, buf.un(.zext32, .i64, chk_lo));
        const s3 = buf.setX(3, buf.un(.zext32, .i64, chk_hi));

        // Signed bounds check: if ((int)w1 < 0 || (int)w1 > 500) side_exit
        const w1 = buf.un(.wrap32, .i32, buf.getX(4));
        const s_neg = buf.cmp32(.lt_s, w1, buf.k32(0));
        _ = buf.append(.{ .op = .side_exit, .ty = .void, .fl = .{ .side_fx = true }, .a = s_neg, .aux16 = buf.addImm(0x3004) });
        const s_hi = buf.cmp32(.gt_s, w1, buf.k32(500));
        _ = buf.append(.{ .op = .side_exit, .ty = .void, .fl = .{ .side_fx = true }, .a = s_hi, .aux16 = buf.addImm(0x3008) });
        const sx_w1 = buf.un(.sext32, .i64, w1);
        _ = buf.setX(5, sx_w1);

        run(&buf);
        try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[s2].a));
        try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[s3].a));
        try std.testing.expectEqual(Op.nop, buf.insts[sx].op);
        try std.testing.expectEqual(Op.zext32, buf.insts[sx_w1].op);
        try std.testing.expect(buf.zmask[sx_w1] <= 0x1ff);
    }
}

test "a64 jit ir opt: algebraic x==x identity folding (sub/xor/and/or/cmp/flags_sub, pre- and post-GVN)" {
    // 1. Direct & GVN-exposed identities for sub/xor/and/or/cmp/flags_sub
    {
        var buf: IrBuf = .{};
        buf.reset();
        const x0 = buf.getX(0);
        const w0 = buf.un(.wrap32, .i32, x0);

        // Two separate copies of `x0 + 7` that GVN merges, exposing `a == b`!
        const e1 = buf.bin(.add64, .i64, x0, buf.k64(7));
        const e2 = buf.bin(.add64, .i64, x0, buf.k64(7));
        const g_sub = buf.bin(.sub64, .i64, e1, e2);
        const g_xor = buf.bin(.xor64, .i64, e1, e2);
        const g_and = buf.bin(.and64, .i64, e1, e2);
        const g_or = buf.bin(.or64, .i64, e1, e2);
        const g_eq = buf.cmp64(.eq, e1, e2);
        const g_lt = buf.cmp64(.lt_u, e1, e2);
        const g_le = buf.cmp64(.le_s, e1, e2);
        const g_gt = buf.cmp64(.gt_s, e1, e2);
        const g_fl = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = e1, .b = e2 });
        const g_tc = buf.append(.{ .op = .test_cond, .ty = .i32, .a = g_fl, .aux16 = O.condMask(0) }); // EQ -> 1

        // 32-bit GVN-exposed identities
        const f1 = buf.bin(.add32, .i32, w0, buf.k32(3));
        const f2 = buf.bin(.add32, .i32, w0, buf.k32(3));
        const g_and32 = buf.bin(.and32, .i32, f1, f2);
        const g_ne32 = buf.cmp32(.ne, f1, f2);
        const g_ge32 = buf.cmp32(.ge_u, f1, f2);

        const s1 = buf.setX(1, g_sub);
        const s2 = buf.setX(2, g_xor);
        const s3 = buf.setX(3, g_and);
        const s4 = buf.setX(4, g_or);
        const s5 = buf.setX(5, buf.un(.zext32, .i64, g_eq));
        const s6 = buf.setX(6, buf.un(.zext32, .i64, g_lt));
        const s7 = buf.setX(7, buf.un(.zext32, .i64, g_le));
        const s8 = buf.setX(8, buf.un(.zext32, .i64, g_gt));
        const s9 = buf.setX(9, buf.un(.zext32, .i64, g_and32));
        const s10 = buf.setX(10, buf.un(.zext32, .i64, g_ne32));
        const s11 = buf.setX(11, buf.un(.zext32, .i64, g_ge32));
        const term = buf.append(.{ .op = .term_cond, .ty = .void, .fl = .{ .side_fx = true }, .a = g_tc, .b = g_fl, .aux16 = buf.addImm(0x4000) });

        run(&buf);

        try std.testing.expectEqual(@as(?u64, 0), buf.constVal(buf.insts[s1].a));
        try std.testing.expectEqual(@as(?u64, 0), buf.constVal(buf.insts[s2].a));
        try std.testing.expectEqual(e1, buf.insts[s3].a);
        try std.testing.expectEqual(e1, buf.insts[s4].a);
        try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[s5].a));
        try std.testing.expectEqual(@as(?u64, 0), buf.constVal(buf.insts[s6].a));
        try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[s7].a));
        try std.testing.expectEqual(@as(?u64, 0), buf.constVal(buf.insts[s8].a));
        try std.testing.expectEqual(Op.nop, buf.insts[g_and32].op);
        try std.testing.expectEqual(@as(?u64, 0), buf.constVal(buf.insts[s10].a));
        try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[s11].a));
        _ = s9;
        // `flags_sub(e1, e2)` must be rewritten to constant-operand `flags_sub(k, k)`!
        const live_fl = buf.insts[buf.insts[term].b];
        try std.testing.expectEqual(Op.flags_sub, live_fl.op);
        try std.testing.expect(buf.constVal(live_fl.a) != null);
        try std.testing.expectEqual(live_fl.a, live_fl.b);
        try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[term].a));
    }

    // 2. `CMP x0, x0; pack_nzcv` folds directly to k64(0x6000_0000), and with a preceding
    //    dead/nop slot (e.g. folded `set_x(x0, x0)`), `flags_sub(x0, x0)` reuses it as `k32(0)`!
    {
        var buf: IrBuf = .{};
        buf.reset();
        const x0 = buf.getX(0);
        _ = buf.setX(0, x0); // becomes .nop in forward() -> reusable by gvnPass!
        const fl = buf.append(.{ .op = .flags_sub, .ty = .flags, .a = x0, .b = x0 });
        const pk = buf.un(.pack_nzcv, .i64, fl);
        const set_n = buf.setNzcv(pk);
        const tc = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl, .aux16 = O.condMask(0) });
        const term = buf.append(.{ .op = .term_cond, .ty = .void, .fl = .{ .side_fx = true }, .a = tc, .b = fl, .aux16 = buf.addImm(0x5000) });

        run(&buf);

        try std.testing.expectEqual(@as(?u64, 0x6000_0000), buf.constVal(buf.insts[set_n].a));
        try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[term].a));
        const live_fl = buf.insts[buf.insts[term].b];
        try std.testing.expectEqual(Op.flags_sub, live_fl.op);
        try std.testing.expect(buf.constVal(live_fl.a) != null);
        try std.testing.expectEqual(live_fl.a, live_fl.b);
    }
}

test "a64 jit ir opt: interval overflow, underflow, shl overflow, and select join edge cases" {
    var buf: IrBuf = .{};
    buf.reset();
    const x0 = buf.getX(0);
    const x1 = buf.getX(1);
    const w0 = buf.un(.wrap32, .i32, x0);
    const w1 = buf.un(.wrap32, .i32, x1);

    // 1. add64 wraparound: (x0 & 7) + (u64_all - 3) straddles 2^64 -> MUST NOT fold lt_u(..., 100)!
    const small7 = buf.bin(.and64, .i64, x0, buf.k64(7));
    const wrap_add = buf.bin(.add64, .i64, small7, buf.k64(u64_all - 3));
    const cmp_wrap_add = buf.cmp64(.lt_u, wrap_add, buf.k64(100));
    _ = buf.setX(2, buf.un(.zext32, .i64, cmp_wrap_add));

    // 2. sub32 underflow: (w0 & 7) - 3 straddles 0 -> sext32 MUST NOT rewrite to zext32!
    const small7_32 = buf.bin(.and32, .i32, w0, buf.k32(7));
    const under_sub = buf.bin(.sub32, .i32, small7_32, buf.k32(3));
    const sx_under = buf.un(.sext32, .i64, under_sub);
    _ = buf.setX(3, sx_under);

    // 3. shl32 overflow: (w0 & 0x1fff) << 20 sets bit 31 -> sext32 MUST NOT rewrite to zext32!
    const sh_in = buf.bin(.and32, .i32, w0, buf.k32(0x1fff));
    const sh_ovf = buf.bin(.shl32, .i32, sh_in, buf.k32(20));
    const sx_sh = buf.un(.sext32, .i64, sh_ovf);
    _ = buf.setX(4, sx_sh);

    // 4. select join: sel32([5, 10], [20, 30], w1) -> [5, 30]; lt_u(31) == 1, ge_u(5) == 1, sext32 -> zext32!
    const a_5_10 = buf.bin(.add32, .i32, buf.bin(.and32, .i32, w0, buf.k32(5)), buf.k32(5)); // [5, 10]
    const b_20_30 = buf.bin(.add32, .i32, buf.bin(.and32, .i32, w0, buf.k32(10)), buf.k32(20)); // [20, 30]
    const sel_ok = buf.tri(.sel32, .i32, a_5_10, b_20_30, w1);
    const sel_lt31 = buf.cmp32(.lt_u, sel_ok, buf.k32(31));
    const sel_ge5 = buf.cmp32(.ge_u, sel_ok, buf.k32(5));
    const sx_sel_ok = buf.un(.sext32, .i64, sel_ok);
    _ = buf.setX(5, sx_sel_ok);
    const s6 = buf.setX(6, buf.un(.zext32, .i64, sel_lt31));
    const s7 = buf.setX(7, buf.un(.zext32, .i64, sel_ge5));

    // 5. select join with negative arm: sel32([5, 10], [0x8000_0000, 0x8000_0001], w1) -> sext32 MUST stay sext32!
    const neg_arm = buf.bin(.or32, .i32, buf.bin(.and32, .i32, w0, buf.k32(1)), buf.k32(@bitCast(@as(u32, 0x8000_0000))));
    const sel_neg = buf.tri(.sel32, .i32, a_5_10, neg_arm, w1);
    const sx_sel_neg = buf.un(.sext32, .i64, sel_neg);
    _ = buf.setX(8, sx_sel_neg);

    run(&buf);

    try std.testing.expect(buf.constVal(cmp_wrap_add) == null);
    try std.testing.expectEqual(Op.sext32, buf.insts[sx_under].op);
    try std.testing.expectEqual(Op.sext32, buf.insts[sx_sh].op);
    try std.testing.expectEqual(Op.zext32, buf.insts[sx_sel_ok].op);
    try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[s6].a));
    try std.testing.expectEqual(@as(?u64, 1), buf.constVal(buf.insts[s7].a));
    try std.testing.expectEqual(Op.sext32, buf.insts[sx_sel_neg].op);
}

test "a64 jit ir opt: differential soundness fuzz over all interval transfer functions and compares" {
    const t = std.testing;
    const interesting64 = [_]u64{
        0, 1, 2, 3, 7, 8, 15, 31, 32, 63, 64, 0x7f, 0x80, 0xff,
        0x7fff, 0x8000, 0xffff, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff,
        0x1_0000_0000, 0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000, u64_all - 1, u64_all,
    };
    const interesting32 = [_]u64{
        0, 1, 2, 3, 7, 8, 15, 31, 32, 0x7f, 0x80, 0xff,
        0x7fff, 0x8000, 0xffff, 0x7fff_fffe, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, 0xffff_fffe, 0xffff_ffff,
    };

    var prng = std.Random.DefaultPrng.init(0x5007_5133_cafe_babe);
    const rng = prng.random();

    const checkIv = struct {
        fn check(iv: Interval, val: u64) !void {
            try t.expect(iv.lo <= iv.hi);
            try t.expect(val >= iv.lo and val <= iv.hi);
            try t.expectEqual(@as(u64, 0), val & ~ivKnownMask(iv));
        }
        fn sample(r: std.Random, iv: Interval, pick: usize) u64 {
            return switch (pick) {
                0 => iv.lo,
                1 => iv.hi,
                2 => iv.lo + (iv.hi - iv.lo) / 2,
                else => iv.lo + (r.int(u64) % (iv.hi - iv.lo + 1)),
            };
        }
    };

    // 64-bit transfer functions + compares
    for (0..400) |_| {
        const a0 = if (rng.boolean()) interesting64[rng.uintLessThan(usize, interesting64.len)] else rng.int(u64);
        const a1 = if (rng.boolean()) interesting64[rng.uintLessThan(usize, interesting64.len)] else rng.int(u64);
        const b0 = if (rng.boolean()) interesting64[rng.uintLessThan(usize, interesting64.len)] else rng.int(u64);
        const b1 = if (rng.boolean()) interesting64[rng.uintLessThan(usize, interesting64.len)] else rng.int(u64);
        const ia: Interval = .{ .lo = @min(a0, a1), .hi = @max(a0, a1) };
        const ib: Interval = .{ .lo = @min(b0, b1), .hi = @max(b0, b1) };
        const zma = ivKnownMask(ia);
        const zmb = ivKnownMask(ib);

        const r_add = ivAdd64(ia, ib);
        const r_sub = ivSub64(ia, ib);
        const r_mul = ivMul64(ia, ib);
        const r_and = ivAnd(ia, ib, zma & zmb);
        const r_or = ivOr(ia, ib, zma | zmb);
        const r_xor = ivXor(ia, ib, zma | zmb);
        const r_shl = ivShl64(ia, ib);
        const r_shru = ivShrU64(ia, ib);
        const r_shrs = ivShrS64(ia, ib);
        const r_udiv = ivUdiv(ia, ib);
        const r_sdiv = ivSdiv(ia, ib, false);
        const r_clz = ivClz64(ia);
        const r_ctz = ivCtz64(ia, zma);
        const r_sel = ivSel(ia, ib);
        const r_wrap = ivWrap32(ia, zma);
        const r_sx8 = ivSext(ia, zma, 8);
        const r_sx16 = ivSext(ia, zma, 16);
        const r_sx32 = ivSext(ia, zma, 32);

        for (0..4) |p| {
            const x = checkIv.sample(rng, ia, p);
            const y = checkIv.sample(rng, ib, (p + 1) & 3);
            try checkIv.check(r_add, x +% y);
            try checkIv.check(r_sub, x -% y);
            try checkIv.check(r_mul, x *% y);
            try checkIv.check(r_and, x & y);
            try checkIv.check(r_or, x | y);
            try checkIv.check(r_xor, x ^ y);
            try checkIv.check(r_shl, x << @intCast(y & 63));
            try checkIv.check(r_shru, x >> @intCast(y & 63));
            try checkIv.check(r_shrs, @bitCast(@as(i64, @bitCast(x)) >> @intCast(y & 63)));
            try checkIv.check(r_udiv, if (y == 0) 0 else x / y);
            const sdiv_res: u64 = if (y == 0) 0 else if (@as(i64, @bitCast(y)) == -1) (0 -% x) else @bitCast(@divTrunc(@as(i64, @bitCast(x)), @as(i64, @bitCast(y))));
            try checkIv.check(r_sdiv, sdiv_res);
            try checkIv.check(r_clz, @clz(x));
            try checkIv.check(r_ctz, @ctz(x));
            try checkIv.check(r_sel, if ((p & 1) == 0) x else y);
            try checkIv.check(r_wrap, @as(u32, @truncate(x)));
            try checkIv.check(r_sx8, @bitCast(@as(i64, @as(i8, @bitCast(@as(u8, @truncate(x)))))));
            try checkIv.check(r_sx16, @bitCast(@as(i64, @as(i16, @bitCast(@as(u16, @truncate(x)))))));
            try checkIv.check(r_sx32, @bitCast(@as(i64, @as(i32, @bitCast(@as(u32, @truncate(x)))))));

            inline for (std.meta.fields(Cmp)) |f| {
                const cc: Cmp = @enumFromInt(f.value);
                if (evalCmpInterval(cc, ia, ib, false)) |pred| {
                    try t.expectEqual(@as(i32, pred), evalCmp64(cc, x, y));
                }
            }
        }
    }

    // 32-bit transfer functions + compares
    for (0..400) |_| {
        const a0 = if (rng.boolean()) interesting32[rng.uintLessThan(usize, interesting32.len)] else rng.int(u32);
        const a1 = if (rng.boolean()) interesting32[rng.uintLessThan(usize, interesting32.len)] else rng.int(u32);
        const b0 = if (rng.boolean()) interesting32[rng.uintLessThan(usize, interesting32.len)] else rng.int(u32);
        const b1 = if (rng.boolean()) interesting32[rng.uintLessThan(usize, interesting32.len)] else rng.int(u32);
        const ia: Interval = .{ .lo = @min(a0, a1), .hi = @max(a0, a1) };
        const ib: Interval = .{ .lo = @min(b0, b1), .hi = @max(b0, b1) };
        const zma = ivKnownMask(ia) & u32_mask;
        const zmb = ivKnownMask(ib) & u32_mask;

        const r_add = ivAdd32(ia, ib);
        const r_sub = ivSub32(ia, ib);
        const r_mul = ivMul32(ia, ib);
        const r_and = ivAnd(ia, ib, zma & zmb);
        const r_or = ivOr(ia, ib, (zma | zmb) & u32_mask);
        const r_xor = ivXor(ia, ib, (zma | zmb) & u32_mask);
        const r_shl = ivShl32(ia, ib);
        const r_shru = ivShrU32(ia, ib);
        const r_shrs = ivShrS32(ia, ib);
        const r_udiv = ivUdiv(ia, ib);
        const r_sdiv = ivSdiv(ia, ib, true);
        const r_clz = ivClz32(ia);
        const r_ctz = ivCtz32(ia, zma);
        const r_sel = ivSel(ia, ib);

        for (0..4) |p| {
            const x: u32 = @truncate(checkIv.sample(rng, ia, p));
            const y: u32 = @truncate(checkIv.sample(rng, ib, (p + 1) & 3));
            try checkIv.check(r_add, x +% y);
            try checkIv.check(r_sub, x -% y);
            try checkIv.check(r_mul, x *% y);
            try checkIv.check(r_and, x & y);
            try checkIv.check(r_or, x | y);
            try checkIv.check(r_xor, x ^ y);
            try checkIv.check(r_shl, x << @intCast(y & 31));
            try checkIv.check(r_shru, x >> @intCast(y & 31));
            try checkIv.check(r_shrs, @as(u32, @bitCast(@as(i32, @bitCast(x)) >> @intCast(y & 31))));
            try checkIv.check(r_udiv, if (y == 0) 0 else x / y);
            const sdiv_res: u32 = if (y == 0) 0 else if (@as(i32, @bitCast(y)) == -1) (0 -% x) else @bitCast(@divTrunc(@as(i32, @bitCast(x)), @as(i32, @bitCast(y))));
            try checkIv.check(r_sdiv, sdiv_res);
            try checkIv.check(r_clz, @clz(x));
            try checkIv.check(r_ctz, @ctz(x));
            try checkIv.check(r_sel, if ((p & 1) == 0) x else y);

            inline for (std.meta.fields(Cmp)) |f| {
                const cc: Cmp = @enumFromInt(f.value);
                if (evalCmpInterval(cc, ia, ib, true)) |pred| {
                    try t.expectEqual(@as(i32, pred), evalCmp32(cc, x, y));
                }
            }
        }
    }
}

test "a64 jit ir opt: end-to-end A64 differential parity for slot_5007 SXTW table load and slot_5133 CMP x,x" {
    const mach = @import("../machine.zig");
    const Machine = mach.Machine;
    const t = std.testing;

    // 1. slot_5007 pattern: bounded `idx = ((31 - clz(w)) << 2) + (w & 3)` in [8, 47]
    //    used via `LDR x3, [x1, w2, SXTW #3]`! Verifies exact parity AND no `i64.extend32_s` (0xc4) emitted!
    const prog_sxtw = [_]u32{
        0xf102_801f, // 0: cmp x0, #160
        0x5400_01c3, // 1: b.lo +56 (-> 15: svc)
        0xf140_7c1f, // 2: cmp x0, #0x1f000 (126976)
        0x5400_0188, // 3: b.hi +48 (-> 15: svc)
        0x9100_0c00, // 4: add x0, x0, #3
        0xd344_fc00, // 5: lsr x0, x0, #4
        0x9100_0400, // 6: add x0, x0, #1
        0xd341_fc00, // 7: lsr x0, x0, #1
        0x5ac0_1002, // 8: clz w2, w0
        0x5280_03e4, // 9: movz w4, #31
        0x4b02_0082, // 10: sub w2, w4, w2
        0x531e_7442, // 11: lsl w2, w2, #2
        0x1200_0405, // 12: and w5, w0, #3
        0x0b05_0042, // 13: add w2, w2, w5
        0xf862_d823, // 14: ldr x3, [x1, w2, sxtw #3]
        mach.svc0, // 15: svc #0
    };
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x40000, 1);
        for (0..64) |idx| {
            std.mem.writeInt(u64, m.at(0x40000 + idx * 8)[0..8], 0x5007_0000 + idx, .little);
        }
        m.code(0x10000, &prog_sxtw);
        for ([_]u64{ 160, 256, 1024, 4096, 65536, 126976 }) |sz| {
            const q = ((sz + 3) >> 4) + 1;
            const w: u32 = @truncate(q >> 1);
            const exp_idx: u64 = ((31 - @clz(w)) << 2) + (w & 3);
            m.regs.pc = 0x10000;
            m.regs.x[0] = sz;
            m.regs.x[1] = 0x40000;
            m.regs.x[3] = 0;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
            try t.expectEqual(0x5007_0000 + exp_idx, m.regs.x[3]);
        }
        // Out-of-bounds sizes take the dominating side_exits cleanly without touching x3.
        for ([_]u64{ 10, 0x20000 }) |sz| {
            m.regs.pc = 0x10000;
            m.regs.x[0] = sz;
            m.regs.x[1] = 0x40000;
            m.regs.x[3] = 0x9999;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
            try t.expectEqual(@as(u64, 0x9999), m.regs.x[3]);
        }
        const jc = @import("../../emu/jitcore.zig");
        if (jc.enabled) {
            const st = &m.cpu.priv.jit;
            try t.expect(st.compiles >= 1);
            const wasm = st.buf[0..st.max_bytes];
            // Interval lattice proved idx in [8, 47] <= 0x7fff_ffff, eliminating `i64.extend32_s` (0xc4)!
            try t.expect(std.mem.indexOfScalar(u8, wasm, 0xc4) == null);
        }
    }

    // 2. Negative `i32` index through `LDR x3, [x1, w2, SXTW #3]` MUST still sign-extend (-1 -> -8)!
    const prog_neg = [_]u32{
        0xf862_d823, // ldr x3, [x1, w2, sxtw #3]
        mach.svc0,
    };
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x40000, 1);
        std.mem.writeInt(u64, m.at(0x400f8)[0..8], 0xdead_beef_1234_5678, .little);
        m.code(0x10000, &prog_neg);
        m.regs.x[1] = 0x40100;
        m.regs.x[2] = 0xffff_ffff; // -1 as i32 -> sxtw #3 = -8 -> 0x400f8!
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        try t.expectEqual(@as(u64, 0xdead_beef_1234_5678), m.regs.x[3]);
    }

    // 3. slot_5133 pattern: `SUBS x2, x0, x0; EOR x3, x0, x0; AND x4, x0, x0; ORR x5, x0, x0; CMP x0, x0; CSET x6, EQ; CSET x7, LO`
    const prog_id = [_]u32{
        0xeb00_0002, // subs x2, x0, x0
        0xca00_0003, // eor x3, x0, x0
        0x8a00_0004, // and x4, x0, x0
        0xaa00_0005, // orr x5, x0, x0
        0xeb00_001f, // cmp x0, x0
        0x9a9f_17e6, // cset x6, eq
        0x9a9f_27e7, // cset x7, lo
        mach.svc0,
    };
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.code(0x10000, &prog_id);
        for ([_]u64{ 0, 1, 0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000, u64_all }) |v| {
            m.regs.pc = 0x10000;
            m.regs.x[0] = v;
            m.regs.nzcv = 0;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
            try t.expectEqual(@as(u64, 0), m.regs.x[2]);
            try t.expectEqual(@as(u64, 0), m.regs.x[3]);
            try t.expectEqual(v, m.regs.x[4]);
            try t.expectEqual(v, m.regs.x[5]);
            try t.expectEqual(@as(u64, 1), m.regs.x[6]);
            try t.expectEqual(@as(u64, 0), m.regs.x[7]);
            try t.expectEqual(@as(u32, 0x6000_0000), m.regs.nzcv);
        }
    }
}

