// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Integer ALU, bitfield, shift, multiply, and divide op semantics for the
//! decoded-op tier. Split into hot inline ops (`execHot`) and cold/complex
//! outlined ops (`execCold`, zero-copy `*const Op`) so `runOps` stays compact
//! for LLVM and Wasm JIT register allocators.

const std = @import("std");
const c = @import("../common.zig");
const ops = @import("../ops.zig");
const ec = @import("common.zig");
const Op = ops.Op;
const H = ops.H;

const ones = ec.ones;
const word = ec.word;
const fld = ec.fld;
const sh = ec.sh;
const slot = ec.slot;
const nzcvPtr = ec.nzcvPtr;
const all = ec.all;
const bitMask = ec.bitMask;
const condTaken = ec.condTaken;
const addFlags = ec.addFlags;
const addFlags01 = ec.addFlags01;
const logicFlags = ec.logicFlags;
const op2 = ec.op2;

/// True for rare/complex integer ALU ops outlined into `execCold`.
pub inline fn isCold(comptime h: H) bool {
    return switch (h) {
        .bfm, .maddl, .umulh, .smulh, .udiv, .sdiv, .rev1, .adc => true,
        else => false,
    };
}

/// Hot integer ALU op execution (inlined into `runOps`'s dispatch switch).
pub inline fn execHot(comptime h: H, w: u64, o: [*]const Op, x: [*]u64) void {
    const imm = o[0].imm;
    switch (h) {
        .nop => {},
        .movi => {
            slot(x, w, 1).* = imm;
        },
        .movk => {
            const d = slot(x, w, 1);
            d.* = (d.* & imm) | (((w >> 40) & 0xffff) << sh(w, 4));
        },
        .mov => {
            slot(x, w, 1).* = slot(x, w, 2).* & imm;
        },
        .add_i => {
            slot(x, w, 1).* = (slot(x, w, 2).* +% imm) & (ones >> sh(w, 4));
        },
        .adds_i => {
            const cw = sh(w, 4);
            const r = addFlags01(slot(x, w, 2).* << cw, imm, fld(w, 5));
            nzcvPtr(x).* = r.f;
            slot(x, w, 1).* = (r.r >> cw) & bitMask(w, 48);
        },
        .logic_i => {
            const a = slot(x, w, 2).*;
            slot(x, w, 1).* = (((a & imm) & bitMask(w, 40)) | ((a ^ imm) & bitMask(w, 41))) & (ones >> sh(w, 4));
        },
        .ands_i => {
            const r = slot(x, w, 2).* & imm;
            nzcvPtr(x).* = logicFlags(r << sh(w, 4));
            slot(x, w, 1).* = r & bitMask(w, 48);
        },
        .addsub_r => {
            const g = fld(w, 7);
            const b = op2(slot(x, w, 3).*, sh(w, 4), sh(w, 5), imm) ^ bitMask(w, 56);
            slot(x, w, 1).* = (slot(x, w, 2).* +% b +% (g & 1)) & (ones >> @intCast((g & 8) << 2));
        },
        .addsubs_r => {
            const g = fld(w, 7);
            const cw: u6 = @intCast((g & 8) << 2);
            const b = (op2(slot(x, w, 3).*, sh(w, 4), sh(w, 5), imm) << cw) ^ bitMask(w, 56);
            const r = addFlags01(slot(x, w, 2).* << cw, b, g & 1);
            nzcvPtr(x).* = r.f;
            slot(x, w, 1).* = (r.r >> cw) & bitMask(w, 57);
        },
        .add_rr => {
            const g = fld(w, 7);
            const b = slot(x, w, 3).* ^ bitMask(w, 56);
            slot(x, w, 1).* = (slot(x, w, 2).* +% b +% (g & 1)) & (ones >> @intCast((g & 8) << 2));
        },
        .adds_rr => {
            const g = fld(w, 7);
            const cw: u6 = @intCast((g & 8) << 2);
            const r = addFlags01(slot(x, w, 2).* << cw, (slot(x, w, 3).* << cw) ^ bitMask(w, 56), g & 1);
            nzcvPtr(x).* = r.f;
            slot(x, w, 1).* = (r.r >> cw) & bitMask(w, 57);
        },
        .logic_r => {
            const g = fld(w, 7);
            const a = slot(x, w, 2).*;
            const b = op2(slot(x, w, 3).*, sh(w, 4), sh(w, 5), imm) ^ bitMask(w, 58);
            slot(x, w, 1).* = (((a & b) & bitMask(w, 56)) | ((a ^ b) & bitMask(w, 57))) & (ones >> @intCast((g & 8) << 2));
        },
        .logic_ror => {
            const g = fld(w, 7);
            const cw: u6 = @intCast((g & 8) << 2);
            const m = ones >> cw;
            const v = slot(x, w, 3).*;
            const b = std.math.rotr(u64, (v & m) | ((v << cw) & ~m), sh(w, 4)) ^ bitMask(w, 58);
            const a = slot(x, w, 2).*;
            slot(x, w, 1).* = (((a & b) & bitMask(w, 56)) | ((a ^ b) & bitMask(w, 57))) & m;
        },
        .ands_r => {
            const g = fld(w, 7);
            const cw: u6 = @intCast((g & 8) << 2);
            const b = op2(slot(x, w, 3).*, sh(w, 4), sh(w, 5), imm) ^ bitMask(w, 58);
            const r = (slot(x, w, 2).* & b) << cw;
            nzcvPtr(x).* = logicFlags(r);
            slot(x, w, 1).* = (r >> cw) & bitMask(w, 57);
        },
        .ubfm => {
            slot(x, w, 1).* = ((slot(x, w, 2).* << sh(w, 4)) >> sh(w, 5)) << sh(w, 6);
        },
        .sbfm => {
            const t: i64 = @bitCast(slot(x, w, 2).* << sh(w, 4));
            slot(x, w, 1).* = (@as(u64, @bitCast(t >> sh(w, 5))) << sh(w, 6)) & (ones >> sh(w, 7));
        },
        .extr => {
            const lsb = sh(w, 4);
            const cw = sh(w, 5);
            const m = ones >> cw;
            const hi = slot(x, w, 2).*;
            const lo = (slot(x, w, 3).* & m) | ((hi << cw) & ~m);
            slot(x, w, 1).* = ((lo >> lsb) | (hi << @intCast(64 - @as(u7, lsb)))) & m;
        },
        .lslv, .lsrv, .asrv, .rorv => {
            const cw = sh(w, 4);
            const m = ones >> cw;
            const a = slot(x, w, 2).*;
            const s: u6 = @truncate(slot(x, w, 3).* & (@as(u64, 63) >> @intCast(cw >> 5)));
            slot(x, w, 1).* = switch (h) {
                .lslv => (a << s) & m,
                .lsrv => (a & m) >> s,
                .asrv => @as(u64, @bitCast(@as(i64, @bitCast(a << cw)) >> @intCast(@as(u7, s) + cw))) & m,
                .rorv => blk: {
                    const t = (a & m) | ((a << cw) & ~m);
                    break :blk std.math.rotr(u64, t, s) & m;
                },
                else => comptime unreachable,
            };
        },
        .csel => {
            const r = if (condTaken(x, imm)) slot(x, w, 2).* else (slot(x, w, 3).* ^ all((imm >> 17) & 1)) +% ((imm >> 16) & 1);
            slot(x, w, 1).* = r & (ones >> @intCast(((imm >> 18) & 1) << 5));
        },
        .ccmp => {
            const cw = sh(w, 4);
            const sub = (imm >> 20) & 1;
            const b = ((slot(x, w, 3).* +% (imm >> 24)) << cw) ^ all(sub);
            const f = addFlags01(slot(x, w, 2).* << cw, b, sub).f;
            nzcvPtr(x).* = if (condTaken(x, imm)) f else @as(u32, @truncate((imm >> 16) & 15)) << 28;
        },
        .madd => {
            const sub = fld(w, 5);
            const p = (slot(x, w, 2).* *% slot(x, w, 3).*) ^ bitMask(w, 40);
            slot(x, w, 1).* = (slot(x, w, 4).* +% p +% sub) & (ones >> sh(w, 6));
        },
        else => comptime unreachable,
    }
}

/// RBIT, REV16, REV32, REV, CLZ, CLS (dp_reg's semantics).
inline fn rev1(x: [*]u64, w: u64) void {
    const dp = @import("../dp_reg.zig");
    const sf = fld(w, 5) == 0;
    const a = slot(x, w, 2).*;
    slot(x, w, 1).* = switch (fld(w, 4)) {
        0 => if (sf) @bitReverse(a) else @bitReverse(@as(u32, @truncate(a))),
        1 => dp.rev16(a) & (ones >> sh(w, 5)),
        2 => if (sf) dp.rev32(a) else @byteSwap(@as(u32, @truncate(a))),
        3 => @byteSwap(a),
        4 => if (sf) @clz(a) else @clz(@as(u32, @truncate(a))),
        else => @call(.never_inline, dp.cls, .{ sf, a }),
    };
}

/// SDIV at 32 (sf = false) or 64 bits: towards zero, 0 for a zero divisor,
/// MIN / -1 = MIN (dp_reg.sdiv).
fn sdiv(sf: bool, a: u64, b: u64) u64 {
    return @import("../dp_reg.zig").sdiv(sf, a, b);
}

/// Outlined handler for rare/complex integer ALU ops (zero-copy `*const Op`,
/// no fault possible, returns `void` so `runOps` continues unconditionally).
pub noinline fn execCold(o: *const Op, x: [*]u64) void {
    const w = word(@ptrCast(o));
    const imm = o.imm;
    switch (@as(H, @enumFromInt(@as(u8, @truncate(w))))) {
        .bfm => {
            const d = slot(x, w, 1);
            const v = ((slot(x, w, 2).* << sh(w, 4)) >> sh(w, 5)) << sh(w, 6);
            d.* = ((d.* & ~imm) | v) & (ones >> sh(w, 7));
        },
        .maddl => {
            const sub = fld(w, 5);
            const em = ones >> @intCast((fld(w, 6) ^ 1) << 5);
            const n = @as(u64, @bitCast(@as(i64, @bitCast(slot(x, w, 2).* << 32)) >> 32)) & em;
            const m = @as(u64, @bitCast(@as(i64, @bitCast(slot(x, w, 3).* << 32)) >> 32)) & em;
            slot(x, w, 1).* = slot(x, w, 4).* +% ((n *% m) ^ bitMask(w, 40)) +% sub;
        },
        .umulh => {
            slot(x, w, 1).* = c.fpu.mul64(slot(x, w, 2).*, slot(x, w, 3).*).hi;
        },
        .smulh => {
            slot(x, w, 1).* = c.fpu.mulh(slot(x, w, 2).*, slot(x, w, 3).*);
        },
        .udiv => {
            const m = ones >> sh(w, 4);
            const b = slot(x, w, 3).* & m;
            slot(x, w, 1).* = if (b == 0) 0 else (slot(x, w, 2).* & m) / b;
        },
        .sdiv => {
            // W operands are the low halves (dp_reg.sdiv tests the divisor
            // for 0 before it narrows it).
            const m = ones >> sh(w, 4);
            slot(x, w, 1).* = sdiv(sh(w, 4) == 0, slot(x, w, 2).* & m, slot(x, w, 3).* & m);
        },
        .rev1 => rev1(x, w),
        .adc => {
            const g = fld(w, 7);
            const cw: u6 = @intCast((g & 8) << 2);
            const nz = nzcvPtr(x);
            const cin: u64 = (nz.* >> 29) & 1;
            // Carry in at bit cw: the W form's low halves must stay zero.
            const r = addFlags(slot(x, w, 2).* << cw, (slot(x, w, 3).* ^ all(g & 1)) << cw, cin << cw);
            if (g & 2 != 0) nz.* = r.f;
            slot(x, w, 1).* = (r.r >> cw) & all((g >> 2) & 1);
        },
        else => unreachable,
    }
}
