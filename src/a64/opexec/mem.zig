// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Load/store op semantics for the decoded-op tier. Hot scalar, 64-bit pair,
//! and Q immediate/writeback (`memcpy`/`memset`) ops inline into `runOps`
//! (`execHot`); scalar V (`ldr_v`) gets a direct TLB-accelerated helper
//! (`execLdrV`); rare 16-bit writeback/reg-store, 32-bit pair, and Q pair/reg
//! ops are outlined into `execCold` (zero-copy `*const Op`).

const ops = @import("../ops.zig");
const kwemu = @import("../../emu/kwemu.zig");
const ec = @import("common.zig");
const Op = ops.Op;
const H = ops.H;
const Cpu = kwemu.Cpu;
const Next = ec.Next;
const Tlb = ec.Tlb;
const L0Tlb = ec.L0Tlb;

const word = ec.word;
const fld = ec.fld;
const sh = ec.sh;
const slot = ec.slot;
const all = ec.all;
const bitMask = ec.bitMask;
const op2 = ec.op2;
const ext = ec.ext;
const Width = ec.Width;
const ld = ec.ld;
const st = ec.st;
const ldL0 = ec.ldL0;
const stL0 = ec.stL0;
const ld2 = ec.ld2;
const ld2Ldp64 = ec.ld2Ldp64;
const ld2Q = ec.ld2Q;
const st2 = ec.st2;
const stQuad = ec.stQuad;
const stored = ec.stored;
const st_fault = ec.st_fault;

/// True for memory ops outlined into `execCold`.
pub inline fn isCold(comptime h: H) bool {
    return switch (h) {
        .ldr16_w, .str16_w, .str16_r,
        .ldp32, .ldp32_w, .stp32, .stp32_w,
        .ldr_q_r, .str_q_r,
        .ldp_q, .ldp_q_w, .stp_q, .stp_q_w,
        => true,
        else => false,
    };
}

const AddrMode = enum { i, w, r };

inline fn scalarH(comptime T: type, comptime is_load: bool, comptime mode: AddrMode) H {
    return switch (T) {
        u8 => if (is_load) switch (mode) {
            .i => .ldr8_i,
            .w => .ldr8_w,
            .r => .ldr8_r,
        } else switch (mode) {
            .i => .str8_i,
            .w => .str8_w,
            .r => .str8_r,
        },
        u16 => if (is_load) switch (mode) {
            .i => .ldr16_i,
            .w => .ldr16_w,
            .r => .ldr16_r,
        } else switch (mode) {
            .i => .str16_i,
            .w => .str16_w,
            .r => .str16_r,
        },
        u32 => if (is_load) switch (mode) {
            .i => .ldr32_i,
            .w => .ldr32_w,
            .r => .ldr32_r,
        } else switch (mode) {
            .i => .str32_i,
            .w => .str32_w,
            .r => .str32_r,
        },
        u64 => if (is_load) switch (mode) {
            .i => .ldr64_i,
            .w => .ldr64_w,
            .r => .ldr64_r,
        } else switch (mode) {
            .i => .str64_i,
            .w => .str64_w,
            .r => .str64_r,
        },
        else => comptime unreachable,
    };
}

/// Shared scalar load body for Wasm: collapses `_i`/`_w`/`_r` into a single
/// L0-cached TLB probe per width (cuts 11 scalar load arms down to 4).
pub inline fn execScalarLd(comptime T: type, w: u64, o: [*]const Op, x: [*]u64, cpu: *Cpu, tlb_r: [*]const Tlb, l0: *L0Tlb) Next {
    const h: H = @enumFromInt(@as(u8, @truncate(w)));
    const imm = o[0].imm;
    const b = slot(x, w, 2);
    const base = b.*;
    const is_i = h == comptime scalarH(T, true, .i);
    const is_w = if (comptime T == u16) false else (h == comptime scalarH(T, true, .w));
    const va = if (is_i) blk: {
        @branchHint(.likely);
        break :blk base +% imm;
    } else if (is_w)
        base +% (imm & bitMask(w, 48))
    else
        base +% op2(slot(x, w, 3).*, sh(w, 5), sh(w, 6), imm);
    const v = ldL0(T, cpu, tlb_r, l0, va) orelse return .fault;
    if (is_w) b.* = base +% imm;
    slot(x, w, 1).* = if (comptime T == u64) v else ext(v, w);
    return .cont;
}

/// Shared scalar store body for Wasm: collapses `_i`/`_w`/`_r` into a single
/// L0-cached TLB probe per width (cuts 10 scalar store arms down to 4).
pub inline fn execScalarSt(comptime T: type, w: u64, o: [*]const Op, x: [*]u64, cpu: *Cpu, tlb_w: [*]const Tlb, l0: *L0Tlb) Next {
    const h: H = @enumFromInt(@as(u8, @truncate(w)));
    const imm = o[0].imm;
    const b = slot(x, w, 2);
    const base = b.*;
    const is_i = h == comptime scalarH(T, false, .i);
    const is_w = if (comptime T == u16) false else (h == comptime scalarH(T, false, .w));
    const va = if (is_i) blk: {
        @branchHint(.likely);
        break :blk base +% imm;
    } else if (is_w)
        base +% (imm & bitMask(w, 48))
    else
        base +% op2(slot(x, w, 3).*, sh(w, 5), sh(w, 6), imm);
    const r = stL0(T, cpu, tlb_w, l0, va, @truncate(slot(x, w, 1).*));
    if (r == st_fault) return .fault;
    if (is_w) b.* = base +% imm;
    return stored(r);
}

/// Hot scalar, 64-bit pair, and Q immediate/writeback load/store execution
/// (inlined into `runOps`).
pub inline fn execHot(comptime h: H, w: u64, o: [*]const Op, x: [*]u64, cpu: *Cpu, tlb_r: [*]const Tlb, tlb_w: [*]const Tlb, l0: *L0Tlb) Next {
    const imm = o[0].imm;
    switch (h) {
        .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i => {
            const v = ldL0(Width(h), cpu, tlb_r, l0, slot(x, w, 2).* +% imm) orelse return .fault;
            slot(x, w, 1).* = if (h == .ldr64_i) v else ext(v, w);
            return .cont;
        },
        .ldr8_w, .ldr32_w, .ldr64_w => {
            const b = slot(x, w, 2);
            const base = b.*;
            const v = ldL0(Width(h), cpu, tlb_r, l0, base +% (imm & bitMask(w, 48))) orelse return .fault;
            b.* = base +% imm;
            slot(x, w, 1).* = if (h == .ldr64_w) v else ext(v, w);
            return .cont;
        },
        .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => {
            const va = slot(x, w, 2).* +% op2(slot(x, w, 3).*, sh(w, 5), sh(w, 6), imm);
            const v = ldL0(Width(h), cpu, tlb_r, l0, va) orelse return .fault;
            slot(x, w, 1).* = if (h == .ldr64_r) v else ext(v, w);
            return .cont;
        },
        .str8_i, .str16_i, .str32_i, .str64_i => {
            return stored(stL0(Width(h), cpu, tlb_w, l0, slot(x, w, 2).* +% imm, @truncate(slot(x, w, 1).*)));
        },
        .str8_w, .str32_w, .str64_w => {
            const b = slot(x, w, 2);
            const base = b.*;
            const r = stL0(Width(h), cpu, tlb_w, l0, base +% (imm & bitMask(w, 48)), @truncate(slot(x, w, 1).*));
            if (r == st_fault) return .fault;
            b.* = base +% imm;
            return stored(r);
        },
        .str8_r, .str32_r, .str64_r => {
            const va = slot(x, w, 2).* +% op2(slot(x, w, 3).*, sh(w, 5), sh(w, 6), imm);
            return stored(stL0(Width(h), cpu, tlb_w, l0, va, @truncate(slot(x, w, 1).*)));
        },
        .ldp64, .ldp64_w => {
            const wb = h == .ldp64_w;
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (wb) base +% (imm & bitMask(w, 40)) else base +% imm;
            return ld2Ldp64(wb, cpu, tlb_r, va, x, w, imm, b, base);
        },
        .stp64, .stp64_w => {
            const wb = h == .stp64_w;
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (wb) base +% (imm & bitMask(w, 40)) else base +% imm;
            const r = st2(u64, cpu, tlb_w, va, slot(x, w, 1).*, slot(x, w, 3).*);
            if (r == st_fault) return .fault;
            if (wb) b.* = base +% imm;
            return stored(r);
        },
        .ldr_q_i, .ldr_q_w => {
            const wb = h == .ldr_q_w;
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (wb) base +% (imm & bitMask(w, 48)) else base +% imm;
            return ld2Q(wb, cpu, tlb_r, va, x, w, imm, b, base);
        },
        .str_q_i, .str_q_w => {
            const wb = h == .str_q_w;
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (wb) base +% (imm & bitMask(w, 48)) else base +% imm;
            const s: [*]const u64 = @ptrCast(slot(x, w, 1));
            const r = st2(u64, cpu, tlb_w, va, s[0], s[1]);
            if (r == st_fault) return .fault;
            if (wb) b.* = base +% imm;
            return stored(r);
        },
        .ldr_v => {
            const sz = sh(w, 4);
            if (sz == 3) {
                @branchHint(.likely);
                const mode = fld(w, 5);
                const b = slot(x, w, 2);
                const base = b.*;
                const va = if (mode == 0)
                    base +% imm
                else if (mode == 1)
                    base +% (imm & bitMask(w, 48))
                else
                    base +% op2(slot(x, w, 3).*, sh(w, 6), sh(w, 7), imm);
                const v = ldL0(u64, cpu, tlb_r, l0, va) orelse return .fault;
                if (mode == 1) b.* = base +% imm;
                const d: [*]u64 = @ptrCast(slot(x, w, 1));
                d[0] = v;
                d[1] = 0;
                return .cont;
            }
            return execLdrVSlow(w, imm, x, cpu, tlb_r);
        },
        else => comptime unreachable,
    }
}

/// Outlined fallback for non-D (`B`/`H`/`S`) LDR (`ldr_v`).
pub noinline fn execLdrVSlow(w: u64, imm: u64, x: [*]u64, cpu: *Cpu, tlb_r: [*]const Tlb) Next {
    const b = slot(x, w, 2);
    const base = b.*;
    const mode = fld(w, 5);
    const va = switch (mode) {
        0 => base +% imm,
        1 => base +% (imm & bitMask(w, 48)),
        else => base +% op2(slot(x, w, 3).*, sh(w, 6), sh(w, 7), imm),
    };
    const v: u64 = switch (sh(w, 4)) {
        2 => ld(u32, cpu, tlb_r, va) orelse return .fault,
        1 => ld(u16, cpu, tlb_r, va) orelse return .fault,
        else => ld(u8, cpu, tlb_r, va) orelse return .fault,
    };
    if (mode == 1) b.* = base +% imm;
    const d: [*]u64 = @ptrCast(slot(x, w, 1));
    d[0] = v;
    d[1] = 0;
    return .cont;
}

/// Outlined handler for rare 16-bit, 32-bit pair, and Q pair/register-offset
/// loads/stores (zero-copy `*const Op`).
pub noinline fn execCold(o: *const Op, x: [*]u64, cpu: *Cpu) Next {
    const w = word(@ptrCast(o));
    const imm = o.imm;
    const tlb_r: [*]const Tlb = &cpu.priv.tlb_r;
    const tlb_w: [*]const Tlb = &cpu.priv.tlb_w;
    const h: H = @enumFromInt(@as(u8, @truncate(w)));
    switch (h) {
        .ldr16_w => {
            const b = slot(x, w, 2);
            const base = b.*;
            const v = ld(u16, cpu, tlb_r, base +% (imm & bitMask(w, 48))) orelse return .fault;
            b.* = base +% imm;
            slot(x, w, 1).* = ext(v, w);
            return .cont;
        },
        .str16_w => {
            const b = slot(x, w, 2);
            const base = b.*;
            const r = st(u16, cpu, tlb_w, base +% (imm & bitMask(w, 48)), @truncate(slot(x, w, 1).*));
            if (r == st_fault) return .fault;
            b.* = base +% imm;
            return stored(r);
        },
        .str16_r => {
            const va = slot(x, w, 2).* +% op2(slot(x, w, 3).*, sh(w, 5), sh(w, 6), imm);
            return stored(st(u16, cpu, tlb_w, va, @truncate(slot(x, w, 1).*)));
        },
        .ldp32, .ldp32_w => {
            const wb = h == .ldp32_w;
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (wb) base +% (imm & bitMask(w, 40)) else base +% imm;
            const v = ld2(u32, cpu, tlb_r, va) orelse return .fault;
            if (wb) b.* = base +% imm;
            // LDPSW: d = 32; unsigned LDP W has d = 0 (already zero-extended).
            const s = sh(w, 4);
            if (s == 0) {
                @branchHint(.likely);
                slot(x, w, 1).* = v.a;
                slot(x, w, 3).* = v.b;
            } else {
                slot(x, w, 1).* = @bitCast(@as(i64, @bitCast(v.a << 32)) >> 32);
                slot(x, w, 3).* = @bitCast(@as(i64, @bitCast(v.b << 32)) >> 32);
            }
            return .cont;
        },
        .stp32, .stp32_w => {
            const wb = h == .stp32_w;
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (wb) base +% (imm & bitMask(w, 40)) else base +% imm;
            const r = st2(u32, cpu, tlb_w, va, slot(x, w, 1).*, slot(x, w, 3).*);
            if (r == st_fault) return .fault;
            if (wb) b.* = base +% imm;
            return stored(r);
        },
        .ldr_q_r => {
            const va = slot(x, w, 2).* +% op2(slot(x, w, 3).*, sh(w, 5), sh(w, 6), imm);
            const v = ld2(u64, cpu, tlb_r, va) orelse return .fault;
            const d: [*]u64 = @ptrCast(slot(x, w, 1));
            d[0] = v.a;
            d[1] = v.b;
            return .cont;
        },
        .str_q_r => {
            const va = slot(x, w, 2).* +% op2(slot(x, w, 3).*, sh(w, 5), sh(w, 6), imm);
            const s: [*]const u64 = @ptrCast(slot(x, w, 1));
            return stored(st2(u64, cpu, tlb_w, va, s[0], s[1]));
        },
        .ldp_q, .ldp_q_w => {
            const wb = h == .ldp_q_w;
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (wb) base +% (imm & all(fld(w, 5))) else base +% imm;
            const lo = ld2(u64, cpu, tlb_r, va) orelse return .fault;
            const hi = ld2(u64, cpu, tlb_r, va +% 16) orelse return .fault;
            if (wb) b.* = base +% imm;
            const d1: [*]u64 = @ptrCast(slot(x, w, 1));
            d1[0] = lo.a;
            d1[1] = lo.b;
            const d2: [*]u64 = @ptrCast(slot(x, w, 3));
            d2[0] = hi.a;
            d2[1] = hi.b;
            return .cont;
        },
        .stp_q, .stp_q_w => {
            const wb = h == .stp_q_w;
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (wb) base +% (imm & all(fld(w, 5))) else base +% imm;
            const s1: [*]const u64 = @ptrCast(slot(x, w, 1));
            const s2: [*]const u64 = @ptrCast(slot(x, w, 3));
            const r = stQuad(cpu, tlb_w, va, s1, s2);
            if (r == st_fault) return .fault;
            if (wb) b.* = base +% imm;
            return stored(r);
        },
        else => unreachable,
    }
}
