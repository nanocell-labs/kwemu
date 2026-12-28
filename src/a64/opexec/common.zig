// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Shared primitives for the decoded-op executor (`opexec.zig` and its
//! submodules): exit status, zero-copy output struct, bit/field/slot accessors,
//! flag helpers, and TLB-backed memory helpers.
//!
//! No error unions cross non-inlined calls here: on Wasm, returning an error
//! union from a non-inlined function allocates a shadow-stack slot and forces
//! `runOps` to maintain a stack frame on every call (a64/performance.md).

const std = @import("std");
const builtin = @import("builtin");
const ops = @import("../ops.zig");
const kwemu = @import("../../emu/kwemu.zig");
const Op = ops.Op;
const H = ops.H;
const Cpu = kwemu.Cpu;
const Block = kwemu.Block;

/// How an op left the block.
pub const Next = enum(u8) {
    /// Continue with the next op.
    cont,
    /// The block's terminator ran; pc is set.
    done,
    /// This op faulted (no effect; earlier ops retired).
    fault,
    /// This (generic) op trapped (Hart.trap says why); pc is on it.
    trap,
    /// This op retired and the block must stop after it (a store hit
    /// decoded code, IC IVAU).
    stop,
    /// This (generic) op is MRS CNTVCT_EL0; `run` supplies the count
    /// (branch.finishCounter) and resumes after it.
    counter,
    /// This side exit was taken; pc is set.
    side,
};

/// In-place output written by `runOps` (zero-copy: avoids returning a 32-byte
/// struct by value through a hidden `sret` pointer; `Next` returns in a
/// register).
pub const RunOut = struct {
    op: [*]const Op,
    left: u64,
    blk: *const Block,
};

pub const ones: u64 = std.math.maxInt(u64);

/// The first 8 bytes of an op in one load (zero-copy pointer dereference).
pub inline fn word(o: [*]const Op) u64 {
    return @as(*const u64, @ptrCast(o)).*;
}

/// Field byte k of the op word (1 = a ... 7 = g).
pub inline fn fld(w: u64, comptime k: u6) u64 {
    return (w >> (8 * k)) & 0xff;
}

/// A shift count from field k.
pub inline fn sh(w: u64, comptime k: u6) u6 {
    return @truncate(w >> (8 * k));
}

/// The register slot named by field byte k.
pub inline fn slot(x: [*]u64, w: u64, comptime k: u6) *u64 {
    if (comptime !builtin.cpu.arch.isWasm()) {
        return &x[@intCast((w >> (8 * k)) & 0xff)];
    }
    const off: usize = @intCast((w >> (8 * k - 3)) & (0xff << 3));
    return @ptrFromInt(@intFromPtr(x) + off);
}

pub inline fn nzcvPtr(x: [*]u64) *u32 {
    return @ptrCast(x + ops.nzcv_slot);
}

/// 0 -> 0, else all ones.
pub inline fn all(v: u64) u64 {
    return 0 -% v;
}

/// Sign-extend bit `bitpos` of `w` to all 64 bits (0 -> 0, 1 -> all ones).
/// Compiles to a single `sbfx` on ARM64 and two shifts on Wasm.
pub inline fn bitMask(w: u64, comptime bitpos: u6) u64 {
    return @bitCast(@as(i64, @bitCast(w << (63 - bitpos))) >> 63);
}

pub inline fn condTaken(x: [*]u64, mask: u64) bool {
    return (mask >> @intCast(nzcvPtr(x).* >> 28)) & 1 != 0;
}

pub const AddRes = struct { r: u64, f: u32 };

/// Result and NZCV of a + b + cin (cin 0 or 1) on 64-bit operands; a 32-bit
/// operation passes its operands shifted left by 32, which gives the same
/// flags, and its result is r >> 32.
pub inline fn addFlags(a: u64, b: u64, cin: u64) AddRes {
    const r = a +% b +% cin;
    const cy_word = (a & b) | ((a | b) & ~r);
    const n: u32 = @truncate((r >> 32) & 0x8000_0000);
    const z: u32 = @as(u32, @intFromBool(r == 0)) << 30;
    const cy: u32 = @truncate((cy_word >> 34) & 0x2000_0000);
    const v: u32 = @truncate((((a ^ r) & (b ^ r)) >> 35) & 0x1000_0000);
    return .{ .r = r, .f = n | z | cy | v };
}

/// Fast path of `addFlags` when `cin` is strictly 0 or 1 (all ADDS/SUBS/CMP/
/// CMN/CCMP forms; NOT `adc`, whose 32-bit carry-in is at bit 32). On AArch64
/// hosts, hardware `adcs` + `mrs nzcv` computes the exact 4-bit NZCV in 3 ops.
pub inline fn addFlags01(a: u64, b: u64, cin: u64) AddRes {
    if (comptime builtin.cpu.arch == .aarch64) {
        var r: u64 = undefined;
        var f: u64 = undefined;
        asm (
            \\cmp %[cin], #1
            \\adcs %[r], %[a], %[b]
            \\mrs %[f], nzcv
            : [r] "=&r" (r),
              [f] "=r" (f),
            : [a] "r" (a),
              [b] "r" (b),
              [cin] "r" (cin),
            : .{ .nzcv = true }
        );
        return .{ .r = r, .f = @truncate(f) };
    }
    return addFlags(a, b, cin);
}

/// NZ of a logical result shifted left by 0 or 32 (C = V = 0).
pub inline fn logicFlags(r: u64) u32 {
    if (comptime builtin.cpu.arch == .aarch64) {
        var f: u64 = undefined;
        asm (
            \\tst %[r], %[r]
            \\mrs %[f], nzcv
            : [f] "=r" (f),
            : [r] "r" (r),
            : .{ .nzcv = true }
        );
        return @truncate(f);
    }
    const n: u32 = @truncate((r >> 32) & 0x8000_0000);
    const z: u32 = @as(u32, @intFromBool(r == 0)) << 30;
    return n | z;
}

/// Operand 2: ((v << s1) >>a s2) & mask.
pub inline fn op2(v: u64, s1: u6, s2: u6, mask: u64) u64 {
    const t: i64 = @bitCast(v << s1);
    return @as(u64, @bitCast(t >> s2)) & mask;
}

/// Load result: sign extension by d (0 = none) and a 32-bit mask by g.
pub inline fn ext(v: u64, w: u64) u64 {
    const s = sh(w, 4);
    if (s == 0) {
        @branchHint(.likely);
        return v;
    }
    const t: i64 = @bitCast(v << s);
    return @as(u64, @bitCast(t >> s)) & (ones >> @intCast((w >> 51) & 32));
}

pub inline fn Width(comptime h: H) type {
    return switch (h) {
        .ldr8_i, .ldr8_w, .ldr8_r, .str8_i, .str8_w, .str8_r => u8,
        .ldr16_i, .ldr16_w, .ldr16_r, .str16_i, .str16_w, .str16_r => u16,
        .ldr32_i, .ldr32_w, .ldr32_r, .str32_i, .str32_w, .str32_r, .ldp32, .ldp32_w, .stp32, .stp32_w => u32,
        else => u64,
    };
}

// ---- memory accesses ------------------------------------------------------------

pub const st_ok: u32 = 0;
pub const st_smc: u32 = 1;
pub const st_fault: u32 = 2;

pub const Tlb = @typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_r")).array.child;

/// 1-entry L0 micro-TLB register cache held in locals inside `runOps` on native
/// CPUs. Zero-sized on Wasm so Wasm JITs pay zero locals/register pressure.
pub const L0Tlb = if (builtin.cpu.arch.isWasm()) struct {
    pub inline fn invalidate(_: *@This()) void {}
} else struct {
    r_vpn: u64 = ~@as(u64, 0),
    r_add: u64 = 0,
    w_vpn: u64 = ~@as(u64, 0),
    w_add: u64 = 0,

    pub inline fn invalidate(self: *L0Tlb) void {
        self.r_vpn = ~@as(u64, 0);
        self.w_vpn = ~@as(u64, 0);
    }
};

/// Zero-copy pointer borrow into `tlb_r`/`tlb_w`.
inline fn tlbEntry(tlb: [*]const Tlb, va: u64) *const Tlb {
    return &tlb[kwemu.dtlbIdx(va >> 12)];
}

pub inline fn ld(comptime T: type, cpu: *Cpu, tlb_r: [*]const Tlb, va: u64) ?T {
    const e = tlbEntry(tlb_r, va);
    if (e.tag == (va +% (@sizeOf(T) - 1)) >> 12) {
        @branchHint(.likely);
        return Cpu.hostRead(T, va +% e.add);
    }
    const v = ldSlow(T, cpu, va);
    if (cpu.priv.a64.fault != 0) {
        @branchHint(.unlikely);
        cpu.priv.a64.fault = 0;
        return null;
    }
    return v;
}

pub inline fn ldL0(comptime T: type, cpu: *Cpu, tlb_r: [*]const Tlb, l0: *L0Tlb, va: u64) ?T {
    if (comptime builtin.cpu.arch.isWasm()) return ld(T, cpu, tlb_r, va);
    const vpn = va >> 12;
    const in_page = if (comptime @sizeOf(T) == 1) true else (va & 0xfff) <= 4096 - @sizeOf(T);
    if (vpn == l0.r_vpn and in_page) {
        @branchHint(.likely);
        return Cpu.hostRead(T, va +% l0.r_add);
    }
    const e = tlbEntry(tlb_r, va);
    if (e.tag == (va +% (@sizeOf(T) - 1)) >> 12) {
        @branchHint(.likely);
        l0.r_vpn = vpn;
        l0.r_add = e.add;
        return Cpu.hostRead(T, va +% e.add);
    }
    const v = ldSlow(T, cpu, va);
    if (cpu.priv.a64.fault != 0) {
        @branchHint(.unlikely);
        cpu.priv.a64.fault = 0;
        return null;
    }
    return v;
}

noinline fn ldSlow(comptime T: type, cpu: *Cpu, va: u64) T {
    return cpu.load(T, va) catch {
        cpu.priv.a64.fault = 1;
        return 0;
    };
}

pub inline fn st(comptime T: type, cpu: *Cpu, tlb_w: [*]const Tlb, va: u64, v: T) u32 {
    const e = tlbEntry(tlb_w, va);
    if (e.tag == (va +% (@sizeOf(T) - 1)) >> 12) {
        @branchHint(.likely);
        Cpu.hostWrite(T, va +% e.add, v);
        return st_ok;
    }
    return stSlow(T, cpu, va, v);
}

pub inline fn stL0(comptime T: type, cpu: *Cpu, tlb_w: [*]const Tlb, l0: *L0Tlb, va: u64, v: T) u32 {
    if (comptime builtin.cpu.arch.isWasm()) return st(T, cpu, tlb_w, va, v);
    const vpn = va >> 12;
    const in_page = if (comptime @sizeOf(T) == 1) true else (va & 0xfff) <= 4096 - @sizeOf(T);
    if (vpn == l0.w_vpn and in_page) {
        @branchHint(.likely);
        Cpu.hostWrite(T, va +% l0.w_add, v);
        return st_ok;
    }
    const e = tlbEntry(tlb_w, va);
    if (e.tag == (va +% (@sizeOf(T) - 1)) >> 12) {
        @branchHint(.likely);
        l0.w_vpn = vpn;
        l0.w_add = e.add;
        Cpu.hostWrite(T, va +% e.add, v);
        return st_ok;
    }
    return stSlow(T, cpu, va, v);
}

noinline fn stSlow(comptime T: type, cpu: *Cpu, va: u64, v: T) u32 {
    const smc = cpu.storeChk(T, va, v) catch return st_fault;
    return @intFromBool(smc);
}

/// Fast-path 128-bit (two u64) TLB load for `ldp64`/`ldp64_w` and `ldr_q_i`/
/// `ldr_q_w`. On TLB miss, delegates to a lean `noinline` slow path that
/// recomputes destination/writeback slots from `(x, w, imm)` so no extra
/// pointers stay live across the TLB check in `runOps`.
pub inline fn ld2Ldp64(comptime wb: bool, cpu: *Cpu, tlb_r: [*]const Tlb, va: u64, x: [*]u64, w: u64, imm: u64, b: *u64, base: u64) Next {
    const e = tlbEntry(tlb_r, va);
    if (e.tag == (va +% 15) >> 12) {
        @branchHint(.likely);
        const hst = va +% e.add;
        const a = Cpu.hostRead(u64, hst);
        const bv = Cpu.hostRead(u64, hst + 8);
        if (wb) b.* = base +% imm;
        slot(x, w, 1).* = a;
        slot(x, w, 3).* = bv;
        return .cont;
    }
    return if (ld2SlowLdp64(wb, cpu, va, x, w, imm) != 0) .fault else .cont;
}

noinline fn ld2SlowLdp64(comptime wb: bool, cpu: *Cpu, va: u64, x: [*]u64, w: u64, imm: u64) u32 {
    const a = cpu.load(u64, va) catch return 1;
    const bv = cpu.load(u64, va +% 8) catch return 1;
    if (wb) {
        const b = slot(x, w, 2);
        b.* = b.* +% imm;
    }
    slot(x, w, 1).* = a;
    slot(x, w, 3).* = bv;
    return 0;
}

pub inline fn ld2Q(comptime wb: bool, cpu: *Cpu, tlb_r: [*]const Tlb, va: u64, x: [*]u64, w: u64, imm: u64, b: *u64, base: u64) Next {
    const e = tlbEntry(tlb_r, va);
    if (e.tag == (va +% 15) >> 12) {
        @branchHint(.likely);
        const hst = va +% e.add;
        const a = Cpu.hostRead(u64, hst);
        const bv = Cpu.hostRead(u64, hst + 8);
        if (wb) b.* = base +% imm;
        const d: [*]u64 = @ptrCast(slot(x, w, 1));
        d[0] = a;
        d[1] = bv;
        return .cont;
    }
    return if (ld2SlowQ(wb, cpu, va, x, w, imm) != 0) .fault else .cont;
}

noinline fn ld2SlowQ(comptime wb: bool, cpu: *Cpu, va: u64, x: [*]u64, w: u64, imm: u64) u32 {
    const a = cpu.load(u64, va) catch return 1;
    const bv = cpu.load(u64, va +% 8) catch return 1;
    if (wb) {
        const b = slot(x, w, 2);
        b.* = b.* +% imm;
    }
    const d: [*]u64 = @ptrCast(slot(x, w, 1));
    d[0] = a;
    d[1] = bv;
    return 0;
}

/// Two T at va, va + size (used by cold pair/Q loads inside `mem.execCold`).
pub const Two = struct { a: u64, b: u64 };

pub inline fn ld2(comptime T: type, cpu: *Cpu, tlb_r: [*]const Tlb, va: u64) ?Two {
    const e = tlbEntry(tlb_r, va);
    if (e.tag == (va +% (2 * @sizeOf(T) - 1)) >> 12) {
        @branchHint(.likely);
        const hst = va +% e.add;
        return .{ .a = Cpu.hostRead(T, hst), .b = Cpu.hostRead(T, hst + @sizeOf(T)) };
    }
    const a = ld(T, cpu, tlb_r, va) orelse return null;
    const b = ld(T, cpu, tlb_r, va +% @sizeOf(T)) orelse return null;
    return .{ .a = a, .b = b };
}

/// Store two T values at va, va + size, all or nothing (no stack array copy).
pub inline fn st2(comptime T: type, cpu: *Cpu, tlb_w: [*]const Tlb, va: u64, v0: u64, v1: u64) u32 {
    const e = tlbEntry(tlb_w, va);
    if (e.tag == (va +% (2 * @sizeOf(T) - 1)) >> 12) {
        @branchHint(.likely);
        const hst = va +% e.add;
        Cpu.hostWrite(T, hst, @truncate(v0));
        Cpu.hostWrite(T, hst + @sizeOf(T), @truncate(v1));
        return st_ok;
    }
    return st2Slow(T, cpu, va, v0, v1);
}

noinline fn st2Slow(comptime T: type, cpu: *Cpu, va: u64, v0: u64, v1: u64) u32 {
    cpu.probe(va, .write) catch return st_fault;
    const last = va +% (2 * @sizeOf(T) - 1);
    if (last >> 12 != va >> 12) cpu.probe(last, .write) catch return st_fault;
    var smc = cpu.storeChk(T, va, @truncate(v0)) catch return st_fault;
    smc = (cpu.storeChk(T, va +% @sizeOf(T), @truncate(v1)) catch return st_fault) or smc;
    return @intFromBool(smc or cpu.priv.smc != 0);
}

/// Store two 128-bit Q registers (4 x u64) directly from register pointers,
/// all or nothing (zero-copy: reads directly from `s1` and `s2`).
pub inline fn stQuad(cpu: *Cpu, tlb_w: [*]const Tlb, va: u64, s1: [*]const u64, s2: [*]const u64) u32 {
    const e = tlbEntry(tlb_w, va);
    if (e.tag == (va +% (4 * @sizeOf(u64) - 1)) >> 12) {
        @branchHint(.likely);
        const hst = va +% e.add;
        Cpu.hostWrite(u64, hst, s1[0]);
        Cpu.hostWrite(u64, hst + 8, s1[1]);
        Cpu.hostWrite(u64, hst + 16, s2[0]);
        Cpu.hostWrite(u64, hst + 24, s2[1]);
        return st_ok;
    }
    return stQuadSlow(cpu, va, s1, s2);
}

noinline fn stQuadSlow(cpu: *Cpu, va: u64, s1: [*]const u64, s2: [*]const u64) u32 {
    cpu.probe(va, .write) catch return st_fault;
    const last = va +% (4 * @sizeOf(u64) - 1);
    if (last >> 12 != va >> 12) cpu.probe(last, .write) catch return st_fault;
    var smc = cpu.storeChk(u64, va, s1[0]) catch return st_fault;
    smc = (cpu.storeChk(u64, va +% 8, s1[1]) catch return st_fault) or smc;
    smc = (cpu.storeChk(u64, va +% 16, s2[0]) catch return st_fault) or smc;
    smc = (cpu.storeChk(u64, va +% 24, s2[1]) catch return st_fault) or smc;
    return @intFromBool(smc or cpu.priv.smc != 0);
}

/// The op's exit after a store.
pub inline fn stored(r: u32) Next {
    return switch (r) {
        st_ok => .cont,
        st_smc => .stop,
        else => .fault,
    };
}
