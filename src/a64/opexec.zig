// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Semantics of the decoded-op tier's ops (ops.zig) and their dispatch: one
//! central `while (true) switch` over the op kinds (kwemu.md, Interpreter:
//! threaded dispatch and tail calls lost under V8).
//!
//! Register slots are u64 indexes from `x` = &regs.x (ops.zig). While ops
//! run, slot 32 (regs.pc) holds 0 and serves as XZR: `run` stores 0 there
//! before it runs a block, a `generic` op puts the real pc there for the
//! reference interpreter and 0 back after it, and every way out of
//! `runOps` (a branch, a side exit, a fault, a trap) leaves pc set or has
//! `run` set it. NZCV stays architectural in regs.nzcv: flag-setting ops
//! write all four bits, condition tests read them through a 16-bit mask
//! (`ops.condMask`).

const std = @import("std");
const builtin = @import("builtin");
const c = @import("common.zig");
const ops = @import("ops.zig");
const decode = @import("decode.zig");
const tier = @import("tier.zig");
const kwemu = @import("../emu/kwemu.zig");
const jc = @import("../emu/jitcore.zig");
const trace_prof = @import("jit/trace_prof.zig");
const Op = ops.Op;
const H = ops.H;
const Cpu = kwemu.Cpu;
const Block = kwemu.Block;
const Regs = c.Regs;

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

/// How `runOps` ended: the op that did not continue, the budget left after
/// any self-loop / chained passes it charged, and the block it ended in.
pub const Exit = struct { next: Next, op: [*]const Op, left: u64, blk: *const Block };

const ones: u64 = std.math.maxInt(u64);

/// Field byte k of the op word (1 = a ... 7 = g).
inline fn fld(w: u64, comptime k: u6) u64 {
    return (w >> (8 * k)) & 0xff;
}
/// A shift count from field k.
inline fn sh(w: u64, comptime k: u6) u6 {
    return @truncate(w >> (8 * k));
}
/// The register slot named by field byte k.
inline fn slot(x: [*]u64, w: u64, comptime k: u6) *u64 {
    if (comptime !builtin.cpu.arch.isWasm()) {
        return &x[@intCast((w >> (8 * k)) & 0xff)];
    }
    const off: usize = @intCast((w >> (8 * k - 3)) & (0xff << 3));
    return @ptrFromInt(@intFromPtr(x) + off);
}
inline fn nzcvPtr(x: [*]u64) *u32 {
    return @ptrCast(x + ops.nzcv_slot);
}
/// 0 -> 0, else all ones.
inline fn all(v: u64) u64 {
    return 0 -% v;
}
/// Sign-extend bit `bitpos` of `w` to all 64 bits (0 -> 0, 1 -> all ones).
/// Compiles to a single `sbfx` on ARM64 and two shifts on Wasm.
inline fn bitMask(w: u64, comptime bitpos: u6) u64 {
    return @bitCast(@as(i64, @bitCast(w << (63 - bitpos))) >> 63);
}
inline fn condTaken(x: [*]u64, mask: u64) bool {
    return (mask >> @intCast(nzcvPtr(x).* >> 28)) & 1 != 0;
}

const AddRes = struct { r: u64, f: u32 };

/// Result and NZCV of a + b + cin (cin 0 or 1) on 64-bit operands; a 32-bit
/// operation passes its operands shifted left by 32, which gives the same
/// flags, and its result is r >> 32.
inline fn addFlags(a: u64, b: u64, cin: u64) AddRes {
    const s1 = a +% b;
    const r = s1 +% cin;
    const cy: u64 = @intFromBool(s1 < a) | @intFromBool(r < s1);
    const n = r >> 63;
    const z: u64 = @intFromBool(r == 0);
    const v = ((a ^ r) & (b ^ r)) >> 63;
    return .{ .r = r, .f = @truncate((n << 31) | (z << 30) | (cy << 29) | (v << 28)) };
}
/// Fast path of `addFlags` when `cin` is strictly 0 or 1 (all ADDS/SUBS/CMP/
/// CMN/CCMP forms; NOT `adc`, whose 32-bit carry-in is at bit 32). On AArch64
/// hosts, hardware `adcs` + `mrs nzcv` computes the exact 4-bit NZCV in 3 ops.
inline fn addFlags01(a: u64, b: u64, cin: u64) AddRes {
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
inline fn logicFlags(r: u64) u32 {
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
    return @truncate(((r >> 63) << 31) | (@as(u64, @intFromBool(r == 0)) << 30));
}
/// Operand 2: ((v << s1) >>a s2) & mask.
inline fn op2(v: u64, s1: u6, s2: u6, mask: u64) u64 {
    const t: i64 = @bitCast(v << s1);
    return @as(u64, @bitCast(t >> s2)) & mask;
}
/// Load result: sign extension by d (0 = none) and a 32-bit mask by g.
inline fn ext(v: u64, w: u64) u64 {
    const s = sh(w, 4);
    if (s == 0) {
        @branchHint(.likely);
        return v;
    }
    const t: i64 = @bitCast(v << s);
    return @as(u64, @bitCast(t >> s)) & (ones >> @intCast((w >> 51) & 32));
}

inline fn Width(comptime h: H) type {
    return switch (h) {
        .ldr8_i, .ldr8_w, .ldr8_r, .str8_i, .str8_w, .str8_r => u8,
        .ldr16_i, .ldr16_w, .ldr16_r, .str16_i, .str16_w, .str16_r => u16,
        .ldr32_i, .ldr32_w, .ldr32_r, .str32_i, .str32_w, .str32_r, .ldp32, .ldp32_w, .stp32, .stp32_w => u32,
        else => u64,
    };
}

// ---- memory accesses ------------------------------------------------------------
//
// No error unions cross a call here: on wasm, the result of a non-inlined
// function returning one goes through a shadow-stack slot, and the slots
// gave runOps a stack frame set up on every call. Loads return null on a
// fault (the slow path flags it in a64.fault); stores return st_ok,
// st_smc (done, and it hit decoded code: the block must stop) or st_fault
// (nothing written). Faults record their address as the reference does.

const st_ok: u32 = 0;
const st_smc: u32 = 1;
const st_fault: u32 = 2;

const Tlb = @typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_r")).array.child;

inline fn ld(comptime T: type, cpu: *Cpu, tlb_r: [*]const Tlb, va: u64) ?T {
    const e = tlb_r[kwemu.dtlbIdx(va >> 12)];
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
noinline fn ldSlow(comptime T: type, cpu: *Cpu, va: u64) T {
    return cpu.load(T, va) catch {
        cpu.priv.a64.fault = 1;
        return 0;
    };
}
inline fn st(comptime T: type, cpu: *Cpu, tlb_w: [*]const Tlb, va: u64, v: T) u32 {
    const e = tlb_w[kwemu.dtlbIdx(va >> 12)];
    if (e.tag == (va +% (@sizeOf(T) - 1)) >> 12) {
        @branchHint(.likely);
        Cpu.hostWrite(T, va +% e.add, v);
        return st_ok;
    }
    return stSlow(T, cpu, va, v);
}
noinline fn stSlow(comptime T: type, cpu: *Cpu, va: u64, v: T) u32 {
    const smc = cpu.storeChk(T, va, v) catch return st_fault;
    return @intFromBool(smc);
}

/// Two T at va, va + size (a pair, or the halves of a Q register): one TLB
/// check when both lie in one page, else two accesses in the reference
/// order (the first fault wins).
const Two = struct { a: u64, b: u64 };
inline fn ld2(comptime T: type, cpu: *Cpu, tlb_r: [*]const Tlb, va: u64) ?Two {
    const e = tlb_r[kwemu.dtlbIdx(va >> 12)];
    if (e.tag == (va +% (2 * @sizeOf(T) - 1)) >> 12) {
        @branchHint(.likely);
        const hst = va +% e.add;
        return .{ .a = Cpu.hostRead(T, hst), .b = Cpu.hostRead(T, hst + @sizeOf(T)) };
    }
    const a = ld(T, cpu, tlb_r, va) orelse return null;
    const b = ld(T, cpu, tlb_r, va +% @sizeOf(T)) orelse return null;
    return .{ .a = a, .b = b };
}
/// Store the low T of v[0..n] at va, va + size, ..., all or nothing.
inline fn stN(comptime T: type, comptime n: usize, cpu: *Cpu, tlb_w: [*]const Tlb, va: u64, v0: u64, v1: u64, v2: u64, v3: u64) u32 {
    const v = [4]u64{ v0, v1, v2, v3 };
    const e = tlb_w[kwemu.dtlbIdx(va >> 12)];
    if (e.tag == (va +% (n * @sizeOf(T) - 1)) >> 12) {
        @branchHint(.likely);
        const hst = va +% e.add;
        inline for (0..n) |i| Cpu.hostWrite(T, hst + i * @sizeOf(T), @truncate(v[i]));
        return st_ok;
    }
    return stNSlow(T, n, cpu, va, v0, v1, v2, v3);
}
noinline fn stNSlow(comptime T: type, comptime n: usize, cpu: *Cpu, va: u64, v0: u64, v1: u64, v2: u64, v3: u64) u32 {
    // As the reference (c.probeWrite, then each store through the path
    // that tracks stores into decoded code).
    cpu.probe(va, .write) catch return st_fault;
    const last = va +% (n * @sizeOf(T) - 1);
    if (last >> 12 != va >> 12) cpu.probe(last, .write) catch return st_fault;
    const v = [4]u64{ v0, v1, v2, v3 };
    var smc = false;
    inline for (0..n) |i| smc = (cpu.storeChk(T, va +% i * @sizeOf(T), @truncate(v[i])) catch return st_fault) or smc;
    return @intFromBool(smc or cpu.priv.smc != 0);
}
/// The op's exit after a store.
inline fn stored(r: u32) Next {
    return switch (r) {
        st_ok => .cont,
        st_smc => .stop,
        else => .fault,
    };
}

noinline fn execGeneric(cpu: *Cpu, x: [*]u64, raw: u32, pc: u64) Next {
    kwemu.count(cpu, "generic_ops", 1);
    if (kwemu.stats_on) cpu.priv.stats.jit.hb_gen[tier.Ax.gen_class + tier.genClass(raw)] += 1;
    if (kwemu.stats_on) cpu.priv.stats.op_hist[tier.fp_base + tier.fpForm(raw)] += 1;
    if (kwemu.stats_on) kwemu.countGenWord(cpu, raw, false);
    // Fast path for hot, mandatory ARMv8.0-A zero-fault/zero-FPCR FP/AdvSIMD ops
    // (bitboard popcount idiom FMOV/CNT/ADDV, vector zero-init MOVI #0, DUP .2d).
    const rd = raw & 31;
    const rn = (raw >> 5) & 31;
    switch (raw & 0xffff_fc00) {
        0x9e67_0000 => { // FMOV Dd, Xn
            const v = if (rn == 31) 0 else x[rn];
            x[ops.v0_slot + 2 * rd] = v;
            x[ops.v0_slot + 2 * rd + 1] = 0;
            return .cont;
        },
        0x9e66_0000 => { // FMOV Xd, Dn
            if (rd != 31) x[rd] = x[ops.v0_slot + 2 * rn];
            return .cont;
        },
        0x1e26_0000 => { // FMOV Wd, Sn
            if (rd != 31) x[rd] = x[ops.v0_slot + 2 * rn] & 0xffff_ffff;
            return .cont;
        },
        0x1e27_0000 => { // FMOV Sd, Wn
            const v = if (rn == 31) 0 else x[rn] & 0xffff_ffff;
            x[ops.v0_slot + 2 * rd] = v;
            x[ops.v0_slot + 2 * rd + 1] = 0;
            return .cont;
        },
        0x0e20_5800 => { // CNT Vd.8B, Vn.8B
            const lo = x[ops.v0_slot + 2 * rn];
            if (comptime builtin.cpu.arch == .aarch64) {
                const src: @Vector(8, u8) = @bitCast(lo);
                const res: @Vector(8, u8) = @popCount(src);
                x[ops.v0_slot + 2 * rd] = @bitCast(res);
            } else {
                var v = lo -% ((lo >> 1) & 0x5555_5555_5555_5555);
                v = (v & 0x3333_3333_3333_3333) +% ((v >> 2) & 0x3333_3333_3333_3333);
                x[ops.v0_slot + 2 * rd] = (v +% (v >> 4)) & 0x0f0f_0f0f_0f0f_0f0f;
            }
            x[ops.v0_slot + 2 * rd + 1] = 0;
            return .cont;
        },
        0x0e31_b800 => { // ADDV Bd, Vn.8B
            const lo = x[ops.v0_slot + 2 * rn];
            if (comptime builtin.cpu.arch == .aarch64) {
                const src: @Vector(8, u8) = @bitCast(lo);
                x[ops.v0_slot + 2 * rd] = @reduce(.Add, src);
            } else {
                const s1 = (lo & 0x00ff_00ff_00ff_00ff) +% ((lo >> 8) & 0x00ff_00ff_00ff_00ff);
                const s2 = s1 +% (s1 >> 16);
                x[ops.v0_slot + 2 * rd] = (s2 +% (s2 >> 32)) & 0xff;
            }
            x[ops.v0_slot + 2 * rd + 1] = 0;
            return .cont;
        },
        0x6f00_e400 => if (rn == 0) { // MOVI Vd.2D, #0
            x[ops.v0_slot + 2 * rd] = 0;
            x[ops.v0_slot + 2 * rd + 1] = 0;
            return .cont;
        },
        0x4e08_0c00 => { // DUP Vd.2D, Xn
            const v = if (rn == 31) 0 else x[rn];
            x[ops.v0_slot + 2 * rd] = v;
            x[ops.v0_slot + 2 * rd + 1] = v;
            return .cont;
        },
        else => {},
    }
    const regs: *Regs = @ptrCast(@alignCast(x));
    regs.pc = pc;
    const s: c.St = .{ .r = regs, .h = &cpu.priv.hart, .m = cpu };
    const e = decode.exec(s, raw) catch return .fault;
    return switch (e) {
        .next => blk: {
            if (cpu.priv.smc != 0) break :blk .stop;
            x[ops.zr] = 0;
            break :blk .cont;
        },
        .jump => unreachable, // every A64 branch has its own op
        .trap => if (cpu.priv.hart.trap == .counter) .counter else .trap,
    };
}

/// A `generic` op called from compiled code (jit/emit.zig, `generic`;
/// through the kernel's function table, so it has the type of a compiled
/// function): x = &regs.x, with the registers written back; returns 0
/// (retired), 1 (not executed: a fault, a trap, MRS CNTVCT_EL0; the
/// interpreter runs it again) or 2 (retired, the block must end: a store
/// into decoded code, IC IVAU).
pub fn jitGeneric(x: u64, cpu: u64, raw: u64, pc: u64) callconv(.c) u64 {
    const cp: *Cpu = @ptrFromInt(@as(usize, @intCast(cpu)));
    if (kwemu.stats_on) kwemu.countGenWord(cp, @truncate(raw), true);
    return switch (execGeneric(cp, @ptrFromInt(@as(usize, @intCast(x))), @truncate(raw), pc)) {
        .cont => 0,
        .stop => blk: {
            cp.priv.smc = 0;
            break :blk 2;
        },
        else => 1,
    };
}

/// jitGeneric for the scalar FP and AdvSIMD arithmetic groups (fp.zig,
/// simd_arith.zig): the FP forms compiled code calls past their fast
/// paths (jit/generic.zig `fpSlow`, jit/vec.zig `vecFpSlow`: NaN, infinite
/// and tiny operands, FZ, DN, a directed rounding mode) and the call-only
/// words of those groups (jit/emit.zig `generic`). The group file is
/// entered directly instead of through execGeneric's decode of every group
/// (an FADD .2d with a NaN lane 59-66 ns per call there, 31-34 ns here;
/// a64/jit.md). The same results, return values and statistics as
/// jitGeneric; other words go to jitGeneric.
pub fn jitFp(x: u64, cpu: u64, raw: u64, pc: u64) callconv(.c) u64 {
    const cp: *Cpu = @ptrFromInt(@as(usize, @intCast(cpu)));
    const inst: u32 = @truncate(raw);
    const g = decode.route(inst);
    if (g != .fp and g != .simd_arith) return jitGeneric(x, cpu, raw, pc);
    if (kwemu.stats_on) {
        kwemu.countGenWord(cp, inst, true);
        kwemu.count(cp, "generic_ops", 1);
        cp.priv.stats.jit.hb_gen[tier.Ax.gen_class + tier.genClass(inst)] += 1;
        cp.priv.stats.op_hist[tier.fp_base + tier.fpForm(inst)] += 1;
        kwemu.countGenWord(cp, inst, false);
    }
    const xs: [*]u64 = @ptrFromInt(@as(usize, @intCast(x)));
    const regs: *Regs = @ptrCast(@alignCast(xs));
    regs.pc = pc;
    const s: c.St = .{ .r = regs, .h = &cp.priv.hart, .m = cp };
    // vector three same, opcode 11xxx: the FP forms (simd_arith.exec's own
    // route to them, skipped)
    const e = (if (inst & 0x9f20_c400 == 0x0e20_c400)
        @call(.never_inline, @import("simd_fp.zig").threeSame, .{ s, inst })
    else if (g == .fp)
        @call(.never_inline, @import("fp.zig").exec, .{ s, inst })
    else
        @call(.never_inline, @import("simd_arith.zig").exec, .{ s, inst })) catch return 1;
    if (e != .next) return 1;
    regs.pc +%= 4; // as decode.exec
    if (cp.priv.smc != 0) {
        cp.priv.smc = 0;
        return 2;
    }
    xs[ops.zr] = 0;
    return 0;
}

noinline fn ldrV(cpu: *Cpu, x: [*]u64, w: u64, imm: u64) Next {
    const b = slot(x, w, 2);
    const base = b.*;
    const va = switch (fld(w, 5)) {
        0 => base +% imm,
        1 => base +% (imm & all(fld(w, 6))),
        else => base +% op2(slot(x, w, 3).*, sh(w, 6), sh(w, 7), imm),
    };
    const v: u64 = switch (sh(w, 4)) {
        0 => cpu.load(u8, va) catch return .fault,
        1 => cpu.load(u16, va) catch return .fault,
        2 => cpu.load(u32, va) catch return .fault,
        else => cpu.load(u64, va) catch return .fault,
    };
    if (fld(w, 5) == 1) b.* = base +% imm;
    const d = slot(x, w, 1);
    d.* = v;
    @as([*]u64, @ptrCast(d))[1] = 0;
    return .cont;
}

/// RBIT, REV16, REV32, REV, CLZ, CLS (dp_reg's semantics).
inline fn rev1(x: [*]u64, w: u64) void {
    const dp = @import("dp_reg.zig");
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

/// Execute op `o` (kind `h`, comptime; `w` its first 8 bytes). `end_pc`: the
/// block's fall-through.
pub inline fn doOp(comptime h: H, w: u64, o: [*]const Op, x: [*]u64, cpu: *Cpu, end_pc: u64) Next {
    return doOpTlb(h, w, o, x, cpu, end_pc, &cpu.priv.tlb_r, &cpu.priv.tlb_w, 0, o, false);
}

inline fn doOpTlb(comptime h: H, w: u64, o: [*]const Op, x: [*]u64, cpu: *Cpu, end_pc: u64, tlb_r: [*]const Tlb, tlb_w: [*]const Tlb, blk_pc: u64, first: [*]const Op, prof_on: bool) Next {
    const imm = o[0].imm;
    switch (h) {
        .nop => return .cont,
        .movi => {
            slot(x, w, 1).* = imm;
            return .cont;
        },
        .movk => {
            const d = slot(x, w, 1);
            d.* = (d.* & imm) | (((w >> 40) & 0xffff) << sh(w, 4));
            return .cont;
        },
        .mov => {
            slot(x, w, 1).* = slot(x, w, 2).* & imm;
            return .cont;
        },
        .add_i => {
            slot(x, w, 1).* = (slot(x, w, 2).* +% imm) & (ones >> sh(w, 4));
            return .cont;
        },
        .adds_i => {
            const cw = sh(w, 4);
            const r = addFlags01(slot(x, w, 2).* << cw, imm, fld(w, 5));
            nzcvPtr(x).* = r.f;
            slot(x, w, 1).* = (r.r >> cw) & bitMask(w, 48);
            return .cont;
        },
        .logic_i => {
            const a = slot(x, w, 2).*;
            slot(x, w, 1).* = (((a & imm) & bitMask(w, 40)) | ((a ^ imm) & bitMask(w, 41))) & (ones >> sh(w, 4));
            return .cont;
        },
        .ands_i => {
            const r = slot(x, w, 2).* & imm;
            nzcvPtr(x).* = logicFlags(r << sh(w, 4));
            slot(x, w, 1).* = r & bitMask(w, 48);
            return .cont;
        },
        .addsub_r => {
            const g = fld(w, 7);
            const b = op2(slot(x, w, 3).*, sh(w, 4), sh(w, 5), imm) ^ bitMask(w, 56);
            slot(x, w, 1).* = (slot(x, w, 2).* +% b +% (g & 1)) & (ones >> @intCast((g & 8) << 2));
            return .cont;
        },
        .addsubs_r => {
            const g = fld(w, 7);
            const cw: u6 = @intCast((g & 8) << 2);
            const b = (op2(slot(x, w, 3).*, sh(w, 4), sh(w, 5), imm) << cw) ^ bitMask(w, 56);
            const r = addFlags01(slot(x, w, 2).* << cw, b, g & 1);
            nzcvPtr(x).* = r.f;
            slot(x, w, 1).* = (r.r >> cw) & bitMask(w, 57);
            return .cont;
        },
        .add_rr => {
            const g = fld(w, 7);
            const b = slot(x, w, 3).* ^ bitMask(w, 56);
            slot(x, w, 1).* = (slot(x, w, 2).* +% b +% (g & 1)) & (ones >> @intCast((g & 8) << 2));
            return .cont;
        },
        .adds_rr => {
            const g = fld(w, 7);
            const cw: u6 = @intCast((g & 8) << 2);
            const r = addFlags01(slot(x, w, 2).* << cw, (slot(x, w, 3).* << cw) ^ bitMask(w, 56), g & 1);
            nzcvPtr(x).* = r.f;
            slot(x, w, 1).* = (r.r >> cw) & bitMask(w, 57);
            return .cont;
        },
        .logic_r => {
            const g = fld(w, 7);
            const a = slot(x, w, 2).*;
            const b = op2(slot(x, w, 3).*, sh(w, 4), sh(w, 5), imm) ^ bitMask(w, 58);
            slot(x, w, 1).* = (((a & b) & bitMask(w, 56)) | ((a ^ b) & bitMask(w, 57))) & (ones >> @intCast((g & 8) << 2));
            return .cont;
        },
        .logic_ror => {
            const g = fld(w, 7);
            const cw: u6 = @intCast((g & 8) << 2);
            const m = ones >> cw;
            const v = slot(x, w, 3).*;
            const b = std.math.rotr(u64, (v & m) | ((v << cw) & ~m), sh(w, 4)) ^ bitMask(w, 58);
            const a = slot(x, w, 2).*;
            slot(x, w, 1).* = (((a & b) & bitMask(w, 56)) | ((a ^ b) & bitMask(w, 57))) & m;
            return .cont;
        },
        .ands_r => {
            const g = fld(w, 7);
            const cw: u6 = @intCast((g & 8) << 2);
            const b = op2(slot(x, w, 3).*, sh(w, 4), sh(w, 5), imm) ^ bitMask(w, 58);
            const r = (slot(x, w, 2).* & b) << cw;
            nzcvPtr(x).* = logicFlags(r);
            slot(x, w, 1).* = (r >> cw) & bitMask(w, 57);
            return .cont;
        },
        .ubfm => {
            slot(x, w, 1).* = ((slot(x, w, 2).* << sh(w, 4)) >> sh(w, 5)) << sh(w, 6);
            return .cont;
        },
        .sbfm => {
            const t: i64 = @bitCast(slot(x, w, 2).* << sh(w, 4));
            slot(x, w, 1).* = (@as(u64, @bitCast(t >> sh(w, 5))) << sh(w, 6)) & (ones >> sh(w, 7));
            return .cont;
        },
        .bfm => {
            const d = slot(x, w, 1);
            const v = ((slot(x, w, 2).* << sh(w, 4)) >> sh(w, 5)) << sh(w, 6);
            d.* = ((d.* & ~imm) | v) & (ones >> sh(w, 7));
            return .cont;
        },
        .extr => {
            const lsb = sh(w, 4);
            const cw = sh(w, 5);
            const m = ones >> cw;
            const hi = slot(x, w, 2).*;
            const lo = (slot(x, w, 3).* & m) | ((hi << cw) & ~m);
            slot(x, w, 1).* = ((lo >> lsb) | (hi << @intCast(64 - @as(u7, lsb)))) & m;
            return .cont;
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
            return .cont;
        },
        .csel => {
            const r = if (condTaken(x, imm)) slot(x, w, 2).* else (slot(x, w, 3).* ^ all((imm >> 17) & 1)) +% ((imm >> 16) & 1);
            slot(x, w, 1).* = r & (ones >> @intCast(((imm >> 18) & 1) << 5));
            return .cont;
        },
        .ccmp => {
            const cw = sh(w, 4);
            const sub = (imm >> 20) & 1;
            const b = ((slot(x, w, 3).* +% (imm >> 24)) << cw) ^ all(sub);
            const f = addFlags01(slot(x, w, 2).* << cw, b, sub).f;
            nzcvPtr(x).* = if (condTaken(x, imm)) f else @as(u32, @truncate((imm >> 16) & 15)) << 28;
            return .cont;
        },
        .madd => {
            const sub = fld(w, 5);
            const p = (slot(x, w, 2).* *% slot(x, w, 3).*) ^ bitMask(w, 40);
            slot(x, w, 1).* = (slot(x, w, 4).* +% p +% sub) & (ones >> sh(w, 6));
            return .cont;
        },
        .maddl => {
            const sub = fld(w, 5);
            const em = ones >> @intCast((fld(w, 6) ^ 1) << 5);
            const n = @as(u64, @bitCast(@as(i64, @bitCast(slot(x, w, 2).* << 32)) >> 32)) & em;
            const m = @as(u64, @bitCast(@as(i64, @bitCast(slot(x, w, 3).* << 32)) >> 32)) & em;
            slot(x, w, 1).* = slot(x, w, 4).* +% ((n *% m) ^ bitMask(w, 40)) +% sub;
            return .cont;
        },
        .umulh => {
            slot(x, w, 1).* = c.fpu.mul64(slot(x, w, 2).*, slot(x, w, 3).*).hi;
            return .cont;
        },
        .smulh => {
            slot(x, w, 1).* = c.fpu.mulh(slot(x, w, 2).*, slot(x, w, 3).*);
            return .cont;
        },
        .udiv => {
            const m = ones >> sh(w, 4);
            const b = slot(x, w, 3).* & m;
            slot(x, w, 1).* = if (b == 0) 0 else (slot(x, w, 2).* & m) / b;
            return .cont;
        },
        .sdiv => {
            // W operands are the low halves (dp_reg.sdiv tests the divisor
            // for 0 before it narrows it).
            const m = ones >> sh(w, 4);
            slot(x, w, 1).* = sdiv(sh(w, 4) == 0, slot(x, w, 2).* & m, slot(x, w, 3).* & m);
            return .cont;
        },
        .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i => {
            const v = ld(Width(h), cpu, tlb_r, slot(x, w, 2).* +% imm) orelse return .fault;
            slot(x, w, 1).* = if (h == .ldr64_i) v else ext(v, w);
            return .cont;
        },
        .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w => {
            const b = slot(x, w, 2);
            const base = b.*;
            const v = ld(Width(h), cpu, tlb_r, base +% (imm & bitMask(w, 48))) orelse return .fault;
            b.* = base +% imm;
            slot(x, w, 1).* = if (h == .ldr64_w) v else ext(v, w);
            return .cont;
        },
        .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => {
            const va = slot(x, w, 2).* +% op2(slot(x, w, 3).*, sh(w, 5), sh(w, 6), imm);
            const v = ld(Width(h), cpu, tlb_r, va) orelse return .fault;
            slot(x, w, 1).* = if (h == .ldr64_r) v else ext(v, w);
            return .cont;
        },
        .str8_i, .str16_i, .str32_i, .str64_i => {
            return stored(st(Width(h), cpu, tlb_w, slot(x, w, 2).* +% imm, @truncate(slot(x, w, 1).*)));
        },
        .str8_w, .str16_w, .str32_w, .str64_w => {
            const b = slot(x, w, 2);
            const base = b.*;
            const r = st(Width(h), cpu, tlb_w, base +% (imm & bitMask(w, 48)), @truncate(slot(x, w, 1).*));
            if (r == st_fault) return .fault;
            b.* = base +% imm;
            return stored(r);
        },
        .str8_r, .str16_r, .str32_r, .str64_r => {
            const va = slot(x, w, 2).* +% op2(slot(x, w, 3).*, sh(w, 5), sh(w, 6), imm);
            return stored(st(Width(h), cpu, tlb_w, va, @truncate(slot(x, w, 1).*)));
        },
        .ldp32, .ldp64, .ldp32_w, .ldp64_w => {
            const T = Width(h);
            const wb = h == .ldp32_w or h == .ldp64_w;
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (wb) base +% (imm & bitMask(w, 40)) else base +% imm;
            const v = ld2(T, cpu, tlb_r, va) orelse return .fault;
            if (wb) b.* = base +% imm;
            if (T == u64) {
                slot(x, w, 1).* = v.a;
                slot(x, w, 3).* = v.b;
            } else {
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
            }
            return .cont;
        },
        .stp32, .stp64, .stp32_w, .stp64_w => {
            const T = Width(h);
            const wb = h == .stp32_w or h == .stp64_w;
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (wb) base +% (imm & bitMask(w, 40)) else base +% imm;
            const r = stN(T, 2, cpu, tlb_w, va, slot(x, w, 1).*, slot(x, w, 3).*, 0, 0);
            if (r == st_fault) return .fault;
            if (wb) b.* = base +% imm;
            return stored(r);
        },
        .ldr_v => return ldrV(cpu, x, w, imm),
        .rev1 => {
            rev1(x, w);
            return .cont;
        },
        .adc => {
            const g = fld(w, 7);
            const cw: u6 = @intCast((g & 8) << 2);
            const nz = nzcvPtr(x);
            const cin: u64 = (nz.* >> 29) & 1;
            // Carry in at bit cw: the W form's low halves must stay zero.
            const r = addFlags(slot(x, w, 2).* << cw, (slot(x, w, 3).* ^ all(g & 1)) << cw, cin << cw);
            if (g & 2 != 0) nz.* = r.f;
            slot(x, w, 1).* = (r.r >> cw) & all((g >> 2) & 1);
            return .cont;
        },
        .ldr_q_i, .ldr_q_w, .ldr_q_r => {
            const b = slot(x, w, 2);
            const base = b.*;
            const va = switch (h) {
                .ldr_q_i => base +% imm,
                .ldr_q_w => base +% (imm & all(fld(w, 6))),
                else => base +% op2(slot(x, w, 3).*, sh(w, 5), sh(w, 6), imm),
            };
            const v = ld2(u64, cpu, tlb_r, va) orelse return .fault;
            if (h == .ldr_q_w) b.* = base +% imm;
            const d: [*]u64 = @ptrCast(slot(x, w, 1));
            d[0] = v.a;
            d[1] = v.b;
            return .cont;
        },
        .str_q_i, .str_q_w, .str_q_r => {
            const b = slot(x, w, 2);
            const base = b.*;
            const va = switch (h) {
                .str_q_i => base +% imm,
                .str_q_w => base +% (imm & all(fld(w, 6))),
                else => base +% op2(slot(x, w, 3).*, sh(w, 5), sh(w, 6), imm),
            };
            const s: [*]u64 = @ptrCast(slot(x, w, 1));
            const r = stN(u64, 2, cpu, tlb_w, va, s[0], s[1], 0, 0);
            if (r == st_fault) return .fault;
            if (h == .str_q_w) b.* = base +% imm;
            return stored(r);
        },
        .ldp_q, .ldp_q_w => {
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (h == .ldp_q_w) base +% (imm & all(fld(w, 5))) else base +% imm;
            const lo = ld2(u64, cpu, tlb_r, va) orelse return .fault;
            const hi = ld2(u64, cpu, tlb_r, va +% 16) orelse return .fault;
            if (h == .ldp_q_w) b.* = base +% imm;
            const d1: [*]u64 = @ptrCast(slot(x, w, 1));
            d1[0] = lo.a;
            d1[1] = lo.b;
            const d2: [*]u64 = @ptrCast(slot(x, w, 3));
            d2[0] = hi.a;
            d2[1] = hi.b;
            return .cont;
        },
        .stp_q, .stp_q_w => {
            const b = slot(x, w, 2);
            const base = b.*;
            const va = if (h == .stp_q_w) base +% (imm & all(fld(w, 5))) else base +% imm;
            const s1: [*]u64 = @ptrCast(slot(x, w, 1));
            const s2: [*]u64 = @ptrCast(slot(x, w, 3));
            const r = stN(u64, 4, cpu, tlb_w, va, s1[0], s1[1], s2[0], s2[1]);
            if (r == st_fault) return .fault;
            if (h == .stp_q_w) b.* = base +% imm;
            return stored(r);
        },
        .bcond_x, .cbz_x, .tbz_x, .bcond, .cbz, .tbz => {
            const taken = switch (h) {
                .bcond, .bcond_x => condTaken(x, w >> 32),
                .cbz, .cbz_x => ((slot(x, w, 1).* << sh(w, 5)) == 0) != (fld(w, 4) != 0),
                .tbz, .tbz_x => (slot(x, w, 1).* >> sh(w, 4)) & 1 == fld(w, 5),
                else => comptime unreachable,
            };
            if (comptime jc.enabled) {
                if (prof_on) {
                    const is_term = comptime (h == .bcond or h == .cbz or h == .tbz);
                    const key = if (is_term)
                        end_pc -% 4
                    else
                        blk_pc +% ((@intFromPtr(o) - @intFromPtr(first)) >> 2);
                    trace_prof.record(&cpu.priv.jit.branch_prof, key, taken);
                }
            }
            switch (h) {
                .bcond, .cbz, .tbz => {
                    x[ops.zr] = if (taken) imm else end_pc;
                    return .done;
                },
                else => {
                    if (!taken) return .cont;
                    x[ops.zr] = imm;
                    return .side;
                },
            }
        },
        .b_f => return .cont,
        .bl_f => {
            x[30] = (imm & ~@as(u64, 0xfff)) +% ((w >> 32) & 0xffff);
            return .cont;
        },
        .b => {
            x[ops.zr] = imm;
            return .done;
        },
        .bl => {
            x[30] = end_pc;
            x[ops.zr] = imm;
            return .done;
        },
        .br => {
            x[ops.zr] = c.untag(slot(x, w, 2).*);
            return .done;
        },
        .blr => {
            const t = c.untag(slot(x, w, 2).*);
            x[30] = end_pc;
            x[ops.zr] = t;
            return .done;
        },
        .goto => {
            x[ops.zr] = imm;
            return .done;
        },
        .generic => return execGeneric(cpu, x, @truncate(w >> 32), imm),
    }
}

/// SDIV at 32 (sf = false) or 64 bits: towards zero, 0 for a zero divisor,
/// MIN / -1 = MIN (dp_reg.sdiv).
fn sdiv(sf: bool, a: u64, b: u64) u64 {
    return @import("dp_reg.zig").sdiv(sf, a, b);
}

/// The first 8 bytes of an op in one load.
inline fn word(o: [*]const Op) u64 {
    return @as(*const u64, @ptrCast(o)).*;
}

/// Fast block-table + exec-TLB lookup matching `Cpu.lookupIn`'s fast path.
/// Skips `tlb_x` loads completely when `pc` stays in `cur_pc`'s 4 KiB page
/// and `b.tgen == cur_tgen` (valid because `runOps` never modifies `tlb_x`
/// without returning `.stop`, and `tier.quiet` already polled `code_epoch`).
inline fn fastLookup(cpu: *const Cpu, blocks_ptr: [*]const Block, set_mask: u32, pc: u64, cur_pc: u64, cur_tgen: u64) ?*const Block {
    const set: usize = @intCast((((pc >> kwemu.block_pc_shift) ^ (pc >> kwemu.block_pc_hi_shift)) & set_mask) * kwemu.block_ways);
    const b: *const Block = blk: {
        inline for (0..kwemu.block_ways) |way| {
            const cand = &blocks_ptr[set + way];
            if (cand.pc == pc) break :blk cand;
        }
        return null;
    };
    if (((pc ^ cur_pc) >> 12) == 0 and b.tgen == cur_tgen) {
        @branchHint(.likely);
        return b;
    }
    const xtlb_sets = @typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_x")).array.len / 2;
    const xi = 2 * @as(usize, @intCast((pc >> 12) & (xtlb_sets - 1)));
    if (b.tgen == cpu.priv.tlb_x[xi].gen or b.tgen == cpu.priv.tlb_x[xi + 1].gen) {
        @branchHint(.likely);
        return b;
    }
    return null;
}

/// Run the ops from `o0` until one does not return .cont. A block that
/// branches back to its own start runs again here, each pass charged to
/// `left0` while it covers the pass, no interrupt is pending and no other
/// CPU invalidated code (the poll at every block end); without JIT
/// (`!jc.enabled`), cached block transitions also chain in the single shared
/// exit block, avoiding full function prologue/epilogue per block.
pub fn runOps(o0: [*]const Op, x: [*]u64, cpu: *Cpu, blk0: *const Block, left0: u64) Exit {
    @setEvalBranchQuota(10000);
    var left = left0;
    var blk = blk0;
    var first = o0;
    var o = o0;
    var w = word(o);
    const tlb_r: [*]const Tlb = &cpu.priv.tlb_r;
    const tlb_w: [*]const Tlb = &cpu.priv.tlb_w;
    const arena = if (comptime !jc.enabled) cpu.opArena(Op) else undefined;
    const blocks_ptr = if (comptime !jc.enabled) cpu.blocks().ptr else undefined;
    const set_mask = if (comptime !jc.enabled) cpu.priv.lay.set_mask else undefined;
    const irq = cpu.irq_pending;
    const prof_on = if (comptime jc.enabled) (blk.jx.st != jc.never and blk.jx.st < jc.compiled) else false;
    if (comptime !builtin.cpu.arch.isWasm()) {
        // Direct-threaded dispatch on native CPUs via Zig's labeled switch:
        // every handler gets its own indirect jump in the BTB/ITTAGE predictor,
        // while non-.cont exits still funnel through one shared exit block.
        while (true) {
            const r: Next = sw: switch (@as(H, @enumFromInt(@as(u8, @truncate(w))))) {
                inline else => |h| {
                    if (kwemu.stats_on) {
                        cpu.priv.stats.op_hist[@intFromEnum(h)] += 1;
                        const g = &cpu.priv.stats.jit.hb_gen;
                        if (h != .goto) g[@intCast(g[tier.Ax.cur])] += 1;
                    }
                    const res = doOpTlb(h, w, o, x, cpu, blk.end_pc, tlb_r, tlb_w, blk.pc, first, prof_on);
                    if (res == .cont) {
                        o += 1;
                        w = word(o);
                        continue :sw @enumFromInt(@as(u8, @truncate(w)));
                    }
                    break :sw res;
                },
            };
            if (comptime !jc.enabled) {
                if (r == .done or r == .side) {
                    if (r == .side) {
                        const k = (@intFromPtr(o) - @intFromPtr(first)) / @sizeOf(Op);
                        left += blk.ninsn - (k + 1);
                    }
                    if (irq) |p| if (p.* != 0) {
                        @branchHint(.unlikely);
                        return .{ .next = .done, .op = o, .left = left, .blk = blk };
                    };
                    if (tier.multi_cpu and !tier.quiet(cpu)) {
                        @branchHint(.unlikely);
                        return .{ .next = .done, .op = o, .left = left, .blk = blk };
                    }
                    const next_pc = x[ops.zr];
                    if (next_pc == blk.pc and left >= blk.ninsn) {
                        left -= blk.ninsn;
                        x[ops.zr] = 0;
                        o = first;
                        w = word(o);
                        continue;
                    }
                    if (fastLookup(cpu, blocks_ptr, set_mask, next_pc, blk.pc, blk.tgen)) |nb| {
                        if (nb.ninsn <= left) {
                            @branchHint(.likely);
                            kwemu.count(cpu, "blocks", 1);
                            kwemu.count(cpu, "block_insns", nb.ninsn);
                            left -= nb.ninsn;
                            blk = nb;
                            // Without JIT, blocks are never tenured (nb.op < nursery always).
                            first = arena + nb.op;
                            o = first;
                            x[ops.zr] = 0;
                            w = word(o);
                            continue;
                        }
                    }
                    return .{ .next = .done, .op = o, .left = left, .blk = blk };
                }
                return .{ .next = r, .op = o, .left = left, .blk = blk };
            } else {
                if (r == .done and x[ops.zr] == blk.pc and left >= blk.ninsn and tier.quiet(cpu)) {
                    left -= blk.ninsn;
                    x[ops.zr] = 0;
                    o = first;
                    w = word(o);
                    continue;
                }
                return .{ .next = r, .op = o, .left = left, .blk = blk };
            }
        }
    }
    // Wasm: one central dispatch (a plain loop around the switch); see kwemu.md.
    // What follows an op that does not continue is outside the switch, so
    // `inline else` does not copy it into every kind that can leave
    // (a64/performance.md, Rejected designs: the smaller function runs cold
    // code 4-8% faster).
    while (true) {
        const r: Next = switch (@as(H, @enumFromInt(@as(u8, @truncate(w))))) {
            inline else => |h| blk_arm: {
                if (kwemu.stats_on) {
                    cpu.priv.stats.op_hist[@intFromEnum(h)] += 1;
                    const g = &cpu.priv.stats.jit.hb_gen;
                    if (h != .goto) g[@intCast(g[tier.Ax.cur])] += 1;
                }
                break :blk_arm doOpTlb(h, w, o, x, cpu, blk.end_pc, tlb_r, tlb_w, blk.pc, first, prof_on);
            },
        };
        if (r != .cont) {
            if (comptime !jc.enabled) {
                if (r == .done or r == .side) {
                    if (r == .side) {
                        const k = (@intFromPtr(o) - @intFromPtr(first)) / @sizeOf(Op);
                        left += blk.ninsn - (k + 1);
                    }
                    if (irq) |p| if (p.* != 0) {
                        @branchHint(.unlikely);
                        return .{ .next = .done, .op = o, .left = left, .blk = blk };
                    };
                    if (tier.multi_cpu and !tier.quiet(cpu)) {
                        @branchHint(.unlikely);
                        return .{ .next = .done, .op = o, .left = left, .blk = blk };
                    }
                    const next_pc = x[ops.zr];
                    if (next_pc == blk.pc and left >= blk.ninsn) {
                        left -= blk.ninsn;
                        x[ops.zr] = 0;
                        o = first;
                        w = word(o);
                        continue;
                    }
                    if (fastLookup(cpu, blocks_ptr, set_mask, next_pc, blk.pc, blk.tgen)) |nb| {
                        if (nb.ninsn <= left) {
                            @branchHint(.likely);
                            kwemu.count(cpu, "blocks", 1);
                            kwemu.count(cpu, "block_insns", nb.ninsn);
                            left -= nb.ninsn;
                            blk = nb;
                            first = arena + nb.op;
                            o = first;
                            x[ops.zr] = 0;
                            w = word(o);
                            continue;
                        }
                    }
                    return .{ .next = .done, .op = o, .left = left, .blk = blk };
                }
                return .{ .next = r, .op = o, .left = left, .blk = blk };
            } else {
                if (r == .done and x[ops.zr] == blk.pc and left >= blk.ninsn and tier.quiet(cpu)) {
                    left -= blk.ninsn;
                    x[ops.zr] = 0;
                    o = first;
                    w = word(o);
                    continue;
                }
                return .{ .next = r, .op = o, .left = left, .blk = blk };
            }
        }
        o += 1;
        w = word(o);
    }
}

comptime {
    std.debug.assert(@import("builtin").cpu.arch.endian() == .little); // word() field layout
}
