// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Generic (fallback to reference interpreter) op execution and the C-ABI
//! bridges (`jitGeneric`, `jitFp`) called by compiled Wasm JIT modules.

const builtin = @import("builtin");
const c = @import("../common.zig");
const ops = @import("../ops.zig");
const decode = @import("../decode.zig");
const tier = @import("../tier.zig");
const kwemu = @import("../../emu/kwemu.zig");
const ec = @import("common.zig");
const Cpu = kwemu.Cpu;
const Regs = c.Regs;
const Next = ec.Next;

pub noinline fn execGeneric(cpu: *Cpu, x: [*]u64, raw: u32, pc: u64) Next {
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
    // Bypass the monolithic `decode.exec` dispatcher for hot scalar FP and
    // AdvSIMD FP three-same encodings (exact match with `decode.route`).
    const e = if (raw & 0x5e00_0000 == 0x1e00_0000) blk: {
        const r = @call(.never_inline, @import("../fp.zig").exec, .{ s, raw }) catch return .fault;
        if (r == .next) regs.pc +%= 4;
        break :blk r;
    } else if (raw & 0x9f20_c400 == 0x0e20_c400) blk: {
        const r = @call(.never_inline, @import("../simd_fp.zig").threeSame, .{ s, raw });
        if (r == .next) regs.pc +%= 4;
        break :blk r;
    } else decode.exec(s, raw) catch return .fault;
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
        @call(.never_inline, @import("../simd_fp.zig").threeSame, .{ s, inst })
    else if (g == .fp)
        @call(.never_inline, @import("../fp.zig").exec, .{ s, inst })
    else
        @call(.never_inline, @import("../simd_arith.zig").exec, .{ s, inst })) catch return 1;
    if (e != .next) return 1;
    regs.pc +%= 4; // as decode.exec
    if (cp.priv.smc != 0) {
        cp.priv.smc = 0;
        return 2;
    }
    xs[ops.zr] = 0;
    return 0;
}
