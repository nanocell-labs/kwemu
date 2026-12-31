// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Unit tests of the A64 JIT core (emit.zig, the JIT parts of tier.zig and
//! jitcore.zig as A64 uses it): hand-backs resume at op k with XZR = 0,
//! compiled self-loops keep the budget exact and poll *irq_pending and the
//! code epoch at their back edges, regions across pages, a flush asked for
//! during a compile. Each test also runs natively (the tier alone) where it
//! does not depend on compiled code. The per-kind tests are in the family
//! files (kindtest.zig), the block fuzz in tier_tests.zig.

const std = @import("std");
const t = std.testing;
const c = @import("../common.zig");
const kwemu = @import("../../emu/kwemu.zig");
const jc = @import("../../emu/jitcore.zig");
const mach = @import("../machine.zig");
const tier = @import("../tier.zig");
const emit = @import("emit.zig");
const Machine = mach.Machine;
const Cpu = kwemu.Cpu;

/// The JIT host calls `kwemu_test_compile_hook` (tests_a64_wasm.zig) after
/// every compile, inside kwemu's compile window: what "another CPU" does
/// then.
pub const Hook = struct {
    /// Set this word to 1 (an interrupt raised during the compile).
    irq: ?*u32 = null,
    /// Ask this CPU for a full flush during every `flush_every`-th compile
    /// (0: never), as a CPU flushing TLBs would (jitcore.zig, windowClose).
    cpu: ?*Cpu = null,
    flush_every: u32 = 0,
    compiles: u32 = 0,
    flushes: u32 = 0,
    /// Called after every compile (after the above), with the compile's
    /// number (1, 2, ...): a family test's own stand-in for another CPU.
    call: ?*const fn (n: u32) void = null,
    /// The host refuses this compile request (1, 2, ...; 0: none), as
    /// js/core/jit.ts does while too many freed modules are uncollected.
    refuse: u32 = 0,
    requests: u32 = 0,
    /// Optional return value override for `kw_host_jit_compile` (e.g. `jc.compile_ret_no_inline`).
    result: ?*const fn (req: u32) i32 = null,
};
pub var hook: Hook = .{};

/// The JIT host calls `kwemu_test_compile_refuse` before every compile:
/// whether to refuse it.
pub fn compileRefuse() bool {
    hook.requests += 1;
    return hook.requests == hook.refuse;
}

pub fn compileResult() i32 {
    if (hook.result) |f| return f(hook.requests);
    return 0;
}

pub fn compileHook() void {
    hook.compiles += 1;
    if (hook.irq) |p| p.* = 1;
    if (hook.cpu) |cpu| {
        if (hook.flush_every != 0 and hook.compiles % hook.flush_every == 0) {
            // Another CPU sees the window open and asks instead of waiting.
            if (@atomicLoad(u32, &cpu.jit_busy, .seq_cst) == 1) {
                @atomicStore(u32, &cpu.flush_all, 1, .seq_cst);
                hook.flushes += 1;
            }
        }
    }
    if (hook.call) |f| f(hook.compiles);
}

const movz_x0_1: u32 = 0xd280_0020;
const movz_x0_7: u32 = 0xd280_00e0;
const movz_x1_5: u32 = 0xd280_00a1;
const movz_x2_3: u32 = 0xd280_0062;
const add_x4_x1_xzr: u32 = 0x8b1f_0024; // add x4, x1, xzr (shifted register): reads slot 32
const svc = mach.svc0;

fn b(from: u64, to: u64) u32 {
    return 0x1400_0000 | (@as(u32, @truncate((to -% from) >> 2)) & 0x3ff_ffff);
}

fn jitStats(m: *Machine) if (jc.enabled) *jc.State else void {
    if (jc.enabled) return &m.cpu.priv.jit;
}

test "a64 jit: a hand-back resumes at op k of the same decode with XZR = 0" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    // movi, movi (compiled), a load missing the data TLB (handed back),
    // add_rr reading XZR (run by the ops after it), svc.
    const ldr_x6_x5: u32 = 0xf940_00a6; // ldr x6, [x5]
    m.mapData(0x40000, 1);
    m.regs.x[5] = 0x40000;
    m.regs.x[6] = 9;
    m.code(0x10000, &.{ movz_x0_1, movz_x1_5, ldr_x6_x5, add_x4_x1_xzr, svc });
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
    try t.expectEqual(@as(u64, 5), m.regs.x[4]);
    try t.expectEqual(@as(u64, 1), m.regs.x[0]);
    try t.expectEqual(@as(u64, 0), m.regs.x[6]);
    try t.expectEqual(@as(u64, 0x10014), m.regs.pc);
    try t.expectEqual(@as(u64, 5), m.cpu.icount);
    if (jc.enabled) {
        const st = jitStats(&m);
        try t.expect(st.compiles >= 1);
        try t.expect(st.handbacks >= 1);
    }
}

test "a64 jit: fused multiply-add flushes subnormal inputs and sets IDC" {
    const scale: u64 = @bitCast(@as(f64, 0x1p1000));
    const unflushed: u64 = @bitCast(@as(f64, 0x1p-74));
    const one: u128 = @as(u64, @bitCast(@as(f64, 1)));
    const cases = [_]struct { word: u32, result: u64 }{
        .{ .word = 0x1f42_0c20, .result = unflushed }, // fmadd d0, d1, d2, d3
        .{ .word = 0x4e62_cc20, .result = unflushed }, // fmla v0.2d, v1.2d, v2.2d
        .{ .word = 0x4fc2_5020, .result = unflushed | (1 << 63) }, // fmls v0.2d, v1.2d, v2.d[0]
    };
    for (cases) |case| {
        for ([_]u32{ 0, c.FPCR_FZ }) |fpcr| {
            var m = try Machine.init(t.allocator);
            defer m.deinit();
            m.code(0x10000, &.{ case.word, svc });
            m.regs.fpcr = fpcr;
            m.regs.fpsr = c.FPSR_IXC;
            m.regs.v[1] = (one << 64) | 1;
            m.regs.v[2] = (one << 64) | scale;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
            const result = if (fpcr != 0) 0 else case.result;
            try t.expectEqual(result, @as(u64, @truncate(m.regs.v[0])));
            try t.expectEqual(c.FPSR_IXC | (if (fpcr != 0) c.FPSR_IDC else 0), m.regs.fpsr);
            if (jc.enabled) try t.expect(jitStats(&m).compiles >= 1);
        }
    }
}

test "a64 jit: double FMLA and FMLS fuse with IXC set without host FMA" {
    // Cancellation leaves an in-range, non-power-of-two product error.
    // Separate multiply and add rounds that error away.
    const unit = 0x1p-28;
    const a: f64 = 1 + 3 * unit;
    const b0: f64 = 1 + 5 * unit;
    const b1: f64 = 1 + 7 * unit;
    const cases = [_]struct { word: u32, subtract: bool, lanes: [2]usize }{
        .{ .word = 0x4e62_cc20, .subtract = false, .lanes = .{ 0, 1 } }, // fmla v0.2d, v1.2d, v2.2d
        .{ .word = 0x4ee2_cc20, .subtract = true, .lanes = .{ 0, 1 } }, // fmls v0.2d, v1.2d, v2.2d
        .{ .word = 0x4fc2_1820, .subtract = false, .lanes = .{ 1, 1 } }, // fmla v0.2d, v1.2d, v2.d[1]
        .{ .word = 0x4fc2_5020, .subtract = true, .lanes = .{ 0, 0 } }, // fmls v0.2d, v1.2d, v2.d[0]
    };
    for (cases) |case| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.code(0x10000, &.{ case.word, svc });
        m.regs.fpsr = c.FPSR_IXC;
        m.regs.v[1] = @bitCast([2]f64{ a, a });
        m.regs.v[2] = @bitCast([2]f64{ b0, b1 });
        const sign: f64 = if (case.subtract) -1 else 1;
        const rounded = [2]f64{ 1 + 8 * unit, 1 + 10 * unit };
        const residue = [2]f64{ 15 * unit * unit, 21 * unit * unit };
        m.regs.v[0] = @bitCast([2]f64{ -sign * rounded[case.lanes[0]], -sign * rounded[case.lanes[1]] });
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        try t.expectEqual([2]f64{ sign * residue[case.lanes[0]], sign * residue[case.lanes[1]] }, @as([2]f64, @bitCast(m.regs.v[0])));
        try t.expectEqual(c.FPSR_IXC, m.regs.fpsr);
        if (jc.enabled) try t.expect(jitStats(&m).compiles >= 1);
        if (jc.enabled and kwemu.stats_on and jc.simd_ok and !jc.fma_ok) {
            const generic = &m.cpu.priv.stats.jit.gen_words;
            for (0..kwemu.gen_words_n) |entry| {
                const key = @as(u64, case.word & 0xffff_fc00) | (1 << 32);
                if (generic[3 * entry] == key) try t.expectEqual(@as(u64, 0), generic[3 * entry + 1]);
            }
        }
    }
}

/// FP ops behind a member's FP entry check (emit.zig `fpEntry`), double and
/// single (S registers read the low halves of D1..D4).
const fp_checked_words = [_]u32{
    0x1e62_2820, // fadd d0, d1, d2
    0x1e64_0803, // fmul d3, d0, d4
    0x1e66_1865, // fdiv d5, d3, d6
    0x1e61_c0a7, // fsqrt d7, d5
    0x1e62_8828, // fnmul d8, d1, d2
    0x1f42_0c29, // fmadd d9, d1, d2, d3
    0x4e6c_d56a, // fadd v10.2d, v11.2d, v12.2d
    0x6e6c_dd6d, // fmul v13.2d, v11.2d, v12.2d
    0x1e62_3833, // fsub d19, d1, d2
    0x1e22_2834, // fadd s20, s1, s2
    0x1e24_0836, // fmul s22, s1, s4
    0x1f62_8c35, // fnmsub d21, d1, d2, d3
    0x1f02_8c37, // fmsub s23, s1, s2, s3
    0x4eec_d578, // fsub v24.2d, v11.2d, v12.2d
    0x6e6c_fd79, // fdiv v25.2d, v11.2d, v12.2d
    svc,
};

fn fpCase(m: *Machine, fpsr: u32, in: [4]f64, v11: [2]f64, v12: [2]f64) void {
    m.regs.pc = 0x10000;
    m.regs.fpcr = 0;
    m.regs.fpsr = fpsr;
    for ([_]u5{ 1, 2, 4, 6 }, in) |r, x| m.regs.v[r] = @as(u64, @bitCast(x));
    m.regs.v[11] = @bitCast(v11);
    m.regs.v[12] = @bitCast(v12);
}

test "a64 jit: FP entry checks at levels 0, 1 and 2 match the interpreter; failing modules fall back" {
    const nan: f64 = @bitCast(@as(u64, 0x7ff8_0000_0000_1234));
    const inputs = [_]struct { in: [4]f64, v11: [2]f64, v12: [2]f64 }{
        .{ .in = .{ 1.5, 2.25, 3.0, 0.75 }, .v11 = .{ 1.5, -2.0 }, .v12 = .{ 0.25, 8.0 } }, // in range
        .{ .in = .{ 0.0, -0.0, 3.0, 0.75 }, .v11 = .{ 0.0, -0.0 }, .v12 = .{ -0.0, 5.0 } }, // exact zeros
        .{ .in = .{ 1e308, 1e308, 3.0, 0.0 }, .v11 = .{ 1e308, 1.0 }, .v12 = .{ 1e308, 1.0 } }, // overflow, x / 0
        .{ .in = .{ nan, 1.0, 3.0, 0.75 }, .v11 = .{ 1.0, nan }, .v12 = .{ 2.0, 3.0 } }, // NaN, also in lane 1
        .{ .in = .{ 1e-300, 1.0, 1e-300, 0.75 }, .v11 = .{ 1e-300, 1.0 }, .v12 = .{ 1e-10, 1.0 } }, // subnormal results
    };
    for ([_]u32{ 0, c.FPSR_IXC, c.FPSR_CUMULATIVE }) |fpsr| {
        for (inputs) |x| {
            var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
            defer for (&ms) |*m| m.deinit();
            for (&ms) |*m| m.code(0x10000, &fp_checked_words);
            for (0..3) |_| {
                for (&ms) |*m| fpCase(m, fpsr, x.in, x.v11, x.v12);
                const et = ms[0].run(100);
                const er = ms[1].runRef(100);
                try t.expectEqual(er, et);
                try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
            }
        }
    }
    if (!jc.enabled or !jc.simd_ok) return;
    // Overflow at level 1 fails a per-op test on every pass: after
    // fp_miss_limit of them in one window the module is compiled again at
    // its level, and calls the interpreter for such results.
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x10000, &fp_checked_words);
    for (0..2 * jc.fp_miss_limit) |_| {
        fpCase(&m, c.FPSR_IXC, inputs[2].in, inputs[2].v11, inputs[2].v12);
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
    }
    try t.expectEqual(@as(u8, 2), jc.fpCap(m.cpu, 0x10000));
    if (jitStats(&m).fp_emit_level == 0) return; // module format v2 takes no level
    try t.expect(jc.fpCalls(m.cpu, 0x10000));
    try t.expectEqual(@as(u8, 1), jitStats(&m).fp_emit_level);
    try t.expectEqual(@as(u64, jc.fp_miss_limit), jitStats(&m).handbacks);
}

/// A self-loop of one inexact or exact FADD (d1 + d2) per pass.
const fp_loop = [_]u32{
    0x1e62_2820, // fadd d0, d1, d2
    0xf100_0400, // subs x0, x0, #1
    0x54ff_ffc1, // b.ne the fadd
    svc,
};
/// The same loop in two blocks (a region) that the page's one entry leads to.
const fp_loop2 = [_]u32{
    0x1e62_2820, // fadd d0, d1, d2
    0xb400_0060, // cbz x0, the svc
    0xd100_0400, // sub x0, x0, #1
    0x17ff_fffd, // b the fadd
    svc,
};

/// Run the loop at 0x10000 for `budget` instructions, which must end it.
fn fpLoopRun(m: *Machine, fpsr: u32, v1: f64, v2: f64, budget: u64) !void {
    m.regs.pc = 0x10000;
    m.regs.x[0] = 1 << 40;
    m.regs.fpcr = 0;
    m.regs.fpsr = fpsr;
    m.regs.v[1] = @as(u64, @bitCast(v1));
    m.regs.v[2] = @as(u64, @bitCast(v2));
    try t.expectEqual(@as(u32, mach.EV_BUDGET), m.run(budget));
}

/// The FP level of the module that holds the block at 0x10000.
fn fpLevelNow(m: *Machine) ?u8 {
    for (m.cpu.blocks()) |*blk| {
        if (blk.pc == 0x10000 and jc.slotOf(blk) != 0) return jc.pool(m.cpu)[jc.slotOf(blk) - 1].fp_level;
    }
    return null;
}

test "a64 jit: a hot module compiled on exact values is raised once FPSR.IXC, then every flag, is set" {
    for ([_][]const u32{ &fp_loop, &fp_loop2 }) |words| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            m.code(0x10000, words);
            m.regs.x[0] = 1 << 40;
        }
        const skip = !jc.enabled or !jc.simd_ok;
        // Exact sums, then inexact ones (which set IXC in the loop itself),
        // then every flag; state and counts match the reference all along.
        for ([_]struct { fpsr: ?u32, b: f64, level: u8 }{
            .{ .fpsr = 0, .b = 2.0, .level = 0 },
            .{ .fpsr = null, .b = 1e-20, .level = 1 },
            .{ .fpsr = c.FPSR_CUMULATIVE, .b = 1e-20, .level = 2 },
        }, 0..) |x, phase| {
            for (0..2 * jc.fp_sample_limit) |i| {
                for (&ms) |*m| {
                    if (i == 0) if (x.fpsr) |f| {
                        m.regs.fpsr = f;
                    };
                    m.regs.v[1] = @as(u64, @bitCast(@as(f64, 1.0)));
                    m.regs.v[2] = @as(u64, @bitCast(x.b));
                }
                try t.expectEqual(ms[1].runRef(1001), ms[0].run(1001));
                try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
                try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
                // Not before it was seen often enough.
                if (!skip and phase > 0 and i + 1 < jc.fp_sample_limit) try t.expectEqual(x.level - 1, fpLevelNow(&ms[0]).?);
            }
            if (skip) continue;
            try t.expectEqual(x.level, fpLevelNow(&ms[0]).?);
            try t.expectEqual(@as(u32, @intCast(phase)), jitStats(&ms[0]).fp_raises);
        }
        if (skip) continue;
        // At the level it can have, it stays as it is.
        const n = jitStats(&ms[0]).compiles;
        for (0..4 * jc.fp_sample_limit) |_| try fpLoopRun(&ms[0], c.FPSR_CUMULATIVE, 1.0, 1e-20, 1000);
        try t.expectEqual(n, jitStats(&ms[0]).compiles);
    }
}

test "a64 jit: modules without FP checks or with MSR FPSR are not compiled again for a higher FP level" {
    if (!jc.enabled) return error.SkipZigTest;
    const none = [_]u32{ 0x9100_0421, 0xf100_0400, 0x54ff_ffc1, svc }; // add x1, x1, #1; subs; b.ne
    const msr = [_]u32{ 0x1e62_2820, 0xd51b_4423, 0xf100_0400, 0x54ff_ffa1, svc }; // fadd; msr fpsr, x3; ...
    for ([_][]const u32{ &none, &msr }) |words| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        if (!jc.simd_ok) return error.SkipZigTest;
        m.code(0x10000, words);
        m.regs.x[3] = c.FPSR_CUMULATIVE;
        try fpLoopRun(&m, 0, 1.0, 1e-20, 1000);
        const n = jitStats(&m).compiles;
        for (0..4 * jc.fp_sample_limit) |_| try fpLoopRun(&m, c.FPSR_CUMULATIVE, 1.0, 1e-20, 1000);
        try t.expectEqual(n, jitStats(&m).compiles);
    }
}

test "a64 jit: rare failed FP checks do not lower a module, frequent ones do" {
    if (!jc.enabled) return error.SkipZigTest;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    if (!jc.simd_ok) return error.SkipZigTest;
    m.code(0x10000, &fp_loop);
    const st = jitStats(&m);
    const window = 1 << jc.fp_window_shift;
    // One failure (the entry check, IXC clear) each 1/8 of the window: many
    // times fp_miss_limit of them in all. (icount is the module's clock.)
    for (0..8 * jc.fp_miss_limit) |i| {
        try fpLoopRun(&m, if (i == 0) c.FPSR_IXC else 0, 1.0, 1e-20, 1000);
        m.cpu.icount += window / 8;
    }
    try t.expect(st.handbacks >= 7 * jc.fp_miss_limit);
    try t.expectEqual(@as(?u8, 1), fpLevelNow(&m));
    try t.expectEqual(@as(u64, 1), st.compiles);
    try t.expectEqual(@as(u8, 2), jc.fpCap(m.cpu, 0x10000));
    // As many in one window lower it.
    m.cpu.icount += window;
    for (0..jc.fp_miss_limit) |_| {
        try t.expectEqual(@as(u8, 2), jc.fpCap(m.cpu, 0x10000));
        try fpLoopRun(&m, 0, 1.0, 1e-20, 1000);
    }
    try t.expectEqual(@as(u8, 0), jc.fpCap(m.cpu, 0x10000));
    try t.expectEqual(@as(u64, 1), st.compiles); // at the start of the next run
    try fpLoopRun(&m, c.FPSR_IXC, 1.0, 1e-20, 1000);
    try t.expectEqual(@as(?u8, 0), fpLevelNow(&m));
    try t.expectEqual(@as(u64, 2), st.compiles);
    // The cap runs out, and the block gets its level back.
    for (0..2 * jc.fp_sample_limit) |_| try fpLoopRun(&m, c.FPSR_IXC, 1.0, 1e-20, 1000);
    try t.expectEqual(@as(?u8, 0), fpLevelNow(&m));
    m.cpu.icount += (1 << jc.fp_hold_shift) + (1 << jc.fp_time_shift);
    try t.expectEqual(@as(u8, 2), jc.fpCap(m.cpu, 0x10000));
    for (0..2 * jc.fp_sample_limit) |_| try fpLoopRun(&m, c.FPSR_IXC, 1.0, 1e-20, 1000);
    try t.expectEqual(@as(?u8, 1), fpLevelNow(&m));
}

test "a64 jit: a region keeps its members when its FP level is lowered and raised" {
    if (!jc.enabled) return error.SkipZigTest;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    if (!jc.simd_ok) return error.SkipZigTest;
    m.code(0x10000, &fp_loop2);
    const T = struct {
        fn members(x: *Machine) usize {
            var n: usize = 0;
            for (x.cpu.blocks()) |*blk| {
                if (blk.pc != 0x10000 or jc.slotOf(blk) == 0) continue;
                for (jc.pool(x.cpu)[jc.slotOf(blk) - 1].members) |i| n += @intFromBool(i != 0);
            }
            return n;
        }
    };
    for (0..2) |_| try fpLoopRun(&m, c.FPSR_IXC, 1.0, 1e-20, 1000);
    const n = T.members(&m);
    if (fpLevelNow(&m).? == 0) return error.SkipZigTest; // module format v2 takes no level
    try t.expect(n >= 1);
    // Entered without IXC often enough; the next run starts with the lower level.
    for (0..jc.fp_miss_limit + 1) |_| try fpLoopRun(&m, 0, 1.0, 1e-20, 100);
    try t.expectEqual(@as(?u8, 0), fpLevelNow(&m));
    try t.expectEqual(n, T.members(&m));
    m.cpu.icount += (1 << jc.fp_hold_shift) + (1 << jc.fp_time_shift);
    for (0..jc.fp_sample_limit + 1) |_| try fpLoopRun(&m, c.FPSR_IXC, 1.0, 1e-20, 1000);
    try t.expectEqual(@as(?u8, 1), fpLevelNow(&m));
    try t.expectEqual(n, T.members(&m));
}

test "a64 jit: a block whose FP entry checks keep failing is compiled again ever more rarely" {
    if (!jc.enabled) return error.SkipZigTest;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    if (!jc.simd_ok) return error.SkipZigTest;
    m.code(0x10000, &fp_loop);
    const st = jitStats(&m);
    // Each step runs often enough with IXC to be raised, enters without it
    // often enough to be lowered, then moves the clock 2^27 instructions on,
    // 2^37 in all.
    var tries: u32 = 0;
    for (0..1024) |_| {
        for (0..jc.fp_sample_limit + 1) |_| try fpLoopRun(&m, c.FPSR_IXC, 1.0, 1e-20, 100);
        if (fpLevelNow(&m).? != 0) for (0..jc.fp_miss_limit + 1) |_| try fpLoopRun(&m, 0, 1.0, 1e-20, 100);
        try t.expectEqual(@as(?u8, 0), fpLevelNow(&m));
        m.cpu.icount += 1 << 27;
        tries = @max(tries, st.fp_raises);
    }
    // Holds of 2^28, 2^30, 2^32, 2^34 and 2^36 instructions end in that time.
    try t.expectEqual(@as(u32, 5), tries);
    // One compile at level 1 and one at level 0 per try, and the first two.
    try t.expect(st.compiles <= 2 * (tries + 1));
}

test "a64 jit: a module that could not be raised is still lowered when its FP checks fail" {
    if (!jc.enabled) return error.SkipZigTest;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    if (!jc.simd_ok) return error.SkipZigTest;
    m.code(0x10000, &fp_loop);
    try fpLoopRun(&m, c.FPSR_IXC, 1.0, 1e-20, 1000);
    try t.expectEqual(@as(?u8, 1), fpLevelNow(&m));
    // The host refuses the module at level 2, which is not tried again.
    hook = .{ .refuse = 1 };
    defer hook = .{};
    for (0..4 * jc.fp_sample_limit) |_| try fpLoopRun(&m, c.FPSR_CUMULATIVE, 1.0, 1e-20, 1000);
    try t.expectEqual(@as(u32, 1), hook.requests);
    try t.expectEqual(@as(?u8, 1), fpLevelNow(&m));
    for (0..jc.fp_miss_limit + 1) |_| try fpLoopRun(&m, 0, 1.0, 1e-20, 100);
    try t.expectEqual(@as(?u8, 0), fpLevelNow(&m));
}

test "a64 jit: a block whose FP results keep failing their checks is compiled again once, at its level, and calls the interpreter" {
    const nan: f64 = @bitCast(@as(u64, 0x7ff8_0000_0000_1234));
    for ([_][]const u32{ &fp_loop, &fp_loop2 }) |words| for ([_]u32{ c.FPSR_IXC, c.FPSR_CUMULATIVE }, 1..) |fpsr, level| for ([_]bool{ false, true }) |taken| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| m.code(0x10000, words);
        const skip = !jc.enabled or !jc.simd_ok or !jc.table_ok;
        if (taken and skip) continue;
        try fpLoopRun(&ms[0], fpsr, 1.0, 1e-20, 1000);
        if (!skip and fpLevelNow(&ms[0]).? == 0) continue; // module format v2 takes no level
        // Other blocks' marks keep the set: a level lower instead.
        if (jc.enabled) if (taken) for (jc.fpCapSet(ms[0].cpu, 0x10000)) |*e| {
            e.* = .{ .key = ~@as(u64, 0x7000_0000), .until = 0, .level = 2, .backoff = 0, .calls = 1 };
        };
        // One run fails often enough, and the next one starts with the new
        // module. The state is the interpreter's all along.
        for (0..6) |i| {
            for (&ms) |*m| {
                m.regs.pc = 0x10000;
                m.regs.x[0] = 1 << 40;
                m.regs.fpcr = 0;
                m.regs.fpsr = fpsr;
                m.regs.v[1] = @as(u64, @bitCast(if (i < 4) nan else 1.0));
                m.regs.v[2] = @as(u64, @bitCast(@as(f64, 1e-20)));
            }
            const icount = [2]u64{ ms[0].cpu.icount, ms[1].cpu.icount };
            try t.expectEqual(ms[1].runRef(4001), ms[0].run(4001));
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
            try t.expectEqual(ms[1].cpu.icount - icount[1], ms[0].cpu.icount - icount[0]);
        }
        if (skip) continue;
        const st = jitStats(&ms[0]);
        if (taken) { // (its cap gave it an entry, which a later failure may mark)
            try t.expect(fpLevelNow(&ms[0]).? < level);
            continue;
        }
        try t.expect(jc.fpCalls(ms[0].cpu, 0x10000));
        try t.expectEqual(@as(?u8, @intCast(level)), fpLevelNow(&ms[0]));
        const n = st.compiles;
        const hb = st.handbacks;
        try t.expect(hb >= jc.fp_miss_limit);
        // No later clock brings it back.
        for (0..64) |_| {
            ms[0].cpu.icount += 1 << 32;
            for (0..jc.fp_sample_limit + 4) |_| try fpLoopRun(&ms[0], fpsr, nan, 1.0, 2000);
        }
        try t.expectEqual(n, st.compiles);
        try t.expectEqual(hb, st.handbacks);
    };
}

test "a64 jit: every checked FP op matches the interpreter on edge operands at levels 1 and 2" {
    // Rd = 0, Rn = 1, Rm = 2, Ra = 3 (FMLA, FMLS: the addend is Rd).
    const Op1 = struct { w: u32, dbl: bool, lanes: u8, a: enum { none, d, r3 } = .none, elem: bool = false };
    const list = [_]Op1{
        .{ .w = 0x4e22_d420, .dbl = false, .lanes = 4 }, // fadd .4s
        .{ .w = 0x4ea2_d420, .dbl = false, .lanes = 4 }, // fsub
        .{ .w = 0x6e22_dc20, .dbl = false, .lanes = 4 }, // fmul
        .{ .w = 0x6e21_dc20, .dbl = false, .lanes = 4 }, // fmul v0, v1, v1
        .{ .w = 0x4e22_dc20, .dbl = false, .lanes = 4 }, // fmulx
        .{ .w = 0x6e22_fc20, .dbl = false, .lanes = 4 }, // fdiv
        .{ .w = 0x4f82_9020, .dbl = false, .lanes = 4, .elem = true }, // fmul v2.s[0]
        .{ .w = 0x6f82_9020, .dbl = false, .lanes = 4, .elem = true }, // fmulx v2.s[0]
        .{ .w = 0x4e62_d420, .dbl = true, .lanes = 2 }, // fadd .2d
        .{ .w = 0x4ee2_d420, .dbl = true, .lanes = 2 }, // fsub
        .{ .w = 0x6e62_dc20, .dbl = true, .lanes = 2 }, // fmul
        .{ .w = 0x4e62_dc20, .dbl = true, .lanes = 2 }, // fmulx
        .{ .w = 0x6e62_fc20, .dbl = true, .lanes = 2 }, // fdiv
        .{ .w = 0x4fc2_9020, .dbl = true, .lanes = 2, .elem = true }, // fmul v2.d[0]
        .{ .w = 0x6fc2_9020, .dbl = true, .lanes = 2, .elem = true }, // fmulx v2.d[0]
        .{ .w = 0x1e22_2820, .dbl = false, .lanes = 1 }, // fadd s
        .{ .w = 0x1e22_3820, .dbl = false, .lanes = 1 }, // fsub s
        .{ .w = 0x1e22_0820, .dbl = false, .lanes = 1 }, // fmul s
        .{ .w = 0x1e22_8820, .dbl = false, .lanes = 1 }, // fnmul s
        .{ .w = 0x1e22_1820, .dbl = false, .lanes = 1 }, // fdiv s
        .{ .w = 0x1e21_c020, .dbl = false, .lanes = 1 }, // fsqrt s
        .{ .w = 0x1e62_2820, .dbl = true, .lanes = 1 }, // fadd d
        .{ .w = 0x1e62_3820, .dbl = true, .lanes = 1 }, // fsub d
        .{ .w = 0x1e62_0820, .dbl = true, .lanes = 1 }, // fmul d
        .{ .w = 0x1e62_8820, .dbl = true, .lanes = 1 }, // fnmul d
        .{ .w = 0x1e62_1820, .dbl = true, .lanes = 1 }, // fdiv d
        .{ .w = 0x1e61_c020, .dbl = true, .lanes = 1 }, // fsqrt d
        .{ .w = 0x4e22_cc20, .dbl = false, .lanes = 4, .a = .d }, // fmla .4s
        .{ .w = 0x4ea2_cc20, .dbl = false, .lanes = 4, .a = .d }, // fmls
        .{ .w = 0x4f82_1020, .dbl = false, .lanes = 4, .a = .d, .elem = true }, // fmla v2.s[0]
        .{ .w = 0x4f82_5020, .dbl = false, .lanes = 4, .a = .d, .elem = true }, // fmls v2.s[0]
        .{ .w = 0x4e62_cc20, .dbl = true, .lanes = 2, .a = .d }, // fmla .2d
        .{ .w = 0x4ee2_cc20, .dbl = true, .lanes = 2, .a = .d }, // fmls
        .{ .w = 0x4fc2_1020, .dbl = true, .lanes = 2, .a = .d, .elem = true }, // fmla v2.d[0]
        .{ .w = 0x4fc2_5020, .dbl = true, .lanes = 2, .a = .d, .elem = true }, // fmls v2.d[0]
        .{ .w = 0x1f02_0c20, .dbl = false, .lanes = 1, .a = .r3 }, // fmadd s
        .{ .w = 0x1f02_8c20, .dbl = false, .lanes = 1, .a = .r3 }, // fmsub s
        .{ .w = 0x1f22_0c20, .dbl = false, .lanes = 1, .a = .r3 }, // fnmadd s
        .{ .w = 0x1f22_8c20, .dbl = false, .lanes = 1, .a = .r3 }, // fnmsub s
        .{ .w = 0x1f42_0c20, .dbl = true, .lanes = 1, .a = .r3 }, // fmadd d
        .{ .w = 0x1f42_8c20, .dbl = true, .lanes = 1, .a = .r3 }, // fmsub d
        .{ .w = 0x1f62_0c20, .dbl = true, .lanes = 1, .a = .r3 }, // fnmadd d
        .{ .w = 0x1f62_8c20, .dbl = true, .lanes = 1, .a = .r3 }, // fnmsub d
    };
    // Zeros, subnormals, the lowest normal binades, factors whose products
    // land around them, the ordinary, the top binade, infinity, quiet and
    // signalling NaNs with payloads; each also negated.
    const s_edges = [_]u64{
        0,           1,           0x0040_0001, 0x007f_ffff, 0x0080_0000, 0x0080_0001, 0x00ff_ffff, 0x0100_0000, 0x1fff_ffff,
        0x2000_0000, 0x2040_0001, 0x3f00_0000, 0x3f7f_ffff, 0x3f80_0000, 0x3f80_0001, 0x4040_0000, 0x5f7f_ffff, 0x5f80_0000,
        0x7e80_0000, 0x7eff_ffff, 0x7f00_0000, 0x7f7f_ffff, 0x7f80_0000, 0x7fc0_1234, 0x7f80_1234,
    };
    const d_edges = [_]u64{
        0,                     1,                     0x0008_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x0010_0000_0000_0000, 0x0010_0000_0000_0001,
        0x001f_ffff_ffff_ffff, 0x0020_0000_0000_0000, 0x1fff_ffff_ffff_ffff, 0x2000_0000_0000_0000, 0x2008_0000_0000_0001, 0x3fe0_0000_0000_0000,
        0x3fef_ffff_ffff_ffff, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0001, 0x4008_0000_0000_0000, 0x5fef_ffff_ffff_ffff, 0x5ff0_0000_0000_0000,
        0x7fd0_0000_0000_0000, 0x7fdf_ffff_ffff_ffff, 0x7fe0_0000_0000_0000, 0x7fef_ffff_ffff_ffff, 0x7ff0_0000_0000_0000, 0x7ff8_0000_0000_1234,
        0x7ff0_0000_0000_1234,
    };
    const S = struct {
        /// x in lane `lane` (all ones: every lane), `rest` in the others.
        fn put(dbl: bool, lanes: u8, lane: usize, x: u64, rest: f64) u128 {
            var v: u128 = 0;
            const bits: u7 = if (dbl) 64 else 32;
            for (0..lanes) |i| {
                const f: u64 = if (dbl) @bitCast(rest) else @as(u32, @bitCast(@as(f32, @floatCast(rest))));
                const y = if (i == lane or lane == ~@as(usize, 0)) x else f;
                v |= @as(u128, y) << @intCast(i * bits);
            }
            return v;
        }
    };
    var probe = try Machine.init(t.allocator); // sets jc.simd_ok, jc.fma_ok
    probe.deinit();
    for (list) |x| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| m.code(0x10000, &.{ x.w, svc });
        const edges: []const u64 = if (x.dbl) &d_edges else &s_edges;
        const sign: u64 = if (x.dbl) 1 << 63 else 1 << 31;
        const checked = jc.enabled and jc.simd_ok and (x.a == .none or jc.fma_ok);
        for ([_]u32{ c.FPSR_IXC, c.FPSR_CUMULATIVE }, 1..) |fpsr, level| for ([_]bool{ false, true }) |calls| {
            // Compiled anew at this level, handing failed results back or
            // calling the interpreter for them.
            if (calls and !(checked and jc.table_ok)) continue;
            if (jc.enabled) {
                jc.releaseAll(ms[0].cpu);
                jc.fpCapSet(ms[0].cpu, 0x10000)[0] = .{ .key = ~@as(u64, 0x10000), .until = 0, .level = 2, .backoff = 0, .calls = @intFromBool(calls) };
            }
            const before = if (jc.enabled) jitStats(&ms[0]).handbacks else 0;
            var cases: u64 = 0;
            const n_a: usize = if (x.a == .none) 1 else edges.len;
            for (0..n_a) |ia| for (edges, 0..) |en, in| for (edges, 0..) |em, im| {
                // Two of the eight sign combinations per triple.
                for (0..2) |k| {
                    const h = ia * 5 + in * 3 + im + k * 3;
                    const lane = h % x.lanes;
                    const n = S.put(x.dbl, x.lanes, lane, en ^ (if (h & 1 != 0) sign else 0), 1.0);
                    const vm = S.put(x.dbl, x.lanes, if (x.elem) ~@as(usize, 0) else lane, em ^ (if (h & 2 != 0) sign else 0), 1.0);
                    const va = S.put(x.dbl, x.lanes, lane, edges[ia] ^ (if (h & 4 != 0) sign else 0), 3.0);
                    for (&ms) |*m| {
                        m.regs.pc = 0x10000;
                        m.regs.fpcr = 0;
                        m.regs.fpsr = fpsr;
                        m.regs.v[0] = if (x.a == .d) va else 0;
                        m.regs.v[1] = n;
                        m.regs.v[2] = vm;
                        m.regs.v[3] = va;
                    }
                    if (jc.enabled) for (jc.pool(ms[0].cpu)) |*e| {
                        e.fp_miss = 0; // stay at this level
                    };
                    try t.expectEqual(ms[1].runRef(100), ms[0].run(100));
                    if (!std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs))) {
                        std.debug.print("word {x} level {d}: n {x} m {x} a {x}: {x} fpsr {x}, reference {x} fpsr {x}\n", .{
                            x.w, level, n, vm, va, ms[0].regs.v[0], ms[0].regs.fpsr, ms[1].regs.v[0], ms[1].regs.fpsr,
                        });
                        return error.TestUnexpectedResult;
                    }
                    cases += 1;
                }
            };
            if (checked) {
                try t.expectEqual(@as(?u8, @intCast(level)), fpLevelNow(&ms[0]));
                const hb = jitStats(&ms[0]).handbacks - before;
                if (calls) try t.expectEqual(@as(u64, 0), hb) else try t.expect(hb > 0 and hb < cases); // both paths ran
            }
        };
    }
}

test "a64 jit: failed FP entry checks and zero results of non-zero operands hand back at level 1" {
    const inf = std.math.inf(f64);
    const Case = struct { in: [4]f64, v11: [2]f64, v12: [2]f64 };
    const fine: Case = .{ .in = .{ 1.5, 2.25, 3.0, 0.75 }, .v11 = .{ 1.5, -2.0 }, .v12 = .{ 0.25, 8.0 } };
    // Compiled at level 1, then entered with FPSR cleared, RMode not
    // nearest, or FZ set.
    const states = [_]struct { fpcr: u32, fpsr: u32 }{
        .{ .fpcr = 0, .fpsr = 0 },
        .{ .fpcr = 2 << c.FPCR_RMODE_SHIFT, .fpsr = c.FPSR_IXC },
        .{ .fpcr = c.FPCR_FZ, .fpsr = c.FPSR_IXC },
    };
    for (states) |st| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| m.code(0x10000, &fp_checked_words);
        for (0..3) |pass| {
            for (&ms) |*m| {
                fpCase(m, c.FPSR_IXC, fine.in, fine.v11, fine.v12);
                if (pass > 0) {
                    m.regs.fpcr = st.fpcr;
                    m.regs.fpsr = st.fpsr;
                }
            }
            try t.expectEqual(ms[1].runRef(100), ms[0].run(100));
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        }
        if (jc.enabled and jc.simd_ok) try t.expect(jitStats(&ms[0]).handbacks >= 1);
    }
    // Zeros that are not exact or whose exactness the result test cannot
    // see: products that underflow, and a quotient by an infinity.
    const zeros = [_]Case{
        .{ .in = .{ 1e-200, 0.0, 1e-200, 3.0 }, .v11 = .{ 1e-200, 1.0 }, .v12 = .{ 1e-200, 1.0 } },
        .{ .in = .{ 1.0, 0.0, 2.0, inf }, .v11 = .{ 1.0, 2.0 }, .v12 = .{ 3.0, 4.0 } },
    };
    for (zeros) |x| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| m.code(0x10000, &fp_checked_words);
        for (0..3) |_| {
            for (&ms) |*m| fpCase(m, c.FPSR_IXC, x.in, x.v11, x.v12);
            try t.expectEqual(ms[1].runRef(100), ms[0].run(100));
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        }
        if (jc.enabled and jc.simd_ok) try t.expect(jitStats(&ms[0]).handbacks >= 1);
    }
    // The scalar ops in range, a .2d op failing its own test: a NaN in lane
    // 1 (both levels), an overflow (level 1 only).
    const nan: f64 = @bitCast(@as(u64, 0x7ff8_0000_0000_1234));
    const vec_cases = [_]struct { fpsr: u32, v11: [2]f64, v12: [2]f64, handback: bool }{
        .{ .fpsr = c.FPSR_IXC, .v11 = .{ 1.0, nan }, .v12 = .{ 2.0, 3.0 }, .handback = true },
        .{ .fpsr = c.FPSR_CUMULATIVE, .v11 = .{ 1.0, nan }, .v12 = .{ 2.0, 3.0 }, .handback = true },
        .{ .fpsr = c.FPSR_IXC, .v11 = .{ 1e308, 1.0 }, .v12 = .{ 1e308, 1.0 }, .handback = true },
        .{ .fpsr = c.FPSR_CUMULATIVE, .v11 = .{ 1e308, 1.0 }, .v12 = .{ 1e308, 1.0 }, .handback = false },
    };
    for (vec_cases) |x| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| m.code(0x10000, &fp_checked_words);
        for (0..3) |_| {
            for (&ms) |*m| fpCase(m, x.fpsr, fine.in, x.v11, x.v12);
            try t.expectEqual(ms[1].runRef(100), ms[0].run(100));
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        }
        if (jc.enabled and jc.simd_ok) {
            const st = jitStats(&ms[0]);
            try t.expectEqual(@as(u8, if (x.fpsr == c.FPSR_IXC) 1 else 2), st.fp_emit_level);
            if (x.handback) try t.expect(st.handbacks >= 1) else try t.expectEqual(@as(u64, 0), st.handbacks);
        }
    }
}

test "a64 jit: FP levels: MSR FPCR/FPSR keep a module at level 0, failing entry checks step a module down 2, 1, 0" {
    if (!jc.enabled) return error.SkipZigTest;
    // msr fpcr, x0; msr fpsr, x0
    for ([_]u32{ 0xd51b_4400, 0xd51b_4420 }) |msr| {
        var m = try Machine.init(t.allocator); // sets jc.simd_ok
        defer m.deinit();
        if (!jc.simd_ok) return error.SkipZigTest;
        m.code(0x10000, &.{ 0x1e62_2820, msr, svc }); // fadd d0, d1, d2
        m.regs.x[0] = if (msr == 0xd51b_4420) c.FPSR_CUMULATIVE else 0;
        m.regs.fpsr = c.FPSR_CUMULATIVE;
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        try t.expectEqual(@as(u8, 0), jitStats(&m).fp_emit_level);
    }
    // Compiled with every flag set, then entered with IXC alone, then with none.
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x10000, &fp_checked_words);
    for ([_]u32{ c.FPSR_CUMULATIVE, c.FPSR_IXC, 0 }, [_]u8{ 2, 1, 0 }) |fpsr, cap| {
        for (0..2 * jc.fp_miss_limit) |_| {
            fpCase(&m, fpsr, .{ 1.5, 2.25, 3.0, 0.75 }, .{ 1.0, 2.0 }, .{ 2.0, 3.0 });
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        }
        if (jitStats(&m).fp_emit_level == 0 and cap != 0) return; // module format v2 takes no level
        try t.expectEqual(cap, jc.fpCap(m.cpu, 0x10000));
    }
    try t.expect(jitStats(&m).frees >= 2);
}

/// Runs `words` from 0x10000 on the JIT and on the reference three times
/// with FPCR 0, `fpsr` and V registers from `setV`; the module must have been
/// compiled at FP level `level`, and `handback` says whether any op was
/// handed back.
fn fpLevelCase(words: []const u32, fpsr: u32, level: u8, handback: bool, setV: *const fn (*Machine) void) !void {
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| m.code(0x10000, words);
    for (0..3) |pass| {
        for (&ms) |*m| {
            m.regs.pc = 0x10000;
            m.regs.fpcr = 0;
            m.regs.fpsr = fpsr;
            setV(m);
        }
        try t.expectEqual(ms[1].runRef(100), ms[0].run(100));
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        if (jc.enabled and pass == 0 and jc.simd_ok) try t.expectEqual(level, jitStats(&ms[0]).fp_emit_level);
    }
    if (!jc.enabled or !jc.simd_ok or !jc.fma_ok) return;
    const st = jitStats(&ms[0]);
    if (handback) try t.expect(st.handbacks >= 1) else try t.expectEqual(@as(u64, 0), st.handbacks);
}

fn splat4(x: f32) u128 {
    return @bitCast([4]f32{ x, x, x, x });
}

fn splat2(x: f64) u128 {
    return @bitCast([2]f64{ x, x });
}

test "a64 jit: fused FMLA/FMLS behind the FP entry check match the interpreter at levels 1 and 2" {
    const single = [_]u32{
        0x4e2c_cd6e, // fmla v14.4s, v11.4s, v12.4s
        0x4eac_cd6d, // fmls v13.4s, v11.4s, v12.4s
        0x4fac_1170, // fmla v16.4s, v11.4s, v12.s[1]
        svc,
    };
    const double = [_]u32{
        0x4fcc_196f, // fmla v15.2d, v11.2d, v12.d[1]
        0x4eec_cd71, // fmls v17.2d, v11.2d, v12.2d
        0x4e6c_cd72, // fmla v18.2d, v11.2d, v12.2d
        svc,
    };
    const inf = std.math.inf(f64);
    // n, m and the addend in every lane of V11, V12 and V13..V18; `l1`/`l2`:
    // a hand-back at level 1/2.
    const Case = struct { n: f64, m: f64, a: f64, l1: bool, l2: bool };
    const cases = [_]Case{
        .{ .n = 1.5, .m = 0.25, .a = 1.0, .l1 = false, .l2 = false }, // in range
        .{ .n = -0.0, .m = 3.0, .a = 0.0, .l1 = false, .l2 = false }, // signed zeros, exact
        .{ .n = 0.0, .m = inf, .a = 0.0, .l1 = true, .l2 = true }, // 0 x inf: a NaN
        .{ .n = 2.0, .m = 1.0, .a = -2.0, .l1 = true, .l2 = false }, // FMLA cancels to an exact zero
        .{ .n = 0.0, .m = 3.0, .a = 0x1p-140, .l1 = false, .l2 = false }, // a zero factor: the addend, tiny in single
        .{ .n = 0x1p-80, .m = 0x1p-60, .a = 0.0, .l1 = true, .l2 = false }, // single: subnormal
        .{ .n = 0x1.8p-63, .m = 0x1p-63, .a = 0.0, .l1 = true, .l2 = false }, // single: biased exponent 1
        .{ .n = 0x1p127, .m = 1.5, .a = 0.0, .l1 = false, .l2 = false }, // single: top binade
        .{ .n = 0x1p-80, .m = 0x1p-80, .a = 0.0, .l1 = true, .l2 = false }, // single: underflow to zero
        .{ .n = 0x1p-530, .m = 0x1p-540, .a = 0.0, .l1 = true, .l2 = false }, // double: subnormal
        .{ .n = 0x1.8p-511, .m = 0x1p-511, .a = 0.0, .l1 = true, .l2 = false }, // double: biased exponent 1
        .{ .n = 0x1p1023, .m = 1.5, .a = 0.0, .l1 = false, .l2 = false }, // double: top binade
        .{ .n = 0x1p-600, .m = 0x1p-600, .a = 0.0, .l1 = true, .l2 = false }, // double: underflow to zero
    };
    const S = struct {
        var case: Case = undefined;
        fn setSingle(m: *Machine) void {
            m.regs.v[11] = splat4(@floatCast(case.n));
            m.regs.v[12] = splat4(@floatCast(case.m));
            for (13..19) |r| m.regs.v[r] = splat4(@floatCast(case.a));
        }
        fn setDouble(m: *Machine) void {
            m.regs.v[11] = splat2(case.n);
            m.regs.v[12] = splat2(case.m);
            for (13..19) |r| m.regs.v[r] = splat2(case.a);
        }
    };
    for (cases, 0..) |case, i| {
        S.case = case;
        // Rows 5..8 are single-only, 9..12 double-only magnitudes.
        const in_single = i < 9;
        const in_double = i < 5 or i >= 9;
        if (in_single) {
            // The .4s ops form a check segment, whose test passes an exact
            // zero from a cancellation (row 3).
            try fpLevelCase(&single, c.FPSR_IXC, 1, case.l1 and i != 3, &S.setSingle);
            try fpLevelCase(&single, c.FPSR_CUMULATIVE, 2, case.l2, &S.setSingle);
        }
        if (in_double) {
            // The .2d ops also form a check segment, whose test passes an exact
            // zero from a cancellation (row 3).
            try fpLevelCase(&double, c.FPSR_IXC, 1, case.l1 and i != 3, &S.setDouble);
            try fpLevelCase(&double, c.FPSR_CUMULATIVE, 2, case.l2, &S.setDouble);
        }
    }
    // By element: a zero selected element beside non-zero ones, a zero
    // addend: every result is an exact zero or in range, the zeros explained
    // by the broadcast element only.
    const E = struct {
        fn setSingle(m: *Machine) void {
            m.regs.v[11] = splat4(1.5);
            m.regs.v[12] = @bitCast([4]f32{ 3.0, 0.0, 3.0, 3.0 });
            for (13..19) |r| m.regs.v[r] = 0;
        }
        fn setDouble(m: *Machine) void {
            m.regs.v[11] = splat2(1.5);
            m.regs.v[12] = @bitCast([2]f64{ 3.0, 0.0 });
            for (13..19) |r| m.regs.v[r] = 0;
        }
    };
    try fpLevelCase(&single, c.FPSR_IXC, 1, false, &E.setSingle);
    try fpLevelCase(&double, c.FPSR_IXC, 1, false, &E.setDouble);
}

test "a64 jit: an FMLA-only member gets the FP entry check: a failed check hands back, or calls the interpreter once it failed often" {
    if (!jc.enabled) return error.SkipZigTest;
    {
        var probe = try Machine.init(t.allocator); // sets jc.simd_ok, jc.fma_ok
        probe.deinit();
    }
    if (!jc.simd_ok or !jc.fma_ok) return error.SkipZigTest;
    const words = [_]u32{ 0x4e2c_cd6e, svc }; // fmla v14.4s, v11.4s, v12.4s
    // Compiled at level 1, then entered with FPSR cleared. (One machine with
    // compiled code at a time: they share the test host's slots.)
    {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| m.code(0x10000, &words);
        for (0..3) |pass| {
            for (&ms) |*m| {
                m.regs.pc = 0x10000;
                m.regs.fpcr = 0;
                m.regs.fpsr = if (pass == 0) c.FPSR_IXC else 0;
                m.regs.v[11] = splat4(1.5);
                m.regs.v[12] = splat4(2.0);
                m.regs.v[14] = splat4(1.0);
            }
            try t.expectEqual(ms[1].runRef(100), ms[0].run(100));
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        }
        try t.expect(jitStats(&ms[0]).handbacks >= 1);
    }
    // A NaN lane fails at any level: the module calls the interpreter for it.
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x10000, &words);
    for (0..4 * jc.fp_miss_limit) |_| {
        m.regs.pc = 0x10000;
        m.regs.fpcr = 0;
        m.regs.fpsr = c.FPSR_CUMULATIVE;
        m.regs.v[11] = @bitCast([4]u32{ 0x3fc0_0000, 0x7fc0_1234, 0x3fc0_0000, 0x3fc0_0000 });
        m.regs.v[12] = splat4(2.0);
        m.regs.v[14] = splat4(1.0);
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
    }
    if (jitStats(&m).fp_emit_level == 0) return; // module format v2 takes no level
    try t.expect(jc.fpCalls(m.cpu, 0x10000));
    try t.expectEqual(@as(u8, 2), jitStats(&m).fp_emit_level);
    try t.expectEqual(@as(u64, jc.fp_miss_limit), jitStats(&m).handbacks);
}

test "a64 jit: a run of grouped .4s FP ops behind the FP entry check matches the interpreter" {
    const words = [_]u32{
        0x4e23_d441, // fadd v1.4s, v2.4s, v3.4s
        0x4e23_cc44, // fmla v4.4s, v2.4s, v3.4s
        0x4ea3_d445, // fsub v5.4s, v2.4s, v3.4s
        svc,
    };
    const S = struct {
        var lane1: f32 = 0;
        fn set(m: *Machine) void {
            m.regs.v[2] = @bitCast([4]f32{ 1.5, -2.0, 3.25, 0.0 });
            m.regs.v[3] = @bitCast([4]f32{ 0.5, lane1, -1.0, 0.0 });
            m.regs.v[4] = splat4(1.0);
        }
    };
    // In range; then an input outside the run's range and an FMLA
    // overflow in lane 1, which hands back at level 1 only.
    for ([_]f32{ 4.0, 0x1p127 * 1.9 }, [_]bool{ false, true }) |x, overflow| {
        S.lane1 = x;
        try fpLevelCase(&words, c.FPSR_IXC, 1, overflow, &S.set);
        try fpLevelCase(&words, c.FPSR_CUMULATIVE, 2, false, &S.set);
    }
}

test "a64 jit: .4s and by-element FP ops behind the FP entry check match the interpreter at levels 1 and 2" {
    // No three groupable ops in a row (vec.zig `emitFpRun`): each op takes
    // its own checked form.
    const sum = [_]u32{
        0x4e2c_d56e, // fadd v14.4s, v11.4s, v12.4s
        0x4eac_d570, // fsub v16.4s, v11.4s, v12.4s
        svc,
    };
    const mul = [_]u32{
        0x6e2c_dd6f, // fmul v15.4s, v11.4s, v12.4s
        0x4fac_916d, // fmul v13.4s, v11.4s, v12.s[1]
        svc,
    };
    const mulx = [_]u32{
        0x4e2c_dd72, // fmulx v18.4s, v11.4s, v12.4s
        0x6fac_916e, // fmulx v14.4s, v11.4s, v12.s[1]
        svc,
    };
    const div = [_]u32{ 0x6e2c_fd71, svc }; // fdiv v17.4s, v11.4s, v12.4s
    const mul_d = [_]u32{
        0x4fcc_996f, // fmul v15.2d, v11.2d, v12.d[1]
        0x6fcc_9970, // fmulx v16.2d, v11.2d, v12.d[1]
        svc,
    };
    if (jc.enabled) {
        var probe = try Machine.init(t.allocator); // sets jc.simd_ok
        probe.deinit();
        if (jc.simd_ok) {
            const vec = @import("vec.zig");
            for ([_][]const u32{ &sum, &mul, &mulx, &div, &mul_d }) |words| for (words[0 .. words.len - 1]) |w|
                try t.expect(vec.fpCheckable(vec.decode(w) orelse return error.TestUnexpectedResult));
            // Q = 0 keeps its own guard: fmul v15.2s, v11.2s, v12.2s
            try t.expect(!vec.fpCheckable(vec.decode(0x2e2c_dd6f) orelse return error.TestUnexpectedResult));
        }
    }
    const inf = std.math.inf(f64);
    const S = struct {
        var n: f64 = 0;
        var m: f64 = 0;
        // Lane 1 holds the case, the other lanes are in range for every op.
        fn setSingle(mc: *Machine) void {
            mc.regs.v[11] = @bitCast([4]f32{ 1.5, @floatCast(n), 1.5, 3.0 });
            mc.regs.v[12] = @bitCast([4]f32{ 0.25, @floatCast(m), 0.25, 5.0 });
        }
        fn setDouble(mc: *Machine) void {
            mc.regs.v[11] = @bitCast([2]f64{ 1.5, n });
            mc.regs.v[12] = @bitCast([2]f64{ 0.25, m });
        }
    };
    // `l1`/`l2`: a hand-back at level 1/2.
    const Case = struct { words: []const u32, n: f64, m: f64, l1: bool, l2: bool };
    const cases = [_]Case{
        .{ .words = &sum, .n = 1.5, .m = 0.25, .l1 = false, .l2 = false },
        .{ .words = &sum, .n = 2.0, .m = 2.0, .l1 = false, .l2 = false }, // cancels to an exact zero
        .{ .words = &sum, .n = -0.0, .m = 0.0, .l1 = false, .l2 = false },
        .{ .words = &sum, .n = 0x1.8p-126, .m = 0x1p-126, .l1 = false, .l2 = false }, // fsub: subnormal, exact
        .{ .words = &sum, .n = 0x1.8p127, .m = 0x1p127, .l1 = true, .l2 = false }, // fadd overflows
        .{ .words = &sum, .n = inf, .m = inf, .l1 = true, .l2 = true }, // fsub: a NaN
        .{ .words = &mul, .n = 1.5, .m = 0.25, .l1 = false, .l2 = false },
        .{ .words = &mul, .n = -0.0, .m = 3.0, .l1 = false, .l2 = false }, // a zero factor in Vn
        .{ .words = &mul, .n = 3.0, .m = 0.0, .l1 = false, .l2 = false }, // in Vm, and the selected element
        .{ .words = &mul, .n = 0x1p-80, .m = 0x1p-60, .l1 = true, .l2 = false }, // subnormal
        .{ .words = &mul, .n = 0x1.8p-63, .m = 0x1p-63, .l1 = true, .l2 = false }, // biased exponent 1
        .{ .words = &mul, .n = 0x1p-80, .m = 0x1p-80, .l1 = true, .l2 = false }, // underflows to zero
        .{ .words = &mul, .n = 0x1p127, .m = 1.5, .l1 = false, .l2 = false }, // top binade
        .{ .words = &mul, .n = 0.0, .m = inf, .l1 = true, .l2 = true }, // a NaN
        .{ .words = &mulx, .n = 1.5, .m = 0.0, .l1 = false, .l2 = false },
        .{ .words = &mulx, .n = 0.0, .m = inf, .l1 = true, .l2 = true }, // FMULX: 2.0
        .{ .words = &div, .n = 1.5, .m = 0.25, .l1 = false, .l2 = false },
        .{ .words = &div, .n = -0.0, .m = 3.0, .l1 = false, .l2 = false }, // an exact zero quotient
        .{ .words = &div, .n = 1.0, .m = inf, .l1 = true, .l2 = false }, // a zero the result test cannot explain
        .{ .words = &div, .n = 1.0, .m = 0.0, .l1 = true, .l2 = false }, // x / 0
        .{ .words = &div, .n = 0.0, .m = 0.0, .l1 = true, .l2 = true }, // a NaN
    };
    for (cases) |x| {
        S.n = x.n;
        S.m = x.m;
        try fpLevelCase(x.words, c.FPSR_IXC, 1, x.l1, &S.setSingle);
        try fpLevelCase(x.words, c.FPSR_CUMULATIVE, 2, x.l2, &S.setSingle);
    }
    const double = [_]Case{
        .{ .words = &mul_d, .n = 1.5, .m = 0.25, .l1 = false, .l2 = false },
        .{ .words = &mul_d, .n = 2.0, .m = -0.0, .l1 = false, .l2 = false },
        .{ .words = &mul_d, .n = 0x1p-600, .m = 0x1p-600, .l1 = true, .l2 = false }, // underflows to zero
        .{ .words = &mul_d, .n = 0.0, .m = inf, .l1 = true, .l2 = true },
    };
    for (double) |x| {
        S.n = x.n;
        S.m = x.m;
        try fpLevelCase(x.words, c.FPSR_IXC, 1, x.l1, &S.setDouble);
        try fpLevelCase(x.words, c.FPSR_CUMULATIVE, 2, x.l2, &S.setDouble);
    }
}

/// Bytes of the modules `m`'s CPU has installed.
fn moduleBytes(m: *Machine) u64 {
    var n: u64 = 0;
    for (jc.pool(m.cpu)) |e| n += if (e.owner != 0) e.size else 0;
    return n;
}

test "a64 jit: scalar FP ops behind the FP entry check emit only their result test" {
    if (!jc.enabled) return error.SkipZigTest;
    {
        var probe = try Machine.init(t.allocator); // sets jc.simd_ok
        probe.deinit();
    }
    if (!jc.simd_ok) return error.SkipZigTest;
    // Scalar FADD to FSQRT run in the V registers (fpDomain): at level 0
    // each keeps FPCR/FPSR in its guard and an inline cold path (TwoSum,
    // the exact product, the interpreter call); behind the entry check only
    // the result test and a hand-back remain.
    const words = [_]u32{
        0x1e62_2820, // fadd d0, d1, d2
        0x1e62_3823, // fsub d3, d1, d2
        0x1e62_0824, // fmul d4, d1, d2
        0x1e62_8825, // fnmul d5, d1, d2
        0x1e62_1826, // fdiv d6, d1, d2
        0x1e61_c027, // fsqrt d7, d1
        0x1e2d_2988, // fadd s8, s12, s13
        0x1e2d_0989, // fmul s9, s12, s13
        0x1e2d_198a, // fdiv s10, s12, s13
        0x1e21_c18b, // fsqrt s11, s12
        svc,
    };
    var bytes: [3]u64 = undefined;
    for ([_]u32{ 0, c.FPSR_IXC, c.FPSR_CUMULATIVE }, 0..) |fpsr, level| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            m.code(0x10000, &words);
            m.regs.fpsr = fpsr;
            m.regs.v[1] = @as(u64, @bitCast(@as(f64, 1.75)));
            m.regs.v[2] = @as(u64, @bitCast(@as(f64, 0.375)));
            m.regs.v[12] = @as(u32, @bitCast(@as(f32, 1.75)));
            m.regs.v[13] = @as(u32, @bitCast(@as(f32, 0.375)));
        }
        try t.expectEqual(ms[1].runRef(100), ms[0].run(100));
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        const st = jitStats(&ms[0]);
        try t.expectEqual(@as(u8, @intCast(level)), st.fp_emit_level);
        try t.expectEqual(@as(u64, 0), st.handbacks);
        bytes[level] = moduleBytes(&ms[0]);
    }
    // Ops that kept their level 0 guard and cold path behind the entry check
    // would leave level 1 near level 0; level 2 drops the subnormal/overflow
    // check too and stays smaller than level 1.
    try t.expect(bytes[1] + 20 * words.len < bytes[0]);
    try t.expect(bytes[2] + 40 * words.len < bytes[0]);
    try t.expect(bytes[2] < bytes[1]);
}

test "a64 jit: FMULX .2d behind the FP entry check hands 0 x inf back; FRECPS, FRSQRTS keep their own guard" {
    // fmulx .2d shares FMUL's x = 2 (vec.zig threeSameFp) and so its checked
    // form; FRECPS and FRSQRTS (x = 5, 6) are not checked.
    const fmulx: u32 = 0x4e65_dc83; // fmulx v3.2d, v4.2d, v5.2d
    const frecps: u32 = 0x4e65_fc86; // frecps v6.2d, v4.2d, v5.2d
    const frsqrts: u32 = 0x4ee5_fc87; // frsqrts v7.2d, v4.2d, v5.2d
    if (jc.enabled) {
        var probe = try Machine.init(t.allocator); // sets jc.simd_ok, jc.fma_ok
        probe.deinit();
        if (jc.simd_ok) {
            const vec = @import("vec.zig");
            try t.expect(vec.fpCheckable(vec.decode(fmulx) orelse return error.TestUnexpectedResult));
            if (vec.decode(frecps)) |v| try t.expect(!vec.fpCheckable(v));
            if (vec.decode(frsqrts)) |v| try t.expect(!vec.fpCheckable(v));
        }
    }
    const words = [_]u32{ 0x1e62_2820, fmulx, frecps, frsqrts, svc }; // fadd d0, d1, d2 first
    const inf = std.math.inf(f64);
    const S = struct {
        var n: [2]f64 = undefined;
        var m: [2]f64 = undefined;
        fn set(mc: *Machine) void {
            mc.regs.v[1] = @as(u64, @bitCast(@as(f64, 1.5)));
            mc.regs.v[2] = @as(u64, @bitCast(@as(f64, 2.25)));
            mc.regs.v[4] = @bitCast(n);
            mc.regs.v[5] = @bitCast(m);
        }
    };
    const cases = [_]struct { n: [2]f64, m: [2]f64, handback: bool }{
        .{ .n = .{ 1.5, -3.0 }, .m = .{ 0.25, 0.75 }, .handback = false },
        .{ .n = .{ 0.0, 2.0 }, .m = .{ 5.0, -0.0 }, .handback = false }, // exact zeros
        .{ .n = .{ 0.0, inf }, .m = .{ inf, -0.0 }, .handback = true }, // FMULX: +-2.0
        .{ .n = .{ -0.0, 1.0 }, .m = .{ -inf, 1.0 }, .handback = true },
    };
    for (cases) |x| {
        S.n = x.n;
        S.m = x.m;
        try fpLevelCase(&words, c.FPSR_IXC, 1, x.handback, &S.set);
        try fpLevelCase(&words, c.FPSR_CUMULATIVE, 2, x.handback, &S.set);
    }
}

test "a64 jit: FP entry checks across calls that write FPCR and FPSR (chained modules, region loops)" {
    // A loop whose checked FP ops sit before and after a call into another
    // page that runs MSR FPCR and MSR FPSR with values the loop toggles: the
    // return enters the caller's module again (from run, or chained), whose
    // members must check FPCR and FPSR afresh.
    const loop = [_]u32{
        0x1e61_2800, // fadd d0, d0, d1
        0x9400_03ff, // bl 0x11000
        0x1e62_2800, // fadd d0, d0, d2
        0x1e61_0803, // fmul d3, d0, d1
        0x1f41_1004, // fmadd d4, d0, d1, d4
        0x4e61_d4a5, // fadd v5.2d, v5.2d, v1.2d
        0xca06_0042, // eor x2, x2, x6
        0xca08_00e7, // eor x7, x7, x8
        0xf100_04a5, // subs x5, x5, #1
        0x54ff_fee1, // b.ne 0x10000
        svc,
    };
    const callee = [_]u32{
        0xd51b_4402, // msr fpcr, x2
        0xd51b_4427, // msr fpsr, x7
        0xd65f_03c0, // ret
    };
    // FPSR at the start, then the values toggled into FPCR (x6) and FPSR (x8).
    const cases = [_]struct { fpsr: u32, x6: u64, x8: u64 }{
        .{ .fpsr = c.FPSR_IXC, .x6 = 0, .x8 = 0 },
        .{ .fpsr = c.FPSR_CUMULATIVE, .x6 = 0, .x8 = 0 },
        .{ .fpsr = c.FPSR_IXC, .x6 = 2 << c.FPCR_RMODE_SHIFT, .x8 = 0 },
        .{ .fpsr = c.FPSR_CUMULATIVE, .x6 = 3 << c.FPCR_RMODE_SHIFT, .x8 = 0 },
        .{ .fpsr = c.FPSR_IXC, .x6 = c.FPCR_FZ, .x8 = 0 },
        .{ .fpsr = c.FPSR_IXC, .x6 = 0, .x8 = c.FPSR_IXC },
        .{ .fpsr = c.FPSR_CUMULATIVE, .x6 = 0, .x8 = c.FPSR_UFC },
        .{ .fpsr = c.FPSR_CUMULATIVE, .x6 = c.FPCR_DN, .x8 = c.FPSR_CUMULATIVE },
    };
    var top: u8 = 0;
    for (cases) |x| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            m.code(0x11000, &callee);
            m.code(0x10000, &loop);
        }
        for (0..6) |pass| {
            for (&ms) |*m| {
                m.regs.pc = 0x10000;
                m.regs.fpcr = 0;
                m.regs.fpsr = x.fpsr;
                m.regs.x[2] = 0;
                m.regs.x[5] = 40;
                m.regs.x[6] = x.x6;
                m.regs.x[7] = x.fpsr;
                m.regs.x[8] = x.x8;
                m.regs.v[0] = @as(u64, @bitCast(@as(f64, 0.1)));
                m.regs.v[1] = @as(u64, @bitCast(@as(f64, 1.0 / 3.0))) | (@as(u128, @as(u64, @bitCast(@as(f64, 0x1p-1030)))) << 64);
                m.regs.v[2] = @as(u64, @bitCast(@as(f64, 0.7 + @as(f64, @floatFromInt(pass)))));
                m.regs.v[4] = @as(u64, @bitCast(@as(f64, 2.5)));
                m.regs.v[5] = @bitCast([2]f64{ 1.0, 0x1p-1022 });
            }
            try t.expectEqual(ms[1].runRef(5000), ms[0].run(5000));
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
            if (jc.enabled) top = @max(top, jitStats(&ms[0]).fp_emit_level);
        }
    }
    // The caller's modules were compiled behind entry checks.
    if (jc.enabled and jc.simd_ok) try t.expect(top == 2);
}

test "a64 jit: vector FADDP preserves pair order and clears inactive lanes" {
    const cases = [_]struct { word: u32, n: u128, m: u128, result: u128 }{
        .{ // faddp v1.2s, v1.2s, v2.2s, with a subnormal and NaN in inactive lanes
            .word = 0x2e22_d421,
            .n = @bitCast([4]u32{ 0x3f80_0000, 0x4000_0000, 1, 0x7f80_0001 }),
            .m = @bitCast([4]f32{ 10, 20, 30, 40 }),
            .result = @bitCast([4]f32{ 3, 30, 0, 0 }),
        },
        .{ // faddp v2.4s, v1.4s, v2.4s
            .word = 0x6e22_d422,
            .n = @bitCast([4]f32{ 1, 2, 3, 4 }),
            .m = @bitCast([4]f32{ 10, 20, 30, 40 }),
            .result = @bitCast([4]f32{ 3, 7, 30, 70 }),
        },
        .{ // faddp v0.2d, v1.2d, v2.2d
            .word = 0x6e62_d420,
            .n = @bitCast([2]f64{ 1, 2 }),
            .m = @bitCast([2]f64{ 10, 20 }),
            .result = @bitCast([2]f64{ 3, 30 }),
        },
    };
    for (cases) |case| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.code(0x10000, &.{ case.word, svc });
        m.regs.v[1] = case.n;
        m.regs.v[2] = case.m;
        m.regs.fpcr = c.FPCR_FZ;
        m.regs.fpsr = c.FPSR_IXC;
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        try t.expectEqual(case.result, m.regs.v[case.word & 31]);
        try t.expectEqual(c.FPSR_IXC, m.regs.fpsr);
        if (jc.enabled) try t.expect(jitStats(&m).compiles >= 1);
        if (jc.enabled and jc.simd_ok and kwemu.stats_on) {
            const key = @as(u64, case.word & 0xffff_fc00) | (1 << 32);
            const generic = &m.cpu.priv.stats.jit.gen_words;
            for (0..kwemu.gen_words_n) |entry| {
                if (generic[3 * entry] == key) try t.expectEqual(@as(u64, 0), generic[3 * entry + 1]);
            }
        }
    }
}

test "a64 jit: vector FADDP respects flush-to-zero and rounding flags" {
    const cases = [_]struct { fpcr: u32, tiny: u32, result: u32, flags: u32 }{
        .{ .fpcr = c.FPCR_FZ, .tiny = 1, .result = 0x3f80_0000, .flags = c.FPSR_IDC },
        .{ .fpcr = 0, .tiny = 0x3300_0000, .result = 0x3f80_0000, .flags = c.FPSR_IXC },
        .{ .fpcr = 1 << c.FPCR_RMODE_SHIFT, .tiny = 0x3300_0000, .result = 0x3f80_0001, .flags = c.FPSR_IXC },
    };
    for (cases) |case| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.code(0x10000, &.{ 0x6e22_d422, svc }); // faddp v2.4s, v1.4s, v2.4s
        m.regs.fpcr = case.fpcr;
        m.regs.fpsr = if (case.fpcr == c.FPCR_FZ) c.FPSR_IXC else 0;
        const want_flags = m.regs.fpsr | case.flags;
        m.regs.v[1] = @bitCast([4]u32{ 0x3f80_0000, case.tiny, 0x8000_0000, 0x8000_0000 });
        m.regs.v[2] = @bitCast([4]f32{ 10, 20, 30, 40 });
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        const want = [4]u32{ case.result, 0x8000_0000, @bitCast(@as(f32, 30)), @bitCast(@as(f32, 70)) };
        try t.expectEqual(want, @as([4]u32, @bitCast(m.regs.v[2])));
        try t.expectEqual(want_flags, m.regs.fpsr);
    }
}

test "a64 jit: FCVTA preserves ties, saturation and exception flags" {
    for ([_]u32{ 0x3eff_ffff, 0x3f00_0000, 0xbf00_0000, 0xc020_0000, 0x4020_0000, 0x4eff_ffff, 0x4f00_0000, 0x4f80_0000, 0x7f80_0001, 1 }) |bits| {
        for ([_]u32{ 0x1e24_0020, 0x1e25_0020 }) |word| { // FCVTAS/U W0, S1
            var m = try Machine.init(t.allocator);
            defer m.deinit();
            m.code(0x10000, &.{ word, svc });
            m.regs.v[1] = bits;
            m.regs.fpcr = c.FPCR_FZ | (2 << c.FPCR_RMODE_SHIFT);
            const saved = m.regs;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.runRef(100));
            const expected = m.regs;
            m.regs = saved;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
            try t.expectEqual(expected.x[0], m.regs.x[0]);
            try t.expectEqual(expected.fpsr, m.regs.fpsr);
        }
    }
}

test "a64 jit: conditional FP compare only signals on the taken arm" {
    for ([_]u32{ 0, c.Z }) |initial| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.code(0x10000, &.{ 0x1e22_0435, svc }); // FCCMPE S1, S2, #5, EQ
        m.regs.v[1] = 0x7fc0_0001;
        m.regs.nzcv = initial;
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        try t.expectEqual(if (initial == 0) @as(u32, 5 << 28) else c.C | c.V, m.regs.nzcv);
        try t.expectEqual(if (initial == 0) @as(u32, 0) else c.FPSR_IOC, m.regs.fpsr);
    }
}

test "a64 jit: exact widened integers and power-of-two scaling leave IXC clear" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    const words = [_]u32{ 0x4e21_d821, 0x4e22_cc20 }; // SCVTF V1.4S,V1.4S; FMLA V0.4S,V1.4S,V2.4S
    m.code(0x10000, &.{ words[0], words[1], svc });
    m.regs.v[1] = @bitCast([4]i32{ -32768, 0, 32767, 1 << 24 });
    m.regs.v[2] = @bitCast([4]f32{ 1, -1, 2, 0.5 });
    m.regs.fpcr = c.FPCR_FZ;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
    try t.expectEqual([4]f32{ -32768, 0, 65534, 1 << 23 }, @as([4]f32, @bitCast(m.regs.v[0])));
    try t.expectEqual(@as(u32, 0), m.regs.fpsr);
    if (jc.enabled and jc.fma_ok and kwemu.stats_on) {
        const generic = &m.cpu.priv.stats.jit.gen_words;
        for (words) |word| {
            const key = @as(u64, word & 0xffff_fc00) | (1 << 32);
            for (0..kwemu.gen_words_n) |entry| {
                if (generic[3 * entry] == key) try t.expectEqual(@as(u64, 0), generic[3 * entry + 1]);
            }
        }
    }
}

test "a64 jit: adjacent vector adds and multiply-adds match per-instruction rounding" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x10000, &.{
        0x4e22_d423, // FADD V3.4S,V1.4S,V2.4S
        0x6e23_d463, // FADDP V3.4S,V3.4S,V3.4S
        0x4e22_cc23, // FMLA V3.4S,V1.4S,V2.4S
        0x4e22_cc63, // FMLA V3.4S,V3.4S,V2.4S (uses an intermediate as a factor)
        svc,
    });
    const initial = m.regs;
    for ([_][4]u32{
        .{ 0x2f80_0000, 0x4f7f_ffff, 0x8000_0000, 0x3f80_0001 },
        .{ 0xaf80_0001, 0xaf80_0000, 0x3f7f_ffff, 0x8000_0000 },
        .{ 0x2f7f_ffff, 0x4f80_0000, 1, 0x8000_0001 },
        .{ 0x7f80_0001, 0x7f80_0000, 0xff7f_ffff, 0x7fc0_0001 },
    }) |lanes| {
        for ([_]u32{ 0, c.FPCR_FZ, c.FPCR_FZ | (1 << c.FPCR_RMODE_SHIFT) }) |fpcr| {
            for ([_]u32{ 0, c.FPSR_IXC }) |fpsr| {
                m.regs = initial;
                m.regs.v[1] = @bitCast(lanes);
                m.regs.v[2] = @bitCast([4]u32{ 0xaf80_0000, 0x2f80_0000, 0xbf7f_ffff, 0x8000_0000 });
                m.regs.fpcr = fpcr;
                m.regs.fpsr = fpsr;
                const saved = m.regs;
                try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.runRef(100));
                const expected = m.regs;
                m.regs = saved;
                try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
                try t.expectEqual(expected.v, m.regs.v);
                try t.expectEqual(expected.fpsr, m.regs.fpsr);
            }
        }
    }
}

test "a64 jit: mixed-precision min/max retains exact register widths and FPSR" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x10000, &.{
        0x1e22_c042, // FCVT D2,S2
        0x1e22_c108, // FCVT D8,S8
        0x1e68_7808, // FMINNM D8,D0,D8
        0x1e62_6800, // FMAXNM D0,D0,D2
        0x1e62_4108, // FCVT S8,D8
        0x1e62_4002, // FCVT S2,D0 (D0 is also observable)
        svc,
    });
    const initial = m.regs;
    for ([_]u64{ 0, 1 << 63, 0xc021_0000_0000_0000, 0x3ff0_0000_0000_0001, 1, 0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0001 }) |d0| {
        for ([_]u32{ 0, 0x8000_0000, 0x4280_0042, 1, 0x7f80_0001 }) |single| {
            for ([_]u32{ 0, c.FPCR_FZ | c.FPCR_DN, 1 << c.FPCR_RMODE_SHIFT }) |fpcr| {
                m.regs = initial;
                m.regs.v[0] = d0;
                m.regs.v[2] = single;
                m.regs.v[8] = single ^ 0x8000_0000;
                m.regs.fpcr = fpcr;
                m.regs.fpsr = c.FPSR_DZC;
                const saved = m.regs;
                try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.runRef(100));
                const expected = m.regs;
                m.regs = saved;
                try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
                try t.expectEqual(expected.v, m.regs.v);
                try t.expectEqual(expected.fpsr, m.regs.fpsr);
            }
        }
    }
}

test "a64 jit: exact FADDP cancellation with IXC clear ignores inactive lanes" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x10000, &.{ 0x2e22_d423, svc }); // FADDP V3.2S,V1.2S,V2.2S
    m.regs.fpcr = c.FPCR_FZ;
    m.regs.v[1] = @bitCast([4]u32{ 0xbf80_0000, 0x3f80_0000, 0x7f80_0001, 1 });
    m.regs.v[2] = @bitCast([4]u32{ 0x8000_0000, 0x8000_0000, 1, 0x7f80_0001 });
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
    try t.expectEqual([4]u32{ 0, 0x8000_0000, 0, 0 }, @as([4]u32, @bitCast(m.regs.v[3])));
    try t.expectEqual(@as(u32, 0), m.regs.fpsr);
}

test "a64 jit: grouped zero products preserve signs and exceptional factors" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x10000, &.{
        0x4e22_cc23, // FMLA V3.4S,V1.4S,V2.4S
        0x4ea2_cc24, // FMLS V4.4S,V1.4S,V2.4S
        0x6e24_d465, // FADDP V5.4S,V3.4S,V4.4S
        svc,
    });
    const initial = m.regs;
    for ([_]u32{ 0x3f40_0000, 0xbf40_0000, 1, 0x7f80_0000, 0x7f80_0001 }) |factor| {
        m.regs = initial;
        m.regs.fpcr = c.FPCR_FZ;
        m.regs.v[1] = @bitCast([4]u32{ 0, 0x8000_0000, 0x8000_0000, 0 });
        m.regs.v[2] = @bitCast([_]u32{factor} ** 4);
        m.regs.v[3] = m.regs.v[1];
        const saved = m.regs;
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.runRef(100));
        const expected = m.regs;
        m.regs = saved;
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        try t.expectEqual(expected.v, m.regs.v);
        try t.expectEqual(expected.fpsr, m.regs.fpsr);
    }
}

/// movz x0, #7; b . - 4: a self-loop of two instructions at 0x10000.
fn selfLoop(m: *Machine) void {
    m.code(0x10000, &.{ movz_x0_7, b(0x10004, 0x10000) });
}

test "a64 jit: a compiled self-loop retires exactly its budget" {
    for ([_]u64{ 1, 2, 3, 999, 1000, 1001 }) |budget| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        selfLoop(&m);
        try t.expectEqual(@as(u32, mach.EV_BUDGET), m.run(budget));
        try t.expectEqual(budget, m.cpu.icount);
        try t.expectEqual(@as(u64, if (budget % 2 == 0) 0x10000 else 0x10004), m.regs.pc);
        try t.expectEqual(@as(u64, 7), m.regs.x[0]);
        if (jc.enabled and budget >= 1000) try t.expect(jitStats(&m).entries <= 2);
    }
}

test "a64 jit: a compiled self-loop polls *irq_pending at its back edge" {
    if (!jc.enabled) return error.SkipZigTest;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var irq: u32 = 0;
    m.cpu.irq_pending = &irq;
    selfLoop(&m);
    hook = .{ .irq = &irq };
    defer hook = .{};
    // The interrupt is raised during the compile: the first pass runs, the
    // back edge sees it.
    try t.expectEqual(@as(u32, mach.EV_INTERRUPT), m.run(100_000));
    try t.expectEqual(@as(u64, 2), m.cpu.icount);
    try t.expectEqual(@as(u64, 0x10000), m.regs.pc);
}

test "a64 jit: a compiled self-loop polls the code epoch at its back edge" {
    if (!jc.enabled) return error.SkipZigTest;
    for ([_]bool{ false, true }) |changed| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        selfLoop(&m);
        // A stand-in for the global epoch that another CPU bumped: compiled
        // code reads it through epoch_ptr; `run` reads the real one (which
        // did not change), so each stop resumes at the next lookup.
        var fake: u64 = m.cpu.priv.a64.seen_epoch +% @intFromBool(changed);
        m.cpu.priv.a64.epoch_ptr = @intFromPtr(&fake);
        try t.expectEqual(@as(u32, mach.EV_BUDGET), m.run(1000));
        try t.expectEqual(@as(u64, 1000), m.cpu.icount);
        try t.expectEqual(@as(u64, 0x10000), m.regs.pc);
        const entries = jitStats(&m).entries;
        if (changed) try t.expect(entries >= 450) else try t.expectEqual(@as(u64, 1), entries);
    }
}

test "a64 jit: two blocks on two pages that branch to each other form a region" {
    // Every budget from 1 to 40 stops at some member boundary or inside a
    // member (single-stepped); registers start nonzero, so a member's
    // registers written back without having been loaded would show.
    var budgets: [44]u64 = undefined;
    for (0..40) |i| budgets[i] = i + 1;
    budgets[40..].* = .{ 1000, 9999, 10000, 10001 };
    // Without chaining and with it where the host offers it (`chainOut`
    // counts the exits, and sends the one that grows the region to `run`).
    for ([_]bool{ false, true }) |chain| for (budgets) |budget| {
        var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            m.code(0x20000, &.{ movz_x1_5, b(0x20004, 0x10000) });
            m.code(0x10000, &.{ movz_x0_1, movz_x2_3, b(0x10008, 0x20000) });
            for (0..3) |k| m.regs.x[k] = 0x1111 * (k + 7);
            if (jc.enabled) {
                m.cpu.priv.jit.grow_threshold = 1;
                m.cpu.priv.jit.chain = chain and m.cpu.priv.jit.chain;
            }
        }
        const kt = ms[0].run(budget);
        const kr = ms[1].runRef(budget);
        try t.expectEqual(kr, kt);
        try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        if (jc.enabled and budget >= 1000) {
            const st = jitStats(&ms[0]);
            // The first region grew along its exit to the other page.
            try t.expect(st.exit_grows >= 1);
            try t.expect(st.entries < 100);
        }
    };
}

test "a64 jit: a region whose grown module the host refuses keeps its code, closed" {
    if (!jc.enabled) return error.SkipZigTest;
    var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| {
        m.code(0x20000, &.{ movz_x1_5, b(0x20004, 0x10000) });
        m.code(0x10000, &.{ movz_x0_1, movz_x2_3, b(0x10008, 0x20000) });
        m.cpu.priv.jit.grow_threshold = 1;
        m.cpu.priv.jit.chain = false;
    }
    // Requests 1 and 2 compile the two blocks, each on its page; 3 is the
    // first region grown by the other's block.
    hook = .{ .refuse = 3 };
    defer hook = .{};
    const kt = ms[0].run(10_000);
    const kr = ms[1].runRef(10_000);
    try t.expectEqual(kr, kt);
    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
    const st = jitStats(&ms[0]);
    try t.expectEqual(@as(u64, 1), st.fails);
    // Nothing was compiled again but the other region, grown in its turn:
    // it freed its own old module, and nothing else was freed.
    try t.expectEqual(@as(u32, 4), hook.requests);
    try t.expectEqual(@as(u64, 3), st.compiles);
    try t.expectEqual(@as(u64, 1), st.exit_grows);
    try t.expectEqual(@as(u64, 1), st.frees);
    for ([_]u64{ 0x10000, 0x20000 }) |pc| {
        const set = ms[0].cpu.blockSet(pc);
        var found = false;
        for (ms[0].cpu.blocks()[set..][0..kwemu.block_ways]) |*x| {
            if (x.pc == pc) found = x.jx.st >= jc.compiled;
        }
        try t.expect(found);
    }
}

test "a64 jit: compile_ret_no_inline slot is never absorbed by noteExit or expandRegion" {
    if (!jc.enabled) return error.SkipZigTest;
    // 1) `noteExit` / `noteHot` (with `grow_threshold = 1`, both chained and
    //    unchained) must NOT absorb a `compile_ret_no_inline` target slot into
    //    the caller's region, and the `no_inline` return bit alone must not
    //    perturb `st.threshold`.
    {
        var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        // Only 2 blocks total: caller (0x10000) -> callee (0x20000) -> caller (0x10000).
        // Page 0 (0x10000): add x1, x1, #1; b 0x20000
        // Page 1 (0x20000): add x0, x0, #7; b 0x10000
        const caller = [_]u32{
            0x9100_0421, // 0x10000: add x1, x1, #1
            0x1400_3fff, // 0x10004: b 0x20000
        };
        const callee = [_]u32{
            0x9100_1c00, // 0x20000: add x0, x0, #7
            0x17ff_bfff, // 0x20004: b 0x10000
        };
        for (&ms) |*m| {
            m.code(0x10000, &caller);
            m.code(0x20000, &callee);
        }
        const orig_thresh = ms[0].cpu.priv.jit.threshold;
        ms[0].cpu.priv.jit.grow_threshold = 1;

        // First compile (req == 1) is the callee at 0x20000: return `compile_ret_no_inline`.
        hook = .{
            .result = struct {
                fn f(req: u32) i32 {
                    return if (req == 1) jc.compile_ret_no_inline else 0;
                }
            }.f,
        };
        defer hook = .{};

        // Pre-compile callee (req 1 -> no_inline external AOT slot) with budget = 2.
        for (&ms) |*m| {
            m.regs = .{ .pc = 0x20000 };
            m.regs.x[0] = 0;
            m.regs.x[1] = 0;
        }
        try t.expectEqual(@as(u32, mach.EV_BUDGET), ms[0].run(2));
        try t.expectEqual(@as(u32, mach.EV_BUDGET), ms[1].runRef(2));
        try t.expectEqual(@as(u64, 7), ms[0].regs.x[0]);
        try t.expectEqual(orig_thresh, ms[0].cpu.priv.jit.threshold);

        const callee_blk = try ms[0].cpu.lookupIn(tier.Blocks, 0x20000);
        try t.expect(jc.isNoInlineBlock(ms[0].cpu, callee_blk));
        const callee_slot = jc.slotIndex(callee_blk);

        // Run 500 ping-pong iterations (2000 insns) between caller (0x10000) and
        // no_inline callee (0x20000).
        try t.expectEqual(@as(u32, mach.EV_BUDGET), ms[0].run(2000));
        try t.expectEqual(@as(u32, mach.EV_BUDGET), ms[1].runRef(2000));
        try t.expectEqual(ms[1].regs.x[0], ms[0].regs.x[0]);
        try t.expectEqual(ms[1].regs.x[1], ms[0].regs.x[1]);
        try t.expectEqual(@as(u64, 501 * 7), ms[0].regs.x[0]);

        const st = jitStats(&ms[0]);
        try t.expectEqual(@as(u64, 0), st.exit_grows);
        try t.expectEqual(callee_slot, jc.slotIndex(callee_blk));
        for (jc.pool(ms[0].cpu), 0..) |pe, pi| {
            if (pe.owner == 0 or pi == callee_slot) continue;
            for (pe.members) |mb| {
                if (mb == 0) continue;
                try t.expect(jc.memberBlock(ms[0].cpu, mb).pc != 0x20000);
            }
        }
    }

    // 2) `expandRegion` (RO-sealed small leaf BL callee inlining) must also
    //    refuse to pull a `compile_ret_no_inline` callee into the caller's region.
    {
        var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        const caller = [_]u32{
            0x9400_4000, // 0x10000: bl 0x20000
            0xf100_0421, // 0x10004: subs x1, x1, #1
            0x54ff_ffc1, // 0x10008: b.ne 0x10000
            svc, // 0x1000c: svc #0
        };
        const callee = [_]u32{
            0x9100_1c00, // 0x20000: add x0, x0, #7
            0xd65f_03c0, // 0x20004: ret
        };
        const stop_stub = [_]u32{svc}; // 0x30000: svc #0 (separate page for callee pre-compile)
        for (&ms) |*m| {
            m.code(0x10000, &caller);
            m.code(0x20000, &callee);
            m.code(0x30000, &stop_stub);
        }
        const orig_caps = ms[0].cpu.priv.jit.caps;
        jc.applyCaps(ms[0].cpu, (orig_caps | jc.cap_ro_zero_smc) & ~jc.cap_fast_jit);
        defer jc.applyCaps(ms[0].cpu, orig_caps);
        ms[0].cpu.priv.jit.grow_threshold = 1;

        hook = .{
            .result = struct {
                fn f(req: u32) i32 {
                    return if (req == 1) jc.compile_ret_no_inline else 0;
                }
            }.f,
        };
        defer hook = .{};

        for (&ms) |*m| {
            m.regs = .{ .pc = 0x20000 };
            m.regs.x[0] = 0;
            m.regs.x[30] = 0x30000;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[0].run(1000));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[1].runRef(1000));
        const callee_blk = try ms[0].cpu.lookupIn(tier.Blocks, 0x20000);
        try t.expect(jc.isNoInlineBlock(ms[0].cpu, callee_blk));
        const callee_slot = jc.slotIndex(callee_blk);

        for (&ms) |*m| {
            m.regs = .{ .pc = 0x10000 };
            m.regs.x[0] = 0;
            m.regs.x[1] = 100;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[0].run(100_000));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[1].runRef(100_000));
        try t.expectEqual(@as(u64, 100 * 7), ms[0].regs.x[0]);
        try t.expectEqual(ms[1].regs.x[0], ms[0].regs.x[0]);

        const st = jitStats(&ms[0]);
        try t.expectEqual(@as(u32, 0), st.ro_guest_slots);
        try t.expectEqual(@as(u64, 0), st.exit_grows);
        try t.expectEqual(callee_slot, jc.slotIndex(callee_blk));
        for (jc.pool(ms[0].cpu), 0..) |pe, pi| {
            if (pe.owner == 0 or pi == callee_slot) continue;
            for (pe.members) |mb| {
                if (mb == 0) continue;
                try t.expect(jc.memberBlock(ms[0].cpu, mb).pc != 0x20000);
            }
        }
    }
}

test "a64 jit: a flush asked for during a compile looks the block up again" {
    if (!jc.enabled) return error.SkipZigTest;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x10000, &.{ movz_x0_1, movz_x1_5, svc });
    hook = .{ .cpu = m.cpu, .flush_every = 1 };
    defer hook = .{};
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
    try t.expectEqual(@as(u64, 5), m.regs.x[1]);
    try t.expectEqual(@as(u64, 3), m.cpu.icount);
    try t.expect(hook.flushes >= 1);
}

/// ADDs per chain page: with the branch, one block (`tier.max_block`).
const chain_adds = @min(40, tier.max_block - 1);

/// An outer loop of `iters` passes over a self-loop at 0x10000 (x1 counts
/// down from 100) and a chain of 19 pages from 0x40000, each `chain_adds`
/// ADDs of x3 and a branch to the next; a 20th page counts x2 down and
/// branches back to 0x10000, then SVC. Each pass decodes 800 to 1000 arena
/// slots.
fn chainProgram(m: *Machine, iters: u16) void {
    const add_x0_1: u32 = 0x9100_0400; // add x0, x0, #1
    const add_x3_1: u32 = 0x9100_0463; // add x3, x3, #1
    const subs_x1_1: u32 = 0xf100_0421; // subs x1, x1, #1
    const subs_x2_1: u32 = 0xf100_0442; // subs x2, x2, #1
    const bne_back3: u32 = 0x5400_0000 | ((@as(u32, @bitCast(@as(i32, -2))) & 0x7ffff) << 5) | 1; // b.ne . - 8
    const movz_x1_100: u32 = 0xd280_0c81;
    m.code(0x10000, &.{ add_x0_1, subs_x1_1, bne_back3, movz_x1_100, b(0x10010, 0x40000) });
    var w: [chain_adds + 1]u32 = undefined;
    for (0..chain_adds) |i| w[i] = add_x3_1;
    for (0..19) |p| {
        const va = 0x40000 + p * 4096;
        w[chain_adds] = b(va + 4 * chain_adds, va + 4096);
        m.code(va, &w);
    }
    const last = 0x40000 + 19 * 4096;
    m.code(last, &.{ subs_x2_1, 0x5400_0000 | ((@as(u32, @truncate((0x10000 -% (last + 4)) >> 2)) & 0x7ffff) << 5) | 1, svc });
    m.regs.x[1] = 100;
    m.regs.x[2] = iters;
    m.regs.pc = 0x10000;
}

fn shrinkArena(m: *Machine, nursery: u64, tenured: u64) void {
    m.cpu.priv.nursery = nursery;
    m.cpu.priv.ten_mask = tenured - 1;
    m.cpu.resetCache();
}

test "a64 jit: nursery resets and the tenured ring keep running the right code" {
    // Nursery of 600 slots (a reset every pass); tenured rings that hold
    // less than everything compiled (the oldest go), or all of it.
    for ([_]u64{ 2048, 4096, 65536 }) |ten| {
        var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            chainProgram(m, 6);
            shrinkArena(m, 600, ten);
        }
        const kt = ms[0].run(1 << 30);
        const kr = ms[1].runRef(1 << 30);
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), kr);
        try t.expectEqual(kr, kt);
        try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        try t.expectEqual(@as(u64, 6 * 19 * chain_adds), ms[0].regs.x[3]);
        if (jc.enabled and ten >= 4096) {
            // Everything is compiled once (eager host: at its first pass) and
            // stays compiled across the nursery resets of later passes.
            const st = jitStats(&ms[0]);
            try t.expect(st.compiles <= 23);
            if (!st.chain) try t.expect(st.entries >= 6 * 20);
        }
    }
}

test "a64 jit: the largest struct kw_cpu runs and compiles like the default one" {
    // One machine at a time: the slot pool is the wasm instance's.
    var regs: [2]mach.Regs = undefined;
    var compiles: [2]u64 = .{ 0, 0 };
    for ([_]usize{ kwemu.cpu_size, kwemu.cpu_size_max }, 0..) |cpu_size, i| {
        var m = try Machine.initCpuSize(t.allocator, 2 << 20, cpu_size);
        defer m.deinit();
        if (cpu_size != kwemu.cpu_size) m.cpu.grow();
        chainProgram(&m, 6);
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(1 << 30));
        regs[i] = m.regs;
        if (jc.enabled) compiles[i] = jitStats(&m).compiles;
        if (cpu_size == kwemu.cpu_size) continue;
        try t.expectEqual(@as(usize, 1 << 16), m.cpu.blocks().len);
        if (!jc.enabled) continue;
        try t.expectEqual(jc.npool_max, jc.pool(m.cpu).len);
    }
    try t.expect(std.mem.eql(u8, std.mem.asBytes(&regs[0]), std.mem.asBytes(&regs[1])));
    try t.expectEqual(@as(u64, 6 * 19 * chain_adds), regs[1].x[3]);
    try t.expectEqual(compiles[0], compiles[1]);
    if (jc.enabled) try t.expect(compiles[1] > 0);
}

test "a64 jit: the last block of the largest block table is a region member like any other" {
    if (!jc.enabled) return error.SkipZigTest;
    var m = try Machine.initCpuSize(t.allocator, 2 << 20, kwemu.cpu_size_max);
    defer m.deinit();
    m.cpu.grow();
    const blocks = m.cpu.blocks();
    // One block per way of the last set, each a branch in the last word of
    // its page, in a loop that x2 counts.
    var pcs: [kwemu.block_ways]u64 = undefined;
    var found: usize = 0;
    var page: u64 = 0x20;
    while (found < pcs.len) : (page += 1) {
        const pc = (page << 12) + 0xffc;
        if (m.cpu.blockSet(pc) != blocks.len - kwemu.block_ways) continue;
        pcs[found] = pc;
        found += 1;
    }
    const tail = pcs[0] - 0xffc - 0x1000;
    for (pcs, 0..) |pc, k| {
        m.code(pc & ~@as(u64, 0xfff), &.{svc});
        std.mem.writeInt(u32, m.at(pc)[0..4], b(pc, if (k + 1 < pcs.len) pcs[k + 1] else tail), .little);
    }
    const iters = 2000;
    const add_x3_1: u32 = 0x9100_0463;
    const subs_x2_1: u32 = 0xf100_0442;
    m.code(tail, &.{ add_x3_1, subs_x2_1, 0x5400_0000 | ((@as(u32, @truncate((pcs[0] -% (tail + 8)) >> 2)) & 0x7ffff) << 5) | 1, svc });
    m.regs.x[2] = iters;
    m.regs.pc = pcs[0];
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(1 << 30));
    try t.expectEqual(@as(u64, iters), m.regs.x[3]);
    // Its index + 1 does not fit 16 bits.
    const last = &blocks[blocks.len - 1];
    try t.expect(std.mem.indexOfScalar(u64, &pcs, last.pc) != null);
    const slot = jc.slotOf(last);
    try t.expect(slot != 0);
    try t.expect(std.mem.indexOfScalar(u32, &jc.pool(m.cpu)[slot - 1].members, jc.memberEntry(m.cpu, last)) != null);
}

/// -Dkwemu-cache-grow-after grows every cache that can after a fixed number of compiles, whatever these tests set up.
const forced_growth = @import("kwemu_options").cache_grow_after != 0;

/// A machine whose caches can grow from the default size to the largest. What
/// they do not use yet holds a pattern: nothing may depend on what is there.
fn growingMachine(mem: usize) !Machine {
    const m = try Machine.initCpuSize(t.allocator, mem, kwemu.cpu_size_max);
    const reserve: [*]u8 = @ptrCast(m.cpu);
    @memset(reserve[kwemu.cpu_size .. kwemu.cpu_size_max - @sizeOf([kwemu.Grow.dropped_n]u32)], 0xa5);
    return m;
}

test "a64 jit: caches that keep dropping what gets hot again grow, others stay" {
    if (forced_growth) return error.SkipZigTest;
    // A reserved size with the default's ring has nothing to grow for.
    {
        var m = try Machine.initCpuSize(t.allocator, 2 << 20, kwemu.cpu_size + (2 << 20));
        defer m.deinit();
        try t.expectEqual(kwemu.cpu_size + (2 << 20), m.cpu.cache_size);
    }
    // Rings of 512 slots (half the blocks a pass runs, so every pass compiles
    // again what the ring dropped in the pass before) and of 65536 (all).
    for ([_]u64{ 512, 65536 }) |ten| {
        var ms: [2]Machine = .{ try growingMachine(2 << 20), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        const iters = 400;
        for (&ms) |*m| {
            chainProgram(m, iters);
            shrinkArena(m, 600, ten);
        }
        try t.expectEqual(kwemu.cpu_size, ms[0].cpu.cache_size);
        // In slices that end inside blocks: the switch comes in the middle of one.
        while (true) {
            const kt = ms[0].run(777);
            const kr = ms[1].runRef(777);
            try t.expectEqual(kr, kt);
            try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
            if (kr == mach.EV_SYSCALL) break;
        }
        try t.expectEqual(@as(u64, iters * 19 * chain_adds), ms[0].regs.x[3]);
        if (!jc.enabled) continue;
        const grown = ten == 512;
        try t.expectEqual(if (grown) kwemu.cpu_size_max else kwemu.cpu_size, ms[0].cpu.cache_size);
        try t.expectEqual(@as(usize, if (grown) 1 << 16 else 1 << 15), ms[0].cpu.blocks().len);
        try t.expectEqual(if (grown) jc.npool_max else jc.npool_default, jc.pool(ms[0].cpu).len);
        try t.expect(jitStats(&ms[0]).compiles > 0);
    }
}

test "a64 jit: a ring that drops code nobody runs again does not grow the caches" {
    if (!jc.enabled or forced_growth) return error.SkipZigTest;
    var m = try growingMachine(4 << 20);
    defer m.deinit();
    // 400 pages, each a block that runs once: two windows of drops, and
    // nothing comes back.
    const add_x3_1: u32 = 0x9100_0463;
    const pages = 400;
    for (0..pages) |p| {
        const va = 0x100000 + p * 4096;
        m.code(va, &.{ add_x3_1, add_x3_1, add_x3_1, if (p + 1 < pages) b(va + 12, va + 4096) else svc });
    }
    m.regs.pc = 0x100000;
    shrinkArena(&m, 600, 512);
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(1 << 30));
    try t.expectEqual(@as(u64, 3 * pages), m.regs.x[3]);
    try t.expect(jitStats(&m).compiles >= pages - 1);
    try t.expectEqual(kwemu.cpu_size, m.cpu.cache_size);
}

test "a64 jit: growing the caches between any two slices of a run changes nothing" {
    if (forced_growth) return error.SkipZigTest;
    for (1..9) |grow_at| {
        var ms: [2]Machine = .{ try growingMachine(2 << 20), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| chainProgram(m, 6);
        var slice: usize = 0;
        while (true) : (slice += 1) {
            if (slice == grow_at) ms[0].cpu.grow();
            const kt = ms[0].run(777);
            const kr = ms[1].runRef(777);
            try t.expectEqual(kr, kt);
            try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
            if (kr == mach.EV_SYSCALL) break;
        }
        try t.expect(slice >= grow_at);
        try t.expectEqual(kwemu.cpu_size_max, ms[0].cpu.cache_size);
        try t.expectEqual(@as(u64, 6 * 19 * chain_adds), ms[0].regs.x[3]);
        if (jc.enabled) try t.expect(jitStats(&ms[0]).compiles > 0);
    }
}

test "a64 jit: caches whose reserve is lent out ask for it and grow once they have it" {
    if (!jc.enabled or forced_growth) return error.SkipZigTest;
    var ms: [2]Machine = .{ try growingMachine(2 << 20), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    const iters = 400;
    for (&ms) |*m| {
        chainProgram(m, iters);
        shrinkArena(m, 600, 512);
    }
    ms[0].cpu.cache_hold = 1;
    var asked_at: ?u64 = null;
    var compiles_at_release: ?u64 = null;
    while (true) {
        const kt = ms[0].run(777);
        const kr = ms[1].runRef(777);
        try t.expectEqual(kr, kt);
        try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        if (kr == mach.EV_SYSCALL) break;
        if (compiles_at_release) |before| {
            if (jitStats(&ms[0]).compiles > before) try t.expectEqual(kwemu.cpu_size_max, ms[0].cpu.cache_size);
        }
        if (ms[0].cpu.cache_hold == 0) continue;
        // Held: nothing past the start is written, however often it asks.
        try t.expectEqual(kwemu.cpu_size, ms[0].cpu.cache_size);
        const reserve: [*]const u8 = @ptrCast(ms[0].cpu);
        try t.expect(std.mem.allEqual(u8, reserve[kwemu.cpu_size .. kwemu.cpu_size_max - @sizeOf([kwemu.Grow.dropped_n]u32)], 0xa5));
        if (ms[0].cpu.cache_ask == 0) continue;
        asked_at = asked_at orelse ms[0].cpu.icount;
        ms[0].cpu.cache_ask = 0;
        // The caller frees the reserve a while after the first request. A
        // snapshot restored right then (kw_host_reset) loses no request:
        // the next compile that would install a module grows instead.
        if (ms[0].cpu.icount > asked_at.? + 20 * 777) {
            ms[0].cpu.cache_hold = 0;
            ms[0].cpu.resetCache();
            compiles_at_release = jitStats(&ms[0]).compiles;
        }
    }
    try t.expect(asked_at != null);
    try t.expectEqual(@as(u32, 0), ms[0].cpu.cache_hold);
    try t.expectEqual(kwemu.cpu_size_max, ms[0].cpu.cache_size);
    try t.expectEqual(@as(u64, iters * 19 * chain_adds), ms[0].regs.x[3]);
}

test "a64 jit: a block decoded again after a nursery reset goes on counting" {
    if (!jc.enabled) return error.SkipZigTest;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    chainProgram(&m, 5);
    shrinkArena(&m, 600, 60000);
    m.cpu.priv.jit.threshold = 1000;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(1 << 30));
    // The first chain page (one block) ran 5 times, each pass decoded anew
    // after a reset: 5 passes charged in all, not just the last pass.
    const pc: u64 = 0x40000;
    const set = m.cpu.blockSet(pc);
    const blk = for (m.cpu.blocks()[set..][0..kwemu.block_ways]) |*x| {
        if (x.pc == pc) break x;
    } else return error.TestUnexpectedResult;
    try t.expectEqual(@as(u32, 1000 - 5 * (chain_adds + 1)), blk.jx.st);
}

test "a64 jit: a host's compile cost raises the threshold of new blocks, one step at most" {
    if (!jc.enabled) return error.SkipZigTest;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    const st = &m.cpu.priv.jit;
    const caps = st.caps;
    const base = jc.baseThreshold(caps);
    // The unit tests' host is eager: its threshold stays 1 whatever it says.
    jc.costShift(st, 2);
    try t.expectEqual(@as(u32, 1), st.threshold);
    // A host that compiles at the threshold.
    st.caps = caps & ~jc.cap_eager;
    st.threshold = base;
    jc.costShift(st, 0); // old hosts, the test host: nothing
    try t.expectEqual(base, st.threshold);
    jc.costShift(st, 2);
    try t.expectEqual(base << 1, st.threshold);
    jc.costShift(st, 9); // bounded by max_cost_shift
    try t.expectEqual(base << jc.max_cost_shift, st.threshold);
    jc.costShift(st, 1); // the built-in one again
    try t.expectEqual(base, st.threshold);
    jc.costShift(st, -1); // a failure says nothing
    try t.expectEqual(base, st.threshold);
    // A block decoded now counts down from the threshold in force.
    jc.costShift(st, 2);
    try t.expectEqual(base << 1, jc.newBlock(m.cpu).st);
    st.caps = caps & ~jc.cap_available; // no JIT: never
    st.threshold = jc.never;
    jc.costShift(st, 2);
    try t.expectEqual(jc.never, st.threshold);
    st.caps = caps;
    st.threshold = 1;
}

/// Four blocks on four pages in a loop, each a module of its own (regions of
/// one member, no growth): A, B, C (which rings a doorbell when x5 = 1 by
/// storing x5 at [x6]), D, back to A. Every transfer is between modules.
fn modulesLoop(m: *Machine) void {
    const addi_x0: u32 = 0x9100_0400; // add x0, x0, #1
    const str_w5: u32 = 0xb900_00c5; // str w5, [x6]
    for (0..4) |k| {
        const va: u64 = 0x10000 + k * 0x1000;
        const next: u64 = 0x10000 + ((k + 1) % 4) * 0x1000;
        if (k == 2) m.code(va, &.{ str_w5, addi_x0, b(va + 8, next) }) else m.code(va, &.{ addi_x0, b(va + 4, next) });
    }
    m.mapData(0x40000, 1);
    m.regs.x[6] = 0x40000;
    m.regs.pc = 0x10000;
    if (jc.enabled) {
        m.cpu.priv.jit.region_max = 1;
        m.cpu.priv.jit.grow_threshold = std.math.maxInt(u32);
    }
}

test "a64 jit: chaining between modules: budgets, interrupts" {
    var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| modulesLoop(m);
    const T = &ms[0];
    const R = &ms[1];
    if (jc.enabled) {
        // Without tail calls only v1 can chain. Don't silently skip the
        // entry-count checks below if the host requests that path.
        const st = &T.cpu.priv.jit;
        const required = jc.cap_available | jc.cap_table | jc.cap_chain;
        if (st.caps & required == required and st.caps & jc.cap_tail == 0) {
            try t.expectEqual(st.caps & jc.cap_v2 == 0, st.chain);
        }
    }

    try t.expectEqual(@as(u32, mach.EV_BUDGET), T.run(20000));
    // Both chaining paths keep control inside `enter` for many blocks.
    // Without chaining, `run` calls `enter` once per block.
    if (jc.enabled and T.cpu.priv.jit.chain) {
        const e0 = T.cpu.priv.jit.entries;
        try t.expectEqual(@as(u32, mach.EV_BUDGET), T.run(20000));
        try t.expect(T.cpu.priv.jit.entries - e0 < 10);
    }
    // Every budget ends exactly where the reference loop's does.
    for (1..80) |budget| {
        for (&ms) |*m| {
            m.regs.pc = 0x10000;
            m.regs.x[0] = 0;
            m.cpu.icount = 0;
        }
        const et = T.run(budget);
        const er = R.runRef(budget);
        try t.expectEqual(er, et);
        try t.expectEqual(R.cpu.icount, T.cpu.icount);
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&T.regs), std.mem.asBytes(&R.regs)));
    }
    // Open regions (room for members, the default growth threshold): the
    // exits are counted towards growth in compiled code and still chained,
    // apart from the few that grow a region.
    // (T again: the machines of one test instance share its slots.)
    if (jc.enabled and T.cpu.priv.jit.chain) {
        T.cpu.resetCache();
        T.cpu.flushAll();
        T.regs.pc = 0x10000;
        T.cpu.priv.jit.region_max = jc.max_members;
        T.cpu.priv.jit.grow_threshold = 1000;
        try t.expectEqual(@as(u32, mach.EV_BUDGET), T.run(20000));
        const e0 = T.cpu.priv.jit.entries;
        try t.expectEqual(@as(u32, mach.EV_BUDGET), T.run(20000));
        try t.expect(T.cpu.priv.jit.entries - e0 < 40);
        T.cpu.priv.jit.region_max = 1;
        T.cpu.priv.jit.grow_threshold = std.math.maxInt(u32);
    }
    // A doorbell rung in C is seen before D runs: at D's start, after A, B
    // and C (2 + 2 + 3 instructions), as the interpreter sees it at C's end.
    const bell: *volatile u32 = @ptrCast(@alignCast(T.at(0x40000).ptr));
    bell.* = 0;
    T.cpu.irq_pending = bell;
    T.regs.x[5] = 1;
    T.regs.pc = 0x10000;
    T.cpu.icount = 0;
    try t.expectEqual(@as(u32, mach.EV_INTERRUPT), T.run(100000));
    try t.expectEqual(@as(u64, 0x13000), T.regs.pc);
    try t.expectEqual(@as(u64, 7), T.cpu.icount);
    bell.* = 0;
    T.cpu.irq_pending = null;
}

test "a64 jit: a million nested guest calls between modules keep the host stack flat" {
    // A (0x10000): subs x0, x0, #1; b.eq D; bl B. B (0x20000): bl A. D:
    // svc. Two million calls that never return, each into another module:
    // each tail-calls the next module or returns to `enter` or `run`.
    // No wasm frame stays behind.
    var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| {
        m.code(0x10000, &.{ 0xf100_0400, 0x5400_0040, 0x9400_0000 | @as(u32, (0x20000 - 0x10008) >> 2), svc }); // b.eq +8
        m.code(0x20000, &.{0x9400_0000 | (@as(u32, @truncate((0x10000 -% @as(u64, 0x20000)) >> 2)) & 0x3ff_ffff)});
        m.regs.x[0] = 1_000_000;
        m.regs.pc = 0x10000;
        if (jc.enabled) {
            m.cpu.priv.jit.region_max = 1;
            m.cpu.priv.jit.grow_threshold = std.math.maxInt(u32);
        }
    }
    const et = ms[0].run(1 << 40);
    const er = ms[1].runRef(1 << 40);
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), er);
    try t.expectEqual(er, et);
    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
    if (jc.enabled and ms[0].cpu.priv.jit.chain) try t.expect(ms[0].cpu.priv.jit.entries < 100);
}

test "a64 jit: code a module stores into the next module's page runs at once (chaining)" {
    // A (0x10000): str w5, [x6]; b B. B (0x20000, writable): movz x0, #1;
    // svc. A's store into B's page goes to the interpreter (the write TLB
    // marks code pages) and retires B's generation, so the transfer to B
    // runs the new instruction, compiled or not.
    const movz_x0_2: u32 = 0xd280_0040;
    var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| {
        const pb = m.frame();
        @memcpy(m.bytes(pb)[0..8], std.mem.sliceAsBytes(&[_]u32{ movz_x0_1, svc }));
        m.map(0x20000, pb, 2 | 4 | 8); // R W X
        m.code(0x10000, &.{ 0xb900_00c5, b(0x10004, 0x20000) }); // str w5, [x6]
        m.regs.x[6] = 0x20000;
        if (jc.enabled) {
            m.cpu.priv.jit.region_max = 1;
            m.cpu.priv.jit.grow_threshold = std.math.maxInt(u32);
        }
    }
    for (0..40) |i| {
        for (&ms) |*m| {
            m.regs.x[5] = if (i < 30) movz_x0_1 else if (i % 2 == 0) movz_x0_2 else movz_x0_7;
            m.regs.x[0] = 0;
            m.regs.pc = 0x10000;
            m.cpu.icount = 0;
        }
        const et = ms[0].run(1000);
        const er = ms[1].runRef(1000);
        try t.expectEqual(er, et);
        try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        try t.expectEqual(@as(u64, if (i < 30) 1 else if (i % 2 == 0) 2 else 7), ms[0].regs.x[0]);
    }
}

test "a64 jit: LD2-4/ST2-4 24-byte, register wrap past V31, post-index and .1D illegal" {
    // LD3 {v30.8b, v31.8b, v0.8b}, [x0], #24 (24 bytes, wraps past V31, zeroes high halves)
    // ST3 {v30.8b, v31.8b, v0.8b}, [x1], x2
    // LD4 {v30.4s, v31.4s, v0.4s, v1.4s}, [x3], #64 (64 bytes, wraps past V31)
    // ST4 {v30.4s, v31.4s, v0.4s, v1.4s}, [x4]
    const ld3_wrap_post: u32 = 0x0cdf_401e; // Q=0 L=1 post=1 Rm=31 opcode=0100 size=00 Rn=0 Rt=30
    const st3_wrap_reg: u32 = 0x0c82_403e; // Q=0 L=0 post=1 Rm=2  opcode=0100 size=00 Rn=1 Rt=30
    const ld4_wrap_post: u32 = 0x4cdf_087e; // Q=1 L=1 post=1 Rm=31 opcode=0000 size=10 Rn=3 Rt=30
    const st4_wrap: u32 = 0x4c00_089e; // Q=1 L=0 post=0 Rm=0  opcode=0000 size=10 Rn=4 Rt=30
    {
        var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        var pas: [2]u64 = undefined;
        for (&ms, 0..) |*m, mi| {
            const pa = m.frame();
            pas[mi] = pa;
            m.map(0x40000, pa, 2 | 4); // R W
            m.code(0x10000, &.{ ld3_wrap_post, st3_wrap_reg, ld4_wrap_post, st4_wrap, svc });
            const page = m.bytes(pa);
            for (0..128) |i| page[i] = @truncate(i * 3 + 7);
            m.regs.x[0] = 0x40000;
            m.regs.x[1] = 0x40100;
            m.regs.x[2] = 24;
            m.regs.x[3] = 0x40020;
            m.regs.x[4] = 0x40200;
            m.regs.v[30] = ~@as(u128, 0);
            m.regs.v[31] = ~@as(u128, 0);
            m.regs.v[0] = ~@as(u128, 0);
            m.regs.v[1] = ~@as(u128, 0);
            // A warm data TLB, so that the ops run compiled: from a cold
            // one the first hands back and the rest run in the tier.
            m.cpu.probe(0x40000, .read) catch unreachable;
            m.cpu.probe(0x40000, .write) catch unreachable;
        }
        try t.expectEqual(ms[1].runRef(100), ms[0].run(100));
        try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        try t.expect(std.mem.eql(u8, ms[0].bytes(pas[0]), ms[1].bytes(pas[1])));
    }

    // LD2 {v0.1d, v1.1d}, [x0] (Q=0, size=3) is illegal and must raise EV_ILLEGAL.
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x40000, 1);
    m.regs.x[0] = 0x40000;
    m.code(0x10000, &.{ 0x0c40_8c00, svc });
    try t.expectEqual(@as(u32, mach.EV_ILLEGAL), m.run(100));
}

/// SVC #imm16.
fn svcImm(imm: u16) u32 {
    return 0xd400_0001 | (@as(u32, imm) << 5);
}

/// Two machines, kw_run (`ms[0]`) and the reference loop, on the same code:
/// `p0` at 0x10000, `p1` at 0x20000 (the rest of both pages `fill`).
const TrapPair = struct {
    ms: [2]Machine,

    fn init(p0: []const u32, p1: []const u32, fill: u32) !TrapPair {
        var p: TrapPair = .{ .ms = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) } };
        for (&p.ms) |*m| {
            for ([_]u64{ 0x10000, 0x20000 }, [_][]const u32{ p0, p1 }) |va, w| {
                const pa = m.frame();
                const words: []align(1) u32 = std.mem.bytesAsSlice(u32, m.bytes(pa));
                @memset(words, fill);
                @memcpy(words[0..w.len], w);
                m.map(va, pa, 2 | 8); // R X
            }
            m.regs.pc = 0x10000;
            // Regions grow along the first exit towards another block.
            if (jc.enabled) m.cpu.priv.jit.grow_threshold = 1;
            // What the trap path must overwrite (the reference sets it).
            m.cpu.priv.hart.trap = .interrupt;
        }
        return p;
    }
    fn deinit(p: *TrapPair) void {
        for (&p.ms) |*m| m.deinit();
    }
    /// Both run on from where they stopped; event, icount, every register
    /// (pc too), the event's fields and Hart.trap/trap_val must match.
    fn go(p: *TrapPair) !u32 {
        const T = &p.ms[0];
        const Rf = &p.ms[1];
        const et = T.run(1000);
        const er = Rf.runRef(1000);
        var bad = et != er or T.cpu.icount != Rf.cpu.icount or !std.mem.eql(u8, std.mem.asBytes(&T.regs), std.mem.asBytes(&Rf.regs));
        if (!std.mem.eql(u8, std.mem.asBytes(&T.cpu.ev), std.mem.asBytes(&Rf.cpu.ev))) bad = true;
        if (T.cpu.priv.hart.trap != Rf.cpu.priv.hart.trap or T.cpu.priv.hart.trap_val != Rf.cpu.priv.hart.trap_val) bad = true;
        if (bad) {
            std.debug.print("kw_run event {d} icount {d} pc 0x{x} ev {any} trap {any}, reference {d} icount {d} pc 0x{x} ev {any} trap {any}\n", .{
                et, T.cpu.icount, T.regs.pc, T.cpu.ev, T.cpu.priv.hart.trap, er, Rf.cpu.icount, Rf.regs.pc, Rf.cpu.ev, Rf.cpu.priv.hart.trap,
            });
            return error.TestUnexpectedResult;
        }
        return et;
    }
};

test "a64 jit: SVC in compiled code leaves with the reference's state, without a call or a hand-back" {
    const cmp_x0_x1: u32 = 0xeb01_001f; // subs xzr, x0, x1: lazy NZCV at the exit
    const frecpe_d1_d2: u32 = 0x5ee1_d841; // a call of the interpreter: stale locals
    const movi_v3: u32 = 0x6f07_e7e3; // movi v3.2d, #0xff..ff
    const add_x0_1: u32 = 0x9100_0400; // add x0, x0, #1
    const cbz_x9_8: u32 = 0xb400_0049; // cbz x9, . + 8
    for ([_]u16{ 0, 1, 0x1234, 0xffff }) |imm| {
        const s = svcImm(imm);
        const Shape = struct { p0: []const u32, p1: []const u32 = &.{}, rounds: u32 = 3, x9: bool = false };
        const shapes = [_]Shape{
            // the last instruction of a block, after lazy flags, a call and a V write
            .{ .p0 = &.{ movz_x0_1, movz_x1_5, cmp_x0_x1, frecpe_d1_d2, movi_v3, s } },
            .{ .p0 = &.{ movz_x0_7, frecpe_d1_d2, s } },
            .{ .p0 = &.{ movz_x0_1, movz_x1_5, cmp_x0_x1, s } },
            // first in a block (the entry is the SVC)
            .{ .p0 = &.{s} },
            // a branch target in the same page: the side exit's target joins
            // the region, so the SVC is first in a region member
            .{ .p0 = &.{ cbz_x9_8, movz_x2_3, s }, .rounds = 6, .x9 = true },
            // first in a block on another page (region across pages, chaining)
            .{ .p0 = &.{ movz_x0_1, b(0x10004, 0x20000) }, .p1 = &.{s} },
            // in a loop, entered again after each syscall: L: add; svc; b L
            .{ .p0 = &.{ add_x0_1, s, b(0x10008, 0x10000) }, .rounds = 40 },
        };
        for (shapes) |sh| {
            var p = try TrapPair.init(sh.p0, sh.p1, svc);
            defer p.deinit();
            for (0..sh.rounds) |r| {
                if (sh.x9) for (&p.ms) |*m| {
                    m.regs.x[9] = r & 1;
                };
                try t.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go());
            }
            if (jc.enabled) {
                const st = jitStats(&p.ms[0]);
                try t.expect(st.entries >= 1);
                // A call of the interpreter for the SVC returned "not
                // executed" and handed it back; none is left.
                try t.expectEqual(@as(u64, 0), st.handbacks);
            }
        }
    }
}

test "a64 jit: BRK, HVC, UDF and unallocated words in compiled code are handed back" {
    const words = [_]u32{
        0xd420_7d00, // brk #0x3e8
        0xd43f_ffe0, // brk #0xffff
        0xd400_0002, // hvc #0
        0xd400_0003, // smc #0
        0xd440_0000, // hlt #0
        0xd4a0_0001, // dcps1
        0xd4e0_0000, // reserved in exception generation
        0xd420_0001, // SVC's LL with BRK's opc: unallocated
        0xd400_0005, // SVC's LL with op2 = 1: unallocated
        0xd440_0001, // SVC's LL with HLT's opc: unallocated

        0x0000_0000, // udf #0
        0x0400_1234, // unallocated (SME space)
        0x2500_0000, // SVE
    };
    for (words) |w| {
        for ([_][]const u32{ &.{ movz_x0_1, movz_x1_5, w }, &.{w} }) |p0| {
            var p = try TrapPair.init(p0, &.{}, svc);
            defer p.deinit();
            const ev = try p.go();
            try t.expect(ev == mach.EV_BREAKPOINT or ev == mach.EV_ILLEGAL);
            if (jc.enabled) {
                const st = jitStats(&p.ms[0]);
                try t.expect(st.entries >= 1);
                try t.expect(st.handbacks >= 1);
            }
        }
    }
}

test "a64 jit: vector loads across a page end run on in compiled code, a fault still hands back" {
    const words = [_]u32{
        0x3dc0_00a0, // ldr q0, [x5]
        0xad40_08c1, // ldp q1, q2, [x6]
        0xfd40_00e3, // ldr d3, [x7]
        0x4c40_a0a4, // ld1 {v4.16b, v5.16b}, [x5]
        0x7d40_0128, // ldr h8, [x9]
        svc,
    };
    // Both pages mapped: every load straddles, none is handed back.
    // Second page unmapped: the first load faults as in the reference.
    for ([_]usize{ 2, 1 }) |pages| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            m.mapData(0x40000, pages);
            for (0..pages * 4096) |i| m.at(0x40000 + i)[0] = @truncate(i *% 7 +% 3);
            m.regs.x[5] = 0x40ff8;
            m.regs.x[6] = 0x40ff0;
            m.regs.x[7] = 0x40ffc;
            m.regs.x[9] = 0x40fff;
            m.code(0x10000, &words);
        }
        for (0..3) |_| {
            for (&ms) |*m| m.regs.pc = 0x10000;
            const et = ms[0].run(100);
            const er = ms[1].runRef(100);
            try t.expectEqual(er, et);
            try t.expectEqual(if (pages == 2) @as(u32, mach.EV_SYSCALL) else et, et);
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
            try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
        }
        if (jc.enabled) {
            const st = jitStats(&ms[0]);
            try t.expect(st.entries >= 1);
            if (pages == 2) try t.expectEqual(@as(u64, 0), st.handbacks) else try t.expect(st.handbacks >= 1);
        }
    }
}

test "a64 jit: vector loads that miss the data TLB in their page fill it and run on, a fault still hands back" {
    // Each load on a page of its own, so that each misses the flushed TLB.
    const words = [_]u32{
        0x3dc0_00a0, // ldr q0, [x5]
        0xad40_08c1, // ldp q1, q2, [x6]
        0xfd40_00e3, // ldr d3, [x7]
        0x4c40_a164, // ld1 {v4.16b, v5.16b}, [x11]
        0x7d40_0128, // ldr h8, [x9]
        0x3d40_0149, // ldr b9, [x10]
        0x4d40_c186, // ld1r {v6.16b}, [x12]
        svc,
    };
    const addrs = [_]u64{ 0x40100, 0x41200, 0x42308, 0x43100, 0x44402, 0x45fff, 0x46010 };
    // Every page mapped: no hand-back, and each page is in the read TLB
    // afterwards. The fourth page (LD1's) unmapped: the first three loads
    // run on, LD1 faults as in the reference.
    for ([_]bool{ true, false }) |all_mapped| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            m.mapData(0x40000, 3);
            if (all_mapped) m.mapData(0x43000, 1);
            m.mapData(0x44000, 3);
            for (0..7 * 4096) |i| {
                if (all_mapped or i / 4096 != 3) m.at(0x40000 + i)[0] = @truncate(i *% 7 +% 3);
            }
            for ([_]u5{ 5, 6, 7, 11, 9, 10, 12 }, addrs) |r, a| m.regs.x[r] = a;
            m.code(0x10000, &words);
        }
        for (0..3) |_| {
            for (&ms) |*m| {
                m.regs.pc = 0x10000;
                m.cpu.flushAll();
            }
            const et = ms[0].run(100);
            const er = ms[1].runRef(100);
            try t.expectEqual(er, et);
            try t.expectEqual(@as(u32, if (all_mapped) mach.EV_SYSCALL else mach.EV_FAULT), et);
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].cpu.ev), std.mem.asBytes(&ms[1].cpu.ev)));
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
            try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
            if (all_mapped) for (addrs) |a| try t.expect(ms[0].cpu.readFast(a, 1) != null);
        }
        if (jc.enabled and jc.table_ok) {
            const st = jitStats(&ms[0]);
            try t.expect(st.entries >= 1);
            if (all_mapped) try t.expectEqual(@as(u64, 0), st.handbacks) else try t.expect(st.handbacks >= 1);
        }
    }
}

test "a64 jit: vector loads with writeback that fill the data TLB or fault in compiled code match the reference" {
    // Every addressing form that writes its base back, each load on a page
    // of its own (a flushed TLB misses each). In turn each page is unmapped
    // or execute-only: the loads before it fill and run on, the one on it
    // faults with the reference's event, registers (no writeback) and count.
    const words = [_]u32{
        0x3cc1_04a0, // ldr q0, [x5], #16
        0x3cc1_0cc1, // ldr q1, [x6, #16]!
        0xacc1_0ce2, // ldp q2, q3, [x7], #32
        0x4cdf_7164, // ld1 {v4.16b}, [x11], #16
        0x4ddf_c186, // ld1r {v6.16b}, [x12], #1
        0xfc6d_7928, // ldr d8, [x9, x13, lsl #3]
        0x4ccf_a9ca, // ld1 {v10.4s, v11.4s}, [x14], x15
        0x6dff_360c, // ldp d12, d13, [x16, #-16]!
        0x3ced_da2e, // ldr q14, [x17, w13, sxtw #4]
        svc,
    };
    const regs = [_]struct { r: u5, v: u64 }{
        .{ .r = 5, .v = 0x40100 },  .{ .r = 6, .v = 0x411f0 },  .{ .r = 7, .v = 0x42300 },
        .{ .r = 11, .v = 0x43100 }, .{ .r = 12, .v = 0x44fff }, .{ .r = 9, .v = 0x45000 },
        .{ .r = 13, .v = 2 },       .{ .r = 14, .v = 0x46100 }, .{ .r = 15, .v = 0x40 },
        .{ .r = 16, .v = 0x47210 }, .{ .r = 17, .v = 0x48100 },
    };
    const pages = 9;
    // bad == pages: every page readable.
    for (0..pages + 1) |bad| {
        for ([_]bool{ false, true }) |exec_only| {
            if (bad == pages and exec_only) continue;
            var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
            defer for (&ms) |*m| m.deinit();
            for (&ms) |*m| {
                m.mapData(0x40000, pages);
                for (0..pages * 4096) |i| m.at(0x40000 + i)[0] = @truncate(i *% 13 +% 5);
                if (bad < pages) {
                    const va = 0x40000 + bad * 4096;
                    if (exec_only) m.map(va, m.paOf(va), 8) else m.unmap(va); // 8: X
                }
                m.code(0x10000, &words);
            }
            for (0..3) |_| {
                for (&ms) |*m| {
                    m.regs.pc = 0x10000;
                    for (regs) |x| m.regs.x[x.r] = x.v;
                    m.cpu.flushAll();
                }
                const et = ms[0].run(100);
                const er = ms[1].runRef(100);
                try t.expectEqual(er, et);
                try t.expectEqual(@as(u32, if (bad == pages) mach.EV_SYSCALL else mach.EV_FAULT), et);
                try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].cpu.ev), std.mem.asBytes(&ms[1].cpu.ev)));
                try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
                try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
            }
            if (jc.enabled and jc.table_ok) {
                const st = jitStats(&ms[0]);
                try t.expect(st.entries >= 1);
                if (bad == pages) try t.expectEqual(@as(u64, 0), st.handbacks) else try t.expect(st.handbacks >= 1);
            }
        }
    }
}

test "a64 jit: every single-structure LD1-LD4, ST1-ST4 and LD1R-LD4R matches the reference in a page, across a page end and on a fault" {
    // Per form one program of its three addressing modes (none, post-index
    // by immediate and by register), V30 up (the lists wrap to V0). Each
    // run moves one of the three to a page end or a page that faults.
    const vec = @import("vec.zig");
    var forms: [272]u32 = undefined;
    var nf: usize = 0;
    for (0..2) |q| for (0..4) |s1| {
        const selem: u32 = @intCast((q << 30) | ((s1 & 1) << 21) | ((s1 >> 1) << 13));
        for (0..2) |l| {
            const w: u32 = 0x0d00_0000 | selem | @as(u32, @intCast(l << 22));
            for (0..8) |i| { // B lanes: S, size
                forms[nf] = w | @as(u32, @intCast(i << 10));
                nf += 1;
            }
            for (0..4) |i| { // H: S, size<1>
                forms[nf] = w | 0x4000 | @as(u32, @intCast(i << 11));
                nf += 1;
            }
            for (0..2) |i| { // S: S
                forms[nf] = w | 0x8000 | @as(u32, @intCast(i << 12));
                nf += 1;
            }
            forms[nf] = w | 0x8400; // D
            nf += 1;
        }
        for (0..4) |size| { // replicate
            forms[nf] = 0x0d40_c000 | selem | @as(u32, @intCast(size << 10));
            nf += 1;
        }
    };
    try t.expectEqual(forms.len, nf);

    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| {
        m.mapData(0x40000, 2); // 0x42000: not mapped
        m.mapData(0x43000, 2);
        m.map(0x44000, m.paOf(0x44000), 2); // read only; 0x45000: not mapped
        m.mapData(0x46000, 1);
        m.code(0x10000, &.{svc});
    }
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    for (forms) |form| {
        const load = form & (1 << 22) != 0;
        const selem = (((form >> 13) & 1) << 1 | ((form >> 21) & 1)) + 1;
        const esz = @as(u64, 1) << @intCast(switch ((form >> 14) & 3) {
            0 => @as(u32, 0),
            1 => 1,
            2 => 2 + ((form >> 10) & 1),
            else => (form >> 10) & 3,
        });
        const total = esz * selem;
        const words = [_]u32{
            form | (5 << 5) | 30, // [x5]
            form | (1 << 23) | (31 << 16) | (6 << 5) | 30, // [x6], #total
            form | (1 << 23) | (8 << 16) | (31 << 5) | 30, // [sp], x8
            svc,
        };
        if (jc.enabled and jc.simd_ok) for (words[0..3]) |w| try t.expect(vec.decode(w) != null);
        for (&ms) |*m| {
            @memcpy(m.at(0x10000)[0 .. 4 * words.len], std.mem.sliceAsBytes(&words));
            m.cpu.resetCache();
            m.cpu.flushAll();
            try m.cpu.probe(0x40000, .read);
            try m.cpu.probe(0x40000, .write);
        }
        // The page end crossed (or the page hit): both pages mapped, the
        // second one not mapped, read only, the first one not mapped.
        for ([_]u64{ 0x41000, 0x42000, 0x44000, 0x46000 }) |end| {
            // In the first element, between two, in the last one, before it.
            for ([_]u64{ 1, esz, total - @min(total - 1, 1), total }) |before| {
                for (0..3) |odd| {
                    var regs: c.Regs = .{};
                    for (&regs.v) |*v| v.* = (@as(u128, r.int(u64)) << 64) | r.int(u64);
                    regs.x[8] = r.int(u64);
                    regs.x[5] = if (odd == 0) end - before else 0x40101;
                    regs.x[6] = if (odd == 1) end - before else 0x40203;
                    regs.sp = if (odd == 2) end - before else 0x40308;
                    regs.pc = 0x10000;
                    for (&ms) |*m| m.regs = regs;
                    const Counts = struct { entries: u64 = 0, handbacks: u64 = 0 };
                    var was: Counts = .{};
                    if (jc.enabled) was = .{ .entries = jitStats(&ms[0]).entries, .handbacks = jitStats(&ms[0]).handbacks };
                    const et = ms[0].run(100);
                    const er = ms[1].runRef(100);
                    errdefer std.debug.print("form {x:0>8}, op {d} at 0x{x} - {d}\n", .{ form, odd, end, before });
                    try t.expectEqual(er, et);
                    if (et == mach.EV_FAULT) try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].cpu.ev), std.mem.asBytes(&ms[1].cpu.ev)));
                    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
                    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
                    try t.expect(std.mem.eql(u8, ms[0].mem[0..@intCast(ms[0].next)], ms[1].mem[0..@intCast(ms[1].next)]));
                    if (before < total or end == 0x46000) {
                        // The interpreter's outcome is the one meant.
                        const faults = end == 0x42000 or end == 0x46000 or (end == 0x44000 and !load);
                        try t.expectEqual(@as(u32, if (faults) mach.EV_FAULT else mach.EV_SYSCALL), er);
                    }
                    if (jc.enabled and jc.simd_ok and jc.table_ok) {
                        const st = jitStats(&ms[0]);
                        try t.expect(st.entries > was.entries);
                        // Loads run on across a page end; stores and faults
                        // are handed back.
                        const back = st.handbacks > was.handbacks;
                        if (er == mach.EV_FAULT or (!load and before < total)) try t.expect(back) else if (load) try t.expect(!back);
                    }
                }
            }
        }
    }
}

test "a64 jit: a vector load's TLB fill that evicts a hoisted base's entry leaves the loop exact" {
    // ldr x1, [x20] has a loop-invariant base, checked once before the loop
    // (l_hoist); ldr q0, [x21] moves a page per pass, and its middle page
    // takes the read-TLB entry of x20's page (dtlb_n pages apart), filled
    // by jitLoadSplit while the loop runs on. The loop then still reads
    // x20's page through the hoisted host address, which stays the page's.
    const alias: u64 = kwemu.dtlb_n * 4096;
    const words = [_]u32{
        0xf940_0281, // ldr x1, [x20]
        0x8b01_0042, // add x2, x2, x1
        0x3dc0_02a0, // ldr q0, [x21]
        0x9140_06b5, // add x21, x21, #1, lsl #12
        0xf900_02c2, // str x2, [x22]
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ff41, // b.ne 0x10000
        svc,
    };
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| {
        m.mapData(0x40000, 2);
        m.mapData(0x40000 + alias - 4096, 3);
        m.mapData(0x40000 + 2 * alias - 4096, 3);
        m.at(0x40000)[0] = 7;
        for (0..3) |i| {
            m.at(0x40000 + alias - 4096 + i * 4096)[0] = @truncate(i + 1);
            m.at(0x40000 + 2 * alias - 4096 + i * 4096)[0] = @truncate(i + 9);
        }
        m.code(0x10000, &words);
    }
    for (0..6) |round| {
        for (&ms) |*m| {
            m.regs.pc = 0x10000;
            m.regs.x[0] = 3;
            m.regs.x[20] = 0x40000;
            m.regs.x[21] = (if (round & 1 == 0) alias else 2 * alias) + 0x40000 - 4096;
            m.regs.x[22] = 0x41000;
            // Stores into x20's page in between: the next pass must see them.
            m.at(0x40000)[0] +%= 3;
        }
        const et = ms[0].run(10_000);
        const er = ms[1].runRef(10_000);
        try t.expectEqual(er, et);
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), et);
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
        try t.expectEqualSlices(u8, ms[1].at(0x41000)[0..8], ms[0].at(0x41000)[0..8]);
    }
    if (jc.enabled and jc.table_ok) try t.expect(jitStats(&ms[0]).entries >= 1);
}

test "a64 jit: a strided copy loop runs on page windows: misses fill the TLB and retry, no hand-back" {
    const words = [_]u32{
        0xf863_7ac6, // ldr x6, [x22, x3, lsl #3]
        0xf823_7aa6, // str x6, [x21, x3, lsl #3]
        0x9100_0463, // add x3, x3, #1
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ff81, // b.ne the ldr
        svc,
    };
    for ([_]u64{ 100_000, 977, 1001, 4093 }) |budget| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            m.mapData(0x40000, 8);
            for (0..4 * 4096) |i| m.at(0x44000 + i)[0] = @truncate(i *% 13 +% 5);
            m.regs.x[0] = 1500; // about 3 pages of each stream
            m.regs.x[21] = 0x40008;
            m.regs.x[22] = 0x44010;
            m.code(0x10000, &words);
            m.regs.pc = 0x10000;
        }
        const et = ms[0].run(budget);
        const er = ms[1].runRef(budget);
        try t.expectEqual(er, et);
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
        for (0..8) |pg| try t.expect(std.mem.eql(u8, ms[0].at(0x40000 + 4096 * pg)[0..4096], ms[1].at(0x40000 + 4096 * pg)[0..4096]));
        if (jc.enabled and jc.simd_ok and jc.table_ok) try t.expectEqual(@as(u64, 0), jitStats(&ms[0]).handbacks);
    }
}

test "a64 jit: page windows of two streams in one data-TLB set: no endless fill retries, exact results" {
    const words = [_]u32{
        0xf863_7ac6, // ldr x6, [x22, x3, lsl #3]
        0xf863_7ae7, // ldr x7, [x23, x3, lsl #3]
        0x8b06_0129, // add x9, x9, x6
        0xca07_0129, // eor x9, x9, x7
        0x9100_0463, // add x3, x3, #1
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ff41, // b.ne the first ldr
        svc,
    };
    // The data TLB is direct-mapped by page: streams dtlb_n pages apart
    // evict each other's entry at every probe.
    const apart: u64 = kwemu.dtlb_n * 4096;
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| {
        m.mapData(0x40000, 2);
        m.mapData(0x40000 + apart, 2);
        for (0..2 * 4096) |i| {
            m.at(0x40000 + i)[0] = @truncate(i *% 7 +% 1);
            m.at(0x40000 + apart + i)[0] = @truncate(i *% 11 +% 3);
        }
        m.regs.x[0] = 900;
        m.regs.x[22] = 0x40000;
        m.regs.x[23] = 0x40000 + apart;
        m.code(0x10000, &words);
        m.regs.pc = 0x10000;
    }
    try t.expectEqual(ms[1].runRef(100_000), ms[0].run(100_000));
    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
    // Every pass's second miss of the first group is such a conflict: the
    // loop keeps no windows (jc.iv_miss_limit).
    if (jc.enabled and jc.simd_ok and jc.table_ok) {
        const st = jitStats(&ms[0]);
        try t.expect(st.compiles >= 1);
        try t.expect(jc.ivFields(st, 0x10000) & jc.iv_no != 0);
    }
}

test "a64 jit: page windows stay on for a store stream into pages that fault in on first touch" {
    const words = [_]u32{
        0xf823_7aa3, // str x3, [x21, x3, lsl #3]
        0x9100_0463, // add x3, x3, #1
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ffa1, // b.ne the str
        svc,
    };
    // More pages than jc.iv_miss_limit: each fault is the pass's own, not
    // the windows' (it hands back with per-access checks too). With
    // windows a page hands back once (its fault); with a per-access check
    // twice (its fault, then the miss after the page was mapped).
    const pages = 24;
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    var events: [2]u32 = undefined;
    for (&ms, 0..) |*m, i| {
        m.regs.x[0] = pages * 512;
        m.regs.x[21] = 0x40000;
        m.code(0x10000, &words);
        var faults: usize = 0;
        while (true) {
            const ev = if (i == 0) m.run(1_000_000) else m.runRef(1_000_000);
            if (ev != mach.EV_FAULT) {
                events[i] = ev;
                break;
            }
            faults += 1;
            try t.expect(faults <= pages);
            m.mapData(m.cpu.priv.fault_addr & ~@as(u64, 4095), 1);
        }
    }
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), events[1]);
    try t.expectEqual(events[1], events[0]);
    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
    for (0..pages) |pg| try t.expect(std.mem.eql(u8, ms[0].at(0x40000 + 4096 * pg)[0..4096], ms[1].at(0x40000 + 4096 * pg)[0..4096]));
    if (jc.enabled and jc.simd_ok) {
        const st = jitStats(&ms[0]);
        try t.expect(st.compiles >= 1);
        try t.expectEqual(@as(u64, 0), jc.ivFields(st, 0x10000) & jc.iv_no);
        if (jc.table_ok) try t.expect(st.handbacks <= pages + 2);
    }
}

test "a64 jit: page windows probe no access behind a side exit (an array that ends before an unmapped page)" {
    const words = [_]u32{
        0xf823_7aa3, // loop: str x3, [x21, x3, lsl #3]
        0xeb00_007f, // cmp x3, x0
        0x5400_00a2, // b.hs exit
        0xf863_7ac6, // ldr x6, [x22, x3, lsl #3]: x22 + 8 * x0 is unmapped
        0x8b06_0129, // add x9, x9, x6
        0x9100_0463, // add x3, x3, #1
        0x17ff_fffa, // b loop
        0xf100_054a, // exit: subs x10, x10, #1
        0xd280_0003, // movz x3, #0
        0x9140_0ab5, // add x21, x21, #2, lsl #12
        0x54ff_fec1, // b.ne loop
        svc,
    };
    // More rounds than jc.iv_miss_limit, each ending at the page end. The
    // stores go to 2 pages not touched before in every round: with windows
    // their misses fill and retry, with per-access checks they would hand
    // back; a window of the load would hand back at every round's last
    // pass (its probe faults).
    const rounds = 40;
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| {
        m.mapData(0x40000, 2);
        m.mapData(0x100000, 2 * rounds + 1);
        for (0..2 * 4096) |i| m.at(0x40000 + i)[0] = @truncate(i *% 5 +% 1);
        m.regs.x[0] = 1024;
        m.regs.x[10] = rounds;
        m.regs.x[21] = 0x100000;
        m.regs.x[22] = 0x40000;
        m.code(0x10000, &words);
    }
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[1].runRef(1_000_000));
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[0].run(1_000_000));
    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
    for (0..2 * rounds + 1) |pg| try t.expect(std.mem.eql(u8, ms[0].at(0x100000 + 4096 * pg)[0..4096], ms[1].at(0x100000 + 4096 * pg)[0..4096]));
    if (jc.enabled and jc.simd_ok) {
        const st = jitStats(&ms[0]);
        try t.expect(st.compiles >= 1);
        if (jc.table_ok) try t.expect(st.handbacks < jc.iv_miss_limit);
        try t.expectEqual(@as(u64, 0), jc.ivFields(st, 0x10000) & jc.iv_no);
    }
}

test "a64 jit: a page window's store stream into decoded code is left to the interpreter, which sees the new code run" {
    // The function at 0x11000 (16 x movz x7, #1; ret) runs, so its page
    // holds decoded code; the loop then overwrites it with movz x7, #2 by a
    // strided store (a page window), and the function runs again.
    const words = [_]u32{
        0x9400_0400, // bl 0x11000
        0xb823_7aa5, // loop: str w5, [x21, x3, lsl #2]
        0x9100_0463, // add x3, x3, #1
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ffa1, // b.ne loop
        0x9400_03fb, // bl 0x11000
        svc,
    };
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| {
        m.code(0x10000, &words);
        m.map(0x11000, m.frame(), 2 | 4 | 8); // R, W, X
        const f = m.at(0x11000);
        for (0..16) |i| std.mem.writeInt(u32, f[4 * i ..][0..4], 0xd280_0027, .little); // movz x7, #1
        std.mem.writeInt(u32, f[64..68], 0xd65f_03c0, .little); // ret
        m.regs.x[0] = 16;
        m.regs.x[3] = 0;
        m.regs.x[5] = 0xd280_0047; // movz x7, #2
        m.regs.x[21] = 0x11000;
    }
    const et = ms[0].run(100_000);
    const er = ms[1].runRef(100_000);
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), er);
    try t.expectEqual(er, et);
    try t.expectEqual(@as(u64, 2), ms[1].regs.x[7]);
    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
}

test "a64 jit: a vector load stream that straddles page ends drops its page windows and runs on through jitLoadSplit" {
    // ldr q0, [x20], #34 (Q8_0-like rows): about every other page end a
    // load straddles, which a window hands back (Cpu.jitWindowFill) while
    // the per-access check runs on; after jc.iv_miss_limit of them the loop
    // is compiled again without windows.
    const words = [_]u32{
        0x3cc2_2680, // ldr q0, [x20], #34
        0x4e20_8421, // add v1.16b, v1.16b, v0.16b
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ffa1, // b.ne the ldr
        svc,
    };
    const pages = 96;
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| {
        m.mapData(0x40000, pages);
        for (0..pages * 4096) |i| m.at(0x40000 + i)[0] = @truncate(i *% 5 +% 1);
        m.code(0x10000, &words);
        m.regs.x[0] = (pages * 4096 - 16) / 34;
        m.regs.x[20] = 0x40000;
    }
    const et = ms[0].run(1_000_000);
    const er = ms[1].runRef(1_000_000);
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), er);
    try t.expectEqual(er, et);
    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
    if (jc.enabled and jc.simd_ok and jc.table_ok) {
        const st = jitStats(&ms[0]);
        try t.expect(jc.ivFields(st, 0x10000) & jc.iv_no != 0);
        try t.expect(st.handbacks <= jc.iv_miss_limit + 2);
    }
}

test "a64 jit: checkedEntry stop must not inherit previous member's pending AES state" {
    if (!jc.enabled or !jc.simd_ok) return error.SkipZigTest;

    var m = try Machine.init(t.allocator);
    defer m.deinit();
    const saved_table = jc.table_ok;
    jc.table_ok = false;
    defer jc.table_ok = saved_table;
    m.cpu.priv.jit.caps &= ~(jc.cap_table | jc.cap_v2 | jc.cap_chain);
    m.cpu.priv.jit.chain = false;

    const aese_v0_v1: u32 = 0x4e28_4820; // aese v0.16b, v1.16b
    const msr_fpsr_x0: u32 = 0xd51b_4420; // generic, unsupported without cap_table
    const add_x0_1: u32 = 0x9100_0400; // add x0, x0, #1
    const add_x1_1: u32 = 0x9100_0421; // add x1, x1, #1
    m.code(0x10000, &.{ aese_v0_v1, msr_fpsr_x0, b(0x10008, 0x20000) });
    m.code(0x20000, &.{ add_x0_1, b(0x20004, 0x30000) });
    m.code(0x30000, &.{ add_x1_1, b(0x30004, 0x20000) });

    // Pre-decode targets so 0x10000 compiles all three blocks into one region:
    // member 0 ends in a hand-back right after AESE (leaving vec.pend = 0),
    // immediately followed by member 1's checkedEntry.
    _ = try m.cpu.lookupIn(tier.Blocks, 0x20000);
    _ = try m.cpu.lookupIn(tier.Blocks, 0x30000);
    m.regs.pc = 0x10000;
    try t.expectEqual(@as(u32, mach.EV_BUDGET), m.run(3));
    const st = jitStats(&m);
    try t.expectEqual(@as(u64, 1), st.compiles);
    try t.expectEqual(@as(u64, 3), st.members_total);

    // Enter member 2 with exact budget 2: it retires its 2 ops and transfers
    // to member 1's checkedEntry, which stops on jl == 0. Member 0 never ran
    // in this call, so V0 must be untouched.
    const sentinel: u128 = 0x11223344_55667788_99aabbcc_ddeeff00;
    m.regs.pc = 0x30000;
    m.regs.v[0] = sentinel;
    try t.expectEqual(@as(u32, mach.EV_BUDGET), m.run(2));
    try t.expectEqual(@as(u64, 0x20000), m.regs.pc);
    try t.expectEqual(sentinel, m.regs.v[0]);
}

test "a64 jit: scalar FP loads zero upper lanes and FMADD ignores upper lanes" {
    const ldr_s0_x0: u32 = 0xbd40_0000;
    const ldr_d0_x0: u32 = 0xfd40_0000;
    for ([_]u32{ ldr_s0_x0, ldr_d0_x0 }) |word| {
        var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            m.mapData(0x40000, 1);
            @memcpy(m.at(0x40000)[0..8], &std.mem.toBytes(@as(f64, -3.25)));
            m.code(0x10000, &.{ word, svc });
            m.regs.x[0] = 0x40000;
            m.regs.v[0] = ~@as(u128, 0);
            m.cpu.probe(0x40000, .read) catch unreachable;
        }
        try t.expectEqual(ms[1].runRef(100), ms[0].run(100));
        try t.expectEqual(ms[1].regs.v[0], ms[0].regs.v[0]);
        if (jc.enabled) try t.expect(jitStats(&ms[0]).compiles >= 1);
    }

    const fmadd_s0: u32 = 0x1f02_0c20;
    const fmsub_s0: u32 = 0x1f02_8c20;
    const fnmadd_s0: u32 = 0x1f22_0c20;
    const fnmsub_s0: u32 = 0x1f22_8c20;
    const fmadd_d0: u32 = 0x1f42_0c20;
    const fmsub_d0: u32 = 0x1f42_8c20;
    const fnmadd_d0: u32 = 0x1f62_0c20;
    const fnmsub_d0: u32 = 0x1f62_8c20;
    const fma_cases = [_]struct { word: u32, dbl: bool }{
        .{ .word = fmadd_s0, .dbl = false },
        .{ .word = fmsub_s0, .dbl = false },
        .{ .word = fnmadd_s0, .dbl = false },
        .{ .word = fnmsub_s0, .dbl = false },
        .{ .word = fmadd_d0, .dbl = true },
        .{ .word = fmsub_d0, .dbl = true },
        .{ .word = fnmadd_d0, .dbl = true },
        .{ .word = fnmsub_d0, .dbl = true },
    };
    for (fma_cases) |case| {
        for ([_]u32{ 0, c.FPSR_IXC }) |fpsr| {
            var m = try Machine.init(t.allocator);
            defer m.deinit();
            m.code(0x10000, &.{ case.word, svc });
            m.regs.fpsr = fpsr;
            if (case.dbl) {
                const sNaN: u128 = 0x7ff0_0000_0000_0001;
                m.regs.v[1] = (sNaN << 64) | @as(u64, @bitCast(@as(f64, 1.5)));
                m.regs.v[2] = (@as(u128, 1) << 64) | @as(u64, @bitCast(@as(f64, -2.25)));
                m.regs.v[3] = (@as(u128, 0xfff8_0000_0000_0001) << 64) | @as(u64, @bitCast(@as(f64, 0.75)));
            } else {
                m.regs.v[1] = (@as(u128, 0x7f80_0001) << 96) | (@as(u128, 1) << 32) | @as(u32, @bitCast(@as(f32, 1.5)));
                m.regs.v[2] = (@as(u128, 0xffc0_0001) << 96) | @as(u32, @bitCast(@as(f32, -2.25)));
                m.regs.v[3] = (@as(u128, 0x7fff_ffff) << 64) | @as(u32, @bitCast(@as(f32, 0.75)));
            }
            const saved = m.regs;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.runRef(100));
            const expected = m.regs;
            m.regs = saved;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
            try t.expectEqual(expected.v[0], m.regs.v[0]);
            try t.expectEqual(expected.fpsr, m.regs.fpsr);
            if (jc.enabled) try t.expect(jitStats(&m).compiles >= 1);
        }
    }
}

test "a64 jit: scalar FP lane stores and double fmaFused zero high lane" {
    {
        const store_prog = [_]u32{
            0x2d01_0400, // stp s0, s1, [x0, #8]
            0xbd00_1001, // str s1, [x0, #16]
            0xfd00_0c02, // str d2, [x0, #24]
            0xbc22_6800, // str s0, [x0, x2]
            0xfc22_7802, // str d2, [x0, x2, lsl #3]
            0xfc01_0423, // str d3, [x1], #16
            0xbc1f_cc21, // str s1, [x1, #-4]!
            0x6d81_0c22, // stp d2, d3, [x1, #16]!
            svc,
        };
        var sms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&sms) |*m| m.deinit();
        for (&sms) |*m| {
            m.mapData(0x20000, 1);
            m.code(0x10000, &store_prog);
            m.regs.x[0] = 0x20000;
            m.regs.x[1] = 0x20040;
            m.regs.x[2] = 4;
            m.regs.v[0] = (@as(u128, 0xaaaa_bbbb_cccc_dddd) << 64) | 0x1111_2222_3f80_0000;
            m.regs.v[1] = (@as(u128, 0x5555_6666_7777_8888) << 64) | 0x3333_4444_4000_0000;
            m.regs.v[2] = (@as(u128, 0xdead_beef_cafe_babe) << 64) | 0x4009_21fb_5444_2d18;
            m.regs.v[3] = (@as(u128, 0x9999_0000_1111_2222) << 64) | 0xc014_0000_0000_0000;
        }
        try t.expectEqual(sms[1].runRef(100), sms[0].run(100));
        try t.expectEqualSlices(u8, sms[1].at(0x20000)[0..0x80], sms[0].at(0x20000)[0..0x80]);
        try t.expectEqualSlices(u8, std.mem.asBytes(&sms[1].regs), std.mem.asBytes(&sms[0].regs));
    }

    const fma_prog = [_]u32{
        0x1f42_0c20, // fmadd  d0, d1, d2, d3
        0x1f42_8c24, // fmsub  d4, d1, d2, d3
        0x1f62_0c25, // fnmadd d5, d1, d2, d3
        0x1f62_8c26, // fnmsub d6, d1, d2, d3
        svc,
    };
    const FmaCase = struct { d1: u64, d2: u64, d3: u64, fpsr: u32, fpcr: u32 };
    const cases = [_]FmaCase{
        .{ .d1 = @bitCast(@as(f64, 1.5)), .d2 = @bitCast(@as(f64, 2.25)), .d3 = @bitCast(@as(f64, -0.5)), .fpsr = c.FPSR_IXC, .fpcr = 0 },
        .{ .d1 = @bitCast(@as(f64, 0.0)), .d2 = @bitCast(@as(f64, 3.5)), .d3 = @bitCast(@as(f64, -0.0)), .fpsr = c.FPSR_IXC, .fpcr = 0 },
        .{ .d1 = @bitCast(@as(f64, 1.0 + 1e-16)), .d2 = @bitCast(@as(f64, 1.0 - 1e-16)), .d3 = @bitCast(@as(f64, 0.25)), .fpsr = 0, .fpcr = c.FPCR_FZ },
        .{ .d1 = 0x7ff8_0000_0000_0001, .d2 = @bitCast(@as(f64, 2.0)), .d3 = @bitCast(@as(f64, 1.0)), .fpsr = c.FPSR_IXC, .fpcr = 0 },
    };
    for (cases) |fc| {
        var fms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&fms) |*m| m.deinit();
        const hi: u128 = @as(u128, 0xfeed_face_caf0_beef) << 64;
        for (&fms) |*m| {
            m.code(0x10000, &fma_prog);
            m.regs.fpsr = fc.fpsr;
            m.regs.fpcr = fc.fpcr;
            m.regs.v[1] = hi | fc.d1;
            m.regs.v[2] = hi | fc.d2;
            m.regs.v[3] = hi | fc.d3;
            for ([_]usize{ 0, 4, 5, 6 }) |r| m.regs.v[r] = hi | 0x3ff0_0000_0000_0000;
        }
        try t.expectEqual(fms[1].runRef(100), fms[0].run(100));
        try t.expectEqual(fms[1].regs.fpsr, fms[0].regs.fpsr);
        try t.expectEqualSlices(u128, fms[1].regs.v[0..8], fms[0].regs.v[0..8]);
    }
}

test "a64 jit: scalar FP chains from loads through arithmetic and FMA to stores match the interpreter" {
    // Loads (S and D; immediate, register, post- and pre-index), FADD, FSUB,
    // FMUL, FNMUL, FDIV, FSQRT, the four FMAs, FMULX, FRECPS, FRSQRTS (scalar,
    // vector, by element), FADD and FMLA .2d, FMLA .4s, stores (STR, STP;
    // every addressing form), with Vd aliasing Vn, Vm and Va, and v20 a Q
    // register whose upper lanes reach scalar FMAs and FADD as operands. The
    // machines start afresh every 24 rounds, with FPSR.IXC, all five
    // cumulative flags or none, so that the module is compiled at FP levels
    // 1, 2 and 0 (FP entry checks), then entered under other FPCR and FPSR
    // values until failed checks lower it.
    const prog = [_]u32{
        0xfd40_0001, // ldr d1, [x0]
        0xfd40_0402, // ldr d2, [x0, #0x8]
        0xfd40_0803, // ldr d3, [x0, #0x10]
        0xbd40_1804, // ldr s4, [x0, #0x18]
        0xbd40_1c05, // ldr s5, [x0, #0x1c]
        0xfc62_7817, // ldr d23, [x0, x2, lsl #3]
        0xbc40_4478, // ldr s24, [x3], #0x4
        0xfc40_4c79, // ldr d25, [x3, #0x4]!
        0x1e62_2820, // fadd d0, d1, d2
        0x1e63_0806, // fmul d6, d0, d3
        0x1e61_88c6, // fnmul d6, d6, d1
        0x1e62_18c7, // fdiv d7, d6, d2
        0x1e61_c028, // fsqrt d8, d1
        0x1f42_00e9, // fmadd d9, d7, d2, d0
        0x1f63_a529, // fnmsub d9, d9, d3, d9
        0x1f41_8a9a, // fmsub d26, d20, d1, d2
        0x1f74_0c3b, // fnmadd d27, d1, d20, d3
        0x1e25_388a, // fsub s10, s4, s5
        0x1e24_894b, // fnmul s11, s10, s4
        0x1f05_116c, // fmadd s12, s11, s5, s4
        0x1f24_169c, // fnmadd s28, s20, s4, s5
        0x1e21_c08d, // fsqrt s13, s4
        0x1e25_1884, // fdiv s4, s4, s5
        0x1e24_2a96, // fadd s22, s20, s4
        0x1e61_883d, // fnmul d29, d1, d1
        0x5e62_dc2e, // fmulx d14, d1, d2
        0x5e62_fc2f, // frecps d15, d1, d2
        0x5ea5_fc90, // frsqrts s16, s4, s5
        0x4e62_dc31, // fmulx v17.2d, v1.2d, v2.2d
        0x4e25_fc92, // frecps v18.4s, v4.4s, v5.4s
        0x0ea5_ff13, // frsqrts v19.2s, v24.2s, v5.2s
        0x7f85_909e, // fmulx s30, s4, v5.s[0]
        0x6f8c_909f, // fmulx v31.4s, v4.4s, v12.s[0]
        0x4e25_cc92, // fmla v18.4s, v4.4s, v5.4s
        0x4e62_d435, // fadd v21.2d, v1.2d, v2.2d
        0x4e62_ce35, // fmla v21.2d, v17.2d, v2.2d
        0x1e79_3ae1, // fsub d1, d23, d25
        0x1e2d_0b05, // fmul s5, s24, s13
        0x6c81_2420, // stp d0, d9, [x1], #0x10
        0xbc00_4c2c, // str s12, [x1, #0x4]!
        0xfd00_0426, // str d6, [x1, #0x8]
        0x2d02_2c24, // stp s4, s11, [x1, #0x10]
        0xfd00_0c2e, // str d14, [x1, #0x18]
        0xbc22_7830, // str s16, [x1, x2, lsl #2]
        0x6d82_7421, // stp d1, d29, [x1, #0x20]!
        0xbd00_1025, // str s5, [x1, #0x10]
        0xfd00_0c3b, // str d27, [x1, #0x18]
        0x3d80_0831, // str q17, [x1, #0x20]
        0x3d80_0c35, // str q21, [x1, #0x30]
        svc,
    };
    const ed = [_]u64{
        0,                     0x8000_0000_0000_0000, 0x3ff0_0000_0000_0000, 0xbff8_0000_0000_0000,
        0x4000_0000_0000_0000, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff8_0000_0000_0001,
        0x7ff0_0000_0000_0001, 1,                     0x000f_ffff_ffff_ffff, 0x0010_0000_0000_0000,
        0x7fef_ffff_ffff_ffff, 0x3fb9_9999_9999_999a, 0xc00c_cccc_cccc_cccd, 0x3fe0_0000_0000_0001,
    };
    const es = [_]u32{
        0,           0x8000_0000, 0x3f80_0000, 0xbfc0_0000, 0x4000_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0001,
        0x7f80_0001, 1,           0x007f_ffff, 0x0080_0000, 0x7f7f_ffff, 0x3dcc_cccd, 0xc066_6666, 0x3f00_0001,
    };
    const fpcrs = [_]u32{ 0, c.FPCR_FZ, 3 << 22, 1 << 25 };
    var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    var levels = [3]bool{ false, false, false };
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const r = prng.random();
    for (0..600) |round| {
        if (round % 24 == 0) for (&ms) |*m| {
            if (round != 0) {
                m.deinit();
                m.* = try Machine.init(t.allocator);
            }
            m.mapData(0x40000, 1);
            m.code(0x10000, &prog);
        };
        // Mostly random normal numbers (the hot paths), else edge values.
        var d: [5]u64 = undefined;
        var s: [4]u32 = undefined;
        for (&d) |*x| x.* = if (r.uintLessThan(u8, 3) != 0)
            @bitCast(@as(f64, (r.float(f64) * 8 - 4)) * std.math.pow(f64, 2, @floatFromInt(r.intRangeAtMost(i32, -8, 8))))
        else
            ed[r.uintLessThan(usize, ed.len)];
        for (&s) |*x| x.* = if (r.uintLessThan(u8, 3) != 0)
            @bitCast(@as(f32, @floatCast(r.float(f64) * 8 - 4)))
        else
            es[r.uintLessThan(usize, es.len)];
        const fpcr = fpcrs[round % fpcrs.len];
        const fpsrs = [_]u32{ c.FPSR_IXC, c.FPSR_CUMULATIVE, 0 };
        const fpsr: u32 = fpsrs[(round / 24 + (round / fpcrs.len) % 2) % fpsrs.len];
        // Single: random bits 32..127; double: random bits 64..127.
        const v20: u128 = if (r.boolean())
            (@as(u128, r.int(u96)) << 32) | s[3]
        else
            (@as(u128, r.int(u64)) << 64) | d[4];
        for (&ms) |*m| {
            const mem = m.at(0x40000);
            @memset(mem[0..0x200], 0xa5);
            @memcpy(mem[0..8], std.mem.asBytes(&d[0]));
            @memcpy(mem[8..16], std.mem.asBytes(&d[1]));
            @memcpy(mem[16..24], std.mem.asBytes(&d[2]));
            @memcpy(mem[24..28], std.mem.asBytes(&s[0]));
            @memcpy(mem[28..32], std.mem.asBytes(&s[1]));
            @memcpy(mem[40..48], std.mem.asBytes(&d[3]));
            @memcpy(mem[0x40..0x44], std.mem.asBytes(&s[2]));
            @memcpy(mem[0x48..0x50], std.mem.asBytes(&d[4]));
            m.regs.pc = 0x10000;
            m.regs.x[0] = 0x40000;
            m.regs.x[1] = 0x40100;
            m.regs.x[2] = 5;
            m.regs.x[3] = 0x40040;
            for (&m.regs.v, 0..) |*v, i| v.* = ~@as(u128, 0) / 0xff * @as(u128, @intCast(i + 1));
            m.regs.v[20] = v20;
            m.regs.fpcr = fpcr;
            m.regs.fpsr = fpsr;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[1].runRef(1000));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[0].run(1000));
        if (jc.enabled) levels[jitStats(&ms[0]).fp_emit_level] = true;
        try t.expectEqualSlices(u8, ms[1].at(0x40000)[0..0x200], ms[0].at(0x40000)[0..0x200]);
        try t.expectEqual(ms[1].regs.fpsr, ms[0].regs.fpsr);
        try t.expectEqualSlices(u64, ms[1].regs.x[0..4], ms[0].regs.x[0..4]);
        for (0..32) |i| if (ms[1].regs.v[i] != ms[0].regs.v[i]) {
            std.debug.print("round {d} fpcr {x} fpsr {x}: v{d} {x:0>32} (ref {x:0>32})\n", .{ round, fpcr, fpsr, i, ms[0].regs.v[i], ms[1].regs.v[i] });
            return error.TestUnexpectedResult;
        };
    }
    if (jc.enabled) try t.expect(jitStats(&ms[0]).compiles >= 1);
    if (jc.enabled and jc.simd_ok) try t.expect(levels[0] and levels[1] and levels[2]);
}

/// Random programs for the FP entry checks: scalar, .2d, .4s/.2s, by-element
/// and fused FP ops, conversions, compares, stores and integer ops on edge
/// values (subnormals, the smallest normal, huge values, NaNs, infinities),
/// with blocks split by a conditional branch, calls that write FPCR and FPSR
/// and MSR of them in the block, entered again and again under FPCR and
/// FPSR states that change between entries.
const FpFuzz = struct {
    const T = struct { base: u32, kind: u8 }; // kind: 0 d,n,m; 1 d,n,m,a; 2 d,n; 3 byelem D; 4 byelem S; 5 fcmp n,m; 6 x<-d (fcvtzs); 7 d<-x (scvtf); 8 str d; 9 str q; 10 int
    const tmpl = [_]T{
        // scalar double
        .{ .base = 0x1e602800, .kind = 0 },  .{ .base = 0x1e603800, .kind = 0 },  .{ .base = 0x1e600800, .kind = 0 },
        .{ .base = 0x1e608800, .kind = 0 },  .{ .base = 0x1e601800, .kind = 0 },  .{ .base = 0x1e61c000, .kind = 2 },
        .{ .base = 0x1f400000, .kind = 1 },  .{ .base = 0x1f408000, .kind = 1 },  .{ .base = 0x1f600000, .kind = 1 },
        .{ .base = 0x1f608000, .kind = 1 },
        // scalar single
         .{ .base = 0x1e202800, .kind = 0 },  .{ .base = 0x1e203800, .kind = 0 },
        .{ .base = 0x1e200800, .kind = 0 },  .{ .base = 0x1e208800, .kind = 0 },  .{ .base = 0x1e201800, .kind = 0 },
        .{ .base = 0x1e21c000, .kind = 2 },  .{ .base = 0x1f000000, .kind = 1 },  .{ .base = 0x1f008000, .kind = 1 },
        .{ .base = 0x1f200000, .kind = 1 },  .{ .base = 0x1f208000, .kind = 1 },
        // vector .2d
         .{ .base = 0x4e60d400, .kind = 0 },
        .{ .base = 0x4ee0d400, .kind = 0 },  .{ .base = 0x6e60dc00, .kind = 0 },  .{ .base = 0x6e60fc00, .kind = 0 },
        .{ .base = 0x4e60dc00, .kind = 0 },  .{ .base = 0x4e60cc00, .kind = 0 },  .{ .base = 0x4ee0cc00, .kind = 0 },
        .{ .base = 0x6ee0d400, .kind = 0 },
        // vector .4s / .2s
         .{ .base = 0x4e20d400, .kind = 0 },  .{ .base = 0x4ea0d400, .kind = 0 },
        .{ .base = 0x6e20dc00, .kind = 0 },  .{ .base = 0x4e20cc00, .kind = 0 },  .{ .base = 0x4ea0cc00, .kind = 0 },
        .{ .base = 0x0e20cc00, .kind = 0 },  .{ .base = 0x4e20d400, .kind = 0 },  .{ .base = 0x4e20cc00, .kind = 0 },
        .{ .base = 0x4e20cc00, .kind = 0 },
        // by element
         .{ .base = 0x4fc01000, .kind = 3 },  .{ .base = 0x4fc05000, .kind = 3 },
        .{ .base = 0x4fc09000, .kind = 3 },  .{ .base = 0x4f801000, .kind = 4 },  .{ .base = 0x4f805000, .kind = 4 },
        // scalar by element (FMLA d, FMLA s)
        .{ .base = 0x5fc01000, .kind = 3 },
        // conversions, compares, integer, stores
         .{ .base = 0x1e602000, .kind = 5 },  .{ .base = 0x1e202000, .kind = 5 },
        .{ .base = 0x9e78000a, .kind = 6 },  .{ .base = 0x9e620140, .kind = 7 },  .{ .base = 0x1e624000, .kind = 2 },
        .{ .base = 0x1e22c000, .kind = 2 },  .{ .base = 0xfd000020, .kind = 8 },  .{ .base = 0x3d800020, .kind = 9 },
        .{ .base = 0xab0b014a, .kind = 10 }, .{ .base = 0x9a8b014b, .kind = 10 },
    };
    fn r5(r: std.Random) u32 {
        return r.uintLessThan(u32, 8);
    }
    fn op(r: std.Random) u32 {
        const x = tmpl[r.uintLessThan(usize, tmpl.len)];
        return switch (x.kind) {
            0 => x.base | r5(r) | r5(r) << 5 | r5(r) << 16,
            1 => x.base | r5(r) | r5(r) << 5 | r5(r) << 16 | r5(r) << 10,
            2 => x.base | r5(r) | r5(r) << 5,
            3 => x.base | r5(r) | r5(r) << 5 | r5(r) << 16 | @as(u32, r.uintLessThan(u32, 2)) << 11,
            4 => x.base | r5(r) | r5(r) << 5 | r5(r) << 16 | @as(u32, r.uintLessThan(u32, 2)) << 11 | @as(u32, r.uintLessThan(u32, 2)) << 21,
            5 => x.base | r5(r) << 5 | r5(r) << 16,
            6 => x.base | r5(r) << 5,
            7 => x.base | r5(r),
            8 => x.base | r5(r) | r.uintLessThan(u32, 16) << 10,
            9 => x.base | r5(r) | r.uintLessThan(u32, 8) << 10,
            else => x.base,
        };
    }
    const d_edge = [_]u64{
        0,                  1 << 63,            0x3ff0000000000000, 0xbff0000000000000, 0x3ff8000000000000, 0x4008000000000000,
        0x3fd5555555555555, 1,                  0x000fffffffffffff, 0x0010000000000000, 0x0010000000000001, 0x001fffffffffffff,
        0x2000000000000000, 0x1ff0000000000000, 0x1ff8000000000000, 0x1fffffffffffffff, 0x1ff6a09e667f3bcd, 0x2006a09e667f3bcd,
        0x7fefffffffffffff, 0x7fe0000000000000, 0x5ff0000000000000, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000001234,
        0x7ff0000000005678, 0xfff8000000000abc, 0x0020000000000000, 0x3ca0000000000000, 0xbca0000000000000, 0x7fdfffffffffffff,
        0x3fefffffffffffff, 0x3ff0000000000001, 0x3fe0000000000001, 0x7fe0000000000001,
    };
    const s_edge = [_]u32{
        0,          1 << 31,    0x3f800000, 0xbf800000, 0x3fc00000, 0x40400000, 0x3eaaaaab, 1,          0x007fffff, 0x00800000,
        0x00800001, 0x00ffffff, 0x20000000, 0x1f800000, 0x1fc00000, 0x1fffffff, 0x1fb504f3, 0x7f7fffff, 0x7f000000, 0x5f800000,
        0x7f800000, 0xff800000, 0x7fc01234, 0x7f805678, 0x01000000, 0x33800000, 0x7effffff, 0x3f7fffff, 0x3f800001, 0x3f000001,
        0x7f000001,
    };
    fn dval(r: std.Random) u64 {
        return switch (r.uintLessThan(u32, 4)) {
            0, 1 => d_edge[r.uintLessThan(usize, d_edge.len)],
            2 => (@as(u64, r.uintLessThan(u64, 40) + 1003) << 52) | (r.int(u64) & ((1 << 52) - 1)) | (@as(u64, r.int(u1)) << 63),
            else => r.int(u64),
        };
    }
    fn sval(r: std.Random) u32 {
        return switch (r.uintLessThan(u32, 4)) {
            0, 1 => s_edge[r.uintLessThan(usize, s_edge.len)],
            2 => (@as(u32, r.uintLessThan(u32, 20) + 117) << 23) | (r.int(u32) & ((1 << 23) - 1)) | (@as(u32, r.int(u1)) << 31),
            else => r.int(u32),
        };
    }
    fn vreg(r: std.Random) u128 {
        const mode = r.uintLessThan(u32, 3);
        if (mode == 0) return @as(u128, dval(r)) | (@as(u128, dval(r)) << 64);
        var v: u128 = 0;
        for (0..4) |i| {
            const x: u32 = if (mode == 1) sval(r) else if (r.uintLessThan(u32, 8) == 0) 0 else (@as(u32, r.uintLessThan(u32, 50) + 102) << 23) | (r.int(u32) & ((1 << 23) - 1)) | (@as(u32, r.int(u1)) << 31);
            v |= @as(u128, x) << @intCast(32 * i);
        }
        return v;
    }
    const fpcrs = [_]u32{ 0, 0, 0, 0, c.FPCR_DN, c.FPCR_FZ, 1 << 22, 2 << 22, 3 << 22, c.FPCR_AHP };
    const fpsrs = [_]u32{
        0,                               c.FPSR_IXC,                      c.FPSR_IXC,                      c.FPSR_CUMULATIVE,               c.FPSR_CUMULATIVE,
        c.FPSR_CUMULATIVE & ~c.FPSR_UFC, c.FPSR_CUMULATIVE & ~c.FPSR_IOC, c.FPSR_CUMULATIVE & ~c.FPSR_DZC, c.FPSR_CUMULATIVE & ~c.FPSR_OFC, c.FPSR_IXC | c.FPSR_QC | c.FPSR_IDC,
        c.FPSR_CUMULATIVE & ~c.FPSR_IXC, c.FPSR_MASK,
    };
    // Program: chunk1; cbz x9, skip; bl callee (msr fpcr x12; msr fpsr x13; ret); skip: chunk2;
    // eor x12,x12,x14; eor x13,x13,x15; eor x9,x9,x16; subs x5,x5,#1; b.ne top; svc
    fn program(r: std.Random, buf: []u32, msr: bool, selfloop: bool) usize {
        var n: usize = 0;
        const k1 = 1 + r.uintLessThan(usize, 10);
        for (0..k1) |_| {
            buf[n] = op(r);
            n += 1;
        }
        if (r.boolean()) {
            // a groupable .4s run: factors v0..v3, destinations v4..v7 (not factors)
            const run_t = [_]u32{ 0x4e20d400, 0x4ea0d400, 0x4e20cc00, 0x4e20cc00 };
            const k = 3 + r.uintLessThan(usize, 4);
            for (0..k) |_| {
                buf[n] = run_t[r.uintLessThan(usize, run_t.len)] | (4 + r.uintLessThan(u32, 4)) | r.uintLessThan(u32, 4) << 5 | r.uintLessThan(u32, 4) << 16;
                n += 1;
            }
            buf[n] = op(r);
            n += 1;
        }
        if (!selfloop) {
            if (msr) {
                buf[n] = 0xb4000009 | (2 << 5); // cbz x9, +2
                n += 1;
                const off: u32 = @intCast((0x12000 - (0x10000 + 4 * n)) / 4);
                buf[n] = 0x94000000 | off;
                n += 1;
            } else {
                // a conditional branch to split blocks: cbz x9, +1 (next insn either way)
                buf[n] = 0xb4000009 | (1 << 5);
                n += 1;
            }
            const k2 = 1 + r.uintLessThan(usize, 10);
            for (0..k2) |_| {
                buf[n] = op(r);
                n += 1;
            }
            if (r.uintLessThan(u32, 4) == 0) {
                buf[n] = if (r.boolean()) 0xd51b440c else 0xd51b442d; // msr fpcr, x12 / msr fpsr, x13 in the block
                n += 1;
                buf[n] = op(r);
                n += 1;
            }
            buf[n] = 0xca0e018c;
            buf[n + 1] = 0xca0f01ad;
            buf[n + 2] = 0xca100129;
            n += 3;
        }
        buf[n] = 0xf10004a5; // subs x5, x5, #1
        n += 1;
        const back: i32 = -@as(i32, @intCast(n));
        buf[n] = 0x54000001 | ((@as(u32, @bitCast(back)) & 0x7ffff) << 5);
        n += 1;
        buf[n] = svc;
        n += 1;
        return n;
    }
    fn setState(m: *Machine, r: std.Random, iters: u64) void {
        m.regs.pc = 0x10000;
        m.regs.fpcr = fpcrs[r.uintLessThan(usize, fpcrs.len)];
        m.regs.fpsr = fpsrs[r.uintLessThan(usize, fpsrs.len)];
        for (0..8) |i| m.regs.v[i] = vreg(r);
        m.regs.x[1] = 0x40000;
        m.regs.x[5] = iters;
        m.regs.x[9] = r.uintLessThan(u64, 2);
        m.regs.x[10] = r.int(u64);
        m.regs.x[11] = r.int(u64);
        m.regs.x[12] = m.regs.fpcr;
        m.regs.x[13] = m.regs.fpsr;
        m.regs.x[14] = fpcrs[r.uintLessThan(usize, fpcrs.len)];
        m.regs.x[15] = fpsrs[r.uintLessThan(usize, fpsrs.len)];
        m.regs.x[16] = r.uintLessThan(u64, 2);
    }
};

fn fpFuzz(seed: u64, programs: usize) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    var buf: [96]u32 = undefined;
    var levels = [3]u32{ 0, 0, 0 };
    var hb: u64 = 0;
    var grows: u64 = 0;
    var frees: u64 = 0;
    for (0..programs) |p| {
        const msr = p % 3 == 0;
        const selfloop = p % 5 == 1;
        const n = FpFuzz.program(r, &buf, msr, selfloop);
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            m.mapData(0x40000, 1);
            m.code(0x12000, &.{ 0xd51b_440c, 0xd51b_442d, 0xd65f_03c0 });
            m.code(0x10000, buf[0..n]);
        }
        if (jc.enabled) {
            const js = &ms[0].cpu.priv.jit;
            js.grow_threshold = if (r.boolean()) 1 else 1 + r.uintLessThan(u32, 8);
            js.region_max = 1 + r.uintLessThan(u32, jc.max_members);
        }
        const passes = 4 + r.uintLessThan(usize, 40);
        for (0..passes) |pass| {
            const st = r.int(u64);
            const iters = 1 + r.uintLessThan(u64, 6);
            for (&ms) |*m| {
                var q = std.Random.DefaultPrng.init(st);
                FpFuzz.setState(m, q.random(), iters);
                if (pass < 2) {
                    m.regs.fpcr = 0;
                    m.regs.fpsr = if (p % 2 == 0) c.FPSR_IXC else c.FPSR_CUMULATIVE;
                    m.regs.x[12] = 0;
                    m.regs.x[13] = m.regs.fpsr;
                }
            }
            const er = ms[1].runRef(100000);
            const et = ms[0].run(100000);
            if (jc.enabled and pass == 0) levels[jitStats(&ms[0]).fp_emit_level] += 1;
            const same_regs = std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs));
            const same_mem = std.mem.eql(u8, ms[0].at(0x40000)[0..0x100], ms[1].at(0x40000)[0..0x100]);
            if (er != et or !same_regs or !same_mem) {
                std.debug.print("MISMATCH seed {x} program {d} pass {d} ev {d}/{d}\n", .{ seed, p, pass, et, er });
                for (buf[0..n]) |w| std.debug.print("  {x:0>8}\n", .{w});
                std.debug.print("fpcr {x}/{x} fpsr {x}/{x}\n", .{ ms[0].regs.fpcr, ms[1].regs.fpcr, ms[0].regs.fpsr, ms[1].regs.fpsr });
                for (0..32) |i| if (ms[0].regs.v[i] != ms[1].regs.v[i]) std.debug.print("  v{d} jit {x:0>32} ref {x:0>32}\n", .{ i, ms[0].regs.v[i], ms[1].regs.v[i] });
                for (0..32) |i| if (ms[0].regs.x[i] != ms[1].regs.x[i]) std.debug.print("  x{d} jit {x} ref {x}\n", .{ i, ms[0].regs.x[i], ms[1].regs.x[i] });
                if (ms[0].regs.nzcv != ms[1].regs.nzcv) std.debug.print("  nzcv jit {x} ref {x}\n", .{ ms[0].regs.nzcv, ms[1].regs.nzcv });
                return error.TestUnexpectedResult;
            }
        }
        if (jc.enabled) {
            hb += jitStats(&ms[0]).handbacks;
            grows += jitStats(&ms[0]).grows + jitStats(&ms[0]).exit_grows;
            frees += jitStats(&ms[0]).frees;
        }
    }
}

test "a64 jit: FP entry checks on random FP programs under changing FPCR and FPSR" {
    for ([_]u64{ 0xa11ce, 0xb0b, 0xc0ffee }) |seed| try fpFuzz(seed, 300);
}

test "a64 jit: checked FP results that round up to the smallest normal hand back at level 1, one op per program" {
    const words = [_]u32{
        0x1e62_0820, // fmul d0, d1, d2
        0x1f43_0823, // fmadd d3, d1, d2, d3 (d3 = 0)
        0x6e62_dc24, // fmul v4.2d, v1.2d, v2.2d
        0x4e62_cc25, // fmla v5.2d, v1.2d, v2.2d (v5 = 0)
        0x1e27_0906, // fmul s6, s8, s7
        0x4e27_cd09, // fmla v9.4s, v8.4s, v7.4s (v9 = 0)
        0x4fc2_182a, // fmla v10.2d, v1.2d, v2.d[1] (v10 = 0)
        svc,
    };
    const S = struct {
        var which: u32 = 0;
        fn set(m: *Machine) void {
            const big: u64 = if (which == 0) 0x3fef_ffff_ffff_ffff else 0x3ff0_0000_0000_0000;
            m.regs.v[1] = @as(u128, big) | (@as(u128, big) << 64);
            m.regs.v[2] = @as(u128, 0x0010_0000_0000_0000) | (@as(u128, 0x0010_0000_0000_0000) << 64);
            m.regs.v[3] = 0;
            m.regs.v[5] = 0;
            m.regs.v[10] = 0;
            const bs: u32 = if (which == 0) 0x3f7f_ffff else 0x3f80_0000;
            m.regs.v[8] = @bitCast([4]u32{ bs, bs, bs, bs });
            m.regs.v[7] = @bitCast([4]u32{ 0x0080_0000, 0x0080_0000, 0x0080_0000, 0x0080_0000 });
            m.regs.v[9] = 0;
        }
    };
    for ([_]u32{ 0, 1 }) |w| {
        S.which = w;
        try fpLevelCase(&words, c.FPSR_IXC, 1, true, &S.set); // E = 1 results always go back
        // One op per program: a hand-back by an earlier op would hide the later ones.
        for (words[0 .. words.len - 1]) |word| try fpLevelCase(&.{ word, svc }, c.FPSR_IXC, 1, true, &S.set);
        // Level 2 (UFC already set): the result is IEEE's, no hand-back needed.
        for (words[0 .. words.len - 1]) |word| try fpLevelCase(&.{ word, svc }, c.FPSR_CUMULATIVE, 2, false, &S.set);
    }
}

test "a64 jit: a module compiled at FP level 2 entered with one cumulative flag clear hands the op back" {
    const Case = struct { word: u32, n: f64, m: f64, missing: u32 };
    const cases = [_]Case{
        .{ .word = 0x1e62_0820, .n = 1e308, .m = 10.0, .missing = c.FPSR_OFC }, // fmul d0, d1, d2: overflow
        .{ .word = 0x1e62_0820, .n = 1e-300, .m = 1e-300, .missing = c.FPSR_UFC }, // underflow
        .{ .word = 0x1e62_1820, .n = 1.0, .m = 0.0, .missing = c.FPSR_DZC }, // fdiv d0, d1, d2: x / 0
        .{ .word = 0x1f42_0c20, .n = 1e308, .m = 10.0, .missing = c.FPSR_OFC }, // fmadd d0, d1, d2, d3
        .{ .word = 0x1f42_0c20, .n = 1e-300, .m = 1e-300, .missing = c.FPSR_UFC },
        .{ .word = 0x6e62_dc20, .n = 1e308, .m = 10.0, .missing = c.FPSR_OFC }, // fmul v0.2d
        .{ .word = 0x6e62_fc20, .n = 1.0, .m = 0.0, .missing = c.FPSR_DZC }, // fdiv v0.2d
        .{ .word = 0x4e62_cc20, .n = 1e-300, .m = 1e-300, .missing = c.FPSR_UFC }, // fmla v0.2d
    };
    for (cases) |x| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| m.code(0x10000, &.{ x.word, svc });
        for (0..3) |pass| {
            for (&ms) |*m| {
                m.regs.pc = 0x10000;
                m.regs.fpcr = 0;
                m.regs.fpsr = if (pass == 0) c.FPSR_CUMULATIVE else c.FPSR_CUMULATIVE & ~x.missing;
                const n: u64 = @bitCast(if (pass == 0) @as(f64, 1.5) else x.n);
                const mm: u64 = @bitCast(if (pass == 0) @as(f64, 2.5) else x.m);
                m.regs.v[1] = @as(u128, n) | (@as(u128, n) << 64);
                m.regs.v[2] = @as(u128, mm) | (@as(u128, mm) << 64);
                m.regs.v[3] = 0;
                m.regs.v[0] = 0;
            }
            try t.expectEqual(ms[1].runRef(100), ms[0].run(100));
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
            if (jc.enabled and jc.simd_ok and pass == 0 and (x.word & 0xff00_0000 != 0x1f00_0000 or jc.fma_ok)) try t.expectEqual(@as(u8, 2), jitStats(&ms[0]).fp_emit_level);
        }
    }
}

test "a64 jit: scalar fused FMADD at FP level 1: overflow, underflow, inexact zeros, exact cancellation" {
    const Case = struct { n: f64, m: f64, a: f64, handback: bool };
    const cases = [_]Case{
        .{ .n = 1e308, .m = 10.0, .a = 0.0, .handback = true }, // overflow
        .{ .n = 1e-160, .m = 1e-160, .a = 0.0, .handback = true }, // subnormal result
        .{ .n = 1e-200, .m = 1e-200, .a = 0.0, .handback = true }, // inexact zero (UFC, IXC)
        .{ .n = 1e-200, .m = 1e-200, .a = -0.0, .handback = true }, // inexact -0 + 0
        .{ .n = 3.0, .m = 0.5, .a = -1.5, .handback = false }, // exact cancellation (fineProduct)
        .{ .n = 1.5, .m = 2.0, .a = 1.0, .handback = false },
    };
    const S = struct {
        var x: Case = undefined;
        fn set(m: *Machine) void {
            m.regs.v[1] = @as(u64, @bitCast(x.n));
            m.regs.v[2] = @as(u64, @bitCast(x.m));
            m.regs.v[3] = @as(u64, @bitCast(x.a));
        }
        fn setS(m: *Machine) void {
            m.regs.v[1] = @as(u32, @bitCast(@as(f32, @floatCast(x.n))));
            m.regs.v[2] = @as(u32, @bitCast(@as(f32, @floatCast(x.m))));
            m.regs.v[3] = @as(u32, @bitCast(@as(f32, @floatCast(x.a))));
        }
    };
    for (cases) |x| {
        S.x = x;
        try fpLevelCase(&.{ 0x1f42_0c20, svc }, c.FPSR_IXC, 1, x.handback, &S.set); // fmadd d0, d1, d2, d3
    }
    const single = [_]Case{
        .{ .n = 1e30, .m = 1e10, .a = 0.0, .handback = true }, // overflow
        .{ .n = 1e-25, .m = 1e-20, .a = 0.0, .handback = true }, // subnormal
        .{ .n = 1e-30, .m = 1e-25, .a = 0.0, .handback = true }, // inexact zero
        .{ .n = 1e-30, .m = 1e-25, .a = -0.0, .handback = true },
        .{ .n = 3.0, .m = 0.5, .a = -1.5, .handback = false },
        .{ .n = 1.5, .m = 2.0, .a = 1.0, .handback = false },
    };
    for (single) |x| {
        S.x = x;
        try fpLevelCase(&.{ 0x1f02_0c20, svc }, c.FPSR_IXC, 1, x.handback, &S.setS); // fmadd s0, s1, s2, s3
    }
}

test "a64 jit: scalar FADD, FSUB and FSQRT at FP level 1 hand back only what is not finite" {
    const Case = struct { n: f64, m: f64, word: u32, handback: bool };
    const add_d = 0x1e62_2820; // fadd d0, d1, d2
    const sub_d = 0x1e62_3820; // fsub d0, d1, d2
    const add_s = 0x1e22_2820; // fadd s0, s1, s2
    const sub_s = 0x1e22_3820; // fsub s0, s1, s2
    const sqrt_d = 0x1e61_c020; // fsqrt d0, d1
    const sqrt_s = 0x1e21_c020; // fsqrt s0, s1
    const inf = std.math.inf(f64);
    const cases = [_]Case{
        .{ .word = sub_d, .n = 0x1.8p-1022, .m = 0x1p-1022, .handback = false }, // subnormal, exact
        .{ .word = sub_d, .n = 1.5, .m = 1.5, .handback = false }, // an exact zero
        .{ .word = add_d, .n = 0x1p1022, .m = 0x1p1022, .handback = false }, // top binade
        .{ .word = add_d, .n = 0x1p1023, .m = 0x1p1023, .handback = true }, // overflow
        .{ .word = sub_d, .n = inf, .m = inf, .handback = true }, // a NaN
        .{ .word = sub_s, .n = 0x1.8p-126, .m = 0x1p-126, .handback = false },
        .{ .word = sub_s, .n = 1.5, .m = 1.5, .handback = false },
        .{ .word = add_s, .n = 0x1p126, .m = 0x1p126, .handback = false },
        .{ .word = add_s, .n = 0x1p127, .m = 0x1p127, .handback = true },
        .{ .word = add_s, .n = -inf, .m = 1.0, .handback = true },
        .{ .word = sqrt_d, .n = -0.0, .m = 0.0, .handback = false },
        .{ .word = sqrt_d, .n = 0x1p-1070, .m = 0.0, .handback = false },
        .{ .word = sqrt_d, .n = -1.0, .m = 0.0, .handback = true },
        .{ .word = sqrt_s, .n = 0x1p-140, .m = 0.0, .handback = false },
        .{ .word = sqrt_s, .n = -1.0, .m = 0.0, .handback = true },
    };
    const S = struct {
        var x: Case = undefined;
        fn set(m: *Machine) void {
            const dbl = x.word & (1 << 22) != 0;
            m.regs.v[1] = if (dbl) @as(u64, @bitCast(x.n)) else @as(u32, @bitCast(@as(f32, @floatCast(x.n))));
            m.regs.v[2] = if (dbl) @as(u64, @bitCast(x.m)) else @as(u32, @bitCast(@as(f32, @floatCast(x.m))));
        }
    };
    for (cases) |x| {
        S.x = x;
        try fpLevelCase(&.{ x.word, svc }, c.FPSR_IXC, 1, x.handback, &S.set);
    }
}

fn blockAt(m: *Machine, pc: u64) ?*kwemu.Block {
    for (m.cpu.blocks()) |*blk| if (blk.pc == pc and blk.n != 0) return blk;
    return null;
}

test "a64 jit: passes per entry counted before a self-loop's compile: long, short and mostly one-pass loops; other blocks marked once" {
    if (!jc.enabled) return error.SkipZigTest;
    const words = [_]u32{
        0xf862_7a85, // ldr x5, [x20, x2, lsl #3]
        0x9100_0442, // add x2, x2, #1
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ffa1, // b.ne the ldr
        svc,
    };
    const Case = struct { passes: u64, long_every: u64, long: u64, lo: u64, hi: u64 };
    const cases = [_]Case{
        .{ .passes = 100, .long_every = 0, .long = 0, .lo = 95, .hi = 100 }, // long
        .{ .passes = 3, .long_every = 0, .long = 0, .lo = 2, .hi = 3 }, // short
        .{ .passes = 1, .long_every = 8, .long = 30, .lo = 1, .hi = jc.iv_trip_min - 1 }, // one pass, now and then 30
    };
    for (cases) |x| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        if (!jc.simd_ok) return error.SkipZigTest;
        m.code(0x10000, &words);
        m.mapData(0x40000, 1);
        // Count down, as a host that compiles at a threshold does (the
        // unit tests' host compiles every block at its first entry).
        m.cpu.priv.jit.threshold = 4000;
        var e: u64 = 0;
        while (e < 4000) : (e += 1) {
            m.regs.pc = 0x10000;
            m.regs.x[0] = if (x.long_every != 0 and e % x.long_every == x.long_every - 1) x.long else x.passes;
            m.regs.x[2] = 0;
            m.regs.x[20] = 0x40000;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100_000));
            // The SVC's block is no self-loop: marked at its first entry.
            try t.expectEqual(jc.iv_not_loop, blockAt(&m, 0x10010).?.jx.hits);
            if (blockAt(&m, 0x10000).?.jx.st >= jc.compiled) break;
        }
        try t.expect(e >= 2 and e < 4000);
        const trips = jc.ivFields(jitStats(&m), 0x10000) & jc.iv_passes;
        if (trips < x.lo or trips > x.hi) {
            std.debug.print("{d} passes per entry: counted {d} after {d} entries\n", .{ x.passes, trips, e + 1 });
            return error.TestUnexpectedResult;
        }
    }
}

/// Runs `words` at 0x10000 on the JIT and the reference with `setup`, which
/// maps data and sets registers; the event, all registers and icount must
/// match.
fn windowLockstep(words: []const u32, setup: *const fn (m: *Machine) void, budget: u64) !void {
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| {
        m.code(0x10000, words);
        setup(m);
        m.regs.pc = 0x10000;
    }
    const et = ms[0].run(budget);
    const er = ms[1].runRef(budget);
    try t.expectEqual(er, et);
    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
}

/// Maps `pages` RW pages at va onto frames in reverse order with a gap
/// frame between them, so that neighbouring pages are not neighbours in
/// host memory (a wrong page's addend then reads other data).
fn mapScattered(m: *Machine, va: u64, pages: usize, mul: u8) void {
    var fr: [64]u64 = undefined;
    for (0..pages) |i| {
        fr[i] = m.frame();
        _ = m.frame();
    }
    for (0..pages) |i| m.map(va + i * 4096, fr[pages - 1 - i], 2 | 4);
    for (0..pages * 4096) |i| m.at(va + i)[0] = @truncate(i *% mul +% (i >> 12) *% 41 +% (va >> 12) *% 101 +% 7);
}

test "a64 jit: a 32-bit index add wraps inside a page window's page" {
    // ldr x5, [x20, x2]; add x9, x9, x5; add w2, w2, #8: the address jumps
    // back by 4 GiB after 32 passes, mid-page (x20 not page aligned).
    const words = [_]u32{ 0xf862_6a85, 0x8b05_0129, 0x1100_2042, 0xf100_0400, 0x54ff_ff81, svc };
    try windowLockstep(&words, struct {
        fn f(m: *Machine) void {
            mapScattered(m, 0x40000, 2, 13);
            mapScattered(m, 0x1_0004_0000, 2, 29);
            m.regs.x[0] = 64;
            m.regs.x[2] = 0xffff_ff00;
            m.regs.x[20] = 0x40800;
        }
    }.f, 100_000);
}

test "a64 jit: a MOV W copy of a 64-bit index wraps inside a page window's page" {
    // mov w10, w2; ldr x5, [x20, x10]; add x9, x9, x5; add x2, x2, #8
    const words = [_]u32{ 0x2a02_03ea, 0xf86a_6a85, 0x8b05_0129, 0x9100_2042, 0xf100_0400, 0x54ff_ff61, svc };
    try windowLockstep(&words, struct {
        fn f(m: *Machine) void {
            mapScattered(m, 0x40000, 2, 13);
            mapScattered(m, 0x1_0004_0000, 2, 29);
            m.regs.x[0] = 64;
            m.regs.x[2] = 0xffff_ff00;
            m.regs.x[20] = 0x40800;
        }
    }.f, 100_000);
}

test "a64 jit: an index set from another moving register is not a stride of its own" {
    // ldr x5, [x20, x2]; add x9, x9, x5; add x3, x3, #16; add x2, x3, #8
    const words = [_]u32{ 0xf862_6a85, 0x8b05_0129, 0x9100_4063, 0x9100_2062, 0xf100_0400, 0x54ff_ff61, svc };
    try windowLockstep(&words, struct {
        fn f(m: *Machine) void {
            mapScattered(m, 0x40000, 4, 13);
            m.regs.x[0] = 100;
            m.regs.x[2] = 0;
            m.regs.x[3] = 0x1000;
            m.regs.x[20] = 0x40000;
        }
    }.f, 100_000);
}

test "a64 jit: LSR-shifted, 32-bit and SUB register forms give an address no page window" {
    // add x10, x20, x2, lsr #1 / add w10, w20, w2 / sub x10, x20, x2; ldr x5, [x10]; add x9, x9, x5; add x2, x2, #8
    for ([_]u32{ 0x8b42_068a, 0x0b02_028a, 0xcb02_028a }) |form| {
        const words = [_]u32{ form, 0xf940_0145, 0x8b05_0129, 0x9100_2042, 0xf100_0400, 0x54ff_ff61, svc };
        try windowLockstep(&words, struct {
            fn f(m: *Machine) void {
                mapScattered(m, 0x40000, 8, 13);
                m.regs.x[0] = 300;
                m.regs.x[2] = 0x2000;
                m.regs.x[20] = 0x44000;
            }
        }.f, 100_000);
    }
}

test "a64 jit: a store window over the loop's own code page rewrites the loop" {
    // loop: str w5, [x19, x3, lsl #2]; sub x3, x3, #1; add x7, x7, #1; subs x0, x0, #1; b.ne loop
    // x3 counts down from 40 to the add x7 (and then the sub): w5 = add x7, x7, #2.
    const words = [_]u32{ 0xb823_7a65, 0xd100_0463, 0x9100_04e7, 0xf100_0400, 0x54ff_ff81, svc };
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    for (&ms) |*m| {
        m.map(0x10000, m.frame(), 2 | 4 | 8);
        for (0..1024) |i| std.mem.writeInt(u32, m.at(0x10000 + 4 * i)[0..4], svc, .little);
        for (words, 0..) |w, i| std.mem.writeInt(u32, m.at(0x10000 + 4 * i)[0..4], w, .little);
        m.regs.x[0] = 200;
        m.regs.x[3] = 40;
        m.regs.x[5] = 0x9100_08e7; // add x7, x7, #2
        m.regs.x[19] = 0x10000;
        m.regs.pc = 0x10000;
    }
    const et = ms[0].run(100_000);
    const er = ms[1].runRef(100_000);
    try t.expectEqual(er, et);
    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
    try t.expect(std.mem.eql(u8, ms[0].at(0x10000)[0..4096], ms[1].at(0x10000)[0..4096]));
}

test "a64 jit: page windows of two store groups and a load group, the second store's pages faulting in" {
    // ldr x6, [x22, x3, lsl #3]; str x6, [x21, x3, lsl #3]; str x3, [x23, x3, lsl #4]; add x3, x3, #1
    const words = [_]u32{ 0xf863_7ac6, 0xf823_7aa6, 0xf823_7ae3 | (0 << 12), 0x9100_0463, 0xf100_0400, 0x54ff_ff61, svc };
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    var evs: [2]u32 = undefined;
    for (&ms, 0..) |*m, i| {
        mapScattered(m, 0x40000, 4, 13);
        m.mapData(0x50000, 4);
        m.code(0x10000, &words);
        m.regs.x[0] = 1500;
        m.regs.x[3] = 3;
        m.regs.x[21] = 0x50008;
        m.regs.x[22] = 0x40010;
        m.regs.x[23] = 0x80004;
        var faults: usize = 0;
        while (true) {
            const ev = if (i == 0) m.run(1_000_000) else m.runRef(1_000_000);
            if (ev != mach.EV_FAULT) {
                evs[i] = ev;
                break;
            }
            faults += 1;
            try t.expect(faults < 64);
            m.mapData(m.cpu.priv.fault_addr & ~@as(u64, 4095), 1);
        }
    }
    try t.expectEqual(evs[1], evs[0]);
    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
    for (0..4) |pg| try t.expect(std.mem.eql(u8, ms[0].at(0x50000 + 4096 * pg)[0..4096], ms[1].at(0x50000 + 4096 * pg)[0..4096]));
    for (0..3) |pg| try t.expect(std.mem.eql(u8, ms[0].at(0x80000 + 4096 * pg)[0..4096], ms[1].at(0x80000 + 4096 * pg)[0..4096]));
}

test "a64 jit: a UXTW index of a 64-bit add wraps inside a page window's page" {
    // ldr x5, [x20, w2, uxtw]; add x9, x9, x5; add x2, x2, #8
    const words = [_]u32{ 0xf862_4a85, 0x8b05_0129, 0x9100_2042, 0xf100_0400, 0x54ff_ff81, svc };
    try windowLockstep(&words, struct {
        fn f(m: *Machine) void {
            mapScattered(m, 0x40000, 2, 13);
            mapScattered(m, 0x1_0004_0000, 2, 29);
            m.regs.x[0] = 64;
            m.regs.x[2] = 0xffff_ff00;
            m.regs.x[20] = 0x40800;
        }
    }.f, 100_000);
}

/// FP self-loops over strided memory: page windows (mem.zig `loopHead`)
/// and FP entry checks (emit.zig `fpEntry`) in one module. Data pages are
/// mapped on first touch (a fault, then the program goes on) to frames that
/// are not neighbours in host memory, each page's words its own.
const FpStride = struct {
    const load_va: u64 = 0x100000; // x20 + 8 * x2
    const store_va: u64 = 0x200000; // x21 + 8 * x3, x21 + 16 * x3
    const q_va: u64 = 0x300000; // x22, post-indexed by 16
    const region_pages = 64;
    const loads = [_]u32{
        0xfc62_7a81, // ldr d1, [x20, x2, lsl #3]
        0xf862_7a85, // ldr x5, [x20, x2, lsl #3]
        0x3cc1_06c3, // ldr q3, [x22], #16
        0xfd40_068e, // ldr d14, [x20, #8] (a hoisted base)
    };
    const stores = [_]u32{
        0xfc23_7aa0, // str d0, [x21, x3, lsl #3]
        0x3ca3_7aa4, // str q4, [x21, x3, lsl #4]
    };
    const fp = [_]u32{
        0x1e61_2800, // fadd d0, d0, d1
        0x1e66_0824, // fmul d4, d1, d6
        0x1e61_18c7, // fdiv d7, d6, d1
        0x1f46_0020, // fmadd d0, d1, d6, d0
        0x6e69_dc68, // fmul v8.2d, v3.2d, v9.2d
        0x4e63_d54a, // fadd v10.2d, v10.2d, v3.2d
        0x1e61_c02b, // fsqrt d11, d1
        0x1e61_384c, // fsub d12, d2, d1
        0x1e62_402d, // fcvt s13, d1
        0x1e2d_09b0, // fmul s16, s13, s13
        0x1e66_882f, // fnmul d15, d1, d6
        0x9e67_00a2, // fmov d2, x5
    };
    const steps = [_]i64{ 1, 3, -1, -2, 7, 64, 255 };
    const fpcrs = [_]u32{ 0, 0, 0, 0, c.FPCR_FZ, 2 << c.FPCR_RMODE_SHIFT, c.FPCR_DN };
    const fpsrs = [_]u32{ c.FPSR_IXC, c.FPSR_IXC, c.FPSR_CUMULATIVE, c.FPSR_CUMULATIVE, 0, c.FPSR_CUMULATIVE & ~c.FPSR_UFC, c.FPSR_CUMULATIVE & ~c.FPSR_IXC, c.FPSR_IXC | c.FPSR_QC | c.FPSR_IDC };
    const counts = [_]u64{ 1, 2, 5, 7, 9, 40, 300, 1100, 3000 };
    const budgets = [_]u64{ 1_000_000, 1_000_000, 977, 4093, 50_000 };

    /// A program: the loop at 0x10000, its SVC, and SVC behind it.
    const Prog = struct { words: [1024]u32, n: usize, step: i64, s_down: bool };

    fn program(r: std.Random) Prog {
        var p: Prog = .{ .words = @splat(svc), .n = 0, .step = steps[r.uintLessThan(usize, steps.len)], .s_down = r.uintLessThan(u32, 4) == 0 };
        const w = &p.words;
        var n: usize = 0;
        // Op 0: a window site or an FP op.
        w[n] = if (r.boolean()) loads[r.uintLessThan(usize, 2)] else fp[r.uintLessThan(usize, fp.len)];
        n += 1;
        const body = 2 + r.uintLessThan(usize, 8);
        var x5 = w[0] == loads[1];
        for (0..body) |_| {
            switch (r.uintLessThan(u32, 10)) {
                0, 1, 2 => w[n] = loads[r.uintLessThan(usize, loads.len)],
                3, 4 => w[n] = stores[r.uintLessThan(usize, stores.len)],
                5 => if (x5 and r.uintLessThan(u32, 3) == 0) {
                    w[n] = 0xb400_2005; // cbz x5, +1024: a side exit into SVC
                } else {
                    w[n] = fp[r.uintLessThan(usize, fp.len)];
                },
                else => w[n] = fp[r.uintLessThan(usize, fp.len)],
            }
            if (w[n] == loads[1]) x5 = true;
            n += 1;
        }
        // The index steps, anywhere after op 0.
        const k = @abs(p.step);
        const at = 1 + r.uintLessThan(usize, n);
        std.mem.copyBackwards(u32, w[at + 2 .. n + 2], w[at..n]);
        w[at] = (if (p.step > 0) @as(u32, 0x9100_0042) else 0xd100_0042) | (@as(u32, @intCast(k)) << 10); // add/sub x2, x2, #k
        w[at + 1] = if (p.s_down) 0xd100_0463 else 0x9100_0463; // sub/add x3, x3, #1
        n += 2;
        w[n] = 0xf100_0400; // subs x0, x0, #1
        n += 1;
        w[n] = 0x5400_0001 | (@as(u32, @truncate((0 -% n) & 0x7ffff)) << 5); // b.ne 0x10000
        n += 1;
        p.n = n;
        return p;
    }

    /// Bits of the double word at va: in [0.5, 2), and on one page in four
    /// now and then a zero, a huge or tiny value, a NaN or an infinity (FP
    /// hand-backs, which end a window early).
    fn word(va: u64, salt: u64) u64 {
        const h = std.hash.int(va ^ salt);
        const edgy = std.hash.int((va >> 12) ^ salt) & 3 == 0;
        return switch (if (edgy) h & 63 else 63) {
            0 => 0,
            1 => 0x7e37_e43c_8800_759c, // 1e300
            2 => 0x01a5_6e1f_c2f8_f359, // 1e-300
            3 => 0x7ff8_0000_0000_1234,
            4 => 0x7ff0_0000_0000_0000,
            else => (@as(u64, 0x3fe + (h >> 7 & 1)) << 52) | (h >> 12 & ((1 << 52) - 1)),
        };
    }

    fn inRegion(va: u64) bool {
        for ([_]u64{ load_va, store_va, q_va }) |base| if (va >= base and va < base + region_pages * 4096) return true;
        return false;
    }

    /// Maps the page at va to a fresh frame, with a frame of other bytes
    /// after it, and fills it.
    fn mapPage(m: *Machine, va: u64, salt: u64) void {
        const pa = m.frame();
        @memset(m.bytes(m.frame()), 0xa5);
        m.map(va, pa, 2 | 4);
        const page = m.bytes(pa);
        for (0..512) |i| std.mem.writeInt(u64, page[8 * i ..][0..8], word(va + 8 * i, salt), .little);
    }

    fn vreg(r: std.Random) u128 {
        const d = [_]u64{ 0x3ff8_0000_0000_0000, 0x3fe0_0000_0000_0001, 0x4008_0000_0000_0000, 0, 0x7e37_e43c_8800_759c, 0x01a5_6e1f_c2f8_f359, 0xbff0_0000_0000_0000 };
        const lo = if (r.uintLessThan(u32, 4) == 0) d[r.uintLessThan(usize, d.len)] else d[0];
        const hi = if (r.uintLessThan(u32, 4) == 0) d[r.uintLessThan(usize, d.len)] else d[2];
        return @as(u128, hi) << 64 | lo;
    }

    /// One entry's registers: counts and positions that keep every stream
    /// in its region, FP state and FP operands.
    fn entry(r: std.Random, p: *const Prog, regs: *c.Regs, fresh: bool) void {
        regs.fpcr = fpcrs[r.uintLessThan(usize, fpcrs.len)];
        regs.fpsr = fpsrs[r.uintLessThan(usize, fpsrs.len)];
        if (!fresh) return; // stopped by the budget: go on with the loop
        const k: u64 = @abs(p.step);
        const words: u64 = region_pages * 512 - 2;
        const n: u64 = @min(counts[r.uintLessThan(usize, counts.len)], words / k - 1, region_pages * 256 - 2);
        regs.pc = 0x10000;
        regs.x[0] = n;
        const x2 = r.uintLessThan(u64, words - n * k);
        regs.x[2] = if (p.step > 0) x2 else x2 + n * k;
        const x3 = r.uintLessThan(u64, region_pages * 256 - 1 - n);
        regs.x[3] = if (p.s_down) x3 + n else x3;
        regs.x[20] = load_va;
        regs.x[21] = store_va;
        regs.x[22] = q_va + 16 * r.uintLessThan(u64, region_pages * 256 - n - 1);
        regs.v[0] = vreg(r);
        regs.v[6] = vreg(r);
        regs.v[9] = vreg(r);
        regs.v[10] = vreg(r);
    }
};

test "a64 jit: FP self-loops over strided loads and stores match the interpreter at every FP level, across window misses, faults and FPCR/FPSR changes" {
    var prng = std.Random.DefaultPrng.init(0x5eed_f00d);
    const r = prng.random();
    var levels = [3]bool{ false, false, false };
    for (0..64) |round| {
        const p = FpStride.program(r);
        const salt = r.int(u64);
        var ms = [2]Machine{ try Machine.initSize(t.allocator, 4 << 20), try Machine.initSize(t.allocator, 4 << 20) };
        defer for (&ms) |*m| m.deinit();
        // Pages mapped on first touch, per machine: the same ones.
        var mapped: [2][3 * FpStride.region_pages]u64 = undefined;
        var nmapped = [2]usize{ 0, 0 };
        for (&ms) |*m| m.code(0x10000, &p.words);
        // Some pages mapped up front, the rest on first touch.
        for ([_]u64{ FpStride.load_va, FpStride.store_va, FpStride.q_va }) |base| for (0..FpStride.region_pages) |pg| {
            if (r.uintLessThan(u32, 3) != 0) continue;
            for (&ms, 0..) |*m, i| {
                FpStride.mapPage(m, base + 4096 * pg, salt);
                mapped[i][nmapped[i]] = base + 4096 * pg;
                nmapped[i] += 1;
            }
        };
        // Some programs count down first, so short loops keep their
        // per-access checks (jc.iv_trip_min).
        if (jc.enabled and round % 3 == 0) ms[0].cpu.priv.jit.threshold = 200;
        var regs: c.Regs = .{};
        var fresh = true;
        for (0..12) |e| {
            FpStride.entry(r, &p, &regs, fresh);
            if (e < 2) {
                // Compile at level 1 or 2.
                regs.fpcr = 0;
                regs.fpsr = if (round % 2 == 0) c.FPSR_IXC else c.FPSR_CUMULATIVE;
            }
            const budget = FpStride.budgets[r.uintLessThan(usize, FpStride.budgets.len)];
            var evs: [2]u32 = undefined;
            for (&ms, 0..) |*m, i| {
                m.regs = regs;
                var faults: usize = 0;
                while (true) {
                    const ev = if (i == 0) m.run(budget) else m.runRef(budget);
                    if (ev != mach.EV_FAULT) {
                        evs[i] = ev;
                        break;
                    }
                    const va = m.cpu.priv.fault_addr & ~@as(u64, 4095);
                    try t.expect(FpStride.inRegion(va));
                    faults += 1;
                    try t.expect(faults <= 3 * FpStride.region_pages);
                    FpStride.mapPage(m, va, salt);
                    mapped[i][nmapped[i]] = va;
                    nmapped[i] += 1;
                }
            }
            if (jc.enabled and e == 0) levels[jitStats(&ms[0]).fp_emit_level] = true;
            if (evs[0] != evs[1] or !std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)) or ms[0].cpu.icount != ms[1].cpu.icount) {
                std.debug.print("round {d} entry {d}: event {d} (ref {d}), icount {d} (ref {d}), fpcr {x} fpsr {x} (ref {x})\n", .{ round, e, evs[0], evs[1], ms[0].cpu.icount, ms[1].cpu.icount, regs.fpcr, ms[0].regs.fpsr, ms[1].regs.fpsr });
                for (p.words[0..p.n]) |x| std.debug.print("  {x:0>8}\n", .{x});
                return error.TestUnexpectedResult;
            }
            try t.expect(evs[1] == mach.EV_SYSCALL or evs[1] == mach.EV_BUDGET);
            regs = ms[1].regs;
            fresh = evs[1] == mach.EV_SYSCALL;
        }
        try t.expectEqualSlices(u64, mapped[1][0..nmapped[1]], mapped[0][0..nmapped[0]]);
        for (mapped[1][0..nmapped[1]]) |va| try t.expectEqualSlices(u8, ms[1].at(va)[0..4096], ms[0].at(va)[0..4096]);
    }
    if (jc.enabled and jc.simd_ok) try t.expect(levels[1] and levels[2]);
}

/// `n` runs of `words` with x5 = va on the JIT and the reference: the same
/// end state each time. Returns the hand-backs.
fn spanRuns(ms: *[2]Machine, va: u64, n: usize) !u64 {
    const was = if (jc.enabled) jitStats(&ms[0]).handbacks else 0;
    for (0..n) |i| {
        for (ms) |*m| {
            m.regs.pc = 0x10000;
            m.regs.x[5] = va;
            m.regs.x[0] = 6;
            m.regs.x[1] = i;
            m.regs.x[2] = ~i;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[0].run(1000));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[1].runRef(1000));
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
    }
    try t.expect(std.mem.eql(u8, ms[0].mem[0..@intCast(ms[0].next)], ms[1].mem[0..@intCast(ms[1].next)]));
    return if (jc.enabled) jitStats(&ms[0]).handbacks - was else 0;
}

test "a64 jit: a block whose shared TLB check keeps crossing a page end is compiled again with a check for each access" {
    // Instructions the interpreter runs after a hand-back.
    const rest = [_]u32{0xd503_201f} ** 40; // nop
    const progs = [_][]const u32{
        // A cluster of a block.
        &[_]u32{
            0xf900_00a1, // str x1, [x5]
            0xf900_08a2, // str x2, [x5, #16]
            0xf940_00a3, // ldr x3, [x5]
            0xf940_08a4, // ldr x4, [x5, #16]
        } ++ rest ++ [_]u32{svc},
        // A self-loop's preheader.
        &[_]u32{
            0xf940_00a3, // ldr x3, [x5]
            0xf940_08a4, // ldr x4, [x5, #16]
        } ++ rest ++ [_]u32{
            0x8b03_00c6, // add x6, x6, x3
            0xf100_0400, // subs x0, x0, #1
            0x54ff_ff81 - (rest.len << 5), // b.ne the first ldr
            svc,
        },
        // A loop of two blocks (a region's hoisted check).
        &[_]u32{
            0xf940_00a3, // ldr x3, [x5]
            0xf940_08a4, // ldr x4, [x5, #16]
        } ++ rest ++ [_]u32{
            0x1400_0001, // b the next word
            0x8b03_00c6, // add x6, x6, x3
            0xf100_0400, // subs x0, x0, #1
            0x54ff_ff61 - (rest.len << 5), // b.ne the first ldr
            svc,
        },
    };
    // Hand-backs that reach the limit (at most 64 instructions follow one),
    // and more than it takes.
    const least = jc.span_insns_limit / 64;
    const enough = jc.span_insns_limit / rest.len;
    for (progs) |words| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            m.code(0x10000, words);
            m.mapData(0x40000, 2);
        }
        if (jc.enabled) {
            // Other blocks' young marks or live caps keep every entry of the
            // set: the checks stay as they are, and nothing is compiled again.
            const set = jc.fpCapSet(ms[0].cpu, 0x10000);
            for ([_]jc.FpCap{
                .{ .key = ~@as(u64, 0x7000_0000), .until = 0, .level = 2, .backoff = 0, .narrow = 1 },
                .{ .key = ~@as(u64, 0x7000_0000), .until = 999, .level = 1, .backoff = 0 },
            }) |other| {
                _ = try spanRuns(&ms, 0x40100, 8);
                const was = jitStats(&ms[0]).compiles;
                for (set) |*cap| cap.* = other;
                try t.expect(try spanRuns(&ms, 0x40ff0, 2 * enough) >= 2 * enough);
                try t.expectEqual(was, jitStats(&ms[0]).compiles);
                for (set) |cap| try t.expectEqual(other.key, cap.key);
            }
            // One entry with an old mark is enough, next to live caps.
            set[2] = .{ .key = ~@as(u64, 0x7000_0000), .until = 0, .level = 2, .backoff = 0, .narrow = 1 };
            // (And past the window of the last hand-backs, whose stamp wraps
            // at 2^32.)
            for (&ms) |*m| m.cpu.icount += (1 << 32) + (1 << jc.fp_window_shift);
        }
        // Within a page nothing is handed back once the TLB is filled.
        _ = try spanRuns(&ms, 0x40100, 4);
        const in_page = try spanRuns(&ms, 0x40100, 300);
        if (jc.enabled) try t.expectEqual(@as(u64, 0), in_page);
        // One access on each side of the page end, now and then: too few in
        // any window, and nothing is compiled again.
        const rare = if (jc.enabled) jitStats(&ms[0]).compiles else 0;
        for (0..4) |_| {
            _ = try spanRuns(&ms, 0x40ff0, least / 8);
            for (&ms) |*m| m.cpu.icount += 1 << jc.fp_window_shift;
        }
        if (jc.enabled) try t.expectEqual(rare, jitStats(&ms[0]).compiles);
        // On every pass.
        const crossing = try spanRuns(&ms, 0x40ff0, 2 * enough);
        const compiles = if (jc.enabled) jitStats(&ms[0]).compiles else 0;
        const after = try spanRuns(&ms, 0x40ff0, 600);
        if (jc.enabled) {
            errdefer std.debug.print("{d} words: {d} hand-backs, then {d}\n", .{ words.len, crossing, after });
            try t.expect(crossing >= least and crossing < 2 * enough);
            try t.expect(jc.narrowChecks(ms[0].cpu, 0x10000));
            try t.expectEqual(@as(u64, 0), after);
            try t.expectEqual(compiles, jitStats(&ms[0]).compiles);
        }
        // An access that crosses the end itself is still handed back, and
        // compiles nothing again.
        const own = try spanRuns(&ms, 0x40ffc, 2 * enough);
        if (jc.enabled) {
            try t.expect(own >= 2 * enough);
            try t.expectEqual(compiles, jitStats(&ms[0]).compiles);
        }
    }
}

/// A loop of 4 passes over x20 + 8 * x2 whose op 0, the load, is a window
/// site and whose FADD is behind the FP entry check.
const short_fp_loop = [_]u32{
    0xf862_7a85, // ldr x5, [x20, x2, lsl #3]
    0x8b05_0129, // add x9, x9, x5
    0x1e61_2800, // fadd d0, d0, d1
    0x9100_0442, // add x2, x2, #1
    0xf100_0400, // subs x0, x0, #1
    0x54ff_ff61, // b.ne the ldr
    svc,
};

test "a64 jit: failed FP entry checks at a short loop's window site do not count toward giving it page windows" {
    if (!jc.enabled) return error.SkipZigTest;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    if (!jc.simd_ok or !jc.table_ok) return error.SkipZigTest;
    m.code(0x10000, &short_fp_loop);
    m.mapData(0x40000, 24);
    // Count 4 passes per entry before the compile: no windows, op 0 is a
    // window site (PoolEntry.iv_sites).
    m.cpu.priv.jit.threshold = 100;
    var page: u64 = 0;
    for (0..12) |_| {
        m.regs.pc = 0x10000;
        m.regs.x[0] = 4;
        m.regs.x[2] = 0;
        m.regs.x[20] = 0x40000;
        m.regs.fpcr = 0;
        m.regs.fpsr = c.FPSR_CUMULATIVE;
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(1000));
    }
    const st = jitStats(&m);
    try t.expectEqual(@as(u64, 1), st.compiles);
    try t.expectEqual(@as(u8, 2), st.fp_emit_level);
    try t.expectEqual(@as(u64, 0), jc.ivFields(st, 0x10000) & jc.iv_force);
    // 8 entries whose FP check fails at op 0 (FPSR.UFC clear), each one pass,
    // and 8 whose load misses the TLB at op 0 (a page not touched before),
    // alternating: only the misses count (jc.ivHandBack), 8 of iv_up_limit.
    for (0..16) |i| {
        m.regs.pc = 0x10000;
        m.regs.x[0] = 1;
        m.regs.x[2] = 0;
        m.regs.fpcr = 0;
        if (i % 2 == 0) {
            m.regs.x[20] = 0x40000;
            m.regs.fpsr = c.FPSR_CUMULATIVE & ~c.FPSR_UFC;
        } else {
            page += 1;
            m.regs.x[20] = 0x40000 + 4096 * page;
            m.regs.fpsr = c.FPSR_CUMULATIVE;
        }
        const hb = st.handbacks;
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(1000));
        try t.expectEqual(hb + 1, st.handbacks);
    }
    try t.expectEqual(@as(u64, 0), jc.ivFields(st, 0x10000) & jc.iv_force);
    try t.expectEqual(@as(u64, 1), st.compiles);
    try t.expectEqual(@as(u64, 0), st.frees);
}

test "a64 jit: page-window hand-backs do not lower a module's FP level, and FP and window failures bound its recompiles" {
    if (!jc.enabled) return error.SkipZigTest;
    // Two streams dtlb_n pages apart evict each other's TLB entry at every
    // probe (the windows hand back), and an FADD behind the entry check.
    const words = [_]u32{
        0xf863_7ac6, // ldr x6, [x22, x3, lsl #3]
        0xf863_7ae7, // ldr x7, [x23, x3, lsl #3]
        0x9e67_00e1, // fmov d1, x7
        0x1e61_2800, // fadd d0, d0, d1
        0x8b06_0129, // add x9, x9, x6
        0x9100_0463, // add x3, x3, #1
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ff21, // b.ne the first ldr
        svc,
    };
    const apart: u64 = kwemu.dtlb_n * 4096;
    for ([_]bool{ false, true }) |fp_fails| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| {
            m.code(0x10000, &words);
            m.mapData(0x40000, 2);
            m.mapData(0x40000 + apart, 2);
            for (0..1024) |i| {
                std.mem.writeInt(u64, m.at(0x40000 + 8 * i)[0..8], i *% 7 +% 1, .little);
                std.mem.writeInt(u64, m.at(0x40000 + apart + 8 * i)[0..8], @as(u64, @bitCast(@as(f64, @floatFromInt(i)) * 0.25 + 1.0)), .little);
            }
        }
        // Entries of 900 passes; with fp_fails every third one enters with
        // FPSR.IXC clear, so its FP entry check fails, often enough to step
        // down once.
        for (0..if (fp_fails) 4 * jc.fp_miss_limit else 200) |e| {
            for (&ms) |*m| {
                m.regs.pc = 0x10000;
                m.regs.x[0] = 900;
                m.regs.x[3] = 0;
                m.regs.x[22] = 0x40000;
                m.regs.x[23] = 0x40000 + apart;
                m.regs.fpcr = 0;
                m.regs.fpsr = if (fp_fails and e % 3 == 2) 0 else c.FPSR_CUMULATIVE;
            }
            try t.expectEqual(ms[1].runRef(100_000), ms[0].run(100_000));
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
            try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
        }
        if (!jc.simd_ok or !jc.table_ok) continue;
        const st = jitStats(&ms[0]);
        try t.expect(jc.ivFields(st, 0x10000) & jc.iv_no != 0);
        if (!fp_fails) {
            // Hundreds of window hand-backs, no failed FP check.
            try t.expect(st.handbacks >= jc.iv_miss_limit);
            try t.expectEqual(@as(u8, 2), jc.fpCap(ms[0].cpu, 0x10000));
            try t.expectEqual(@as(u64, 1), st.frees);
        } else {
            try t.expect(jc.fpCap(ms[0].cpu, 0x10000) < 2);
            // One free per step down of the FP level (2 to 1, 1 to 0) and
            // one when the windows go: neither count undoes the other's
            // step, so the loop's module is compiled at most 4 times.
            try t.expect(st.frees <= 3);
        }
    }
}

test "a64 jit: FCMP/FCMPE/FCCMP/FCCMPE NaNs and FZ subnormal interaction" {
    // Compare S/D pairs across qNaN, sNaN, subnormal, normal, zero with FPCR=0 and FPCR_FZ.
    const insns = [_]u32{
        0x1e22_2020, // fcmp s1, s2
        0x1e22_2030, // fcmpe s1, s2
        0x1e20_2028, // fcmp s1, #0.0
        0x1e20_2038, // fcmpe s1, #0.0
        0x1e62_2020, // fcmp d1, d2
        0x1e62_2030, // fcmpe d1, d2
        0x1e22_0425, // fccmp s1, s2, #5, eq
        0x1e22_0435, // fccmpe s1, s2, #5, eq
        0x1e62_0425, // fccmp d1, d2, #5, eq
        0x1e62_0435, // fccmpe d1, d2, #5, eq
    };
    const vals_s = [_]u32{ 0, 1, 0x3f80_0000, 0x7fc0_0001, 0x7f80_0001 };
    const vals_d = [_]u64{ 0, 1, 0x3ff0_0000_0000_0000, 0x7ff8_0000_0000_0001, 0x7ff0_0000_0000_0001 };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    for (insns, 0..) |insn, idx| {
        const dbl = (insn >> 22) & 1 != 0;
        const pc = 0x10000 + @as(u64, @intCast(idx)) * 0x1000;
        m.code(pc, &.{ insn, svc });
        for ([_]u32{ 0, c.FPCR_FZ }) |fpcr| {
            for ([_]u32{ 0, c.Z }) |nzcv| {
                const nvals = if (dbl) vals_d.len else vals_s.len;
                for (0..nvals) |i| for (0..nvals) |j| {
                    m.regs = std.mem.zeroes(@TypeOf(m.regs));
                    m.regs.pc = pc;
                    m.regs.fpcr = fpcr;
                    m.regs.nzcv = nzcv;
                    m.regs.v[1] = if (dbl) vals_d[i] else vals_s[i];
                    m.regs.v[2] = if (dbl) vals_d[j] else vals_s[j];
                    const saved = m.regs;
                    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.runRef(100));
                    const expected = m.regs;
                    m.regs = saved;
                    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
                    try t.expectEqual(expected.nzcv, m.regs.nzcv);
                    try t.expectEqual(expected.fpsr, m.regs.fpsr);
                };
            }
        }
    }
}

/// The low 64 (double) or 32 (single) bits of v are a denormal.
fn fpDenormal(v: u64, dbl: bool) bool {
    return if (dbl) v << 1 >> 53 == 0 and v << 1 != 0 else v << 33 >> 56 == 0 and v << 33 != 0;
}
/// The low 64 (double) or 32 (single) bits of v are a NaN.
fn fpNan(v: u64, dbl: bool) bool {
    return if (dbl) v << 1 > 0xffe0_0000_0000_0000 else v << 33 > 0xff00_0000_0000_0000;
}

test "a64 jit: inline FCMP/FCCMP NaN compares match the interpreter and hand back only FZ denormals" {
    // Executed compares with a NaN operand stay inline (NZCV = 0011; IOC for
    // the E forms or a signalling NaN); with FPCR.FZ a denormal operand hands
    // back, so that the interpreter raises IDC. Single operands carry other
    // bits above bit 31, which the compare must ignore.
    const Insn = struct { w: [6]u32, dbl: bool, zero: bool = false, cond: bool = false };
    const one = struct {
        fn of(w: u32, dbl: bool, zero: bool, cond: bool) Insn {
            return .{ .w = .{ w, svc, 0, 0, 0, 0 }, .dbl = dbl, .zero = zero, .cond = cond };
        }
    }.of;
    const insns = [_]Insn{
        one(0x1e22_2020, false, false, false), // fcmp s1, s2
        one(0x1e22_2030, false, false, false), // fcmpe s1, s2
        one(0x1e20_2028, false, true, false), // fcmp s1, #0.0
        one(0x1e20_2038, false, true, false), // fcmpe s1, #0.0
        one(0x1e62_2020, true, false, false), // fcmp d1, d2
        one(0x1e62_2030, true, false, false), // fcmpe d1, d2
        one(0x1e60_2028, true, true, false), // fcmp d1, #0.0
        one(0x1e60_2038, true, true, false), // fcmpe d1, #0.0
        one(0x1e61_2020, true, false, false), // fcmp d1, d1
        one(0x1e22_0425, false, false, true), // fccmp s1, s2, #5, eq
        one(0x1e22_0435, false, false, true), // fccmpe s1, s2, #5, eq
        one(0x1e62_0425, true, false, true), // fccmp d1, d2, #5, eq
        one(0x1e62_0435, true, false, true), // fccmpe d1, d2, #5, eq
        // fcmp d1, d2; cset x3, vs; fcmpe d2, #0.0; cset x4, hi; mrs x5, nzcv
        .{ .w = .{ 0x1e62_2020, 0x9a9f_77e3, 0x1e60_2058, 0x9a9f_97e4, 0xd53b_4205, svc }, .dbl = true },
    };
    const vals_s = [_]u32{
        0, 0x8000_0000, 1, 0x007f_ffff, 0x0080_0000, 0x3f80_0000, 0xbfc0_0000, 0x7f7f_ffff, // zeros, denormals, normals
        0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7fc1_2345, 0xffc0_0001, // infinities, quiet NaNs
        0x7f80_0001, 0x7fbf_ffff, 0xff80_4321, // signalling NaNs
    };
    const vals_d = [_]u64{
        0,                     0x8000_0000_0000_0000, 1,                     0x000f_ffff_ffff_ffff,
        0x0010_0000_0000_0000, 0x3ff0_0000_0000_0000, 0xbff8_0000_0000_0000, 0x7fef_ffff_ffff_ffff,
        0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff8_0000_0000_0000, 0x7ff8_0000_1234_5678,
        0xfff8_0000_0000_0001, 0x7ff0_0000_0000_0001, 0x7ff7_ffff_ffff_ffff, 0xfff0_0000_8765_4321,
    };
    const hi: u128 = 0x0123_4567_89ab_cdef_0000_0000_0000_0000;
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    var inline_nan: u64 = 0;
    for (insns, 0..) |in, idx| {
        const pc = 0x10000 + @as(u64, @intCast(idx)) * 0x1000;
        for (&ms) |*m| m.code(pc, &in.w);
        const n = if (in.dbl) vals_d.len else vals_s.len;
        for ([_]u32{ 0, c.FPCR_FZ, c.FPCR_FZ | c.FPCR_DN | (1 << c.FPCR_RMODE_SHIFT), 3 << c.FPCR_RMODE_SHIFT }) |fpcr| {
            for ([_]u32{ 0, c.FPSR_IXC | c.FPSR_UFC, c.FPSR_IOC }) |fpsr| {
                for ([_]u32{ 0, c.Z }) |nzcv| {
                    if (nzcv != 0 and !in.cond) continue;
                    for (0..n) |i| for (0..if (in.zero or idx == 8) 1 else n) |j| {
                        const x: u64 = if (in.dbl) vals_d[i] else @as(u64, vals_s[i]) | 0xdead_beef_0000_0000;
                        const y: u64 = if (in.dbl) vals_d[j] else @as(u64, vals_s[j]) | 0x0000_0001_0000_0000;
                        for (&ms) |*m| {
                            m.regs = std.mem.zeroes(@TypeOf(m.regs));
                            m.regs.pc = pc;
                            m.regs.fpcr = fpcr;
                            m.regs.fpsr = fpsr;
                            m.regs.nzcv = nzcv;
                            m.regs.v[1] = hi | x;
                            m.regs.v[2] = hi | y;
                        }
                        const entries, const handbacks = if (jc.enabled) .{ jitStats(&ms[0]).entries, jitStats(&ms[0]).handbacks } else .{ 0, 0 };
                        const et = ms[0].run(100);
                        try t.expectEqual(ms[1].runRef(100), et);
                        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
                        if (!jc.enabled) continue;
                        // A compare runs unless FCCMP's condition (EQ) fails.
                        const runs = !in.cond or nzcv == c.Z;
                        const ym = if (in.zero) 0 else if (idx == 8) x else y;
                        const fz_back = fpcr & c.FPCR_FZ != 0 and (fpDenormal(x, in.dbl) or fpDenormal(ym, in.dbl));
                        const st = jitStats(&ms[0]);
                        try t.expect(st.entries > entries);
                        try t.expectEqual(@as(u64, @intFromBool(runs and fz_back)), st.handbacks - handbacks);
                        if (runs and !fz_back and (fpNan(x, in.dbl) or fpNan(ym, in.dbl))) inline_nan += 1;
                    };
                }
            }
        }
    }
    if (jc.enabled) try t.expect(inline_nan > 1000);
}

test "a64 jit: FP check segments match the interpreter on random runs of loads, .4s FP and ALU ops" {
    // (`-Dkwemu-a64-fuzz=N`: N / 10 rounds of 60 programs, from its seed.)
    const fuzz = @import("kwemu_options").a64_fuzz;
    var prng = std.Random.DefaultPrng.init(0x5e9 +% @import("kwemu_options").a64_fuzz_seed);
    const r = prng.random();
    const edge = [_]u32{
        0,           0x8000_0000, 1,           0x8000_0001, 0x007f_ffff, 0x0080_0000, 0x0100_0000,
        0x2580_0000, 0x25ff_ffff, 0x2600_0000, 0x2600_0001, 0xa600_0000, 0x1f80_0001, 0x3f80_0000,
        0xbf80_0001, 0x7f7f_ffff, 0xff7f_ffff, 0x7f80_0000, 0xff80_0000, 0x7fc0_1234, 0xffa0_0001,
    };
    const lane = struct {
        fn f(q: std.Random, wild: bool) u32 {
            if (wild and q.uintLessThan(u32, 6) == 0) return edge[q.uintLessThan(usize, edge.len)];
            if (q.uintLessThan(u32, 8) == 0) return 0;
            return q.int(u32) & 0x807f_ffff | (100 + q.uintLessThan(u32, 50)) << 23;
        }
    }.f;
    var handed: u64 = 0;
    for (0..if (fuzz != 0) fuzz / 10 + 1 else 30) |_| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        for (&ms) |*m| m.mapData(0x40000, 2); // 0x42000: not mapped
        for (0..60) |p| {
            var words: [44]u32 = undefined;
            const n = 4 + r.uintLessThan(usize, 34);
            for (words[0..n]) |*w| {
                const d = r.uintLessThan(u32, 8);
                const a = r.uintLessThan(u32, 8) << 5;
                const vm = r.uintLessThan(u32, 8) << 16;
                const x = r.uintLessThan(u32, 3) + 1;
                const el = r.uintLessThan(u32, 4);
                const l = (el & 1) << 21 | (el >> 1) << 11;
                w.* = switch (r.uintLessThan(u32, 16)) {
                    0 => 0x3dc0_0000 | r.uintLessThan(u32, 4) << 10 | x << 5 | d, // ldr q, [x, #imm]
                    1 => 0x3cc1_0400 | x << 5 | d, // ldr q, [x], #16
                    2 => 0xad40_0000 | r.uintLessThan(u32, 4) << 15 | x << 5 | ((d + 1) & 7) << 10 | d, // ldp q
                    3 => 0x9100_4000 | x << 5 | x, // add x, x, #16
                    4 => 0x4f80_1000 | l | vm | a | d, // fmla by element
                    5 => 0x4f80_5000 | l | vm | a | d, // fmls by element
                    6, 7 => 0x4f80_9000 | l | vm | a | d, // fmul by element
                    8, 9 => 0x4e20_cc00 | vm | a | d, // fmla
                    10 => 0x4ea0_cc00 | vm | a | d, // fmls
                    11 => 0x6e20_dc00 | vm | a | d, // fmul
                    12, 13 => 0x4e20_d400 | vm | a | d, // fadd
                    14 => 0x4ea0_d400 | vm | a | d, // fsub
                    else => if (r.uintLessThan(u32, 4) == 0) 0x6e20_fc00 | vm | a | d else 0x4e20_dc00 | vm | a | d, // fdiv, fmulx
                };
            }
            // Half of them loop on X0, run in small random slices.
            const loop = p % 2 == 1;
            const len = if (loop) n + 3 else n + 1;
            if (loop) {
                words[n] = 0xf100_0400; // subs x0, x0, #1
                words[n + 1] = 0x5400_0001 | (@as(u32, @truncate(0 -% (n + 1))) & 0x7_ffff) << 5; // b.ne the first
            }
            words[len - 1] = svc;
            const pc = 0x10_0000 + 0x1000 * @as(u64, p);
            for (&ms) |*m| m.code(pc, words[0..len]);
            const all = r.uintLessThan(u32, 3) == 0;
            for (0..8) |round| {
                const wild = round >= 3;
                var regs: c.Regs = .{ .pc = pc, .fpsr = if (all) c.FPSR_CUMULATIVE else c.FPSR_IXC };
                for (1..4) |i| regs.x[i] = 0x40000 + 16 * r.uintLessThan(u64, 0x100) + (if (round & 1 != 0) @as(u64, 0xf00) else 0) + (if (round == 7) @as(u64, 0x1008) else 0);
                for (0..8) |i| regs.v[i] = @bitCast([4]u32{ lane(r, wild), lane(r, wild), lane(r, wild), lane(r, wild) });
                for (0..2) |pg| for (0..1024) |i| {
                    const v = lane(r, wild);
                    for (&ms) |*m| std.mem.writeInt(u32, m.at(0x40000 + 4096 * pg)[4 * i ..][0..4], v, .little);
                };
                regs.x[0] = 1 + r.uintLessThan(u64, 12);
                for (&ms) |*m| m.regs = regs;
                errdefer std.debug.print("program {d} round {d}: {any}\n", .{ p, round, words[0..len] });
                while (true) {
                    const budget: u64 = if (loop) 1 + r.uintLessThan(u64, 150) else 1000;
                    const et = ms[0].run(budget);
                    const er = ms[1].runRef(budget);
                    try t.expectEqual(er, et);
                    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount);
                    try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
                    if (er != mach.EV_BUDGET) break;
                }
            }
        }
        if (jc.enabled) handed += jitStats(&ms[0]).handbacks;
    }
    if (jc.enabled and jc.simd_ok) try t.expect(handed != 0);
}

test "a64 jit: a block whose FP check segment keeps failing is compiled again once and calls the interpreter for its results" {
    if (!jc.enabled) return error.SkipZigTest;
    const words = [_]u32{
        0x4e2c_cd6e, // fmla v14.4s, v11.4s, v12.4s
        0x4e2e_d5cd, // fadd v13.4s, v14.4s, v14.4s
        0x6e2c_ddb0, // fmul v16.4s, v13.4s, v12.4s
        svc,
    };
    // A NaN, and a factor below 2^-51 whose result passes its own check.
    for ([_]f32{ std.math.nan(f32), 0x1p-60 }, 0..) |bad, i| {
        var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
        defer for (&ms) |*m| m.deinit();
        if (!jc.simd_ok or !jc.fma_ok or !jc.table_ok) return error.SkipZigTest;
        for (&ms) |*m| m.code(0x10000, &words);
        const st = jitStats(&ms[0]);
        for (0..4 * jc.fp_miss_limit) |_| {
            for (&ms) |*m| {
                m.regs.pc = 0x10000;
                m.regs.fpcr = 0;
                m.regs.fpsr = c.FPSR_IXC;
                m.regs.v[11] = @bitCast([4]f32{ 1.5, bad, 1.5, 1.5 });
                m.regs.v[12] = splat4(2.0);
                m.regs.v[14] = splat4(1.0);
            }
            try t.expectEqual(ms[1].runRef(100), ms[0].run(100));
            try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
            if (st.fp_emit_level == 0) break; // module format v2 takes no level
        }
        if (st.fp_emit_level == 0) return;
        errdefer std.debug.print("case {d}: {d} hand-backs, {d} compiles\n", .{ i, st.handbacks, st.compiles });
        try t.expect(jc.fpCalls(ms[0].cpu, 0x10000));
        try t.expectEqual(@as(u8, 1), st.fp_emit_level);
        try t.expectEqual(@as(u64, jc.fp_miss_limit), st.handbacks);
        try t.expectEqual(@as(u64, 2), st.compiles);
        try t.expectEqual(@as(u32, 0), st.miss_op);
    }
}

test "a64 jit: a fault inside an FP check segment counts for the access that faulted" {
    if (!jc.enabled) return error.SkipZigTest;
    // Too short a loop for page windows, so its loads are window sites. They
    // are in a segment that starts one op before them. (A load into V
    // registers that only misses the TLB runs on.)
    const words = [_]u32{
        0x9100_0442, // add x2, x2, #1
        0x3dc0_0281, // ldr q1, [x20]
        0x3dc0_0682, // ldr q2, [x20, #16]
        0x4e22_d420, // fadd v0.4s, v1.4s, v2.4s
        0x4e22_d400, // fadd v0.4s, v0.4s, v2.4s
        0x4e21_d400, // fadd v0.4s, v0.4s, v1.4s
        0x9100_8294, // add x20, x20, #32
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ff01, // b.ne the first add
        svc,
    };
    var ms = [2]Machine{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();
    if (!jc.simd_ok or !jc.table_ok) return error.SkipZigTest;
    const miss = jc.iv_up_limit - 1;
    for (&ms) |*m| {
        m.code(0x10000, &words);
        m.mapData(0x40000, 1);
    }
    ms[0].cpu.priv.jit.threshold = 100;
    const st = jitStats(&ms[0]);
    // 12 entries of 4 passes compile it; then no page is mapped.
    for (0..12 + miss) |i| {
        for (&ms) |*m| {
            m.regs.pc = 0x10000;
            m.regs.x[0] = if (i < 12) 4 else 1;
            m.regs.x[2] = 0;
            m.regs.x[20] = @as(u64, if (i < 12) 0x40000 else 0x80000);
            m.regs.fpcr = 0;
            m.regs.fpsr = c.FPSR_CUMULATIVE;
        }
        const hb = st.handbacks;
        const er = ms[1].runRef(1000);
        try t.expectEqual(@as(u32, if (i < 12) mach.EV_SYSCALL else mach.EV_FAULT), er);
        try t.expectEqual(er, ms[0].run(1000));
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&ms[0].regs), std.mem.asBytes(&ms[1].regs)));
        if (st.fp_emit_level == 0 and i >= 12) return; // module format v2 takes no level
        if (i >= 12) try t.expectEqual(hb + 1, st.handbacks);
    }
    const p = for (ms[0].cpu.blocks()) |*blk| {
        if (blk.pc == 0x10000 and jc.slotOf(blk) != 0) break &jc.pool(ms[0].cpu)[jc.slotOf(blk) - 1];
    } else return error.TestUnexpectedResult;
    try t.expectEqual(@as(u64, 2), p.iv_sites & 3); // the ldr, not the add
    try t.expectEqual(@as(u8, miss), p.iv_up);
    try t.expectEqual(@as(u32, 0), st.miss_op);
}

test "a64 jit: cap_relocatable emits byte-for-byte identical modules across CPU addresses" {
    if (!jc.enabled) return error.SkipZigTest;
    // Self-loop with loads/stores (exercises tlbTag/tlbAddend/tlbCheck) plus a
    // two-page region (exercises checkedEntry + cross-page branch + loads/stores).
    const loop_words = [_]u32{
        0xf940_0282, // ldr x2, [x20]
        0x8b02_0021, // add x1, x1, x2
        0xf900_0681, // str x1, [x20, #8]
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ff81, // b.ne loop
        svc,
    };
    const rg_p0 = [_]u32{
        0xf940_0282, // ldr x2, [x20]
        0x9100_0442, // add x2, x2, #1
        0xf900_0282, // str x2, [x20]
        b(0x12000 + 12, 0x13000),
    };
    const rg_p1 = [_]u32{
        0xf940_0683, // ldr x3, [x20, #8]
        0x8b03_0042, // add x2, x2, x3
        0xf900_0682, // str x2, [x20, #8]
        svc,
    };

    var m1 = try Machine.init(t.allocator);
    defer m1.deinit();
    var m2 = try Machine.init(t.allocator);
    defer m2.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    try t.expect(@intFromPtr(m1.cpu) != @intFromPtr(m2.cpu));

    for ([_]*Machine{ &m1, &m2, &ref }) |m| {
        m.code(0x10000, &loop_words);
        m.code(0x12000, &rg_p0);
        m.code(0x13000, &rg_p1);
        m.mapData(0x40000, 1);
        std.mem.writeInt(u64, m.at(0x40000)[0..8], 0x1234_5678, .little);
        std.mem.writeInt(u64, m.at(0x40000)[8..16], 0x100, .little);
    }

    const host_caps = m1.cpu.priv.jit.caps;
    var mod1_buf: [jc.buf_size]u8 = undefined;
    // 1. Self-loop compiled & executed on both CPUs with cap_relocatable.
    // Free m1's slots before m2 compiles: both CPUs share the host's stub table.
    m1.cpu.priv.jit.caps = host_caps | jc.cap_relocatable;
    m1.cpu.priv.jit.max_bytes = 0;
    m1.regs.pc = 0x10000;
    m1.regs.x[0] = 20;
    m1.regs.x[1] = 7;
    m1.regs.x[20] = 0x40000;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m1.run(500));
    try t.expect(m1.cpu.priv.jit.compiles > 0);
    try t.expectEqual(@as(u64, 0), m1.cpu.priv.jit.fails);
    const loop_len1 = m1.cpu.priv.jit.max_bytes;
    @memcpy(mod1_buf[0..loop_len1], m1.cpu.priv.jit.buf[0..loop_len1]);
    m1.cpu.resetCache();

    m2.cpu.priv.jit.caps = host_caps | jc.cap_relocatable;
    m2.cpu.priv.jit.max_bytes = 0;
    m2.regs.pc = 0x10000;
    m2.regs.x[0] = 20;
    m2.regs.x[1] = 7;
    m2.regs.x[20] = 0x40000;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m2.run(500));
    try t.expect(m2.cpu.priv.jit.compiles > 0);
    try t.expectEqual(@as(u64, 0), m2.cpu.priv.jit.fails);

    ref.regs.pc = 0x10000;
    ref.regs.x[0] = 20;
    ref.regs.x[1] = 7;
    ref.regs.x[20] = 0x40000;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(500));
    try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m1.regs));
    try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m2.regs));
    try t.expectEqualSlices(u8, ref.at(0x40000)[0..16], m1.at(0x40000)[0..16]);
    try t.expectEqualSlices(u8, ref.at(0x40000)[0..16], m2.at(0x40000)[0..16]);
    try t.expectEqualSlices(u8, mod1_buf[0..loop_len1], m2.cpu.priv.jit.buf[0..m2.cpu.priv.jit.max_bytes]);
    m2.cpu.resetCache();

    // 2. Two-page region compiled & executed on both CPUs with cap_relocatable.
    m1.cpu.priv.jit.caps = host_caps | jc.cap_relocatable;
    m1.cpu.priv.jit.max_bytes = 0;
    _ = try m1.cpu.lookupIn(tier.Blocks, 0x13000);
    m1.regs.pc = 0x12000;
    m1.regs.x[20] = 0x40000;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m1.run(100));
    const rg_len1 = m1.cpu.priv.jit.max_bytes;
    @memcpy(mod1_buf[0..rg_len1], m1.cpu.priv.jit.buf[0..rg_len1]);
    m1.cpu.resetCache();

    m2.cpu.priv.jit.caps = host_caps | jc.cap_relocatable;
    m2.cpu.priv.jit.max_bytes = 0;
    _ = try m2.cpu.lookupIn(tier.Blocks, 0x13000);
    m2.regs.pc = 0x12000;
    m2.regs.x[20] = 0x40000;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m2.run(100));
    ref.regs.pc = 0x12000;
    ref.regs.x[20] = 0x40000;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(100));
    try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m1.regs));
    try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m2.regs));
    try t.expectEqualSlices(u8, mod1_buf[0..rg_len1], m2.cpu.priv.jit.buf[0..m2.cpu.priv.jit.max_bytes]);
    m2.cpu.resetCache();

    // 3. Direct emitModule check for BOTH mem64 and mem32 (hasPtrs + chain) paths:
    // relocatable must produce identical bytes; non-relocatable differs when cpu < 2 GiB.
    const b1 = try m1.cpu.lookupIn(tier.Blocks, 0x10000);
    const b2 = try m2.cpu.lookupIn(tier.Blocks, 0x10000);
    for ([_]bool{ false, true }) |mem32| {
        const base_c = (host_caps & ~(jc.cap_mem32 | jc.cap_relocatable)) | (if (mem32) jc.cap_mem32 else 0);
        m1.cpu.priv.jit.caps = base_c | jc.cap_relocatable;
        m2.cpu.priv.jit.caps = base_c | jc.cap_relocatable;
        m1.cpu.priv.jit.chain = true;
        m2.cpu.priv.jit.chain = true;
        var lim1: usize = b1.n;
        var lim2: usize = b2.n;
        const len1 = try emit.C.emitModule(m1.cpu, b1, null, &lim1);
        const len2 = try emit.C.emitModule(m2.cpu, b2, null, &lim2);
        try t.expectEqualSlices(u8, m1.cpu.priv.jit.buf[0..len1], m2.cpu.priv.jit.buf[0..len2]);

        // Without cap_relocatable, baked cpu address differs (when below 2 GiB).
        if (@intFromPtr(m1.cpu) + @max(jc.tlb_r_off, jc.tlb_w_off) + 8 < (1 << 31) and
            @intFromPtr(m2.cpu) + @max(jc.tlb_r_off, jc.tlb_w_off) + 8 < (1 << 31))
        {
            m1.cpu.priv.jit.caps = base_c;
            m2.cpu.priv.jit.caps = base_c;
            lim1 = b1.n;
            lim2 = b2.n;
            const nlen1 = try emit.C.emitModule(m1.cpu, b1, null, &lim1);
            const nlen2 = try emit.C.emitModule(m2.cpu, b2, null, &lim2);
            try t.expect(!std.mem.eql(u8, m1.cpu.priv.jit.buf[0..nlen1], m2.cpu.priv.jit.buf[0..nlen2]));
        }
    }
}

test "a64 jit: cap_no_branch_hint omits metadata.code.branch_hint and executes identically" {
    if (!jc.enabled) return error.SkipZigTest;
    const words = [_]u32{
        0xf940_0282, // ldr x2, [x20]
        0x8b02_0021, // add x1, x1, x2
        0xf900_0681, // str x1, [x20, #8]
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ff81, // b.ne loop
        svc,
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    for ([_]*Machine{ &m, &ref }) |x| {
        x.code(0x10000, &words);
        x.mapData(0x40000, 1);
        std.mem.writeInt(u64, x.at(0x40000)[0..8], 0x55, .little);
    }

    const st = &m.cpu.priv.jit;
    const host_caps = st.caps;

    // Without cap_no_branch_hint, the custom section is present.
    st.caps = host_caps & ~jc.cap_no_branch_hint;
    st.max_bytes = 0;
    const blk = try m.cpu.lookupIn(tier.Blocks, 0x10000);
    var lim: usize = blk.n;
    const with_len = try emit.C.emitModule(m.cpu, blk, null, &lim);
    try t.expect(std.mem.indexOf(u8, st.buf[0..with_len], "metadata.code.branch_hint") != null);

    // With cap_no_branch_hint, the custom section is omitted and execution matches ref.
    m.cpu.resetCache();
    st.caps = host_caps | jc.cap_no_branch_hint;
    st.max_bytes = 0;
    m.regs.pc = 0x10000;
    m.regs.x[0] = 16;
    m.regs.x[1] = 3;
    m.regs.x[20] = 0x40000;
    ref.regs.pc = 0x10000;
    ref.regs.x[0] = 16;
    ref.regs.x[1] = 3;
    ref.regs.x[20] = 0x40000;

    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(500));
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(500));
    try t.expect(st.compiles > 0);
    try t.expectEqual(@as(u64, 0), st.fails);
    const em: *const emit.Emit = @ptrCast(&m.cpu.priv.emit);
    try t.expectEqual(@as(usize, 0), em.nhints);
    try t.expectEqual(@as(usize, 0), em.hint_len);
    try t.expect(std.mem.indexOf(u8, st.buf[0..st.max_bytes], "metadata.code.branch_hint") == null);
    try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    try t.expectEqualSlices(u8, ref.at(0x40000)[0..16], m.at(0x40000)[0..16]);
}

test "a64 jit: cap_fast_jit lowers threshold, caps regions, compacts locals, and runs without optional features" {
    if (!jc.enabled) return error.SkipZigTest;
    const saved_table = jc.table_ok;
    const saved_simd = jc.simd_ok;
    const saved_fma = jc.fma_ok;
    defer {
        jc.table_ok = saved_table;
        jc.simd_ok = saved_simd;
        jc.fma_ok = saved_fma;
    }

    // 7-instruction loop: load, umulh (soft path without cap_wide_mul), add,
    // fadd (scalar fallback without cap_simd/cap_fma), store, subs, b.ne.
    const words = [_]u32{
        0xf940_0283, // ldr x3, [x20]
        0x9bc3_7c24, // umulh x4, x1, x3
        0x8b04_0021, // add x1, x1, x4
        0x1e61_2800, // fadd d0, d0, d1
        0xf900_0681, // str x1, [x20, #8]
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ff41, // b.ne loop
        svc,
    };

    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    for ([_]*Machine{ &m, &ref }) |x| {
        x.code(0x10000, &words);
        x.mapData(0x40000, 1);
        std.mem.writeInt(u64, x.at(0x40000)[0..8], 0x9e37_79b9_7f4a_7c15, .little);
    }

    const st = &m.cpu.priv.jit;
    const fast_caps = (st.caps & jc.cap_mem32) | jc.cap_available | jc.cap_table | jc.cap_fast_jit | jc.cap_no_branch_hint;
    const base_default: u32 = @import("kwemu_options").jit_threshold;
    const expected_fast: u32 = @max(@as(u32, 1), base_default >> 2);

    jc.applyCaps(m.cpu, fast_caps);
    try t.expectEqual(expected_fast, st.threshold);
    try t.expect(st.threshold < base_default);
    try t.expectEqual(jc.fast_jit_max_members, st.region_max);
    try t.expect(st.region_max < jc.max_members);
    try t.expect(!jc.simd_ok);
    try t.expect(!jc.fma_ok);
    jc.costShift(st, 2);
    try t.expectEqual(expected_fast << 1, st.threshold);
    jc.applyCaps(m.cpu, fast_caps);

    // Demand-driven local compaction check: small loop declares only live regs
    // + minimal scratch locals (0 unused i32 / v128 locals).
    const blk = try m.cpu.lookupIn(tier.Blocks, 0x10000);
    var lim: usize = blk.n;
    st.caps = fast_caps;
    _ = try emit.C.emitModule(m.cpu, blk, null, &lim);
    const em: *const emit.Emit = @ptrCast(&m.cpu.priv.emit);
    try t.expect(em.x.lm.n_i64 <= 36);
    try t.expectEqual(@as(u16, 0), em.x.lm.n_i32);
    try t.expectEqual(@as(u16, 0), em.x.lm.n_v128);

    // Execute below lowered threshold: stays interpreted (0 compiles).
    m.cpu.resetCache();
    jc.applyCaps(m.cpu, fast_caps);
    st.max_bytes = 0;
    const init_d0: u128 = @as(u64, @bitCast(@as(f64, 1.5)));
    const init_d1: u128 = @as(u64, @bitCast(@as(f64, 0.25)));
    for ([_]*Machine{ &m, &ref }) |x| {
        x.regs.pc = 0x10000;
        x.regs.x[0] = 1000; // 7,000 insns < 32,768
        x.regs.x[1] = 0xdead_beef_cafe_babe;
        x.regs.x[20] = 0x40000;
        x.regs.v[0] = init_d0;
        x.regs.v[1] = init_d1;
    }
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100_000));
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(100_000));
    try t.expectEqual(@as(u64, 0), st.compiles);
    try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));

    // Cross lowered threshold (32,768) while staying well below default (131,072):
    // must compile and execute cleanly without SIMD/FMA/tail/wide_mul/branch-hints.
    for ([_]*Machine{ &m, &ref }) |x| {
        x.regs.pc = 0x10000;
        x.regs.x[0] = 5000; // +35,000 insns => 42,000 total (> 32,768, < 131,072)
    }
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200_000));
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(200_000));
    try t.expect(st.compiles > 0);
    try t.expect(st.entries > 0);
    try t.expectEqual(@as(u64, 0), st.fails);
    try t.expect(!em.simd and !em.wide_mul and !em.tail and em.fast_jit and em.no_branch_hint);
    try t.expectEqual(@as(u16, 0), em.x.lm.n_v128);
    try t.expect(std.mem.indexOf(u8, st.buf[0..st.max_bytes], "metadata.code.branch_hint") == null);
    try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    try t.expectEqualSlices(u8, ref.at(0x40000)[0..16], m.at(0x40000)[0..16]);
}

test "a64 jit: lazy flags across memory ops stay exact on TLB hit, miss, and fault" {
    if (!jc.enabled) return error.SkipZigTest;
    // CMP sets flags, followed by LDR + STR (which may miss TLB or fault) and B.NE/CSEL.
    // Both 64-bit and 32-bit flag producers are exercised, including when LDR overwrites
    // an operand of CMP and when LDR faults mid-block.
    const words = [_]u32{
        0xf100_0400, // subs x0, x0, #1
        0xf940_0282, // ldr x2, [x20]
        0xf900_0682, // str x2, [x20, #8]
        0x7100_1043, // subs w3, w2, #4
        0xf940_0282, // ldr x2, [x20] (overwrites x2 while w3 flags live!)
        0x9a83_1084, // csel x4, x4, x3, ne
        0x54ff_ff41, // b.ne loop (tests w3 flags after ldr!)
        svc,
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    for ([_]*Machine{ &m, &ref }) |x| {
        x.code(0x10000, &words);
        x.mapData(0x40000, 1);
    }

    // 1. Normal execution (TLB cold -> miss handBack -> warm TLB hits) across varying flags.
    for ([_]u64{ 0, 3, 4, 5, 0xffff_ffff }) |val| {
        for ([_]*Machine{ &m, &ref }) |x| {
            std.mem.writeInt(u64, x.at(0x40000)[0..8], val, .little);
            x.regs.pc = 0x10000;
            x.regs.x[0] = 5;
            x.regs.x[2] = 0;
            x.regs.x[3] = 0;
            x.regs.x[4] = 99;
            x.regs.x[20] = 0x40000;
            x.regs.nzcv = 0;
        }
        const want: u32 = if (val == 4) mach.EV_SYSCALL else mach.EV_BUDGET;
        try t.expectEqual(want, m.run(500));
        try t.expectEqual(want, ref.runRef(500));
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
        try t.expectEqualSlices(u8, ref.at(0x40000)[0..16], m.at(0x40000)[0..16]);
    }

    // 2. Fault mid-block right after `subs x0, x0, #1` -> NZCV MUST be exact at the fault!
    for ([_]*Machine{ &m, &ref }) |x| {
        x.regs.pc = 0x10000;
        x.regs.x[0] = 1; // subs x0, x0, #1 -> Z=1, C=1 (NZCV = 0x60000000)
        x.regs.x[20] = 0x80000; // unmapped -> faults at ldr x2, [x20]
        x.regs.nzcv = 0;
    }
    try t.expectEqual(@as(u32, mach.EV_FAULT), m.run(100));
    try t.expectEqual(@as(u32, mach.EV_FAULT), ref.runRef(100));
    try t.expectEqual(@as(u32, 0x6000_0000), m.regs.nzcv);
    try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
}

test "a64 jit: 16 live i32 IR temps and local.tee forwarding match reference" {
    if (!jc.enabled) return error.SkipZigTest;
    // Build a block with >= 16 simultaneously live multi-use 32-bit SSA temps
    // (regression test for u4 bit+1 overflow in simulateIrLocals) plus multi-use
    // chains that exercise `local.tee` stack-top forwarding and W32 narrowing.
    const words = [_]u32{
        // 16 distinct multi-use w32 temps (w1..w16 = w0 + k), each used twice below
        0x1100_0401, // add w1, w0, #1
        0x1100_0802, // add w2, w0, #2
        0x1100_0c03, // add w3, w0, #3
        0x1100_1004, // add w4, w0, #4
        0x1100_1405, // add w5, w0, #5
        0x1100_1806, // add w6, w0, #6
        0x1100_1c07, // add w7, w0, #7
        0x1100_2008, // add w8, w0, #8
        0x1100_2409, // add w9, w0, #9
        0x1100_280a, // add w10, w0, #10
        0x1100_2c0b, // add w11, w0, #11
        0x1100_300c, // add w12, w0, #12
        0x1100_340d, // add w13, w0, #13
        0x1100_380e, // add w14, w0, #14
        0x1100_3c0f, // add w15, w0, #15
        0x1100_4010, // add w16, w0, #16
        // Combine all 16 in reverse so all 16 stay live simultaneously
        0x0b10_01e0, // add w0, w15, w16
        0x0b0e_0000, // add w0, w0, w14
        0x0b0d_0000, // add w0, w0, w13
        0x0b0c_0000, // add w0, w0, w12
        0x0b0b_0000, // add w0, w0, w11
        0x0b0a_0000, // add w0, w0, w10
        0x0b09_0000, // add w0, w0, w9
        0x0b08_0000, // add w0, w0, w8
        0x0b07_0000, // add w0, w0, w7
        0x0b06_0000, // add w0, w0, w6
        0x0b05_0000, // add w0, w0, w5
        0x0b04_0000, // add w0, w0, w4
        0x0b03_0000, // add w0, w0, w3
        0x0b02_0000, // add w0, w0, w2
        0x0b01_0000, // add w0, w0, w1
        // Second uses + flags + csel + sext32_64 + cmp-zero
        0x6b01_0011, // subs w17, w0, w1
        0x1a90_1220, // csel w0, w17, w16, ne
        0x9340_7c12, // sxtw x18, w0
        0xeb1f_025f, // cmp x18, xzr
        0x9a81_0240, // csel x0, x18, x1, eq
        svc,
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    for ([_]*Machine{ &m, &ref }) |x| {
        x.code(0x10000, &words);
    }
    for ([_]u64{ 0, 1, 0x7fff_ffff, 0xffff_fffe, 0x1234_5678 }) |seed| {
        for ([_]*Machine{ &m, &ref }) |x| {
            x.regs.pc = 0x10000;
            x.regs.x[0] = seed;
            x.regs.nzcv = 0;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(200));
        try t.expectEqual(@as(u64, 0), jitStats(&m).fails);
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    }
}

test "a64 jit: op_wmask sinking across loads/stores and const-b NZCV packing match reference" {
    if (!jc.enabled) return error.SkipZigTest;
    // Exercises:
    //  - get_x(x1) & coalesced x5 surviving across `ldr x2, [x20]` + `str x2, [x20, #8]`
    //  - clobbered get_x(x2) NOT sinking past `ldr x2, [x20]`
    //  - 64-bit & 32-bit ADDS/SUBS with k=0, k=1, k=4095, k=minInt/maxInt boundaries
    const words = [_]u32{
        0x9100_0425, // add x5, x1, #1        (coalesced into x5, read after ldr/str)
        0x8b02_0026, // add x6, x1, x2        (reads x2 BEFORE ldr overwrites x2!)
        0xf940_0282, // ldr x2, [x20]         (clobbers x2 only)
        0xf900_0682, // str x2, [x20, #8]     (clobbers no X regs)
        0x8b05_0047, // add x7, x2, x5        (uses post-ldr x2 + pre-ldr x5)
        0x8b06_0028, // add x8, x1, x6        (uses pre-ldr x1 + x6)
        // 64-bit SUBS/ADDS constant-b NZCV packing (MRS NZCV forces pack_nzcv!)
        0xf100_0409, // subs x9, x0, #1
        0xd53b_420a, // mrs x10, nzcv
        0xb100_040b, // adds x11, x0, #1
        0xd53b_420c, // mrs x12, nzcv
        0xf100_000d, // subs x13, x0, #0
        0xd53b_420e, // mrs x14, nzcv
        // 32-bit SUBS/ADDS constant-b NZCV packing
        0x7100_040f, // subs w15, w0, #1
        0xd53b_4210, // mrs x16, nzcv
        0x3100_0411, // adds w17, w0, #1
        0xd53b_4212, // mrs x18, nzcv
        0x7100_0013, // subs w19, w0, #0
        0xd53b_4214, // mrs x21, nzcv
        svc,
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    for ([_]*Machine{ &m, &ref }) |x| {
        x.code(0x10000, &words);
        x.mapData(0x40000, 1);
        std.mem.writeInt(u64, x.at(0x40000)[0..8], 0xdead_beef_cafe_babe, .little);
    }
    const edge_vals = [_]u64{
        0,
        1,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        0xffff_ffff_ffff_ffff,
    };
    for (edge_vals) |x0| {
        for ([_]*Machine{ &m, &ref }) |x| {
            x.regs.pc = 0x10000;
            x.regs.x[0] = x0;
            x.regs.x[1] = 0x1122_3344_5566_7788;
            x.regs.x[2] = 0x0000_0000_0000_0042;
            x.regs.x[20] = 0x40000;
            x.regs.nzcv = 0;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(200));
        try t.expectEqual(@as(u64, 0), jitStats(&m).fails);
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
        try t.expectEqualSlices(u8, ref.at(0x40000)[0..16], m.at(0x40000)[0..16]);
    }
}

test "a64 jit: RBIT+CLZ fuses to native ctz and rev1/ubfm/div32 match reference" {
    if (!jc.enabled) return error.SkipZigTest;
    const words = [_]u32{
        0xdac0_0001, // rbit x1, x0
        0xdac0_1022, // clz  x2, x1   -> fuses to i64.ctz(x0)
        0x5ac0_0003, // rbit w3, w0
        0x5ac0_1064, // clz  w4, w3   -> fuses to i32.ctz(w0)
        0xdac0_0c05, // rev  x5, x0   (exercises swap64Top)
        0x5ac0_0806, // rev  w6, w0
        0xdac0_0407, // rev16 x7, x0
        0x5300_1c08, // uxtb w8, w0   (ubfm mask)
        0x5308_3c09, // ubfx w9, w0, #8, #8
        0xd344_2c0a, // ubfx x10, x0, #4, #8
        0x1ac1_080b, // udiv w11, w0, w1  (uses cm.l_e32 on mem32)
        0x1ac1_0c0c, // sdiv w12, w0, w1
        0x7100_040d, // subs w13, w0, #1
        0x1a82_61ae, // csel w14, w13, w2, vs
        0x3100_040f, // adds w15, w0, #1
        0x1a82_c1f0, // csel w16, w15, w2, gt
        svc,
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    for ([_]*Machine{ &m, &ref }) |x| {
        x.code(0x10000, &words);
    }
    const cases = [_][2]u64{
        .{ 0, 0 },
        .{ 1, 1 },
        .{ 0x8000_0000, 0xffff_ffff }, // INT32_MIN / -1 in sdiv w!
        .{ 0x0000_0001_0000_0000, 3 },
        .{ 0x8000_0000_0000_0000, 7 },
        .{ 0x1234_5678_9abc_def0, 13 },
        .{ 0xffff_ffff_ffff_ffff, 0xffff_ffff },
    };
    for (cases) |pair| {
        for ([_]*Machine{ &m, &ref }) |x| {
            x.regs.pc = 0x10000;
            x.regs.x[0] = pair[0];
            x.regs.x[1] = pair[1];
            x.regs.nzcv = 0;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(200));
        try t.expectEqual(@as(u64, 0), jitStats(&m).fails);
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    }
}

test "a64 jit: v2 intra-cluster single_dead lazy flags and cbnz/tbnz inversion match reference" {
    if (!jc.enabled) return error.SkipZigTest;
    // Block 0 (0x10000): subs x0, x0, #1; cbnz w0, 0x1000c; b 0x10018
    // Block 1 (0x1000c): subs x2, x2, #1 (headDead, 1 pred from Block 0!); tbnz w2, #0, 0x10000; b 0x10000
    // Block 2 (0x10018): ret (tests RET present in region with v2 single_dead!)
    // Block 3 (0x1001c): svc (return target of x30)
    const words = [_]u32{
        0xf100_0400, // 0x10000: subs x0, x0, #1
        0x3500_0040, // 0x10004: cbnz w0, +8 -> 0x1000c
        0x1400_0004, // 0x10008: b +16 -> 0x10018
        0xf100_0442, // 0x1000c: subs x2, x2, #1
        0x3707_ffa2, // 0x10010: tbnz w2, #0, -16 -> 0x10000
        0x17ff_fffa, // 0x10014: b -24 -> 0x10000
        0xd65f_03c0, // 0x10018: ret
        svc, //         0x1001c: svc
    };
    var budgets: [26]u64 = undefined;
    for (0..25) |i| budgets[i] = i + 1;
    budgets[25] = 500;
    for (budgets) |budget| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var ref = try Machine.init(t.allocator);
        defer ref.deinit();
        for ([_]*Machine{ &m, &ref }) |x| {
            x.code(0x10000, &words);
            x.regs.pc = 0x10000;
            x.regs.x[0] = 7;
            x.regs.x[2] = 15;
            x.regs.x[30] = 0x1001c;
            x.regs.nzcv = 0;
            if (jc.enabled) x.cpu.priv.jit.grow_threshold = 1;
        }
        const kt = m.run(budget);
        const kr = ref.runRef(budget);
        try t.expectEqual(kr, kt);
        try t.expectEqual(ref.cpu.icount, m.cpu.icount);
        try t.expectEqual(@as(u64, 0), jitStats(&m).fails);
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    }
}

test "a64 jit: v4 post-load 8/16/32 zmask, tbz/tbnz sign bits, and alu.sync native i32 flags match reference" {
    if (!jc.enabled) return error.SkipZigTest;
    // Exercises:
    //  - LDRB/LDRH/LDR W post-load zmask -> UXTB/UXTH/SXTW/MOV W/CMP W elimination
    //  - TBZ/TBNZ bit 31 and bit 63 sign-bit lowering + CBNZ X
    //  - Cold TLB-miss handBack calling `alu.sync` (native i32 materialise + constOverflowBool)
    const words = [_]u32{
        0x3940_0280, // 0x10000: ldrb w0, [x20]         (zmask = 0xff)
        0x5300_1c01, // 0x10004: uxtb w1, w0            (eliminated!)
        0x9340_7c02, // 0x10008: sxtw x2, w0            (eliminated!)
        0x7940_0683, // 0x1000c: ldrh w3, [x20, #2]     (zmask = 0xffff)
        0x5300_3c64, // 0x10010: uxth w4, w3            (eliminated!)
        0xb940_0685, // 0x10014: ldr  w5, [x20, #4]     (zmask = 0xffffffff)
        0x2a05_03e6, // 0x10018: mov  w6, w5            (zext32(wrap32) eliminated!)
        0x7100_04a7, // 0x1001c: subs w7, w5, #1        (lazy flags across ldr below -> alu.sync on miss/fault!)
        0xf940_0688, // 0x10020: ldr  x8, [x20, #8]
        0x9a86_60e9, // 0x10024: csel x9, x7, x6, vs    (tests V from subs w5, #1)
        0xf100_050a, // 0x10028: subs x10, x8, #1       (64-bit const overflow across ldr!)
        0xf940_028b, // 0x1002c: ldr  x11, [x20]
        0x37f8_0065, // 0x10030: tbnz w5, #31, +12 -> 0x1003c
        0xb6f8_0048, // 0x10034: tbz  x8, #63, +8  -> 0x1003c
        0x9100_054a, // 0x10038: add  x10, x10, #1
        0xb500_004c, // 0x1003c: cbnz x12, +8 -> 0x10044
        0x9100_0529, // 0x10040: add  x9, x9, #1
        svc, //         0x10044: svc
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    for ([_]*Machine{ &m, &ref }) |x| {
        x.code(0x10000, &words);
        x.mapData(0x40000, 1);
    }
    const cases = [_]struct { w5: u32, x8: u64, x12: u64 }{
        .{ .w5 = 0x8000_0000, .x8 = 0x8000_0000_0000_0000, .x12 = 0 },
        .{ .w5 = 0x7fff_ffff, .x8 = 0x7fff_ffff_ffff_ffff, .x12 = 1 },
        .{ .w5 = 0, .x8 = 0, .x12 = 0 },
        .{ .w5 = 0xffff_ffff, .x8 = 0xffff_ffff_ffff_ffff, .x12 = 42 },
    };
    for (cases) |tc| {
        for ([_]*Machine{ &m, &ref }) |x| {
            x.at(0x40000)[0] = 0xab;
            std.mem.writeInt(u16, x.at(0x40000)[2..4], 0xcdef, .little);
            std.mem.writeInt(u32, x.at(0x40000)[4..8], tc.w5, .little);
            std.mem.writeInt(u64, x.at(0x40000)[8..16], tc.x8, .little);
            x.regs.pc = 0x10000;
            x.regs.x[12] = tc.x12;
            x.regs.x[20] = 0x40000;
            x.regs.nzcv = 0;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(200));
        try t.expectEqual(@as(u64, 0), jitStats(&m).fails);
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    }
}

test "a64 jit: v5 LSL/ASR/UBFIZ/SBFX W32+X64, early-pack-once flags, and zero-wrap narrow compares match reference" {
    if (!jc.enabled) return error.SkipZigTest;
    // Exercises:
    //  - LSL X / LSL W / UBFIZ X / UBFIZ W (ubfm with f > 0)
    //  - ASR W / SBFX W / SXTB W / SXTH W (sbfm W-mode native i32)
    //  - Zero-wrap narrow-load compares (LDRB/LDRH/LDR W -> CMP W + CSEL/B.cond)
    //  - Early-pack-once flags across multiple loads + dual-exit B.NE
    const words = [_]u32{
        0xd37d_f001, // 0x10000: lsl   x1, x0, #3           (ubfm d=3, e=3, f=3 -> 1 op shl64!)
        0x531b_6802, // 0x10004: lsl   w2, w0, #5           (ubfm d=37, e=37, f=5 -> 1 op shl32!)
        0xd37c_1c03, // 0x10008: ubfiz x3, x0, #4, #8       (ubfm d=56, e=56, f=4)
        0x531c_1c04, // 0x1000c: ubfiz w4, w0, #4, #8       (ubfm d=56, e=56, f=4)
        0x1304_7c05, // 0x10010: asr   w5, w0, #4           (sbfm d=32, e=36, g=32 -> 1 op shr_s32!)
        0x1308_3c06, // 0x10014: sbfx  w6, w0, #8, #8       (sbfm d=48, e=56, g=32)
        0x1300_1c07, // 0x10018: sxtb  w7, w0               (sbfm d=56, e=56, g=32)
        0x1300_3c08, // 0x1001c: sxth  w8, w0               (sbfm d=48, e=48, g=32)
        0x3940_0289, // 0x10020: ldrb  w9, [x20]            (zmask = 0xff)
        0x7940_068a, // 0x10024: ldrh  w10, [x20, #2]       (zmask = 0xffff)
        0x6b0a_013f, // 0x10028: cmp   w9, w10              (zero-wrap narrow-load compare!)
        0xf940_068b, // 0x1002c: ldr   x11, [x20, #8]       (flags packed once before both loads!)
        0xf900_0a8b, // 0x10030: str   x11, [x20, #16]
        0x9a82_b02c, // 0x10034: csel  x12, x1, x2, lt      (signed narrow-load LT!)
        0x5400_0041, // 0x10038: b.ne  +8 -> 0x10040        (dual-exit term_cond shares packed l_nzcv!)
        0x9100_058c, // 0x1003c: add   x12, x12, #1
        svc, //         0x10040: svc
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    for ([_]*Machine{ &m, &ref }) |x| {
        x.code(0x10000, &words);
        x.mapData(0x40000, 1);
    }
    const cases = [_]struct { x0: u64, b: u8, h: u16 }{
        .{ .x0 = 0x1234_5678_9abc_def0, .b = 0x10, .h = 0x0020 },
        .{ .x0 = 0xffff_ffff_8000_8080, .b = 0xff, .h = 0x00ff },
        .{ .x0 = 0x0000_0000_7fff_ff01, .b = 0x80, .h = 0x0010 },
        .{ .x0 = 0, .b = 0, .h = 0 },
    };
    for (cases) |tc| {
        for ([_]*Machine{ &m, &ref }) |x| {
            x.at(0x40000)[0] = tc.b;
            std.mem.writeInt(u16, x.at(0x40000)[2..4], tc.h, .little);
            std.mem.writeInt(u64, x.at(0x40000)[8..16], tc.x0 ^ 0x55aa_55aa_55aa_55aa, .little);
            x.regs.pc = 0x10000;
            x.regs.x[0] = tc.x0;
            x.regs.x[20] = 0x40000;
            x.regs.nzcv = 0;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(200));
        try t.expectEqual(@as(u64, 0), jitStats(&m).fails);
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
        try t.expectEqualSlices(u8, ref.at(0x40000)[0..24], m.at(0x40000)[0..24]);
    }
}

test "a64 jit: v6 CSET/CINC folding and deferred cold-arm side_exit register flushes match reference" {
    if (!jc.enabled) return error.SkipZigTest;
    // Exercises:
    //  - CSET W/X + CSET->CBZ/CBNZ folding + CINC W/X
    //  - Deferred cold-arm side_exit `set_x(fl.sub)` when overwritten on fall-through
    //  - Swap hazard (`mov x1, x0; add x0, x0, #1; cbz x2, exit; mov x0, #99; mov x1, #88`)
    //    verified on BOTH taken side-exit AND fall-through paths!
    const words = [_]u32{
        0xaa00_03e1, // 0x10000: mov   x1, x0            (dirty x1 = old x0)
        0x9100_0400, // 0x10004: add   x0, x0, #1        (dirty x0 = old x0 + 1; swap hazard with x1!)
        0xd280_0145, // 0x10008: movz  x5, #10           (dirty x5 = 10, overwritten on fall-through)
        0xb400_0142, // 0x1000c: cbz   x2, +40 -> 0x10034 (side_exit when fused!)
        0xd280_0c60, // 0x10010: movz  x0, #99           (overwrites x0 on fall-through)
        0xd280_0b01, // 0x10014: movz  x1, #88           (overwrites x1 on fall-through)
        0xd280_0285, // 0x10018: movz  x5, #20           (overwrites x5 on fall-through)
        0x6b04_007f, // 0x1001c: cmp   w3, w4
        0x1a9f_17e6, // 0x10020: cset  w6, eq            (CSINC w6, wzr, wzr, ne)
        0x9a9f_07e7, // 0x10024: cset  x7, ne            (CSINC x7, xzr, xzr, eq)
        0x1a83_a468, // 0x10028: cinc  w8, w3, lt        (CSINC w8, w3, w3, ge)
        0x9a83_b469, // 0x1002c: cinc  x9, x3, ge        (CSINC x9, x3, x3, lt)
        0x3400_0046, // 0x10030: cbz   w6, +8 -> 0x10038 (folds CSET+CBZ!)
        0x9100_04a5, // 0x10034: add   x5, x5, #1
        svc, //         0x10038: svc
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    for ([_]*Machine{ &m, &ref }) |x| {
        x.code(0x10000, &words);
        if (jc.enabled) x.cpu.priv.jit.grow_threshold = 1;
    }
    const cases = [_]struct { x0: u64, x2: u64, x3: u64, x4: u64 }{
        .{ .x0 = 41, .x2 = 1, .x3 = 5, .x4 = 5 }, // fall-through, eq
        .{ .x0 = 41, .x2 = 1, .x3 = 3, .x4 = 7 }, // fall-through, lt
        .{ .x0 = 41, .x2 = 1, .x3 = 9, .x4 = 2 }, // fall-through, gt
        .{ .x0 = 41, .x2 = 0, .x3 = 5, .x4 = 5 }, // taken side-exit: x0 MUST be 42, x1 MUST be 41, x5 MUST be 11!
    };
    for (cases) |tc| {
        for ([_]*Machine{ &m, &ref }) |x| {
            x.regs.pc = 0x10000;
            x.regs.x[0] = tc.x0;
            x.regs.x[1] = 0xdead;
            x.regs.x[2] = tc.x2;
            x.regs.x[3] = tc.x3;
            x.regs.x[4] = tc.x4;
            x.regs.x[5] = 0xbeef;
            x.regs.nzcv = 0;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(200));
        try t.expectEqual(@as(u64, 0), jitStats(&m).fails);
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    }
}

test "a64 jit: v7 W32 BFM/EXTR/SBFIZ/CLS/REV, safe UDIV/SDIV, and tee-into-test_cond match reference" {
    if (!jc.enabled) return error.SkipZigTest;
    const words = [_]u32{
        0x3315_2020, // bfi   w0, w1, #11, #9
        0x1382_3423, // extr  w3, w1, w2, #13
        0x1319_2c24, // sbfiz w4, w1, #7, #12
        0x5ac0_1425, // cls   w5, w1
        0xdac0_1426, // cls   x6, x1
        0x5ac0_0827, // rev   w7, w1
        0x5ac0_0428, // rev16 w8, w1
        0x5ac0_0029, // rbit  w9, w1
        0x1200_142a, // and   w10, w1, #0x3f
        0x1100_0d4a, // add   w10, w10, #3           (provably in [3, 66] -> branchless sdiv/udiv!)
        0x1aca_0c4b, // sdiv  w11, w2, w10
        0x1aca_084c, // udiv  w12, w2, w10
        0x7100_0c6f, // cmp   w3, #3                 (tests tee-into-test_cond + wrap32 treeification)
        0x5400_0040, // b.eq  +8 -> skip
        0x0b0b_018c, // add   w12, w12, w11
        svc, //         skip: svc
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    for ([_]*Machine{ &m, &ref }) |x| {
        x.code(0x10000, &words);
        if (jc.enabled) x.cpu.priv.jit.grow_threshold = 1;
    }
    const cases = [_]struct { x0: u64, x1: u64, x2: u64 }{
        .{ .x0 = 0xdead_beef_1234_5678, .x1 = 0x8000_0000_f0f0_a5a5, .x2 = 0xffff_ffff_8000_0000 },
        .{ .x0 = 0x0000_0000_ffff_ffff, .x1 = 0x0000_0000_0000_0000, .x2 = 0x0000_0000_0000_6000 },
        .{ .x0 = 0x1122_3344_5566_7788, .x1 = 0xffff_ffff_ffff_ffff, .x2 = 0x0000_0001_7fff_ffff },
        .{ .x0 = 0x0102_0304_0506_0708, .x1 = 0x7fff_ffff_0000_0001, .x2 = 0x0000_0000_0000_0003 },
    };
    for (cases) |tc| {
        for ([_]*Machine{ &m, &ref }) |x| {
            x.regs.pc = 0x10000;
            x.regs.x[0] = tc.x0;
            x.regs.x[1] = tc.x1;
            x.regs.x[2] = tc.x2;
            x.regs.nzcv = 0;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(200));
        try t.expectEqual(@as(u64, 0), jitStats(&m).fails);
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    }
}

test "a64 jit: cap_hw_mmu emits valid multi-memory memidx=1 scalar, SIMD, coalesced, and ivPlan codegen" {
    if (!jc.enabled) return error.SkipZigTest;
    // Block 1: scalar coalesced (.head/.use), literal (hwPermCheckConst), pairs, Q, LD1/ST1.
    const mixed_words = [_]u32{
        0xf940_0281, // ldr x1, [x20]
        0xf900_0681, // str x1, [x20, #8]
        0x3940_4282, // ldrb w2, [x20, #16]
        0xa940_12a3, // ldp x3, x4, [x21]
        0xa901_12a3, // stp x3, x4, [x21, #16]
        0x5800_0105, // ldr x5, +32 (literal)
        0x3dc0_02c0, // ldr q0, [x22]
        0x3d80_06c0, // str q0, [x22, #16]
        0xad41_0ac1, // ldp q1, q2, [x22, #32]
        0x4c40_72c3, // ld1 {v3.16b}, [x22]
        0x4c00_72c3, // st1 {v3.16b}, [x22]
        svc,
    };
    // Block 2: strided self-loop exercising invHoist + ivPlan + loopHead (hwPermProbe) + .iv_use.
    const loop_words = [_]u32{
        0xf940_02c8, // ldr x8, [x22]              (loop-invariant -> invHoist)
        0x3ce2_6a80, // ldr q0, [x20, x2]          (strided -> ivPlan .iv_use)
        0x3ca2_6aa0, // str q0, [x21, x2]          (strided -> ivPlan .iv_use)
        0x9100_4042, // add x2, x2, #16
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ff61, // b.ne loop
        svc,
    };

    var m1 = try Machine.init(t.allocator);
    defer m1.deinit();
    var m2 = try Machine.init(t.allocator);
    defer m2.deinit();
    for ([_]*Machine{ &m1, &m2 }) |m| {
        m.code(0x10000, &mixed_words);
        m.code(0x11000, &loop_words);
        m.cpu.priv.hw_perm_base = 0x1000_0000;
        m.cpu.priv.hw_gran = 4096;
    }

    const b1_mixed = try m1.cpu.lookupIn(tier.Blocks, 0x10000);
    const b2_mixed = try m2.cpu.lookupIn(tier.Blocks, 0x10000);
    const b1_loop = try m1.cpu.lookupIn(tier.Blocks, 0x11000);
    const b2_loop = try m2.cpu.lookupIn(tier.Blocks, 0x11000);

    const hw_caps = jc.cap_available | jc.cap_mem32 | jc.cap_simd | jc.cap_hw_mmu | jc.cap_relocatable;
    const sw_caps = jc.cap_available | jc.cap_mem32 | jc.cap_simd | jc.cap_relocatable;

    // 1. Mixed scalar + SIMD + coalesced + literal + LD1/ST1 block:
    m1.cpu.priv.jit.caps = hw_caps;
    m2.cpu.priv.jit.caps = hw_caps;
    var lim1: usize = b1_mixed.n;
    var lim2: usize = b2_mixed.n;
    const len1 = try emit.C.emitModule(m1.cpu, b1_mixed, null, &lim1);
    const len2 = try emit.C.emitModule(m2.cpu, b2_mixed, null, &lim2);
    const w1 = m1.cpu.priv.jit.buf[0..len1];
    const w2 = m2.cpu.priv.jit.buf[0..len2];
    // Relocatable hw_mmu modules must be byte-for-byte identical across CPUs.
    try t.expectEqualSlices(u8, w1, w2);
    // Valid Wasm header + env.guest_va import.
    try t.expectEqualSlices(u8, "\x00asm\x01\x00\x00\x00", w1[0..8]);
    try t.expect(std.mem.indexOf(u8, w1, "guest_va") != null);
    // Contains memidx=1 scalar load/store (align|0x40, memidx=1) and SIMD v128.load/store memidx=1.
    try t.expect(std.mem.indexOf(u8, w1, &[_]u8{ jc.W.i64_load, 0x40, 0x01 }) != null);
    try t.expect(std.mem.indexOf(u8, w1, &[_]u8{ jc.W.i64_store, 0x40, 0x01 }) != null);
    try t.expect(std.mem.indexOf(u8, w1, &[_]u8{ 0xfd, 0x00, 0x40, 0x01 }) != null);
    try t.expect(std.mem.indexOf(u8, w1, &[_]u8{ 0xfd, 0x0b, 0x40, 0x01 }) != null);
    // Software D-TLB fallback must NOT import guest_va or emit memidx=1 loads.
    m2.cpu.priv.jit.caps = sw_caps;
    lim2 = b2_mixed.n;
    const sw_len = try emit.C.emitModule(m2.cpu, b2_mixed, null, &lim2);
    try t.expect(sw_len > 0);
    try t.expect(std.mem.indexOf(u8, m2.cpu.priv.jit.buf[0..sw_len], "guest_va") == null);
    try t.expect(std.mem.indexOf(u8, m2.cpu.priv.jit.buf[0..sw_len], &[_]u8{ jc.W.i64_load, 0x40, 0x01 }) == null);

    // 2. Strided self-loop (invHoist + ivPlan + loopHead hwPermProbe + .iv_use):
    m1.cpu.priv.jit.caps = hw_caps;
    m2.cpu.priv.jit.caps = hw_caps;
    lim1 = b1_loop.n;
    lim2 = b2_loop.n;
    const loop_len1 = try emit.C.emitModule(m1.cpu, b1_loop, null, &lim1);
    const loop_len2 = try emit.C.emitModule(m2.cpu, b2_loop, null, &lim2);
    const lw1 = m1.cpu.priv.jit.buf[0..loop_len1];
    try t.expectEqualSlices(u8, lw1, m2.cpu.priv.jit.buf[0..loop_len2]);
    try t.expect(std.mem.indexOf(u8, lw1, "guest_va") != null);
    try t.expect(std.mem.indexOf(u8, lw1, &[_]u8{ jc.W.i64_load, 0x40, 0x01 }) != null);
    try t.expect(std.mem.indexOf(u8, lw1, &[_]u8{ 0xfd, 0x00, 0x40, 0x01 }) != null);
    try t.expect(std.mem.indexOf(u8, lw1, &[_]u8{ 0xfd, 0x0b, 0x40, 0x01 }) != null);

    // 3. Bulk memset / memcpy self-loop intrinsics (memory.fill 1 / memory.copy 1 1):
    const memset_words = [_]u32{
        0x3800_1401, // strb w1, [x0], #1
        0xf100_0442, // subs x2, x2, #1
        0x54ff_ffc1, // b.ne -8
        svc,
    };
    const memcpy_words = [_]u32{
        0x3cc1_0420, // ldr q0, [x1], #16
        0x3c81_0400, // str q0, [x0], #16
        0xf100_4042, // subs x2, x2, #16
        0x54ff_ffa1, // b.ne -12
        svc,
    };
    m1.code(0x12000, &memset_words);
    m1.code(0x13000, &memcpy_words);
    const b_ms = try m1.cpu.lookupIn(tier.Blocks, 0x12000);
    const b_mc = try m1.cpu.lookupIn(tier.Blocks, 0x13000);
    m1.cpu.priv.jit.caps = hw_caps;
    lim1 = b_ms.n;
    const ms_len = try emit.C.emitModule(m1.cpu, b_ms, null, &lim1);
    try t.expect(std.mem.indexOf(u8, m1.cpu.priv.jit.buf[0..ms_len], &[_]u8{ 0xfc, 0x0b, 0x01 }) != null); // memory.fill 1
    lim1 = b_mc.n;
    const mc_len = try emit.C.emitModule(m1.cpu, b_mc, null, &lim1);
    try t.expect(std.mem.indexOf(u8, m1.cpu.priv.jit.buf[0..mc_len], &[_]u8{ 0xfc, 0x0a, 0x01, 0x01 }) != null); // memory.copy 1 1

    // 4. Coarse host page granularity (`hw_gran > 4096`, e.g. macOS 16 KiB / Windows 64 KiB):
    // repeated hand-backs on fragmented 4 KiB pages mark `cap_no_hw_mmu` and fall back to SW D-TLB.
    m1.cpu.priv.hw_gran = 16384;
    jc.pool(m1.cpu)[0].owner = 1;
    jc.pool(m1.cpu)[0].page = b1_mixed.pc >> 12;
    jc.pool(m1.cpu)[0].span_insns = 0;
    defer {
        jc.pool(m1.cpu)[0].owner = 0;
        jc.pool(m1.cpu)[0].page = 0;
        jc.pool(m1.cpu)[0].span_insns = 0;
    }
    m1.cpu.priv.jit.fp_again = 0;
    for (0..300) |_| {
        jc.hwMmuHandBack(m1.cpu, 0, b1_mixed, 0, 1024, false, true);
    }
    try t.expect(jc.hwMmuDisabled(m1.cpu, b1_mixed.pc));
    try t.expectEqual(@as(u32, 1), m1.cpu.priv.jit.fp_again);
    lim1 = b1_mixed.n;
    const fb_len = try emit.C.emitModule(m1.cpu, b1_mixed, null, &lim1);
    try t.expect(std.mem.indexOf(u8, m1.cpu.priv.jit.buf[0..fb_len], "guest_va") == null);
    // On 4 KiB hosts (`hw_gran == 4096`), HW-MMU stays unconditionally enabled.
    m1.cpu.priv.hw_gran = 4096;
    try t.expect(!jc.hwMmuDisabled(m1.cpu, b1_mixed.pc));
    lim1 = b1_mixed.n;
    const ok4k_len = try emit.C.emitModule(m1.cpu, b1_mixed, null, &lim1);
    try t.expect(std.mem.indexOf(u8, m1.cpu.priv.jit.buf[0..ok4k_len], "guest_va") != null);
}

test "a64 jit: cap_fast_fp emits trunc_sat (0xfc 0x00..0x07) and compact bare FP ops" {
    if (!jc.enabled) return error.SkipZigTest;
    const words = [_]u32{
        0x1e38_0000, // fcvtzs w0, s0
        0x1e39_0001, // fcvtzu w1, s0
        0x1e78_0002, // fcvtzs w2, d0
        0x1e79_0003, // fcvtzu w3, d0
        0x9e38_0004, // fcvtzs x4, s0
        0x9e39_0005, // fcvtzu x5, s0
        0x9e78_0006, // fcvtzs x6, d0
        0x9e79_0007, // fcvtzu x7, d0
        0x1e22_c001, // fcvt   d1, s0
        0x1e62_4022, // fcvt   s2, d1
        0x1e64_4823, // fmax   d3, d1, d4
        0x1e22_5803, // fmin   s3, s0, s2
        0x1e64_2020, // fcmp   d1, d4
        0x1e64_2827, // fadd   d7, d1, d4
        0x1e64_0828, // fmul   d8, d1, d4
        0x1e64_18e9, // fdiv   d9, d7, d4
        0x1e61_c10a, // fsqrt  d10, d8
        0x1f44_1c2b, // fmadd  d11, d1, d4, d7
        0x4e31_d614, // fadd   v20.4s, v16.4s, v17.4s
        0x4e31_ce14, // fmla   v20.4s, v16.4s, v17.4s
        0x4ef3_ce55, // fmls   v21.2d, v18.2d, v19.2d
        0x6ea1_ba96, // fcvtzu v22.4s, v20.4s
        0x4eb1_f617, // fmin   v23.4s, v16.4s, v17.4s
        0x4e31_e618, // fcmeq  v24.4s, v16.4s, v17.4s
        0x6ee1_fa59, // fsqrt  v25.2d, v18.2d
        0x4ee1_ba5a, // fcvtzs v26.2d, v18.2d
        svc,
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    if (!jc.simd_ok) return error.SkipZigTest;
    m.code(0x10000, &words);
    const blk = try m.cpu.lookupIn(tier.Blocks, 0x10000);
    m.regs.fpcr = 0;
    m.regs.fpsr = 0; // fast-FP enters level 3 immediately without waiting for FPSR.IXC!
    m.cpu.priv.jit.run_regs = @intFromPtr(&m.regs);

    const base_caps = jc.cap_available | jc.cap_mem32 | jc.cap_simd | jc.cap_table | (if (jc.fma_ok) jc.cap_fma else 0);
    m.cpu.priv.jit.caps = base_caps | jc.cap_fast_fp;
    var lim: usize = blk.n;
    const fast_len = try emit.C.emitModule(m.cpu, blk, null, &lim);
    try t.expectEqual(@as(u8, 3), m.cpu.priv.jit.fp_emit_level);
    const fast_wasm = m.cpu.priv.jit.buf[0..fast_len];
    try t.expectEqualSlices(u8, "\x00asm\x01\x00\x00\x00", fast_wasm[0..8]);
    // Every single trunc_sat opcode (0xfc 0x00..0x07) must be emitted under cap_fast_fp!
    for (0..8) |sub| {
        try t.expect(std.mem.indexOf(u8, fast_wasm, &[_]u8{ 0xfc, @intCast(sub) }) != null);
    }

    // Strict mode (with FPSR_IXC set so level 1 is active) must NOT emit trunc_sat and is much larger.
    m.regs.fpsr = c.FPSR_IXC;
    m.cpu.priv.jit.caps = base_caps;
    lim = blk.n;
    const strict_len = try emit.C.emitModule(m.cpu, blk, null, &lim);
    try t.expectEqual(@as(u8, 1), m.cpu.priv.jit.fp_emit_level);
    const strict_wasm = m.cpu.priv.jit.buf[0..strict_len];
    for (0..8) |sub| {
        try t.expect(std.mem.indexOf(u8, strict_wasm, &[_]u8{ 0xfc, @intCast(sub) }) == null);
    }
    try t.expect(fast_len < strict_len / 2);

    // Non-default FPCR (FZ=1 or RMode != 0) must fall back to fp_level = 0 even with cap_fast_fp.
    m.cpu.priv.jit.caps = base_caps | jc.cap_fast_fp;
    for ([_]u32{ c.FPCR_FZ, 1 << c.FPCR_RMODE_SHIFT }) |fpcr| {
        m.regs.fpcr = fpcr;
        lim = blk.n;
        _ = try emit.C.emitModule(m.cpu, blk, null, &lim);
        try t.expectEqual(@as(u8, 0), m.cpu.priv.jit.fp_emit_level);
    }
}

test "a64 jit: cap_fast_fp execution matches reference on normal FP, trunc_sat saturation, and FPCR fallback" {
    if (!jc.enabled) return error.SkipZigTest;
    const words = [_]u32{
        0x1e38_0000, // fcvtzs w0, s0
        0x1e39_0001, // fcvtzu w1, s0
        0x1e78_0002, // fcvtzs w2, d1
        0x1e79_0003, // fcvtzu w3, d1
        0x9e38_0004, // fcvtzs x4, s0
        0x9e39_0005, // fcvtzu x5, s0
        0x9e78_0006, // fcvtzs x6, d1
        0x9e79_0007, // fcvtzu x7, d1
        0x1e60_0028, // fcvtns w8, d1
        0x1e29_0009, // fcvtpu w9, s0
        0x9e70_002a, // fcvtms x10, d1
        0x1e24_000b, // fcvtas w11, s0
        0x9e65_002c, // fcvtau x12, d1
        0x1e22_c002, // fcvt   d2, s0
        0x1e62_4023, // fcvt   s3, d1
        0x1e64_4825, // fmax   d5, d1, d4
        0x1e23_5806, // fmin   s6, s0, s3
        0x1e64_2020, // fcmp   d1, d4
        0x1e64_4027, // frintn d7, d1
        0x1e66_4028, // frinta d8, d1
        0x1e64_2829, // fadd   d9, d1, d4
        0x1e64_082a, // fmul   d10, d1, d4
        0x1e64_192b, // fdiv   d11, d9, d4
        0x1e61_c14c, // fsqrt  d12, d10
        0x1f44_242d, // fmadd  d13, d1, d4, d9
        0x1f44_a42e, // fmsub  d14, d1, d4, d9
        0x1f64_242f, // fnmadd d15, d1, d4, d9
        0x4e31_d614, // fadd   v20.4s, v16.4s, v17.4s
        0x4e31_ce14, // fmla   v20.4s, v16.4s, v17.4s
        0x4ef3_ce55, // fmls   v21.2d, v18.2d, v19.2d
        0x6ea1_ba96, // fcvtzu v22.4s, v20.4s
        0x4eb1_f617, // fmin   v23.4s, v16.4s, v17.4s
        0x4e31_e618, // fcmeq  v24.4s, v16.4s, v17.4s
        0x6ee1_fa59, // fsqrt  v25.2d, v18.2d
        0x4ee1_ba5a, // fcvtzs v26.2d, v18.2d
        svc,
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    var ref = try Machine.init(t.allocator);
    defer ref.deinit();
    if (!jc.simd_ok) return error.SkipZigTest;
    m.cpu.priv.jit.caps |= jc.cap_fast_fp;
    for ([_]*Machine{ &m, &ref }) |x| x.code(0x10000, &words);

    const Case = struct {
        s0: f32,
        d1: f64,
        d4: f64,
        v16: [4]f32,
        v17: [4]f32,
        v18: [2]f64,
        v19: [2]f64,
    };
    const nan32: f32 = @bitCast(@as(u32, 0x7fc0_0000));
    const nan64: f64 = @bitCast(@as(u64, 0x7ff8_0000_0000_0000));
    const cases = [_]Case{
        // Normal finite inputs (fft_radix2 / gemm_lu / raytrace / nbody / transformer / graphics_png)
        .{ .s0 = 123.75, .d1 = 42.5, .d4 = 3.25, .v16 = .{ 1.5, -2.25, 0.0, 255.75 }, .v17 = .{ 0.5, 4.0, 1.25, 2.0 }, .v18 = .{ 9.0, 16.25 }, .v19 = .{ 2.0, -3.5 } },
        .{ .s0 = -0.5, .d1 = -1.5, .d4 = -2.0, .v16 = .{ -0.25, 3.5, 100.5, -50.0 }, .v17 = .{ 2.0, -1.5, 0.25, 0.5 }, .v18 = .{ 4.0, 25.0 }, .v19 = .{ 0.5, 1.5 } },
        // Saturation edge cases: NaN -> 0, overflow -> INT_MAX/UINT_MAX, negative -> INT_MIN/0
        .{ .s0 = nan32, .d1 = 1e30, .d4 = 2.0, .v16 = .{ nan32, -10.0, 1e20, 0.0 }, .v17 = .{ 1.0, 2.0, 3.0, 4.0 }, .v18 = .{ 1e30, -1e30 }, .v19 = .{ 1.0, 1.0 } },
        .{ .s0 = -1e20, .d1 = nan64, .d4 = 1.5, .v16 = .{ 0.0, -0.0, 1.0, 2.0 }, .v17 = .{ 1.0, 1.0, 1.0, 1.0 }, .v18 = .{ nan64, 0.0 }, .v19 = .{ 2.0, 3.0 } },
    };

    for (cases) |tc| {
        for ([_]*Machine{ &m, &ref }) |x| {
            x.regs.pc = 0x10000;
            x.regs.fpcr = 0;
            x.regs.fpsr = 0;
            x.regs.nzcv = 0;
            x.regs.v[0] = @as(u32, @bitCast(tc.s0));
            x.regs.v[1] = @as(u64, @bitCast(tc.d1));
            x.regs.v[4] = @as(u64, @bitCast(tc.d4));
            x.regs.v[16] = @bitCast(tc.v16);
            x.regs.v[17] = @bitCast(tc.v17);
            x.regs.v[18] = @bitCast(tc.v18);
            x.regs.v[19] = @bitCast(tc.v19);
            x.regs.v[20] = @bitCast([4]f32{ 1.0, 2.0, 3.0, 4.0 });
            x.regs.v[21] = @bitCast([2]f64{ 10.0, 20.0 });
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(200));
        try t.expectEqual(@as(u64, 0), jitStats(&m).fails);
        try t.expectEqual(@as(?u8, 3), fpLevelNow(&m));
        // Integer conversion results (including NaN->0 / min / max saturation) and NZCV must be 100% exact!
        for (0..13) |i| try t.expectEqual(ref.regs.x[i], m.regs.x[i]);
        try t.expectEqual(ref.regs.nzcv, m.regs.nzcv);
        // On non-NaN inputs (cases 0 & 1), when host FMA is fused, all FP & SIMD results match bit-for-bit!
        if (!std.math.isNan(tc.s0) and !std.math.isNan(tc.d1) and jc.fma_ok) {
            for (0..27) |i| try t.expectEqual(ref.regs.v[i], m.regs.v[i]);
        }
        // Even on NaN/overflow inputs, vector trunc_sat outputs (v22, v26) must match ARMv8 saturation bit-for-bit!
        try t.expectEqual(ref.regs.v[22], m.regs.v[22]);
        try t.expectEqual(ref.regs.v[26], m.regs.v[26]);
    }

    // FPCR fallback safety: changing FPCR to RP (round toward +Inf) on the SAME compiled block
    // triggers fpEntry hand-back and matches the interpreter bit-for-bit (including FPSR!).
    const rp_fpcr: u32 = 1 << c.FPCR_RMODE_SHIFT;
    for ([_]*Machine{ &m, &ref }) |x| {
        x.regs.pc = 0x10000;
        x.regs.fpcr = rp_fpcr;
        x.regs.fpsr = 0;
        x.regs.nzcv = 0;
        x.regs.v[0] = @as(u32, @bitCast(@as(f32, 1.25)));
        x.regs.v[1] = @as(u64, @bitCast(@as(f64, 1.0)));
        x.regs.v[4] = @as(u64, @bitCast(@as(f64, 1e-20)));
        x.regs.v[16] = @bitCast([4]f32{ 1.0, 2.0, 3.0, 4.0 });
        x.regs.v[17] = @bitCast([4]f32{ 1e-10, 1e-10, 1e-10, 1e-10 });
        x.regs.v[18] = @bitCast([2]f64{ 4.0, 9.0 });
        x.regs.v[19] = @bitCast([2]f64{ 1.0, 1.0 });
        x.regs.v[20] = @bitCast([4]f32{ 0.0, 0.0, 0.0, 0.0 });
        x.regs.v[21] = @bitCast([2]f64{ 0.0, 0.0 });
    }
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(200));
    try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
}

fn countHwPermLoads(wasm: []const u8) usize {
    // Matches `hwPermCheckImpl` / `hwPermCheckVa32`'s exact hot-path signature:
    //  - len == 1: `i32.load8_u align=0 off=0; i32.const bit; i32.and; (i32.eqz | i32.const bit; i32.xor)`
    //  - len >  1 (`single_load_straddle`): `i32.load16_u align=0 off=0; i32.const 0x0101|0x0202; i32.xor`
    const r_xor = [_]u8{ 0x2d, 0x00, 0x00, 0x41, 0x01, 0x71, 0x41, 0x01, 0x73 };
    const w_xor = [_]u8{ 0x2d, 0x00, 0x00, 0x41, 0x02, 0x71, 0x41, 0x02, 0x73 };
    const r_eqz = [_]u8{ 0x2d, 0x00, 0x00, 0x41, 0x01, 0x71, 0x45 };
    const w_eqz = [_]u8{ 0x2d, 0x00, 0x00, 0x41, 0x02, 0x71, 0x45 };
    const r16_xor = [_]u8{ 0x2f, 0x00, 0x00, 0x41, 0x81, 0x02, 0x73 };
    const w16_xor = [_]u8{ 0x2f, 0x00, 0x00, 0x41, 0x82, 0x04, 0x73 };
    var n: usize = 0;
    var i: usize = 0;
    while (i + r_eqz.len <= wasm.len) : (i += 1) {
        if (i + r_xor.len <= wasm.len and
            (std.mem.eql(u8, wasm[i..][0..r_xor.len], &r_xor) or
                std.mem.eql(u8, wasm[i..][0..w_xor.len], &w_xor)))
        {
            n += 1;
            i += r_xor.len - 1;
        } else if (std.mem.eql(u8, wasm[i..][0..r_eqz.len], &r_eqz) or
            std.mem.eql(u8, wasm[i..][0..w_eqz.len], &w_eqz) or
            std.mem.eql(u8, wasm[i..][0..r16_xor.len], &r16_xor) or
            std.mem.eql(u8, wasm[i..][0..w16_xor.len], &w16_xor))
        {
            n += 1;
            i += r_eqz.len - 1;
        }
    }
    return n;
}

test "a64 jit: hw_mmu perm check elision reduces i32.load8_u on SP frames, >5 struct bases, load-CSE, and self-loop invHoist" {
    if (!jc.enabled) return error.SkipZigTest;

    const hw_caps = jc.cap_available | jc.cap_mem32 | jc.cap_simd | jc.cap_hw_mmu | jc.cap_relocatable;

    // A. SP prologue/epilogue + mov x29, sp + cross-segment R -> cbz_x -> W on [sp/x29, #imm].
    const sp_frame_words = [_]u32{
        0xa9bc_7bfd, // stp x29, x30, [sp, #-64]!
        0x9100_03fd, // mov x29, sp
        0xa901_53f3, // stp x19, x20, [sp, #16]
        0xf940_13a0, // ldr x0, [x29, #32]
        0xb400_00a0, // cbz x0, +20 (-> svc)
        0xf900_17a1, // str x1, [x29, #40]
        0xa941_53f3, // ldp x19, x20, [sp, #16]
        0xa8c4_7bfd, // ldp x29, x30, [sp], #64
        svc,
    };
    // B. SP read-before-write across a side exit.
    const sp_xseg_rw_words = [_]u32{
        0xf940_03e0, // ldr x0, [sp, #0]
        0xb400_0060, // cbz x0, +12 (-> svc)
        0xf900_0be1, // str x1, [sp, #16]
        svc,
    };
    // C. 6 simultaneously live struct bases (> 5 lCache slots -> slot-free hw_mmu coalescing).
    const six_bases_words = [_]u32{
        0xf940_0261, // ldr x1, [x19, #0]
        0xf940_0282, // ldr x2, [x20, #0]
        0xf940_02a3, // ldr x3, [x21, #0]
        0xf940_02c4, // ldr x4, [x22, #0]
        0xf940_02e5, // ldr x5, [x23, #0]
        0xf940_0306, // ldr x6, [x24, #0]
        0xf940_0667, // ldr x7, [x19, #8]
        0xf940_0688, // ldr x8, [x20, #8]
        0xf940_06a9, // ldr x9, [x21, #8]
        0xf940_06ca, // ldr x10, [x22, #8]
        0xf940_06eb, // ldr x11, [x23, #8]
        0xf940_070c, // ldr x12, [x24, #8]
        svc,
    };
    // D. Unmodified-memory 64-bit load forwarding CSE + constant-index is_reg folding.
    const load_cse_words = [_]u32{
        0xf940_07ee, // ldr x14, [sp, #8]
        0xd280_0033, // movz x19, #1
        0xf873_79d0, // ldr x16, [x14, x19, lsl #3]
        0xf940_07ee, // ldr x14, [sp, #8]
        0xd280_0053, // movz x19, #2
        0xf873_79d0, // ldr x16, [x14, x19, lsl #3]
        svc,
    };
    // E. Self-loop invHoist: 5 invariant bases (4 lHoist + 1 slot-free) + R->W on [sp] + seg>=2 on [sp].
    const inv_loop_words = [_]u32{
        0xf940_07e1, // ldr x1, [sp, #8]
        0xf900_0be1, // str x1, [sp, #16]
        0xf940_0282, // ldr x2, [x20, #0]
        0xf940_02a3, // ldr x3, [x21, #0]
        0xf940_02c4, // ldr x4, [x22, #0]
        0xf940_02e5, // ldr x5, [x23, #0]
        0xb400_00a1, // cbz x1, +20 (-> svc)
        0xb400_0082, // cbz x2, +16 (-> svc)
        0xf900_0fe3, // str x3, [sp, #24] (seg == 2 on SP!)
        0xf100_0400, // subs x0, x0, #1
        0x54ff_fec1, // b.ne -40 (loop)
        svc,
    };

    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.cpu.priv.hw_perm_base = 0x1000_0000;
    m.cpu.priv.hw_gran = 4096;
    m.cpu.priv.jit.caps = hw_caps;

    m.code(0x10000, &sp_frame_words);
    m.code(0x11000, &sp_xseg_rw_words);
    m.code(0x12000, &six_bases_words);
    m.code(0x13000, &load_cse_words);
    m.code(0x14000, &inv_loop_words);

    // A: All 6 SP/X29 prologue+body+epilogue ops coalesce into 1 hw_perm check!
    const b_sp = try m.cpu.lookupIn(tier.Blocks, 0x10000);
    var lim: usize = b_sp.n;
    const len_sp = try emit.C.emitModule(m.cpu, b_sp, null, &lim);
    try t.expectEqual(@as(usize, 1), countHwPermLoads(m.cpu.priv.jit.buf[0..len_sp]));

    // B: SP R -> cbz -> W coalesces into 1 hw_perm check!
    const b_xrw = try m.cpu.lookupIn(tier.Blocks, 0x11000);
    lim = b_xrw.n;
    const len_xrw = try emit.C.emitModule(m.cpu, b_xrw, null, &lim);
    try t.expectEqual(@as(usize, 1), countHwPermLoads(m.cpu.priv.jit.buf[0..len_xrw]));

    // C: 12 loads across 6 live bases emit exactly 6 hw_perm checks (6th uses slot-free no_cache_slot)!
    const b_six = try m.cpu.lookupIn(tier.Blocks, 0x12000);
    lim = b_six.n;
    const len_six = try emit.C.emitModule(m.cpu, b_six, null, &lim);
    try t.expectEqual(@as(usize, 6), countHwPermLoads(m.cpu.priv.jit.buf[0..len_six]));

    // D: Load-CSE + constant-index is_reg collapses 4 loads into 2 hw_perm checks (1 SP + 1 [x14])!
    const b_cse = try m.cpu.lookupIn(tier.Blocks, 0x13000);
    lim = b_cse.n;
    const len_cse = try emit.C.emitModule(m.cpu, b_cse, null, &lim);
    try t.expectEqual(@as(usize, 2), countHwPermLoads(m.cpu.priv.jit.buf[0..len_cse]));

    // E: Self-loop hoists all 5 invariant bases to preheader -> 0 hw_perm checks inside `loop`!
    const b_loop = try m.cpu.lookupIn(tier.Blocks, 0x14000);
    lim = b_loop.n;
    const len_loop = try emit.C.emitModule(m.cpu, b_loop, null, &lim);
    const loop_wasm = m.cpu.priv.jit.buf[0..len_loop];
    const loop_pos = std.mem.indexOf(u8, loop_wasm, &[_]u8{ 0x03, 0x40 }) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(usize, 5), countHwPermLoads(loop_wasm[0..loop_pos]));
    try t.expectEqual(@as(usize, 0), countHwPermLoads(loop_wasm[loop_pos..]));
}

test "a64 jit: hw_mmu perm coalescing & invHoist preserve exact faults on RO page, guard page, +4095 straddle, and SMC code page" {
    const R_PROT: u64 = 2;
    const RW_PROT: u64 = 2 | 4;
    const RWX_PROT: u64 = 2 | 4 | 8;

    // 1. Read-only page: coalesced R->W in same segment & conditional R->cbz->W.
    {
        const rw_same_seg = [_]u32{
            0xf940_0281, // ldr x1, [x20, #0]
            0xf900_0681, // str x1, [x20, #8]
            svc,
        };
        const rw_cond = [_]u32{
            0xf940_0281, // ldr x1, [x20, #0]
            0xb400_0042, // cbz x2, +8 (-> svc)
            0xf900_0681, // str x1, [x20, #8]
            svc,
        };
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var ref = try Machine.init(t.allocator);
        defer ref.deinit();
        for ([_]*Machine{ &m, &ref }) |x| {
            x.code(0x10000, &rw_same_seg);
            x.code(0x11000, &rw_cond);
            x.map(0x40000, x.frame(), R_PROT);
            std.mem.writeInt(u64, x.at(0x40000)[0..8], 0x1122_3344_5566_7788, .little);
        }
        // Unconditional RO fault: exact PC at `str` (0x10004), x1 already loaded!
        for ([_]*Machine{ &m, &ref }) |x| {
            x.regs.pc = 0x10000;
            x.regs.x[20] = 0x40000;
            x.regs.x[1] = 0;
        }
        try t.expectEqual(@as(u32, mach.EV_FAULT), m.run(100));
        try t.expectEqual(@as(u32, mach.EV_FAULT), ref.runRef(100));
        try t.expectEqual(@as(u64, 0x10004), m.regs.pc);
        try t.expectEqual(@as(u64, 0x1122_3344_5566_7788), m.regs.x[1]);
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.cpu.ev), std.mem.asBytes(&m.cpu.ev));

        // Conditional RO store: x2=0 must NOT fault; x2=1 must fault at 0x11008 with x1 loaded!
        for ([_]u64{ 0, 1 }) |flag| {
            for ([_]*Machine{ &m, &ref }) |x| {
                x.regs.pc = 0x11000;
                x.regs.x[20] = 0x40000;
                x.regs.x[2] = flag;
                x.regs.x[1] = 0;
            }
            const em = m.run(100);
            const er = ref.runRef(100);
            try t.expectEqual(er, em);
            try t.expectEqual(if (flag == 0) @as(u32, mach.EV_SYSCALL) else mach.EV_FAULT, em);
            try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
            if (em == mach.EV_FAULT) try t.expectEqualSlices(u8, std.mem.asBytes(&ref.cpu.ev), std.mem.asBytes(&m.cpu.ev));
        }
    }

    // 2. Unmapped guard page (`page_end - 8`) & +4095 page straddle (mapped -> mapped & mapped -> unmapped).
    {
        const guard_words = [_]u32{
            0xf940_0281, // ldr x1, [x20, #0]
            0xb400_0042, // cbz x2, +8 (-> svc)
            0xf940_0a83, // ldr x3, [x20, #16]
            svc,
        };
        const straddle_words = [_]u32{
            0xf940_0281, // ldr x1, [x20, #0]
            0xf900_0681, // str x1, [x20, #8]
            0xf940_0683, // ldr x3, [x20, #8]
            svc,
        };
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var ref = try Machine.init(t.allocator);
        defer ref.deinit();
        for ([_]*Machine{ &m, &ref }) |x| {
            x.code(0x10000, &guard_words);
            x.code(0x11000, &straddle_words);
            x.map(0x40000, x.frame(), RW_PROT);
            x.map(0x41000, x.frame(), RW_PROT); // 0x42000 intentionally unmapped guard page!
            std.mem.writeInt(u64, x.at(0x41ff8)[0..8], 0xdead_beef_cafe_babe, .little);
            x.at(0x40fff)[0] = 0xaa;
            @memcpy(x.at(0x41000)[0..7], &[_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77 });
        }
        // Guard page: x2=0 succeeds at 0x41ff8; x2=1 faults at 0x10008 (0x42008 unmapped) with x1 intact!
        for ([_]u64{ 0, 1 }) |flag| {
            for ([_]*Machine{ &m, &ref }) |x| {
                x.regs.pc = 0x10000;
                x.regs.x[20] = 0x41ff8;
                x.regs.x[2] = flag;
                x.regs.x[1] = 0;
                x.regs.x[3] = 0;
            }
            const em = m.run(100);
            const er = ref.runRef(100);
            try t.expectEqual(er, em);
            try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
            if (em == mach.EV_FAULT) try t.expectEqualSlices(u8, std.mem.asBytes(&ref.cpu.ev), std.mem.asBytes(&m.cpu.ev));
        }
        // +4095 straddle: 0x40fff (RW->RW) succeeds; 0x41fff (RW->unmapped) faults at 0x11000!
        for ([_]u64{ 0x40fff, 0x41fff }) |va| {
            for ([_]*Machine{ &m, &ref }) |x| {
                x.regs.pc = 0x11000;
                x.regs.x[20] = va;
                x.regs.x[1] = 0;
                x.regs.x[3] = 0;
            }
            const em = m.run(100);
            const er = ref.runRef(100);
            try t.expectEqual(er, em);
            try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
            if (em == mach.EV_FAULT) try t.expectEqualSlices(u8, std.mem.asBytes(&ref.cpu.ev), std.mem.asBytes(&m.cpu.ev));
        }
        try t.expectEqualSlices(u8, ref.at(0x41000)[0..32], m.at(0x41000)[0..32]);
    }

    // 3. SMC code page (`hw_perm` W bit cleared): coalesced R->W store into active code page.
    {
        const smc_words = [_]u32{
            0xb940_0281, // 0x10000: ldr w1, [x20, #0]
            0xb900_0282, // 0x10004: str w2, [x20, #0] (patches 0x10008!)
            0xd280_0020, // 0x10008: movz x0, #1 -> overwritten with movz x0, #99!
            svc,
        };
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var ref = try Machine.init(t.allocator);
        defer ref.deinit();
        for ([_]*Machine{ &m, &ref }) |x| {
            const pa = x.frame();
            @memcpy(x.bytes(pa)[0 .. smc_words.len * 4], std.mem.sliceAsBytes(&smc_words));
            x.map(0x10000, pa, RWX_PROT);
            x.regs.pc = 0x10000;
            x.regs.x[20] = 0x10008;
            x.regs.x[2] = 0xd280_0c60; // movz x0, #99
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(100));
        try t.expectEqual(@as(u64, 99), m.regs.x[0]);
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    }

    // 4. Live execution parity of SP frame, 6-base coalescing, load-CSE+const-idx, and 5-base invHoist loop.
    {
        const exec_words = [_]u32{
            // SP prologue + cross-seg R->W + load-CSE + const-idx + 6-base loads + 5-base invHoist loop
            0xa9bc_7bfd, // stp x29, x30, [sp, #-64]!
            0x9100_03fd, // mov x29, sp
            0xf900_07f3, // str x19, [sp, #8]
            0xf940_07ee, // ldr x14, [sp, #8]
            0xd280_0030, // movz x16, #1
            0xf870_79c1, // ldr x1, [x14, x16, lsl #3]
            0xf940_07ee, // ldr x14, [sp, #8] (CSE reuses x14 root!)
            0xd280_0050, // movz x16, #2
            0xf870_79c2, // ldr x2, [x14, x16, lsl #3]
            0x8b02_0021, // add x1, x1, x2
            0xf900_13a1, // str x1, [x29, #32]
            0xf940_0263, // ldr x3, [x19, #0]
            0xf940_0284, // ldr x4, [x20, #0]
            0xf940_02a5, // ldr x5, [x21, #0]
            0xf940_02c6, // ldr x6, [x22, #0]
            0xf940_02e7, // ldr x7, [x23, #0]
            0xf940_0308, // ldr x8, [x24, #0]
            0xf940_0669, // ldr x9, [x19, #8]
            0xf940_068a, // ldr x10, [x20, #8]
            0xf940_06ab, // ldr x11, [x21, #8]
            0xf940_06cc, // ldr x12, [x22, #8]
            0xf940_06ed, // ldr x13, [x23, #8]
            0xf940_070f, // ldr x15, [x24, #8]
            0xa8c4_7bfd, // ldp x29, x30, [sp], #64
            svc,
        };
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var ref = try Machine.init(t.allocator);
        defer ref.deinit();
        for ([_]*Machine{ &m, &ref }) |x| {
            x.code(0x10000, &exec_words);
            x.mapData(0x40000, 8);
            for (0..6) |bi| {
                const base = 0x40000 + bi * 0x1000;
                std.mem.writeInt(u64, x.at(base)[0..8], 0x100 + bi, .little);
                std.mem.writeInt(u64, x.at(base + 8)[0..8], 0x200 + bi, .little);
                std.mem.writeInt(u64, x.at(base + 16)[0..8], 0x300 + bi, .little);
                x.regs.x[19 + bi] = base;
            }
            x.regs.sp = 0x47800;
            x.regs.pc = 0x10000;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(200));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(200));
        if (jc.enabled) try t.expectEqual(@as(u64, 0), jitStats(&m).fails);
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
        try t.expectEqualSlices(u8, ref.at(0x47700)[0..256], m.at(0x47700)[0..256]);
    }
}

// ---- Round-2 deep codegen structural Wasm regression tests ------------------

const WasmScan = struct {
    fn readUleb(buf: []const u8, p: *usize) ?u64 {
        var v: u64 = 0;
        var sh: u7 = 0;
        while (p.* < buf.len) {
            const x = buf[p.*];
            p.* += 1;
            if (sh < 64) v |= @as(u64, x & 0x7f) << @intCast(sh);
            if (x & 0x80 == 0) return v;
            if (sh >= 63) return null;
            sh += 7;
        }
        return null;
    }

    fn readSleb(buf: []const u8, p: *usize) ?i64 {
        var v: u64 = 0;
        var sh: u7 = 0;
        while (p.* < buf.len) {
            const x = buf[p.*];
            p.* += 1;
            if (sh < 64) v |= @as(u64, x & 0x7f) << @intCast(sh);
            if (x & 0x80 == 0) {
                if (sh + 7 < 64 and (x & 0x40) != 0) v |= ~@as(u64, 0) << @intCast(sh + 7);
                return @bitCast(v);
            }
            if (sh >= 63) return null;
            sh += 7;
        }
        return null;
    }

    fn skipMemArg(buf: []const u8, p: *usize) ?struct { flags: u32, off: u64 } {
        const flags = readUleb(buf, p) orelse return null;
        if (flags & 0x40 != 0) _ = readUleb(buf, p) orelse return null;
        const off = readUleb(buf, p) orelse return null;
        return .{ .flags = @truncate(flags), .off = off };
    }

    const Insn = struct { op: u8, val: i64 = 0, imm2: u32 = 0, mem_off: u64 = 0 };

    fn nextInsn(buf: []const u8, p: *usize) ?Insn {
        if (p.* >= buf.len) return null;
        const op = buf[p.*];
        p.* += 1;
        var out: Insn = .{ .op = op };
        switch (op) {
            0x00, 0x01, 0x05, 0x0b, 0x0f, 0x1a, 0x1b => {},
            0x02, 0x03, 0x04 => {
                if (p.* >= buf.len) return null;
                out.imm2 = buf[p.*];
                p.* += 1;
            },
            0x0c, 0x0d, 0x10, 0x12, 0x20, 0x21, 0x22, 0x23, 0x24, 0x3f, 0x40 => {
                out.val = @bitCast(readUleb(buf, p) orelse return null);
            },
            0x0e => {
                const cnt = readUleb(buf, p) orelse return null;
                out.val = @intCast(cnt);
                var i: u64 = 0;
                while (i <= cnt) : (i += 1) _ = readUleb(buf, p) orelse return null;
            },
            0x11, 0x13 => {
                _ = readUleb(buf, p) orelse return null;
                _ = readUleb(buf, p) orelse return null;
            },
            0x28...0x3e => {
                const ma = skipMemArg(buf, p) orelse return null;
                out.imm2 = ma.flags;
                out.mem_off = ma.off;
            },
            0x41 => out.val = @as(i32, @truncate(readSleb(buf, p) orelse return null)),
            0x42 => out.val = readSleb(buf, p) orelse return null,
            0x43 => {
                if (p.* + 4 > buf.len) return null;
                p.* += 4;
            },
            0x44 => {
                if (p.* + 8 > buf.len) return null;
                p.* += 8;
            },
            0x45...0xc4 => {},
            0xfc => {
                const sub = readUleb(buf, p) orelse return null;
                switch (sub) {
                    0...7, 19...22 => {},
                    8, 10 => {
                        _ = readUleb(buf, p) orelse return null;
                        _ = readUleb(buf, p) orelse return null;
                    },
                    9, 11 => _ = readUleb(buf, p) orelse return null,
                    else => return null,
                }
            },
            0xfd => {
                const sub = readUleb(buf, p) orelse return null;
                switch (sub) {
                    0x00...0x0b, 0x5c, 0x5d => _ = skipMemArg(buf, p) orelse return null,
                    0x0c, 0x0d => {
                        if (p.* + 16 > buf.len) return null;
                        p.* += 16;
                    },
                    0x15...0x22 => {
                        if (p.* >= buf.len) return null;
                        p.* += 1;
                    },
                    0x54...0x5b => {
                        _ = skipMemArg(buf, p) orelse return null;
                        if (p.* >= buf.len) return null;
                        p.* += 1;
                    },
                    else => {},
                }
            },
            0xfe => {
                const sub = readUleb(buf, p) orelse return null;
                if (sub == 0x03) {
                    if (p.* >= buf.len) return null;
                    p.* += 1;
                } else _ = skipMemArg(buf, p) orelse return null;
            },
            else => return null,
        }
        return out;
    }

    fn findSection(wasm: []const u8, id: u8) ?[]const u8 {
        var p: usize = 8;
        while (p < wasm.len) {
            const sid = wasm[p];
            p += 1;
            const sz: usize = @intCast(readUleb(wasm, &p) orelse return null);
            if (p + sz > wasm.len) return null;
            if (sid == id) return wasm[p .. p + sz];
            p += sz;
        }
        return null;
    }

    fn skipLocals(body: []const u8) ?usize {
        var p: usize = 0;
        const ng = readUleb(body, &p) orelse return null;
        for (0..@intCast(ng)) |_| {
            _ = readUleb(body, &p) orelse return null;
            if (p >= body.len) return null;
            p += 1;
        }
        return p;
    }

    fn funcBodies(wasm: []const u8, out: [][]const u8) ?usize {
        const sec = findSection(wasm, 0x0a) orelse return null;
        var p: usize = 0;
        const nf: usize = @intCast(readUleb(sec, &p) orelse return null);
        if (nf > out.len) return null;
        for (0..nf) |i| {
            const sz: usize = @intCast(readUleb(sec, &p) orelse return null);
            if (p + sz > sec.len) return null;
            out[i] = sec[p .. p + sz];
            p += sz;
        }
        return nf;
    }
};

test "a64 jit: $shared_ret collapses multi-RET dispatch and density gate blocks sparse br_table" {
    if (!jc.enabled) return error.SkipZigTest;
    const W = jc.W;
    const blEnc = struct {
        fn f(pc: u64, dst: u64) u32 {
            return 0x9400_0000 | (@as(u32, @truncate((dst -% pc) >> 2)) & 0x3ff_ffff);
        }
    }.f;

    // 1) Multi-RET region with 4 RET X30 sites and 7 sparse call-return targets
    //    (spaced by 0x60..0x90 bytes across 0x10000..0x10400 -> density < 15% < 35%).
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const saved_caps = m.cpu.priv.jit.caps;
        jc.applyCaps(m.cpu, (saved_caps | jc.cap_mem32 | jc.cap_relocatable) & ~(jc.cap_v2 | jc.cap_fast_jit));
        defer jc.applyCaps(m.cpu, saved_caps);

        var page0: [0x200]u32 = @splat(0xd503_201f); // nop
        // 4 separate RET X30 leaf blocks at 0x10004, 0x10010, 0x10020, 0x10030
        // (none at page offset 0 so `isCallReturnSite` is strictly the 7 BL return sites).
        const ret_pcs = [_]u64{ 0x10004, 0x10010, 0x10020, 0x10030 };
        for (ret_pcs, 0..) |rpc, idx| {
            const wi: usize = @intCast((rpc - 0x10000) >> 2);
            page0[wi] = 0x9100_0400 | (@as(u32, @intCast(idx + 1)) << 10); // add x0, x0, #(idx+1)
            page0[wi + 1] = 0xd65f_03c0; // ret x30
        }
        // 7 sparse BL + return-site pairs spanning 211 words (density = 7/211 = 3.3% << 35%!)
        const call_pcs = [_]u64{ 0x10040, 0x100c0, 0x10134, 0x101c8, 0x1025c, 0x10310, 0x10388 };
        for (call_pcs, 0..) |cpc, idx| {
            const wi: usize = @intCast((cpc - 0x10000) >> 2);
            page0[wi] = blEnc(cpc, ret_pcs[idx & 3]);
            page0[wi + 1] = 0x9100_0400; // return site: add x0, x0, #1
            page0[wi + 2] = svc;
        }
        m.code(0x10000, &page0);

        var rg: jc.Region = .{ .cpu = m.cpu };
        for (ret_pcs) |rpc| {
            const blk = try m.cpu.lookupIn(tier.Blocks, rpc);
            rg.idx[rg.n] = @intCast((@intFromPtr(blk) - @intFromPtr(m.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
            rg.n += 1;
        }
        for (call_pcs) |cpc| {
            const rblk = try m.cpu.lookupIn(tier.Blocks, cpc + 4);
            rg.idx[rg.n] = @intCast((@intFromPtr(rblk) - @intFromPtr(m.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
            rg.n += 1;
        }
        var lim: usize = rg.block(0).n;
        const len = try emit.C.emitModule(m.cpu, rg.block(0), &rg, &lim);
        const wasm = m.cpu.priv.jit.buf[0..len];

        var bodies: [8][]const u8 = undefined;
        const nf = WasmScan.funcBodies(wasm, &bodies) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(usize, 1), nf);

        const min_ret_pc: i64 = @intCast(call_pcs[0] + 4);
        var br_tables: usize = 0;
        var ret_dispatch_subs: usize = 0;
        var prev_in: WasmScan.Insn = .{ .op = 0 };
        var p = WasmScan.skipLocals(bodies[0]) orelse return error.TestUnexpectedResult;
        while (WasmScan.nextInsn(bodies[0], &p)) |in| {
            if (in.op == W.br_table) br_tables += 1;
            if (prev_in.op == W.i64_const and prev_in.val == min_ret_pc and in.op == W.i64_sub) ret_dispatch_subs += 1;
            prev_in = in;
        }
        // Only the 1 member-dispatch loop br_table; ZERO sparse RET br_tables!
        try t.expectEqual(@as(usize, 1), br_tables);
        // All 4 RET X30 sites share ONE $shared_ret dispatcher (exact 1 `l_npc - min_ret_pc`).
        try t.expectEqual(@as(usize, 1), ret_dispatch_subs);
    }

    // 2) Dense switch region (8 targets at 16-byte stride -> 100% density >= 35%) MUST emit br_table.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const saved_caps = m.cpu.priv.jit.caps;
        jc.applyCaps(m.cpu, (saved_caps | jc.cap_mem32 | jc.cap_relocatable) & ~(jc.cap_v2 | jc.cap_fast_jit));
        defer jc.applyCaps(m.cpu, saved_caps);

        var page0: [0x80]u32 = @splat(svc);
        page0[0] = 0xd61f_0280; // 0x10000: br x20
        var rg: jc.Region = .{ .cpu = m.cpu };
        for (0..8) |idx| {
            const wi = 4 + idx * 4;
            page0[wi] = 0x9100_0400 | (@as(u32, @intCast(idx + 1)) << 10);
            page0[wi + 1] = b(0x10000 + wi * 4 + 4, 0x10000);
        }
        m.code(0x10000, &page0);
        const b0 = try m.cpu.lookupIn(tier.Blocks, 0x10000);
        rg.idx[rg.n] = @intCast((@intFromPtr(b0) - @intFromPtr(m.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
        rg.n += 1;
        for (0..8) |idx| {
            const blk = try m.cpu.lookupIn(tier.Blocks, 0x10010 + idx * 16);
            rg.idx[rg.n] = @intCast((@intFromPtr(blk) - @intFromPtr(m.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
            rg.n += 1;
        }
        var lim: usize = rg.block(0).n;
        const len = try emit.C.emitModule(m.cpu, rg.block(0), &rg, &lim);
        const wasm = m.cpu.priv.jit.buf[0..len];

        var bodies: [8][]const u8 = undefined;
        const nf = WasmScan.funcBodies(wasm, &bodies) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(usize, 1), nf);
        var br_tables: usize = 0;
        var p = WasmScan.skipLocals(bodies[0]) orelse return error.TestUnexpectedResult;
        while (WasmScan.nextInsn(bodies[0], &p)) |in| {
            if (in.op == W.br_table) br_tables += 1;
        }
        try t.expect(br_tables >= 2);
    }
}

test "a64 jit: v2 mem32 private cluster signatures, cap_no_warm, and i32 entry_idx (zero wrap before br_table)" {
    if (!jc.enabled) return error.SkipZigTest;
    const W = jc.W;
    const blEnc = struct {
        fn f(pc: u64, dst: u64) u32 {
            return 0x9400_0000 | (@as(u32, @truncate((dst -% pc) >> 2)) & 0x3ff_ffff);
        }
    }.f;

    // Two disconnected cyclic clusters (> v2_cluster_max combined) so `emitRegionV2`
    // emits `func 0` + private cluster `func 1..N`.
    for ([_]bool{ false, true }) |no_warm| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const saved_caps = m.cpu.priv.jit.caps;
        const caps = (saved_caps | jc.cap_mem32 | jc.cap_v2 | jc.cap_tail | jc.cap_chain | jc.cap_relocatable |
            (if (no_warm) jc.cap_no_warm else 0)) & ~(jc.cap_fast_jit | if (no_warm) @as(u32, 0) else jc.cap_no_warm);
        jc.applyCaps(m.cpu, caps);
        defer jc.applyCaps(m.cpu, saved_caps);

        // Build 12 blocks in two separate loops (6 + 6 > v2_cluster_max = 10) linked by RET/BL.
        var page0: [0x100]u32 = @splat(svc);
        // Loop A: 6 blocks (0x10000, 0x10010, ..., 0x10050), each conditional branch to next / loop head
        for (0..6) |i| {
            const pc: u64 = 0x10000 + i * 16;
            const wi: usize = @intCast((pc - 0x10000) >> 2);
            page0[wi] = 0xf100_0421; // subs x1, x1, #1
            page0[wi + 1] = 0x5400_0040 | (@as(u32, @truncate(((0x10000 + ((i + 1) % 6) * 16) -% (pc + 4)) >> 2)) & 0x7ffff) << 5; // b.eq next
            page0[wi + 2] = blEnc(pc + 8, 0x10080); // bl LoopB
        }
        // Loop B: 6 blocks (0x10080..0x100d0)
        for (0..6) |i| {
            const pc: u64 = 0x10080 + i * 16;
            const wi: usize = @intCast((pc - 0x10000) >> 2);
            page0[wi] = 0xf100_0442; // subs x2, x2, #1
            page0[wi + 1] = 0x5400_0040 | (@as(u32, @truncate(((0x10080 + ((i + 1) % 6) * 16) -% (pc + 4)) >> 2)) & 0x7ffff) << 5;
            page0[wi + 2] = 0xd65f_03c0; // ret
        }
        m.code(0x10000, &page0);

        var rg: jc.Region = .{ .cpu = m.cpu };
        for (0..6) |i| {
            const blk = try m.cpu.lookupIn(tier.Blocks, 0x10000 + i * 16);
            rg.idx[rg.n] = @intCast((@intFromPtr(blk) - @intFromPtr(m.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
            rg.n += 1;
        }
        for (0..6) |i| {
            const blk = try m.cpu.lookupIn(tier.Blocks, 0x10080 + i * 16);
            rg.idx[rg.n] = @intCast((@intFromPtr(blk) - @intFromPtr(m.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
            rg.n += 1;
        }
        var lim: usize = rg.block(0).n;
        const len = try emit.C.emitModule(m.cpu, rg.block(0), &rg, &lim);
        const wasm = m.cpu.priv.jit.buf[0..len];

        // Verify Type section: type 0 = (i64,i64,i64,i64)->i64,
        // type 1 = (i32,i32,i64,i64)->i64 (4-param pure-register packed irq32|extra32 ABI).
        const tsec = WasmScan.findSection(wasm, 0x01) orelse return error.TestUnexpectedResult;
        var tp: usize = 0;
        const ntypes = WasmScan.readUleb(tsec, &tp) orelse return error.TestUnexpectedResult;
        try t.expect(ntypes >= 2);
        try t.expectEqualSlices(u8, &.{ 0x60, 0x04, W.i64_t, W.i64_t, W.i64_t, W.i64_t, 0x01, W.i64_t }, tsec[tp .. tp + 8]);
        tp += 8;
        try t.expectEqualSlices(u8, &.{ 0x60, 0x04, W.i32_t, W.i32_t, W.i64_t, W.i64_t, 0x01, W.i64_t }, tsec[tp .. tp + 8]);

        // Verify Function section: func 0 uses type 0, all clusters func 1..N use type >= 1.
        const fsec = WasmScan.findSection(wasm, 0x03) orelse return error.TestUnexpectedResult;
        var fp: usize = 0;
        const nf_decl: usize = @intCast(WasmScan.readUleb(fsec, &fp) orelse return error.TestUnexpectedResult);
        try t.expect(nf_decl >= 3);
        try t.expectEqual(@as(u8, 0), fsec[fp]);
        for (1..nf_decl) |fi| try t.expect(fsec[fp + fi] >= 1);

        var bodies: [16][]const u8 = undefined;
        const nf = WasmScan.funcBodies(wasm, &bodies) orelse return error.TestUnexpectedResult;
        try t.expectEqual(nf_decl, nf);

        // Check func 0 and every private cluster func 1..nf-1:
        const hi_bit: i64 = @bitCast(@as(u64, 1) << 63);
        const max_jl_i64: i64 = @intCast(jc.max_jl);
        var cluster_br_tables: usize = 0;
        for (0..nf) |fi| {
            var p = WasmScan.skipLocals(bodies[fi]) orelse return error.TestUnexpectedResult;
            var prev: WasmScan.Insn = .{ .op = 0 };
            var first_op: u8 = 0;
            var second_op: u8 = 0;
            var idx_in: usize = 0;
            while (WasmScan.nextInsn(bodies[fi], &p)) |in| {
                if (idx_in == 0) first_op = in.op;
                if (idx_in == 1) second_op = in.op;
                idx_in += 1;
                // Zero `$jl` high-9-bit magic constants or `max_jl` mask anywhere!
                if (in.op == W.i64_const) {
                    try t.expect(in.val != hi_bit);
                    try t.expect(in.val != max_jl_i64);
                }
                if (fi >= 1) {
                    // Zero param 0/1 (`x`, `cpu` are already i32) `i32.wrap_i64` in any private cluster func!
                    // (param 2 is packed `irq32 | (extra32 << 32)` so `i32.wrap_i64` unpacks `irq32`).
                    if (prev.op == W.local_get and prev.val <= 1) {
                        try t.expect(in.op != W.i32_wrap);
                    }
                    // Zero `i32.wrap_i64` immediately before cluster-loop `br_table`!
                    if (in.op == W.br_table) {
                        cluster_br_tables += 1;
                        try t.expect(prev.op != W.i32_wrap);
                    }
                }
                prev = in;
            }
            // Warmup guard check: `local.get 1; i64.eqz/i32.eqz` at function start!
            const has_warm = (first_op == W.local_get) and (second_op == W.i64_eqz or second_op == W.i32_eqz);
            try t.expectEqual(!no_warm, has_warm);
        }
        try t.expect(cluster_br_tables >= 2);
    }
}

test "a64 jit: prologue hoists epoch_ptr (i32) and seen_epoch (i64) once per cluster and coalesces forward polls" {
    if (!jc.enabled) return error.SkipZigTest;
    const W = jc.W;
    const a64_off = jc.priv_off + @offsetOf(@FieldType(kwemu.Cpu, "priv"), "a64");
    const epoch_ptr_off = a64_off + @offsetOf(@FieldType(@FieldType(kwemu.Cpu, "priv"), "a64"), "epoch_ptr");
    const seen_epoch_off = a64_off + @offsetOf(@FieldType(@FieldType(kwemu.Cpu, "priv"), "a64"), "seen_epoch");

    var m = try Machine.init(t.allocator);
    defer m.deinit();
    const saved_caps = m.cpu.priv.jit.caps;
    jc.applyCaps(m.cpu, (saved_caps | jc.cap_mem32 | jc.cap_relocatable | jc.cap_ro_zero_smc) & ~(jc.cap_v2 | jc.cap_fast_jit));
    defer jc.applyCaps(m.cpu, saved_caps);

    // RO-sealed 6-member region using conditional terminators (so tier.zig does
    // not inline unconditional `.b_f` across blocks):
    //   m0 (0x10000): loop header, cbz -> m2 (0x10020), fallthrough -> m1 (0x10008)
    //   m1 (0x10008): add; cbz -> m3 (0x10030), fallthrough -> m2 (0x10020)? Wait:
    //   Clean linear+diamond chain where every member ends in a conditional terminator:
    //   m0 (0x10000): add; cbz x1, m2 (0x10010); fallthrough -> m1 (0x10008)
    //   m1 (0x10008): add; cbnz x1, m3 (0x10018); fallthrough -> m2 (0x10010)
    //   m2 (0x10010): add; cbz x2, m4 (0x10020); fallthrough -> m3 (0x10018)
    //   m3 (0x10018): add; cbnz x2, m5 (0x10028); fallthrough -> m4 (0x10020)
    //   m4 (0x10020): add; cbz x3, m5 (0x10028); fallthrough -> m5 (0x10028)
    //   m5 (0x10028): subs x4, x4, #1; b.ne m0 (0x10000); fallthrough -> svc
    const cbzEnc = struct {
        fn f(nz: bool, rt: u32, pc: u64, dst: u64) u32 {
            const off19 = @as(u32, @truncate((dst -% pc) >> 2)) & 0x7ffff;
            return 0xb400_0000 | (@as(u32, @intFromBool(nz)) << 24) | (off19 << 5) | rt;
        }
    }.f;
    var page0: [0x20]u32 = @splat(svc);
    page0[0] = 0x9100_0400; // 0x10000 (m0): add x0, x0, #1
    page0[1] = cbzEnc(false, 1, 0x10004, 0x10010); // cbz x1, m2 (fallthrough m1 = 0x10008)
    page0[2] = 0x9100_0800; // 0x10008 (m1): add x0, x0, #2
    page0[3] = cbzEnc(true, 1, 0x1000c, 0x10018); // cbnz x1, m3 (fallthrough m2 = 0x10010)
    page0[4] = 0x9100_0c00; // 0x10010 (m2): add x0, x0, #3
    page0[5] = cbzEnc(false, 2, 0x10014, 0x10020); // cbz x2, m4 (fallthrough m3 = 0x10018)
    page0[6] = 0x9100_1000; // 0x10018 (m3): add x0, x0, #4
    page0[7] = cbzEnc(true, 2, 0x1001c, 0x10028); // cbnz x2, m5 (fallthrough m4 = 0x10020)
    page0[8] = 0x9100_1400; // 0x10020 (m4): add x0, x0, #5
    page0[9] = cbzEnc(false, 3, 0x10024, 0x10030); // cbz x3, svc (fallthrough m5 = 0x10028)
    page0[10] = 0xf100_0484; // 0x10028 (m5): subs x4, x4, #1
    page0[11] = 0x5400_0001 | ((@as(u32, @truncate((@as(u64, 0x10000) -% 0x1002c) >> 2)) & 0x7ffff) << 5); // b.ne m0
    page0[12] = svc; // 0x10030
    // Map page0 as R|X (immutable RO `.text` -> `ro_sealed = true`).
    const pa = m.frame();
    @memcpy(m.bytes(pa)[0 .. page0.len * 4], std.mem.sliceAsBytes(&page0));
    m.map(0x10000, pa, 2 | 8);

    var rg: jc.Region = .{ .cpu = m.cpu };
    for ([_]u64{ 0x10000, 0x10008, 0x10010, 0x10018, 0x10020, 0x10028 }) |pc| {
        const blk = try m.cpu.lookupIn(tier.Blocks, pc);
        rg.idx[rg.n] = @intCast((@intFromPtr(blk) - @intFromPtr(m.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
        rg.n += 1;
    }
    var lim: usize = rg.block(0).n;
    const len = try emit.C.emitModule(m.cpu, rg.block(0), &rg, &lim);
    const wasm = m.cpu.priv.jit.buf[0..len];

    var bodies: [8][]const u8 = undefined;
    const nf = WasmScan.funcBodies(wasm, &bodies) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(usize, 1), nf);

    var ep_i64_loads: usize = 0;
    var ep_i32_loads: usize = 0;
    var se_i64_loads: usize = 0;
    var irqp_loads: usize = 0;
    var p = WasmScan.skipLocals(bodies[0]) orelse return error.TestUnexpectedResult;
    while (WasmScan.nextInsn(bodies[0], &p)) |in| {
        if (in.op == W.i64_load and in.mem_off == epoch_ptr_off) ep_i64_loads += 1;
        if (in.op == W.i32_load and in.mem_off == epoch_ptr_off) ep_i32_loads += 1;
        if (in.op == W.i64_load and in.mem_off == seen_epoch_off) se_i64_loads += 1;
        if (in.op == W.i32_load and in.mem_off == 0) irqp_loads += 1;
    }
    // `epoch_ptr` hoisted ONCE as i32.load (zero i64.load of epoch_ptr!); `seen_epoch` hoisted ONCE!
    try t.expectEqual(@as(usize, 0), ep_i64_loads);
    try t.expect(ep_i32_loads <= 1);
    try t.expect(se_i64_loads <= 1);
    // Forward-only straight-line members (m1..m5) coalesced redundant irqp polls (< 6 members!).
    try t.expect(irqp_loads < rg.n);
}

test "a64 jit: noteHot growth hysteresis and batched pulling prevent multi-step recompilation thrash" {
    if (!jc.enabled) return error.SkipZigTest;
    // Page 0: dispatcher loop cycling through 8 already-compiled targets on page 1 (0x20000..0x20070).
    // Before batched pulling + hysteresis, exiting to 8 compiled targets triggered up to 8 separate grows.
    var ms: [2]Machine = .{ try Machine.init(t.allocator), try Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();

    var p0: [0x40]u32 = @splat(svc);
    // 0x10000: subs x1, x1, #1; b.eq 0x10080 (svc)
    // 0x10008: and x2, x1, #7
    // 0x1000c: cbz x2, 0x20000 ... chain of 8 conditional branches to 0x20000..0x20070!
    // Simpler: 0x10000..0x10024 dispatches to 8 compiled targets 0x20000 + i*0x10 via cmp+b.eq!
    p0[0] = 0xf100_0421; // 0x10000: subs x1, x1, #1
    p0[1] = 0x5400_0380; // 0x10004: b.eq 0x10074 (svc)
    p0[2] = 0x9240_0822; // 0x10008: and x2, x1, #7
    for (0..8) |i| {
        const wi = 3 + i * 2;
        const pc: u64 = 0x10000 + wi * 4;
        p0[wi] = 0xf100_005f | (@as(u32, @intCast(i)) << 10); // cmp x2, #i
        const dst: u64 = 0x20000 + i * 16;
        p0[wi + 1] = 0x5400_0000 | ((@as(u32, @truncate((dst -% (pc + 4)) >> 2)) & 0x7ffff) << 5); // b.eq dst
    }
    p0[19] = b(0x1004c, 0x10000);
    p0[29] = svc; // 0x10074

    var p1: [0x40]u32 = @splat(svc);
    for (0..8) |i| {
        const wi = i * 4;
        const pc: u64 = 0x20000 + i * 16;
        p1[wi] = 0x9100_0400 | (@as(u32, @intCast(i + 1)) << 10); // add x0, x0, #(i+1)
        p1[wi + 1] = b(pc + 4, 0x10000);
    }

    for (&ms) |*m| {
        m.code(0x10000, &p0);
        m.code(0x20000, &p1);
        m.cpu.priv.jit.grow_threshold = 8;
        m.cpu.priv.jit.chain = false;
    }
    // Pre-compile each target on page 1 individually so they live in separate slots first.
    for (0..8) |i| {
        ms[0].regs = .{ .pc = 0x20000 + i * 16 };
        ms[0].regs.x[1] = 1; // returns to 0x10000 -> subs -> b.eq svc!
        _ = ms[0].run(10);
    }
    const grows_before = jitStats(&ms[0]).exit_grows;
    const icount_before = ms[0].cpu.icount;
    // Run 640 iterations (80 hits per target >= need): batched pulling absorbs all 8 warm exits cleanly!
    for (&ms) |*m| {
        m.regs = .{ .pc = 0x10000 };
        m.regs.x[0] = 0;
        m.regs.x[1] = 641;
    }
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[0].run(500_000));
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[1].runRef(500_000));
    try t.expectEqual(ms[1].regs.x[0], ms[0].regs.x[0]);
    try t.expectEqual(ms[1].cpu.icount, ms[0].cpu.icount - icount_before);
    const grows_used = jitStats(&ms[0]).exit_grows - grows_before;
    // All 8 warm targets pulled in <= 2 batched grows instead of 7-8 step-by-step recompiles!
    try t.expect(grows_used >= 1 and grows_used <= 2);
}

test "a64 jit: hwPermOrHi32From uses pure i32-domain i64.gt_u + i32.or without i64.extend_i32_u" {
    if (!jc.enabled) return error.SkipZigTest;
    const W = jc.W;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    const saved_caps = m.cpu.priv.jit.caps;
    m.cpu.priv.hw_perm_base = 0x1000_0000;
    m.cpu.priv.hw_gran = 4096;
    jc.applyCaps(m.cpu, jc.cap_available | jc.cap_mem32 | jc.cap_eager | jc.cap_table | jc.cap_simd | jc.cap_hw_mmu);
    defer jc.applyCaps(m.cpu, saved_caps);

    const words = [_]u32{
        0xf940_0020, // ldr x0, [x1]
        svc,
    };
    m.code(0x10000, &words);
    const blk = try m.cpu.lookupIn(tier.Blocks, 0x10000);
    var lim: usize = blk.n;
    const len = try emit.C.emitModule(m.cpu, blk, null, &lim);
    const wasm = m.cpu.priv.jit.buf[0..len];

    var bodies: [4][]const u8 = undefined;
    const nf = WasmScan.funcBodies(wasm, &bodies) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(usize, 1), nf);

    var found_gtu_or = false;
    var found_old_ext_shr = false;
    var w: [5]WasmScan.Insn = @splat(.{ .op = 0 });
    var p = WasmScan.skipLocals(bodies[0]) orelse return error.TestUnexpectedResult;
    while (WasmScan.nextInsn(bodies[0], &p)) |in| {
        w[0] = w[1];
        w[1] = w[2];
        w[2] = w[3];
        w[3] = w[4];
        w[4] = in;
        if (w[2].op == W.i64_const and w[2].val == 0xffff_ffff and w[3].op == W.i64_gt_u and w[4].op == W.i32_or) {
            found_gtu_or = true;
        }
        if (w[0].op == W.i64_ext_u and w[1].op == W.local_get and w[2].op == W.i64_const and w[2].val == 32 and w[3].op == W.i64_shr_u and w[4].op == W.i64_or) {
            found_old_ext_shr = true;
        }
    }
    try t.expect(found_gtu_or);
    try t.expect(!found_old_ext_shr);
}

test "a64 jit: zero consecutive unreachable br pairs including SVC #0 + goto blocks" {
    if (!jc.enabled) return error.SkipZigTest;
    const W = jc.W;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    const saved_caps = m.cpu.priv.jit.caps;
    jc.applyCaps(m.cpu, (saved_caps | jc.cap_mem32 | jc.cap_relocatable) & ~jc.cap_fast_jit);
    defer jc.applyCaps(m.cpu, saved_caps);

    // Region containing an SVC #0 block (0x10000) AND its post-SVC continuation
    // block (0x10008), plus a caller (0x10010) branching to both.
    const page0 = [_]u32{
        0x5280_1588, // 0x10000: mov w8, #172
        svc, //        0x10004: svc #0 (tier.zig appends synthetic .goto 0x10008!)
        0x9100_0400, // 0x10008: add x0, x0, #1
        b(0x1000c, 0x10010), // 0x1000c: b 0x10010
        0xf100_0421, // 0x10010: subs x1, x1, #1
        0x54ff_ff61, // 0x10014: b.ne 0x10000
        svc, //        0x10018: svc #0
    };
    m.code(0x10000, &page0);

    var rg: jc.Region = .{ .cpu = m.cpu };
    for ([_]u64{ 0x10000, 0x10008, 0x10010 }) |pc| {
        const blk = try m.cpu.lookupIn(tier.Blocks, pc);
        rg.idx[rg.n] = @intCast((@intFromPtr(blk) - @intFromPtr(m.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
        rg.n += 1;
    }
    var lim: usize = rg.block(0).n;
    const len = try emit.C.emitModule(m.cpu, rg.block(0), &rg, &lim);
    const wasm = m.cpu.priv.jit.buf[0..len];

    var bodies: [8][]const u8 = undefined;
    const nf = WasmScan.funcBodies(wasm, &bodies) orelse return error.TestUnexpectedResult;
    for (0..nf) |fi| {
        var p = WasmScan.skipLocals(bodies[fi]) orelse return error.TestUnexpectedResult;
        var prev_uncond = false;
        while (WasmScan.nextInsn(bodies[fi], &p)) |in| {
            if (prev_uncond) try t.expect(in.op != W.br);
            prev_uncond = (in.op == W.br or in.op == W.br_table or in.op == W.@"return" or in.op == W.return_call or in.op == 0x13);
        }
    }
}

/// Count `(total_loops, phantom_zero_backedge_loops)` inside a single Wasm function body.
fn countBodyLoops(body: []const u8) !struct { total: usize, phantom: usize } {
    const W = jc.W;
    var p = WasmScan.skipLocals(body) orelse return error.TestUnexpectedResult;
    var kind_stk: [128]u8 = undefined;
    var br_stk: [128]bool = @splat(false);
    var nest: usize = 0;
    var total: usize = 0;
    var phantom: usize = 0;
    while (p < body.len) {
        const start = p;
        const in = WasmScan.nextInsn(body, &p) orelse return error.TestUnexpectedResult;
        switch (in.op) {
            W.block, W.loop, W.@"if" => {
                if (in.op == W.loop) total += 1;
                kind_stk[nest] = in.op;
                br_stk[nest] = false;
                nest += 1;
            },
            W.end => {
                if (nest > 0) {
                    nest -= 1;
                    if (kind_stk[nest] == W.loop and !br_stk[nest]) phantom += 1;
                }
            },
            W.br, W.br_if => {
                const d: usize = @intCast(@as(u64, @bitCast(in.val)));
                if (d < nest) br_stk[nest - 1 - d] = true;
            },
            W.br_table => {
                var tp = start + 1;
                const cnt = WasmScan.readUleb(body, &tp) orelse return error.TestUnexpectedResult;
                var ti: u64 = 0;
                while (ti <= cnt) : (ti += 1) {
                    const d: usize = @intCast(WasmScan.readUleb(body, &tp) orelse return error.TestUnexpectedResult);
                    if (d < nest) br_stk[nest - 1 - d] = true;
                }
            },
            else => {},
        }
    }
    return .{ .total = total, .phantom = phantom };
}

/// Count declared non-param locals that have zero `local.get`/`local.set`/`local.tee` references.
fn countDeadLocals(body: []const u8, n_params: u32) !struct { declared: u32, dead: u32 } {
    const W = jc.W;
    var p: usize = 0;
    const ng = WasmScan.readUleb(body, &p) orelse return error.TestUnexpectedResult;
    var decl: u32 = 0;
    for (0..@intCast(ng)) |_| {
        const cnt: u32 = @truncate(WasmScan.readUleb(body, &p) orelse return error.TestUnexpectedResult);
        if (p >= body.len) return error.TestUnexpectedResult;
        p += 1;
        decl += cnt;
    }
    var used: [8]u64 = @splat(0);
    while (WasmScan.nextInsn(body, &p)) |in| {
        if (in.op == W.local_get or in.op == W.local_set or in.op == W.local_tee) {
            const idx: u32 = @truncate(@as(u64, @bitCast(in.val)));
            if (idx < 512) used[idx >> 6] |= @as(u64, 1) << @intCast(idx & 63);
        }
    }
    var dead: u32 = 0;
    for (n_params..n_params + decl) |idx| {
        if (((used[idx >> 6] >> @intCast(idx & 63)) & 1) == 0) dead += 1;
    }
    return .{ .declared = decl, .dead = dead };
}

test "a64 jit: acyclic multi-member clusters emit zero phantom loops and zero dead locals" {
    if (!jc.enabled) return error.SkipZigTest;
    const cbzEnc = struct {
        fn f(nz: bool, rt: u32, pc: u64, dst: u64) u32 {
            const off19 = @as(u32, @truncate((dst -% pc) >> 2)) & 0x7ffff;
            return 0xb400_0000 | (@as(u32, @intFromBool(nz)) << 24) | (off19 << 5) | rt;
        }
    }.f;

    var m = try Machine.init(t.allocator);
    defer m.deinit();
    const saved_caps = m.cpu.priv.jit.caps;
    jc.applyCaps(m.cpu, (saved_caps | jc.cap_mem32 | jc.cap_simd | jc.cap_relocatable | jc.cap_ro_zero_smc) & ~(jc.cap_v2 | jc.cap_fast_jit));
    defer jc.applyCaps(m.cpu, saved_caps);

    // Pure acyclic 4-member diamond DAG (with NEON + ALU ops) -> 0 backedges!
    var page0: [0x20]u32 = @splat(svc);
    page0[0] = 0x4e21_8400; // 0x10000 (m0): add v0.16b, v0.16b, v1.16b
    page0[1] = cbzEnc(false, 1, 0x10004, 0x10010); // cbz x1, m2 (fallthrough m1 = 0x10008)
    page0[2] = 0x9100_0400; // 0x10008 (m1): add x0, x0, #1
    page0[3] = cbzEnc(true, 2, 0x1000c, 0x10018); // cbnz x2, m3 (fallthrough m2 = 0x10010)
    page0[4] = 0x9100_0800; // 0x10010 (m2): add x0, x0, #2
    page0[5] = cbzEnc(false, 3, 0x10014, 0x10018); // cbz x3, m3
    page0[6] = 0x9100_0c00; // 0x10018 (m3): add x0, x0, #3
    page0[7] = svc;
    const pa = m.frame();
    @memcpy(m.bytes(pa)[0 .. page0.len * 4], std.mem.sliceAsBytes(&page0));
    m.map(0x10000, pa, 2 | 8);

    var rg: jc.Region = .{ .cpu = m.cpu };
    for ([_]u64{ 0x10000, 0x10008, 0x10010, 0x10018 }) |pc| {
        const blk = try m.cpu.lookupIn(tier.Blocks, pc);
        rg.idx[rg.n] = @intCast((@intFromPtr(blk) - @intFromPtr(m.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
        rg.n += 1;
    }
    var lim: usize = rg.block(0).n;
    const len = try emit.C.emitModule(m.cpu, rg.block(0), &rg, &lim);
    const wasm = m.cpu.priv.jit.buf[0..len];

    var bodies: [8][]const u8 = undefined;
    const nf = WasmScan.funcBodies(wasm, &bodies) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(usize, 1), nf);

    const loops = try countBodyLoops(bodies[0]);
    try t.expectEqual(@as(usize, 0), loops.total);
    try t.expectEqual(@as(usize, 0), loops.phantom);

    const locs = try countDeadLocals(bodies[0], 4);
    try t.expectEqual(@as(u32, 0), locs.dead);
}

test "a64 jit: exact live_in/dirty_out omits write-only prologue loads, read-only epilogue stores, and preserves fault state" {
    if (!jc.enabled) return error.SkipZigTest;
    const W = jc.W;

    // Acyclic block:
    //   ldr x2, [x0, #0]   ; reads x0 (live_in, read-only), writes x2 (write-only!)
    //   add x3, x2, x1     ; reads x1 (live_in, read-only) & x2, writes x3 (write-only!)
    //   cmp x3, #42        ; writes nzcv (write-only!)
    //   svc #0
    const words = [_]u32{
        0xf940_0002, // ldr x2, [x0]
        0x8b01_0043, // add x3, x2, x1
        0xf100_a87f, // cmp x3, #42
        svc,
    };

    // 1) Structural Wasm check: prologue loads ONLY x0 (off 0) and x1 (off 8) — NEVER x2 (16), x3 (24), or nzcv (264)!
    //    Epilogue stores ONLY x2 (16), x3 (24), nzcv (264) — NEVER x0 (0) or x1 (8)!
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const saved_caps = m.cpu.priv.jit.caps;
        m.cpu.priv.hw_perm_base = 0x1000_0000;
        m.cpu.priv.hw_gran = 4096;
        jc.applyCaps(m.cpu, (saved_caps | jc.cap_mem32 | jc.cap_hw_mmu | jc.cap_relocatable) & ~jc.cap_fast_jit);
        defer jc.applyCaps(m.cpu, saved_caps);

        m.code(0x10000, &words);
        const blk = try m.cpu.lookupIn(tier.Blocks, 0x10000);
        var lim: usize = blk.n;
        const len = try emit.C.emitModule(m.cpu, blk, null, &lim);
        const wasm = m.cpu.priv.jit.buf[0..len];

        var bodies: [4][]const u8 = undefined;
        const nf = WasmScan.funcBodies(wasm, &bodies) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(usize, 1), nf);

        const locs = try countDeadLocals(bodies[0], 4);
        try t.expectEqual(@as(u32, 0), locs.dead);

        var p = WasmScan.skipLocals(bodies[0]) orelse return error.TestUnexpectedResult;
        var seen_exit_block = false;
        var nest: usize = 0;
        var after_exit = false;
        var pro_loaded_x0 = false;
        var pro_loaded_x1 = false;
        while (WasmScan.nextInsn(bodies[0], &p)) |in| {
            if (!seen_exit_block and in.op == W.block and nest == 0) {
                seen_exit_block = true;
                nest = 1;
                continue;
            }
            if (seen_exit_block and !after_exit) {
                if (in.op == W.block or in.op == W.loop or in.op == W.@"if") nest += 1 else if (in.op == W.end) {
                    nest -= 1;
                    if (nest == 0) after_exit = true;
                }
                continue;
            }
            if (!seen_exit_block) {
                if (in.op == W.i64_load and in.mem_off == 0) pro_loaded_x0 = true;
                if (in.op == W.i64_load and in.mem_off == 8) pro_loaded_x1 = true;
                // Write-only x2 (16), x3 (24), and nzcv (264) MUST NOT be loaded in prologue!
                if (in.op == W.i64_load) try t.expect(in.mem_off != 16 and in.mem_off != 24);
                if (in.op == W.i64_load32_u) try t.expect(in.mem_off != 264);
            } else if (after_exit) {
                // Read-only x0 (0) and x1 (8) MUST NOT be stored in epilogue!
                if (in.op == W.i64_store) try t.expect(in.mem_off != 0 and in.mem_off != 8);
            }
        }
        try t.expect(pro_loaded_x0);
        try t.expect(pro_loaded_x1);
    }

    // 2) Full reference execution parity: both hot path (mapped load) AND cold fault path
    //    (unmapped load -> handBack at k=0 must preserve pre-existing x2, x3, nzcv bit-exactly!).
    for ([_]bool{ true, false }) |mapped| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var ref = try Machine.init(t.allocator);
        defer ref.deinit();
        for ([_]*Machine{ &m, &ref }) |x| {
            x.code(0x10000, &words);
            if (mapped) {
                const dpa = x.frame();
                std.mem.writeInt(u64, x.bytes(dpa)[0..8], 100, .little);
                x.map(0x20000, dpa, 2 | 4);
            }
            x.regs = .{ .pc = 0x10000 };
            x.regs.x[0] = 0x20000;
            x.regs.x[1] = 23;
            x.regs.x[2] = 0xdead_beef_cafe_1111;
            x.regs.x[3] = 0x1234_5678_9abc_def0;
            x.regs.nzcv = 0xa000_0000;
        }
        const expected_ev: u32 = if (mapped) mach.EV_SYSCALL else mach.EV_FAULT;
        try t.expectEqual(expected_ev, m.run(100));
        try t.expectEqual(expected_ev, ref.runRef(100));
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    }
}

test "a64 jit: module-shared $xfer_exit deduplicates multi-cluster chainOut tails and preserves parity" {
    if (!jc.enabled) return error.SkipZigTest;
    const W = jc.W;
    const blEnc = struct {
        fn f(pc: u64, dst: u64) u32 {
            return 0x9400_0000 | (@as(u32, @truncate((dst -% pc) >> 2)) & 0x3ff_ffff);
        }
    }.f;

    // Two separate natural loops (Loop A: 2 blocks, Loop B: 2 blocks) -> SCC clustering
    // keeps them in 2 separate cluster functions + 1 shared `$xfer_exit` (`func 3`).
    var page0: [0x60]u32 = @splat(svc);
    // Loop A (0x10000, 0x10010): calls Loop B, decrements x1 until 0 -> exits to 0x10080 (svc)
    page0[0] = 0x9100_0400; // 0x10000: add x0, x0, #1
    page0[1] = blEnc(0x10004, 0x10040); // bl LoopB
    page0[2] = 0xf100_0421; // 0x10008 (ret site): subs x1, x1, #1
    page0[3] = 0x54ff_ffa1; // 0x1000c: b.ne 0x10000
    page0[4] = b(0x10010, 0x10080); // 0x10010: b 0x10080
    // Loop B (0x10040, 0x10048): inner loop adding x0 += 2 for x2 iterations, then ret
    page0[16] = 0x9100_0800; // 0x10040: add x0, x0, #2
    page0[17] = 0xf100_0442; // 0x10044: subs x2, x2, #1
    page0[18] = 0x5400_0040; // 0x10048: b.eq 0x10050 (ret)
    page0[19] = b(0x1004c, 0x10040); // 0x1004c: b 0x10040
    page0[20] = 0xd280_0062; // 0x10050: mov x2, #3
    page0[21] = 0xd65f_03c0; // 0x10054: ret x30
    // External exit target (0x10080)
    page0[32] = svc;

    // 1) Structural Wasm check: nc >= 2 clusters + 1 shared `$xfer_exit`, exact 1 `return_call_indirect`,
    //    cluster funcs tail-call `$xfer_exit`, `func 0` never references `$xfer_exit` in its entry dispatch,
    //    0 phantom loops, and 0 dead locals across every function!
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const saved_caps = m.cpu.priv.jit.caps;
        jc.applyCaps(m.cpu, (saved_caps | jc.cap_mem32 | jc.cap_v2 | jc.cap_tail | jc.cap_chain | jc.cap_relocatable) & ~jc.cap_fast_jit);
        defer jc.applyCaps(m.cpu, saved_caps);
        m.code(0x10000, &page0);

        var rg: jc.Region = .{ .cpu = m.cpu };
        for ([_]u64{ 0x10000, 0x10008, 0x10010, 0x10040, 0x10050 }) |pc| {
            const blk = try m.cpu.lookupIn(tier.Blocks, pc);
            rg.idx[rg.n] = @intCast((@intFromPtr(blk) - @intFromPtr(m.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
            rg.n += 1;
        }
        var lim: usize = rg.block(0).n;
        const len = try emit.C.emitModule(m.cpu, rg.block(0), &rg, &lim);
        const wasm = m.cpu.priv.jit.buf[0..len];

        var bodies: [16][]const u8 = undefined;
        const nf = WasmScan.funcBodies(wasm, &bodies) orelse return error.TestUnexpectedResult;
        // func 0 (`f`) + >= 2 clusters + 1 shared `$xfer_exit` => nf >= 4!
        try t.expect(nf >= 4);
        const xfer_fn: i64 = @intCast(nf - 1);

        // `func 0` entry dispatch must NEVER tail-call `$xfer_exit`!
        {
            var p = WasmScan.skipLocals(bodies[0]) orelse return error.TestUnexpectedResult;
            while (WasmScan.nextInsn(bodies[0], &p)) |in| {
                if (in.op == W.return_call) try t.expect(in.val != xfer_fn);
            }
        }

        // Exactly ONE `return_call_indirect` in the entire module (inside `$xfer_exit`),
        // every cluster func tail-calls `$xfer_exit`, 0 phantom loops, 0 dead locals!
        var total_rci: usize = 0;
        var xfer_rci: usize = 0;
        var cluster_rc_xfer: usize = 0;
        for (1..nf) |fi| {
            const loops = try countBodyLoops(bodies[fi]);
            try t.expectEqual(@as(usize, 0), loops.phantom);
            const locs = try countDeadLocals(bodies[fi], 4);
            try t.expectEqual(@as(u32, 0), locs.dead);
            var p = WasmScan.skipLocals(bodies[fi]) orelse return error.TestUnexpectedResult;
            while (WasmScan.nextInsn(bodies[fi], &p)) |in| {
                if (in.op == 0x13) {
                    total_rci += 1;
                    if (fi == nf - 1) xfer_rci += 1;
                }
                if (fi < nf - 1 and in.op == W.return_call and in.val == xfer_fn) {
                    cluster_rc_xfer += 1;
                }
            }
        }
        try t.expectEqual(@as(usize, 1), total_rci);
        try t.expectEqual(@as(usize, 1), xfer_rci);
        try t.expectEqual(nf - 2, cluster_rc_xfer);
    }

    // 2) Full reference execution parity through v2 cluster transfers + shared `$xfer_exit`!
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var ref = try Machine.init(t.allocator);
        defer ref.deinit();
        for ([_]*Machine{ &m, &ref }) |x| {
            x.code(0x10000, &page0);
            x.regs = .{ .pc = 0x10000 };
            x.regs.x[0] = 0;
            x.regs.x[1] = 25;
            x.regs.x[2] = 3;
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(50_000));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(50_000));
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    }
}

test "a64 jit: single_load_straddle uses i32.load16_u+select on coalesced spans and preserves guard-page faults" {
    if (!jc.enabled) return error.SkipZigTest;
    const W = jc.W;

    // Coalesced 16-byte scalar span (`len = 16`, `set_span_flag = true`):
    const words = [_]u32{
        0xf940_0001, // ldr x1, [x0, #0]
        0xf940_0402, // ldr x2, [x0, #8]
        0x8b02_0023, // add x3, x1, x2
        svc,
    };

    // 1) Structural Wasm check: single `i32.load16_u` + `select` (zero second `i32.load16_u` straddle branch!).
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const saved_caps = m.cpu.priv.jit.caps;
        m.cpu.priv.hw_perm_base = 0x1000_0000;
        m.cpu.priv.hw_gran = 4096;
        jc.applyCaps(m.cpu, jc.cap_available | jc.cap_mem32 | jc.cap_simd | jc.cap_hw_mmu | jc.cap_relocatable);
        defer jc.applyCaps(m.cpu, saved_caps);

        m.code(0x10000, &words);
        const blk = try m.cpu.lookupIn(tier.Blocks, 0x10000);
        var lim: usize = blk.n;
        const len = try emit.C.emitModule(m.cpu, blk, null, &lim);
        const wasm = m.cpu.priv.jit.buf[0..len];

        var bodies: [4][]const u8 = undefined;
        const nf = WasmScan.funcBodies(wasm, &bodies) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(usize, 1), nf);

        var load16_cnt: usize = 0;
        var select_cnt: usize = 0;
        var p = WasmScan.skipLocals(bodies[0]) orelse return error.TestUnexpectedResult;
        while (WasmScan.nextInsn(bodies[0], &p)) |in| {
            if (in.op == W.i32_load16_u) load16_cnt += 1;
            if (in.op == W.select) select_cnt += 1;
        }
        try t.expectEqual(@as(usize, 1), load16_cnt);
        try t.expect(select_cnt >= 1);
    }

    // 2) Bit-exact parity across 3 boundary cases:
    //    Case A: [0x20ff0, 0x21000) with UNMAPPED guard page at 0x21000 -> MUST succeed!
    //    Case B: [0x20ff8, 0x21008) with BOTH 0x20000 and 0x21000 mapped -> MUST succeed!
    //    Case C: [0x20ff8, 0x21008) with UNMAPPED guard page at 0x21000 -> MUST fault identically!
    const cases = [_]struct { va: u64, map_next: bool, ev: u32 }{
        .{ .va = 0x20ff0, .map_next = false, .ev = mach.EV_SYSCALL },
        .{ .va = 0x20ff8, .map_next = true, .ev = mach.EV_SYSCALL },
        .{ .va = 0x20ff8, .map_next = false, .ev = mach.EV_FAULT },
    };
    for (cases) |tc| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var ref = try Machine.init(t.allocator);
        defer ref.deinit();
        for ([_]*Machine{ &m, &ref }) |x| {
            x.code(0x10000, &words);
            const p0 = x.frame();
            std.mem.writeInt(u64, x.bytes(p0)[0xff0..0xff8], 0x1111_2222_3333_4444, .little);
            std.mem.writeInt(u64, x.bytes(p0)[0xff8..0x1000], 0x5555_6666_7777_8888, .little);
            x.map(0x20000, p0, 2 | 4);
            if (tc.map_next) {
                const p1 = x.frame();
                std.mem.writeInt(u64, x.bytes(p1)[0x000..0x008], 0xaaaa_bbbb_cccc_dddd, .little);
                x.map(0x21000, p1, 2 | 4);
            }
            x.regs = .{ .pc = 0x10000 };
            x.regs.x[0] = tc.va;
        }
        try t.expectEqual(tc.ev, m.run(100));
        try t.expectEqual(tc.ev, ref.runRef(100));
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m.regs));
    }
}

test "a64 jit: cap_relocatable emits byte-for-byte identical regions across different Block arena slots, b.op indices, and CPU addresses" {
    if (!jc.enabled) return error.SkipZigTest;
    const blEnc = struct {
        fn f(pc: u64, dst: u64) u32 {
            return 0x9400_0000 | (@as(u32, @truncate((dst -% pc) >> 2)) & 0x3ff_ffff);
        }
    }.f;
    const cbzEnc = struct {
        fn f(nz: bool, rt: u32, pc: u64, dst: u64) u32 {
            const off19 = @as(u32, @truncate((dst -% pc) >> 2)) & 0x7ffff;
            return 0xb400_0000 | (@as(u32, @intFromBool(nz)) << 24) | (off19 << 5) | rt;
        }
    }.f;

    // Multi-block region with conditional branches, cross-region BL + home return site
    // (exercises emitMember l_cur, checkedEntry/checkedEntryPrePrologue, AND emitRasPush),
    // plus an external callee on page 1 (0x20000).
    var page0: [0x60]u32 = @splat(svc);
    // 0x10000 (m0): add x0, x0, #1; cbz x1, 0x10014; fallthrough -> 0x10008
    page0[0] = 0x9100_0400; // add x0, x0, #1
    page0[1] = cbzEnc(false, 1, 0x10004, 0x10014);
    // 0x10008 (m1): subs x1, x1, #1; bl 0x20000 (external callee -> emitRasPush for ret_pc = 0x10010!)
    page0[2] = 0xf100_0421; // subs x1, x1, #1
    page0[3] = blEnc(0x1000c, 0x20000);
    // 0x10010 (m2, return site): b 0x10000
    page0[4] = b(0x10010, 0x10000);
    // 0x10014 (m3): add x0, x0, #7; ldr x2, [x20]; add x0, x0, x2; svc #0
    page0[5] = 0x9100_1c00; // add x0, x0, #7
    page0[6] = 0xf940_0282; // ldr x2, [x20]
    page0[7] = 0x8b02_0000; // add x0, x0, x2
    page0[8] = svc;

    // External callee at 0x20000: add x0, x0, #3; ret x30
    const page1 = [_]u32{
        0x9100_0c00, // add x0, x0, #3
        0xd65f_03c0, // ret x30
    };
    // Dummy colliding blocks at 0x18000 (same blockSet as 0x10000: (0x8000 >> 2) == 8192 == nsets_default,
    // wait: blockSet folds (pc >> 2) ^ (pc >> 15); 0x10000 ^ 0x18000 differs in bit 15 ->
    // 0x10000 and 0x10000 + 0x4000000? Let's compute exact colliding PCs dynamically!).
    const dummy_page = [_]u32{ 0xd503_201f, svc }; // nop; svc

    const pcs = [_]u64{ 0x10000, 0x10008, 0x10010, 0x10014 };

    // 1) Direct emitModule byte-for-byte identity across BOTH mem32/mem64, BOTH v1/v2,
    //    AND BOTH ro_sealed=true and ro_sealed=false when m1 and m2 have DIFFERENT
    //    CPU addresses, DIFFERENT Block arena slots (ways), AND DIFFERENT b.op indices!
    for ([_]bool{ false, true }) |ro_sealed| {
        var m1 = try Machine.init(t.allocator);
        defer m1.deinit();
        var m2 = try Machine.init(t.allocator);
        defer m2.deinit();
        try t.expect(@intFromPtr(m1.cpu) != @intFromPtr(m2.cpu));

        for ([_]*Machine{ &m1, &m2 }) |m| {
            const pa0 = m.frame();
            @memcpy(m.bytes(pa0)[0 .. page0.len * 4], std.mem.sliceAsBytes(&page0));
            // R|X (2|8) for RO-sealed, R|W|X (2|4|8) for non-RO-sealed.
            m.map(0x10000, pa0, if (ro_sealed) (2 | 8) else (2 | 4 | 8));
            const pa1 = m.frame();
            @memcpy(m.bytes(pa1)[0 .. page1.len * 4], std.mem.sliceAsBytes(&page1));
            m.map(0x20000, pa1, if (ro_sealed) (2 | 8) else (2 | 4 | 8));
        }

        // Pollute m2's block sets with a colliding VA (bit 28: shifted right by 2 and 15, both bits clear in 13-bit set_mask)
        // AND bump m2's nursery/tenured op counter so every block in m2 gets a DIFFERENT way AND a DIFFERENT b.op!
        const coll_base: u64 = 0x10000 + (@as(u64, 1) << 28);
        const dpa = m2.frame();
        @memcpy(m2.bytes(dpa)[0 .. dummy_page.len * 4], std.mem.sliceAsBytes(&dummy_page));
        m2.map(coll_base, dpa, 2 | 8);
        for (pcs) |pc| {
            const cpc = pc + (@as(u64, 1) << 28);
            try t.expectEqual(m2.cpu.blockSet(pc), m2.cpu.blockSet(cpc));
            const dbl = try m2.cpu.lookupIn(tier.Blocks, cpc);
            m2.cpu.tenure(dbl, emit.slots(dbl));
        }

        var rg1: jc.Region = .{ .cpu = m1.cpu };
        var rg2: jc.Region = .{ .cpu = m2.cpu };
        for (pcs) |pc| {
            const b1 = try m1.cpu.lookupIn(tier.Blocks, pc);
            const b2 = try m2.cpu.lookupIn(tier.Blocks, pc);
            const idx1: u32 = @intCast((@intFromPtr(b1) - @intFromPtr(m1.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
            const idx2: u32 = @intCast((@intFromPtr(b2) - @intFromPtr(m2.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
            try t.expect(idx1 != idx2);
            try t.expect(b1.op != b2.op);
            rg1.idx[rg1.n] = idx1;
            rg1.n += 1;
            rg2.idx[rg2.n] = idx2;
            rg2.n += 1;
        }

        const host_caps = m1.cpu.priv.jit.caps;
        var wasm1_copy: [jc.buf_size]u8 = undefined;
        for ([_]bool{ false, true }) |mem32| {
            for ([_]bool{ false, true }) |v2| {
                const base_c = (host_caps & ~(jc.cap_mem32 | jc.cap_v2 | jc.cap_relocatable | jc.cap_ro_zero_smc | jc.cap_fast_jit)) |
                    (if (mem32) jc.cap_mem32 else 0) |
                    (if (v2) jc.cap_v2 else 0) |
                    jc.cap_chain | jc.cap_tail | jc.cap_no_branch_hint | jc.cap_no_warm |
                    (if (ro_sealed) jc.cap_ro_zero_smc else 0);

                // Relocatable: MUST produce byte-for-byte identical Wasm despite different
                // CPU addresses, different Block arena slots, and different b.op indices!
                jc.applyCaps(m1.cpu, base_c | jc.cap_relocatable);
                jc.applyCaps(m2.cpu, base_c | jc.cap_relocatable);
                m1.cpu.priv.jit.chain = true;
                m2.cpu.priv.jit.chain = true;
                var lim1: usize = rg1.block(0).n;
                var lim2: usize = rg2.block(0).n;
                const len1 = try emit.C.emitModule(m1.cpu, rg1.block(0), &rg1, &lim1);
                @memcpy(wasm1_copy[0..len1], m1.cpu.priv.jit.buf[0..len1]);
                const len2 = try emit.C.emitModule(m2.cpu, rg2.block(0), &rg2, &lim2);
                try t.expectEqualSlices(u8, wasm1_copy[0..len1], m2.cpu.priv.jit.buf[0..len2]);

                // Structural codegen check: `PoolEntry.members` stores precomputed
                // `boff` (ZERO `mul @sizeOf(Block)` anywhere!) and `l_pool` is hoisted
                // ONCE per function prologue (at most 1 `mul @sizeOf(PoolEntry)` per
                // function; ZERO inside hot loops, `emitStaleCheck`, `emitRasPush`, or `storeCur`).
                var bodies: [16][]const u8 = undefined;
                const nf = WasmScan.funcBodies(wasm1_copy[0..len1], &bodies) orelse return error.TestUnexpectedResult;
                for (0..nf) |fi| {
                    var block_muls: usize = 0;
                    var pool_muls: usize = 0;
                    var prev_in: WasmScan.Insn = .{ .op = 0 };
                    var p = WasmScan.skipLocals(bodies[fi]) orelse return error.TestUnexpectedResult;
                    while (WasmScan.nextInsn(bodies[fi], &p)) |in| {
                        if (in.op == jc.W.i32_mul or in.op == jc.W.i64_mul) {
                            if ((prev_in.op == jc.W.i32_const or prev_in.op == jc.W.i64_const) and prev_in.val == @sizeOf(kwemu.Block)) {
                                block_muls += 1;
                            }
                            if ((prev_in.op == jc.W.i32_const or prev_in.op == jc.W.i64_const) and prev_in.val == @sizeOf(jc.PoolEntry)) {
                                pool_muls += 1;
                            }
                        }
                        prev_in = in;
                    }
                    try t.expectEqual(@as(usize, 0), block_muls);
                    try t.expect(pool_muls <= 1);
                }

                // Non-relocatable: MUST differ (proves the test actually exercises baked slot offsets).
                jc.applyCaps(m1.cpu, base_c);
                jc.applyCaps(m2.cpu, base_c);
                m1.cpu.priv.jit.chain = true;
                m2.cpu.priv.jit.chain = true;
                lim1 = rg1.block(0).n;
                lim2 = rg2.block(0).n;
                const nlen1 = try emit.C.emitModule(m1.cpu, rg1.block(0), &rg1, &lim1);
                @memcpy(wasm1_copy[0..nlen1], m1.cpu.priv.jit.buf[0..nlen1]);
                const nlen2 = try emit.C.emitModule(m2.cpu, rg2.block(0), &rg2, &lim2);
                try t.expect(!std.mem.eql(u8, wasm1_copy[0..nlen1], m2.cpu.priv.jit.buf[0..nlen2]));
            }
        }
    }

    // 2) End-to-end execution parity + byte-for-byte identical compiled Wasm via `m.run`
    //    across different Block arena slots (both RO-sealed and non-RO-sealed)!
    for ([_]bool{ false, true }) |ro_sealed| {
        var m1 = try Machine.init(t.allocator);
        defer m1.deinit();
        var m2 = try Machine.init(t.allocator);
        defer m2.deinit();
        var ref = try Machine.init(t.allocator);
        defer ref.deinit();

        for ([_]*Machine{ &m1, &m2, &ref }) |m| {
            const pa0 = m.frame();
            @memcpy(m.bytes(pa0)[0 .. page0.len * 4], std.mem.sliceAsBytes(&page0));
            m.map(0x10000, pa0, if (ro_sealed) (2 | 8) else (2 | 4 | 8));
            const pa1 = m.frame();
            @memcpy(m.bytes(pa1)[0 .. page1.len * 4], std.mem.sliceAsBytes(&page1));
            m.map(0x20000, pa1, if (ro_sealed) (2 | 8) else (2 | 4 | 8));
            m.mapData(0x40000, 1);
            std.mem.writeInt(u64, m.at(0x40000)[0..8], 0x55aa, .little);
        }

        // Shift m2's block slots & op indices via colliding dummy blocks.
        const coll_base: u64 = 0x10000 + (@as(u64, 1) << 28);
        const dpa = m2.frame();
        @memcpy(m2.bytes(dpa)[0 .. dummy_page.len * 4], std.mem.sliceAsBytes(&dummy_page));
        m2.map(coll_base, dpa, 2 | 8);
        for (pcs) |pc| {
            const dbl = try m2.cpu.lookupIn(tier.Blocks, pc + (@as(u64, 1) << 28));
            m2.cpu.tenure(dbl, emit.slots(dbl));
        }

        const host_caps = m1.cpu.priv.jit.caps;
        const run_caps = (host_caps | jc.cap_relocatable | (if (ro_sealed) jc.cap_ro_zero_smc else 0)) &
            ~(if (ro_sealed) @as(u32, 0) else jc.cap_ro_zero_smc);
        var mod1_buf: [jc.buf_size]u8 = undefined;

        jc.applyCaps(m1.cpu, run_caps);
        for (pcs) |pc| _ = try m1.cpu.lookupIn(tier.Blocks, pc);
        m1.cpu.priv.jit.max_bytes = 0;
        m1.regs = .{ .pc = 0x10000 };
        m1.regs.x[0] = 10;
        m1.regs.x[1] = 12;
        m1.regs.x[20] = 0x40000;
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m1.run(5000));
        const len1 = m1.cpu.priv.jit.max_bytes;
        try t.expect(len1 > 0);
        @memcpy(mod1_buf[0..len1], m1.cpu.priv.jit.buf[0..len1]);
        m1.cpu.resetCache();

        jc.applyCaps(m2.cpu, run_caps);
        // Decode m2's blocks in REVERSE order too (tests orderRegionRpo canonicalization!).
        var ri: usize = pcs.len;
        while (ri > 0) {
            ri -= 1;
            _ = try m2.cpu.lookupIn(tier.Blocks, pcs[ri]);
        }
        m2.cpu.priv.jit.max_bytes = 0;
        m2.regs = .{ .pc = 0x10000 };
        m2.regs.x[0] = 10;
        m2.regs.x[1] = 12;
        m2.regs.x[20] = 0x40000;
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m2.run(5000));
        const len2 = m2.cpu.priv.jit.max_bytes;

        ref.regs = .{ .pc = 0x10000 };
        ref.regs.x[0] = 10;
        ref.regs.x[1] = 12;
        ref.regs.x[20] = 0x40000;
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(5000));
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m1.regs));
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref.regs), std.mem.asBytes(&m2.regs));
        try t.expectEqualSlices(u8, mod1_buf[0..len1], m2.cpu.priv.jit.buf[0..len2]);
        m2.cpu.resetCache();
    }
}

test "a64 jit: size-budgeted small-function batching packs warm siblings up to budget while large functions compile standalone" {
    if (!jc.enabled) return error.SkipZigTest;

    // 1) 4 small independent warm functions (12 insns each = 48 insns < batch_small_insns_max)
    //    on one 4 KiB RO page with CAP_V2 | CAP_CHAIN | CAP_RELOCATABLE | CAP_RO_ZERO_SMC:
    //    compiling F0 batches F0..F3 into ONE multi-function Wasm module!
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var ref = try Machine.init(t.allocator);
        defer ref.deinit();

        var page0: [0x200]u32 = @splat(svc);
        const fn_pcs = [_]u64{ 0x10000, 0x10040, 0x10080, 0x100c0 };
        for (fn_pcs, 0..) |fpc, fi| {
            const wi: usize = @intCast((fpc - 0x10000) >> 2);
            for (0..11) |k| {
                page0[wi + k] = 0x9100_0400 | (@as(u32, @intCast(fi + 1)) << 10); // add x0, x0, #(fi+1)
            }
            page0[wi + 11] = svc;
        }
        for ([_]*Machine{ &m, &ref }) |x| {
            const pa = x.frame();
            @memcpy(x.bytes(pa)[0 .. page0.len * 4], std.mem.sliceAsBytes(&page0));
            x.map(0x10000, pa, 2 | 8);
        }

        const saved_caps = m.cpu.priv.jit.caps;
        jc.applyCaps(m.cpu, (saved_caps | jc.cap_v2 | jc.cap_chain | jc.cap_tail | jc.cap_relocatable | jc.cap_ro_zero_smc) & ~(jc.cap_eager | jc.cap_fast_jit));
        defer jc.applyCaps(m.cpu, saved_caps);
        m.cpu.priv.jit.threshold = 1024;
        m.cpu.priv.jit.chain = true;

        // Warm F1, F2, F3 past `threshold >> 6` (16 insns) without hitting `threshold` (1024).
        for (fn_pcs[1..]) |fpc| {
            for (0..4) |_| {
                m.regs = .{ .pc = fpc };
                try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
            }
        }
        try t.expectEqual(@as(u64, 0), m.cpu.priv.jit.compiles);

        // Now drive F0 across threshold -> single compile MUST batch F0..F3 together!
        for (0..90) |_| {
            m.regs = .{ .pc = fn_pcs[0] };
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        }
        try t.expectEqual(@as(u64, 1), m.cpu.priv.jit.compiles);

        // Verify all 4 small functions share the exact same compiled pool slot!
        const b0 = try m.cpu.lookupIn(tier.Blocks, fn_pcs[0]);
        const s0 = jc.slotOf(b0);
        try t.expect(s0 != 0);
        for (fn_pcs[1..]) |fpc| {
            const bf = try m.cpu.lookupIn(tier.Blocks, fpc);
            try t.expectEqual(s0, jc.slotOf(bf));
        }

        // Verify parity executing each batched function out of the shared v2 module!
        for (fn_pcs) |fpc| {
            m.regs = .{ .pc = fpc };
            m.regs.x[0] = 100;
            ref.regs = .{ .pc = fpc };
            ref.regs.x[0] = 100;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), ref.runRef(100));
            try t.expectEqual(ref.regs.x[0], m.regs.x[0]);
        }
    }

    // 2) Large function (`>= batch_small_insns_max = 256` insns across 6 blocks) compiles
    //    STANDALONE without pulling an unrelated warm small sibling function on the same page!
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();

        var page0: [0x380]u32 = @splat(svc);
        // Large function L: 6 chained blocks of 48 insns each = 288 insns (> 256).
        // Each block ends with `cbz x1, next_blk` (x1 != 0 -> falls through to next_blk, preventing inline merge).
        const cbzEnc = struct {
            fn f(rt: u32, pc: u64, dst: u64) u32 {
                const off19 = @as(u32, @truncate((dst -% pc) >> 2)) & 0x7ffff;
                return 0xb400_0000 | (off19 << 5) | rt;
            }
        }.f;
        for (0..6) |bi| {
            const base_w = bi * 48;
            const blk_pc = 0x10000 + base_w * 4;
            for (0..47) |k| page0[base_w + k] = 0x9100_0400; // add x0, x0, #1
            if (bi < 5) {
                page0[base_w + 47] = cbzEnc(1, blk_pc + 47 * 4, blk_pc + 48 * 4);
            } else {
                page0[base_w + 47] = svc;
            }
        }
        // Unrelated small sibling function S at 0x10800 (16 insns).
        const sib_pc: u64 = 0x10800;
        const sib_w: usize = @intCast((sib_pc - 0x10000) >> 2);
        for (0..15) |k| page0[sib_w + k] = 0x9100_0800; // add x0, x0, #2
        page0[sib_w + 15] = svc;

        const pa = m.frame();
        @memcpy(m.bytes(pa)[0 .. page0.len * 4], std.mem.sliceAsBytes(&page0));
        m.map(0x10000, pa, 2 | 8);

        const saved_caps = m.cpu.priv.jit.caps;
        jc.applyCaps(m.cpu, (saved_caps | jc.cap_v2 | jc.cap_chain | jc.cap_tail | jc.cap_relocatable | jc.cap_ro_zero_smc) & ~(jc.cap_eager | jc.cap_fast_jit));
        defer jc.applyCaps(m.cpu, saved_caps);
        m.cpu.priv.jit.threshold = 1024;
        m.cpu.priv.jit.chain = true;

        // Warm S past `threshold >> 6` without compiling it.
        for (0..10) |_| {
            m.regs = .{ .pc = sib_pc };
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        }
        // Run L once to decode all 6 blocks, then drive L[0] past threshold.
        for (0..25) |_| {
            m.regs = .{ .pc = 0x10000 };
            m.regs.x[1] = 1;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(500));
        }
        const bl0 = try m.cpu.lookupIn(tier.Blocks, 0x10000);
        const bsib = try m.cpu.lookupIn(tier.Blocks, sib_pc);
        try t.expect(jc.slotOf(bl0) != 0);
        // Large function L MUST compile standalone: unrelated sibling S stays uncompiled!
        try t.expectEqual(@as(u32, 0), jc.slotOf(bsib));
    }

    // 3) Budget cap `max(sum(f.size)) <= batch_small_insns_max` + coarse-bucket determinism:
    //    10 warm small independent functions (40 insns each = 400 insns > 256, separated by
    //    4-word gaps so `SVC #0` fallthrough does not statically chain them) on one page:
    //    batch MUST cap total insns <= 256 AND emit byte-for-byte identical Wasm despite
    //    jittered sibling warm counts within the same coarse heat bucket!
    {
        var page0: [0x200]u32 = @splat(0xd503_201f); // nop padding between functions
        var fn_pcs: [10]u64 = undefined;
        for (0..10) |fi| {
            const base_w = fi * 44;
            fn_pcs[fi] = 0x10000 + base_w * 4;
            for (0..39) |k| page0[base_w + k] = 0x9100_0400 | (@as(u32, @intCast(fi + 1)) << 10);
            page0[base_w + 39] = svc;
        }

        var wasm1: [jc.buf_size]u8 = undefined;
        var len1: usize = 0;
        for ([_]u32{ 0, 1 }) |run_idx| {
            var m = try Machine.init(t.allocator);
            defer m.deinit();
            const pa = m.frame();
            @memcpy(m.bytes(pa)[0 .. page0.len * 4], std.mem.sliceAsBytes(&page0));
            m.map(0x10000, pa, 2 | 8);

            const saved_caps = m.cpu.priv.jit.caps;
            jc.applyCaps(m.cpu, (saved_caps | jc.cap_v2 | jc.cap_chain | jc.cap_tail | jc.cap_relocatable | jc.cap_ro_zero_smc | jc.cap_no_branch_hint) & ~(jc.cap_eager | jc.cap_fast_jit));
            defer jc.applyCaps(m.cpu, saved_caps);
            m.cpu.priv.jit.threshold = 4096;
            m.cpu.priv.jit.chain = true;

            // Warm F1..F9 with slightly different counts between run 0 and run 1
            // (all inside the same coarse bucket `[threshold >> 6, threshold >> 2)`).
            for (fn_pcs[1..], 1..) |fpc, fi| {
                const iters: usize = if (run_idx == 0) (4 + (fi & 1)) else (5 - (fi & 1));
                for (0..iters) |_| {
                    m.regs = .{ .pc = fpc };
                    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
                }
            }
            m.cpu.priv.jit.max_bytes = 0;
            for (0..110) |_| {
                m.regs = .{ .pc = fn_pcs[0] };
                try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
            }
            const b0 = try m.cpu.lookupIn(tier.Blocks, fn_pcs[0]);
            const s0 = jc.slotOf(b0);
            try t.expect(s0 != 0);
            var batched_insns: u32 = 0;
            var batched_fns: usize = 0;
            for (fn_pcs) |fpc| {
                const bf = try m.cpu.lookupIn(tier.Blocks, fpc);
                if (jc.slotOf(bf) == s0) {
                    batched_insns += bf.ninsn;
                    batched_fns += 1;
                }
            }
            // Packed multiple small functions, strictly within `batch_small_insns_max` (6 * 40 = 240 <= 256)!
            try t.expect(batched_fns >= 4 and batched_fns <= 6);
            try t.expect(batched_insns <= jc.batch_small_insns_max);
            const cur_len = m.cpu.priv.jit.max_bytes;
            if (run_idx == 0) {
                len1 = cur_len;
                @memcpy(wasm1[0..len1], m.cpu.priv.jit.buf[0..len1]);
            } else {
                try t.expectEqualSlices(u8, wasm1[0..len1], m.cpu.priv.jit.buf[0..cur_len]);
            }
        }
    }
}

fn readWasmUleb(buf: []const u8, pos: *usize) !u64 {
    var v: u64 = 0;
    var sh: u7 = 0;
    while (pos.* < buf.len) {
        const byte = buf[pos.*];
        pos.* += 1;
        if (sh < 64) v |= @as(u64, byte & 0x7f) << @intCast(sh);
        if ((byte & 0x80) == 0) return v;
        if (sh >= 63) return error.InvalidWasm;
        sh += 7;
    }
    return error.InvalidWasm;
}


test "a64 jit abi: kwemu.abi v1 custom section roundtrip, exact offsets, locals, and exit sites" {
    if (!jc.enabled) return error.SkipZigTest;
    const base: u64 = 0x10000;
    // Single-block RO-sealed function at `base`:
    //   add x0, x0, x1
    //   adds x2, x0, #5
    //   cbz x3, target_side   (side exit -> site_kind 0 = chain_branch)
    //   bl  target_callee     (cross-page direct BL -> site_kind 1 = direct_bl_call)
    // target_side @ base + 0x40: add x0, x0, #9; svc
    // target_callee @ base + 0x1000 (second RO-sealed page): add x0, x0, #3; ret
    const target_side: u64 = base + 0x40;
    const target_callee: u64 = base + 0x1000;
    const off19 = @as(u32, @truncate((target_side -% (base + 8)) >> 2)) & 0x7ffff;
    const off26 = @as(u32, @truncate((target_callee -% (base + 12)) >> 2)) & 0x03ff_ffff;
    var page0: [32]u32 = @splat(svc);
    page0[0] = 0x8b01_0000; // add x0, x0, x1
    page0[1] = 0xb100_1402; // adds x2, x0, #5
    page0[2] = 0xb400_0000 | (off19 << 5) | 3; // cbz x3, target_side
    page0[3] = 0x9400_0000 | off26; // bl target_callee
    page0[4] = svc; // return site
    page0[16] = 0x9100_2400; // add x0, x0, #9
    page0[17] = svc;
    const page1 = [_]u32{
        0x9100_0c00, // add x0, x0, #3
        0xd65f_03c0, // ret
    };

    var m = try Machine.init(t.allocator);
    defer m.deinit();
    const pa0 = m.frame();
    @memcpy(m.bytes(pa0)[0 .. page0.len * 4], std.mem.sliceAsBytes(&page0));
    m.map(base, pa0, 2 | 8); // RX RO-sealed
    const pa1 = m.frame();
    @memcpy(m.bytes(pa1)[0 .. page1.len * 4], std.mem.sliceAsBytes(&page1));
    m.map(target_callee, pa1, 2 | 8); // RX RO-sealed

    const saved_caps = m.cpu.priv.jit.caps;
    // Force single-function relocatable compile (`region_max = 1`, `cap_relocatable`, `cap_ro_zero_smc`).
    jc.applyCaps(m.cpu, (saved_caps | jc.cap_relocatable | jc.cap_ro_zero_smc | jc.cap_chain) & ~(jc.cap_v2 | jc.cap_eager | jc.cap_fast_jit));
    defer jc.applyCaps(m.cpu, saved_caps);
    m.cpu.priv.jit.region_max = 1;
    m.cpu.priv.jit.threshold = 16;

    // Run until entry block compiles as a single-function relocatable module.
    // Note: first run decodes `target_callee` as RO-sealed before `base` compiles on run 4.
    var captured: [jc.buf_size]u8 = undefined;
    var captured_len: usize = 0;
    for (0..10) |_| {
        const b0_pre = try m.cpu.lookupIn(tier.Blocks, base);
        const had_slot = jc.slotOf(b0_pre) != 0;
        m.cpu.priv.jit.max_bytes = 0;
        m.regs = .{ .pc = base };
        m.regs.x[0] = 10;
        m.regs.x[1] = 20;
        m.regs.x[3] = 1; // fall through past cbz to bl target_callee -> ret -> svc
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100));
        try t.expectEqual(@as(u64, 33), m.regs.x[0]);
        const b0 = try m.cpu.lookupIn(tier.Blocks, base);
        if (!had_slot and jc.slotOf(b0) != 0 and captured_len == 0) {
            captured_len = m.cpu.priv.jit.max_bytes;
            @memcpy(captured[0..captured_len], m.cpu.priv.jit.buf[0..captured_len]);
            break;
        }
    }
    try t.expect(captured_len > 128);
    const wbuf = captured[0..captured_len];

    // Parse Code section (func 0 code bytes after local declarations) and "kwemu.abi".
    var pos: usize = 8;
    var func0_code: []const u8 = &.{};
    var abi_pay: []const u8 = &.{};
    while (pos < wbuf.len) {
        const sid = wbuf[pos];
        pos += 1;
        const ssz: usize = @intCast(try readWasmUleb(wbuf, &pos));
        const send = pos + ssz;
        if (sid == 10) {
            var p = pos;
            const nfn = try readWasmUleb(wbuf, &p);
            try t.expectEqual(@as(u64, 1), nfn);
            const bsz: usize = @intCast(try readWasmUleb(wbuf, &p));
            const bend = p + bsz;
            const ng = try readWasmUleb(wbuf, &p);
            for (0..@intCast(ng)) |_| {
                _ = try readWasmUleb(wbuf, &p);
                p += 1;
            }
            func0_code = wbuf[p..bend];
        } else if (sid == 0) {
            var p = pos;
            const nlen: usize = @intCast(try readWasmUleb(wbuf, &p));
            const sname = wbuf[p .. p + nlen];
            p += nlen;
            if (std.mem.eql(u8, sname, "kwemu.abi")) {
                abi_pay = wbuf[p..send];
            }
        }
        pos = send;
    }
    try t.expect(func0_code.len > 16);
    try t.expect(abi_pay.len >= 116);

    // Validate exact header fields.
    try t.expectEqualSlices(u8, "KWAB", abi_pay[0..4]);
    try t.expectEqual(@as(u8, 1), abi_pay[4]);
    const flags = abi_pay[5];
    try t.expect((flags & 0x08) != 0); // ro_sealed
    try t.expect((flags & 0x10) == 0); // !is_v2
    try t.expect((flags & 0x40) != 0); // inlineable_callee
    try t.expectEqual(@as(u16, 0), std.mem.readInt(u16, abi_pay[6..8], .little));
    try t.expectEqual(base, std.mem.readInt(u64, abi_pay[8..16], .little));
    const gpr_live_in = std.mem.readInt(u32, abi_pay[16..20], .little);
    const gpr_dirty = std.mem.readInt(u32, abi_pay[20..24], .little);
    try t.expect((gpr_live_in & 0b1011) == 0b1011); // x0, x1, x3 read
    try t.expect((gpr_dirty & ((@as(u32, 1) << 30) | 0b0101)) == ((@as(u32, 1) << 30) | 0b0101)); // x0, x2, x30 written

    const prologue_end = std.mem.readInt(u32, abi_pay[24..28], .little);
    const epilogue_start = std.mem.readInt(u32, abi_pay[28..32], .little);
    try t.expect(prologue_end > 0);
    try t.expect(epilogue_start > prologue_end);
    try t.expect(epilogue_start < func0_code.len);
    // Exact bytecode boundaries: `prologue_end` is `block (void)` (`0x02 0x40`) and
    // `epilogue_start - 1` is its matching `end` (`0x0b`) right before register stores!
    try t.expectEqual(@as(u8, 0x02), func0_code[prologue_end]);
    try t.expectEqual(@as(u8, 0x40), func0_code[prologue_end + 1]);
    try t.expectEqual(@as(u8, 0x0b), func0_code[epilogue_start - 1]);

    // Core param locals and physical GPR locals.
    try t.expectEqual(@as(u16, 0), std.mem.readInt(u16, abi_pay[32..34], .little)); // l_x
    try t.expectEqual(@as(u16, 1), std.mem.readInt(u16, abi_pay[34..36], .little)); // l_cpu
    try t.expectEqual(@as(u16, 2), std.mem.readInt(u16, abi_pay[36..38], .little)); // l_irq
    try t.expectEqual(@as(u16, 3), std.mem.readInt(u16, abi_pay[38..40], .little)); // l_jl
    const l_npc = std.mem.readInt(u16, abi_pay[40..42], .little);
    const l_code = std.mem.readInt(u16, abi_pay[42..44], .little);
    const l_nzcv = std.mem.readInt(u16, abi_pay[44..46], .little);
    try t.expect(l_npc != 0xffff and l_code != 0xffff and l_nzcv != 0xffff);
    // x0, x1, x2, x3, x30 mapped; x19 unused (0xffff).
    for ([_]usize{ 0, 1, 2, 3, 30 }) |r| {
        try t.expect(std.mem.readInt(u16, abi_pay[52 + 2 * r ..][0..2], .little) != 0xffff);
    }
    try t.expectEqual(@as(u16, 0xffff), std.mem.readInt(u16, abi_pay[52 + 2 * 19 ..][0..2], .little));

    // Exit sites: must record BOTH `target_side` (chain_branch=0) and `target_callee` (direct_bl_call=1).
    const n_exits = std.mem.readInt(u16, abi_pay[48..50], .little);
    const n_vregs = std.mem.readInt(u16, abi_pay[50..52], .little);
    try t.expectEqual(@as(u16, 0), n_vregs);
    try t.expectEqual(@as(usize, 116 + 16 * n_exits), abi_pay.len);
    try t.expect(n_exits >= 2);
    var saw_side = false;
    var saw_bl = false;
    for (0..n_exits) |ei| {
        const off = 116 + 16 * ei;
        const tpc = std.mem.readInt(u64, abi_pay[off..][0..8], .little);
        const soff = std.mem.readInt(u32, abi_pay[off + 8 ..][0..4], .little);
        const slen = std.mem.readInt(u16, abi_pay[off + 12 ..][0..2], .little);
        const skind = abi_pay[off + 14];
        const sflags = abi_pay[off + 15];
        try t.expect(soff >= prologue_end and soff + slen <= epilogue_start);
        try t.expect(func0_code[soff] == 0x20 or func0_code[soff] == 0x42); // local.get pc_base (PIC) or i64.const
        try t.expect((sflags & 0x01) != 0); // is_ro_target
        if (tpc == target_side) {
            try t.expectEqual(@as(u8, 0), skind); // chain_branch
            saw_side = true;
        }
        if (tpc == target_callee) {
            try t.expectEqual(@as(u8, 1), skind); // direct_bl_call
            saw_bl = true;
        }
    }
    try t.expect(saw_side);
    try t.expect(saw_bl);
}

test "a64 jit: cap_relocatable emits byte-for-byte identical Wasm across PIE/ASLR load bases and executes bit-exact" {
    if (!jc.enabled) return error.SkipZigTest;
    const base_a: u64 = 0x5_5555_0000;
    const base_b: u64 = 0x7_a432_0000;
    const data_off: u64 = 0x2000; // ADRP +2 pages into .rodata/.data
    const page2_off: u64 = 0x1000; // Cross-page callee in same ELF segment

    const blEnc = struct {
        fn f(pc: u64, dst: u64) u32 {
            return 0x9400_0000 | (@as(u32, @truncate((dst -% pc) >> 2)) & 0x3ff_ffff);
        }
    }.f;
    const cbzEnc = struct {
        fn f(rt: u32, pc: u64, dst: u64) u32 {
            return 0xb400_0000 | ((@as(u32, @truncate((dst -% pc) >> 2)) & 0x7ffff) << 5) | rt;
        }
    }.f;
    const adrEnc = struct {
        fn f(rd: u32, pc: u64, dst: u64) u32 {
            const imm: u32 = @truncate(dst -% pc);
            return 0x1000_0000 | ((imm & 3) << 29) | (((imm >> 2) & 0x7ffff) << 5) | rd;
        }
    }.f;
    const adrpEnc = struct {
        fn f(rd: u32, delta_pages: i32) u32 {
            const imm: u32 = @bitCast(delta_pages);
            return 0x9000_0000 | ((imm & 3) << 29) | (((imm >> 2) & 0x7ffff) << 5) | rd;
        }
    }.f;
    const ldrLit64 = struct {
        fn f(rt: u32, delta_bytes: i32) u32 {
            const imm19: u32 = @as(u32, @bitCast(delta_bytes >> 2)) & 0x7ffff;
            return 0x5800_0000 | (imm19 << 5) | rt;
        }
    }.f;

    // Position-independent ARM64 code identical at both `base_a` and `base_b`:
    //   +0x00: adrp x1, +2 pages          (base + 0x2000)
    //   +0x04: add  x1, x1, #0x40         (base + 0x2040 -> data slot)
    //   +0x08: ldr  x2, [x1]              (loads 0x1234_5678_9abc_def0)
    //   +0x0c: ldr  x3, [pc, +0x34]       (loads literal at +0x40 = 0x1111_2222)
    //   +0x10: adr  x4, +0x20             (base + 0x30)
    //   +0x14: add  x0, x0, x2
    //   +0x18: add  x0, x0, x3
    //   +0x1c: cbz  x5, +0x10             (to +0x2c)
    //   +0x20: bl   +0xfe0                (to base + 0x1000 cross-page callee!)
    //   +0x24: sub  x4, x30, x4           (x30 == base + 0x24 -> x4 == -12, ASLR-invariant!)
    //   +0x28: svc  #0
    //   +0x2c: add  x0, x0, #7
    //   +0x30: svc  #0
    //   +0x40: .quad 0x0000_0000_1111_2222 (literal)
    var text0: [32]u32 = @splat(svc);
    text0[0] = adrpEnc(1, 2);
    text0[1] = 0x9101_0021; // add x1, x1, #0x40
    text0[2] = 0xf940_0022; // ldr x2, [x1]
    text0[3] = ldrLit64(3, 0x34); // ldr x3, [pc + 0x34] -> +0x40
    text0[4] = adrEnc(4, 0x10, 0x30); // adr x4, +0x20
    text0[5] = 0x8b02_0000; // add x0, x0, x2
    text0[6] = 0x8b03_0000; // add x0, x0, x3
    text0[7] = cbzEnc(5, 0x1c, 0x2c); // cbz x5, +0x2c
    text0[8] = blEnc(0x20, page2_off); // bl base + 0x1000
    text0[9] = 0xcb04_03c4; // sub x4, x30, x4
    text0[10] = svc;
    text0[11] = 0x9100_1c00; // add x0, x0, #7
    text0[12] = svc;
    text0[16] = 0x1111_2222; // literal lo
    text0[17] = 0x0000_0000; // literal hi

    // Page +0x1000 callee: add x0, x0, #0x55; ret
    const text1 = [_]u32{
        0x9101_5400, // add x0, x0, #0x55
        0xd65f_03c0, // ret
    };

    const stripCustom = struct {
        /// Strip `kwemu.*` custom sections (just like host `canonical_jit_wasm_hash`),
        /// keeping ALL executable Wasm sections (type/import/func/export/code) verbatim.
        fn coreBytes(wasm: []const u8, out: []u8) usize {
            @memcpy(out[0..8], wasm[0..8]);
            var o: usize = 8;
            var p: usize = 8;
            while (p < wasm.len) {
                const start = p;
                const sid = wasm[p];
                p += 1;
                const slen = WasmScan.readUleb(wasm, &p) orelse break;
                const end = p + @as(usize, @intCast(slen));
                if (end > wasm.len) break;
                var skip = false;
                if (sid == 0) {
                    var np = p;
                    if (WasmScan.readUleb(wasm, &np)) |nlen| {
                        const nend = np + @as(usize, @intCast(nlen));
                        if (nend <= end and std.mem.startsWith(u8, wasm[np..nend], "kwemu.")) skip = true;
                    }
                }
                if (!skip) {
                    @memcpy(out[o .. o + (end - start)], wasm[start..end]);
                    o += end - start;
                }
                p = end;
            }
            return o;
        }
    }.coreBytes;

    var wasm_a: [jc.buf_size]u8 = undefined;
    var wasm_b: [jc.buf_size]u8 = undefined;
    var len_a: usize = 0;
    var len_b: usize = 0;

    for ([_]u64{ base_a, base_b }, 0..) |base, idx| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const saved_caps = m.cpu.priv.jit.caps;
        const caps = (saved_caps | jc.cap_relocatable | jc.cap_v2 | jc.cap_chain | jc.cap_tail | jc.cap_ro_zero_smc | jc.cap_no_branch_hint | jc.cap_no_grow) & ~(jc.cap_fast_jit | jc.cap_no_warm);
        jc.applyCaps(m.cpu, caps);
        defer jc.applyCaps(m.cpu, saved_caps);

        m.code(base, &text0);
        m.code(base + page2_off, &text1);
        m.map(base + data_off, m.frame(), 2 | 4); // R | W
        std.mem.writeInt(u64, m.at(base + data_off + 0x40)[0..8], 0x1234_5678_9abc_def0, .little);

        // Compile cross-page region covering entry (+0x00), BL (+0x20), post-BL (+0x24), fall (+0x2c), and callee (+0x1000).
        var rg: jc.Region = .{ .cpu = m.cpu };
        for ([_]u64{ base, base + 0x20, base + 0x24, base + 0x2c, base + page2_off }) |pc| {
            const blk = try m.cpu.lookupIn(tier.Blocks, pc);
            rg.idx[rg.n] = @intCast((@intFromPtr(blk) - @intFromPtr(m.cpu.blocks().ptr)) / @sizeOf(kwemu.Block));
            rg.n += 1;
        }
        var lim: usize = rg.block(0).n;
        const raw_len = try emit.C.emitModule(m.cpu, rg.block(0), &rg, &lim);
        if (idx == 0) {
            len_a = stripCustom(m.cpu.priv.jit.buf[0..raw_len], &wasm_a);
        } else {
            len_b = stripCustom(m.cpu.priv.jit.buf[0..raw_len], &wasm_b);
        }

        // Verify bit-exact execution at BOTH ASLR bases!
        m.cpu.priv.jit.threshold = 1;
        for ([_]u64{ 1, 0 }) |flag| {
            m.regs = .{ .pc = base };
            m.regs.x[0] = 10;
            m.regs.x[5] = flag;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(10_000));
            const base_sum: u64 = 10 +% 0x1234_5678_9abc_def0 +% 0x1111_2222;
            if (flag != 0) {
                try t.expectEqual(base_sum +% 0x55, m.regs.x[0]);
                try t.expectEqual(@as(u64, @bitCast(@as(i64, -12))), m.regs.x[4]);
                try t.expectEqual(base + 0x24, m.regs.x[30]);
            } else {
                try t.expectEqual(base_sum +% 7, m.regs.x[0]);
                try t.expectEqual(base + 0x30, m.regs.x[4]);
            }
        }
        try t.expectEqual(@as(u64, 0), m.cpu.priv.jit.grows);
        try t.expectEqual(@as(u64, 0), m.cpu.priv.jit.exit_grows);
    }

    // Core executable Wasm (type + import + func + export + code) MUST be 100% BYTE-FOR-BYTE IDENTICAL
    // despite completely different ASLR bases (`0x10000` vs `0x7_a432_0000`)!
    try t.expect(len_a > 0);
    try t.expectEqualSlices(u8, wasm_a[0..len_a], wasm_b[0..len_b]);
}

test "a64 jit: exact IXC==0 fast path for FMADD/FMSUB/FNMADD/FNMSUB/FADD/FSUB/FMUL matches reference bit-for-bit" {
    // Tests both f64 and f32 across exact DGEMM-like multiples of 0.25, exact zero,
    // 1-ULP inexact rounding, 2^-969 / 2^-970 subnormal-residual boundaries, subnormal
    // inputs, overflow, cancellation, NaN, Inf, and non-default FPCR (RMode/FZ).
    const prog = [_]u32{
        // f64: d0=a, d1=b, d2=c -> d3..d10
        0x1f41_0803, // fmadd  d3, d0, d1, d2
        0x1f41_8804, // fmsub  d4, d0, d1, d2
        0x1f61_0805, // fnmadd d5, d0, d1, d2
        0x1f61_8806, // fnmsub d6, d0, d1, d2
        0x1e61_2807, // fadd   d7, d0, d1
        0x1e61_3808, // fsub   d8, d0, d1
        0x1e61_0809, // fmul   d9, d0, d1
        0x1e61_880a, // fnmul  d10, d0, d1
        // f32: s16=fa, s17=fb, s18=fc -> s19..s26
        0x1f11_4a13, // fmadd  s19, s16, s17, s18
        0x1f11_ca14, // fmsub  s20, s16, s17, s18
        0x1f31_4a15, // fnmadd s21, s16, s17, s18
        0x1f31_ca16, // fnmsub s22, s16, s17, s18
        0x1e31_2a17, // fadd   s23, s16, s17
        0x1e31_3a18, // fsub   s24, s16, s17
        0x1e31_0a19, // fmul   s25, s16, s17
        0x1e31_8a1a, // fnmul  s26, s16, s17
        svc,
    };

    var m_jit = try Machine.init(t.allocator);
    defer m_jit.deinit();
    var m_ref = try Machine.init(t.allocator);
    defer m_ref.deinit();
    for ([_]*Machine{ &m_jit, &m_ref }) |m| {
        m.code(0x10000, &prog);
        if (jc.enabled) m.cpu.priv.jit.threshold = 1;
    }

    const Case = struct { a: f64, b: f64, c: f64, fa: f32, fb: f32, fc: f32, fpcr: u32 = 0 };
    const d_e54 = @as(f64, @bitCast(@as(u64, 54) << 52)); // 2^-969 (exact boundary)
    const d_e53 = @as(f64, @bitCast(@as(u64, 53) << 52)); // 2^-970 (below boundary)
    const d_sub = @as(f64, @bitCast(@as(u64, 1))); // 2^-1074 (min subnormal)
    const f_e25 = @as(f32, @bitCast(@as(u32, 25) << 23)); // 2^-102 (exact boundary)
    const f_e24 = @as(f32, @bitCast(@as(u32, 24) << 23)); // 2^-103 (below boundary)
    const f_sub = @as(f32, @bitCast(@as(u32, 1))); // 2^-149 (min subnormal)
    const cases = [_]Case{
        // Pure exact DGEMM-like values (must stay FPSR == 0!)
        .{ .a = 1.75, .b = -1.25, .c = 12.5, .fa = 1.75, .fb = -1.25, .fc = 12.5 },
        .{ .a = 0.25, .b = 0.25, .c = 0.0, .fa = 0.25, .fb = 0.25, .fc = 0.0 },
        .{ .a = 0.0, .b = -3.5, .c = 7.25, .fa = 0.0, .fb = -3.5, .fc = 7.25 },
        .{ .a = 2.0, .b = -2.0, .c = 4.0, .fa = 2.0, .fb = -2.0, .fc = 4.0 }, // exact cancel to 0
        // 1-ULP inexact product & sum (must set FPSR.IXC!)
        .{ .a = 1.0 + std.math.ldexp(@as(f64, 1.0), -27), .b = 1.0 + std.math.ldexp(@as(f64, 1.0), -27), .c = 1.0, .fa = 1.0 + std.math.ldexp(@as(f32, 1.0), -12), .fb = 1.0 + std.math.ldexp(@as(f32, 1.0), -12), .fc = 1.0 },
        .{ .a = 1.0, .b = 1.0, .c = std.math.ldexp(@as(f64, 1.0), -53), .fa = 1.0, .fb = 1.0, .fc = std.math.ldexp(@as(f32, 1.0), -24) },
        .{ .a = 1.0 + std.math.ldexp(@as(f64, 1.0), -52), .b = 1.0, .c = -std.math.ldexp(@as(f64, 1.0), -53), .fa = 1.0 + std.math.ldexp(@as(f32, 1.0), -23), .fb = 1.0, .fc = -std.math.ldexp(@as(f32, 1.0), -24) },
        // Subnormal-residual exponent boundaries (2^-969, 2^-970, subnormals)
        .{ .a = d_e54, .b = 1.0 + std.math.ldexp(@as(f64, 1.0), -52), .c = d_e54, .fa = f_e25, .fb = 1.0 + std.math.ldexp(@as(f32, 1.0), -23), .fc = f_e25 },
        .{ .a = d_e53, .b = 1.0 + std.math.ldexp(@as(f64, 1.0), -52), .c = d_e53, .fa = f_e24, .fb = 1.0 + std.math.ldexp(@as(f32, 1.0), -23), .fc = f_e24 },
        .{ .a = d_e53 * (1.0 + std.math.ldexp(@as(f64, 1.0), -52)), .b = 1.0 + std.math.ldexp(@as(f64, 1.0), -52), .c = 0.0, .fa = f_e24 * (1.0 + std.math.ldexp(@as(f32, 1.0), -23)), .fb = 1.0 + std.math.ldexp(@as(f32, 1.0), -23), .fc = 0.0 },
        .{ .a = d_sub, .b = 2.0, .c = d_sub, .fa = f_sub, .fb = 2.0, .fc = f_sub },
        // Overflow / Inf / NaN / non-default FPCR (RMode=RP, FZ=1)
        .{ .a = std.math.floatMax(f64), .b = 2.0, .c = -std.math.floatMax(f64), .fa = std.math.floatMax(f32), .fb = 2.0, .fc = -std.math.floatMax(f32) },
        .{ .a = std.math.inf(f64), .b = 0.0, .c = 1.0, .fa = std.math.inf(f32), .fb = 0.0, .fc = 1.0 },
        .{ .a = 1.75, .b = -1.25, .c = 12.5, .fa = 1.75, .fb = -1.25, .fc = 12.5, .fpcr = 1 << c.FPCR_RMODE_SHIFT },
        .{ .a = d_sub, .b = 2.0, .c = 1.0, .fa = f_sub, .fb = 2.0, .fc = 1.0, .fpcr = c.FPCR_FZ },
    };

    for (cases) |tc| {
        for ([_]*Machine{ &m_jit, &m_ref }) |m| {
            m.regs = .{ .pc = 0x10000, .fpcr = tc.fpcr, .fpsr = 0 };
            m.regs.v[0] = @as(u64, @bitCast(tc.a));
            m.regs.v[1] = @as(u64, @bitCast(tc.b));
            m.regs.v[2] = @as(u64, @bitCast(tc.c));
            m.regs.v[16] = @as(u32, @bitCast(tc.fa));
            m.regs.v[17] = @as(u32, @bitCast(tc.fb));
            m.regs.v[18] = @as(u32, @bitCast(tc.fc));
        }
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_jit.run(200));
        try t.expectEqual(@as(u32, mach.EV_SYSCALL), m_ref.runRef(200));
        try t.expectEqual(m_ref.regs.fpsr, m_jit.regs.fpsr);
        try t.expectEqualSlices(u8, std.mem.asBytes(&m_ref.regs), std.mem.asBytes(&m_jit.regs));
    }
}

test "a64 jit: KWIR lifts DC ZVA into 4x16B mem_store_v without legacy_op" {
    if (!jc.enabled) return error.SkipZigTest;
    const ir_wire = @import("ir_wire.zig");
    const lower = @import("lower.zig");

    // 4-insn glibc-style memset loop body with DC ZVA x3 (0xd50b7423) and DC ZVA xzr (0xd50b743f).
    const prog = [_]u32{
        0xd50b_7423, // dc zva, x3
        0x9101_0063, // add x3, x3, #64
        0xd50b_743f, // dc zva, xzr
        svc,
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x10000, &prog);
    const blk = try m.cpu.lookupIn(tier.Blocks, 0x10000);
    const bops = emit.ops(m.cpu, blk);

    const e: *emit.Emit = @ptrCast(&m.cpu.priv.emit);
    e.* = emit.Emit.init(m.cpu, null);
    e.simd = true;
    e.pc_base = 0x10000;

    try t.expect(lower.buildIrForWire(e, blk, bops, false, true));

    var n_store_v: usize = 0;
    var saw_legacy = false;
    var saw_sp_read = false;
    for (e.x.ir.insts[0..e.x.ir.len]) |inst| {
        if (inst.fl.dead or inst.op == .nop) continue;
        if (inst.op == .legacy_op) saw_legacy = true;
        if (inst.op == .get_x and inst.aux == 31) saw_sp_read = true;
        if (inst.op == .mem_store_v) {
            try t.expectEqual(@as(u16, 4), inst.aux16); // 16-byte vector store
            try t.expect(inst.aux == 0 or inst.aux == 2);
            n_store_v += 1;
        }
    }
    try t.expect(!saw_legacy);
    try t.expect(!saw_sp_read); // DC ZVA xzr must use 0, never SP (slot 31)
    try t.expectEqual(@as(usize, 8), n_store_v); // 4 stores for x3 + 4 stores for xzr

    var wire: [1024]u8 = undefined;
    const wlen = try ir_wire.encode(&e.x.ir, .{
        .n_insn = @intCast(bops.len),
        .end_pc_offset = @intCast(bops.len * 4),
        .pc_base = 0x10000,
    }, &wire);
    try t.expect(wlen > ir_wire.header_size);
    const flags = std.mem.readInt(u16, wire[6..8], .little);
    try t.expect((flags & ir_wire.flag_has_mem) != 0);
}

test "a64 jit: KWIR lifts SHA256H/H2/SU0/SU1 into vsha256 (opcode 122) without legacy_op" {
    if (!jc.enabled) return error.SkipZigTest;
    const ir_mod = @import("ir.zig");
    const ir_wire = @import("ir_wire.zig");
    const lower = @import("lower.zig");

    // OpenSSL sha256_block_data_order_hw instructions:
    //   sha256h   q0, q1, v2.4s  (0x5e024020)
    //   sha256h2  q0, q1, v2.4s  (0x5e025020)
    //   sha256su0 v4.4s, v5.4s   (0x5e2828a4)
    //   sha256su1 v4.4s, v5.4s, v6.4s (0x5e0660a4)
    const prog = [_]u32{
        0x5e02_4020, // sha256h q0, q1, v2.4s
        0x5e02_5020, // sha256h2 q0, q1, v2.4s
        0x5e28_28a4, // sha256su0 v4.4s, v5.4s
        0x5e06_60a4, // sha256su1 v4.4s, v5.4s, v6.4s
        svc,
    };
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    const saved_simd = jc.simd_ok;
    defer jc.simd_ok = saved_simd;
    jc.simd_ok = true;
    m.code(0x10000, &prog);
    const blk = try m.cpu.lookupIn(tier.Blocks, 0x10000);
    const bops = emit.ops(m.cpu, blk);

    const e: *emit.Emit = @ptrCast(&m.cpu.priv.emit);
    e.* = emit.Emit.init(m.cpu, null);
    e.simd = true;
    e.pc_base = 0x10000;

    try t.expect(lower.buildIrForWire(e, blk, bops, false, true));

    var seen_aux: [4]u8 = @splat(0);
    var saw_legacy = false;
    for (e.x.ir.insts[0..e.x.ir.len]) |inst| {
        if (inst.fl.dead or inst.op == .nop) continue;
        if (inst.op == .legacy_op) saw_legacy = true;
        if (inst.op == .vsha256) {
            try t.expectEqual(ir_mod.Ty.v128, inst.ty);
            try t.expect(!inst.fl.side_fx);
            try t.expect(inst.aux <= 3);
            if (inst.aux == 2) {
                try t.expectEqual(ir_mod.no_val, inst.c);
            } else {
                try t.expect(inst.c != ir_mod.no_val);
            }
            seen_aux[inst.aux] += 1;
        }
    }
    try t.expect(!saw_legacy);
    try t.expectEqual([4]u8{ 1, 1, 1, 1 }, seen_aux);

    var wire: [1024]u8 = undefined;
    const wlen = try ir_wire.encode(&e.x.ir, .{
        .n_insn = @intCast(bops.len),
        .end_pc_offset = @intCast(bops.len * 4),
        .pc_base = 0x10000,
    }, &wire);
    const n_inst = std.mem.readInt(u16, wire[8..10], .little);
    const n_imm = std.mem.readInt(u16, wire[10..12], .little);
    const inst_base = ir_wire.header_size + @as(usize, n_imm) * 8;
    try t.expectEqual(inst_base + @as(usize, n_inst) * ir_wire.inst_size, wlen);
    var wire_vsha: usize = 0;
    for (0..n_inst) |idx| {
        const p = wire[inst_base + idx * ir_wire.inst_size ..][0..ir_wire.inst_size];
        if (p[0] == 122) wire_vsha += 1;
    }
    try t.expectEqual(@as(usize, 4), wire_vsha);

    // When FEAT_SHA2 is disabled on the CPU, lifting must fall back to legacy_op
    // so the interpreter raises ILLEGAL.
    const saved_isa = m.cpu.priv.a64.isa;
    defer m.cpu.priv.a64.isa = saved_isa;
    m.cpu.priv.a64.isa &= ~c.featureBit(.sha2);
    e.* = emit.Emit.init(m.cpu, null);
    e.simd = true;
    e.pc_base = 0x10000;
    try t.expect(lower.buildIrForWire(e, blk, bops, false, true));
    var legacy_cnt: usize = 0;
    for (e.x.ir.insts[0..e.x.ir.len]) |inst| {
        if (inst.fl.dead or inst.op == .nop) continue;
        try t.expect(inst.op != .vsha256);
        if (inst.op == .legacy_op) legacy_cnt += 1;
    }
    try t.expectEqual(@as(usize, 4), legacy_cnt);
}

test "a64 jit: markXferSlotClosed sets slot_closed_bit in-place without bumping xfer_epoch and baseThreshold keeps default under cap_ir_wire" {
    if (!jc.enabled) return error.SkipZigTest;
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    const st = &m.cpu.priv.jit;

    // 1. baseThreshold keeps options.jit_threshold under cap_ir_wire (only cap_fast_jit shifts >> 2).
    const def_th: u32 = @import("kwemu_options").jit_threshold;
    try t.expectEqual(def_th, jc.baseThreshold(jc.cap_available | jc.cap_ir_wire));
    try t.expectEqual(@max(@as(u32, 1), def_th >> 2), jc.baseThreshold(jc.cap_available | jc.cap_fast_jit | jc.cap_ir_wire));
    try t.expectEqual(def_th, jc.baseThreshold(jc.cap_available));

    // 2. markXferSlotClosed marks matching slot entries in xfer, ras, and cur_slot
    //    without clearing xfer or bumping xfer_epoch.
    const epoch0 = st.xfer_epoch;
    const pc_a: u64 = 0x10000;
    const pc_b: u64 = 0x20000;
    const set_a = jc.xferSet(pc_a);
    const set_b = jc.xferSet(pc_b);
    const slot_a: u32 = 7;
    const slot_b: u32 = 11;
    const info_a: u64 = (@as(u64, 0x1234) << 48) | (@as(u64, slot_a) << 32) | 0x55;
    const info_b: u64 = (@as(u64, 0x5678) << 48) | (@as(u64, slot_b) << 32) | 0xaa;
    st.xfer[set_a][0] = .{ .pc = pc_a, .info = info_a };
    st.xfer[set_b][1] = .{ .pc = pc_b, .info = info_b };
    st.xfer_log[0] = @intCast(set_a);
    st.xfer_log[1] = @intCast(set_b);
    st.xfer_log_n = 2;
    st.ras[0] = .{ .pc = pc_a, .info = info_a };
    st.ras[1] = .{ .pc = pc_b, .info = info_b };
    st.cur_slot = @intCast(slot_a);

    jc.markXferSlotClosed(m.cpu, slot_a);

    try t.expectEqual(epoch0, st.xfer_epoch);
    try t.expectEqual(@as(u32, 2), st.xfer_log_n);
    try t.expectEqual(pc_a, st.xfer[set_a][0].pc);
    try t.expectEqual(info_a | (@as(u64, jc.slot_closed_bit) << 32), st.xfer[set_a][0].info);
    try t.expectEqual(pc_b, st.xfer[set_b][1].pc);
    try t.expectEqual(info_b, st.xfer[set_b][1].info);
    try t.expectEqual(info_a | (@as(u64, jc.slot_closed_bit) << 32), st.ras[0].info);
    try t.expectEqual(info_b, st.ras[1].info);
    try t.expectEqual(@as(u16, @intCast(slot_a | jc.slot_closed_bit)), st.cur_slot);
}
