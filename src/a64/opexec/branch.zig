// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Branch and control-flow op semantics for the decoded-op tier. Cold-warmup
//! branch-edge profiling (`trace_prof.record`) is outlined behind `recordBranch`
//! so `kwemu-jit.o` does not duplicate its counter logic across every branch arm.

const c = @import("../common.zig");
const ops = @import("../ops.zig");
const kwemu = @import("../../emu/kwemu.zig");
const jc = @import("../../emu/jitcore.zig");
const trace_prof = @import("../jit/trace_prof.zig");
const ec = @import("common.zig");
const Op = ops.Op;
const H = ops.H;
const Cpu = kwemu.Cpu;
const Next = ec.Next;

const fld = ec.fld;
const sh = ec.sh;
const slot = ec.slot;
const condTaken = ec.condTaken;

noinline fn recordBranch(cpu: *Cpu, key: u64, taken: bool) void {
    trace_prof.record(&cpu.priv.jit.branch_prof, key, taken);
}

/// Branch and terminator op execution (inlined into `runOps`).
pub inline fn exec(comptime h: H, w: u64, o: [*]const Op, x: [*]u64, cpu: *Cpu, end_pc: u64, blk_pc: u64, first: [*]const Op, prof_on: bool) Next {
    const imm = o[0].imm;
    switch (h) {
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
                    recordBranch(cpu, key, taken);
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
        else => comptime unreachable,
    }
}
