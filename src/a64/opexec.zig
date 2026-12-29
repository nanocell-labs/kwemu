// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Semantics of the decoded-op tier's ops (ops.zig) and their dispatch:
//! hot ALU, memory, and branch ops inline into `runOps` while rare/complex
//! ALU ops (`opexec/alu.zig`), rare 16-bit/32-bit-pair/vector memory ops
//! (`opexec/mem.zig`), branch profiling (`opexec/branch.zig`), and generic ops
//! (`opexec/generic.zig`) are outlined so LLVM and Wasm JITs optimize a lean,
//! low-register-pressure dispatch loop.
//!
//! Register slots are u64 indexes from `x` = &regs.x (ops.zig). While ops
//! run, slot 32 (regs.pc) holds 0 and serves as XZR: `run` stores 0 there
//! before it runs a block, a `generic` op puts the real pc there for the
//! reference interpreter and 0 back after it, and every way out of
//! `runOps` (a branch, a side exit, a fault, a trap) leaves pc set or has
//! `run` set it.

const std = @import("std");
const builtin = @import("builtin");
const ops = @import("ops.zig");
const tier = @import("tier.zig");
const kwemu = @import("../emu/kwemu.zig");
const jc = @import("../emu/jitcore.zig");

const ec = @import("opexec/common.zig");
const alu = @import("opexec/alu.zig");
const mem = @import("opexec/mem.zig");
const br = @import("opexec/branch.zig");
const gen = @import("opexec/generic.zig");

const Op = ops.Op;
const H = ops.H;
const Cpu = kwemu.Cpu;
const Block = kwemu.Block;
const Tlb = ec.Tlb;
const L0Tlb = ec.L0Tlb;

pub const Next = ec.Next;
pub const RunOut = ec.RunOut;
pub const jitGeneric = gen.jitGeneric;
pub const jitFp = gen.jitFp;

const word = ec.word;

/// Execute op `o` (kind `h`, comptime; `w` its first 8 bytes). `end_pc`: the
/// block's fall-through.
pub inline fn doOp(comptime h: H, w: u64, o: [*]const Op, x: [*]u64, cpu: *Cpu, end_pc: u64) Next {
    if (comptime alu.isCold(h)) {
        alu.execCold(&o[0], x);
        return .cont;
    }
    if (comptime mem.isCold(h)) {
        return mem.execCold(&o[0], x, cpu);
    }
    var l0: L0Tlb = .{};
    return execHotOp(h, w, o, x, cpu, end_pc, &cpu.priv.tlb_r, &cpu.priv.tlb_w, &l0, 0, o, false);
}

inline fn countOp(cpu: *Cpu, prev_h: *u8, tag: u8, comptime is_goto: bool) void {
    if (comptime kwemu.stats_on) {
        kwemu.countPair(cpu, prev_h.*, tag);
        prev_h.* = tag;
        cpu.priv.stats.op_hist[tag] += 1;
        if (!is_goto) {
            const g = &cpu.priv.stats.jit.hb_gen;
            g[@intCast(g[tier.Ax.cur])] += 1;
        }
    }
}

/// Dispatch a hot (inlined) op kind to its domain handler.
inline fn execHotOp(comptime h: H, w: u64, o: [*]const Op, x: [*]u64, cpu: *Cpu, end_pc: u64, tlb_r: [*]const Tlb, tlb_w: [*]const Tlb, l0: *L0Tlb, blk_pc: u64, first: [*]const Op, prof_on: bool) Next {
    switch (h) {
        .nop, .movi, .movk, .mov,
        .add_i, .adds_i, .logic_i, .ands_i,
        .addsub_r, .addsubs_r, .add_rr, .adds_rr,
        .logic_r, .logic_ror, .ands_r,
        .ubfm, .sbfm, .extr,
        .lslv, .lsrv, .asrv, .rorv,
        .csel, .ccmp, .madd,
        => {
            alu.execHot(h, w, o, x);
            return .cont;
        },
        .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i,
        .ldr8_w, .ldr32_w, .ldr64_w,
        .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r,
        .str8_i, .str16_i, .str32_i, .str64_i,
        .str8_w, .str32_w, .str64_w,
        .str8_r, .str32_r, .str64_r,
        .ldp64, .ldp64_w, .stp64, .stp64_w,
        .ldr_q_i, .ldr_q_w, .str_q_i, .str_q_w, .ldr_v,
        => return mem.execHot(h, w, o, x, cpu, tlb_r, tlb_w, l0),
        .bcond_x, .cbz_x, .tbz_x, .bcond, .cbz, .tbz,
        .b_f, .bl_f, .b, .bl, .br, .blr, .goto,
        => return br.exec(h, w, o, x, cpu, end_pc, blk_pc, first, prof_on),
        .generic => {
            const r = gen.execGeneric(cpu, x, @truncate(w >> 32), o[0].imm);
            l0.invalidate();
            return r;
        },
        else => comptime unreachable,
    }
}

/// Fast block-table + exec-TLB lookup matching `Cpu.lookupIn`'s fast path.
/// Skips `tlb_x` loads when `pc` stays in `cur_pc`'s 4 KiB page and
/// `b.tgen == cur_tgen` (valid because `runOps` never modifies `tlb_x` without
/// returning `.stop`, and `tier.quiet` already polled `code_epoch`).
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

/// Direct-threaded dispatch for one block on native CPUs via Zig's labeled
/// switch: each hot handler gets its own indirect jump in the BTB/ITTAGE
/// predictor, while cold ALU and cold Mem ops share two compact outlined arms.
inline fn stepBlockNative(
    o_ptr: *[*]const Op,
    x: [*]u64,
    cpu: *Cpu,
    end_pc: u64,
    tlb_r: [*]const Tlb,
    tlb_w: [*]const Tlb,
    l0: *L0Tlb,
    blk_pc: u64,
    first: [*]const Op,
    prof_on: bool,
    prev_h: *u8,
) Next {
    var o = o_ptr.*;
    var w = word(o);
    const r: Next = sw: switch (@as(H, @enumFromInt(@as(u8, @truncate(w))))) {
        .bfm, .maddl, .umulh, .smulh, .udiv, .sdiv, .rev1, .adc => {
            countOp(cpu, prev_h, @as(u8, @truncate(w)), false);
            alu.execCold(&o[0], x);
            o += 1;
            w = word(o);
            continue :sw @enumFromInt(@as(u8, @truncate(w)));
        },
        .ldr16_w, .str16_w, .str16_r,
        .ldp32, .ldp32_w, .stp32, .stp32_w,
        .ldr_q_r, .str_q_r,
        .ldp_q, .ldp_q_w, .stp_q, .stp_q_w => {
            countOp(cpu, prev_h, @as(u8, @truncate(w)), false);
            const res = mem.execCold(&o[0], x, cpu);
            if (res == .cont) {
                o += 1;
                w = word(o);
                continue :sw @enumFromInt(@as(u8, @truncate(w)));
            }
            break :sw res;
        },
        inline else => |h| {
            countOp(cpu, prev_h, @intFromEnum(h), h == .goto);
            const res = execHotOp(h, w, o, x, cpu, end_pc, tlb_r, tlb_w, l0, blk_pc, first, prof_on);
            if (res == .cont) {
                o += 1;
                w = word(o);
                continue :sw @enumFromInt(@as(u8, @truncate(w)));
            }
            break :sw res;
        },
    };
    o_ptr.* = o;
    return r;
}

/// Central switch dispatch for one block on Wasm. Cold ALU and cold Mem ops
/// share two compact outlined arms; scalar loads/stores share 1 TLB probe per
/// width (`execScalarLd`/`execScalarSt`), cutting `runOps` Wasm code size in
/// half so Cranelift/V8 compile faster with better I-cache locality.
inline fn stepBlockWasm(
    o_ptr: *[*]const Op,
    x: [*]u64,
    cpu: *Cpu,
    end_pc: u64,
    tlb_r: [*]const Tlb,
    tlb_w: [*]const Tlb,
    l0: *L0Tlb,
    blk_pc: u64,
    first: [*]const Op,
    prof_on: bool,
    prev_h: *u8,
) Next {
    var o = o_ptr.*;
    var w = word(o);
    while (true) {
        const r: Next = switch (@as(H, @enumFromInt(@as(u8, @truncate(w))))) {
            .bfm, .maddl, .umulh, .smulh, .udiv, .sdiv, .rev1, .adc => cold_alu: {
                countOp(cpu, prev_h, @as(u8, @truncate(w)), false);
                alu.execCold(&o[0], x);
                break :cold_alu .cont;
            },
            .ldr16_w, .str16_w, .str16_r,
            .ldp32, .ldp32_w, .stp32, .stp32_w,
            .ldr_q_r, .str_q_r,
            .ldp_q, .ldp_q_w, .stp_q, .stp_q_w => cold_mem: {
                countOp(cpu, prev_h, @as(u8, @truncate(w)), false);
                break :cold_mem mem.execCold(&o[0], x, cpu);
            },
            inline else => |h| dispatch: {
                countOp(cpu, prev_h, @intFromEnum(h), h == .goto);
                break :dispatch execHotOp(h, w, o, x, cpu, end_pc, tlb_r, tlb_w, l0, blk_pc, first, prof_on);
            },
        };
        if (r != .cont) {
            o_ptr.* = o;
            return r;
        }
        o += 1;
        w = word(o);
    }
}

/// Run ops starting at `o0` until a block exit cannot continue. Writes the
/// stopping state in place to `out` (zero-copy) and returns `Next` in a
/// register. A block that branches back to its own start runs further passes
/// inside a tight inner loop while `left0` covers them and no interrupt/epoch
/// invalidation is pending; without JIT (`!jc.enabled`), cached block
/// transitions chain in the outer loop.
pub fn runOps(o0: [*]const Op, x: [*]u64, cpu: *Cpu, blk0: *const Block, left0: u64, out: *RunOut) Next {
    @setEvalBranchQuota(10000);
    var left = left0;
    var blk = blk0;
    var first = o0;
    var o = o0;
    var prev_h: u8 = 0xff;
    var blk_pc = blk.pc;
    var blk_ninsn: u64 = blk.ninsn;
    var blk_tgen = blk.tgen;
    const tlb_r: [*]const Tlb = &cpu.priv.tlb_r;
    const tlb_w: [*]const Tlb = &cpu.priv.tlb_w;
    var l0: L0Tlb = .{};
    const arena = if (comptime !jc.enabled) cpu.opArena(Op) else undefined;
    const blocks_ptr = if (comptime !jc.enabled) cpu.blocks().ptr else undefined;
    const set_mask = if (comptime !jc.enabled) cpu.priv.lay.set_mask else undefined;
    const irq = cpu.irq_pending;
    const prof_on = if (comptime jc.enabled) (blk.jx.st != jc.never and blk.jx.st < jc.compiled) else false;

    // Outer loop: cached block transitions when !jc.enabled.
    // Loading `end_pc` at the outer header keeps the inner self-loop (`pass`)
    // structurally distinct from block chaining so Wasm JITs do not pull
    // `fastLookup` phis into hot self-loops.
    while (true) {
        const end_pc = blk.endPc();

        // Inner self-loop: keeps tight loops isolated from block-chaining phis.
        const next_pc: u64 = pass: while (true) {
            const r = if (comptime !builtin.cpu.arch.isWasm())
                stepBlockNative(&o, x, cpu, end_pc, tlb_r, tlb_w, &l0, blk_pc, first, prof_on, &prev_h)
            else
                stepBlockWasm(&o, x, cpu, end_pc, tlb_r, tlb_w, &l0, blk_pc, first, prof_on, &prev_h);

            if (comptime jc.enabled) {
                if (r == .done and x[ops.zr] == blk_pc and left >= blk_ninsn and tier.quiet(cpu)) {
                    left -= blk_ninsn;
                    x[ops.zr] = 0;
                    o = first;
                    continue :pass;
                }
                out.op = o;
                out.left = left;
                return r;
            }

            if (r == .done or r == .side) {
                if (r == .side) {
                    const k = (@intFromPtr(o) - @intFromPtr(first)) / @sizeOf(Op);
                    left += blk_ninsn - (k + 1);
                }
                if (irq) |p| if (p.* != 0) {
                    @branchHint(.unlikely);
                    out.* = .{ .op = o, .left = left, .blk = blk };
                    return .done;
                };
                if (tier.multi_cpu and !tier.quiet(cpu)) {
                    @branchHint(.unlikely);
                    out.* = .{ .op = o, .left = left, .blk = blk };
                    return .done;
                }
                const target_pc = x[ops.zr];
                if (target_pc == blk_pc and left >= blk_ninsn) {
                    left -= blk_ninsn;
                    x[ops.zr] = 0;
                    o = first;
                    continue :pass;
                }
                break :pass target_pc;
            }
            out.* = .{ .op = o, .left = left, .blk = blk };
            return r;
        };

        if (comptime jc.enabled) unreachable;

        if (fastLookup(cpu, blocks_ptr, set_mask, next_pc, blk_pc, blk_tgen)) |nb| {
            const next_ninsn: u64 = nb.ninsn;
            if (next_ninsn <= left) {
                @branchHint(.likely);
                kwemu.count(cpu, "blocks", 1);
                kwemu.count(cpu, "block_insns", nb.ninsn);
                left -= next_ninsn;
                blk = nb;
                blk_pc = next_pc;
                blk_ninsn = next_ninsn;
                blk_tgen = nb.tgen;
                // Without JIT, blocks are never tenured (nb.op < nursery always).
                first = arena + nb.op;
                o = first;
                x[ops.zr] = 0;
                continue;
            }
        }
        out.* = .{ .op = o, .left = left, .blk = blk };
        return .done;
    }
}

comptime {
    std.debug.assert(@import("builtin").cpu.arch.endian() == .little); // word() field layout
}
