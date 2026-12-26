// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Flat SSA IR Lifter and Wasm Lowerer for the A64 JIT (`ir.zig`, `opt.zig`).
//!
//! Pipeline per member (`emitBody`):
//!   1. `lift`: Translates `ops[0..u]` into the flat SSA `IrBuf` (`e.x.ir`),
//!      forwarding guest X/SP/TPIDR values in SSA, tracking known-zero masks
//!      across unsigned narrow loads, lifting all `alu`, `bits`, and `branch`
//!      ops to typed IR (native `i32` for W-mode forms, native `i32`/`i64`
//!      lazy flags), and bridging `mem`/`vec`/`atomic`/`crc`/`generic` via
//!      `legacy_op` barriers with selective register invalidation.
//!   2. `opt.run`: Constant folding, algebraic simplification, `zmask` width
//!      narrowing, DCE, dead-flag elimination, and safe stack treeification.
//!   3. `lower`: Linear-scan temp-local allocation (reusing `l_ir64`/`l_ir32`
//!      via free bitmasks) and typed Wasm bytecode emission.
//!
//! If a huge member ever overflows `IrBuf` or the 16-slot temp pool, it
//! cleanly falls back to the per-op emitter (`emitOp`), so emission never
//! fails due to IR capacity limits.

const std = @import("std");
const O = @import("../ops.zig");
const kwemu = @import("../../emu/kwemu.zig");
const jc = @import("../../emu/jitcore.zig");
const jit = @import("emit.zig");
const cm = @import("common.zig");
const alu = @import("alu.zig");
const branch = @import("branch.zig");
const mem = @import("mem.zig");
const vec = @import("vec.zig");
const gen = @import("generic.zig");
const atomic = @import("atomic.zig");
const crc = @import("crc.zig");
const ir_mod = @import("ir.zig");
const opt_mod = @import("opt.zig");
const Op = O.Op;
const Block = kwemu.Block;
const Emit = jit.Emit;
const At = jit.At;
const W = jc.W;
const IrBuf = ir_mod.IrBuf;
const Inst = ir_mod.Inst;
const Val = ir_mod.Val;
const Cmp = ir_mod.Cmp;
const no_val = ir_mod.no_val;

const u32_mask: u64 = 0xffff_ffff;
const u64_all: u64 = std.math.maxInt(u64);
const i32_sub: u8 = 0x6b;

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

/// Peak IR temp-local demand computed before emitting the locals header.
pub const IrDemand = struct {
    n64: u8 = 0,
    n32: u8 = 0,
    fallback: bool = false,
};

fn buildIr(e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, full: bool, plan_known: bool, first_write_ir: *u16) bool {
    const ir = &e.x.ir;
    ir.reset();

    var st = LiftState.init(ir, e, b, ops, self_loop, plan_known);
    var fw: u16 = ir_mod.no_val;
    var cur_pc = b.pc;
    for (ops, 0..) |o, k| {
        if (e.x.alu.loop_lazy and k == e.x.alu.loop_lazy_first) {
            fw = ir.len;
        }
        st.liftOp(o, k, cur_pc);
        cur_pc = O.nextPc(o, cur_pc);
        if (ir.overflow) return false;
    }
    st.flushRegs();
    if (!full) {
        st.flushFlagsExact();
    } else if (ops.len == 0 or jit.family(ops[ops.len - 1].h) != .branch) {
        st.flushFlagsExact();
    }
    if (ir.overflow) return false;

    opt_mod.run(ir);
    if (ir.overflow) return false;
    first_write_ir.* = fw;
    return true;
}

fn simReleaseVal(ir: *const IrBuf, rem_uses: *[ir_mod.max_inst]u16, sim_loc: *[ir_mod.max_inst]u16, free_i64: *u16, free_i32: *u16, v: Val) void {
    if (v == no_val) return;
    if (rem_uses[v] > 0) rem_uses[v] -= 1;
    if (rem_uses[v] != 0) return;
    const inst = ir.insts[v];
    if (inst.ty == .flags) {
        if (IrBuf.hasA(inst.op) and inst.a != no_val) {
            const oa = ir.insts[inst.a];
            if (oa.fl.tree and oa.op == .wrap32 and rem_uses[inst.a] == 1) {
                simReleaseVal(ir, rem_uses, sim_loc, free_i64, free_i32, oa.a);
            }
            simReleaseVal(ir, rem_uses, sim_loc, free_i64, free_i32, inst.a);
        }
        if (IrBuf.hasB(inst.op) and inst.b != no_val) {
            const ob = ir.insts[inst.b];
            if (ob.fl.tree and ob.op == .wrap32 and rem_uses[inst.b] == 1) {
                simReleaseVal(ir, rem_uses, sim_loc, free_i64, free_i32, ob.a);
            }
            simReleaseVal(ir, rem_uses, sim_loc, free_i64, free_i32, inst.b);
        }
        return;
    }
    const l = sim_loc[v];
    if (l == ir_mod.loc_none or l == ir_mod.loc_tree) return;
    if (l >= cm.l_ir64 and l < cm.l_ir64 + cm.n_ir64) {
        free_i64.* |= @as(u16, 1) << @intCast(l - cm.l_ir64);
        sim_loc[v] = ir_mod.loc_none;
    } else if (l >= cm.l_ir32 and l < cm.l_ir32 + cm.n_ir32) {
        free_i32.* |= @as(u16, 1) << @intCast(l - cm.l_ir32);
        sim_loc[v] = ir_mod.loc_none;
    }
}

fn simPushVal(ir: *const IrBuf, rem_uses: *[ir_mod.max_inst]u16, sim_loc: *[ir_mod.max_inst]u16, free_i64: *u16, free_i32: *u16, v: Val) void {
    if (v == no_val) return;
    const inst = ir.insts[v];
    if (inst.fl.tree) {
        simConsumeExpr(ir, rem_uses, sim_loc, free_i64, free_i32, v);
    }
    simReleaseVal(ir, rem_uses, sim_loc, free_i64, free_i32, v);
}

fn simConsumeExpr(ir: *const IrBuf, rem_uses: *[ir_mod.max_inst]u16, sim_loc: *[ir_mod.max_inst]u16, free_i64: *u16, free_i32: *u16, v: Val) void {
    const inst = ir.insts[v];
    if (inst.op == .test_cond or inst.op == .pack_nzcv) {
        simReleaseVal(ir, rem_uses, sim_loc, free_i64, free_i32, inst.a);
        return;
    }
    if (inst.op == .mem_load) {
        simPushVal(ir, rem_uses, sim_loc, free_i64, free_i32, inst.a);
        simReleaseVal(ir, rem_uses, sim_loc, free_i64, free_i32, inst.b);
        return;
    }
    if (IrBuf.hasA(inst.op) and inst.a != no_val) simPushVal(ir, rem_uses, sim_loc, free_i64, free_i32, inst.a);
    if (IrBuf.hasB(inst.op) and inst.b != no_val) simPushVal(ir, rem_uses, sim_loc, free_i64, free_i32, inst.b);
    if (IrBuf.hasC(inst.op) and inst.c != no_val) simPushVal(ir, rem_uses, sim_loc, free_i64, free_i32, inst.c);
}

/// True iff `root` pushes `target` as its very first Wasm operand via a single
/// non-peeking `pushVal` (strict subset of `LowerState.leftmostIs`, never
/// traversing `test_cond` or multi-peek ops).
fn leftmostIsNonPeek(ir: *const IrBuf, root: Val, target: Val) bool {
    var cur = root;
    while (cur != no_val) {
        if (cur == target) return true;
        const inst = ir.insts[cur];
        if (!inst.fl.tree) return false;
        switch (inst.op) {
            .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32,
            .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64,
            .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64 => {
                cur = inst.a;
            },
            else => return false,
        }
    }
    return false;
}

/// Conservative plan-independent check for whether a single-use non-coalesced
/// value `cur_i` can be passed directly on the Wasm operand stack to the very
/// next emitted instruction without allocating a temp local.
fn canStackPassSim(ir: *const IrBuf, sim_loc: *const [ir_mod.max_inst]u16, cur_i: usize) bool {
    const target: Val = @intCast(cur_i);
    const n: usize = ir.len;
    var j = cur_i + 1;
    while (j < n) : (j += 1) {
        const ni = ir.insts[j];
        if (ni.fl.dead or ni.op == .nop or ni.fl.tree) continue;
        if (ni.ty == .void) {
            if (ni.op == .set_x) {
                if (ni.fl.sub) continue;
                if (ni.a != no_val and !ir.insts[ni.a].fl.tree and sim_loc[ni.a] == cm.local(ni.aux)) continue;
                return leftmostIsNonPeek(ir, ni.a, target);
            }
            return switch (ni.op) {
                .set_nzcv => leftmostIsNonPeek(ir, ni.a, target),
                .side_exit => blk: {
                    const always = if (ir.constVal(ni.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                    break :blk !always and leftmostIsNonPeek(ir, ni.a, target);
                },
                else => false,
            };
        }
        return switch (ni.op) {
            .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32,
            .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64,
            .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64 => leftmostIsNonPeek(ir, ni.a, target),
            else => false,
        };
    }
    return false;
}

fn simulateIrLocals(ir: *const IrBuf, cap64: u8, cap32: u8) IrDemand {
    var rem_uses: [ir_mod.max_inst]u16 = undefined;
    var sim_loc: [ir_mod.max_inst]u16 = undefined;
    const n: usize = ir.len;
    for (0..n) |i| {
        rem_uses[i] = ir.uses[i];
        sim_loc[i] = ir.loc[i];
    }
    var free_i64: u16 = @intCast((@as(u32, 1) << @as(u5, @intCast(cap64))) - 1);
    var free_i32: u16 = @intCast((@as(u32, 1) << @as(u5, @intCast(cap32))) - 1);
    var max64: u8 = 0;
    var max32: u8 = 0;

    for (0..n) |i| {
        const inst = ir.insts[i];
        if (inst.fl.dead or inst.op == .nop) continue;
        if (inst.fl.tree) {
            sim_loc[i] = ir_mod.loc_tree;
            continue;
        }
        if (inst.ty == .void) {
            switch (inst.op) {
                .set_x => {
                    if (inst.fl.sub) continue;
                    if (!ir.insts[inst.a].fl.tree and sim_loc[inst.a] == cm.local(inst.aux)) {
                        simReleaseVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.a);
                    } else {
                        simPushVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.a);
                    }
                },
                .set_nzcv => simPushVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.a),
                .mem_store => {
                    simPushVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.a);
                    simPushVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.b);
                    simReleaseVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.c);
                },
                .legacy_op, .term_goto => simReleaseVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.b),
                .side_exit => {
                    const always = if (ir.constVal(inst.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                    if (!always) simPushVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.a) else simReleaseVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.a);
                    var first_sub: usize = i;
                    while (first_sub > 0) {
                        const prev = ir.insts[first_sub - 1];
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
                    for (first_sub..i) |j| {
                        const si = ir.insts[j];
                        if (si.fl.dead or si.op == .nop) continue;
                        if (!ir.insts[si.a].fl.tree and sim_loc[si.a] == cm.local(si.aux)) {
                            simReleaseVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, si.a);
                        } else {
                            simPushVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, si.a);
                        }
                    }
                    simReleaseVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.b);
                },
                .term_cond, .term_indirect => {
                    simPushVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.a);
                    simReleaseVal(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, inst.b);
                },
                else => {},
            }
        } else {
            simConsumeExpr(ir, &rem_uses, &sim_loc, &free_i64, &free_i32, @intCast(i));
            if (ir.uses[i] == 0) continue;
            if (ir.uses[i] == 1 and sim_loc[i] == ir_mod.loc_none and canStackPassSim(ir, &sim_loc, i)) continue;
            if (sim_loc[i] == ir_mod.loc_none) {
                switch (inst.ty) {
                    .i64 => {
                        if (free_i64 == 0) return .{ .fallback = true };
                        const bit: u4 = @intCast(@ctz(free_i64));
                        free_i64 &= ~(@as(u16, 1) << bit);
                        sim_loc[i] = @intCast(cm.l_ir64 + bit);
                        const need: u8 = @as(u8, bit) + 1;
                        if (need > max64) max64 = need;
                    },
                    .i32 => {
                        if (free_i32 == 0) return .{ .fallback = true };
                        const bit: u4 = @intCast(@ctz(free_i32));
                        free_i32 &= ~(@as(u16, 1) << bit);
                        sim_loc[i] = @intCast(cm.l_ir32 + bit);
                        const need: u8 = @as(u8, bit) + 1;
                        if (need > max32) max32 = need;
                    },
                    else => unreachable,
                }
            }
        }
    }
    return .{ .n64 = max64, .n32 = max32, .fallback = false };
}

/// Pre-plan exact IR temp demand for a single-block module and cache `e.x.ir`
/// so `emitBody` lowers it directly without re-lifting or re-optimizing.
pub fn planSingle(e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, full: bool) IrDemand {
    const cap64: u8 = cm.n_ir64;
    const cap32: u8 = cm.n_ir32;
    var fw: u16 = ir_mod.no_val;
    // Non-self-loop single blocks already have their final `e.x.mem.plan`;
    // self-loops run `loopPreheader` after `locals()`, so plan conservatively and rebuild in `emitBody`.
    const plan_known = !self_loop;
    if (!buildIr(e, b, ops, self_loop, full, plan_known, &fw)) {
        e.x.ir_cached = false;
        return .{ .fallback = true };
    }
    const dem = simulateIrLocals(&e.x.ir, cap64, cap32);
    if (!dem.fallback and plan_known) {
        e.x.ir_cached = true;
        e.x.ir_cached_first_write = fw;
        e.x.ir_cached_ops_len = @intCast(ops.len);
    } else {
        e.x.ir_cached = false;
    }
    return dem;
}

/// Pre-plan maximum IR temp demand across all members of region `rg`
/// (or only cluster `cluster_filter` when emitting v2 per-cluster functions).
pub fn planRegion(e: *Emit, rg: *const jc.Region, cluster_filter: ?u8) IrDemand {
    const cap64: u8 = cm.n_ir64;
    const cap32: u8 = cm.n_ir32;
    var out: IrDemand = .{};
    for (0..rg.n) |m| {
        if (cluster_filter) |cl| if (rg.cl[m] != cl) continue;
        const blk = rg.block(m);
        const all = jit.ops(rg.cpu, blk);
        var u: usize = 0;
        while (u < all.len and jit.supported(all[u])) u += 1;
        const full = u == all.len;
        const self_loop = full and branch.selfLoop(all[all.len - 1], blk);
        var fw: u16 = ir_mod.no_val;
        if (!buildIr(e, blk, all[0..u], self_loop, full, false, &fw)) {
            out.fallback = true;
            continue;
        }
        const d = simulateIrLocals(&e.x.ir, cap64, cap32);
        if (d.fallback) {
            out.fallback = true;
        } else {
            out.n64 = @max(out.n64, d.n64);
            out.n32 = @max(out.n32, d.n32);
        }
    }
    e.x.ir_cached = false;
    return out;
}

/// Entry point called by `emit.zig` (`I.emitBody`) for every single-block
/// module and every region member.
pub fn emitBody(e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, full: bool) void {
    const start_pos = e.pos;
    const start_hints = e.nhints;
    const start_ok = e.ok;
    const start_stale = e.x.stale;
    const start_alu = e.x.alu;
    const start_vec = e.x.vec;
    const start_scalar_end = e.x.scalar_end;
    const start_fill_exit = e.x.mem.fill_exit;
    const start_dw = e.x.dw_written;

    if (tryEmitIr(e, b, ops, self_loop, full)) return;

    // Fallback on IR capacity or temp-pool overflow: rewind and run per-op.
    e.pos = start_pos;
    e.nhints = start_hints;
    e.ok = start_ok;
    e.x.stale = start_stale;
    e.x.alu = start_alu;
    e.x.vec = start_vec;
    e.x.scalar_end = start_scalar_end;
    e.x.mem.fill_exit = start_fill_exit;
    e.x.dw_written = start_dw;
    var pc = b.pc;
    for (ops, 0..) |o, k| {
        jit.emitOp(e, o, k, pc, b, self_loop);
        pc = O.nextPc(o, pc);
    }
    if (!full) e.handBack(ops.len, pc);
}

fn tryEmitIr(e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, full: bool) bool {
    const ir = &e.x.ir;

    var pcs: [66]u64 = undefined;
    var cur_pc = b.pc;
    for (ops, 0..) |o, k| {
        if (k < pcs.len) pcs[k] = cur_pc;
        cur_pc = O.nextPc(o, cur_pc);
    }
    const end_pc = cur_pc;

    var first_write_ir: u16 = ir_mod.no_val;
    var used_plan_known = false;
    if (e.x.ir_cached and e.x.ir_cached_ops_len == ops.len) {
        e.x.ir_cached = false;
        first_write_ir = e.x.ir_cached_first_write;
    } else {
        e.x.ir_cached = false;
        used_plan_known = true;
        if (!buildIr(e, b, ops, self_loop, full, true, &first_write_ir)) return false;
    }

    const start_pos = e.pos;
    const start_hints = e.nhints;
    const start_ok = e.ok;
    const start_stale = e.x.stale;
    const start_alu = e.x.alu;
    const start_vec = e.x.vec;
    const start_scalar_end = e.x.scalar_end;
    const start_fill_exit = e.x.mem.fill_exit;
    const start_dw = e.x.dw_written;

    // Lower optimized Flat IR to Wasm bytecode.
    var lw = LowerState.init(e, ir, b, ops, &pcs, self_loop, first_write_ir);
    if (!lw.lowerAll()) {
        if (!used_plan_known) return false;
        // If `plan_known=true` (delayed non-faulting flushes) needed 1 more temp
        // local than `planRegion`/`planSingle(self_loop)` allocated, cleanly retry
        // with `plan_known=false` before falling back to per-op `emitOp`.
        e.pos = start_pos;
        e.nhints = start_hints;
        e.ok = start_ok;
        e.x.stale = start_stale;
        e.x.alu = start_alu;
        e.x.vec = start_vec;
        e.x.scalar_end = start_scalar_end;
        e.x.mem.fill_exit = start_fill_exit;
        e.x.dw_written = start_dw;
        if (!buildIr(e, b, ops, self_loop, full, false, &first_write_ir)) return false;
        var lw2 = LowerState.init(e, ir, b, ops, &pcs, self_loop, first_write_ir);
        if (!lw2.lowerAll()) return false;
    }
    if (!full) {
        e.handBack(ops.len, end_pc);
    } else if (ops.len == 0 or jit.family(ops[ops.len - 1].h) != .branch) {
        jit.syncDw(e);
    }
    return true;
}

// ---- Lifter (A64 Op[] -> Flat SSA IrBuf) ------------------------------------

const n_xslots = 36; // 0..31 X/SP, 35 TPIDR_EL0

const LiftState = struct {
    ir: *IrBuf,
    e: *Emit,
    b: *const Block,
    ops: []const Op,
    self_loop: bool,
    plan_known: bool,
    has_fp_seg: bool,
    /// Current SSA value of each architectural X/SP/TPIDR slot (`no_val` = in Wasm local).
    reg_val: [n_xslots]Val = undefined,
    /// Cached `i32` low-half SSA value (`wrap32(reg_val[s])`) to eliminate repeated wraps.
    reg_val32: [n_xslots]Val = undefined,
    /// Known-zero mask inherited from `legacy_op` loads into a slot (`u64_all` = unknown).
    slot_zmask: [n_xslots]u64 = undefined,
    /// Bitmask of slots whose `reg_val` has not yet been written back via `set_x`.
    dirty_x: u64 = 0,
    /// Current lazy/exact SSA flags value (`no_val` = exact in architectural `l_nzcv`).
    cur_flags: Val = no_val,
    /// True if `cur_flags` has NOT yet been synced into architectural `l_nzcv`.
    flags_dirty: bool = false,

    fn init(ir: *IrBuf, e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, plan_known: bool) LiftState {
        var has_fp_seg = false;
        if (e.x.fp_level == 1 or e.x.fp_level == 2) {
            for (ops) |o| {
                if (jit.family(o.h) == .none) {
                    has_fp_seg = true;
                    break;
                }
            }
        }
        var s: LiftState = .{
            .ir = ir,
            .e = e,
            .b = b,
            .ops = ops,
            .self_loop = self_loop,
            .plan_known = plan_known,
            .has_fp_seg = has_fp_seg,
        };
        for (0..n_xslots) |i| {
            s.reg_val[i] = no_val;
            s.reg_val32[i] = no_val;
            s.slot_zmask[i] = u64_all;
        }
        return s;
    }

    fn isTrackedX(slot: u8) bool {
        return slot < 32 or slot == O.tpidr_slot;
    }

    fn getX(self: *LiftState, slot: u8) Val {
        if (slot == O.zr) return self.ir.k64(0);
        if (isTrackedX(slot)) {
            if (self.reg_val[slot] != no_val) return self.reg_val[slot];
            const v = self.ir.getX(slot);
            const zm = self.slot_zmask[slot];
            if (zm <= 0xff) {
                self.ir.insts[v].fl.w32 = true;
                self.ir.insts[v].aux16 = 8;
            } else if (zm <= 0xffff) {
                self.ir.insts[v].fl.w32 = true;
                self.ir.insts[v].aux16 = 16;
            } else if (zm <= u32_mask) {
                self.ir.insts[v].fl.w32 = true;
                self.ir.insts[v].aux16 = 32;
            }
            self.reg_val[slot] = v;
            return v;
        }
        // Should not happen for alu/bits/branch ops.
        return self.ir.getX(slot);
    }

    fn getW(self: *LiftState, slot: u8) Val {
        if (slot == O.zr) return self.ir.k32(0);
        if (isTrackedX(slot)) {
            if (self.reg_val32[slot] != no_val) return self.reg_val32[slot];
            const v32 = self.ir.un(.wrap32, .i32, self.getX(slot));
            self.reg_val32[slot] = v32;
            return v32;
        }
        return self.ir.un(.wrap32, .i32, self.getX(slot));
    }

    fn setX(self: *LiftState, slot: u8, v: Val) void {
        if (slot == O.zr) return;
        std.debug.assert(isTrackedX(slot));
        self.reg_val[slot] = v;
        self.reg_val32[slot] = no_val;
        self.slot_zmask[slot] = u64_all;
        self.dirty_x |= @as(u64, 1) << @intCast(slot);
    }

    fn setW(self: *LiftState, slot: u8, v32: Val) void {
        if (slot == O.zr) return;
        const v64 = self.ir.un(.zext32, .i64, v32);
        self.setX(slot, v64);
        self.reg_val32[slot] = v32;
    }

    fn getFlags(self: *LiftState) Val {
        if (self.cur_flags != no_val) return self.cur_flags;
        const raw = self.ir.getNzcv();
        const f = self.ir.un(.flags_exact, .flags, raw);
        self.cur_flags = f;
        return f;
    }

    fn setFlags(self: *LiftState, f: Val) void {
        self.cur_flags = f;
        self.flags_dirty = true;
    }

    fn flushRegs(self: *LiftState) void {
        self.flushRegsMask(self.dirty_x);
    }

    fn flushRegsMask(self: *LiftState, mask: u64) void {
        var d = self.dirty_x & mask;
        if (d == 0) return;
        self.dirty_x &= ~d;
        var slots: [36]u8 = undefined;
        var cnt: usize = 0;
        while (d != 0) : (d &= d - 1) {
            slots[cnt] = @intCast(@ctz(d));
            cnt += 1;
        }
        // Flush older SSA values first so copies (`MOV x16, x1; LDR x1, ...`)
        // emit `set_x(16, old_x1)` before `set_x(1, new_x1)`, letting `opt.zig`
        // coalesce both `old_x1` and `new_x1` into `cm.local(1)`.
        var i: usize = 1;
        while (i < cnt) : (i += 1) {
            const key = slots[i];
            const key_v = self.reg_val[key];
            var j = i;
            while (j > 0 and self.reg_val[slots[j - 1]] > key_v) : (j -= 1) {
                slots[j] = slots[j - 1];
            }
            slots[j] = key;
        }
        for (slots[0..cnt]) |s| {
            _ = self.ir.setX(s, self.reg_val[s]);
        }
    }

    fn flushFlagsExact(self: *LiftState) void {
        if (!self.flags_dirty or self.cur_flags == no_val) return;
        const packed_val = self.ir.un(.pack_nzcv, .i64, self.cur_flags);
        _ = self.ir.setNzcv(packed_val);
        self.flags_dirty = false;
    }

    fn invalidateAll(self: *LiftState) void {
        for (0..n_xslots) |i| {
            self.reg_val[i] = no_val;
            self.reg_val32[i] = no_val;
            self.slot_zmask[i] = u64_all;
        }
        self.dirty_x = 0;
        self.cur_flags = no_val;
        self.flags_dirty = false;
    }

    fn op2_64(self: *LiftState, slot: u8, s1: u8, s2: u8, mask: u64) Val {
        if (slot == O.zr) return self.ir.k64(0);
        var v = self.getX(slot);
        // Fast sign-extension forms: (v << s1) >>a s2 -> sext{8,16,32}_64(v) << (s1 - s2)!
        if ((s1 == 56 or s1 == 48 or s1 == 32) and s2 > 0 and s2 <= s1) {
            v = switch (s1) {
                56 => self.ir.un(.sext8_64, .i64, v),
                48 => self.ir.un(.sext16_64, .i64, v),
                else => self.ir.un(.sext32_64, .i64, v),
            };
            if (s1 > s2) v = self.ir.bin(.shl64, .i64, v, self.ir.k64(s1 - s2));
        } else {
            if (s1 != 0) v = self.ir.bin(.shl64, .i64, v, self.ir.k64(s1));
            if (s2 != 0) v = self.ir.bin(.shr_s64, .i64, v, self.ir.k64(s2));
        }
        if (mask != u64_all) v = self.ir.bin(.and64, .i64, v, self.ir.k64(mask));
        return v;
    }

    fn op2_32(self: *LiftState, slot: u8, s1: u8, s2: u8, mask: u64) Val {
        if (slot == O.zr) return self.ir.k32(0);
        // Common W-mode shifts: LSL #n (s1=n, s2=0), LSR #n (s1=32, s2=32+n, mask=u32>>n), ASR #n (s1=32, s2=32+n, mask=u32).
        if (s2 == 0 and (mask & u32_mask) == u32_mask) {
            var v = self.getW(slot);
            if (s1 != 0) v = self.ir.bin(.shl32, .i32, v, self.ir.k32(s1));
            return v;
        }
        if (s1 == 32 and s2 >= 32 and s2 < 64) {
            const sh = s2 - 32;
            const lsr_mask: u64 = u32_mask >> @intCast(sh);
            if (mask == lsr_mask) {
                var v = self.getW(slot);
                if (sh != 0) v = self.ir.bin(.shr_u32, .i32, v, self.ir.k32(sh));
                return v;
            }
            if ((mask & u32_mask) == u32_mask) {
                var v = self.getW(slot);
                if (sh != 0) v = self.ir.bin(.shr_s32, .i32, v, self.ir.k32(sh));
                return v;
            }
        }
        return self.ir.un(.wrap32, .i32, self.op2_64(slot, s1, s2, mask));
    }

    fn logicOp64(m: u8) ir_mod.Op {
        return switch (m & 3) {
            1 => .and64,
            2 => .xor64,
            3 => .or64,
            else => unreachable,
        };
    }

    fn logicOp32(m: u8) ir_mod.Op {
        return switch (m & 3) {
            1 => .and32,
            2 => .xor32,
            3 => .or32,
            else => unreachable,
        };
    }

    fn liftOp(self: *LiftState, o: Op, k: usize, pc: u64) void {
        _ = pc;
        switch (jit.family(o.h)) {
            .alu => self.liftAlu(o, k),
            .bits => self.liftBits(o),
            .branch => self.liftBranch(o, k),
            .mem => self.liftMem(o, k),
            .none => self.liftLegacy(o, k),
        }
    }

    fn isMemNoFault(self: *const LiftState, k: usize) bool {
        return self.plan_known and k < self.e.x.mem.plan.len and switch (self.e.x.mem.plan[k].mode) {
            .use, .hoist_use, .rg_hoist_use, .iv_use => true,
            else => false,
        };
    }

    /// True iff `emitMemAddr` can consume `inst.a` (`va`) under the current
    /// memory plan. When false (coalesced/hoisted cached base, const cluster, or
    /// head whose `head_lo != o.imm`), skipping `va` avoids dead `add64` ops,
    /// dead temp locals, and spurious liveness extensions on `o.b`.
    fn planNeedsVa(self: *const LiftState, o: Op, k: usize, is_reg: bool, wb: bool) bool {
        if (!self.plan_known) return true;
        const e = self.e;
        const p = if (k < e.x.mem.plan.len) e.x.mem.plan[k] else std.mem.zeroes(@TypeOf(e.x.mem.plan[0]));
        return switch (p.mode) {
            .normal => !p.is_const,
            .iv_use => true,
            .head => blk: {
                if (is_reg and !p.use_imm) break :blk true;
                if (p.is_const) break :blk false;
                const lo = e.x.mem.head_lo[p.cluster];
                break :blk !p.use_imm and !wb and o.b != O.zr and @as(u64, @bitCast(lo)) == o.imm;
            },
            .use => p.slot == LowerState.no_cache_slot and !p.is_const,
            .hoist_use => p.slot == LowerState.no_cache_slot,
            .rg_hoist_use, .rg_hoist_head => false,
        };
    }

    fn liftMem(self: *LiftState, o: Op, k: usize) void {
        if (self.has_fp_seg) {
            self.liftLegacy(o, k);
            return;
        }
        switch (o.h) {
            .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i, .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r, .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w => {
                const sz_log2: u16 = switch (o.h) {
                    .ldr8_i, .ldr8_r, .ldr8_w => 0,
                    .ldr16_i, .ldr16_r, .ldr16_w => 1,
                    .ldr32_i, .ldr32_r, .ldr32_w => 2,
                    else => 3,
                };
                const is_reg = switch (o.h) {
                    .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => true,
                    else => false,
                };
                const wb = switch (o.h) {
                    .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w => true,
                    else => false,
                };
                const old_b = if (wb) self.getX(o.b) else no_val;
                const va = if (!self.planNeedsVa(o, k, is_reg, wb))
                    no_val
                else if (is_reg)
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.op2_64(o.c, o.e, o.f, o.imm))
                else if (wb)
                    (if (o.f != 0 and o.imm != 0) self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm)) else old_b)
                else if (o.b == O.zr)
                    self.ir.k64(o.imm)
                else if (o.imm == 0)
                    self.getX(o.b)
                else
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));

                const no_fault = self.isMemNoFault(k);
                var lazy_f: Val = no_val;
                if (!no_fault) {
                    self.flushRegs();
                    if (self.flags_dirty) lazy_f = self.cur_flags;
                }
                const meta: u16 = sz_log2 |
                    (if (o.d != 0) ir_mod.mem_signed else 0) |
                    (if (o.d != 0 and o.g & 1 != 0) ir_mod.mem_w32_mask else 0);
                const v_ld = self.ir.append(.{
                    .op = .mem_load,
                    .ty = .i64,
                    .fl = .{ .side_fx = true, .sub = no_fault },
                    .aux = @intCast(k),
                    .a = va,
                    .b = lazy_f,
                    .aux16 = meta,
                });
                // Writeback, then Rt: with Rt == Rn the loaded value wins.
                if (wb and o.a != o.b and o.imm != 0) {
                    const new_b = if (o.f != 0 and va != no_val) va else self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm));
                    self.setX(o.b, new_b);
                }
                if (o.a != O.zr) {
                    self.setX(o.a, v_ld);
                }
            },
            .str8_i, .str16_i, .str32_i, .str64_i, .str8_r, .str16_r, .str32_r, .str64_r, .str8_w, .str16_w, .str32_w, .str64_w => {
                if (cm.isV(o.a)) {
                    self.liftLegacy(o, k);
                    return;
                }
                const sz_log2: u16 = switch (o.h) {
                    .str8_i, .str8_r, .str8_w => 0,
                    .str16_i, .str16_r, .str16_w => 1,
                    .str32_i, .str32_r, .str32_w => 2,
                    else => 3,
                };
                const is_reg = switch (o.h) {
                    .str8_r, .str16_r, .str32_r, .str64_r => true,
                    else => false,
                };
                const wb = switch (o.h) {
                    .str8_w, .str16_w, .str32_w, .str64_w => true,
                    else => false,
                };
                // Read store value BEFORE writeback (STR Xn, [Xn], #8 stores old Xn).
                const store_val = self.getX(o.a);
                const old_b = if (wb) self.getX(o.b) else no_val;
                const va = if (!self.planNeedsVa(o, k, is_reg, wb))
                    no_val
                else if (is_reg)
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.op2_64(o.c, o.e, o.f, o.imm))
                else if (wb)
                    (if (o.f != 0 and o.imm != 0) self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm)) else old_b)
                else if (o.b == O.zr)
                    self.ir.k64(o.imm)
                else if (o.imm == 0)
                    self.getX(o.b)
                else
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));

                const no_fault = self.isMemNoFault(k);
                var lazy_f: Val = no_val;
                if (!no_fault) {
                    self.flushRegs();
                    if (self.flags_dirty) lazy_f = self.cur_flags;
                }
                _ = self.ir.append(.{
                    .op = .mem_store,
                    .ty = .void,
                    .fl = .{ .side_fx = true, .sub = no_fault },
                    .aux = @intCast(k),
                    .a = va,
                    .b = store_val,
                    .c = lazy_f,
                    .aux16 = sz_log2,
                });
                if (wb and o.imm != 0) {
                    const new_b = if (o.f != 0 and va != no_val) va else self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm));
                    self.setX(o.b, new_b);
                }
            },
            else => self.liftLegacy(o, k),
        }
    }

    fn liftAlu(self: *LiftState, o: Op, k: usize) void {
        switch (o.h) {
            .nop => {},
            .movi => self.setX(o.a, self.ir.k64(o.imm)),
            .movk => {
                const piece: u64 = (@as(u64, o.e) | (@as(u64, o.f) << 8)) << @intCast(o.d);
                const cur = self.getX(o.a);
                if (self.ir.constVal(cur)) |kv| {
                    self.setX(o.a, self.ir.k64((kv & o.imm) | piece));
                    return;
                }
                const masked = self.ir.bin(.and64, .i64, cur, self.ir.k64(o.imm));
                self.setX(o.a, self.ir.bin(.or64, .i64, masked, self.ir.k64(piece)));
            },
            .mov => {
                if (o.a == O.zr) return;
                if (o.a == o.b and o.imm == u64_all) return;
                const src = self.getX(o.b);
                const src32 = if (isTrackedX(o.b)) self.reg_val32[o.b] else no_val;
                const src_zm = if (isTrackedX(o.b)) self.slot_zmask[o.b] else u64_all;
                if (o.imm == u64_all) {
                    self.setX(o.a, src);
                    self.reg_val32[o.a] = src32;
                    self.slot_zmask[o.a] = src_zm;
                } else if (o.imm == u32_mask) {
                    if (self.ir.constVal(src)) |kv| {
                        self.setX(o.a, self.ir.k64(kv & u32_mask));
                        return;
                    }
                    if (src32 != no_val and self.ir.insts[src].op == .zext32 and self.ir.insts[src].a == src32) {
                        if (o.a == o.b) return;
                        self.setX(o.a, src);
                        self.reg_val32[o.a] = src32;
                    } else if (src_zm <= u32_mask and self.ir.insts[src].op == .get_x) {
                        if (o.a == o.b) return;
                        self.setX(o.a, src);
                        self.reg_val32[o.a] = src32;
                        self.slot_zmask[o.a] = src_zm;
                    } else {
                        self.setW(o.a, self.getW(o.b));
                    }
                } else {
                    self.setX(o.a, self.ir.bin(.and64, .i64, src, self.ir.k64(o.imm)));
                }
            },
            .add_i => {
                if (o.d == 32) {
                    const b32 = self.getW(o.b);
                    const k32_u: u32 = @truncate(o.imm);
                    if (self.ir.constVal(b32)) |kv| {
                        self.setW(o.a, self.ir.k32(@bitCast(@as(u32, @truncate(kv)) +% k32_u)));
                        return;
                    }
                    const prev = self.ir.insts[b32];
                    if (prev.op == .add32) {
                        if (self.ir.constVal(prev.b)) |k1| {
                            const comb: u32 = @as(u32, @truncate(k1)) +% k32_u;
                            self.setW(o.a, self.ir.bin(.add32, .i32, prev.a, self.ir.k32(@bitCast(comb))));
                            return;
                        }
                    }
                    self.setW(o.a, self.ir.bin(.add32, .i32, b32, self.ir.k32(@bitCast(k32_u))));
                } else if (o.d == 0) {
                    const b64 = self.getX(o.b);
                    if (self.ir.constVal(b64)) |kv| {
                        self.setX(o.a, self.ir.k64(kv +% o.imm));
                        return;
                    }
                    const prev = self.ir.insts[b64];
                    if (prev.op == .add64) {
                        if (self.ir.constVal(prev.b)) |k1| {
                            self.setX(o.a, self.ir.bin(.add64, .i64, prev.a, self.ir.k64(k1 +% o.imm)));
                            return;
                        }
                    }
                    self.setX(o.a, self.ir.bin(.add64, .i64, b64, self.ir.k64(o.imm)));
                } else {
                    const sum = self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));
                    self.setX(o.a, self.ir.bin(.and64, .i64, sum, self.ir.k64(u64_all >> @intCast(o.d))));
                }
            },
            .adds_i => {
                // flags of (b << d) + imm + e; sub iff e != 0; operand B = (sub ? ~imm : imm) >> d
                const w32 = o.d == 32;
                const sub = o.e != 0;
                const cw: u6 = @intCast(o.d);
                const bk: u64 = (if (sub) ~o.imm else o.imm) >> cw;
                const dst: u8 = if (o.f != 0) o.a else O.zr;
                if (w32) {
                    const a32 = self.getW(o.b);
                    const b32 = self.ir.k32(@bitCast(@as(u32, @truncate(bk))));
                    if (dst != O.zr) {
                        const r32 = self.ir.bin(if (sub) .sub32 else .add32, .i32, a32, b32);
                        self.setW(dst, r32);
                    }
                    const f = self.ir.append(.{
                        .op = if (sub) .flags_sub else .flags_add,
                        .ty = .flags,
                        .fl = .{ .w32 = true },
                        .a = a32,
                        .b = b32,
                    });
                    self.setFlags(f);
                } else {
                    const a64 = self.getX(o.b);
                    const b64 = self.ir.k64(bk);
                    if (dst != O.zr) {
                        const r64 = self.ir.bin(if (sub) .sub64 else .add64, .i64, a64, b64);
                        self.setX(dst, r64);
                    }
                    const f = self.ir.append(.{
                        .op = if (sub) .flags_sub else .flags_add,
                        .ty = .flags,
                        .a = a64,
                        .b = b64,
                    });
                    self.setFlags(f);
                }
            },
            .logic_i => {
                if (o.d == 32) {
                    const b32 = self.getW(o.b);
                    const k32_v = self.ir.k32(@bitCast(@as(u32, @truncate(o.imm))));
                    self.setW(o.a, self.ir.bin(logicOp32(o.e), .i32, b32, k32_v));
                } else if (o.d == 0) {
                    const b64 = self.getX(o.b);
                    self.setX(o.a, self.ir.bin(logicOp64(o.e), .i64, b64, self.ir.k64(o.imm)));
                } else {
                    const r = self.ir.bin(logicOp64(o.e), .i64, self.getX(o.b), self.ir.k64(o.imm));
                    self.setX(o.a, self.ir.bin(.and64, .i64, r, self.ir.k64(u64_all >> @intCast(o.d))));
                }
            },
            .ands_i => {
                const w32 = o.d == 32;
                const dst: u8 = if (o.f != 0) o.a else O.zr;
                if (w32) {
                    const r32 = self.ir.bin(.and32, .i32, self.getW(o.b), self.ir.k32(@bitCast(@as(u32, @truncate(o.imm)))));
                    if (dst != O.zr) self.setW(dst, r32);
                    const f = self.ir.append(.{ .op = .flags_logic, .ty = .flags, .fl = .{ .w32 = true }, .a = r32 });
                    self.setFlags(f);
                } else {
                    const r64 = self.ir.bin(.and64, .i64, self.getX(o.b), self.ir.k64(o.imm));
                    if (dst != O.zr) self.setX(dst, r64);
                    const f = self.ir.append(.{ .op = .flags_logic, .ty = .flags, .a = r64 });
                    self.setFlags(f);
                }
            },
            .add_rr, .addsub_r => {
                const sub = o.g & 1 != 0;
                const w32 = o.g & 8 != 0;
                if (w32) {
                    const a32 = self.getW(o.b);
                    const b32 = if (o.h == .add_rr) self.getW(o.c) else self.op2_32(o.c, o.d, o.e, o.imm);
                    self.setW(o.a, self.ir.bin(if (sub) .sub32 else .add32, .i32, a32, b32));
                } else {
                    const a64 = self.getX(o.b);
                    const b64 = if (o.h == .add_rr) self.getX(o.c) else self.op2_64(o.c, o.d, o.e, o.imm);
                    self.setX(o.a, self.ir.bin(if (sub) .sub64 else .add64, .i64, a64, b64));
                }
            },
            .adds_rr, .addsubs_r => {
                const sub = o.g & 1 != 0;
                const dst: u8 = if (o.g & 2 != 0) o.a else O.zr;
                const w32 = o.g & 8 != 0;
                if (w32) {
                    const a32 = self.getW(o.b);
                    const b32 = if (o.h == .adds_rr) self.getW(o.c) else self.op2_32(o.c, o.d, o.e, o.imm);
                    if (dst != O.zr) self.setW(dst, self.ir.bin(if (sub) .sub32 else .add32, .i32, a32, b32));
                    const f = self.ir.append(.{
                        .op = if (sub) .flags_sub else .flags_add,
                        .ty = .flags,
                        .fl = .{ .w32 = true },
                        .a = a32,
                        .b = b32,
                    });
                    self.setFlags(f);
                } else {
                    const a64 = self.getX(o.b);
                    const b64 = if (o.h == .adds_rr) self.getX(o.c) else self.op2_64(o.c, o.d, o.e, o.imm);
                    if (dst != O.zr) self.setX(dst, self.ir.bin(if (sub) .sub64 else .add64, .i64, a64, b64));
                    const f = self.ir.append(.{
                        .op = if (sub) .flags_sub else .flags_add,
                        .ty = .flags,
                        .a = a64,
                        .b = b64,
                    });
                    self.setFlags(f);
                }
            },
            .logic_r, .logic_ror => {
                const inv = o.g & 4 != 0;
                const w32 = o.g & 8 != 0;
                if (w32) {
                    const a32 = self.getW(o.b);
                    var b32 = if (o.h == .logic_r)
                        self.op2_32(o.c, o.d, o.e, o.imm)
                    else if (o.c == O.zr)
                        self.ir.k32(0)
                    else
                        self.ir.bin(.rotr32, .i32, self.getW(o.c), self.ir.k32(o.d));
                    if (inv) b32 = self.ir.bin(.xor32, .i32, b32, self.ir.k32(-1));
                    self.setW(o.a, self.ir.bin(logicOp32(o.g), .i32, a32, b32));
                } else {
                    const a64 = self.getX(o.b);
                    var b64 = if (o.h == .logic_r)
                        self.op2_64(o.c, o.d, o.e, o.imm)
                    else if (o.c == O.zr)
                        self.ir.k64(0)
                    else
                        self.ir.bin(.rotr64, .i64, self.getX(o.c), self.ir.k64(o.d));
                    if (inv) b64 = self.ir.bin(.xor64, .i64, b64, self.ir.k64(u64_all));
                    self.setX(o.a, self.ir.bin(logicOp64(o.g), .i64, a64, b64));
                }
            },
            .ands_r => {
                const dst: u8 = if (o.g & 2 != 0) o.a else O.zr;
                const inv = o.g & 4 != 0;
                const w32 = o.g & 8 != 0;
                if (w32) {
                    var b32 = self.op2_32(o.c, o.d, o.e, o.imm);
                    if (inv) b32 = self.ir.bin(.xor32, .i32, b32, self.ir.k32(-1));
                    const r32 = self.ir.bin(.and32, .i32, self.getW(o.b), b32);
                    if (dst != O.zr) self.setW(dst, r32);
                    const f = self.ir.append(.{ .op = .flags_logic, .ty = .flags, .fl = .{ .w32 = true }, .a = r32 });
                    self.setFlags(f);
                } else {
                    var b64 = self.op2_64(o.c, o.d, o.e, o.imm);
                    if (inv) b64 = self.ir.bin(.xor64, .i64, b64, self.ir.k64(u64_all));
                    const r64 = self.ir.bin(.and64, .i64, self.getX(o.b), b64);
                    if (dst != O.zr) self.setX(dst, r64);
                    const f = self.ir.append(.{ .op = .flags_logic, .ty = .flags, .a = r64 });
                    self.setFlags(f);
                }
            },
            .csel => {
                const mask: u16 = @truncate(o.imm);
                const inc = o.imm & (1 << 16) != 0;
                const inv = o.imm & (1 << 17) != 0;
                const w32 = o.imm & (1 << 18) != 0;
                // Direct `CSET` (`CSINC Rd, RZR, RZR, !cond`) and `CINC` (`CSINC Rd, Rn, Rn, !cond`):
                // eliminates `select` + constants and lets downstream `CBZ`/`CBNZ` fold directly!
                if (inc and !inv and o.b == o.c) {
                    const inv_mask: u16 = ~mask;
                    const cnd_inv = if (inv_mask == 0)
                        self.ir.k32(0)
                    else if (inv_mask == 0xffff)
                        self.ir.k32(1)
                    else
                        self.ir.append(.{ .op = .test_cond, .ty = .i32, .a = self.getFlags(), .aux16 = inv_mask });
                    if (o.b == O.zr) {
                        if (w32) {
                            self.setW(o.a, cnd_inv);
                        } else {
                            self.setX(o.a, self.ir.un(.zext32, .i64, cnd_inv));
                        }
                        return;
                    }
                    if (w32) {
                        self.setW(o.a, self.ir.bin(.add32, .i32, self.getW(o.b), cnd_inv));
                    } else {
                        self.setX(o.a, self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.un(.zext32, .i64, cnd_inv)));
                    }
                    return;
                }
                const cnd = self.ir.append(.{ .op = .test_cond, .ty = .i32, .a = self.getFlags(), .aux16 = mask });
                if (w32) {
                    const t32 = self.getW(o.b);
                    var fv32 = self.getW(o.c);
                    if (inv) fv32 = self.ir.bin(.xor32, .i32, fv32, self.ir.k32(-1));
                    if (inc) fv32 = self.ir.bin(.add32, .i32, fv32, self.ir.k32(1));
                    self.setW(o.a, self.ir.tri(.sel32, .i32, t32, fv32, cnd));
                } else {
                    const t64 = self.getX(o.b);
                    var fv64 = self.getX(o.c);
                    if (inv) fv64 = self.ir.bin(.xor64, .i64, fv64, self.ir.k64(u64_all));
                    if (inc) fv64 = self.ir.bin(.add64, .i64, fv64, self.ir.k64(1));
                    self.setX(o.a, self.ir.tri(.sel64, .i64, t64, fv64, cnd));
                }
            },
            .ccmp => {
                const w32 = o.d == 32;
                const sub = o.imm & (1 << 20) != 0;
                const imm5: u64 = (o.imm >> 24) & 31;
                const def: u4 = @intCast((o.imm >> 16) & 15);
                const cnd = self.ir.append(.{ .op = .test_cond, .ty = .i32, .a = self.getFlags(), .aux16 = @truncate(o.imm) });
                const inner_f = if (w32) blk: {
                    const a32 = self.getW(o.b);
                    const b32 = if (o.c == O.zr)
                        self.ir.k32(@intCast(imm5))
                    else if (imm5 != 0)
                        self.ir.bin(.add32, .i32, self.getW(o.c), self.ir.k32(@intCast(imm5)))
                    else
                        self.getW(o.c);
                    break :blk self.ir.append(.{
                        .op = if (sub) .flags_sub else .flags_add,
                        .ty = .flags,
                        .fl = .{ .w32 = true },
                        .a = a32,
                        .b = b32,
                    });
                } else blk: {
                    const a64 = self.getX(o.b);
                    const b64 = if (o.c == O.zr)
                        self.ir.k64(imm5)
                    else if (imm5 != 0)
                        self.ir.bin(.add64, .i64, self.getX(o.c), self.ir.k64(imm5))
                    else
                        self.getX(o.c);
                    break :blk self.ir.append(.{
                        .op = if (sub) .flags_sub else .flags_add,
                        .ty = .flags,
                        .a = a64,
                        .b = b64,
                    });
                };
                const f = self.ir.append(.{
                    .op = .flags_ccmp,
                    .ty = .flags,
                    .aux = def,
                    .a = cnd,
                    .b = inner_f,
                });
                self.setFlags(f);
            },
            .adc => {
                const sub = o.g & 1 != 0;
                const sets_flags = o.g & 2 != 0;
                const writes = o.g & 4 != 0;
                const w32 = o.g & 8 != 0;
                if (!sets_flags) {
                    if (!writes) return;
                    const cin = self.ir.append(.{ .op = .test_cond, .ty = .i32, .a = self.getFlags(), .aux16 = cond_masks[2] });
                    if (w32) {
                        var b32 = self.getW(o.c);
                        if (sub) b32 = self.ir.bin(.xor32, .i32, b32, self.ir.k32(-1));
                        const s = self.ir.bin(.add32, .i32, self.getW(o.b), b32);
                        self.setW(o.a, self.ir.bin(.add32, .i32, s, cin));
                    } else {
                        var b64 = self.getX(o.c);
                        if (sub) b64 = self.ir.bin(.xor64, .i64, b64, self.ir.k64(u64_all));
                        const s = self.ir.bin(.add64, .i64, self.getX(o.b), b64);
                        self.setX(o.a, self.ir.bin(.add64, .i64, s, self.ir.un(.zext32, .i64, cin)));
                    }
                } else {
                    // ADCS/SBCS: delegate cleanly to legacy alu.emit (rare).
                    self.liftLegacy(o, k);
                }
            },
            else => unreachable,
        }
    }

    fn liftBits(self: *LiftState, o: Op) void {
        switch (o.h) {
            .ubfm => { // ((b << d) >> e) << f
                // W-mode UBFM (`LSL W`, `LSR W`, `UBFX W`, `UBFIZ W`, `UXTB`, `UXTH`)
                if (o.d >= 32 and o.e >= 32 and o.d < 64 and o.e < 64) {
                    if (o.f == 0) {
                        var v = self.getW(o.b);
                        if (o.d == o.e and o.d > 32) {
                            // UXTB / UXTH / UBFX lsb=0: single mask instead of 2 shifts!
                            const mask: u32 = @as(u32, 0xffff_ffff) >> @intCast(o.d - 32);
                            v = self.ir.bin(.and32, .i32, v, self.ir.k32(@bitCast(mask)));
                        } else if (o.e > o.d and o.d > 32) {
                            // UBFX lsb>0: (v >> (e - d)) & (0xffffffff >> (e - 32)) lets zmask drop redundant masks!
                            const sh: u5 = @intCast(o.e - o.d);
                            const mask: u32 = @as(u32, 0xffff_ffff) >> @intCast(o.e - 32);
                            v = self.ir.bin(.shr_u32, .i32, v, self.ir.k32(sh));
                            v = self.ir.bin(.and32, .i32, v, self.ir.k32(@bitCast(mask)));
                        } else {
                            if (o.d > 32) v = self.ir.bin(.shl32, .i32, v, self.ir.k32(o.d - 32));
                            if (o.e > 32) v = self.ir.bin(.shr_u32, .i32, v, self.ir.k32(o.e - 32));
                        }
                        self.setW(o.a, v);
                        return;
                    } else if (o.d == o.e and o.f < 32 and o.d >= 32 + o.f) {
                        // LSL Wd, Wn, #f (o.d == 32 + f) -> 1 op shl32!
                        // UBFIZ Wd, Wn, #f, #w (o.d > 32 + f) -> mask32 + shl32!
                        var v = self.getW(o.b);
                        if (o.d > 32 + o.f) {
                            const mask: u32 = @as(u32, 0xffff_ffff) >> @intCast(o.d - 32);
                            v = self.ir.bin(.and32, .i32, v, self.ir.k32(@bitCast(mask)));
                        }
                        v = self.ir.bin(.shl32, .i32, v, self.ir.k32(o.f));
                        self.setW(o.a, v);
                        return;
                    }
                }
                var v = self.getX(o.b);
                if (o.d == o.e and o.f == 0 and o.d > 0) {
                    v = self.ir.bin(.and64, .i64, v, self.ir.k64(u64_all >> @intCast(o.d)));
                } else if (o.d == o.e and o.f > 0 and o.d >= o.f) {
                    // LSL Xd, Xn, #f (o.d == o.f) -> 1 op shl64 (drops dead mask)!
                    // UBFIZ Xd, Xn, #f, #w (o.d > o.f) -> mask64 + shl64!
                    if (o.d > o.f) {
                        v = self.ir.bin(.and64, .i64, v, self.ir.k64(u64_all >> @intCast(o.d)));
                    }
                    v = self.ir.bin(.shl64, .i64, v, self.ir.k64(o.f));
                } else if (o.e > o.d and o.d > 0 and o.f == 0) {
                    v = self.ir.bin(.shr_u64, .i64, v, self.ir.k64(o.e - o.d));
                    v = self.ir.bin(.and64, .i64, v, self.ir.k64(u64_all >> @intCast(o.e)));
                } else {
                    if (o.d != 0) v = self.ir.bin(.shl64, .i64, v, self.ir.k64(o.d));
                    if (o.e != 0) v = self.ir.bin(.shr_u64, .i64, v, self.ir.k64(o.e));
                    if (o.f != 0) v = self.ir.bin(.shl64, .i64, v, self.ir.k64(o.f));
                }
                self.setX(o.a, v);
            },
            .sbfm => { // (((b << d) >>a e) << f) & (~0 >> g)
                // W-mode SBFM (`ASR W`, `SBFX W`, `SBFIZ W`, `SXTB W`, `SXTH W`): native i32!
                if (o.g == 32 and o.d >= 32 and o.e >= 32 and o.d < 64 and o.e < 64 and o.f < 32) {
                    var v = self.getW(o.b);
                    if (o.d > 32) v = self.ir.bin(.shl32, .i32, v, self.ir.k32(o.d - 32));
                    if (o.e > 32) v = self.ir.bin(.shr_s32, .i32, v, self.ir.k32(o.e - 32));
                    if (o.f > 0) v = self.ir.bin(.shl32, .i32, v, self.ir.k32(o.f));
                    self.setW(o.a, v);
                    return;
                }
                var v = self.getX(o.b);
                if (o.f == 0 and o.d == o.e and (o.d == 56 or o.d == 48 or o.d == 32)) {
                    v = switch (o.d) {
                        56 => self.ir.un(.sext8_64, .i64, v),
                        48 => self.ir.un(.sext16_64, .i64, v),
                        else => self.ir.un(.sext32_64, .i64, v),
                    };
                } else {
                    if (o.d != 0) v = self.ir.bin(.shl64, .i64, v, self.ir.k64(o.d));
                    if (o.e != 0) v = self.ir.bin(.shr_s64, .i64, v, self.ir.k64(o.e));
                    if (o.f != 0) v = self.ir.bin(.shl64, .i64, v, self.ir.k64(o.f));
                }
                if (o.g != 0) v = self.ir.bin(.and64, .i64, v, self.ir.k64(u64_all >> @intCast(o.g)));
                self.setX(o.a, v);
            },
            .bfm => { // ((a & ~imm) | ((b << d) >> e) << f) & (~0 >> g)
                // W-mode BFM (`BFI W`, `BFXIL W`): native i32!
                if (o.g == 32 and o.d >= 32 and o.e >= 32 and o.d < 64 and o.e < 64 and o.f < 32) {
                    var dst = self.getW(o.a);
                    const keep: u32 = ~@as(u32, @truncate(o.imm));
                    if (keep != 0xffff_ffff) dst = self.ir.bin(.and32, .i32, dst, self.ir.k32(@bitCast(keep)));
                    var src = self.getW(o.b);
                    if (o.d == o.e and o.d > 32) {
                        const mask: u32 = @as(u32, 0xffff_ffff) >> @intCast(o.d - 32);
                        src = self.ir.bin(.and32, .i32, src, self.ir.k32(@bitCast(mask)));
                    } else if (o.e > o.d and o.d > 32) {
                        const mask: u32 = @as(u32, 0xffff_ffff) >> @intCast(o.e - 32);
                        src = self.ir.bin(.shr_u32, .i32, src, self.ir.k32(o.e - o.d));
                        src = self.ir.bin(.and32, .i32, src, self.ir.k32(@bitCast(mask)));
                    } else {
                        if (o.d > 32) src = self.ir.bin(.shl32, .i32, src, self.ir.k32(o.d - 32));
                        if (o.e > 32) src = self.ir.bin(.shr_u32, .i32, src, self.ir.k32(o.e - 32));
                    }
                    if (o.f > 0) src = self.ir.bin(.shl32, .i32, src, self.ir.k32(o.f));
                    self.setW(o.a, self.ir.bin(.or32, .i32, dst, src));
                    return;
                }
                var dst = self.getX(o.a);
                if (~o.imm != u64_all) dst = self.ir.bin(.and64, .i64, dst, self.ir.k64(~o.imm));
                var src = self.getX(o.b);
                if (o.d == o.e and o.d > 0) {
                    src = self.ir.bin(.and64, .i64, src, self.ir.k64(u64_all >> @intCast(o.d)));
                } else {
                    if (o.d != 0) src = self.ir.bin(.shl64, .i64, src, self.ir.k64(o.d));
                    if (o.e != 0) src = self.ir.bin(.shr_u64, .i64, src, self.ir.k64(o.e));
                }
                if (o.f != 0) src = self.ir.bin(.shl64, .i64, src, self.ir.k64(o.f));
                var r = self.ir.bin(.or64, .i64, dst, src);
                if (o.g != 0) r = self.ir.bin(.and64, .i64, r, self.ir.k64(u64_all >> @intCast(o.g)));
                self.setX(o.a, r);
            },
            .extr => { // EXTR(b:c, d) at 64 (e=0) or 32 (e=32) bits, d in 1..63
                const lsb: u64 = o.d;
                if (o.b == o.c) {
                    // ROR immediate alias -> single native rotate!
                    if (o.e == 0) {
                        self.setX(o.a, self.ir.bin(.rotr64, .i64, self.getX(o.b), self.ir.k64(lsb)));
                    } else {
                        self.setW(o.a, self.ir.bin(.rotr32, .i32, self.getW(o.b), self.ir.k32(@intCast(lsb))));
                    }
                    return;
                }
                if (o.e == 0) {
                    const lo = self.ir.bin(.shr_u64, .i64, self.getX(o.c), self.ir.k64(lsb));
                    const hi = self.ir.bin(.shl64, .i64, self.getX(o.b), self.ir.k64(64 - lsb));
                    self.setX(o.a, self.ir.bin(.or64, .i64, lo, hi));
                } else if (lsb == 0) {
                    self.setW(o.a, self.getW(o.c));
                } else {
                    // Native 32-bit EXTR W: (w_c >> lsb) | (w_b << (32 - lsb))!
                    const lo = self.ir.bin(.shr_u32, .i32, self.getW(o.c), self.ir.k32(@intCast(lsb)));
                    const hi = self.ir.bin(.shl32, .i32, self.getW(o.b), self.ir.k32(@intCast(32 - lsb)));
                    self.setW(o.a, self.ir.bin(.or32, .i32, lo, hi));
                }
            },
            .lslv, .lsrv, .asrv, .rorv => {
                if (o.d == 0) {
                    const op: ir_mod.Op = switch (o.h) {
                        .lslv => .shl64,
                        .lsrv => .shr_u64,
                        .asrv => .shr_s64,
                        else => .rotr64,
                    };
                    self.setX(o.a, self.ir.bin(op, .i64, self.getX(o.b), self.getX(o.c)));
                } else {
                    const op: ir_mod.Op = switch (o.h) {
                        .lslv => .shl32,
                        .lsrv => .shr_u32,
                        .asrv => .shr_s32,
                        else => .rotr32,
                    };
                    self.setW(o.a, self.ir.bin(op, .i32, self.getW(o.b), self.getW(o.c)));
                }
            },
            .madd => { // d +- b * c, & (~0 >> f)
                const sub = o.e != 0;
                if (o.f == 32) {
                    const prod = self.ir.bin(.mul32, .i32, self.getW(o.b), self.getW(o.c));
                    const r = if (o.d == O.zr and !sub)
                        prod
                    else
                        self.ir.bin(if (sub) .sub32 else .add32, .i32, self.getW(o.d), prod);
                    self.setW(o.a, r);
                } else {
                    const prod = self.ir.bin(.mul64, .i64, self.getX(o.b), self.getX(o.c));
                    const r = if (o.d == O.zr and !sub)
                        prod
                    else
                        self.ir.bin(if (sub) .sub64 else .add64, .i64, self.getX(o.d), prod);
                    self.setX(o.a, if (o.f != 0) self.ir.bin(.and64, .i64, r, self.ir.k64(u64_all >> @intCast(o.f))) else r);
                }
            },
            .maddl => { // d +- ext32(b) * ext32(c); f = 1 signed, 0 unsigned
                const sub = o.e != 0;
                const ext_op: ir_mod.Op = if (o.f != 0) .sext32 else .zext32;
                const eb = self.ir.un(ext_op, .i64, self.getW(o.b));
                const ec = self.ir.un(ext_op, .i64, self.getW(o.c));
                const prod = self.ir.bin(.mul64, .i64, eb, ec);
                const r = if (o.d == O.zr and !sub)
                    prod
                else
                    self.ir.bin(if (sub) .sub64 else .add64, .i64, self.getX(o.d), prod);
                self.setX(o.a, r);
            },
            .umulh, .smulh => {
                const op: ir_mod.Op = if (o.h == .smulh) .mulhs64 else .mulhu64;
                self.setX(o.a, self.ir.bin(op, .i64, self.getX(o.b), self.getX(o.c)));
            },
            .udiv => {
                if (o.d == 32) {
                    self.setW(o.a, self.ir.bin(.udiv32, .i32, self.getW(o.b), self.getW(o.c)));
                } else {
                    self.setX(o.a, self.ir.bin(.udiv64, .i64, self.getX(o.b), self.getX(o.c)));
                }
            },
            .sdiv => {
                if (o.d == 32) {
                    self.setW(o.a, self.ir.bin(.sdiv32, .i32, self.getW(o.b), self.getW(o.c)));
                } else {
                    self.setX(o.a, self.ir.bin(.sdiv64, .i64, self.getX(o.b), self.getX(o.c)));
                }
            },
            .rev1 => {
                if (o.d == 4) { // CLZ (fuse RBIT + CLZ into native Wasm i32.ctz / i64.ctz!)
                    if (o.e != 0) {
                        const xsrc = if (isTrackedX(o.b)) self.reg_val[o.b] else no_val;
                        if (xsrc != no_val and self.ir.insts[xsrc].op == .rev1 and self.ir.insts[xsrc].aux == 0 and self.ir.insts[xsrc].fl.w32) {
                            const wsrc = self.ir.un(.wrap32, .i32, self.ir.insts[xsrc].a);
                            self.setW(o.a, self.ir.un(.ctz32, .i32, wsrc));
                        } else {
                            self.setW(o.a, self.ir.un(.clz32, .i32, self.getW(o.b)));
                        }
                    } else {
                        const xsrc = self.getX(o.b);
                        if (self.ir.insts[xsrc].op == .rev1 and self.ir.insts[xsrc].aux == 0 and !self.ir.insts[xsrc].fl.w32) {
                            self.setX(o.a, self.ir.un(.ctz64, .i64, self.ir.insts[xsrc].a));
                        } else {
                            self.setX(o.a, self.ir.un(.clz64, .i64, xsrc));
                        }
                    }
                } else if (o.d == 5) { // CLS: clz((v ^ (v << 1)) | 1) in native i32/i64 IR!
                    if (o.e != 0) {
                        const w = self.getW(o.b);
                        const sh = self.ir.bin(.shl32, .i32, w, self.ir.k32(1));
                        const x = self.ir.bin(.xor32, .i32, w, sh);
                        const o1 = self.ir.bin(.or32, .i32, x, self.ir.k32(1));
                        self.setW(o.a, self.ir.un(.clz32, .i32, o1));
                    } else {
                        const x0 = self.getX(o.b);
                        const sh = self.ir.bin(.shl64, .i64, x0, self.ir.k64(1));
                        const x = self.ir.bin(.xor64, .i64, x0, sh);
                        const o1 = self.ir.bin(.or64, .i64, x, self.ir.k64(1));
                        self.setX(o.a, self.ir.un(.clz64, .i64, o1));
                    }
                } else {
                    const r = self.ir.append(.{
                        .op = .rev1,
                        .ty = .i64,
                        .fl = .{ .w32 = o.e != 0 },
                        .aux = o.d,
                        .a = self.getX(o.b),
                    });
                    self.setX(o.a, r);
                }
            },
            else => unreachable,
        }
    }

    fn branchCond(self: *LiftState, o: Op) Val {
        return switch (o.h) {
            .bcond, .bcond_x => blk: {
                const m: u16 = @as(u16, o.d) | (@as(u16, o.e) << 8);
                if (m == 0xffff) break :blk self.ir.k32(1);
                break :blk self.ir.append(.{ .op = .test_cond, .ty = .i32, .a = self.getFlags(), .aux16 = m });
            },
            .cbz, .cbz_x => blk: {
                if (o.e == 32) {
                    const w = self.getW(o.a);
                    // Wasm `if` / `select` test `i32 != 0` directly: skip double `i32.eqz` on CBNZ W!
                    break :blk if (o.d != 0) w else self.ir.un(.eqz32, .i32, w);
                }
                const x = self.getX(o.a);
                break :blk if (o.d != 0)
                    self.ir.cmp64(.ne, x, self.ir.k64(0))
                else
                    self.ir.un(.eqz64, .i32, x);
            },
            .tbz, .tbz_x => blk: {
                const bit_i: u6 = @intCast(o.d & 63);
                if (bit_i == 31) {
                    // Sign-bit test of W register: `w <s 0` / `w >=s 0` (3 B vs 7-8 B!).
                    break :blk self.ir.cmp32(if (o.e != 0) .lt_s else .ge_s, self.getW(o.a), self.ir.k32(0));
                }
                if (bit_i == 63) {
                    // Sign-bit test of X register: `x <s 0` / `x >=s 0` (3 B vs 12-13 B!).
                    break :blk self.ir.cmp64(if (o.e != 0) .lt_s else .ge_s, self.getX(o.a), self.ir.k64(0));
                }
                const bit = @as(u64, 1) << bit_i;
                if (bit_i < 32) {
                    const masked = self.ir.bin(.and32, .i32, self.getW(o.a), self.ir.k32(@bitCast(@as(u32, @truncate(bit)))));
                    // Skip double `i32.eqz` on TBNZ (bit < 32)!
                    break :blk if (o.e != 0) masked else self.ir.un(.eqz32, .i32, masked);
                }
                const masked64 = self.ir.bin(.and64, .i64, self.getX(o.a), self.ir.k64(bit));
                break :blk if (o.e != 0)
                    self.ir.cmp64(.ne, masked64, self.ir.k64(0))
                else
                    self.ir.un(.eqz64, .i32, masked64);
            },
            else => unreachable,
        };
    }

    fn liftBranch(self: *LiftState, o: Op, k: usize) void {
        switch (o.h) {
            .b_f => {},
            .bl_f => {
                const lnk = (o.imm & ~@as(u64, 0xfff)) +% (@as(u64, o.d) | (@as(u64, o.e) << 8));
                self.setX(30, self.ir.k64(lnk));
            },
            .bcond_x, .cbz_x, .tbz_x => {
                const cnd = self.branchCond(o);
                // Any dirty X register that is unconditionally overwritten by pure
                // ALU/BITS/BL ops before the next legacy_op/branch/side_exit on the
                // hot fall-through path only needs its store inside the cold side-exit arm!
                var overwritten: u64 = 0;
                if (self.dirty_x != 0) {
                    for (self.ops[k + 1 ..]) |nxt| {
                        const fam = jit.family(nxt.h);
                        if (fam == .alu) {
                            if (nxt.h == .adc and nxt.g & 2 != 0) break;
                            overwritten |= jit.usage(nxt).write;
                        } else if (fam == .bits) {
                            overwritten |= jit.usage(nxt).write;
                        } else if (fam == .branch and (nxt.h == .b_f or nxt.h == .bl_f)) {
                            overwritten |= jit.usage(nxt).write;
                        } else {
                            if (fam == .branch and nxt.h == .bl) overwritten |= @as(u64, 1) << 30;
                            break;
                        }
                    }
                }
                self.flushRegsMask(~overwritten);
                var defer_mask = self.dirty_x & overwritten;
                while (defer_mask != 0) : (defer_mask &= defer_mask - 1) {
                    const s: u8 = @intCast(@ctz(defer_mask));
                    _ = self.ir.append(.{
                        .op = .set_x,
                        .ty = .void,
                        .fl = .{ .side_fx = true, .sub = true },
                        .aux = s,
                        .a = self.reg_val[s],
                    });
                }
                const live_f = if (self.flags_dirty) self.cur_flags else no_val;
                _ = self.ir.append(.{
                    .op = .side_exit,
                    .ty = .void,
                    .fl = .{ .side_fx = true },
                    .aux = @intCast(k),
                    .a = cnd,
                    .b = live_f,
                    .aux16 = self.ir.addImm(o.imm),
                });
            },
            .bcond, .cbz, .tbz => {
                const cnd = self.branchCond(o);
                self.flushRegs();
                const live_f = if (self.flags_dirty) self.cur_flags else no_val;
                _ = self.ir.append(.{
                    .op = .term_cond,
                    .ty = .void,
                    .fl = .{ .side_fx = true, .sub = self.self_loop },
                    .aux = @intCast(k),
                    .a = cnd,
                    .b = live_f,
                    .aux16 = self.ir.addImm(o.imm),
                });
                self.flags_dirty = false;
            },
            .b, .bl, .goto => {
                if (o.h == .bl) self.setX(30, self.ir.k64(self.b.end_pc));
                self.flushRegs();
                const live_f = if (self.flags_dirty) self.cur_flags else no_val;
                _ = self.ir.append(.{
                    .op = .term_goto,
                    .ty = .void,
                    .fl = .{ .side_fx = true, .sub = self.self_loop },
                    .aux = @intCast(k),
                    .b = live_f,
                    .aux16 = self.ir.addImm(o.imm),
                });
                self.flags_dirty = false;
            },
            .br, .blr => {
                // Read target before BLR overwrites x30!
                const target = self.getX(o.b);
                if (o.h == .blr) self.setX(30, self.ir.k64(self.b.end_pc));
                self.flushRegs();
                const live_f = if (self.flags_dirty) self.cur_flags else no_val;
                _ = self.ir.append(.{
                    .op = .term_indirect,
                    .ty = .void,
                    .fl = .{ .side_fx = true, .w32 = o.h == .blr, .signed = o.h == .br and o.d != 0 },
                    .aux = @intCast(k),
                    .a = target,
                    .b = live_f,
                });
                self.flags_dirty = false;
            },
            else => unreachable,
        }
    }

    fn isPureNonExiting(e: *Emit, o: Op) bool {
        if (jit.family(o.h) != .none) return false;
        if (gen.decode(o.aux())) |f| {
            return switch (f.kind) {
                .to_x, .from_x, .ins64, .movi, .logic, .dup, .mrs_fp, .mrs_k, .fmov1, .fimm => true,
                else => false,
            };
        }
        if (e.simd) {
            if (vec.decode(o.aux())) |v| {
                if (vec.enabled(e, v)) {
                    return switch (v.k) {
                        .bin, .shlreg, .mla, .cmtst, .cmhu64, .bsl, .un, .cmz, .shift, .sra, .ins_shift,
                        .shll, .narrow, .shuf, .tbl, .across, .pair, .paird, .dot, .long, .immlog,
                        .smov, .insx, .aese, .aesd, .aesmc, .aesimc, .pmull,
                        .sha1h, .sha1c, .sha1p, .sha1m, .sha1su0, .sha1su1,
                        .sha256h, .sha256h2, .sha256su0, .sha256su1,
                        .sha512h, .sha512h2, .sha512su0, .sha512su1 => true,
                        else => false,
                    };
                }
            }
        }
        if (atomic.decode(o.aux())) |a| {
            return atomic.enabled(e, a) and (a.kind == .isb or a.kind == .clrex);
        }
        if (crc.decode(o.aux())) |x| {
            return crc.enabled(e, x);
        }
        return false;
    }

    fn liftLegacy(self: *LiftState, o: Op, k: usize) void {
        const is_call = mem.isGenericCall(self.e, o);
        const u = jit.usage(o);
        const fam = jit.family(o.h);
        const is_mem = fam == .mem or (fam == .none and !is_call and gen.decode(o.aux()) == null and atomic.decode(o.aux()) == null and jit.xzrLoadOp(o) != null);
        const is_mem_no_fault = is_mem and fam == .mem and !self.has_fp_seg and self.isMemNoFault(k);
        const is_pure = (!is_call and !is_mem and isPureNonExiting(self.e, o)) or is_mem_no_fault;

        var lazy_f: Val = no_val;
        if (is_pure) {
            // Pure non-exiting op (or guaranteed non-faulting coalesced/hoisted mem op):
            // only flush X registers this op actually reads; keep all other SSA values & lazy flags!
            var rmask: u64 = u.read;
            if (u.tpidr_read) rmask |= @as(u64, 1) << O.tpidr_slot;
            self.flushRegsMask(rmask);
        } else if (is_mem) {
            // Memory ops only need NZCV inside a cold TLB-miss handBack: carry lazy
            // flags on the legacy_op so the hot TLB-hit path never packs NZCV!
            self.flushRegs();
            if (self.flags_dirty) lazy_f = self.cur_flags;
        } else {
            self.flushRegs();
            if (self.flags_dirty) self.flushFlagsExact();
        }
        self.ir.op_rmask[k] = if (is_call) 0xffff_ffff else u.read;
        self.ir.op_wmask[k] = if (is_call) 0xffff_ffff else u.write;
        _ = self.ir.append(.{
            .op = .legacy_op,
            .ty = .void,
            .fl = .{
                .side_fx = true,
                .clobber_all = is_call,
                .w32 = is_pure,
                .signed = u.tpidr_write,
                .sub = u.flags_write,
            },
            .aux = @intCast(k),
            .b = lazy_f,
        });
        if (is_call) {
            self.invalidateAll();
            return;
        }
        // Selective invalidation: keep SSA values of UNMODIFIED X registers live across loads/stores!
        var wm = u.write;
        while (wm != 0) : (wm &= wm - 1) {
            const s: u8 = @intCast(@ctz(wm));
            self.reg_val[s] = no_val;
            self.reg_val32[s] = no_val;
            self.slot_zmask[s] = u64_all;
            self.dirty_x &= ~(@as(u64, 1) << @intCast(s));
        }
        if (u.tpidr_write) {
            self.reg_val[O.tpidr_slot] = no_val;
            self.reg_val32[O.tpidr_slot] = no_val;
            self.slot_zmask[O.tpidr_slot] = u64_all;
            self.dirty_x &= ~(@as(u64, 1) << O.tpidr_slot);
        }
        if (u.flags_write) {
            self.cur_flags = no_val;
            self.flags_dirty = false;
        }
        // Propagate exact post-load zero-extension masks (8/16/32-bit) and CRC32 W-results!
        switch (o.h) {
            .ldr8_i, .ldr8_w, .ldr8_r => if (o.a < 32) {
                if (o.d == 0) {
                    self.slot_zmask[o.a] = 0xff;
                } else if (o.g & 1 != 0) {
                    self.slot_zmask[o.a] = u32_mask;
                }
            },
            .ldr16_i, .ldr16_w, .ldr16_r => if (o.a < 32) {
                if (o.d == 0) {
                    self.slot_zmask[o.a] = 0xffff;
                } else if (o.g & 1 != 0) {
                    self.slot_zmask[o.a] = u32_mask;
                }
            },
            .ldr32_i, .ldr32_w, .ldr32_r => if (o.a < 32) {
                if (o.d == 0 or o.g & 1 != 0) self.slot_zmask[o.a] = u32_mask;
            },
            .ldp32, .ldp32_w => if (o.d == 0) {
                if (o.a < 32) self.slot_zmask[o.a] = u32_mask;
                if (o.c < 32) self.slot_zmask[o.c] = u32_mask;
            },
            else => {
                if (fam == .none and !is_call) {
                    if (gen.decode(o.aux())) |f| {
                        switch (f.kind) {
                            .to_x => if (f.d < 31) {
                                self.slot_zmask[f.d] = f.mask;
                            },
                            .mrs_fp, .fjcvtzs => if (f.d < 31) {
                                self.slot_zmask[f.d] = u32_mask;
                            },
                            .cvtz, .cvta, .cvtr => if (!f.q and !f.vr and f.d < 31) {
                                self.slot_zmask[f.d] = u32_mask;
                            },
                            else => {},
                        }
                    } else if (self.e.simd and vec.decode(o.aux()) != null) {
                        const v = vec.decode(o.aux()).?;
                        if (vec.enabled(self.e, v) and v.k == .smov and v.x == 0 and v.d < 31) {
                            self.slot_zmask[v.d] = u32_mask;
                        }
                    } else if (crc.decode(o.aux())) |x| if (crc.enabled(self.e, x)) {
                        var cw = u.write;
                        while (cw != 0) : (cw &= cw - 1) {
                            const s: u8 = @intCast(@ctz(cw));
                            if (s < 32) self.slot_zmask[s] = u32_mask;
                        }
                    };
                }
            },
        }
    }
};

// ---- Lowerer (Optimized Flat IrBuf -> Wasm Bytecode) ------------------------

const LowerState = struct {
    e: *Emit,
    ir: *IrBuf,
    b: *const Block,
    ops: []const Op,
    pcs: *const [66]u64,
    self_loop: bool,
    first_write_ir: u16,
    alu_flags_val: Val = no_val,
    packed_flags_val: Val = no_val,
    top_val: Val = no_val,
    rem_uses: [ir_mod.max_inst]u16 = undefined,
    free_i64: u16 = 0xffff,
    free_i32: u16 = 0xffff,
    failed: bool = false,

    fn init(e: *Emit, ir: *IrBuf, b: *const Block, ops: []const Op, pcs: *const [66]u64, self_loop: bool, first_write_ir: u16) LowerState {
        const cap64: u8 = cm.n_ir64;
        const cap32: u8 = cm.n_ir32;
        const n64: u5 = @intCast(if (e.x.lm.active) @min(cap64, e.x.lm.n_ir64) else cap64);
        const n32: u5 = @intCast(if (e.x.lm.active) @min(cap32, e.x.lm.n_ir32) else cap32);
        var s: LowerState = .{
            .e = e,
            .ir = ir,
            .b = b,
            .ops = ops,
            .pcs = pcs,
            .self_loop = self_loop,
            .first_write_ir = first_write_ir,
            .alu_flags_val = no_val,
            .packed_flags_val = no_val,
            .top_val = no_val,
            .free_i64 = @intCast((@as(u32, 1) << n64) - 1),
            .free_i32 = @intCast((@as(u32, 1) << n32) - 1),
        };
        for (0..ir.len) |i| {
            s.rem_uses[i] = ir.uses[i];
        }
        return s;
    }

    fn allocLocal(self: *LowerState, ty: ir_mod.Ty) u32 {
        switch (ty) {
            .i64 => {
                if (self.free_i64 == 0) {
                    self.failed = true;
                    return cm.l_ir64;
                }
                const bit: u4 = @intCast(@ctz(self.free_i64));
                self.free_i64 &= ~(@as(u16, 1) << bit);
                return cm.l_ir64 + bit;
            },
            .i32 => {
                if (self.free_i32 == 0) {
                    self.failed = true;
                    return cm.l_ir32;
                }
                const bit: u4 = @intCast(@ctz(self.free_i32));
                self.free_i32 &= ~(@as(u16, 1) << bit);
                return cm.l_ir32 + bit;
            },
            else => unreachable,
        }
    }

    fn releaseVal(self: *LowerState, v: Val) void {
        if (v == no_val) return;
        if (self.rem_uses[v] > 0) self.rem_uses[v] -= 1;
        if (self.rem_uses[v] != 0) return;
        const inst = self.ir.insts[v];
        if (inst.ty == .flags) {
            if (IrBuf.hasA(inst.op) and inst.a != no_val) {
                const oa = self.ir.insts[inst.a];
                if (oa.fl.tree and oa.op == .wrap32 and self.rem_uses[inst.a] == 1) {
                    self.releaseVal(oa.a);
                }
                self.releaseVal(inst.a);
            }
            if (IrBuf.hasB(inst.op) and inst.b != no_val) {
                const ob = self.ir.insts[inst.b];
                if (ob.fl.tree and ob.op == .wrap32 and self.rem_uses[inst.b] == 1) {
                    self.releaseVal(ob.a);
                }
                self.releaseVal(inst.b);
            }
            return;
        }
        const l = self.ir.loc[v];
        if (l == ir_mod.loc_none or l == ir_mod.loc_tree) return;
        if (l >= cm.l_ir64 and l < cm.l_ir64 + cm.n_ir64) {
            self.free_i64 |= @as(u16, 1) << @intCast(l - cm.l_ir64);
            self.ir.loc[v] = ir_mod.loc_none;
        } else if (l >= cm.l_ir32 and l < cm.l_ir32 + cm.n_ir32) {
            self.free_i32 |= @as(u16, 1) << @intCast(l - cm.l_ir32);
            self.ir.loc[v] = ir_mod.loc_none;
        }
    }

    /// Push value `v` onto the Wasm operand stack (either recursively emitting
    /// a treeified pure expression or reading its allocated local).
    fn pushVal(self: *LowerState, v: Val) void {
        if (v == self.top_val) {
            self.top_val = no_val;
            self.releaseVal(v);
            return;
        }
        const inst = self.ir.insts[v];
        if (inst.fl.tree) {
            self.emitExpr(v);
        } else {
            const l = self.ir.loc[v];
            std.debug.assert(l != ir_mod.loc_none and l != ir_mod.loc_tree);
            self.e.get(l);
        }
        self.releaseVal(v);
    }

    fn divSafe32(ir: *const IrBuf, bv: Val, signed: bool) bool {
        if (ir.constVal(bv)) |kv| {
            const k: u32 = @truncate(kv);
            return k != 0 and (!signed or k != 0xffff_ffff);
        }
        const bi = ir.insts[bv];
        if (bi.op == .add32) {
            if (ir.constVal(bi.b)) |kv| {
                const k: u32 = @truncate(kv);
                const max_x: u64 = ir.zmask[bi.a] & u32_mask;
                const lim: u64 = if (signed) 0x7fff_ffff else 0xffff_ffff;
                if (k > 0 and max_x + k <= lim) return true;
            }
        } else if (bi.op == .or32) {
            if (ir.constVal(bi.b)) |kv| {
                const k: u32 = @truncate(kv);
                if (k != 0 and (!signed or (ir.zmask[bv] & 0x8000_0000) == 0)) return true;
            }
        }
        return false;
    }

    fn divSafe64(ir: *const IrBuf, bv: Val, signed: bool) bool {
        if (ir.constVal(bv)) |k| {
            return k != 0 and (!signed or k != u64_all);
        }
        const bi = ir.insts[bv];
        if (bi.op == .add64) {
            if (ir.constVal(bi.b)) |k| {
                const max_x: u128 = ir.zmask[bi.a];
                const lim: u128 = if (signed) 0x7fff_ffff_ffff_ffff else u64_all;
                if (k > 0 and max_x + k <= lim) return true;
            }
        } else if (bi.op == .or64) {
            if (ir.constVal(bi.b)) |k| {
                if (k != 0 and (!signed or (ir.zmask[bv] >> 63) == 0)) return true;
            }
        }
        return false;
    }

    fn testCondFirstVal(ir: *const IrBuf, fv: Val, mask: u16) Val {
        if (mask == 0xffff or mask == 0) return no_val;
        const f = ir.insts[fv];
        if (f.op == .flags_ccmp) return testCondFirstVal(ir, f.b, mask);
        const cc = condOf(mask) orelse return no_val;
        if (f.op == .flags_exact) return no_val;
        if ((cc >> 1) == 3) return no_val; // VS/VC
        const kb = if (f.op != .flags_logic) ir.constVal(f.b) else null;
        if (f.fl.w32) {
            const b_zero = kb != null and @as(u32, @truncate(kb.?)) == 0;
            const a_inst = ir.insts[f.a];
            if (a_inst.fl.tree and a_inst.op == .wrap32 and ir.zmask[a_inst.a] <= u32_mask) {
                if (f.op == .flags_logic and (cc == 0 or cc == 1)) return a_inst.a;
                if (f.op == .flags_sub) {
                    const is_uns_eq = cc <= 3 or cc == 8 or cc == 9;
                    const is_signed = cc >= 10 and cc <= 13;
                    if (is_uns_eq or (is_signed and ir.zmask[a_inst.a] <= 0x7fff_ffff)) {
                        if (kb) |kv| {
                            const kv32: u32 = @truncate(kv);
                            if (is_uns_eq or kv32 <= 0x7fff_ffff) {
                                if (kv32 == 0 and (cc == 2 or cc == 3)) return no_val;
                                return a_inst.a;
                            }
                        } else {
                            const b_inst = ir.insts[f.b];
                            if (b_inst.fl.tree and b_inst.op == .wrap32) {
                                const b_lim: u64 = if (is_uns_eq) u32_mask else 0x7fff_ffff;
                                if (ir.zmask[b_inst.a] <= b_lim) return a_inst.a;
                            }
                        }
                    }
                }
            }
            return switch (f.op) {
                .flags_sub => if ((cc >> 1) == 1 and b_zero) no_val else f.a,
                .flags_add => if (((cc >> 1) == 1 or (cc >> 1) == 4) and b_zero) no_val else f.a,
                .flags_logic => if ((cc >> 1) == 1 or (cc >> 1) == 4) no_val else f.a,
                else => no_val,
            };
        }
        const b_zero = kb != null and kb.? == 0;
        return switch (f.op) {
            .flags_sub => if ((cc >> 1) == 1 and b_zero) no_val else f.a,
            .flags_add => if (((cc >> 1) == 1 or (cc >> 1) == 4) and b_zero) no_val else f.a,
            .flags_logic => if ((cc >> 1) == 1 or (cc >> 1) == 4) no_val else f.a,
            else => no_val,
        };
    }

    fn leftmostIs(ir: *const IrBuf, root: Val, target: Val, inv: bool) bool {
        var cur = root;
        var cur_inv = inv;
        while (cur != no_val) {
            if (cur == target) return true;
            const inst = ir.insts[cur];
            if (!inst.fl.tree) return false;
            switch (inst.op) {
                .test_cond => {
                    const m: u16 = if (cur_inv) ~inst.aux16 else inst.aux16;
                    cur = testCondFirstVal(ir, inst.a, m);
                    cur_inv = false;
                },
                .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32, .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64, .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64 => {
                    cur = inst.a;
                    cur_inv = false;
                },
                else => return false,
            }
        }
        return false;
    }

    fn isCommutativeBin(op: ir_mod.Op) bool {
        return switch (op) {
            .add32, .mul32, .and32, .or32, .xor32, .add64, .mul64, .and64, .or64, .xor64 => true,
            else => false,
        };
    }

    /// Try to align `target` as the leftmost pushed operand of `root` (or of a
    /// single-use treeified commutative/compare op on its left spine) so the
    /// preceding producer can emit `local.tee` instead of `local.set` + `local.get`!
    /// `root_is_stmt` is true iff `root` itself is the non-tree instruction being
    /// lowered next (so we inspect its operands even though `!root.fl.tree`);
    /// false when `root` is an operand value of a void statement (`set_x`/`side_exit`/etc.).
    fn alignLeftmostForTee(ir: *IrBuf, root: Val, target: Val, inv: bool, root_is_stmt: bool) bool {
        if (root == no_val) return false;
        if (root == target) return true;
        if (!root_is_stmt) {
            if (leftmostIs(ir, root, target, inv)) return true;
            if (!ir.insts[root].fl.tree) return false;
        }
        var cur = root;
        var is_root = true;
        while (cur != no_val) {
            if (cur == target) return true;
            const inst = &ir.insts[cur];
            if (!is_root and !inst.fl.tree) return false;
            const can_swap = if (is_root) (root_is_stmt or ir.uses[cur] == 1) else (inst.fl.tree and ir.uses[cur] == 1);
            if (can_swap) {
                if (isCommutativeBin(inst.op) and leftmostIs(ir, inst.b, target, false)) {
                    const tmp = inst.a;
                    inst.a = inst.b;
                    inst.b = tmp;
                    return true;
                }
                if ((inst.op == .cmp32 or inst.op == .cmp64) and leftmostIs(ir, inst.b, target, false)) {
                    const tmp = inst.a;
                    inst.a = inst.b;
                    inst.b = tmp;
                    inst.aux = @intFromEnum(@as(Cmp, @enumFromInt(inst.aux)).swap());
                    return true;
                }
            }
            switch (inst.op) {
                .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32,
                .add64, .sub64, .mul64, .mulhu64, .mulhs64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64,
                .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64, .rev1 => {
                    cur = inst.a;
                    is_root = false;
                },
                else => return false,
            }
        }
        return false;
    }

    /// Strict non-peeking version of `alignLeftmostForTee` for single-use
    /// stack-passing (never traverses `test_cond` or multi-peek ops).
    fn alignLeftmostNonPeek(ir: *IrBuf, root: Val, target: Val, root_is_stmt: bool) bool {
        if (root == no_val) return false;
        if (root == target) return true;
        if (!root_is_stmt) {
            if (leftmostIsNonPeek(ir, root, target)) return true;
            if (!ir.insts[root].fl.tree) return false;
        }
        var cur = root;
        var is_root = true;
        while (cur != no_val) {
            if (cur == target) return true;
            const inst = &ir.insts[cur];
            if (!is_root and !inst.fl.tree) return false;
            const can_swap = if (is_root) (root_is_stmt or ir.uses[cur] == 1) else (inst.fl.tree and ir.uses[cur] == 1);
            if (can_swap) {
                if (isCommutativeBin(inst.op) and leftmostIsNonPeek(ir, inst.b, target)) {
                    const tmp = inst.a;
                    inst.a = inst.b;
                    inst.b = tmp;
                    return true;
                }
                if ((inst.op == .cmp32 or inst.op == .cmp64) and leftmostIsNonPeek(ir, inst.b, target)) {
                    const tmp = inst.a;
                    inst.a = inst.b;
                    inst.b = tmp;
                    inst.aux = @intFromEnum(@as(Cmp, @enumFromInt(inst.aux)).swap());
                    return true;
                }
            }
            switch (inst.op) {
                .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32,
                .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64,
                .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64 => {
                    cur = inst.a;
                    is_root = false;
                },
                else => return false,
            }
        }
        return false;
    }

    fn canStackPassToNext(self: *LowerState, cur_i: usize) bool {
        const target: Val = @intCast(cur_i);
        const n: usize = self.ir.len;
        var j = cur_i + 1;
        while (j < n) : (j += 1) {
            const ni = self.ir.insts[j];
            if (ni.fl.dead or ni.op == .nop or ni.fl.tree) continue;
            if (ni.ty == .void) {
                if (ni.op == .set_x) {
                    if (ni.fl.sub) continue;
                    if (ni.a != no_val and !self.ir.insts[ni.a].fl.tree and self.ir.loc[ni.a] == cm.local(ni.aux)) continue;
                    return alignLeftmostNonPeek(self.ir, ni.a, target, false);
                }
                return switch (ni.op) {
                    .set_nzcv => alignLeftmostNonPeek(self.ir, ni.a, target, false),
                    .mem_store => self.memUsesAddrVal(ni.aux, ni.a) and alignLeftmostNonPeek(self.ir, ni.a, target, false),
                    .side_exit => blk: {
                        const always = if (self.ir.constVal(ni.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                        break :blk !always and alignLeftmostNonPeek(self.ir, ni.a, target, false);
                    },
                    .term_indirect => ni.b == no_val and
                        (self.e.x.dw_written & (self.e.x.d_only | self.e.x.s_only)) == 0 and
                        alignLeftmostNonPeek(self.ir, ni.a, target, false),
                    else => false,
                };
            }
            return switch (ni.op) {
                .mem_load => self.memUsesAddrVal(ni.aux, ni.a) and alignLeftmostNonPeek(self.ir, ni.a, target, false),
                .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32,
                .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64,
                .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64 => alignLeftmostNonPeek(self.ir, @intCast(j), target, true),
                else => false,
            };
        }
        return false;
    }

    fn canTeeToNext(self: *LowerState, cur_i: usize, loc_i: u32) bool {
        const target: Val = @intCast(cur_i);
        const n: usize = self.ir.len;
        var j = cur_i + 1;
        while (j < n) : (j += 1) {
            const ni = self.ir.insts[j];
            if (ni.fl.dead or ni.op == .nop or ni.fl.tree) continue;
            if (ni.ty == .void) {
                if (ni.op == .set_x) {
                    if (ni.fl.sub) continue;
                    // Coalesced `set_x` emits 0 Wasm bytes: skip past it to the real next consumer!
                    if (ni.a == target and loc_i == cm.local(ni.aux)) continue;
                    if (ni.a != no_val and !self.ir.insts[ni.a].fl.tree and self.ir.loc[ni.a] == cm.local(ni.aux)) continue;
                    return alignLeftmostForTee(self.ir, ni.a, target, false, false);
                }
                return switch (ni.op) {
                    .set_nzcv => alignLeftmostForTee(self.ir, ni.a, target, false, false),
                    .mem_store => self.memUsesAddrVal(ni.aux, ni.a) and alignLeftmostForTee(self.ir, ni.a, target, false, false),
                    .side_exit => blk: {
                        const always = if (self.ir.constVal(ni.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                        break :blk !always and alignLeftmostForTee(self.ir, ni.a, target, false, false);
                    },
                    .term_indirect => ni.b == no_val and
                        (self.e.x.dw_written & (self.e.x.d_only | self.e.x.s_only)) == 0 and
                        alignLeftmostForTee(self.ir, ni.a, target, false, false),
                    .term_cond => blk: {
                        if (ni.fl.sub) break :blk alignLeftmostForTee(self.ir, ni.a, target, false, false);
                        const rg = self.e.rg orelse break :blk false;
                        const target_pc = self.ir.immOf(ni);
                        const t_taken = rg.memberAt(target_pc);
                        const t_fall = rg.memberAt(self.b.end_pc);
                        if (t_taken == null and t_fall == null) break :blk false;
                        const inv = if (t_taken != null and t_fall != null) inv_blk: {
                            const pos_cur: usize = if (self.e.v2) rg.pos[rg.cur] else rg.cur;
                            const pos_tk: usize = if (self.e.v2) rg.pos[t_taken.?] else t_taken.?;
                            const same_cl_tk = !self.e.v2 or rg.cl[t_taken.?] == rg.cl[rg.cur];
                            break :inv_blk same_cl_tk and pos_tk == pos_cur + 1;
                        } else (t_taken == null and t_fall != null);
                        break :blk alignLeftmostForTee(self.ir, ni.a, target, inv, false);
                    },
                    else => false,
                };
            }
            return switch (ni.op) {
                .mem_load => self.memUsesAddrVal(ni.aux, ni.a) and alignLeftmostForTee(self.ir, ni.a, target, false, false),
                .test_cond => leftmostIs(self.ir, testCondFirstVal(self.ir, ni.a, ni.aux16), target, false),
                .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32,
                .add64, .sub64, .mul64, .mulhu64, .mulhs64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64,
                .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64, .rev1 => alignLeftmostForTee(self.ir, @intCast(j), target, false, true),
                .udiv32 => leftmostIs(self.ir, if (divSafe32(self.ir, ni.b, false)) ni.a else ni.b, target, false),
                .sdiv32 => leftmostIs(self.ir, if (divSafe32(self.ir, ni.b, true)) ni.a else ni.b, target, false),
                .udiv64 => leftmostIs(self.ir, if (divSafe64(self.ir, ni.b, false)) ni.a else ni.b, target, false),
                .sdiv64 => leftmostIs(self.ir, if (divSafe64(self.ir, ni.b, true)) ni.a else ni.b, target, false),
                else => false,
            };
        }
        return false;
    }

    /// Push value `v` WITHOUT decrementing `rem_uses` (used when lazy flags
    /// or `div`/`rev1` read the same operand more than once in one lowering).
    fn peekVal(self: *LowerState, v: Val) void {
        if (v == self.top_val) {
            self.top_val = no_val;
            return;
        }
        const inst = self.ir.insts[v];
        if (inst.fl.tree) {
            self.emitExprNoRelease(v);
        } else {
            const l = self.ir.loc[v];
            std.debug.assert(l != ir_mod.loc_none and l != ir_mod.loc_tree);
            self.e.get(l);
        }
    }

    fn emitExprNoRelease(self: *LowerState, v: Val) void {
        const inst = self.ir.insts[v];
        switch (inst.op) {
            .k32 => self.e.k32(IrBuf.k32Val(inst)),
            .k64 => self.e.k64(self.ir.immOf(inst)),
            .get_x => cm.get(self.e, inst.aux),
            .get_nzcv => self.e.get(cm.l_nzcv),
            .wrap32 => {
                self.peekVal(inst.a);
                self.e.op(W.i32_wrap);
            },
            else => {
                // Only constants & get_x are treeified into multi-read consumers.
                self.emitExpr(v);
            },
        }
    }

    fn lowerAll(self: *LowerState) bool {
        // Ensure `alu.Ext` starts clean (exact in l_nzcv).
        alu.exactNow(self.e);
        self.alu_flags_val = no_val;
        self.packed_flags_val = no_val;
        const n: usize = self.ir.len;
        for (0..n) |i| {
            if (i >= self.first_write_ir) self.e.x.alu.loop_lazy_active = false;
            const inst = self.ir.insts[i];
            if (inst.fl.dead or inst.op == .nop) continue;
            if (inst.fl.tree) {
                self.ir.loc[i] = ir_mod.loc_tree;
                continue;
            }
            if (inst.op != .legacy_op) {
                vec.flush(self.e);
                jit.reloadIfStale(self.e);
            }
            if (inst.ty == .void) {
                if (inst.op == .set_x and inst.fl.sub) continue;
                const noop_set = inst.op == .set_x and !self.ir.insts[inst.a].fl.tree and self.ir.loc[inst.a] == cm.local(inst.aux);
                self.emitStmt(@intCast(i));
                if (!noop_set) std.debug.assert(self.top_val == no_val);
            } else {
                self.emitExpr(@intCast(i));
                std.debug.assert(self.top_val == no_val);
                if (self.ir.uses[i] == 0) {
                    self.e.op(W.drop);
                } else if (self.ir.uses[i] == 1 and self.ir.loc[i] == ir_mod.loc_none and self.canStackPassToNext(i)) {
                    self.top_val = @intCast(i);
                } else {
                    const l: u32 = if (self.ir.loc[i] != ir_mod.loc_none)
                        self.ir.loc[i]
                    else blk: {
                        const nl = self.allocLocal(inst.ty);
                        if (self.failed) return false;
                        self.ir.loc[i] = @intCast(nl);
                        break :blk nl;
                    };
                    if (self.canTeeToNext(i, l)) {
                        self.e.tee(l);
                        self.top_val = @intCast(i);
                    } else {
                        self.e.set(l);
                    }
                }
            }
            if (self.failed or !self.e.ok) return false;
        }
        std.debug.assert(self.top_val == no_val);
        alu.exactNow(self.e);
        self.alu_flags_val = no_val;
        return !self.failed;
    }

    const no_cache_slot: u3 = 7;

    inline fn lCache(e: *const Emit, slot: u32) u32 {
        return (if (e.hasPtrs()) cm.l_mem32 else cm.l_mem) + 1 + slot;
    }
    inline fn lHoist(e: *const Emit, slot: u32) u32 {
        return (if (e.hasPtrs()) cm.l_hoist32 else cm.l_hoist) + slot;
    }
    inline fn lIvAdd(e: *const Emit, slot: u32) u32 {
        return (if (e.hasPtrs()) cm.l_iv32 else cm.l_iv) + slot;
    }
    inline fn hostOf(e: *Emit, base: u32) void {
        e.get(base);
        if (!e.hasPtrs()) e.addr();
    }
    inline fn guestMem(e: *Emit, opc: u8, alignment: u8, off: u64) void {
        if (e.hw_mmu) e.mem1(opc, alignment, off) else e.mem(opc, alignment, off);
    }
    fn vaImmToLocal(e: *Emit, b: u8, off: u64) void {
        if (b == O.zr) {
            e.k64(off);
        } else {
            cm.get(e, b);
            if (off != 0) {
                e.k64(off);
                e.op(W.i64_add);
            }
        }
        e.set(cm.l_va);
    }

    fn memIsReg(h: O.H) bool {
        return switch (h) {
            .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r, .str8_r, .str16_r, .str32_r, .str64_r => true,
            else => false,
        };
    }

    fn memIsWb(h: O.H) bool {
        return switch (h) {
            .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w, .str8_w, .str16_w, .str32_w, .str64_w => true,
            else => false,
        };
    }

    fn memSize(h: O.H) u64 {
        return switch (h) {
            .ldr8_i, .ldr8_r, .ldr8_w, .str8_i, .str8_r, .str8_w => 1,
            .ldr16_i, .ldr16_r, .ldr16_w, .str16_i, .str16_r, .str16_w => 2,
            .ldr32_i, .ldr32_r, .ldr32_w, .str32_i, .str32_r, .str32_w => 4,
            else => 8,
        };
    }

    /// Release all non-tree leaves referenced by a treeified (or non-tree) value
    /// without emitting any Wasm instructions (used when a coalesced/hoisted
    /// memory plan reuses a cached base local instead of recomputing `va`).
    fn releaseTree(self: *LowerState, v: Val) void {
        if (v == no_val) return;
        const inst = self.ir.insts[v];
        if (inst.fl.tree) {
            if (inst.op == .test_cond or inst.op == .pack_nzcv) {
                self.releaseVal(inst.a);
            } else {
                if (IrBuf.hasA(inst.op) and inst.a != no_val) self.releaseTree(inst.a);
                if (IrBuf.hasB(inst.op) and inst.b != no_val) self.releaseTree(inst.b);
                if (IrBuf.hasC(inst.op) and inst.c != no_val) self.releaseTree(inst.c);
            }
        }
        self.releaseVal(v);
    }

    /// Exact 1:1 predicate with `emitMemAddr`: true iff `emitMemAddr` will push
    /// `va` (`inst.a`) as its VERY FIRST Wasm instruction.
    fn memUsesAddrVal(self: *const LowerState, k: usize, va: Val) bool {
        if (va == no_val) return false;
        const e = self.e;
        const o = self.ops[k];
        const size = memSize(o.h);
        const is_reg = memIsReg(o.h);
        const wb = memIsWb(o.h);
        const p = if (k < e.x.mem.plan.len) e.x.mem.plan[k] else std.mem.zeroes(@TypeOf(e.x.mem.plan[0]));
        return switch (p.mode) {
            .normal => blk: {
                if (p.is_const) break :blk false;
                if (self.ir.constVal(va)) |cva| {
                    if (e.hw_mmu or (cva & 4095) + size <= 4096) break :blk false;
                }
                break :blk true;
            },
            .iv_use => true,
            .head => blk: {
                if (is_reg and !p.use_imm) break :blk true;
                if (p.is_const) break :blk false;
                const lo = e.x.mem.head_lo[p.cluster];
                break :blk !p.use_imm and !wb and o.b != O.zr and @as(u64, @bitCast(lo)) == o.imm;
            },
            .use => p.slot == LowerState.no_cache_slot and !p.is_const,
            .hoist_use => p.slot == LowerState.no_cache_slot,
            .rg_hoist_use, .rg_hoist_head => false,
        };
    }

    fn emitMemFlags(self: *LowerState, inst_v: Val, lazy_f: Val, k: usize) void {
        if (lazy_f == no_val) return;
        const e = self.e;
        const no_check = k < e.x.mem.plan.len and switch (e.x.mem.plan[k].mode) {
            .use, .hoist_use, .rg_hoist_use, .iv_use => true,
            else => false,
        };
        if (!no_check) {
            if (self.packed_flags_val == lazy_f) {
                alu.exactNow(e);
            } else if (self.flagsAlwaysExitPacked(inst_v, lazy_f)) {
                self.syncFlagsForExit(lazy_f);
                self.packed_flags_val = lazy_f;
            } else if (self.alu_flags_val != lazy_f) {
                if (self.loadLazyIntoAlu(lazy_f, false)) {
                    self.alu_flags_val = lazy_f;
                } else {
                    self.syncFlagsForExit(lazy_f);
                    self.packed_flags_val = lazy_f;
                }
            }
        }
    }

    /// Emit the address calculation + TLB/hw_mmu check (reusing `e.x.mem.plan`),
    /// leaving the guest memory operand on stack and returning the static byte offset.
    fn emitMemAddr(self: *LowerState, inst_v: Val, k: usize, va: Val, lazy_f: Val, is_write: bool) u64 {
        const e = self.e;
        const o = self.ops[k];
        const pc = self.pcs[k];
        const size = memSize(o.h);
        const is_reg = memIsReg(o.h);
        const wb = memIsWb(o.h);
        const tlb_off: u64 = if (is_write) jc.tlb_w_off else jc.tlb_r_off;
        const p = if (k < e.x.mem.plan.len) e.x.mem.plan[k] else std.mem.zeroes(@TypeOf(e.x.mem.plan[0]));
        switch (p.mode) {
            .normal => {
                if (p.is_const) {
                    self.releaseTree(va);
                    self.emitMemFlags(inst_v, lazy_f, k);
                    const cva: u64 = @bitCast(e.x.mem.head_lo[p.cluster]);
                    if (e.hw_mmu)
                        e.hwPermCheckConst(k, pc, is_write, cva, size)
                    else
                        e.tlbCheckConst(k, pc, tlb_off, cva, size);
                    return 0;
                }
                if (self.ir.constVal(va)) |cva| {
                    if (e.hw_mmu or (cva & 4095) + size <= 4096) {
                        self.releaseTree(va);
                        self.emitMemFlags(inst_v, lazy_f, k);
                        if (e.hw_mmu)
                            e.hwPermCheckConst(k, pc, is_write, cva, size)
                        else
                            e.tlbCheckConst(k, pc, tlb_off, cva, size);
                        return 0;
                    }
                }
                self.pushVal(va);
                e.set(cm.l_va);
                self.emitMemFlags(inst_v, lazy_f, k);
                if (e.hw_mmu)
                    e.hwPermCheck(k, pc, is_write, size, size)
                else
                    e.tlbCheck(k, pc, tlb_off, size);
                return 0;
            },
            .iv_use => {
                self.pushVal(va);
                if (e.hw_mmu) {
                    e.op(W.i32_wrap);
                    return 0;
                }
                e.addr();
                e.get(lIvAdd(e, p.slot));
                if (!e.hasPtrs()) e.addr();
                e.op(if (e.mem32) W.i32_add else W.i64_add);
                return 0;
            },
            .head => {
                const lo = e.x.mem.head_lo[p.cluster];
                const span = e.x.mem.head_span[p.cluster];
                const chk_off: u64 = if (p.is_write) jc.tlb_w_off else jc.tlb_r_off;
                const cur_m: usize = if (e.rg) |rg| rg.cur else 0;
                const is_narrow = ((e.x.mem.narrow >> @intCast(cur_m)) & 1 != 0) or @as(u64, span) + 1 == size;
                if (is_reg and !p.use_imm) {
                    self.pushVal(va);
                    e.set(cm.l_va);
                    self.emitMemFlags(inst_v, lazy_f, k);
                    if (e.hw_mmu) {
                        if (is_narrow)
                            e.hwPermCheck(k, pc, p.is_write, size, @as(u64, span) + 1)
                        else
                            e.hwPermCheckSpan(k, pc, p.is_write, @as(u64, span) + 1);
                    } else if (is_narrow) {
                        e.tlbCheck(k, pc, chk_off, @as(u64, span) + 1);
                    } else {
                        e.tlbCheckSpan(k, pc, chk_off, @as(u64, span) + 1);
                    }
                } else if (p.is_const) {
                    self.releaseTree(va);
                    self.emitMemFlags(inst_v, lazy_f, k);
                    if (e.hw_mmu)
                        e.hwPermCheckConst(k, pc, p.is_write, @bitCast(lo), @as(u64, span) + 1)
                    else
                        e.tlbCheckConst(k, pc, chk_off, @bitCast(lo), @as(u64, span) + 1);
                } else {
                    if (!p.use_imm and !wb and o.b != O.zr and @as(u64, @bitCast(lo)) == o.imm) {
                        self.pushVal(va);
                        e.set(cm.l_va);
                    } else {
                        self.releaseTree(va);
                        vaImmToLocal(e, o.b, @bitCast(lo));
                    }
                    self.emitMemFlags(inst_v, lazy_f, k);
                    if (e.hw_mmu) {
                        if (is_narrow)
                            e.hwPermCheck(k, pc, p.is_write, size, @as(u64, span) + 1)
                        else
                            e.hwPermCheckSpan(k, pc, p.is_write, @as(u64, span) + 1);
                    } else if (is_narrow) {
                        e.tlbCheck(k, pc, chk_off, @as(u64, span) + 1);
                    } else {
                        e.tlbCheckSpan(k, pc, chk_off, @as(u64, span) + 1);
                    }
                }
                if (p.slot == no_cache_slot) return p.delta;
                const l_base = lCache(e, p.slot);
                if (e.hasPtrs()) {
                    e.tee(l_base);
                } else {
                    if (e.mem32) e.op(W.i64_ext_u);
                    e.tee(l_base);
                    e.addr();
                }
                return p.delta;
            },
            .use => {
                if (p.slot == no_cache_slot) {
                    if (p.is_const) {
                        self.releaseTree(va);
                        const cva: u64 = @as(u64, @bitCast(e.x.mem.head_lo[p.cluster])) +% p.delta;
                        e.k32(@bitCast(@as(u32, @truncate(cva))));
                    } else {
                        self.pushVal(va);
                        e.op(W.i32_wrap);
                    }
                    return 0;
                }
                self.releaseTree(va);
                hostOf(e, lCache(e, p.slot));
                return p.delta;
            },
            .hoist_use => {
                if (p.slot == no_cache_slot) {
                    self.pushVal(va);
                    e.op(W.i32_wrap);
                    return 0;
                }
                self.releaseTree(va);
                hostOf(e, lHoist(e, p.slot));
                return p.delta;
            },
            .rg_hoist_use => {
                self.releaseTree(va);
                hostOf(e, lHoist(e, p.slot));
                return p.delta;
            },
            .rg_hoist_head => {
                self.releaseTree(va);
                self.emitMemFlags(inst_v, lazy_f, k);
                const h = e.x.mem.rg_hoist[p.slot];
                const l_base = lHoist(e, p.slot);
                const bit: u64 = @as(u64, 1) << @intCast(32 + @as(u32, p.slot));
                const l_g: u32 = cm.l_region + 3;
                e.get(l_g);
                e.k64(bit);
                e.op(W.i64_and);
                e.op(W.i64_eqz);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                const chk_off: u64 = if (h.is_write) jc.tlb_w_off else jc.tlb_r_off;
                if (e.hw_mmu) {
                    if (h.is_const) {
                        e.hwPermCheckConst(k, pc, h.is_write, @bitCast(h.min_off), 1);
                    } else {
                        vaImmToLocal(e, h.reg, @bitCast(h.min_off));
                        e.hwPermCheckSpan(k, pc, h.is_write, @as(u64, h.span) + 1);
                    }
                } else if (h.is_const) {
                    e.tlbCheckConst(k, pc, chk_off, @bitCast(h.min_off), 1);
                } else {
                    vaImmToLocal(e, h.reg, @bitCast(h.min_off));
                    e.tlbCheckSpan(k, pc, chk_off, @as(u64, h.span) + 1);
                }
                if (!e.hasPtrs() and e.mem32) e.op(W.i64_ext_u);
                e.set(l_base);
                e.get(l_g);
                e.k64(bit);
                e.op(W.i64_or);
                e.set(l_g);
                e.close();
                hostOf(e, l_base);
                return p.delta;
            },
        }
    }

    fn emitMemLoad(self: *LowerState, v: Val) void {
        const inst = self.ir.insts[v];
        const e = self.e;
        const off = self.emitMemAddr(v, inst.aux, inst.a, inst.b, false);
        const sz = inst.aux16 & ir_mod.mem_sz_mask;
        const is_signed = (inst.aux16 & ir_mod.mem_signed) != 0;
        const is_w32m = (inst.aux16 & ir_mod.mem_w32_mask) != 0;
        if (inst.fl.w32) {
            const opc: u8 = switch (sz) {
                0 => if (is_signed) 0x2c else 0x2d, // i32.load8_s / i32.load8_u
                1 => if (is_signed) 0x2e else 0x2f, // i32.load16_s / i32.load16_u
                else => 0x28, // i32.load
            };
            guestMem(e, opc, 0, off);
        } else if (is_signed and is_w32m) {
            // LDRSB W / LDRSH W: i32.load{8,16}_s + i64.extend_i32_u (5 B shorter than i64.load_s + mask!)
            if (sz == 0) {
                guestMem(e, 0x2c, 0, off); // i32.load8_s
                e.op(W.i64_ext_u);
            } else if (sz == 1) {
                guestMem(e, 0x2e, 0, off); // i32.load16_s
                e.op(W.i64_ext_u);
            } else {
                guestMem(e, 0x35, 0, off); // i64.load32_u
            }
        } else {
            const opc: u8 = switch (sz) {
                0 => if (is_signed) 0x30 else 0x31, // i64.load8_s / i64.load8_u
                1 => if (is_signed) 0x32 else 0x33, // i64.load16_s / i64.load16_u
                2 => if (is_signed) 0x34 else 0x35, // i64.load32_s / i64.load32_u
                else => W.i64_load,
            };
            guestMem(e, opc, 0, off);
        }
        self.releaseVal(inst.b);
    }

    fn emitMemStore(self: *LowerState, v: Val) void {
        const inst = self.ir.insts[v];
        const e = self.e;
        const off = self.emitMemAddr(v, inst.aux, inst.a, inst.c, true);
        const sz = inst.aux16 & ir_mod.mem_sz_mask;
        if (!inst.fl.w32 and sz <= 2) {
            if (self.ir.constVal(inst.b)) |kv| {
                // Emit compact `i32.const` + `i32.store{8,16,32}` without mutating shared `k64`!
                e.k32(@bitCast(@as(u32, @truncate(kv))));
                const opc32: u8 = switch (sz) {
                    0 => 0x3a, // i32.store8
                    1 => 0x3b, // i32.store16
                    else => 0x36, // i32.store
                };
                guestMem(e, opc32, 0, off);
                self.releaseVal(inst.b);
                self.releaseVal(inst.c);
                return;
            }
        }
        self.pushVal(inst.b);
        const opc: u8 = if (inst.fl.w32) switch (sz) {
            0 => 0x3a, // i32.store8
            1 => 0x3b, // i32.store16
            else => 0x36, // i32.store
        } else switch (sz) {
            0 => 0x3c, // i64.store8
            1 => 0x3d, // i64.store16
            2 => 0x3e, // i64.store32
            else => W.i64_store,
        };
        guestMem(e, opc, 0, off);
        self.releaseVal(inst.c);
    }

    fn emitStmt(self: *LowerState, v: Val) void {
        const inst = self.ir.insts[v];
        const e = self.e;
        switch (inst.op) {
            .set_x => {
                if (!self.ir.insts[inst.a].fl.tree and self.ir.loc[inst.a] == cm.local(inst.aux)) {
                    self.releaseVal(inst.a);
                    return;
                }
                self.pushVal(inst.a);
                cm.set(e, inst.aux);
            },
            .set_nzcv => {
                self.pushVal(inst.a);
                e.set(cm.l_nzcv);
                alu.exactNow(e);
                self.alu_flags_val = no_val;
                self.packed_flags_val = no_val;
            },
            .mem_store => self.emitMemStore(v),
            .legacy_op => {
                const k: usize = inst.aux;
                if (inst.b != no_val) {
                    // Memory op with dirty lazy flags: skip TLB-check-free planned accesses.
                    // If these flags reach an unconditional exit sync anyway, pack ONCE
                    // into `l_nzcv` now (eliminates `loadLazyIntoAlu` on the hot path AND
                    // eliminates duplicated cold `alu.materialise` across every TLB-miss arm!).
                    const o = self.ops[k];
                    const no_check = jit.family(o.h) == .mem and k < e.x.mem.plan.len and switch (e.x.mem.plan[k].mode) {
                        .use, .hoist_use, .rg_hoist_use, .iv_use => true,
                        else => false,
                    };
                    if (!no_check) {
                        if (self.packed_flags_val == inst.b) {
                            alu.exactNow(e);
                        } else if (self.flagsAlwaysExitPacked(v, inst.b)) {
                            self.syncFlagsForExit(inst.b);
                            self.packed_flags_val = inst.b;
                        } else if (self.alu_flags_val != inst.b) {
                            if (self.loadLazyIntoAlu(inst.b, false)) {
                                self.alu_flags_val = inst.b;
                            } else {
                                self.syncFlagsForExit(inst.b);
                                self.packed_flags_val = inst.b;
                            }
                        }
                    }
                    jit.emitOp(e, o, k, self.pcs[k], self.b, self.self_loop);
                    self.releaseVal(inst.b);
                } else if (inst.fl.w32) {
                    // Pure non-exiting op (does not read/write flags or call handBack).
                    jit.emitOp(e, self.ops[k], k, self.pcs[k], self.b, self.self_loop);
                } else {
                    alu.exactNow(e);
                    self.alu_flags_val = no_val;
                    self.packed_flags_val = no_val;
                    jit.emitOp(e, self.ops[k], k, self.pcs[k], self.b, self.self_loop);
                    // Legacy ops (like `adc` or `fcmp`) may leave lazy state in `alu.Ext`;
                    // sync it to exact `l_nzcv` only if `alu.Ext` became unsynced.
                    if (!e.x.alu.synced) alu.sync(e);
                    alu.exactNow(e);
                    self.alu_flags_val = no_val;
                }
            },
            .side_exit => {
                const k: usize = inst.aux;
                const target = self.ir.immOf(inst);
                const always = if (self.ir.constVal(inst.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                if (!always) {
                    self.pushCond(inst.a);
                    if (inst.b != no_val and self.packed_flags_val != inst.b and self.flagsAlwaysExitPacked(v, inst.b)) {
                        self.syncFlagsForExit(inst.b);
                        self.packed_flags_val = inst.b;
                    }
                    e.open(W.@"if", W.void_t);
                } else {
                    self.releaseVal(inst.a);
                }
                // Emit any deferred cold-only register flushes (`set_x` with `fl.sub = true`)
                // inside the cold side-exit arm so the hot fall-through stays copy-free!
                var first_sub: usize = v;
                while (first_sub > 0) {
                    const prev = self.ir.insts[first_sub - 1];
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
                for (first_sub..v) |j| {
                    const si = self.ir.insts[j];
                    if (si.fl.dead or si.op == .nop) continue;
                    std.debug.assert(si.op == .set_x and si.fl.sub);
                    if (!self.ir.insts[si.a].fl.tree and self.ir.loc[si.a] == cm.local(si.aux)) {
                        self.releaseVal(si.a);
                        continue;
                    }
                    self.pushVal(si.a);
                    cm.set(e, si.aux);
                }
                if (e.rg) |rg| {
                    if (rg.memberAt(target)) |t| {
                        self.syncFlagsForTarget(inst.b, t);
                    } else {
                        self.syncFlagsForExit(inst.b);
                    }
                    e.regionSide(rg, target, k, self.b);
                } else {
                    self.syncFlagsForExit(inst.b);
                    e.exit(target, jc.code_side + k);
                    e.brExit();
                }
                if (!always) e.close();
                alu.exactNow(e);
                self.releaseVal(inst.b);
            },
            .term_goto => {
                const target = self.ir.immOf(inst);
                if (inst.fl.sub) { // self_loop
                    self.emitBackEdge(inst.b);
                } else if (e.rg) |rg| {
                    if (rg.memberAt(target)) |t| {
                        self.syncFlagsForTarget(inst.b, t);
                        e.toMember(rg, t);
                    } else {
                        self.syncFlagsForExit(inst.b);
                        e.exit(target, jc.code_done);
                    }
                } else {
                    self.syncFlagsForExit(inst.b);
                    e.exit(target, jc.code_done);
                }
                alu.exactNow(e);
                self.releaseVal(inst.b);
            },
            .term_cond => {
                const target = self.ir.immOf(inst);
                if (inst.fl.sub) { // self_loop
                    self.pushCond(inst.a);
                    if (inst.b != no_val and self.packed_flags_val != inst.b and !e.x.alu.head_dead and !e.x.alu.loop_lazy and !self.isSingleDeadTarget(self.b.end_pc)) {
                        self.syncFlagsForExit(inst.b);
                        self.packed_flags_val = inst.b;
                    }
                    e.open(W.@"if", W.void_t);
                    self.emitBackEdge(inst.b);
                    e.close();
                    if (e.rg) |rg| {
                        if (rg.memberAt(self.b.end_pc)) |t| {
                            self.syncFlagsForTarget(inst.b, t);
                            e.toMember(rg, t);
                        } else {
                            self.syncFlagsForExit(inst.b);
                            e.exit(self.b.end_pc, jc.code_done);
                        }
                    } else {
                        self.syncFlagsForExit(inst.b);
                        e.exit(self.b.end_pc, jc.code_done);
                    }
                } else if (e.rg) |rg| {
                    const t_taken = rg.memberAt(target);
                    const t_fall = rg.memberAt(self.b.end_pc);
                    if (t_taken == null and t_fall == null) {
                        jit.syncDw(e);
                        self.syncFlagsForExit(inst.b);
                        e.k64(target);
                        e.k64(self.b.end_pc);
                        self.pushCond(inst.a);
                        e.op(W.select);
                        e.set(cm.l_npc);
                        e.k64(jc.code_done);
                        e.set(cm.l_code);
                    } else if (t_taken != null and t_fall != null) {
                        const pos_cur: usize = if (e.v2) rg.pos[rg.cur] else rg.cur;
                        const pos_tk: usize = if (e.v2) rg.pos[t_taken.?] else t_taken.?;
                        const same_cl_tk = !e.v2 or rg.cl[t_taken.?] == rg.cl[rg.cur];
                        const pack_once = inst.b != no_val and self.packed_flags_val != inst.b and !self.isSingleDeadTarget(target) and !self.isSingleDeadTarget(self.b.end_pc);
                        if (same_cl_tk and pos_tk == pos_cur + 1) {
                            self.pushCondInverted(inst.a);
                            if (pack_once) {
                                self.syncFlagsForExit(inst.b);
                                self.packed_flags_val = inst.b;
                            }
                            e.open(W.@"if", W.void_t);
                            self.syncFlagsForTarget(inst.b, t_fall.?);
                            e.toMember(rg, t_fall.?);
                            e.close();
                            self.syncFlagsForTarget(inst.b, t_taken.?);
                            e.toMember(rg, t_taken.?);
                        } else {
                            self.pushCond(inst.a);
                            if (pack_once) {
                                self.syncFlagsForExit(inst.b);
                                self.packed_flags_val = inst.b;
                            }
                            e.open(W.@"if", W.void_t);
                            self.syncFlagsForTarget(inst.b, t_taken.?);
                            e.toMember(rg, t_taken.?);
                            e.close();
                            self.syncFlagsForTarget(inst.b, t_fall.?);
                            e.toMember(rg, t_fall.?);
                        }
                    } else if (t_taken) |t| {
                        self.pushCond(inst.a);
                        if (inst.b != no_val and self.packed_flags_val != inst.b and !self.isSingleDeadTarget(target)) {
                            self.syncFlagsForExit(inst.b);
                            self.packed_flags_val = inst.b;
                        }
                        e.open(W.@"if", W.void_t);
                        self.syncFlagsForTarget(inst.b, t);
                        e.toMember(rg, t);
                        e.close();
                        self.syncFlagsForExit(inst.b);
                        e.exit(self.b.end_pc, jc.code_done);
                    } else {
                        self.pushCondInverted(inst.a);
                        if (inst.b != no_val and self.packed_flags_val != inst.b and !self.isSingleDeadTarget(self.b.end_pc)) {
                            self.syncFlagsForExit(inst.b);
                            self.packed_flags_val = inst.b;
                        }
                        e.open(W.@"if", W.void_t);
                        self.syncFlagsForTarget(inst.b, t_fall.?);
                        e.toMember(rg, t_fall.?);
                        e.close();
                        self.syncFlagsForExit(inst.b);
                        e.exit(target, jc.code_done);
                    }
                } else {
                    jit.syncDw(e);
                    self.syncFlagsForExit(inst.b);
                    e.k64(target);
                    e.k64(self.b.end_pc);
                    self.pushCond(inst.a);
                    e.op(W.select);
                    e.set(cm.l_npc);
                    e.k64(jc.code_done);
                    e.set(cm.l_code);
                }
                alu.exactNow(e);
                self.releaseVal(inst.b);
            },
            .term_indirect => {
                jit.syncDw(e);
                self.syncFlagsForExit(inst.b);
                self.pushVal(inst.a);
                // c.untag: target & ((target << 8) >>s 8)
                e.tee(cm.l_npc);
                e.k64(8);
                e.op(W.i64_shl);
                e.k64(8);
                e.op(W.i64_shr_s);
                e.get(cm.l_npc);
                e.op(W.i64_and);
                e.set(cm.l_npc);
                e.k64(jc.code_done);
                e.set(cm.l_code);
                alu.exactNow(e);
                self.releaseVal(inst.b);
            },
            else => unreachable,
        }
    }

    /// Push condition `v` for Wasm `if` / `select` (only tests `i32 != 0`, so
    /// 32-bit `NE`/`HI(0)` `test_cond` and `cmp32(.ne, x, 0)` drop redundant `i32.const 0; i32.ne`!).
    fn pushCond(self: *LowerState, v: Val) void {
        if (v != self.top_val) {
            const inst = self.ir.insts[v];
            if (inst.fl.tree) {
                if (inst.op == .test_cond) {
                    self.emitTestCond(inst.a, inst.aux16, true);
                    self.releaseVal(inst.a);
                    self.releaseVal(v);
                    return;
                }
                if (inst.op == .cmp32 and inst.aux == @intFromEnum(Cmp.ne)) {
                    if (self.ir.constVal(inst.b)) |kb| if (@as(u32, @truncate(kb)) == 0) {
                        self.pushVal(inst.a);
                        self.releaseVal(inst.b);
                        self.releaseVal(v);
                        return;
                    };
                }
            }
        }
        self.pushVal(v);
    }

    /// Push the logical negation of boolean/i32 condition `v` for Wasm `if`
    /// (zero-cost inversion of treeified comparisons, `test_cond`, and `eqz32`).
    fn pushCondInverted(self: *LowerState, v: Val) void {
        const e = self.e;
        if (v != self.top_val) {
            const inst = self.ir.insts[v];
            if (inst.fl.tree) {
                switch (inst.op) {
                    .eqz32 => {
                        // if (eqz32(x) == 0) === if (x != 0)
                        self.pushVal(inst.a);
                        self.releaseVal(v);
                        return;
                    },
                    .cmp32 => {
                        const inv = @as(Cmp, @enumFromInt(inst.aux)).invert();
                        if (inv == .eq) {
                            if (self.ir.constVal(inst.b)) |kb| if (@as(u32, @truncate(kb)) == 0) {
                                self.pushVal(inst.a);
                                e.op(W.i32_eqz);
                                self.releaseVal(inst.b);
                                self.releaseVal(v);
                                return;
                            };
                        }
                        self.pushVal(inst.a);
                        self.pushVal(inst.b);
                        e.op(cmpOp32(inv));
                        self.releaseVal(v);
                        return;
                    },
                    .cmp64 => {
                        const inv = @as(Cmp, @enumFromInt(inst.aux)).invert();
                        if (inv == .eq) {
                            if (self.ir.constVal(inst.b)) |kb| if (kb == 0) {
                                self.pushVal(inst.a);
                                e.op(W.i64_eqz);
                                self.releaseVal(inst.b);
                                self.releaseVal(v);
                                return;
                            };
                        }
                        self.pushVal(inst.a);
                        self.pushVal(inst.b);
                        e.op(cmpOp64(inv));
                        self.releaseVal(v);
                        return;
                    },
                    .test_cond => {
                        self.emitTestCond(inst.a, ~inst.aux16, true);
                        self.releaseVal(inst.a);
                        self.releaseVal(v);
                        return;
                    },
                    else => {},
                }
            }
        }
        self.pushVal(v);
        e.op(W.i32_eqz);
    }

    fn isSingleDeadTarget(self: *const LowerState, target_pc: u64) bool {
        const rg = self.e.rg orelse return false;
        const t = rg.memberAt(target_pc) orelse return false;
        return t < jc.max_members and (self.e.x.alu_rg.single_dead & (@as(u32, 1) << @intCast(t))) != 0;
    }

    /// True iff lazy flags `fv` survive to the member's terminator AND every
    /// outgoing path through that terminator (and any intervening `side_exit`)
    /// requires exact `l_nzcv` anyway — so packing ONCE into `l_nzcv` before the
    /// first TLB-checked `legacy_op` eliminates `loadLazyIntoAlu` on the hot path
    /// AND removes duplicated cold `alu.materialise` in every TLB-miss arm!
    fn flagsAlwaysExitPacked(self: *const LowerState, from_i: usize, fv: Val) bool {
        const n: usize = self.ir.len;
        for (from_i..n) |j| {
            const m = self.ir.insts[j];
            if (m.fl.dead or m.op == .nop) continue;
            switch (m.op) {
                .set_nzcv => return false,
                .legacy_op => if (m.fl.sub) return false,
                .side_exit => {
                    if (m.b != fv) return false;
                    if (self.isSingleDeadTarget(self.ir.immOf(m))) return false;
                },
                .term_goto => {
                    if (m.b != fv) return false;
                    if (m.fl.sub and (self.e.x.alu.head_dead or self.e.x.alu.loop_lazy)) return false;
                    if (!m.fl.sub and self.isSingleDeadTarget(self.ir.immOf(m))) return false;
                    return true;
                },
                .term_cond => {
                    if (m.b != fv) return false;
                    if (m.fl.sub and (self.e.x.alu.head_dead or self.e.x.alu.loop_lazy)) return false;
                    if (!m.fl.sub and self.isSingleDeadTarget(self.ir.immOf(m))) return false;
                    if (self.isSingleDeadTarget(self.b.end_pc)) return false;
                    return true;
                },
                .term_indirect => return m.b == fv,
                else => {},
            }
        }
        return false;
    }

    /// Materialise `flags_v` into `l_nzcv` (for any exit path).
    fn syncFlagsForExit(self: *LowerState, flags_v: Val) void {
        self.alu_flags_val = no_val;
        if (flags_v == no_val or self.packed_flags_val == flags_v) {
            alu.exactNow(self.e);
            return;
        }
        self.emitPackNzcv(flags_v);
        self.e.set(cm.l_nzcv);
        alu.exactNow(self.e);
    }

    /// Prepare flags for `toMember(rg, t)`:
    /// If `t` is `single_dead` (head_dead with 1 incoming site, so `t` overwrites
    /// NZCV before reading it!), hand lazy state to `alu.Ext` so `checkedEntry(t)`
    /// ONLY packs NZCV on its rare stop path — ZERO packing on the hot path!
    fn syncFlagsForTarget(self: *LowerState, flags_v: Val, t: usize) void {
        const e = self.e;
        self.alu_flags_val = no_val;
        if (flags_v == no_val or self.packed_flags_val == flags_v) {
            alu.exactNow(e);
            return;
        }
        if (t < jc.max_members and (e.x.alu_rg.single_dead & (@as(u32, 1) << @intCast(t))) != 0) {
            if (self.loadLazyIntoAlu(flags_v, false)) return;
        }
        self.syncFlagsForExit(flags_v);
    }

    /// Self-loop back-edge: if `head_dead` or `loop_lazy` is true, skip `pack_nzcv`
    /// on the hot loop-continue path and only pack on cold stop / TLB-miss arms!
    fn emitBackEdge(self: *LowerState, flags_v: Val) void {
        const e = self.e;
        self.alu_flags_val = no_val;
        if (flags_v != no_val and self.packed_flags_val == flags_v) {
            alu.exactNow(e);
            e.backEdge(self.b);
            return;
        }
        if (flags_v != no_val and (e.x.alu.head_dead or e.x.alu.loop_lazy) and self.loadLazyIntoAlu(flags_v, e.x.alu.loop_lazy)) {
            e.backEdge(self.b);
            alu.exactNow(e);
            return;
        }
        self.syncFlagsForExit(flags_v);
        e.backEdge(self.b);
    }

    /// Push `(@as(u64, v_u32) << 32)`, bypassing redundant `wrap32` + `i64.extend_i32_u`
    /// when `v` is a treeified `wrap32(x)` (since `<< 32` discards upper 32 bits).
    fn peekShl32(self: *LowerState, v: Val) void {
        const e = self.e;
        const inst = self.ir.insts[v];
        if (inst.fl.tree and inst.op == .wrap32) {
            self.peekVal(inst.a);
        } else {
            self.peekVal(v);
            e.op(W.i64_ext_u);
        }
        e.k64(32);
        e.op(W.i64_shl);
    }

    /// Populate `alu.Ext` (`l_fa`/`l_fb`/`l_fr` + `e.x.alu`) from an IR `flags`
    /// node so `jitcore.zig`'s `sync`/`syncHead`/`syncToMember` can defer
    /// materialisation to rare stop / fault arms. Returns false if `flags_v` is
    /// already exact, ccmp, or constant (fall back to `syncFlagsForExit`).
    fn loadLazyIntoAlu(self: *LowerState, flags_v: Val, force_fb: bool) bool {
        const e = self.e;
        const f = self.ir.insts[flags_v];
        const l_fa = cm.l_alu;
        const l_fb = cm.l_alu + 1;
        const l_fr = cm.l_alu + 2;
        switch (f.op) {
            .flags_sub, .flags_add => {
                const sub = f.op == .flags_sub;
                const kb = self.ir.constVal(f.b);
                if (self.ir.constVal(f.a) != null and kb != null) return false;
                if (f.fl.w32) {
                    self.peekShl32(f.a);
                    e.tee(l_fa);
                    if (kb) |k| {
                        const k64: u64 = (@as(u64, @as(u32, @truncate(k))) << 32);
                        if (force_fb) {
                            e.k64(k64);
                            e.set(l_fb);
                        }
                        if (k64 != 0) {
                            e.k64(if (sub) 0 -% k64 else k64);
                            e.op(W.i64_add);
                        }
                        e.set(l_fr);
                        e.x.alu.kind = if (sub) .sub else .add;
                        e.x.alu.bk = if (force_fb) null else k64;
                    } else {
                        self.peekShl32(f.b);
                        e.tee(l_fb);
                        e.op(if (sub) W.i64_sub else W.i64_add);
                        e.set(l_fr);
                        e.x.alu.kind = if (sub) .sub else .add;
                        e.x.alu.bk = null;
                    }
                } else {
                    self.peekVal(f.a);
                    e.tee(l_fa);
                    if (kb) |k| {
                        if (force_fb) {
                            e.k64(k);
                            e.set(l_fb);
                        }
                        if (k != 0) {
                            e.k64(if (sub) 0 -% k else k);
                            e.op(W.i64_add);
                        }
                        e.set(l_fr);
                        e.x.alu.kind = if (sub) .sub else .add;
                        e.x.alu.bk = if (force_fb) null else k;
                    } else {
                        self.peekVal(f.b);
                        e.tee(l_fb);
                        e.op(if (sub) W.i64_sub else W.i64_add);
                        e.set(l_fr);
                        e.x.alu.kind = if (sub) .sub else .add;
                        e.x.alu.bk = null;
                    }
                }
                e.x.alu.ccmp = false;
                e.x.alu.synced = false;
                return true;
            },
            .flags_logic => {
                if (f.fl.w32) {
                    self.peekShl32(f.a);
                } else {
                    self.peekVal(f.a);
                }
                e.set(l_fr);
                e.x.alu.kind = .logic;
                e.x.alu.bk = null;
                e.x.alu.ccmp = false;
                e.x.alu.synced = false;
                return true;
            },
            else => return false,
        }
    }

    fn emitExpr(self: *LowerState, v: Val) void {
        const inst = self.ir.insts[v];
        const e = self.e;
        switch (inst.op) {
            .k32 => e.k32(IrBuf.k32Val(inst)),
            .k64 => e.k64(self.ir.immOf(inst)),
            .get_x => cm.get(e, inst.aux),
            .get_nzcv => e.get(cm.l_nzcv),

            // ---- 32-bit integer ops ---------------------------------------
            .add32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i32_add);
            },
            .sub32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(i32_sub);
            },
            .mul32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(0x6c); // i32.mul
            },
            .and32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i32_and);
            },
            .or32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i32_or);
            },
            .xor32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(0x73); // i32.xor
            },
            .shl32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i32_shl);
            },
            .shr_u32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i32_shr_u);
            },
            .shr_s32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i32_shr_s);
            },
            .rotr32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i32_rotr);
            },
            .clz32 => {
                self.pushVal(inst.a);
                e.op(W.i32_clz);
            },
            .ctz32 => {
                self.pushVal(inst.a);
                e.op(0x68); // i32.ctz
            },
            .udiv32 => {
                if (divSafe32(self.ir, inst.b, false)) {
                    self.pushVal(inst.a);
                    self.pushVal(inst.b);
                    e.op(0x6e); // i32.div_u
                    return;
                }
                self.pushVal(inst.b);
                if (self.hasTmp32()) {
                    e.tee(cm.l_e32);
                    e.op(W.i32_eqz);
                    e.hintUnlikely();
                    e.open(W.@"if", W.i32_t);
                    e.k32(0);
                    e.op(W.@"else");
                    self.pushVal(inst.a);
                    e.get(cm.l_e32);
                    e.op(0x6e); // i32.div_u
                    e.close();
                } else {
                    const t = cm.l_t;
                    e.op(W.i64_ext_u);
                    e.tee(t);
                    e.op(W.i64_eqz);
                    e.hintUnlikely();
                    e.open(W.@"if", W.i32_t);
                    e.k32(0);
                    e.op(W.@"else");
                    self.pushVal(inst.a);
                    e.get(t);
                    e.op(W.i32_wrap);
                    e.op(0x6e); // i32.div_u
                    e.close();
                }
            },
            .sdiv32 => {
                if (divSafe32(self.ir, inst.b, true)) {
                    self.pushVal(inst.a);
                    self.pushVal(inst.b);
                    e.op(W.i32_div_s);
                    return;
                }
                self.pushVal(inst.b);
                if (self.hasTmp32()) {
                    e.tee(cm.l_e32);
                    e.k32(-1);
                    e.op(0x46); // i32.eq
                    e.hintUnlikely();
                    e.open(W.@"if", W.i32_t);
                    e.k32(0);
                    self.peekVal(inst.a);
                    e.op(i32_sub);
                    e.op(W.@"else");
                    e.get(cm.l_e32);
                    e.op(W.i32_eqz);
                    e.hintUnlikely();
                    e.open(W.@"if", W.i32_t);
                    e.k32(0);
                    e.op(W.@"else");
                    self.pushVal(inst.a);
                    e.get(cm.l_e32);
                    e.op(W.i32_div_s);
                    e.close();
                    e.close();
                } else {
                    const t = cm.l_t;
                    e.op(W.i64_ext_s);
                    e.tee(t);
                    e.k64(u64_all);
                    e.op(W.i64_eq);
                    e.hintUnlikely();
                    e.open(W.@"if", W.i32_t);
                    e.k32(0);
                    self.peekVal(inst.a);
                    e.op(i32_sub);
                    e.op(W.@"else");
                    e.get(t);
                    e.op(W.i64_eqz);
                    e.hintUnlikely();
                    e.open(W.@"if", W.i32_t);
                    e.k32(0);
                    e.op(W.@"else");
                    self.pushVal(inst.a);
                    e.get(t);
                    e.op(W.i32_wrap);
                    e.op(W.i32_div_s);
                    e.close();
                    e.close();
                }
            },
            .eqz32 => {
                self.pushVal(inst.a);
                e.op(W.i32_eqz);
            },
            .cmp32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(cmpOp32(@enumFromInt(inst.aux)));
            },
            .sel32 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                self.pushCond(inst.c);
                e.op(W.select);
            },

            // ---- 64-bit integer ops ---------------------------------------
            .add64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i64_add);
            },
            .sub64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i64_sub);
            },
            .mul64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i64_mul);
            },
            .mulhu64, .mulhs64 => {
                if (e.wide_mul) {
                    self.pushVal(inst.a);
                    self.pushVal(inst.b);
                    e.op(0xfc);
                    e.uleb(if (inst.op == .mulhs64) 0x15 else 0x16);
                    e.set(cm.l_t);
                    e.op(W.drop);
                    e.get(cm.l_t);
                } else {
                    self.emitMulhSoft(inst.a, inst.b, inst.op == .mulhs64);
                }
            },
            .and64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i64_and);
            },
            .or64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i64_or);
            },
            .xor64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i64_xor);
            },
            .shl64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i64_shl);
            },
            .shr_u64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i64_shr_u);
            },
            .shr_s64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i64_shr_s);
            },
            .rotr64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(W.i64_rotr);
            },
            .clz64 => {
                self.pushVal(inst.a);
                e.op(W.i64_clz);
            },
            .ctz64 => {
                self.pushVal(inst.a);
                e.op(0x7a); // i64.ctz
            },
            .udiv64 => {
                if (divSafe64(self.ir, inst.b, false)) {
                    self.pushVal(inst.a);
                    self.pushVal(inst.b);
                    e.op(W.i64_div_u);
                    return;
                }
                const t = cm.l_t;
                self.pushVal(inst.b);
                e.tee(t);
                e.op(W.i64_eqz);
                e.hintUnlikely();
                e.open(W.@"if", W.i64_t);
                e.k64(0);
                e.op(W.@"else");
                self.pushVal(inst.a);
                e.get(t);
                e.op(W.i64_div_u);
                e.close();
            },
            .sdiv64 => {
                if (divSafe64(self.ir, inst.b, true)) {
                    self.pushVal(inst.a);
                    self.pushVal(inst.b);
                    e.op(W.i64_div_s);
                    return;
                }
                const t = cm.l_t;
                self.pushVal(inst.b);
                e.tee(t);
                e.k64(u64_all);
                e.op(W.i64_eq);
                e.hintUnlikely();
                e.open(W.@"if", W.i64_t);
                e.k64(0);
                self.peekVal(inst.a);
                e.op(W.i64_sub);
                e.op(W.@"else");
                e.get(t);
                e.op(W.i64_eqz);
                e.hintUnlikely();
                e.open(W.@"if", W.i64_t);
                e.k64(0);
                e.op(W.@"else");
                self.pushVal(inst.a);
                e.get(t);
                e.op(W.i64_div_s);
                e.close();
                e.close();
            },
            .eqz64 => {
                self.pushVal(inst.a);
                e.op(W.i64_eqz);
            },
            .cmp64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                e.op(cmpOp64(@enumFromInt(inst.aux)));
            },
            .sel64 => {
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                self.pushCond(inst.c);
                e.op(W.select);
            },

            // ---- Width & sign conversions ---------------------------------
            .wrap32 => {
                self.pushVal(inst.a);
                e.op(W.i32_wrap);
            },
            .zext32 => {
                self.pushVal(inst.a);
                e.op(W.i64_ext_u);
            },
            .sext32 => {
                self.pushVal(inst.a);
                e.op(W.i64_ext_s);
            },
            .sext8_64 => {
                self.pushVal(inst.a);
                e.op(0xc2); // i64.extend8_s
            },
            .sext16_64 => {
                self.pushVal(inst.a);
                e.op(0xc3); // i64.extend16_s
            },
            .sext32_64 => {
                self.pushVal(inst.a);
                e.op(0xc4); // i64.extend32_s
            },
            .rev1 => self.emitRev1(inst),

            // ---- First-class SSA memory load ------------------------------
            .mem_load => self.emitMemLoad(v),

            // ---- Lazy flags consumers -------------------------------------
            .test_cond => {
                self.emitTestCond(inst.a, inst.aux16, false);
                self.releaseVal(inst.a);
            },
            .pack_nzcv => {
                self.emitPackNzcv(inst.a);
                self.releaseVal(inst.a);
            },
            else => unreachable,
        }
    }

    fn emitMulhSoft(self: *LowerState, a: Val, b: Val, signed: bool) void {
        const e = self.e;
        const t0 = cm.l_t;
        const t1 = cm.l_t + 1;
        const t2 = cm.l_t + 2;
        const t3 = cm.l_t + 3;
        const t4 = cm.l_t + 4;
        const t5 = cm.l_t + 5;
        const t6 = cm.l_t + 6;
        self.pushVal(a);
        e.tee(t5);
        e.k64(u32_mask);
        e.op(W.i64_and);
        e.set(t0);
        e.get(t5);
        e.k64(32);
        e.op(W.i64_shr_u);
        e.set(t1);
        self.pushVal(b);
        e.tee(t6);
        e.k64(u32_mask);
        e.op(W.i64_and);
        e.set(t2);
        e.get(t6);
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
        e.k64(u32_mask);
        e.op(W.i64_and);
        e.op(W.i64_add);
        e.k64(32);
        e.op(W.i64_shr_u);
        e.op(W.i64_add);
        if (signed) {
            e.get(t5);
            e.k64(63);
            e.op(W.i64_shr_s);
            e.get(t6);
            e.op(W.i64_and);
            e.op(W.i64_sub);
            e.get(t6);
            e.k64(63);
            e.op(W.i64_shr_s);
            e.get(t5);
            e.op(W.i64_and);
            e.op(W.i64_sub);
        }
    }

    fn swap32Top(e: *Emit, l: u32, s: i32, m: u32) void {
        e.tee(l);
        e.k32(s);
        e.op(W.i32_shr_u);
        e.k32(@bitCast(m));
        e.op(W.i32_and);
        e.get(l);
        e.k32(@bitCast(m));
        e.op(W.i32_and);
        e.k32(s);
        e.op(W.i32_shl);
        e.op(W.i32_or);
    }

    fn swap64Top(e: *Emit, l: u32, s: u64, m: u64) void {
        e.tee(l);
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
    }

    fn emitRev1(self: *LowerState, inst: Inst) void {
        const e = self.e;
        const w = inst.fl.w32;
        const t = cm.l_t;
        switch (inst.aux) {
            0, 1, 2, 3 => {
                if (w and self.hasTmp32()) {
                    const t32 = cm.l_e32;
                    self.pushVal(inst.a);
                    e.op(W.i32_wrap);
                    if (inst.aux == 0) {
                        swap32Top(e, t32, 1, 0x5555_5555);
                        swap32Top(e, t32, 2, 0x3333_3333);
                        swap32Top(e, t32, 4, 0x0f0f_0f0f);
                    }
                    swap32Top(e, t32, 8, 0x00ff_00ff);
                    if (inst.aux != 1) {
                        e.k32(16);
                        e.op(W.i32_rotr);
                    }
                    e.op(W.i64_ext_u);
                    return;
                }
                self.pushVal(inst.a);
                if (inst.aux == 0) {
                    swap64Top(e, t, 1, 0x5555_5555_5555_5555);
                    swap64Top(e, t, 2, 0x3333_3333_3333_3333);
                    swap64Top(e, t, 4, 0x0f0f_0f0f_0f0f_0f0f);
                }
                swap64Top(e, t, 8, 0x00ff_00ff_00ff_00ff);
                if (inst.aux != 1) swap64Top(e, t, 16, 0x0000_ffff_0000_ffff);
                if (w) {
                    e.k64(u32_mask);
                    e.op(W.i64_and);
                } else if (inst.aux == 0 or inst.aux == 3) {
                    e.k64(32);
                    e.op(W.i64_rotr);
                }
            },
            5 => { // CLS
                const s: u64 = if (w) 32 else 0;
                self.pushVal(inst.a);
                if (s != 0) {
                    e.k64(s);
                    e.op(W.i64_shl);
                }
                e.tee(t);
                e.get(t);
                e.k64(1);
                e.op(W.i64_shl);
                e.op(W.i64_xor);
                e.k64(@as(u64, 1) << @intCast(s));
                e.op(W.i64_or);
                e.op(W.i64_clz);
            },
            else => unreachable,
        }
    }

    // ---- First-class lazy flag lowering (native i32 for W, i64 for X!) ------

    fn emitTestCond(self: *LowerState, fv: Val, mask: u16, truthy_only: bool) void {
        const e = self.e;
        if (mask == 0xffff) return e.k32(1);
        if (mask == 0) return e.k32(0);
        const f = self.ir.insts[fv];
        if (f.op == .flags_ccmp) {
            self.emitTestCond(f.b, mask, truthy_only);
            e.k32(@intCast((mask >> @intCast(f.aux)) & 1));
            self.peekVal(f.a);
            e.op(W.select);
            return;
        }
        const cc = condOf(mask) orelse {
            return self.emitTestMask(fv, mask);
        };
        if (f.op == .flags_exact) return self.emitTestMask(fv, mask);
        const pos = cc & 1 == 0;
        if (f.fl.w32) {
            self.emitInner32(f, cc, pos, truthy_only);
        } else {
            self.emitInner64(f, cc, pos);
        }
    }

    fn emitTestMask(self: *LowerState, fv: Val, mask: u16) void {
        const e = self.e;
        e.k32(mask);
        const f = self.ir.insts[fv];
        if (f.op == .flags_exact) {
            self.peekVal(f.a);
        } else {
            self.emitPackNzcv(fv);
        }
        e.op(W.i32_wrap);
        e.k32(28);
        e.op(W.i32_shr_u);
        e.op(W.i32_shr_u);
        e.k32(1);
        e.op(W.i32_and);
    }

    fn emitInner32(self: *LowerState, f: Inst, cc: u4, pos: bool, truthy_only: bool) void {
        const e = self.e;
        const kb = if (f.op != .flags_logic) self.ir.constVal(f.b) else null;
        const b_zero = kb != null and @as(u32, @truncate(kb.?)) == 0;
        // Zero-wrap 64-bit compare when W-operand(s) came from zero-extended narrow loads
        // (LDRB/LDRH/LDR W/LDP W -> zmask <= u32_mask): skips i32.wrap_i64 completely!
        const a_inst = self.ir.insts[f.a];
        if (a_inst.fl.tree and a_inst.op == .wrap32 and self.ir.zmask[a_inst.a] <= u32_mask) {
            const ax = a_inst.a;
            if (f.op == .flags_logic and (cc == 0 or cc == 1)) {
                self.peekVal(ax);
                if (!pos) {
                    e.k64(0);
                    e.op(W.i64_ne);
                } else e.op(W.i64_eqz);
                return;
            }
            if (f.op == .flags_sub) {
                const is_uns_eq = cc <= 3 or cc == 8 or cc == 9;
                const is_signed = cc >= 10 and cc <= 13;
                if (is_uns_eq or (is_signed and self.ir.zmask[ax] <= 0x7fff_ffff)) {
                    if (kb) |kv| {
                        const kv32: u32 = @truncate(kv);
                        if (is_uns_eq or kv32 <= 0x7fff_ffff) {
                            if (kv32 == 0 and (cc == 0 or cc == 9)) {
                                self.peekVal(ax);
                                e.op(W.i64_eqz);
                                return;
                            }
                            if (kv32 == 0 and (cc == 2 or cc == 3)) {
                                e.k32(@intFromBool(pos));
                                return;
                            }
                            self.peekVal(ax);
                            e.k64(kv32);
                            e.op(switch (cc) {
                                0 => W.i64_eq,
                                1 => W.i64_ne,
                                2 => W.i64_ge_u,
                                3 => W.i64_lt_u,
                                8 => W.i64_gt_u,
                                9 => W.i64_le_u,
                                10 => W.i64_ge_s,
                                11 => W.i64_lt_s,
                                12 => W.i64_gt_s,
                                13 => W.i64_le_s,
                                else => unreachable,
                            });
                            return;
                        }
                    } else {
                        const b_inst = self.ir.insts[f.b];
                        if (b_inst.fl.tree and b_inst.op == .wrap32) {
                            const b_lim: u64 = if (is_uns_eq) u32_mask else 0x7fff_ffff;
                            if (self.ir.zmask[b_inst.a] <= b_lim) {
                                self.peekVal(ax);
                                self.peekVal(b_inst.a);
                                e.op(switch (cc) {
                                    0 => W.i64_eq,
                                    1 => W.i64_ne,
                                    2 => W.i64_ge_u,
                                    3 => W.i64_lt_u,
                                    8 => W.i64_gt_u,
                                    9 => W.i64_le_u,
                                    10 => W.i64_ge_s,
                                    11 => W.i64_lt_s,
                                    12 => W.i64_gt_s,
                                    13 => W.i64_le_s,
                                    else => unreachable,
                                });
                                return;
                            }
                        }
                    }
                }
            }
        }
        switch (f.op) {
            .flags_sub => switch (cc >> 1) {
                2 => { // MI / PL: sign of (a - b)
                    self.peekVal(f.a);
                    if (!b_zero) {
                        self.peekVal(f.b);
                        e.op(i32_sub);
                    }
                    e.k32(0);
                    e.op(if (pos) 0x48 else 0x4e); // i32.lt_s / ge_s
                },
                1 => if (b_zero) e.k32(@intFromBool(pos)) else { // CS / CC
                    self.peekVal(f.a);
                    self.peekVal(f.b);
                    e.op(if (pos) 0x4f else 0x49); // i32.ge_u / lt_u
                },
                3 => if (b_zero) e.k32(@intFromBool(!pos)) else if (kb) |kv| { // VS / VC
                    self.emitConstOverflow32Bool(f.a, true, @truncate(kv));
                    if (!pos) e.op(W.i32_eqz);
                } else {
                    self.emitOverflow32(f, true);
                    e.k32(0);
                    e.op(if (pos) 0x48 else 0x4e);
                },
                else => {
                    if (b_zero and (cc == 0 or cc == 9)) {
                        self.peekVal(f.a);
                        e.op(W.i32_eqz);
                    } else if (truthy_only and b_zero and (cc == 1 or cc == 8)) {
                        self.peekVal(f.a);
                    } else {
                        self.peekVal(f.a);
                        self.peekVal(f.b);
                        e.op(switch (cc) {
                            0 => 0x46, // eq
                            1 => 0x47, // ne
                            8 => 0x4b, // gt_u
                            9 => 0x4d, // le_u
                            10 => 0x4e, // ge_s
                            11 => 0x48, // lt_s
                            12 => 0x4a, // gt_s
                            13 => 0x4c, // le_s
                            else => unreachable,
                        });
                    }
                },
            },
            .flags_add => switch (cc >> 1) {
                0 => { // EQ / NE
                    self.peekVal(f.a);
                    if (!b_zero) {
                        self.peekVal(f.b);
                        e.op(W.i32_add);
                    }
                    if (!pos) {
                        if (!truthy_only) {
                            e.k32(0);
                            e.op(0x47); // i32.ne
                        }
                    } else e.op(W.i32_eqz);
                },
                2 => { // MI / PL
                    self.peekVal(f.a);
                    if (!b_zero) {
                        self.peekVal(f.b);
                        e.op(W.i32_add);
                    }
                    e.k32(0);
                    e.op(if (pos) 0x48 else 0x4e);
                },
                1 => if (b_zero) e.k32(@intFromBool(!pos)) else { // CS / CC: (a+b) <u a
                    self.peekVal(f.a);
                    self.peekVal(f.b);
                    e.op(W.i32_add);
                    self.peekVal(f.a);
                    e.op(if (pos) 0x49 else 0x4f); // i32.lt_u / ge_u
                },
                3 => if (b_zero) e.k32(@intFromBool(!pos)) else if (kb) |kv| { // VS / VC
                    self.emitConstOverflow32Bool(f.a, false, @truncate(kv));
                    if (!pos) e.op(W.i32_eqz);
                } else {
                    self.emitOverflow32(f, false);
                    e.k32(0);
                    e.op(if (pos) 0x48 else 0x4e);
                },
                4 => if (b_zero) e.k32(@intFromBool(!pos)) else { // HI / LS
                    self.peekVal(f.a);
                    self.peekVal(f.b);
                    e.op(W.i32_add);
                    self.teeTmp32();
                    self.peekVal(f.a);
                    e.op(if (pos) 0x49 else 0x4f);
                    if (pos) self.ne0Tmp32() else self.eqzTmp32();
                    e.op(if (pos) W.i32_and else W.i32_or);
                },
                5, 6 => { // GE/LT, GT/LE
                    if (b_zero) {
                        self.peekVal(f.a);
                        e.k32(0);
                        if (cc >> 1 == 5) {
                            e.op(if (pos) 0x4e else 0x48); // ge_s / lt_s
                        } else {
                            e.op(if (pos) 0x4a else 0x4c); // gt_s / le_s
                        }
                    } else {
                        self.peekVal(f.a);
                        self.peekVal(f.b);
                        e.op(W.i32_add);
                        self.teeTmp32();
                        self.emitOverflow32WithTmp(f, false);
                        e.op(0x73); // i32.xor
                        e.k32(0);
                        e.op(if (pos) 0x4e else 0x48);
                        if (cc >> 1 == 6) {
                            if (pos) self.ne0Tmp32() else self.eqzTmp32();
                            e.op(if (pos) W.i32_and else W.i32_or);
                        }
                    }
                },
                else => unreachable,
            },
            .flags_logic => switch (cc >> 1) {
                0 => {
                    self.peekVal(f.a);
                    if (!pos) {
                        if (!truthy_only) {
                            e.k32(0);
                            e.op(0x47);
                        }
                    } else e.op(W.i32_eqz);
                },
                1, 3, 4 => e.k32(if (pos) 0 else 1),
                2 => {
                    self.peekVal(f.a);
                    e.k32(0);
                    e.op(if (pos) 0x48 else 0x4e);
                },
                5 => {
                    self.peekVal(f.a);
                    e.k32(0);
                    e.op(if (pos) 0x4e else 0x48);
                },
                6 => {
                    self.peekVal(f.a);
                    e.k32(0);
                    e.op(if (pos) 0x4a else 0x4c);
                },
                else => unreachable,
            },
            else => unreachable,
        }
    }

    inline fn hasTmp32(self: *const LowerState) bool {
        return self.e.mem32 and self.e.x.lm.active;
    }

    fn teeTmp32(self: *LowerState) void {
        const e = self.e;
        if (self.hasTmp32()) {
            e.tee(cm.l_e32);
        } else {
            e.op(W.i64_ext_u);
            e.tee(cm.l_t);
            e.op(W.i32_wrap);
        }
    }

    fn setTmp32(self: *LowerState) void {
        const e = self.e;
        if (self.hasTmp32()) {
            e.set(cm.l_e32);
        } else {
            e.op(W.i64_ext_u);
            e.set(cm.l_t);
        }
    }

    fn getTmp32(self: *LowerState) void {
        const e = self.e;
        if (self.hasTmp32()) {
            e.get(cm.l_e32);
        } else {
            e.get(cm.l_t);
            e.op(W.i32_wrap);
        }
    }

    fn eqzTmp32(self: *LowerState) void {
        const e = self.e;
        if (self.hasTmp32()) {
            e.get(cm.l_e32);
            e.op(W.i32_eqz);
        } else {
            e.get(cm.l_t);
            e.op(W.i64_eqz);
        }
    }

    fn ne0Tmp32(self: *LowerState) void {
        const e = self.e;
        if (self.hasTmp32()) {
            e.get(cm.l_e32);
            e.k32(0);
            e.op(0x47); // i32.ne
        } else {
            e.get(cm.l_t);
            e.k64(0);
            e.op(W.i64_ne);
        }
    }

    fn emitOverflow32(self: *LowerState, f: Inst, sub: bool) void {
        const e = self.e;
        self.peekVal(f.a);
        self.peekVal(f.b);
        e.op(if (sub) i32_sub else W.i32_add);
        self.setTmp32();
        self.emitOverflow32WithTmp(f, sub);
    }

    fn emitOverflow32WithTmp(self: *LowerState, f: Inst, sub: bool) void {
        const e = self.e;
        if (sub) {
            // (a ^ b) & (a ^ r)
            self.peekVal(f.a);
            self.peekVal(f.b);
            e.op(0x73);
            self.peekVal(f.a);
            self.getTmp32();
            e.op(0x73);
            e.op(W.i32_and);
        } else {
            // (a ^ r) & (b ^ r)
            self.peekVal(f.a);
            self.getTmp32();
            e.op(0x73);
            self.peekVal(f.b);
            self.getTmp32();
            e.op(0x73);
            e.op(W.i32_and);
        }
    }

    fn emitInner64(self: *LowerState, f: Inst, cc: u4, pos: bool) void {
        const e = self.e;
        const kb = if (f.op != .flags_logic) self.ir.constVal(f.b) else null;
        const b_zero = kb != null and kb.? == 0;
        switch (f.op) {
            .flags_sub => switch (cc >> 1) {
                2 => {
                    self.peekVal(f.a);
                    if (!b_zero) {
                        self.peekVal(f.b);
                        e.op(W.i64_sub);
                    }
                    e.k64(0);
                    e.op(if (pos) W.i64_lt_s else W.i64_ge_s);
                },
                1 => if (b_zero) e.k32(@intFromBool(pos)) else {
                    self.peekVal(f.a);
                    self.peekVal(f.b);
                    e.op(if (pos) W.i64_ge_u else W.i64_lt_u);
                },
                3 => if (b_zero) e.k32(@intFromBool(!pos)) else if (kb) |kv| {
                    self.emitConstOverflow64Bool(f.a, true, kv);
                    if (!pos) e.op(W.i32_eqz);
                } else {
                    self.emitOverflow64(f, true);
                    e.k64(0);
                    e.op(if (pos) W.i64_lt_s else W.i64_ge_s);
                },
                else => {
                    if (b_zero and (cc == 0 or cc == 9)) {
                        self.peekVal(f.a);
                        e.op(W.i64_eqz);
                    } else {
                        self.peekVal(f.a);
                        self.peekVal(f.b);
                        e.op(switch (cc) {
                            0 => W.i64_eq,
                            1 => W.i64_ne,
                            8 => W.i64_gt_u,
                            9 => W.i64_le_u,
                            10 => W.i64_ge_s,
                            11 => W.i64_lt_s,
                            12 => W.i64_gt_s,
                            13 => W.i64_le_s,
                            else => unreachable,
                        });
                    }
                },
            },
            .flags_add => switch (cc >> 1) {
                0 => {
                    self.peekVal(f.a);
                    if (!b_zero) {
                        self.peekVal(f.b);
                        e.op(W.i64_add);
                    }
                    if (!pos) {
                        e.k64(0);
                        e.op(W.i64_ne);
                    } else e.op(W.i64_eqz);
                },
                2 => {
                    self.peekVal(f.a);
                    if (!b_zero) {
                        self.peekVal(f.b);
                        e.op(W.i64_add);
                    }
                    e.k64(0);
                    e.op(if (pos) W.i64_lt_s else W.i64_ge_s);
                },
                1 => if (b_zero) e.k32(@intFromBool(!pos)) else {
                    self.peekVal(f.a);
                    self.peekVal(f.b);
                    e.op(W.i64_add);
                    self.peekVal(f.a);
                    e.op(if (pos) W.i64_lt_u else W.i64_ge_u);
                },
                3 => if (b_zero) e.k32(@intFromBool(!pos)) else if (kb) |kv| {
                    self.emitConstOverflow64Bool(f.a, false, kv);
                    if (!pos) e.op(W.i32_eqz);
                } else {
                    self.emitOverflow64(f, false);
                    e.k64(0);
                    e.op(if (pos) W.i64_lt_s else W.i64_ge_s);
                },
                4 => if (b_zero) e.k32(@intFromBool(!pos)) else {
                    self.peekVal(f.a);
                    self.peekVal(f.b);
                    e.op(W.i64_add);
                    e.tee(cm.l_t);
                    self.peekVal(f.a);
                    e.op(if (pos) W.i64_lt_u else W.i64_ge_u);
                    e.get(cm.l_t);
                    if (pos) {
                        e.k64(0);
                        e.op(W.i64_ne);
                    } else e.op(W.i64_eqz);
                    e.op(if (pos) W.i32_and else W.i32_or);
                },
                5, 6 => {
                    if (b_zero) {
                        self.peekVal(f.a);
                        e.k64(0);
                        if (cc >> 1 == 5) {
                            e.op(if (pos) W.i64_ge_s else W.i64_lt_s);
                        } else {
                            e.op(if (pos) W.i64_gt_s else W.i64_le_s);
                        }
                    } else {
                        self.peekVal(f.a);
                        self.peekVal(f.b);
                        e.op(W.i64_add);
                        e.tee(cm.l_t);
                        self.emitOverflow64WithR(f, false, cm.l_t);
                        e.op(W.i64_xor);
                        e.k64(0);
                        e.op(if (pos) W.i64_ge_s else W.i64_lt_s);
                        if (cc >> 1 == 6) {
                            e.get(cm.l_t);
                            if (pos) {
                                e.k64(0);
                                e.op(W.i64_ne);
                            } else e.op(W.i64_eqz);
                            e.op(if (pos) W.i32_and else W.i32_or);
                        }
                    }
                },
                else => unreachable,
            },
            .flags_logic => switch (cc >> 1) {
                0 => {
                    self.peekVal(f.a);
                    if (!pos) {
                        e.k64(0);
                        e.op(W.i64_ne);
                    } else e.op(W.i64_eqz);
                },
                1, 3, 4 => e.k32(if (pos) 0 else 1),
                2 => {
                    self.peekVal(f.a);
                    e.k64(0);
                    e.op(if (pos) W.i64_lt_s else W.i64_ge_s);
                },
                5 => {
                    self.peekVal(f.a);
                    e.k64(0);
                    e.op(if (pos) W.i64_ge_s else W.i64_lt_s);
                },
                6 => {
                    self.peekVal(f.a);
                    e.k64(0);
                    e.op(if (pos) W.i64_gt_s else W.i64_le_s);
                },
                else => unreachable,
            },
            else => unreachable,
        }
    }

    fn emitOverflow64(self: *LowerState, f: Inst, sub: bool) void {
        const e = self.e;
        self.peekVal(f.a);
        self.peekVal(f.b);
        e.op(if (sub) W.i64_sub else W.i64_add);
        e.set(cm.l_t);
        self.emitOverflow64WithR(f, sub, cm.l_t);
    }

    fn emitOverflow64WithR(self: *LowerState, f: Inst, sub: bool, r_loc: u32) void {
        const e = self.e;
        if (sub) {
            self.peekVal(f.a);
            self.peekVal(f.b);
            e.op(W.i64_xor);
            self.peekVal(f.a);
            e.get(r_loc);
            e.op(W.i64_xor);
            e.op(W.i64_and);
        } else {
            self.peekVal(f.a);
            e.get(r_loc);
            e.op(W.i64_xor);
            self.peekVal(f.b);
            e.get(r_loc);
            e.op(W.i64_xor);
            e.op(W.i64_and);
        }
    }

    /// Single-compare signed overflow predicate (returns i32 0/1) for `a +/- k`
    /// when `k` is a non-zero 32-bit constant: avoids XOR/AND/shift chains!
    fn emitConstOverflow32Bool(self: *LowerState, a: Val, sub: bool, k_u32: u32) void {
        const e = self.e;
        const ks: i32 = @bitCast(k_u32);
        std.debug.assert(ks != 0);
        self.peekVal(a);
        if (sub) {
            if (ks > 0) {
                e.k32(std.math.minInt(i32) + ks);
                e.op(0x48); // i32.lt_s
            } else {
                e.k32(std.math.maxInt(i32) + ks);
                e.op(0x4a); // i32.gt_s
            }
        } else {
            if (ks > 0) {
                e.k32(std.math.maxInt(i32) - ks);
                e.op(0x4a); // i32.gt_s
            } else {
                e.k32(std.math.minInt(i32) - ks);
                e.op(0x48); // i32.lt_s
            }
        }
    }

    /// Single-compare signed overflow predicate (returns i32 0/1) for `a +/- k`
    /// when `k` is a non-zero 64-bit constant.
    fn emitConstOverflow64Bool(self: *LowerState, a: Val, sub: bool, k_u64: u64) void {
        const e = self.e;
        const ks: i64 = @bitCast(k_u64);
        std.debug.assert(ks != 0);
        self.peekVal(a);
        if (sub) {
            if (ks > 0) {
                e.k64(@bitCast(std.math.minInt(i64) + ks));
                e.op(W.i64_lt_s);
            } else {
                e.k64(@bitCast(std.math.maxInt(i64) + ks));
                e.op(W.i64_gt_s);
            }
        } else {
            if (ks > 0) {
                e.k64(@bitCast(std.math.maxInt(i64) - ks));
                e.op(W.i64_gt_s);
            } else {
                e.k64(@bitCast(std.math.minInt(i64) - ks));
                e.op(W.i64_lt_s);
            }
        }
    }

    // Pack an IR `flags` value into architectural NZCV (bits 31..28, as i64).
    fn emitPackNzcv(self: *LowerState, fv: Val) void {
        const e = self.e;
        const f = self.ir.insts[fv];
        switch (f.op) {
            .flags_exact => {
                self.peekVal(f.a);
                return;
            },
            .flags_ccmp => {
                self.emitPackNzcv(f.b);
                e.k64(@as(u64, f.aux) << 28);
                self.peekVal(f.a);
                e.op(W.select);
                return;
            },
            .flags_logic => {
                if (self.ir.constVal(f.a)) |ka| {
                    if (f.fl.w32) {
                        const a: u32 = @truncate(ka);
                        e.k64((@as(u64, a >> 31) << 31) | (@as(u64, @intFromBool(a == 0)) << 30));
                    } else {
                        e.k64(((ka >> 63) << 31) | (@as(u64, @intFromBool(ka == 0)) << 30));
                    }
                    return;
                }
                if (f.fl.w32) {
                    // Pack N and Z directly in native i32, with a single i64.extend_i32_u.
                    if ((self.ir.zmask[f.a] & 0x8000_0000) == 0) {
                        self.peekVal(f.a);
                        e.op(W.i32_eqz);
                        e.k32(30);
                        e.op(W.i32_shl);
                        e.op(W.i64_ext_u);
                    } else {
                        self.peekVal(f.a);
                        e.k32(@bitCast(@as(u32, 0x8000_0000)));
                        e.op(W.i32_and);
                        self.peekVal(f.a);
                        e.op(W.i32_eqz);
                        e.k32(30);
                        e.op(W.i32_shl);
                        e.op(W.i32_or);
                        e.op(W.i64_ext_u);
                    }
                } else {
                    // Pack N and Z in native i32, with a single trailing i64.extend_i32_u.
                    if ((self.ir.zmask[f.a] >> 63) == 0) {
                        self.peekVal(f.a);
                        e.op(W.i64_eqz);
                        e.k32(30);
                        e.op(W.i32_shl);
                        e.op(W.i64_ext_u);
                    } else {
                        const ai = self.ir.insts[f.a];
                        const direct = !ai.fl.tree or ai.op == .get_x;
                        if (direct) {
                            self.peekVal(f.a);
                            e.k64(0);
                            e.op(W.i64_lt_s);
                            e.k32(31);
                            e.op(W.i32_shl);
                            self.peekVal(f.a);
                        } else {
                            self.peekVal(f.a);
                            e.tee(cm.l_t);
                            e.k64(0);
                            e.op(W.i64_lt_s);
                            e.k32(31);
                            e.op(W.i32_shl);
                            e.get(cm.l_t);
                        }
                        e.op(W.i64_eqz);
                        e.k32(30);
                        e.op(W.i32_shl);
                        e.op(W.i32_or);
                        e.op(W.i64_ext_u);
                    }
                }
                return;
            },
            .flags_sub, .flags_add => {
                const sub = f.op == .flags_sub;
                const ka_opt = self.ir.constVal(f.a);
                const kb = self.ir.constVal(f.b);
                if (ka_opt != null and kb != null) {
                    const ka = ka_opt.?;
                    if (f.fl.w32) {
                        const a: u32 = @truncate(ka);
                        const b: u32 = @truncate(kb.?);
                        const r: u32 = if (sub) a -% b else a +% b;
                        const nzcv: u64 = (@as(u64, r >> 31) << 31) |
                            (@as(u64, @intFromBool(r == 0)) << 30) |
                            (@as(u64, @intFromBool(if (sub) a >= b else r < a)) << 29) |
                            (@as(u64, (if (sub) (a ^ b) & (a ^ r) else (a ^ r) & (b ^ r)) >> 31) << 28);
                        e.k64(nzcv);
                    } else {
                        const r: u64 = if (sub) ka -% kb.? else ka +% kb.?;
                        const nzcv: u64 = ((r >> 63) << 31) |
                            (@as(u64, @intFromBool(r == 0)) << 30) |
                            (@as(u64, @intFromBool(if (sub) ka >= kb.? else r < ka)) << 29) |
                            (((if (sub) (ka ^ kb.?) & (ka ^ r) else (ka ^ r) & (kb.? ^ r)) >> 63) << 28);
                        e.k64(nzcv);
                    }
                    return;
                }
                if (f.fl.w32) {
                    const b_zero = kb != null and @as(u32, @truncate(kb.?)) == 0;
                    if (b_zero) {
                        // R == a (already i32): pack N, Z, and constant C directly without cm.l_t!
                        if ((self.ir.zmask[f.a] & 0x8000_0000) == 0) {
                            self.peekVal(f.a);
                            e.op(W.i32_eqz);
                            e.k32(30);
                            e.op(W.i32_shl);
                        } else {
                            self.peekVal(f.a);
                            e.k32(@bitCast(@as(u32, 0x8000_0000)));
                            e.op(W.i32_and);
                            self.peekVal(f.a);
                            e.op(W.i32_eqz);
                            e.k32(30);
                            e.op(W.i32_shl);
                            e.op(W.i32_or);
                        }
                        if (sub) {
                            e.k32(1 << 29);
                            e.op(W.i32_or);
                        }
                        e.op(W.i64_ext_u);
                        return;
                    }
                    const add_max32: u64 = (self.ir.zmask[f.a] & u32_mask) + (self.ir.zmask[f.b] & u32_mask);
                    if (!sub and add_max32 <= 0x7fff_ffff) {
                        // Provably N=0, C=0, V=0 (and Z=0 too when adding a non-zero constant!).
                        if (kb != null and @as(u32, @truncate(kb.?)) != 0) {
                            e.k64(0);
                            return;
                        }
                        self.peekVal(f.a);
                        self.peekVal(f.b);
                        e.op(W.i32_add);
                        e.op(W.i32_eqz);
                        e.k32(30);
                        e.op(W.i32_shl);
                        e.op(W.i64_ext_u);
                        return;
                    }
                    // Compute 32-bit R in native i32 (cm.l_e32 on mem32, else cm.l_t), pack NZCV in i32.
                    self.peekVal(f.a);
                    self.peekVal(f.b);
                    e.op(if (sub) i32_sub else W.i32_add);
                    self.teeTmp32();
                    // N (bit 31) in i32
                    e.k32(@bitCast(@as(u32, 0x8000_0000)));
                    e.op(W.i32_and);
                    // Z (bit 30) in i32
                    self.eqzTmp32();
                    e.k32(30);
                    e.op(W.i32_shl);
                    e.op(W.i32_or);
                    // C (bit 29) in i32
                    if (sub or add_max32 > u32_mask) {
                        if (sub) {
                            self.peekVal(f.a);
                            self.peekVal(f.b);
                            e.op(0x4f); // i32.ge_u
                        } else {
                            self.getTmp32();
                            self.peekVal(f.a);
                            e.op(0x49); // i32.lt_u
                        }
                        e.k32(29);
                        e.op(W.i32_shl);
                        e.op(W.i32_or);
                    }
                    // V (bit 28) in i32: provably 0 for non-negative sub operands,
                    // 1 compare when b is constant, else (ovf >> 3) & (1 << 28).
                    const no_ovf32 = sub and (self.ir.zmask[f.a] & 0x8000_0000) == 0 and (self.ir.zmask[f.b] & 0x8000_0000) == 0;
                    if (!no_ovf32) {
                        if (kb) |kv| {
                            self.emitConstOverflow32Bool(f.a, sub, @truncate(kv));
                            e.k32(28);
                            e.op(W.i32_shl);
                            e.op(W.i32_or);
                        } else {
                            self.emitOverflow32WithTmp(f, sub);
                            e.k32(3);
                            e.op(W.i32_shr_u);
                            e.k32(1 << 28);
                            e.op(W.i32_and);
                            e.op(W.i32_or);
                        }
                    }
                    e.op(W.i64_ext_u);
                } else {
                    const b_zero = kb != null and kb.? == 0;
                    const add_max64: u128 = @as(u128, self.ir.zmask[f.a]) + @as(u128, self.ir.zmask[f.b]);
                    if (!sub and !b_zero and add_max64 <= 0x7fff_ffff_ffff_ffff) {
                        if (kb != null and kb.? != 0) {
                            e.k64(0);
                            return;
                        }
                        self.peekVal(f.a);
                        self.peekVal(f.b);
                        e.op(W.i64_add);
                        e.op(W.i64_eqz);
                        e.k32(30);
                        e.op(W.i32_shl);
                        e.op(W.i64_ext_u);
                        return;
                    }
                    // Pack all 4 NZCV bits in native i32 with a single trailing i64.extend_i32_u!
                    self.peekVal(f.a);
                    if (!b_zero) {
                        self.peekVal(f.b);
                        e.op(if (sub) W.i64_sub else W.i64_add);
                    }
                    e.tee(cm.l_t);
                    // N (bit 31) in i32
                    e.k64(0);
                    e.op(W.i64_lt_s);
                    e.k32(31);
                    e.op(W.i32_shl);
                    // Z (bit 30) in i32
                    e.get(cm.l_t);
                    e.op(W.i64_eqz);
                    e.k32(30);
                    e.op(W.i32_shl);
                    e.op(W.i32_or);
                    if (b_zero) {
                        if (sub) {
                            e.k32(1 << 29);
                            e.op(W.i32_or);
                        }
                    } else {
                        // C (bit 29) in i32
                        if (sub or add_max64 > u64_all) {
                            if (sub) {
                                self.peekVal(f.a);
                                self.peekVal(f.b);
                                e.op(W.i64_ge_u);
                            } else {
                                e.get(cm.l_t);
                                self.peekVal(f.a);
                                e.op(W.i64_lt_u);
                            }
                            e.k32(29);
                            e.op(W.i32_shl);
                            e.op(W.i32_or);
                        }
                        // V (bit 28) in i32: provably 0 for non-negative sub operands,
                        // 1 compare when b is constant!
                        const no_ovf64 = sub and (self.ir.zmask[f.a] >> 63) == 0 and (self.ir.zmask[f.b] >> 63) == 0;
                        if (!no_ovf64) {
                            if (kb) |kv| {
                                self.emitConstOverflow64Bool(f.a, sub, kv);
                            } else {
                                self.emitOverflow64WithR(f, sub, cm.l_t);
                                e.k64(0);
                                e.op(W.i64_lt_s);
                            }
                            e.k32(28);
                            e.op(W.i32_shl);
                            e.op(W.i32_or);
                        }
                    }
                    e.op(W.i64_ext_u);
                }
                return;
            },
            else => unreachable,
        }
    }
};

fn cmpOp32(cc: Cmp) u8 {
    return switch (cc) {
        .eq => 0x46,
        .ne => 0x47,
        .lt_s => 0x48,
        .lt_u => 0x49,
        .gt_s => 0x4a,
        .gt_u => 0x4b,
        .le_s => 0x4c,
        .le_u => 0x4d,
        .ge_s => 0x4e,
        .ge_u => 0x4f,
    };
}

fn cmpOp64(cc: Cmp) u8 {
    return switch (cc) {
        .eq => W.i64_eq,
        .ne => W.i64_ne,
        .lt_s => W.i64_lt_s,
        .lt_u => W.i64_lt_u,
        .gt_s => W.i64_gt_s,
        .gt_u => W.i64_gt_u,
        .le_s => W.i64_le_s,
        .le_u => W.i64_le_u,
        .ge_s => W.i64_ge_s,
        .ge_u => W.i64_ge_u,
    };
}
