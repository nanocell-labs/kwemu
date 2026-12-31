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
const c = @import("../common.zig");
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
const locals_mod = @import("locals.zig");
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

/// Result of `matchDiamond`: `ops[k]` (`bcond_x`/`cbz_x`/`tbz_x`) jumps forward
/// to `ops[join_k]`, skipping 1–3 pure ALU/BITS ops modifying `mod_mask`.
pub const Diamond = struct {
    join_k: usize,
    mod_mask: u32,
};

/// Shared matcher used by `tryLiftDiamond` and linear symbolic planners
/// (`mem.zig`, `alu.zig`) so registers conditionally modified inside an
/// if-converted short diamond are never treated as unconditionally assigned.
pub fn matchDiamond(ops: []const Op, k: usize, pc_k: u64) ?Diamond {
    const o = ops[k];
    if (o.h != .bcond_x and o.h != .cbz_x and o.h != .tbz_x) return null;
    const max_j = @min(ops.len, k + 5);
    var join_k: usize = 0;
    var cur_pc = O.nextPc(o, pc_k);
    var j = k + 1;
    while (j < max_j) : (j += 1) {
        if (j >= k + 2 and cur_pc == o.imm) {
            join_k = j;
            break;
        }
        if (j + 1 >= max_j) break;
        const next_pc = O.nextPc(ops[j], cur_pc);
        if (next_pc != cur_pc +% 4) return null;
        cur_pc = next_pc;
    }
    if (join_k == 0 or join_k >= 66) return null;

    var mod_mask: u32 = 0;
    for (ops[k + 1 .. join_k]) |op_i| {
        const fam = jit.family(op_i.h);
        if (fam == .alu) {
            if (op_i.h == .adc and (op_i.g & 2) != 0) return null;
        } else if (fam == .bits) {
            if (op_i.h == .udiv or op_i.h == .sdiv or op_i.h == .umulh or op_i.h == .smulh) return null;
        } else {
            return null;
        }
        const u = if (fam == .alu) jit.alu.usage(op_i) else jit.bits.usage(op_i);
        if (u.flags_write or u.tpidr_write or u.vwrite != 0) return null;
        mod_mask |= u.write;
    }
    if (@popCount(mod_mask) > 2) return null;
    return .{ .join_k = join_k, .mod_mask = mod_mask };
}

/// Build and optimize `e.x.ir` for direct `KWIR` v1 wire emission (Phase 2).
/// Returns `true` on success; `false` on overflow (caller falls back to Wasm).
pub noinline fn buildIrForWire(e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, full: bool) bool {
    var fw: u16 = ir_mod.no_val;
    return buildIrImpl(e, b, ops, self_loop, full, false, true, &fw);
}

noinline fn buildIr(e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, full: bool, plan_known: bool, first_write_ir: *u16) bool {
    if (comptime jc.ir_only) unreachable;
    return buildIrImpl(e, b, ops, self_loop, full, plan_known, false, first_write_ir);
}

noinline fn buildIrImpl(e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, full: bool, plan_known: bool, for_wire: bool, first_write_ir: *u16) bool {
    const ir = &e.x.ir;
    ir.reset();

    var pcs: [66]u64 = undefined;
    var cur_pc = b.pc;
    for (ops, 0..) |o, k| {
        if (k < pcs.len) pcs[k] = cur_pc;
        cur_pc = O.nextPc(o, cur_pc);
    }

    var st = LiftState.init(ir, e, b, ops, self_loop, plan_known, for_wire);
    var fw: u16 = ir_mod.no_val;
    var k: usize = 0;
    while (k < ops.len) {
        if (comptime !jc.ir_only) {
            if (e.x.alu.loop_lazy and k == e.x.alu.loop_lazy_first) {
                fw = ir.len;
            }
        }
        if (k < pcs.len) {
            if (st.tryLiftDiamond(k, &pcs, &fw)) |join_k| {
                k = join_k;
                if (ir.overflow) return false;
                continue;
            }
        }
        st.liftOp(ops[k], k, if (k < pcs.len) pcs[k] else b.pc);
        if (ir.overflow) return false;
        k += 1;
    }
    st.flushRegs();
    if (!full) {
        st.flushFlagsExact();
    } else if (ops.len == 0 or jit.family(ops[ops.len - 1].h) != .branch) {
        st.flushFlagsExact();
    }
    if (ir.overflow) return false;

    const OptCtx = struct {
        ir: *IrBuf,
        wide_mul: bool,
        for_wire: bool,
    };
    var opt_ctx: OptCtx = .{ .ir = ir, .wide_mul = e.wide_mul, .for_wire = for_wire };
    const opt_phases = [_]jit.PhaseFn{
        struct {
            fn run(raw: *anyopaque) void {
                const ctx: *OptCtx = @ptrCast(@alignCast(raw));
                if (comptime jc.ir_only) {
                    opt_mod.runWire(ctx.ir);
                } else {
                    opt_mod.runWith(ctx.ir, .{ .wide_mul = ctx.wide_mul, .for_wire = ctx.for_wire });
                }
            }
        }.run,
    };
    jit.runPhases(&opt_phases, &opt_ctx);
    if (ir.overflow) return false;
    first_write_ir.* = fw;
    return true;
}

fn collectPlanHints(ir: *const IrBuf, ops: []const Op, hints: *locals_mod.PlanHints) void {
    const n: usize = ir.len;
    for (0..n) |i| {
        const inst = ir.insts[i];
        if (inst.fl.dead or inst.op == .nop) continue;
        switch (inst.op) {
            .get_x => if (inst.aux < 32) {
                hints.gpr_freq[inst.aux] +|= @max(@as(u16, 1), ir.uses[i]);
            },
            .set_x => if (inst.aux < 32) {
                hints.gpr_freq[inst.aux] +|= 1;
            },
            .legacy_op => {
                hints.need_t = true;
                if (inst.b != no_val) hints.need_alu = true;
                if (inst.aux < ops.len) {
                    const o = ops[inst.aux];
                    if (o.h == .adc and (o.g & 2) != 0) hints.need_alu = true;
                    var m = ir.op_rmask[inst.aux] | ir.op_wmask[inst.aux];
                    while (m != 0) : (m &= m - 1) {
                        hints.gpr_freq[@intCast(@ctz(m))] +|= 1;
                    }
                }
            },
            .mem_load => {
                if (inst.b != no_val) {
                    hints.need_alu = true;
                    hints.need_t = true;
                }
            },
            .mem_store => {
                if (inst.c != no_val) {
                    hints.need_alu = true;
                    hints.need_t = true;
                }
            },
            .side_exit, .term_cond, .term_goto, .term_indirect => {
                if (inst.b != no_val) hints.need_t = true;
            },
            .mulhu64, .mulhs64, .udiv64, .sdiv64, .udiv32, .sdiv32, .rev1, .pack_nzcv, .test_cond => {
                hints.need_t = true;
            },
            else => {},
        }
    }
}

fn simReleaseVal(ir: *const IrBuf, rem_uses: *[ir_mod.max_inst]u16, sim_loc: *[ir_mod.max_inst]u16, free_locs: *locals_mod.FreeLocals, v: Val) void {
    if (v == no_val) return;
    if (rem_uses[v] > 0) rem_uses[v] -= 1;
    if (rem_uses[v] != 0) return;
    const inst = ir.insts[v];
    if (inst.ty == .flags) {
        if (IrBuf.hasA(inst.op) and inst.a != no_val) {
            const oa = ir.insts[inst.a];
            if (oa.fl.tree and oa.op == .wrap32 and rem_uses[inst.a] == 1) {
                simReleaseVal(ir, rem_uses, sim_loc, free_locs, oa.a);
            }
            simReleaseVal(ir, rem_uses, sim_loc, free_locs, inst.a);
        }
        if (IrBuf.hasB(inst.op) and inst.b != no_val) {
            const ob = ir.insts[inst.b];
            if (ob.fl.tree and ob.op == .wrap32 and rem_uses[inst.b] == 1) {
                simReleaseVal(ir, rem_uses, sim_loc, free_locs, ob.a);
            }
            simReleaseVal(ir, rem_uses, sim_loc, free_locs, inst.b);
        }
        return;
    }
    const l = sim_loc[v];
    if (l == ir_mod.loc_none or l == ir_mod.loc_tree) return;
    free_locs.free(l);
    if ((l >= cm.l_ir64 and l < cm.l_ir64 + cm.n_ir64) or (l >= cm.l_ir32 and l < cm.l_ir32 + cm.n_ir32)) {
        sim_loc[v] = ir_mod.loc_none;
    }
}

fn simPushVal(ir: *const IrBuf, rem_uses: *[ir_mod.max_inst]u16, sim_loc: *[ir_mod.max_inst]u16, free_locs: *locals_mod.FreeLocals, v: Val) void {
    if (v == no_val) return;
    const inst = ir.insts[v];
    if (inst.fl.tree) {
        simConsumeExpr(ir, rem_uses, sim_loc, free_locs, v);
    }
    simReleaseVal(ir, rem_uses, sim_loc, free_locs, v);
}

fn simConsumeExpr(ir: *const IrBuf, rem_uses: *[ir_mod.max_inst]u16, sim_loc: *[ir_mod.max_inst]u16, free_locs: *locals_mod.FreeLocals, v: Val) void {
    const inst = ir.insts[v];
    if (inst.op == .test_cond or inst.op == .pack_nzcv) {
        simReleaseVal(ir, rem_uses, sim_loc, free_locs, inst.a);
        return;
    }
    if (inst.op == .mem_load) {
        simPushVal(ir, rem_uses, sim_loc, free_locs, inst.a);
        simReleaseVal(ir, rem_uses, sim_loc, free_locs, inst.b);
        return;
    }
    if (IrBuf.hasA(inst.op) and inst.a != no_val) simPushVal(ir, rem_uses, sim_loc, free_locs, inst.a);
    if (IrBuf.hasB(inst.op) and inst.b != no_val) simPushVal(ir, rem_uses, sim_loc, free_locs, inst.b);
    if (IrBuf.hasC(inst.op) and inst.c != no_val) simPushVal(ir, rem_uses, sim_loc, free_locs, inst.c);
}

/// True iff `root` pushes `target` as its very first Wasm operand via a single
/// non-peeking `pushVal` (strict subset of `LowerState.leftmostIs`, never
/// traversing `test_cond` or multi-peek ops). When `allow_commute` is true,
/// also matches the right operand of single-use commutative/compare ops.
fn leftmostIsNonPeek(ir: *const IrBuf, root: Val, target: Val, allow_commute: bool, root_is_stmt: bool) bool {
    var cur = root;
    var is_root = true;
    while (cur != no_val) {
        if (cur == target) return true;
        const inst = ir.insts[cur];
        if (!is_root and !inst.fl.tree) return false;
        if (allow_commute) {
            const can_swap = if (is_root) (root_is_stmt or ir.uses[cur] == 1) else (inst.fl.tree and ir.uses[cur] == 1);
            if (can_swap and (LowerState.isCommutativeBin(inst.op) or inst.op == .cmp32 or inst.op == .cmp64)) {
                if (leftmostIsNonPeek(ir, inst.b, target, false, false)) return true;
            }
        }
        switch (inst.op) {
            .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32, .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64, .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64 => {
                cur = inst.a;
                is_root = false;
            },
            else => return false,
        }
    }
    return false;
}

/// Conservative plan-independent check for whether a single-use non-coalesced
/// value `cur_i` is guaranteed to pass directly on the Wasm operand stack to
/// the very next emitted instruction without allocating a temp local (strictly
/// conservative subset of `LowerState.findStackConsumer` so `simulateIrLocals`
/// never under-estimates `n_ir64`/`n_ir32`).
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
                return leftmostIsNonPeek(ir, ni.a, target, true, false);
            }
            return switch (ni.op) {
                .set_nzcv => leftmostIsNonPeek(ir, ni.a, target, true, false),
                .side_exit => blk: {
                    const always = if (ir.constVal(ni.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                    break :blk !always and leftmostIsNonPeek(ir, ni.a, target, true, false);
                },
                else => false,
            };
        }
        return switch (ni.op) {
            .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32, .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64, .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64 => leftmostIsNonPeek(ir, @intCast(j), target, true, true),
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
    var free_locs = locals_mod.FreeLocals.init(cap64, cap32, 0, 0, 0);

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
                        simReleaseVal(ir, &rem_uses, &sim_loc, &free_locs, inst.a);
                    } else {
                        simPushVal(ir, &rem_uses, &sim_loc, &free_locs, inst.a);
                    }
                },
                .set_nzcv, .refund_jl => simPushVal(ir, &rem_uses, &sim_loc, &free_locs, inst.a),
                .mem_store => {
                    simPushVal(ir, &rem_uses, &sim_loc, &free_locs, inst.a);
                    simPushVal(ir, &rem_uses, &sim_loc, &free_locs, inst.b);
                    simReleaseVal(ir, &rem_uses, &sim_loc, &free_locs, inst.c);
                },
                .legacy_op, .term_goto => simReleaseVal(ir, &rem_uses, &sim_loc, &free_locs, inst.b),
                .side_exit => {
                    const always = if (ir.constVal(inst.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                    if (!always) simPushVal(ir, &rem_uses, &sim_loc, &free_locs, inst.a) else simReleaseVal(ir, &rem_uses, &sim_loc, &free_locs, inst.a);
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
                            simReleaseVal(ir, &rem_uses, &sim_loc, &free_locs, si.a);
                        } else {
                            simPushVal(ir, &rem_uses, &sim_loc, &free_locs, si.a);
                        }
                    }
                    simReleaseVal(ir, &rem_uses, &sim_loc, &free_locs, inst.b);
                },
                .term_cond, .term_indirect => {
                    simPushVal(ir, &rem_uses, &sim_loc, &free_locs, inst.a);
                    simReleaseVal(ir, &rem_uses, &sim_loc, &free_locs, inst.b);
                },
                else => {},
            }
        } else {
            simConsumeExpr(ir, &rem_uses, &sim_loc, &free_locs, @intCast(i));
            if (ir.uses[i] == 0) continue;
            if (ir.uses[i] == 1 and sim_loc[i] == ir_mod.loc_none and canStackPassSim(ir, &sim_loc, i)) continue;
            if (sim_loc[i] == ir_mod.loc_none) {
                const nl = free_locs.alloc(inst.ty) orelse return .{ .fallback = true };
                sim_loc[i] = @intCast(nl);
            }
        }
    }
    return .{ .n64 = free_locs.peak_i64, .n32 = free_locs.peak_i32, .fallback = false };
}

pub const EntryKills = struct {
    x: u32 = 0,
    v: u32 = 0,
    flags: bool = false,
};

/// Whether `o` triggers an `fpEntry` guard check at op 0 (which may hand back
/// op 0 before any instruction executes, so prologue kills must be skipped).
fn memberHasFpEntry(e: *Emit, o: []const Op) bool {
    if (e.x.fp_level == 0) return false;
    for (o) |op| {
        if (jit.family(op.h) != .none) continue;
        if (gen.decode(op.aux())) |f| {
            switch (f.kind) {
                .farith, .fsqrt, .fmadd => return true,
                .fcmp, .fccmp, .fminmax, .fcvt, .frint, .cvtf, .cvtz, .cvta, .cvtr, .fjcvtzs => if (e.x.fp_level == 3) return true,
                else => {},
            }
        } else if (e.simd) {
            if (vec.decode(op.aux())) |v| {
                if (vec.enabled(e, v)) {
                    if (vec.fpCheckable(v)) return true;
                    if (e.x.fp_level == 3) switch (v.k) {
                        .fp_bin, .fp_mla, .fp_addp, .fcadd, .fcmla, .fp_minmax, .fp_sqrt, .fp_cmp, .fp_cmp0, .fp_cvtf, .fp_cvtz, .fp_rint, .fp_cvti, .fp_cvtf2, .fp_cvtl, .fp_cvtn, .fp_across => return true,
                        else => {},
                    };
                }
            }
        }
    }
    return false;
}

/// Registers (`x0..sp`, `v0..v31`) and NZCV unconditionally overwritten by the
/// non-exiting prefix of `o` before any read, fault, hand-back, or generic spill.
/// Used by `jitcore.zig` to trim dead `cpu.v[]` (and v2 entry `cpu.x[]`/NZCV)
/// prologue loads while preserving exact architectural state on every exit.
pub fn entryKills(e: *Emit, o: []const Op) EntryKills {
    if (comptime jc.ir_only) unreachable;
    if (memberHasFpEntry(e, o)) return .{};
    var read_x: u32 = 0;
    var kill_x: u32 = 0;
    var read_v: u32 = 0;
    var kill_v: u32 = 0;
    var read_flags = false;
    var kill_flags = false;
    for (o) |op| {
        const fam = jit.family(op.h);
        if (fam == .alu or fam == .bits) {
            const u = jit.usage(op);
            read_x |= u.read;
            kill_x |= u.write & ~read_x;
            if (u.flags_read) read_flags = true;
            if (u.flags_write and !read_flags) kill_flags = true;
        } else if (fam == .branch and (op.h == .b_f or op.h == .bl_f)) {
            const u = jit.usage(op);
            read_x |= u.read;
            kill_x |= u.write & ~read_x;
        } else if (fam == .none and LiftState.isPureNonExiting(e, op)) {
            const u = jit.usage(op);
            read_x |= u.read;
            kill_x |= u.write & ~read_x;
            read_v |= u.vread;
            kill_v |= u.vwrite & ~read_v;
            if (u.flags_read) read_flags = true;
            if (u.flags_write and !read_flags) kill_flags = true;
        } else {
            if (fam == .branch and op.h == .bl) kill_x |= (@as(u32, 1) << 30) & ~read_x;
            break;
        }
    }
    return .{ .x = kill_x, .v = kill_v, .flags = kill_flags };
}

/// Extend `alu.Ext.loop_lazy` to single-block self-loops whose post-CMP tail
/// contains pure non-exiting AdvSIMD/FP/gen ops or non-NZCV-touching memory ops
/// (e.g. `CNT`/`UADALP` in `mem_scan_simd`, `FMLA`/`LDP Q` in `gemm_lu`),
/// moving 20-op `pack_nzcv` completely off the hot back-edge!
fn tryEnableSimdLoopLazy(e: *Emit, ops: []const Op, self_loop: bool, full: bool) void {
    if (!self_loop or !full or e.rg != null or e.x.alu.head_dead or e.x.alu.loop_lazy) return;
    if (ops.len <= 1 or ops.len > 64) return;
    if (jit.family(ops[ops.len - 1].h) != .branch) return;

    var fw: ?usize = null;
    var lk: ?usize = null;
    var lk_kind: ?@TypeOf(e.x.alu.loop_lazy_kind) = null;
    for (ops, 0..) |op, idx| {
        const u = jit.usage(op);
        if (fw == null) {
            if (u.flags_read or mem.isGenericCall(e, op)) return;
            const wk: ?@TypeOf(e.x.alu.loop_lazy_kind) = switch (op.h) {
                .adds_i => if (op.e != 0) .sub else .add,
                .adds_rr, .addsubs_r => if (op.g & 1 != 0) .sub else .add,
                .ands_i, .ands_r => .logic,
                else => null,
            };
            if (wk != null) {
                fw = idx;
                lk = idx;
                lk_kind = wk;
            } else if (u.flags_write) {
                return;
            }
        } else if (u.flags_write) {
            lk = idx;
            lk_kind = switch (op.h) {
                .adds_i => if (op.e != 0) .sub else .add,
                .adds_rr, .addsubs_r => if (op.g & 1 != 0) .sub else .add,
                .ands_i, .ands_r => .logic,
                else => null,
            };
        }
    }
    const first_w = fw orelse return;
    const last_k = lk orelse return;
    const kind = lk_kind orelse return;
    if (first_w == 0 or last_k >= ops.len - 1) return;
    const may_fp_seg = e.x.fp_level >= 1 and e.x.fp_level < 3 and e.x.fp_has_vec;
    for (ops[last_k + 1 .. ops.len - 1]) |op| {
        const fam = jit.family(op.h);
        const u = jit.usage(op);
        if (u.flags_read or u.flags_write or mem.isGenericCall(e, op)) return;
        if (fam == .alu) {
            if (op.h == .adc and (op.g & 2) != 0) return;
        } else if (fam == .bits) {
            // pure
        } else if (fam == .mem or LiftState.isVecMem(e, op)) {
            // Memory / vector memory op: carries lazy flags for cold handBack sync.
            if (may_fp_seg) return;
        } else if (fam == .none and LiftState.isPureNonExiting(e, op)) {
            // pure non-exiting AdvSIMD / FP / gen op (never touches NZCV or traps)
        } else if (!may_fp_seg and LiftState.isLazySafeFp(e, op)) {
            // Checked FP op outside FP segments: carries lazy flags for cold handBack sync.
        } else {
            return;
        }
    }
    e.x.alu.loop_lazy = true;
    e.x.alu.loop_lazy_active = true;
    e.x.alu.loop_lazy_kind = kind;
    e.x.alu.loop_lazy_first = @intCast(first_w);
}

/// Pre-plan exact IR temp demand for a single-block module and cache `e.x.ir`
/// so `emitBody` lowers it directly without re-lifting or re-optimizing.
pub fn planSingle(e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, full: bool) IrDemand {
    if (comptime jc.ir_only) unreachable;
    const cap64: u8 = cm.n_ir64;
    const cap32: u8 = cm.n_ir32;
    var fw: u16 = ir_mod.no_val;
    tryEnableSimdLoopLazy(e, ops, self_loop, full);
    e.x.lm.hints.reset();
    // Non-self-loop single blocks already have their final `e.x.mem.plan`;
    // self-loops run `loopPreheader` after `locals()`, so plan conservatively and rebuild in `emitBody`.
    const plan_known = !self_loop;
    if (!buildIr(e, b, ops, self_loop, full, plan_known, &fw)) {
        e.x.ir_cached = false;
        return .{ .fallback = true };
    }
    const dem = simulateIrLocals(&e.x.ir, cap64, cap32);
    if (!dem.fallback) {
        collectPlanHints(&e.x.ir, ops, &e.x.lm.hints);
        if (e.x.alu.loop_lazy) e.x.lm.hints.need_alu = true;
        e.x.lm.hints.active = true;
    }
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
    if (comptime jc.ir_only) unreachable;
    const cap64: u8 = cm.n_ir64;
    const cap32: u8 = cm.n_ir32;
    var out: IrDemand = .{};
    e.x.lm.hints.reset();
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
            collectPlanHints(&e.x.ir, all[0..u], &e.x.lm.hints);
            out.n64 = @max(out.n64, d.n64);
            out.n32 = @max(out.n32, d.n32);
        }
    }
    if (!out.fallback) e.x.lm.hints.active = true;
    e.x.ir_cached = false;
    return out;
}

/// Entry point called by `emit.zig` (`I.emitBody`) for every single-block
/// module and every region member.
pub noinline fn emitBody(e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, full: bool) void {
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
    // Never rewind a full emit buffer (`!e.ok`) into per-op fallback: `jitcore`
    // cleanly abandons oversized modules, and per-op fallback requires `l_alu`/`l_t`.
    if (!e.ok) return;
    if (e.x.lm.active) {
        const need_fb_alu = e.use != null and (e.use.?.flags_read or e.use.?.flags_write);
        if ((need_fb_alu and e.x.lm.map[cm.l_alu] == locals_mod.invalid) or
            e.x.lm.map[cm.l_t] == locals_mod.invalid)
        {
            e.ok = false;
            return;
        }
    }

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

noinline fn tryEmitIr(e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, full: bool) bool {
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

    // Lower optimized Flat IR to Wasm bytecode (single in-place LowerState to keep kernel stack tiny).
    var lw: LowerState = undefined;
    lw.initInPlace(e, ir, b, ops, &pcs, self_loop, first_write_ir);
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
        lw.initInPlace(e, ir, b, ops, &pcs, self_loop, first_write_ir);
        if (!lw.lowerAll()) return false;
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
    for_wire: bool,
    has_fp_seg: bool,
    /// Current SSA value of each architectural X/SP/TPIDR slot (`no_val` = in Wasm local).
    reg_val: [n_xslots]Val = undefined,
    /// Cached `i32` low-half SSA value (`wrap32(reg_val[s])`) to eliminate repeated wraps.
    reg_val32: [n_xslots]Val = undefined,
    /// Known-zero mask inherited from `legacy_op` loads into a slot (`u64_all` = unknown).
    slot_zmask: [n_xslots]u64 = undefined,
    /// Bitmask of slots whose `reg_val` has not yet been written back via `set_x`.
    dirty_x: u64 = 0,
    /// Bitmask of slots for which `get_x(slot)` was emitted since the last invalidation.
    read_x_mask: u64 = 0,
    /// Current lazy/exact SSA flags value (`no_val` = exact in architectural `l_nzcv`).
    cur_flags: Val = no_val,
    /// True if `cur_flags` has NOT yet been synced into architectural `l_nzcv`.
    flags_dirty: bool = false,

    fn init(ir: *IrBuf, e: *Emit, b: *const Block, ops: []const Op, self_loop: bool, plan_known: bool, for_wire: bool) LiftState {
        var has_fp_seg = false;
        if (comptime !jc.ir_only) {
            if (!for_wire and (e.x.fp_level == 1 or e.x.fp_level == 2)) {
                for (ops) |o| {
                    if (jit.family(o.h) == .none) {
                        has_fp_seg = true;
                        break;
                    }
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
            .for_wire = for_wire,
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
            self.read_x_mask |= @as(u64, 1) << @intCast(slot);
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
        self.flushRegsPreferLast(self.dirty_x, O.zr);
    }

    fn flushRegsMask(self: *LiftState, mask: u64) void {
        self.flushRegsPreferLast(mask, O.zr);
    }

    /// Shallow check whether SSA expression `v` references `get_x(slot)` (bounded
    /// recursion depth so it stays O(1) with zero allocation).
    fn exprUsesGetX(ir: *const IrBuf, v: Val, slot: u8, depth: u8) bool {
        if (v == no_val or depth == 0) return false;
        const inst = ir.insts[v];
        if (inst.op == .get_x) return inst.aux == slot;
        if (inst.fl.side_fx) return false;
        if (IrBuf.hasA(inst.op) and exprUsesGetX(ir, inst.a, slot, depth - 1)) return true;
        if (IrBuf.hasB(inst.op) and exprUsesGetX(ir, inst.b, slot, depth - 1)) return true;
        if (IrBuf.hasC(inst.op) and exprUsesGetX(ir, inst.c, slot, depth - 1)) return true;
        return false;
    }

    fn flushRegsPreferLast(self: *LiftState, mask: u64, prefer_last: u8) void {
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
        // If the immediately upcoming op consumes `prefer_last`, move `prefer_last`
        // to the end of this flush (whenever its expression doesn't read an older
        // slot also being flushed here) so `set_x(prefer_last)` tees straight into it!
        if (cnt > 1 and prefer_last < n_xslots) {
            var pos: ?usize = null;
            for (slots[0..cnt], 0..) |s, idx| {
                if (s == prefer_last) {
                    pos = idx;
                    break;
                }
            }
            if (pos) |p| {
                if (p + 1 < cnt) {
                    const pv = self.reg_val[prefer_last];
                    var conflict = false;
                    for (slots[p + 1 .. cnt]) |later_s| {
                        if ((self.read_x_mask & (@as(u64, 1) << @intCast(later_s))) != 0 and
                            exprUsesGetX(self.ir, pv, later_s, 16))
                        {
                            conflict = true;
                            break;
                        }
                    }
                    if (!conflict) {
                        var k = p;
                        while (k + 1 < cnt) : (k += 1) slots[k] = slots[k + 1];
                        slots[cnt - 1] = prefer_last;
                    }
                }
            }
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
        self.read_x_mask = 0;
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

    fn liftBitsWrap(self: *LiftState, o: Op, k: usize) void {
        _ = k;
        self.liftBits(o);
    }

    const LiftFn = *const fn (*LiftState, Op, usize) void;

    const lift_table: [@typeInfo(jit.Family).@"enum".fields.len]LiftFn = blk: {
        var t: [@typeInfo(jit.Family).@"enum".fields.len]LiftFn = undefined;
        t[@intFromEnum(jit.Family.alu)] = &LiftState.liftAlu;
        t[@intFromEnum(jit.Family.bits)] = &LiftState.liftBitsWrap;
        t[@intFromEnum(jit.Family.mem)] = &LiftState.liftMem;
        t[@intFromEnum(jit.Family.branch)] = &LiftState.liftBranch;
        t[@intFromEnum(jit.Family.none)] = &LiftState.liftLegacy;
        break :blk t;
    };

    fn liftOp(self: *LiftState, o: Op, k: usize, pc: u64) void {
        _ = pc;
        lift_table[@intFromEnum(jit.family(o.h))](self, o, k);
    }

    fn isMemNoFault(self: *const LiftState, k: usize) bool {
        if (comptime jc.ir_only) return false;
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
        if (comptime jc.ir_only) return true;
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

    /// Detect pure 1–3 insn conditional short diamonds inside a superblock:
    ///   `bcond_x / cbz_x / tbz_x` at `k` jumping forward to `pcs[join_k]`
    ///   with `join_k in k+2 .. k+4`, where `ops[k+1..join_k]` are pure
    ///   non-flag-writing ALU/BITS ops modifying at most 2 GPRs.
    /// Lowers directly to branchless SSA `sel64` (Wasm `select` -> ARM64 `csel`)
    /// plus exact `refund_jl` accounting, eliminating branch mispredictions!
    fn tryLiftDiamond(self: *LiftState, k: usize, pcs: *const [66]u64, fw: *u16) ?usize {
        if (self.has_fp_seg) return null;
        const d = matchDiamond(self.ops, k, pcs[k]) orelse return null;
        const join_k = d.join_k;
        if (join_k >= pcs.len) return null;
        const o = self.ops[k];
        const mod_mask = d.mod_mask;

        if (comptime !jc.ir_only) {
            if (self.e.x.alu.loop_lazy and fw.* == ir_mod.no_val and k <= self.e.x.alu.loop_lazy_first and self.e.x.alu.loop_lazy_first < join_k) {
                fw.* = self.ir.len;
            }
        }

        const cnd = self.branchCond(o);
        var slots: [2]u8 = undefined;
        var old_vals: [2]Val = undefined;
        var n_mod: usize = 0;
        var m = mod_mask;
        while (m != 0) : (m &= m - 1) {
            const s: u8 = @intCast(@ctz(m));
            slots[n_mod] = s;
            old_vals[n_mod] = self.getX(s);
            n_mod += 1;
        }

        for (self.ops[k + 1 .. join_k], k + 1..join_k) |op_i, idx| {
            self.liftOp(op_i, idx, pcs[idx]);
            if (self.ir.overflow) return join_k;
        }

        for (0..n_mod) |idx| {
            const s = slots[idx];
            const new_v = self.getX(s);
            if (new_v != old_vals[idx]) {
                self.setX(s, self.ir.tri(.sel64, .i64, old_vals[idx], new_v, cnd));
            }
        }
        const skipped: u8 = @intCast(join_k - (k + 1));
        _ = self.ir.append(.{
            .op = .refund_jl,
            .ty = .void,
            .fl = .{ .side_fx = true },
            .aux = skipped,
            .a = cnd,
        });
        return join_k;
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
                    (if (self.e.pic_pc) self.ir.pcRel(o.imm -% self.e.pc_base) else self.ir.k64(o.imm))
                else if (o.imm == 0)
                    self.getX(o.b)
                else
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));

                const no_fault = self.isMemNoFault(k);
                const pref = if (va != no_val and o.b < n_xslots) o.b else O.zr;
                self.flushRegsPreferLast(self.dirty_x, pref);
                const lazy_f: Val = if (!no_fault and self.flags_dirty) self.cur_flags else no_val;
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
            .ldp32, .ldp64, .ldp32_w, .ldp64_w => {
                const sz_log2: u16 = if (o.h == .ldp32 or o.h == .ldp32_w) 2 else 3;
                const wb = o.h == .ldp32_w or o.h == .ldp64_w;
                const pre = wb and o.e != 0;
                const old_b = if (wb) self.getX(o.b) else no_val;
                const va = if (!self.planNeedsVa(o, k, false, wb))
                    no_val
                else if (wb)
                    (if (pre and o.imm != 0) self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm)) else old_b)
                else if (o.b == O.zr)
                    (if (self.e.pic_pc) self.ir.pcRel(o.imm -% self.e.pc_base) else self.ir.k64(o.imm))
                else if (o.imm == 0)
                    self.getX(o.b)
                else
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));

                const no_fault = self.isMemNoFault(k);
                const pref = if (va != no_val and o.b < n_xslots) o.b else O.zr;
                self.flushRegsPreferLast(self.dirty_x, pref);
                const lazy_f: Val = if (!no_fault and self.flags_dirty) self.cur_flags else no_val;
                const meta_base: u16 = sz_log2 | (if (o.d != 0) ir_mod.mem_signed else 0);
                const v_lo = self.ir.append(.{
                    .op = .mem_load,
                    .ty = .i64,
                    .fl = .{ .side_fx = true, .sub = no_fault },
                    .aux = @intCast(k),
                    .a = va,
                    .b = lazy_f,
                    .aux16 = meta_base | ir_mod.mem_pair_lo,
                });
                const v_hi = if (o.c != O.zr)
                    self.ir.append(.{
                        .op = .mem_load,
                        .ty = .i64,
                        .fl = .{ .side_fx = true, .sub = true },
                        .aux = @intCast(k),
                        .a = no_val,
                        .b = no_val,
                        .aux16 = meta_base | ir_mod.mem_pair_hi,
                    })
                else
                    no_val;
                // Exact AArch64 order: writeback if Rn != Rt and Rn != Rt2, then Rt, then Rt2 (Rt2 wins if Rt == Rt2).
                if (wb and o.b != o.a and o.b != o.c and o.imm != 0) {
                    const new_b = if (pre and va != no_val) va else self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm));
                    self.setX(o.b, new_b);
                }
                if (o.a != O.zr) self.setX(o.a, v_lo);
                if (o.c != O.zr) self.setX(o.c, v_hi);
            },
            .stp32, .stp64, .stp32_w, .stp64_w => {
                if (cm.isV(o.a) or cm.isV(o.c)) {
                    self.liftLegacy(o, k);
                    return;
                }
                const sz_log2: u16 = if (o.h == .stp32 or o.h == .stp32_w) 2 else 3;
                const wb = o.h == .stp32_w or o.h == .stp64_w;
                const pre = wb and o.e != 0;
                // Read both store values BEFORE writeback (STP Xn, Xm, [Xn], #16 stores old Xn).
                const val1 = self.getX(o.a);
                const val2 = self.getX(o.c);
                const old_b = if (wb) self.getX(o.b) else no_val;
                const va = if (!self.planNeedsVa(o, k, false, wb))
                    no_val
                else if (wb)
                    (if (pre and o.imm != 0) self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm)) else old_b)
                else if (o.b == O.zr)
                    (if (self.e.pic_pc) self.ir.pcRel(o.imm -% self.e.pc_base) else self.ir.k64(o.imm))
                else if (o.imm == 0)
                    self.getX(o.b)
                else
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));

                const no_fault = self.isMemNoFault(k);
                const pref = if (va != no_val and o.b < n_xslots) o.b else O.zr;
                self.flushRegsPreferLast(self.dirty_x, pref);
                const lazy_f: Val = if (!no_fault and self.flags_dirty) self.cur_flags else no_val;
                _ = self.ir.append(.{
                    .op = .mem_store,
                    .ty = .void,
                    .fl = .{ .side_fx = true, .sub = no_fault },
                    .aux = @intCast(k),
                    .a = va,
                    .b = val1,
                    .c = lazy_f,
                    .aux16 = sz_log2 | ir_mod.mem_pair_lo,
                });
                _ = self.ir.append(.{
                    .op = .mem_store,
                    .ty = .void,
                    .fl = .{ .side_fx = true, .sub = true },
                    .aux = @intCast(k),
                    .a = no_val,
                    .b = val2,
                    .c = no_val,
                    .aux16 = sz_log2 | ir_mod.mem_pair_hi,
                });
                if (wb and o.imm != 0) {
                    const new_b = if (pre and va != no_val) va else self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm));
                    self.setX(o.b, new_b);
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
                    (if (self.e.pic_pc) self.ir.pcRel(o.imm -% self.e.pc_base) else self.ir.k64(o.imm))
                else if (o.imm == 0)
                    self.getX(o.b)
                else
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));

                const no_fault = self.isMemNoFault(k);
                const pref = if (va != no_val and o.b < n_xslots) o.b else O.zr;
                self.flushRegsPreferLast(self.dirty_x, pref);
                const lazy_f: Val = if (!no_fault and self.flags_dirty) self.cur_flags else no_val;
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
            .movi => self.setX(o.a, if (self.e.pic_pc and o.d != 0) self.ir.pcRel(o.imm -% self.e.pc_base) else self.ir.k64(o.imm)),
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
                self.setX(30, if (self.e.pic_pc) self.ir.pcRel(lnk -% self.e.pc_base) else self.ir.k64(lnk));
            },
            .bcond_x, .cbz_x, .tbz_x => {
                const cnd = self.branchCond(o);
                // Any dirty X register that is unconditionally overwritten by pure
                // ALU/BITS/BL ops before the next legacy_op/branch/side_exit on the
                // hot fall-through path only needs its store inside the cold side-exit arm!
                var overwritten: u64 = 0;
                if (!self.for_wire and self.dirty_x != 0) {
                    for (self.ops[k + 1 ..], k + 1..) |nxt, nk| {
                        const fam = jit.family(nxt.h);
                        if (fam == .alu) {
                            if (nxt.h == .adc and nxt.g & 2 != 0) break;
                            overwritten |= jit.alu.usage(nxt).write;
                        } else if (fam == .bits) {
                            overwritten |= jit.bits.usage(nxt).write;
                        } else if (fam == .mem and !self.has_fp_seg and self.isMemNoFault(nk) and isLiftedScalarMem(nxt)) {
                            overwritten |= jit.mem.usage(nxt).write;
                        } else if (fam == .branch and (nxt.h == .b_f or nxt.h == .bl_f)) {
                            overwritten |= jit.branch.usage(nxt).write;
                        } else {
                            if (fam == .branch and nxt.h == .bl) overwritten |= @as(u64, 1) << 30;
                            break;
                        }
                    }
                }
                const pref = if (o.h == .cbz_x or o.h == .tbz_x) o.a else O.zr;
                self.flushRegsPreferLast(~overwritten, pref);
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
                const pref = if (o.h == .cbz or o.h == .tbz) o.a else O.zr;
                self.flushRegsPreferLast(self.dirty_x, pref);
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
                if (o.h == .bl) self.setX(30, if (self.e.pic_pc) self.ir.pcRel(self.b.endPc() -% self.e.pc_base) else self.ir.k64(self.b.endPc()));
                self.flushRegs();
                const live_f = if (self.flags_dirty) self.cur_flags else no_val;
                _ = self.ir.append(.{
                    .op = .term_goto,
                    .ty = .void,
                    .fl = .{ .side_fx = true, .sub = self.self_loop, .w32 = o.h == .bl },
                    .aux = @intCast(k),
                    .b = live_f,
                    .aux16 = self.ir.addImm(o.imm),
                });
                self.flags_dirty = false;
            },
            .br, .blr => {
                // Read target before BLR overwrites x30!
                const target = self.getX(o.b);
                if (o.h == .blr) self.setX(30, if (self.e.pic_pc) self.ir.pcRel(self.b.endPc() -% self.e.pc_base) else self.ir.k64(self.b.endPc()));
                self.flushRegsPreferLast(self.dirty_x, o.b);
                const live_f = if (self.flags_dirty) self.cur_flags else no_val;
                _ = self.ir.append(.{
                    .op = .term_indirect,
                    .ty = .void,
                    .fl = .{ .side_fx = true, .w32 = o.h == .blr, .signed = jit.branch.isRetX30(o) },
                    .aux = @intCast(k),
                    .a = target,
                    .b = live_f,
                });
                self.flags_dirty = false;
            },
            else => unreachable,
        }
    }

    fn isLiftedScalarMem(o: Op) bool {
        return switch (o.h) {
            .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i, .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r, .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w, .ldp32, .ldp64, .ldp32_w, .ldp64_w => true,
            .str8_i, .str16_i, .str32_i, .str64_i, .str8_r, .str16_r, .str32_r, .str64_r, .str8_w, .str16_w, .str32_w, .str64_w => !cm.isV(o.a),
            .stp32, .stp64, .stp32_w, .stp64_w => !cm.isV(o.a) and !cm.isV(o.c),
            else => false,
        };
    }

    fn isVecMem(e: *Emit, o: Op) bool {
        if (!e.simd or jit.family(o.h) != .none) return false;
        const v = vec.decode(o.aux()) orelse return false;
        return vec.enabled(e, v) and vec.isMem(v);
    }

    fn isLazySafeFp(e: *Emit, o: Op) bool {
        if (!e.simd or jit.family(o.h) != .none) return false;
        const v = vec.decode(o.aux()) orelse return false;
        if (!vec.enabled(e, v) or vec.isMem(v)) return false;
        const u = jit.usage(o);
        return !u.flags_read and !u.flags_write;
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
                        .bin, .shlreg, .mla, .cmtst, .cmhu64, .bsl, .un, .cmz, .shift, .sra, .ins_shift, .shll, .narrow, .shuf, .tbl, .across, .pair, .paird, .dot, .long, .immlog, .smov, .insx, .aese, .aesd, .aesmc, .aesimc, .pmull, .addlv, .addlp, .abd, .abdl, .halve, .clz, .rbit, .pmul, .rshr, .rsra, .rshrn, .hnarrow, .mul8, .urhadd32, .sha1h, .sha1c, .sha1p, .sha1m, .sha1su0, .sha1su1, .sha256h, .sha256h2, .sha256su0, .sha256su1, .sha512h, .sha512h2, .sha512su0, .sha512su1 => true,
                        // Non-exiting AdvSIMD FP ops (slow path calls `jitFp` without touching NZCV or GPRs).
                        .fp_bin, .fp_mla => e.table and (e.x.fp_level == 0 or !vec.fpCheckable(v)),
                        .fp_addp, .fcadd, .fcmla, .fp_minmax, .fp_sqrt, .fp_cvtf, .fp_cvtz, .fp_rint, .fp_cvti, .fp_cvtf2, .fp_cvtl, .fp_cvtn, .fp_across => e.table,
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

    inline fn vRegOf(slot: u8) u8 {
        return @intCast((slot - O.v0_slot) >> 1);
    }

    fn emitGetV(self: *LiftState, vreg: u8) Val {
        return self.ir.append(.{ .op = .get_v, .ty = .v128, .aux = vreg });
    }

    fn emitSetV(self: *LiftState, vreg: u8, v: Val) void {
        _ = self.ir.append(.{ .op = .set_v, .ty = .void, .fl = .{ .side_fx = true }, .aux = vreg, .a = v });
    }

    fn emitGetF(self: *LiftState, vreg: u8, is_f32: bool) Val {
        return self.ir.append(.{
            .op = if (is_f32) .get_f32 else .get_f64,
            .ty = if (is_f32) .f32 else .f64,
            .aux = vreg,
        });
    }

    fn emitSetF(self: *LiftState, vreg: u8, v: Val, is_f32: bool) void {
        _ = self.ir.append(.{
            .op = if (is_f32) .set_f32 else .set_f64,
            .ty = .void,
            .fl = .{ .side_fx = true },
            .aux = vreg,
            .a = v,
        });
    }

    fn emitVConst64(self: *LiftState, k: u64, both: bool) Val {
        return self.ir.append(.{
            .op = .vconst_splat64,
            .ty = .v128,
            .aux = @intFromBool(both),
            .aux16 = self.ir.addImm(k),
        });
    }

    fn emitVConst128(self: *LiftState, lo: u64, hi: u64) Val {
        return self.ir.append(.{
            .op = .vconst128,
            .ty = .v128,
            .aux16 = self.ir.addImmPair(lo, hi),
        });
    }

    fn emitVShuffle(self: *LiftState, a: Val, b: Val, idx: [16]u8, zero_hi: bool) Val {
        const lo = std.mem.readInt(u64, idx[0..8], .little);
        const hi = std.mem.readInt(u64, idx[8..16], .little);
        return self.ir.append(.{
            .op = .vshuffle,
            .ty = .v128,
            .fl = .{ .w32 = zero_hi },
            .a = a,
            .b = b,
            .aux16 = self.ir.addImmPair(lo, hi),
        });
    }

    fn emitGetVM(self: *LiftState, v: vec.V) Val {
        const vm = self.emitGetV(v.m);
        if (!v.bc) return vm;
        return self.emitVShuffle(vm, vm, v.bidx, false);
    }

    fn emitRoundShr(self: *LiftState, src: Val, z: u2, signed: bool, sh: u8) Val {
        const s = self.ir.append(.{
            .op = .vshift_imm,
            .ty = .v128,
            .aux = @as(u8, z) | (@as(u8, if (signed) 2 else 1) << 2),
            .a = src,
            .aux16 = sh,
        });
        const rbit_src = if (sh > 1) self.ir.append(.{
            .op = .vshift_imm,
            .ty = .v128,
            .aux = @as(u8, z) | (1 << 2),
            .a = src,
            .aux16 = sh - 1,
        }) else src;
        const one = self.emitVConst64(c.replicate(1, @as(u7, 8) << z), true);
        const rbit = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 0, .a = rbit_src, .b = one });
        return self.ir.append(.{ .op = .vint_bin, .ty = .v128, .aux = @as(u8, z), .a = s, .b = rbit });
    }

    fn emitPairOperands(self: *LiftState, v: vec.V) struct { ev: Val, od: Val } {
        const esz: u8 = @as(u8, 1) << v.size;
        const lanes: u8 = (if (v.q) @as(u8, 16) else 8) / esz;
        var idx_ev: [16]u8 = undefined;
        var idx_od: [16]u8 = undefined;
        for (0..16) |i| {
            const lane: u8 = @intCast((i / esz) % lanes);
            const byte: u8 = @intCast(i % esz);
            const base_ev: u8 = if (lane < lanes / 2)
                (2 * lane) * esz
            else
                16 + (2 * (lane - lanes / 2)) * esz;
            const base_od: u8 = if (lane < lanes / 2)
                (2 * lane + 1) * esz
            else
                16 + (2 * (lane - lanes / 2) + 1) * esz;
            idx_ev[i] = base_ev + byte;
            idx_od[i] = base_od + byte;
        }
        const vn = self.emitGetV(v.n);
        const vm = self.emitGetV(v.m);
        return .{
            .ev = self.emitVShuffle(vn, vm, idx_ev, false),
            .od = self.emitVShuffle(vn, vm, idx_od, false),
        };
    }

    fn isExtUnsigned(code: u16) bool {
        return switch (code) {
            0x89, 0x8a, 0xa9, 0xaa, 0xc9, 0xca, // op_ext unsigned
            0x9e, 0x9f, 0xbe, 0xbf, 0xde, 0xdf, // op_extmul unsigned
            => true,
            else => false,
        };
    }

    fn isSubCode(code: u16) bool {
        return switch (code) {
            0x71, 0x91, 0xb1, 0xd1 => true,
            else => false,
        };
    }

    fn isShrUCode(code: u16) bool {
        return switch (code) {
            0x6d, 0x8d, 0xad, 0xcd => true,
            else => false,
        };
    }

    /// Wave 1 + 2 + 3 direct IR lifter for `KWIR` (`self.for_wire == true`).
    /// Returns `true` when `o` was lifted into first-class IR ops (eliminating
    /// `legacy_op` and hand-backs for V-mem, SVC, Scalar FP, AdvSIMD, and LSE).
    fn tryLiftWireOp(self: *LiftState, o: Op, k: usize) bool {
        // ---- Wave 1A: V-register loads & stores (`mem` family) ----
        switch (o.h) {
            .ldr_v => {
                if (o.d > 3 or o.e > 2) return false;
                const is_reg = o.e == 2;
                const wb = o.e == 1;
                const old_b = if (wb) self.getX(o.b) else no_val;
                const va = if (is_reg)
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.op2_64(o.c, o.f, o.g, o.imm))
                else if (wb)
                    (if (o.f != 0 and o.imm != 0) self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm)) else old_b)
                else if (o.b == O.zr)
                    (if (self.e.pic_pc) self.ir.pcRel(o.imm -% self.e.pc_base) else self.ir.k64(o.imm))
                else if (o.imm == 0)
                    self.getX(o.b)
                else
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));
                self.flushRegs();
                const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                const v_ld = self.ir.append(.{
                    .op = .mem_load_v,
                    .ty = .v128,
                    .fl = .{ .side_fx = true },
                    .aux = @intCast(k),
                    .a = va,
                    .b = lazy_f,
                    .aux16 = o.d,
                });
                if (wb and o.imm != 0) {
                    const new_b = if (o.f != 0) va else self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm));
                    self.setX(o.b, new_b);
                }
                self.emitSetV(vRegOf(o.a), v_ld);
                return true;
            },
            .ldr_q_i, .ldr_q_w, .ldr_q_r => {
                const is_reg = o.h == .ldr_q_r;
                const wb = o.h == .ldr_q_w;
                const old_b = if (wb) self.getX(o.b) else no_val;
                const va = if (is_reg)
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.op2_64(o.c, o.e, o.f, o.imm))
                else if (wb)
                    (if (o.f != 0 and o.imm != 0) self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm)) else old_b)
                else if (o.b == O.zr)
                    (if (self.e.pic_pc) self.ir.pcRel(o.imm -% self.e.pc_base) else self.ir.k64(o.imm))
                else if (o.imm == 0)
                    self.getX(o.b)
                else
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));
                self.flushRegs();
                const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                const v_ld = self.ir.append(.{
                    .op = .mem_load_v,
                    .ty = .v128,
                    .fl = .{ .side_fx = true },
                    .aux = @intCast(k),
                    .a = va,
                    .b = lazy_f,
                    .aux16 = 4, // 16B
                });
                if (wb and o.imm != 0) {
                    const new_b = if (o.f != 0) va else self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm));
                    self.setX(o.b, new_b);
                }
                self.emitSetV(vRegOf(o.a), v_ld);
                return true;
            },
            .str_q_i, .str_q_w, .str_q_r, .str8_i, .str16_i, .str32_i, .str64_i, .str8_r, .str16_r, .str32_r, .str64_r, .str8_w, .str16_w, .str32_w, .str64_w => {
                if (!cm.isV(o.a)) return false;
                const sz_log2: u16 = switch (o.h) {
                    .str8_i, .str8_r, .str8_w => 0,
                    .str16_i, .str16_r, .str16_w => 1,
                    .str32_i, .str32_r, .str32_w => 2,
                    .str64_i, .str64_r, .str64_w => 3,
                    else => 4,
                };
                const is_reg = o.h == .str_q_r or o.h == .str8_r or o.h == .str16_r or o.h == .str32_r or o.h == .str64_r;
                const wb = o.h == .str_q_w or o.h == .str8_w or o.h == .str16_w or o.h == .str32_w or o.h == .str64_w;
                const store_v = self.emitGetV(vRegOf(o.a));
                const old_b = if (wb) self.getX(o.b) else no_val;
                const va = if (is_reg)
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.op2_64(o.c, o.e, o.f, o.imm))
                else if (wb)
                    (if (o.f != 0 and o.imm != 0) self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm)) else old_b)
                else if (o.b == O.zr)
                    (if (self.e.pic_pc) self.ir.pcRel(o.imm -% self.e.pc_base) else self.ir.k64(o.imm))
                else if (o.imm == 0)
                    self.getX(o.b)
                else
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));
                self.flushRegs();
                const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                _ = self.ir.append(.{
                    .op = .mem_store_v,
                    .ty = .void,
                    .fl = .{ .side_fx = true },
                    .aux = @intCast(k),
                    .a = va,
                    .b = store_v,
                    .c = lazy_f,
                    .aux16 = sz_log2,
                });
                if (wb and o.imm != 0) {
                    const new_b = if (o.f != 0) va else self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm));
                    self.setX(o.b, new_b);
                }
                return true;
            },
            .ldp_q, .ldp_q_w => {
                const wb = o.h == .ldp_q_w;
                const pre = wb and o.e != 0;
                const old_b = if (wb) self.getX(o.b) else no_val;
                const va = if (wb)
                    (if (pre and o.imm != 0) self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm)) else old_b)
                else if (o.imm == 0)
                    self.getX(o.b)
                else
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));
                self.flushRegs();
                const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                const v_lo = self.ir.append(.{
                    .op = .mem_load_v,
                    .ty = .v128,
                    .fl = .{ .side_fx = true },
                    .aux = @intCast(k),
                    .a = va,
                    .b = lazy_f,
                    .aux16 = 4 | ir_mod.mem_pair_lo,
                });
                const v_hi = self.ir.append(.{
                    .op = .mem_load_v,
                    .ty = .v128,
                    .fl = .{ .side_fx = true, .sub = true },
                    .aux = @intCast(k),
                    .a = no_val,
                    .b = no_val,
                    .aux16 = 4 | ir_mod.mem_pair_hi,
                });
                if (wb and o.imm != 0) {
                    const new_b = if (pre) va else self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm));
                    self.setX(o.b, new_b);
                }
                self.emitSetV(vRegOf(o.a), v_lo);
                self.emitSetV(vRegOf(o.c), v_hi);
                return true;
            },
            .stp_q, .stp_q_w, .stp32, .stp64, .stp32_w, .stp64_w => {
                if (!cm.isV(o.a) or !cm.isV(o.c)) return false;
                const sz_log2: u16 = switch (o.h) {
                    .stp32, .stp32_w => 2,
                    .stp64, .stp64_w => 3,
                    else => 4,
                };
                const wb = o.h == .stp_q_w or o.h == .stp32_w or o.h == .stp64_w;
                const pre = wb and o.e != 0;
                const v_lo = self.emitGetV(vRegOf(o.a));
                const v_hi = self.emitGetV(vRegOf(o.c));
                const old_b = if (wb) self.getX(o.b) else no_val;
                const va = if (wb)
                    (if (pre and o.imm != 0) self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm)) else old_b)
                else if (o.imm == 0)
                    self.getX(o.b)
                else
                    self.ir.bin(.add64, .i64, self.getX(o.b), self.ir.k64(o.imm));
                self.flushRegs();
                const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                _ = self.ir.append(.{
                    .op = .mem_store_v,
                    .ty = .void,
                    .fl = .{ .side_fx = true },
                    .aux = @intCast(k),
                    .a = va,
                    .b = v_lo,
                    .c = lazy_f,
                    .aux16 = sz_log2 | ir_mod.mem_pair_lo,
                });
                _ = self.ir.append(.{
                    .op = .mem_store_v,
                    .ty = .void,
                    .fl = .{ .side_fx = true, .sub = true },
                    .aux = @intCast(k),
                    .a = no_val,
                    .b = v_hi,
                    .c = no_val,
                    .aux16 = sz_log2 | ir_mod.mem_pair_hi,
                });
                if (wb and o.imm != 0) {
                    const new_b = if (pre) va else self.ir.bin(.add64, .i64, old_b, self.ir.k64(o.imm));
                    self.setX(o.b, new_b);
                }
                return true;
            },
            else => {},
        }

        if (jit.family(o.h) != .none) return false;
        const raw = o.aux();

        // ---- Wave 1B: `gen.Fast` (SVC, FMOV, MOVI, DUP, Logic, Scalar FP) ----
        if (gen.decode(raw)) |f| {
            switch (f.kind) {
                .svc => {
                    self.flushRegs();
                    const live_f = if (self.flags_dirty) self.cur_flags else no_val;
                    _ = self.ir.append(.{
                        .op = .term_svc,
                        .ty = .void,
                        .fl = .{ .side_fx = true },
                        .aux = @intCast(k),
                        .b = live_f,
                    });
                    self.flags_dirty = false;
                    return true;
                },
                .mrs_k => {
                    if (f.d != 31) self.setX(f.d, self.ir.k64(f.k));
                    return true;
                },
                .mrs_nzcv => {
                    if (f.d != 31) {
                        const nz = if (self.flags_dirty)
                            self.ir.un(.pack_nzcv, .i64, self.cur_flags)
                        else
                            self.ir.getNzcv();
                        self.setX(f.d, nz);
                    }
                    return true;
                },
                .to_x => {
                    if (f.d != 31) {
                        const vv = self.emitGetV(f.n);
                        var x = self.ir.append(.{ .op = .vextract64, .ty = .i64, .aux = f.h, .a = vv });
                        if (f.shift != 0) x = self.ir.bin(.shr_u64, .i64, x, self.ir.k64(f.shift));
                        if (f.mask != u64_all) x = self.ir.bin(.and64, .i64, x, self.ir.k64(f.mask));
                        self.setX(f.d, x);
                    }
                    return true;
                },
                .from_x => {
                    var x = if (f.n == 31) self.ir.k64(0) else self.getX(f.n);
                    if (f.mask != u64_all) x = self.ir.bin(.and64, .i64, x, self.ir.k64(f.mask));
                    const z = self.ir.append(.{ .op = .vconst_splat64, .ty = .v128, .aux = 1, .aux16 = self.ir.addImm(0) });
                    const r = self.ir.append(.{ .op = .vins64, .ty = .v128, .aux = 0, .a = z, .b = x });
                    self.emitSetV(f.d, r);
                    return true;
                },
                .ins64 => {
                    const dst = self.emitGetV(f.d);
                    const x = if (f.n == 31) self.ir.k64(0) else self.getX(f.n);
                    const r = self.ir.append(.{ .op = .vins64, .ty = .v128, .aux = f.h, .a = dst, .b = x });
                    self.emitSetV(f.d, r);
                    return true;
                },
                .movi => {
                    const idx = self.ir.addImm(f.k);
                    const r = self.ir.append(.{
                        .op = .vconst_splat64,
                        .ty = .v128,
                        .aux = @intFromBool(f.q),
                        .aux16 = idx,
                    });
                    self.emitSetV(f.d, r);
                    return true;
                },
                .logic => {
                    const a = self.emitGetV(f.n);
                    const b = self.emitGetV(f.m);
                    var r = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = f.op, .a = a, .b = b });
                    if (!f.q) r = self.ir.un(.vzero_hi, .v128, r);
                    self.emitSetV(f.d, r);
                    return true;
                },
                .dup => {
                    const sz: u8 = if (f.mask == 0xff) 0 else if (f.mask == 0xffff) 1 else if (f.mask == 0xffff_ffff) 2 else 3;
                    const x = if (f.n == 31) self.ir.k64(0) else self.getX(f.n);
                    const r = self.ir.append(.{
                        .op = .vdup_x,
                        .ty = .v128,
                        .aux = sz | (if (f.q) @as(u8, 16) else 0),
                        .a = x,
                    });
                    self.emitSetV(f.d, r);
                    return true;
                },
                .fmov1 => {
                    const is_f32 = f.h == 0;
                    const src = self.emitGetF(f.n, is_f32);
                    const res = switch (f.op) {
                        0 => src, // FMOV
                        1 => self.ir.append(.{ .op = .fabs, .ty = if (is_f32) .f32 else .f64, .fl = .{ .w32 = is_f32 }, .a = src }),
                        2 => self.ir.append(.{ .op = .fneg, .ty = if (is_f32) .f32 else .f64, .fl = .{ .w32 = is_f32 }, .a = src }),
                        else => return false,
                    };
                    self.emitSetF(f.d, res, is_f32);
                    return true;
                },
                .fimm => {
                    const is_f32 = f.h == 0;
                    const bits_v = if (is_f32) self.ir.k32(@bitCast(@as(u32, @truncate(f.k)))) else self.ir.k64(f.k);
                    const fv = self.ir.append(.{
                        .op = .bitcast_i_f,
                        .ty = if (is_f32) .f32 else .f64,
                        .fl = .{ .w32 = is_f32 },
                        .a = bits_v,
                    });
                    self.emitSetF(f.d, fv, is_f32);
                    return true;
                },
                .fcsel => {
                    const is_f32 = f.h == 0;
                    const cond = self.ir.append(.{
                        .op = .test_cond,
                        .ty = .i32,
                        .a = self.getFlags(),
                        .aux16 = @intCast(f.k),
                    });
                    const a = self.emitGetF(f.n, is_f32);
                    const b = self.emitGetF(f.m, is_f32);
                    const r = self.ir.append(.{
                        .op = .fsel,
                        .ty = if (is_f32) .f32 else .f64,
                        .fl = .{ .w32 = is_f32 },
                        .a = a,
                        .b = b,
                        .c = cond,
                    });
                    self.emitSetF(f.d, r, is_f32);
                    return true;
                },
                // Scalar FP arithmetic, conversions, and compares: bare native FP under
                // `--fast-fp`; in default exact mode (`!self.e.fast_fp`), set `fl.side_fx`,
                // record guest `op_k` in `aux16`, and flush prior X/NZCV state so
                // `kwemu-clif` can emit ARMv8 bit-exact FPCR/FPSR guards and hand back at `op_k`.
                .farith => {
                    const is_f32 = f.h == 0;
                    const ty: ir_mod.Ty = if (is_f32) .f32 else .f64;
                    const op: ir_mod.Op = switch (f.op) {
                        0 => .fmul,
                        1 => .fdiv,
                        2 => .fadd,
                        3 => .fsub,
                        else => return false,
                    };
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const a = self.emitGetF(f.n, is_f32);
                    const b = self.emitGetF(f.m, is_f32);
                    var r = self.ir.append(.{
                        .op = op,
                        .ty = ty,
                        .fl = .{ .side_fx = exact, .w32 = is_f32 },
                        .a = a,
                        .b = b,
                        .aux16 = @intCast(k),
                    });
                    if (f.neg) r = self.ir.append(.{ .op = .fneg, .ty = ty, .fl = .{ .w32 = is_f32 }, .a = r });
                    self.emitSetF(f.d, r, is_f32);
                    return true;
                },
                .fsqrt => {
                    const is_f32 = f.h == 0;
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const a = self.emitGetF(f.n, is_f32);
                    const r = self.ir.append(.{
                        .op = .fsqrt,
                        .ty = if (is_f32) .f32 else .f64,
                        .fl = .{ .side_fx = exact, .w32 = is_f32 },
                        .a = a,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetF(f.d, r, is_f32);
                    return true;
                },
                .fmadd => {
                    const is_f32 = f.h == 0;
                    const ty: ir_mod.Ty = if (is_f32) .f32 else .f64;
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    var n_v = self.emitGetF(f.n, is_f32);
                    const m_v = self.emitGetF(f.m, is_f32);
                    var a_v = self.emitGetF(f.a, is_f32);
                    // op: 0 FMADD (a + n*m), 1 FMSUB (a - n*m), 2 FNMADD (-a - n*m), 3 FNMSUB (-a + n*m)
                    if (f.op == 1 or f.op == 2) n_v = self.ir.append(.{ .op = .fneg, .ty = ty, .fl = .{ .w32 = is_f32 }, .a = n_v });
                    if (f.op == 2 or f.op == 3) a_v = self.ir.append(.{ .op = .fneg, .ty = ty, .fl = .{ .w32 = is_f32 }, .a = a_v });
                    const r = self.ir.append(.{
                        .op = .fma,
                        .ty = ty,
                        .fl = .{ .side_fx = exact, .w32 = is_f32 },
                        .a = n_v,
                        .b = m_v,
                        .c = a_v,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetF(f.d, r, is_f32);
                    return true;
                },
                .fcvt => {
                    const to_f32 = f.h == 1;
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const src = self.emitGetF(f.n, !to_f32);
                    const r = self.ir.append(.{
                        .op = .fcvt,
                        .ty = if (to_f32) .f32 else .f64,
                        .fl = .{ .side_fx = exact, .w32 = to_f32 },
                        .a = src,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetF(f.d, r, to_f32);
                    return true;
                },
                .cvtf => if (!f.vr and f.fbits == 0) {
                    const is_f32 = f.h == 0;
                    // SCVTF/UCVTF Dd, Wn (32-bit int -> f64) is unconditionally exact
                    // under every FPCR/FPSR and never raises flags or hands back.
                    const exact = !self.e.fast_fp and (is_f32 or f.q);
                    const src = if (f.n == 31) self.ir.k64(0) else self.getX(f.n);
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const r = self.ir.append(.{
                        .op = .fcvt_from_int,
                        .ty = if (is_f32) .f32 else .f64,
                        .fl = .{ .side_fx = exact, .w32 = is_f32, .signed = f.op == 0 },
                        .aux = @intFromBool(!f.q),
                        .a = src,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetF(f.d, r, is_f32);
                    return true;
                },
                .cvtz => if (!f.vr and f.fbits == 0) {
                    const is_f32 = f.h == 0;
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const src = self.emitGetF(f.n, is_f32);
                    const r = self.ir.append(.{
                        .op = .fcvt_to_int,
                        .ty = .i64,
                        .fl = .{ .side_fx = exact, .w32 = is_f32, .signed = f.op == 0 },
                        .aux = @intFromBool(!f.q),
                        .a = src,
                        .aux16 = @intCast(k),
                    });
                    if (f.d != 31) self.setX(f.d, r);
                    return true;
                },
                .fcmp => {
                    const is_f32 = f.h == 0;
                    const exact = !self.e.fast_fp;
                    if (exact) self.flushRegs();
                    const a = self.emitGetF(f.n, is_f32);
                    const b = if (f.zero) blk: {
                        const z = if (is_f32) self.ir.k32(0) else self.ir.k64(0);
                        break :blk self.ir.append(.{ .op = .bitcast_i_f, .ty = if (is_f32) .f32 else .f64, .fl = .{ .w32 = is_f32 }, .a = z });
                    } else self.emitGetF(f.m, is_f32);
                    const fl = self.ir.append(.{
                        .op = .flags_fcmp,
                        .ty = .flags,
                        .fl = .{ .side_fx = exact, .w32 = is_f32, .signed = f.op == 1, .sub = f.zero },
                        .aux = f.op,
                        .a = a,
                        .b = b,
                        .aux16 = @intCast(k),
                    });
                    self.setFlags(fl);
                    return true;
                },
                else => {},
            }
            return false;
        }

        // ---- Wave 2: AdvSIMD `v128` (`vec.V`) ----
        if (vec.decode(raw)) |v| {
            if (!vec.enabled(self.e, v)) return false;
            switch (v.k) {
                // ---- Group 1: Common Integer Vector / Move / Permute / Compare / Shift / Reduction / Dot ----
                .bsl => {
                    const vd = self.emitGetV(v.d);
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetV(v.m);
                    var r = switch (v.x) {
                        0 => self.ir.tri(.vbsl, .v128, vd, vn, vm), // BSL: (Vd & Vn) | (~Vd & Vm)
                        1 => self.ir.tri(.vbsl, .v128, vm, vn, vd), // BIT: (Vm & Vn) | (~Vm & Vd)
                        2 => self.ir.tri(.vbsl, .v128, vm, vd, vn), // BIF: (~Vm & Vn) | (Vm & Vd)
                        else => return false,
                    };
                    if (!v.q) r = self.ir.un(.vzero_hi, .v128, r);
                    self.emitSetV(v.d, r);
                    return true;
                },
                .immlog => {
                    const vd = self.emitGetV(v.d);
                    const kv = self.emitVConst64(v.imm, true);
                    var r = self.ir.append(.{
                        .op = .vbit_bin,
                        .ty = .v128,
                        .aux = if (v.x == 1) 1 else 2, // 1=BIC, 2=ORR
                        .a = vd,
                        .b = kv,
                    });
                    if (!v.q) r = self.ir.un(.vzero_hi, .v128, r);
                    self.emitSetV(v.d, r);
                    return true;
                },
                .smov => {
                    if (v.d == 31) return true; // XZR/WZR
                    const elem: u8 = switch (v.code) {
                        0x15 => 0, // i8x16_extract_s
                        0x18 => 1, // i16x8_extract_s
                        0x1b => 2, // i32x4_extract
                        else => return false,
                    };
                    const vn = self.emitGetV(v.n);
                    const r = self.ir.append(.{
                        .op = .vextract_lane,
                        .ty = .i64,
                        .fl = .{ .signed = true, .w32 = (v.x == 0) },
                        .aux = elem | (v.sh << 2),
                        .a = vn,
                    });
                    self.setX(v.d, r);
                    return true;
                },
                .insx => {
                    const elem: u8 = switch (v.code) {
                        0x17 => 0, // i8x16_replace
                        0x1a => 1, // i16x8_replace
                        0x1c => 2, // i32x4_replace
                        else => return false,
                    };
                    const vd = self.emitGetV(v.d);
                    const x = if (v.n == 31) self.ir.k64(0) else self.getX(v.n);
                    const r = self.ir.append(.{
                        .op = .vins_lane,
                        .ty = .v128,
                        .aux = elem | (v.sh << 2),
                        .a = vd,
                        .b = x,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .un => {
                    const vn = self.emitGetV(v.n);
                    switch (v.code) {
                        0 => { // NOT / MVN
                            var r = self.ir.un(.vnot, .v128, vn);
                            if (!v.q) r = self.ir.un(.vzero_hi, .v128, r);
                            self.emitSetV(v.d, r);
                            return true;
                        },
                        0x60, 0x80, 0xa0, 0xc0 => { // ABS
                            const r = self.ir.append(.{
                                .op = .vint_un,
                                .ty = .v128,
                                .fl = .{ .w32 = !v.q },
                                .aux = @as(u8, v.size) | (0 << 2),
                                .a = vn,
                            });
                            self.emitSetV(v.d, r);
                            return true;
                        },
                        0x61, 0x81, 0xa1, 0xc1 => { // NEG
                            const r = self.ir.append(.{
                                .op = .vint_un,
                                .ty = .v128,
                                .fl = .{ .w32 = !v.q },
                                .aux = @as(u8, v.size) | (1 << 2),
                                .a = vn,
                            });
                            self.emitSetV(v.d, r);
                            return true;
                        },
                        0x62 => { // CNT (i8x16.popcnt)
                            const r = self.ir.append(.{
                                .op = .vint_un,
                                .ty = .v128,
                                .fl = .{ .w32 = !v.q },
                                .aux = 0 | (2 << 2),
                                .a = vn,
                            });
                            self.emitSetV(v.d, r);
                            return true;
                        },
                        cm.S.f32x4_abs, cm.S.f64x2_abs => { // FABS (pure bitwise, always exact)
                            const mask: u64 = if (v.code == cm.S.f64x2_abs) 0x7fff_ffff_ffff_ffff else 0x7fff_ffff_7fff_ffff;
                            var r = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 0, .a = vn, .b = self.emitVConst64(mask, true) });
                            if (!v.q) r = self.ir.un(.vzero_hi, .v128, r);
                            self.emitSetV(v.d, r);
                            return true;
                        },
                        cm.S.f32x4_neg, cm.S.f64x2_neg => { // FNEG (pure bitwise, always exact)
                            const mask: u64 = if (v.code == cm.S.f64x2_neg) 0x8000_0000_0000_0000 else 0x8000_0000_8000_0000;
                            var r = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 4, .a = vn, .b = self.emitVConst64(mask, true) });
                            if (!v.q) r = self.ir.un(.vzero_hi, .v128, r);
                            self.emitSetV(v.d, r);
                            return true;
                        },
                        else => return false,
                    }
                },
                .clz => {
                    const vn = self.emitGetV(v.n);
                    const subop: u8 = if (v.x == 1) 5 else 4; // 4=clz, 5=cls
                    const r = self.ir.append(.{
                        .op = .vint_un,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (subop << 2),
                        .a = vn,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .rbit => {
                    const vn = self.emitGetV(v.n);
                    const r = self.ir.append(.{
                        .op = .vint_un,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = 0 | (3 << 2),
                        .a = vn,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .pmul => {
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetV(v.m);
                    const r = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = 0 | (17 << 2), // pmul8
                        .a = vn,
                        .b = vm,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .bin => {
                    const subop: u8 = switch (v.code) {
                        0x6e, 0x8e, 0xae, 0xce => 0, // add
                        0x71, 0x91, 0xb1, 0xd1 => 1, // sub
                        0x95, 0xb5 => 2, // mul (16/32)
                        0x76, 0x96, 0xb6 => 3, // smin
                        0x78, 0x98, 0xb8 => 4, // smax
                        0x77, 0x97, 0xb7 => 5, // umin
                        0x79, 0x99, 0xb9 => 6, // umax
                        0x23, 0x2d, 0x37, 0xd6 => 7, // cmpeq
                        0x27, 0x31, 0x3b, 0xd9 => 8, // cmpgt_s
                        0x28, 0x32, 0x3c => 9, // cmpgt_u
                        0x2b, 0x35, 0x3f, 0xdb => 10, // cmpge_s
                        0x2c, 0x36, 0x40 => 11, // cmpge_u
                        0x7b, 0x9b => 16, // avgr_u (URHADD B, H)
                        else => return false,
                    };
                    const a = self.emitGetV(v.n);
                    const b = self.emitGetVM(v);
                    const r = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (subop << 2),
                        .a = a,
                        .b = b,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .mla => {
                    const vd = self.emitGetV(v.d);
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetVM(v);
                    const prod = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .aux = @as(u8, v.size) | (2 << 2), // mul
                        .a = vn,
                        .b = vm,
                    });
                    const acc_subop: u8 = if (isSubCode(v.code2)) 1 else 0;
                    const r = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (acc_subop << 2),
                        .a = vd,
                        .b = prod,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .mul8 => {
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetV(v.m);
                    const p_lo = self.ir.append(.{
                        .op = .vextmul,
                        .ty = .v128,
                        .aux = 0 | (0 << 2) | (1 << 3), // narrow=B, lo, unsigned
                        .a = vn,
                        .b = vm,
                    });
                    const p_hi = self.ir.append(.{
                        .op = .vextmul,
                        .ty = .v128,
                        .aux = 0 | (1 << 2) | (1 << 3), // narrow=B, hi, unsigned
                        .a = vn,
                        .b = vm,
                    });
                    const prod = self.emitVShuffle(
                        p_lo,
                        p_hi,
                        .{ 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30 },
                        v.x == 0 and !v.q,
                    );
                    const r = if (v.x == 0) prod else blk: {
                        const vd = self.emitGetV(v.d);
                        break :blk self.ir.append(.{
                            .op = .vint_bin,
                            .ty = .v128,
                            .fl = .{ .w32 = !v.q },
                            .aux = 0 | (@as(u8, if (v.x == 2) 1 else 0) << 2),
                            .a = vd,
                            .b = prod,
                        });
                    };
                    self.emitSetV(v.d, r);
                    return true;
                },
                .cmz => {
                    const subop: u8 = switch (v.code) {
                        0x23, 0x2d, 0x37, 0xd6 => 7, // cmpeq #0
                        0x27, 0x31, 0x3b, 0xd9 => 8, // cmpgt_s #0
                        0x2b, 0x35, 0x3f, 0xdb => 10, // cmpge_s #0
                        0x25, 0x2f, 0x39, 0xd8 => 13, // cmplt_s #0
                        0x29, 0x33, 0x3d, 0xda => 14, // cmple_s #0
                        else => return false,
                    };
                    const vn = self.emitGetV(v.n);
                    const z = self.emitVConst64(0, true);
                    const r = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (subop << 2),
                        .a = vn,
                        .b = z,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .cmtst => {
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetV(v.m);
                    const masked = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 0, .a = vn, .b = vm });
                    const z = self.emitVConst64(0, true);
                    const r = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (12 << 2), // cmpne
                        .a = masked,
                        .b = z,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .cmhu64 => {
                    const sign = self.emitVConst64(@as(u64, 1) << 63, true);
                    const a = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 4, .a = self.emitGetV(v.n), .b = sign });
                    const b = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 4, .a = self.emitGetV(v.m), .b = sign });
                    const r = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = 3 | (@as(u8, if (v.x == 1) 10 else 8) << 2), // ge_s / gt_s on sign-flipped i64x2
                        .a = a,
                        .b = b,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .shuf => {
                    const a, const b = switch (v.x) {
                        0 => .{ self.emitGetV(v.n), self.emitGetV(v.m) },
                        1 => blk: {
                            const vn = self.emitGetV(v.n);
                            break :blk .{ vn, vn };
                        },
                        2 => .{ self.emitGetV(v.d), self.emitGetV(v.n) },
                        else => .{ self.emitGetV(v.n), self.emitVConst64(0, true) },
                    };
                    const r = self.emitVShuffle(a, b, v.idx, !v.q);
                    self.emitSetV(v.d, r);
                    return true;
                },
                .tbl => {
                    const vm = self.emitGetV(v.m);
                    var acc: Val = no_val;
                    for (0..v.sh) |j| {
                        const tbl_reg = self.emitGetV(@intCast((v.n + j) & 31));
                        const idx_v = if (j == 0) vm else blk: {
                            const off_k = self.emitVConst64(c.replicate(16 * @as(u64, @intCast(j)), 8), true);
                            break :blk self.ir.append(.{ .op = .vint_bin, .ty = .v128, .aux = 0 | (1 << 2), .a = vm, .b = off_k });
                        };
                        const part = self.ir.append(.{
                            .op = .vswizzle,
                            .ty = .v128,
                            .fl = .{ .w32 = (v.sh == 1 and v.x == 0 and !v.q) },
                            .a = tbl_reg,
                            .b = idx_v,
                        });
                        acc = if (j == 0) part else self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 2, .a = acc, .b = part });
                    }
                    if (v.x == 1) { // TBX: preserve Vd lanes where index >= 16 * v.sh
                        const vd = self.emitGetV(v.d);
                        const lim_k = self.emitVConst64(c.replicate(16 * @as(u64, v.sh), 8), true);
                        const in_range = self.ir.append(.{
                            .op = .vint_bin,
                            .ty = .v128,
                            .aux = 0 | (15 << 2), // cmplt_u on I8X16
                            .a = vm,
                            .b = lim_k,
                        });
                        acc = self.ir.tri(.vbsl, .v128, in_range, acc, vd);
                    }
                    if (!v.q and !(v.sh == 1 and v.x == 0)) acc = self.ir.un(.vzero_hi, .v128, acc);
                    self.emitSetV(v.d, acc);
                    return true;
                },
                .shift => {
                    if (v.x == 1) {
                        self.emitSetV(v.d, self.emitVConst64(0, true));
                        return true;
                    }
                    const kind: u8 = switch (v.code) {
                        0x6b, 0x8b, 0xab, 0xcb => 0, // shl
                        0x6d, 0x8d, 0xad, 0xcd => 1, // ushr
                        0x6c, 0x8c, 0xac, 0xcc => 2, // sshr
                        else => return false,
                    };
                    const a = self.emitGetV(v.n);
                    const r = self.ir.append(.{
                        .op = .vshift_imm,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (kind << 2),
                        .a = a,
                        .aux16 = v.sh,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .sra => {
                    const vd = self.emitGetV(v.d);
                    if (v.x == 1) {
                        self.emitSetV(v.d, if (v.q) vd else self.ir.un(.vzero_hi, .v128, vd));
                        return true;
                    }
                    const kind: u8 = if (isShrUCode(v.code)) 1 else 2;
                    const sh = self.ir.append(.{
                        .op = .vshift_imm,
                        .ty = .v128,
                        .aux = @as(u8, v.size) | (kind << 2),
                        .a = self.emitGetV(v.n),
                        .aux16 = v.sh,
                    });
                    const r = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (0 << 2),
                        .a = vd,
                        .b = sh,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .ins_shift => {
                    const vd = self.emitGetV(v.d);
                    if (v.x == 1) {
                        self.emitSetV(v.d, if (v.q) vd else self.ir.un(.vzero_hi, .v128, vd));
                        return true;
                    }
                    const kind: u8 = if (isShrUCode(v.code)) 1 else 0; // SRI=ushr, SLI=shl
                    const vn = self.emitGetV(v.n);
                    const shifted = if (v.sh == 0) vn else self.ir.append(.{
                        .op = .vshift_imm,
                        .ty = .v128,
                        .aux = @as(u8, v.size) | (kind << 2),
                        .a = vn,
                        .aux16 = v.sh,
                    });
                    const mask = self.emitVConst64(v.imm, true);
                    var r = self.ir.tri(.vbsl, .v128, mask, shifted, vd);
                    if (!v.q) r = self.ir.un(.vzero_hi, .v128, r);
                    self.emitSetV(v.d, r);
                    return true;
                },
                .rshr, .rsra => {
                    const vn = self.emitGetV(v.n);
                    const shifted = self.emitRoundShr(vn, v.size, !isShrUCode(v.code), v.sh);
                    var r = if (v.k == .rsra)
                        self.ir.append(.{
                            .op = .vint_bin,
                            .ty = .v128,
                            .fl = .{ .w32 = !v.q },
                            .aux = @as(u8, v.size) | (0 << 2),
                            .a = self.emitGetV(v.d),
                            .b = shifted,
                        })
                    else if (!v.q)
                        self.ir.un(.vzero_hi, .v128, shifted)
                    else
                        shifted;
                    _ = &r;
                    self.emitSetV(v.d, r);
                    return true;
                },
                .shll => {
                    const vn = self.emitGetV(v.n);
                    const uns: u8 = @intFromBool(isExtUnsigned(v.code));
                    var r = self.ir.append(.{
                        .op = .vwiden,
                        .ty = .v128,
                        .aux = @as(u8, v.size) | (@as(u8, @intFromBool(v.q)) << 2) | (uns << 3),
                        .a = vn,
                    });
                    if (v.sh != 0) {
                        r = self.ir.append(.{
                            .op = .vshift_imm,
                            .ty = .v128,
                            .aux = @as(u8, v.size + 1) | (0 << 2), // shl wide
                            .a = r,
                            .aux16 = v.sh,
                        });
                    }
                    self.emitSetV(v.d, r);
                    return true;
                },
                .narrow, .rshrn => {
                    const vn = self.emitGetV(v.n);
                    const wide = if (v.k == .rshrn)
                        self.emitRoundShr(vn, v.size + 1, false, v.sh)
                    else if (v.sh != 0)
                        self.ir.append(.{
                            .op = .vshift_imm,
                            .ty = .v128,
                            .aux = @as(u8, v.size + 1) | (1 << 2), // ushr wide
                            .a = vn,
                            .aux16 = v.sh,
                        })
                    else
                        vn;
                    const r = if (v.q)
                        self.emitVShuffle(self.emitGetV(v.d), wide, v.idx, false)
                    else
                        self.emitVShuffle(wide, wide, v.idx, true);
                    self.emitSetV(v.d, r);
                    return true;
                },
                .hnarrow => {
                    const subop: u8 = if (isSubCode(v.code)) 1 else 0;
                    var wide = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .aux = @as(u8, v.size + 1) | (subop << 2),
                        .a = self.emitGetV(v.n),
                        .b = self.emitGetV(v.m),
                    });
                    if (v.x == 1) {
                        const rk = self.emitVConst64(v.imm, true);
                        wide = self.ir.append(.{
                            .op = .vint_bin,
                            .ty = .v128,
                            .aux = @as(u8, v.size + 1) | (0 << 2),
                            .a = wide,
                            .b = rk,
                        });
                    }
                    const r = if (v.q)
                        self.emitVShuffle(self.emitGetV(v.d), wide, v.idx, false)
                    else
                        self.emitVShuffle(wide, wide, v.idx, true);
                    self.emitSetV(v.d, r);
                    return true;
                },
                .shlreg, .shlreg_bh, .rshlreg => {
                    const signed: u8 = v.x & 1;
                    const round: u8 = if (v.k == .rshlreg) 1 else if (v.k == .shlreg_bh) ((v.x >> 1) & 1) else 0;
                    const r = self.ir.append(.{
                        .op = .vshl_reg,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (signed << 2) | (round << 3),
                        .a = self.emitGetV(v.n),
                        .b = self.emitGetV(v.m),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .across => {
                    const kind: u8 = switch (v.code) {
                        0x6e, 0x8e, 0xae => 0, // addv
                        0x78, 0x98, 0xb8 => 1, // smaxv
                        0x76, 0x96, 0xb6 => 2, // sminv
                        0x79, 0x99, 0xb9 => 3, // umaxv
                        0x77, 0x97, 0xb7 => 4, // uminv
                        else => return false,
                    };
                    const r = self.ir.append(.{
                        .op = .vacross,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (kind << 2),
                        .a = self.emitGetV(v.n),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .addlv => {
                    const kind: u8 = if (v.x != 0) 5 else 6; // 5=saddlv, 6=uaddlv
                    const r = self.ir.append(.{
                        .op = .vacross,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (kind << 2),
                        .a = self.emitGetV(v.n),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .addlp => {
                    const signed = (v.x & 1) != 0;
                    const acc = (v.x & 2) != 0;
                    const vn = self.emitGetV(v.n);
                    const p = if (v.size < 2)
                        self.ir.append(.{
                            .op = .vextadd_p,
                            .ty = .v128,
                            .fl = .{ .w32 = !v.q and !acc },
                            .aux = @as(u8, v.size) | (@as(u8, @intFromBool(!signed)) << 2),
                            .a = vn,
                        })
                    else blk: {
                        const lo = if (signed) blk2: {
                            const s1 = self.ir.append(.{ .op = .vshift_imm, .ty = .v128, .aux = 3 | (0 << 2), .a = vn, .aux16 = 32 });
                            break :blk2 self.ir.append(.{ .op = .vshift_imm, .ty = .v128, .aux = 3 | (2 << 2), .a = s1, .aux16 = 32 });
                        } else self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 0, .a = vn, .b = self.emitVConst64(0xffff_ffff, true) });
                        const hi = self.ir.append(.{
                            .op = .vshift_imm,
                            .ty = .v128,
                            .aux = 3 | (@as(u8, if (signed) 2 else 1) << 2),
                            .a = vn,
                            .aux16 = 32,
                        });
                        break :blk self.ir.append(.{
                            .op = .vint_bin,
                            .ty = .v128,
                            .fl = .{ .w32 = !v.q and !acc },
                            .aux = 3 | (0 << 2),
                            .a = lo,
                            .b = hi,
                        });
                    };
                    const r = if (acc) self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size + 1) | (0 << 2),
                        .a = self.emitGetV(v.d),
                        .b = p,
                    }) else p;
                    self.emitSetV(v.d, r);
                    return true;
                },
                .pair => {
                    const subop: u8 = switch (v.code) {
                        0x6e, 0x8e, 0xae, 0xce => 0, // addp
                        0x76, 0x96, 0xb6 => 3, // sminp
                        0x78, 0x98, 0xb8 => 4, // smaxp
                        0x77, 0x97, 0xb7 => 5, // uminp
                        0x79, 0x99, 0xb9 => 6, // umaxp
                        else => return false,
                    };
                    const po = self.emitPairOperands(v);
                    const r = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (subop << 2),
                        .a = po.ev,
                        .b = po.od,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .paird => {
                    const vn = self.emitGetV(v.n);
                    const swapped = self.emitVShuffle(vn, vn, .{ 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7 }, false);
                    const r = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = true }, // scalar D: zero upper 64 bits
                        .aux = 3 | (0 << 2),
                        .a = vn,
                        .b = swapped,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .long => {
                    const uns: u8 = @intFromBool(isExtUnsigned(v.code));
                    const w_aux: u8 = @as(u8, v.size) | (@as(u8, @intFromBool(v.q)) << 2) | (uns << 3);
                    const acc_subop: u8 = if (isSubCode(v.code2)) 1 else 0;
                    const r = switch (v.x) {
                        0, 1, 2 => blk: {
                            const vn = self.emitGetV(v.n);
                            const vm = self.emitGetVM(v);
                            const p = self.ir.append(.{ .op = .vextmul, .ty = .v128, .aux = w_aux, .a = vn, .b = vm });
                            if (v.x == 0) break :blk p;
                            break :blk self.ir.append(.{
                                .op = .vint_bin,
                                .ty = .v128,
                                .aux = @as(u8, v.size + 1) | (acc_subop << 2),
                                .a = self.emitGetV(v.d),
                                .b = p,
                            });
                        },
                        3 => blk: {
                            const wa = self.ir.append(.{ .op = .vwiden, .ty = .v128, .aux = w_aux, .a = self.emitGetV(v.n) });
                            const wb = self.ir.append(.{ .op = .vwiden, .ty = .v128, .aux = w_aux, .a = self.emitGetV(v.m) });
                            break :blk self.ir.append(.{
                                .op = .vint_bin,
                                .ty = .v128,
                                .aux = @as(u8, v.size + 1) | (acc_subop << 2),
                                .a = wa,
                                .b = wb,
                            });
                        },
                        else => blk: {
                            const vn = self.emitGetV(v.n);
                            const wb = self.ir.append(.{ .op = .vwiden, .ty = .v128, .aux = w_aux, .a = self.emitGetV(v.m) });
                            break :blk self.ir.append(.{
                                .op = .vint_bin,
                                .ty = .v128,
                                .aux = @as(u8, v.size + 1) | (acc_subop << 2),
                                .a = vn,
                                .b = wb,
                            });
                        },
                    };
                    self.emitSetV(v.d, r);
                    return true;
                },
                .abd, .abdl => {
                    const signed = (v.x & 1) != 0;
                    const acc = (v.x & 2) != 0;
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetV(v.m);
                    const mx = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .aux = @as(u8, v.size) | (@as(u8, if (signed) 4 else 6) << 2),
                        .a = vn,
                        .b = vm,
                    });
                    const mn = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .aux = @as(u8, v.size) | (@as(u8, if (signed) 3 else 5) << 2),
                        .a = vn,
                        .b = vm,
                    });
                    const diff = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = (v.k == .abd and !acc and !v.q) },
                        .aux = @as(u8, v.size) | (1 << 2),
                        .a = mx,
                        .b = mn,
                    });
                    const r = if (v.k == .abdl) blk: {
                        const ext = self.ir.append(.{
                            .op = .vwiden,
                            .ty = .v128,
                            .aux = @as(u8, v.size) | (@as(u8, @intFromBool(v.q)) << 2) | (1 << 3), // unsigned
                            .a = diff,
                        });
                        break :blk if (acc) self.ir.append(.{
                            .op = .vint_bin,
                            .ty = .v128,
                            .aux = @as(u8, v.size + 1) | (0 << 2),
                            .a = self.emitGetV(v.d),
                            .b = ext,
                        }) else ext;
                    } else if (acc) self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = @as(u8, v.size) | (0 << 2),
                        .a = self.emitGetV(v.d),
                        .b = diff,
                    }) else diff;
                    self.emitSetV(v.d, r);
                    return true;
                },
                .halve => {
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetV(v.m);
                    const shr_kind: u8 = if (isShrUCode(v.code)) 1 else 2;
                    const xr = self.ir.append(.{
                        .op = .vshift_imm,
                        .ty = .v128,
                        .aux = @as(u8, v.size) | (shr_kind << 2),
                        .a = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 4, .a = vn, .b = vm }),
                        .aux16 = 1,
                    });
                    const r = switch (v.x) {
                        0 => self.ir.append(.{
                            .op = .vint_bin,
                            .ty = .v128,
                            .fl = .{ .w32 = !v.q },
                            .aux = @as(u8, v.size) | (0 << 2),
                            .a = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 0, .a = vn, .b = vm }),
                            .b = xr,
                        }),
                        1 => self.ir.append(.{
                            .op = .vint_bin,
                            .ty = .v128,
                            .fl = .{ .w32 = !v.q },
                            .aux = @as(u8, v.size) | (1 << 2),
                            .a = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 2, .a = vn, .b = vm }),
                            .b = xr,
                        }),
                        else => self.ir.append(.{
                            .op = .vint_bin,
                            .ty = .v128,
                            .fl = .{ .w32 = !v.q },
                            .aux = @as(u8, v.size) | (1 << 2),
                            .a = xr,
                            .b = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 1, .a = vm, .b = vn }),
                        }),
                    };
                    self.emitSetV(v.d, r);
                    return true;
                },
                .urhadd32 => {
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetV(v.m);
                    const or_v = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 2, .a = vn, .b = vm });
                    const xr = self.ir.append(.{
                        .op = .vshift_imm,
                        .ty = .v128,
                        .aux = 2 | (1 << 2), // ushr 32
                        .a = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 4, .a = vn, .b = vm }),
                        .aux16 = 1,
                    });
                    const r = self.ir.append(.{
                        .op = .vint_bin,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = 2 | (1 << 2),
                        .a = or_v,
                        .b = xr,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .dot => {
                    const vd = self.emitGetV(v.d);
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetVM(v);
                    const r = self.ir.append(.{
                        .op = .vdot,
                        .ty = .v128,
                        .fl = .{ .w32 = !v.q },
                        .aux = v.x, // 0=SDOT, 1=UDOT
                        .a = vd,
                        .b = vn,
                        .c = vm,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },

                // ---- Group 2: Multi-Structure Vector Memory (100% fault-safe) ----
                .ld1 => {
                    const per: u64 = if (v.q) 16 else 8;
                    const sz_log2: u16 = if (v.q) 4 else 3;
                    const base = self.getX(v.n);
                    const post_add: Val = if (v.x == 1) self.ir.k64(v.imm) else if (v.x == 2) self.getX(v.m) else no_val;
                    self.flushRegs();
                    const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                    var loads: [4]Val = undefined;
                    if (v.sh == 2) {
                        loads[0] = self.ir.append(.{
                            .op = .mem_load_v,
                            .ty = .v128,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = base,
                            .b = lazy_f,
                            .aux16 = sz_log2 | ir_mod.mem_pair_lo,
                        });
                        loads[1] = self.ir.append(.{
                            .op = .mem_load_v,
                            .ty = .v128,
                            .fl = .{ .side_fx = true, .sub = true },
                            .aux = @intCast(k),
                            .a = no_val,
                            .b = no_val,
                            .aux16 = sz_log2 | ir_mod.mem_pair_hi,
                        });
                    } else {
                        for (0..v.sh) |j| {
                            const va = if (j == 0) base else self.ir.bin(.add64, .i64, base, self.ir.k64(per * @as(u64, @intCast(j))));
                            loads[j] = self.ir.append(.{
                                .op = .mem_load_v,
                                .ty = .v128,
                                .fl = .{ .side_fx = true },
                                .aux = @intCast(k),
                                .a = va,
                                .b = lazy_f,
                                .aux16 = sz_log2,
                            });
                        }
                    }
                    // Commit architectural state ONLY after ALL loads succeed.
                    for (0..v.sh) |j| {
                        self.emitSetV(@intCast((v.d + j) & 31), loads[j]);
                    }
                    if (v.x != 0) {
                        self.setX(v.n, self.ir.bin(.add64, .i64, base, post_add));
                    }
                    return true;
                },
                .st1 => {
                    // Only 1-reg (atomic single store) and 2-reg (atomic pair check before store)
                    // are 100% immune to partial-store hazards on page-boundary faults.
                    if (v.sh > 2) return false;
                    const sz_log2: u16 = if (v.q) 4 else 3;
                    const v0 = self.emitGetV(v.d);
                    const v1 = if (v.sh == 2) self.emitGetV(@intCast((v.d + 1) & 31)) else no_val;
                    const base = self.getX(v.n);
                    const post_add: Val = if (v.x == 1) self.ir.k64(v.imm) else if (v.x == 2) self.getX(v.m) else no_val;
                    self.flushRegs();
                    const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                    if (v.sh == 1) {
                        _ = self.ir.append(.{
                            .op = .mem_store_v,
                            .ty = .void,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = base,
                            .b = v0,
                            .c = lazy_f,
                            .aux16 = sz_log2,
                        });
                    } else {
                        _ = self.ir.append(.{
                            .op = .mem_store_v,
                            .ty = .void,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = base,
                            .b = v0,
                            .c = lazy_f,
                            .aux16 = sz_log2 | ir_mod.mem_pair_lo,
                        });
                        _ = self.ir.append(.{
                            .op = .mem_store_v,
                            .ty = .void,
                            .fl = .{ .side_fx = true, .sub = true },
                            .aux = @intCast(k),
                            .a = no_val,
                            .b = v1,
                            .c = no_val,
                            .aux16 = sz_log2 | ir_mod.mem_pair_hi,
                        });
                    }
                    if (v.x != 0) {
                        self.setX(v.n, self.ir.bin(.add64, .i64, base, post_add));
                    }
                    return true;
                },
                .ldn => {
                    const selem: usize = v.sh; // 2..4
                    const per: usize = if (v.q) 16 else 8;
                    const total: usize = per * selem; // 16, 24, 32, 48, 64
                    const chunks: usize = (total + 15) / 16; // 1..4
                    const esz: usize = @as(usize, 1) << v.size;
                    const base = self.getX(v.n);
                    const post_add: Val = if (v.x == 1) self.ir.k64(v.imm) else if (v.x == 2) self.getX(v.m) else no_val;
                    self.flushRegs();
                    const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                    var cv: [4]Val = undefined;
                    if (chunks == 2 and total == 32) {
                        cv[0] = self.ir.append(.{
                            .op = .mem_load_v,
                            .ty = .v128,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = base,
                            .b = lazy_f,
                            .aux16 = 4 | ir_mod.mem_pair_lo,
                        });
                        cv[1] = self.ir.append(.{
                            .op = .mem_load_v,
                            .ty = .v128,
                            .fl = .{ .side_fx = true, .sub = true },
                            .aux = @intCast(k),
                            .a = no_val,
                            .b = no_val,
                            .aux16 = 4 | ir_mod.mem_pair_hi,
                        });
                    } else {
                        for (0..chunks) |ci| {
                            const va = if (ci == 0) base else self.ir.bin(.add64, .i64, base, self.ir.k64(16 * @as(u64, @intCast(ci))));
                            const csz: u16 = if (16 * ci + 16 <= total) 4 else 3;
                            cv[ci] = self.ir.append(.{
                                .op = .mem_load_v,
                                .ty = .v128,
                                .fl = .{ .side_fx = true },
                                .aux = @intCast(k),
                                .a = va,
                                .b = lazy_f,
                                .aux16 = csz,
                            });
                        }
                    }
                    // All loads completed safely; de-interleave and commit destination V regs + writeback.
                    for (0..selem) |r_idx| {
                        var src: [16]u8 = @splat(0);
                        for (0..per) |b_idx| {
                            const elem = b_idx / esz;
                            src[b_idx] = @intCast((elem * selem + r_idx) * esz + (b_idx % esz));
                        }
                        const res_v = if (chunks == 1)
                            self.emitVShuffle(cv[0], cv[0], src, !v.q)
                        else if (chunks == 2)
                            self.emitVShuffle(cv[0], cv[1], src, !v.q)
                        else if (chunks == 3) blk: {
                            var idx1: [16]u8 = @splat(0);
                            var idx2: [16]u8 = @splat(0);
                            for (0..per) |b_idx| {
                                if (src[b_idx] < 32) {
                                    idx1[b_idx] = src[b_idx];
                                    idx2[b_idx] = @intCast(b_idx);
                                } else {
                                    idx2[b_idx] = 16 + (src[b_idx] - 32);
                                }
                            }
                            const t = self.emitVShuffle(cv[0], cv[1], idx1, false);
                            break :blk self.emitVShuffle(t, cv[2], idx2, !v.q);
                        } else blk: {
                            var idx1: [16]u8 = @splat(0);
                            var idx2: [16]u8 = @splat(0);
                            var idx3: [16]u8 = @splat(0);
                            for (0..per) |b_idx| {
                                if (src[b_idx] < 32) {
                                    idx1[b_idx] = src[b_idx];
                                    idx3[b_idx] = @intCast(b_idx);
                                } else {
                                    idx2[b_idx] = src[b_idx] - 32;
                                    idx3[b_idx] = @intCast(16 + b_idx);
                                }
                            }
                            const t1 = self.emitVShuffle(cv[0], cv[1], idx1, false);
                            const t2 = self.emitVShuffle(cv[2], cv[3], idx2, false);
                            break :blk self.emitVShuffle(t1, t2, idx3, !v.q);
                        };
                        self.emitSetV(@intCast((v.d + r_idx) & 31), res_v);
                    }
                    if (v.x != 0) {
                        self.setX(v.n, self.ir.bin(.add64, .i64, base, post_add));
                    }
                    return true;
                },
                .stn => {
                    const selem: usize = v.sh;
                    const per: usize = if (v.q) 16 else 8;
                    const total: usize = per * selem;
                    // Only 16B (ST2.64) and 32B (ST2.128 / ST4.64) can be stored with a single atomic guard.
                    if (total != 16 and total != 32) return false;
                    const chunks: usize = total / 16; // 1 or 2
                    const esz: usize = @as(usize, 1) << v.size;
                    var srcs: [4]Val = undefined;
                    for (0..selem) |r_idx| srcs[r_idx] = self.emitGetV(@intCast((v.d + r_idx) & 31));
                    var out_c: [2]Val = undefined;
                    for (0..chunks) |ci| {
                        const base_b = 16 * ci;
                        if (selem == 2) {
                            var idx: [16]u8 = @splat(0);
                            for (0..16) |j| {
                                const mb = base_b + j;
                                const ge = mb / esz;
                                const r = ge % 2;
                                const rb = (ge / 2) * esz + (mb % esz);
                                idx[j] = @intCast(r * 16 + rb);
                            }
                            out_c[ci] = self.emitVShuffle(srcs[0], srcs[1], idx, false);
                        } else { // selem == 4 (total == 32)
                            var idx1: [16]u8 = @splat(0);
                            var idx2: [16]u8 = @splat(0);
                            var idx3: [16]u8 = @splat(0);
                            for (0..16) |j| {
                                const mb = base_b + j;
                                const ge = mb / esz;
                                const r = ge % 4;
                                const rb = (ge / 4) * esz + (mb % esz);
                                if (r < 2) {
                                    idx1[j] = @intCast(r * 16 + rb);
                                    idx3[j] = @intCast(j);
                                } else {
                                    idx2[j] = @intCast((r - 2) * 16 + rb);
                                    idx3[j] = @intCast(16 + j);
                                }
                            }
                            const t1 = self.emitVShuffle(srcs[0], srcs[1], idx1, false);
                            const t2 = self.emitVShuffle(srcs[2], srcs[3], idx2, false);
                            out_c[ci] = self.emitVShuffle(t1, t2, idx3, false);
                        }
                    }
                    const base = self.getX(v.n);
                    const post_add: Val = if (v.x == 1) self.ir.k64(v.imm) else if (v.x == 2) self.getX(v.m) else no_val;
                    self.flushRegs();
                    const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                    if (chunks == 1) {
                        _ = self.ir.append(.{
                            .op = .mem_store_v,
                            .ty = .void,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = base,
                            .b = out_c[0],
                            .c = lazy_f,
                            .aux16 = 4,
                        });
                    } else {
                        _ = self.ir.append(.{
                            .op = .mem_store_v,
                            .ty = .void,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = base,
                            .b = out_c[0],
                            .c = lazy_f,
                            .aux16 = 4 | ir_mod.mem_pair_lo,
                        });
                        _ = self.ir.append(.{
                            .op = .mem_store_v,
                            .ty = .void,
                            .fl = .{ .side_fx = true, .sub = true },
                            .aux = @intCast(k),
                            .a = no_val,
                            .b = out_c[1],
                            .c = no_val,
                            .aux16 = 4 | ir_mod.mem_pair_hi,
                        });
                    }
                    if (v.x != 0) {
                        self.setX(v.n, self.ir.bin(.add64, .i64, base, post_add));
                    }
                    return true;
                },
                .ldlane => {
                    const esz: u64 = @as(u64, 1) << v.size;
                    const lane: u8 = v.idx[0];
                    const base = self.getX(v.n);
                    const post_add: Val = if (v.x == 1) self.ir.k64(v.imm) else if (v.x == 2) self.getX(v.m) else no_val;
                    var old_v: [4]Val = undefined;
                    for (0..v.sh) |j| old_v[j] = self.emitGetV(@intCast((v.d + j) & 31));
                    self.flushRegs();
                    const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                    var vals: [4]Val = undefined;
                    if (v.sh == 2) {
                        vals[0] = self.ir.append(.{
                            .op = .mem_load,
                            .ty = .i64,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = base,
                            .b = lazy_f,
                            .aux16 = @as(u16, v.size) | ir_mod.mem_pair_lo,
                        });
                        vals[1] = self.ir.append(.{
                            .op = .mem_load,
                            .ty = .i64,
                            .fl = .{ .side_fx = true, .sub = true },
                            .aux = @intCast(k),
                            .a = no_val,
                            .b = no_val,
                            .aux16 = @as(u16, v.size) | ir_mod.mem_pair_hi,
                        });
                    } else {
                        for (0..v.sh) |j| {
                            const va = if (j == 0) base else self.ir.bin(.add64, .i64, base, self.ir.k64(esz * @as(u64, @intCast(j))));
                            vals[j] = self.ir.append(.{
                                .op = .mem_load,
                                .ty = .i64,
                                .fl = .{ .side_fx = true },
                                .aux = @intCast(k),
                                .a = va,
                                .b = lazy_f,
                                .aux16 = @as(u16, v.size),
                            });
                        }
                    }
                    for (0..v.sh) |j| {
                        const nv = self.ir.append(.{
                            .op = .vins_lane,
                            .ty = .v128,
                            .aux = @as(u8, v.size) | (lane << 2),
                            .a = old_v[j],
                            .b = vals[j],
                        });
                        self.emitSetV(@intCast((v.d + j) & 31), nv);
                    }
                    if (v.x != 0) {
                        self.setX(v.n, self.ir.bin(.add64, .i64, base, post_add));
                    }
                    return true;
                },
                .stlane => {
                    if (v.sh > 2) return false;
                    const lane: u8 = v.idx[0];
                    var vals: [2]Val = undefined;
                    for (0..v.sh) |j| {
                        vals[j] = self.ir.append(.{
                            .op = .vextract_lane,
                            .ty = .i64,
                            .aux = @as(u8, v.size) | (lane << 2),
                            .a = self.emitGetV(@intCast((v.d + j) & 31)),
                        });
                    }
                    const base = self.getX(v.n);
                    const post_add: Val = if (v.x == 1) self.ir.k64(v.imm) else if (v.x == 2) self.getX(v.m) else no_val;
                    self.flushRegs();
                    const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                    if (v.sh == 1) {
                        _ = self.ir.append(.{
                            .op = .mem_store,
                            .ty = .void,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = base,
                            .b = vals[0],
                            .c = lazy_f,
                            .aux16 = @as(u16, v.size),
                        });
                    } else {
                        _ = self.ir.append(.{
                            .op = .mem_store,
                            .ty = .void,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = base,
                            .b = vals[0],
                            .c = lazy_f,
                            .aux16 = @as(u16, v.size) | ir_mod.mem_pair_lo,
                        });
                        _ = self.ir.append(.{
                            .op = .mem_store,
                            .ty = .void,
                            .fl = .{ .side_fx = true, .sub = true },
                            .aux = @intCast(k),
                            .a = no_val,
                            .b = vals[1],
                            .c = no_val,
                            .aux16 = @as(u16, v.size) | ir_mod.mem_pair_hi,
                        });
                    }
                    if (v.x != 0) {
                        self.setX(v.n, self.ir.bin(.add64, .i64, base, post_add));
                    }
                    return true;
                },
                .ldrep => {
                    const esz: u64 = @as(u64, 1) << v.size;
                    const base = self.getX(v.n);
                    const post_add: Val = if (v.x == 1) self.ir.k64(v.imm) else if (v.x == 2) self.getX(v.m) else no_val;
                    self.flushRegs();
                    const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                    var vals: [4]Val = undefined;
                    if (v.sh == 2) {
                        vals[0] = self.ir.append(.{
                            .op = .mem_load,
                            .ty = .i64,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = base,
                            .b = lazy_f,
                            .aux16 = @as(u16, v.size) | ir_mod.mem_pair_lo,
                        });
                        vals[1] = self.ir.append(.{
                            .op = .mem_load,
                            .ty = .i64,
                            .fl = .{ .side_fx = true, .sub = true },
                            .aux = @intCast(k),
                            .a = no_val,
                            .b = no_val,
                            .aux16 = @as(u16, v.size) | ir_mod.mem_pair_hi,
                        });
                    } else {
                        for (0..v.sh) |j| {
                            const va = if (j == 0) base else self.ir.bin(.add64, .i64, base, self.ir.k64(esz * @as(u64, @intCast(j))));
                            vals[j] = self.ir.append(.{
                                .op = .mem_load,
                                .ty = .i64,
                                .fl = .{ .side_fx = true },
                                .aux = @intCast(k),
                                .a = va,
                                .b = lazy_f,
                                .aux16 = @as(u16, v.size),
                            });
                        }
                    }
                    const dup_aux: u8 = @as(u8, v.size) | (if (v.q) @as(u8, 16) else 0);
                    for (0..v.sh) |j| {
                        const sv = self.ir.append(.{
                            .op = .vdup_x,
                            .ty = .v128,
                            .aux = dup_aux,
                            .a = vals[j],
                        });
                        self.emitSetV(@intCast((v.d + j) & 31), sv);
                    }
                    if (v.x != 0) {
                        self.setX(v.n, self.ir.bin(.add64, .i64, base, post_add));
                    }
                    return true;
                },
                .ldpv, .stpv => {
                    const sz_log2: u16 = v.size; // 2=S(4B), 3=D(8B), 4=Q(16B)
                    const wb = v.x == 1 or v.x == 3;
                    const pre = v.x == 3;
                    const old_b = self.getX(v.n);
                    const va = if (wb)
                        (if (pre and v.imm != 0) self.ir.bin(.add64, .i64, old_b, self.ir.k64(v.imm)) else old_b)
                    else if (v.imm == 0)
                        old_b
                    else
                        self.ir.bin(.add64, .i64, old_b, self.ir.k64(v.imm));
                    if (v.k == .ldpv) {
                        self.flushRegs();
                        const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                        const v_lo = self.ir.append(.{
                            .op = .mem_load_v,
                            .ty = .v128,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = va,
                            .b = lazy_f,
                            .aux16 = sz_log2 | ir_mod.mem_pair_lo,
                        });
                        const v_hi = self.ir.append(.{
                            .op = .mem_load_v,
                            .ty = .v128,
                            .fl = .{ .side_fx = true, .sub = true },
                            .aux = @intCast(k),
                            .a = no_val,
                            .b = no_val,
                            .aux16 = sz_log2 | ir_mod.mem_pair_hi,
                        });
                        if (wb and v.imm != 0) {
                            const new_b = if (pre) va else self.ir.bin(.add64, .i64, old_b, self.ir.k64(v.imm));
                            self.setX(v.n, new_b);
                        }
                        self.emitSetV(v.d, v_lo);
                        self.emitSetV(v.m, v_hi);
                    } else {
                        const v_lo = self.emitGetV(v.d);
                        const v_hi = self.emitGetV(v.m);
                        self.flushRegs();
                        const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                        _ = self.ir.append(.{
                            .op = .mem_store_v,
                            .ty = .void,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = va,
                            .b = v_lo,
                            .c = lazy_f,
                            .aux16 = sz_log2 | ir_mod.mem_pair_lo,
                        });
                        _ = self.ir.append(.{
                            .op = .mem_store_v,
                            .ty = .void,
                            .fl = .{ .side_fx = true, .sub = true },
                            .aux = @intCast(k),
                            .a = no_val,
                            .b = v_hi,
                            .c = no_val,
                            .aux16 = sz_log2 | ir_mod.mem_pair_hi,
                        });
                        if (wb and v.imm != 0) {
                            const new_b = if (pre) va else self.ir.bin(.add64, .i64, old_b, self.ir.k64(v.imm));
                            self.setX(v.n, new_b);
                        }
                    }
                    return true;
                },

                // ---- Group 3: Vector & Scalar Saturating Arithmetic (exact FPSR.QC) ----
                .qaddsub => {
                    const is_sc = !v.q and (v.imm != u64_all or v.size == 3);
                    const r = self.ir.append(.{
                        .op = .vq_bin,
                        .ty = .v128,
                        .fl = .{ .side_fx = true, .w32 = !v.q, .sub = is_sc },
                        .aux = @as(u8, v.size) | (v.x << 2), // 0=sqadd, 1=uqadd, 2=sqsub, 3=uqsub
                        .a = self.emitGetV(v.n),
                        .b = self.emitGetV(v.m),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .qdmulh => {
                    const is_sc = !v.q and (v.imm != u64_all or v.size == 3);
                    const subop: u8 = if (v.x == 1) 5 else 4; // 4=sqdmulh, 5=sqrdmulh
                    const r = self.ir.append(.{
                        .op = .vq_bin,
                        .ty = .v128,
                        .fl = .{ .side_fx = true, .w32 = !v.q, .sub = is_sc },
                        .aux = @as(u8, v.size) | (subop << 2),
                        .a = self.emitGetV(v.n),
                        .b = self.emitGetVM(v),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .qdmull => {
                    const subop: u8 = 6 + v.x; // 6=sqdmull, 7=sqdmlal, 8=sqdmlsl
                    const acc_v: Val = if (v.x != 0) self.emitGetV(v.d) else no_val;
                    const r = self.ir.append(.{
                        .op = .vq_bin,
                        .ty = .v128,
                        .fl = .{ .side_fx = true, .w32 = !v.q, .sub = !v.q, .signed = (v.code != 0) },
                        .aux = @as(u8, v.size) | (subop << 2),
                        .a = self.emitGetV(v.n),
                        .b = self.emitGetVM(v),
                        .c = acc_v,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .qabsneg => {
                    const is_sc = !v.q and (v.imm != u64_all or v.size == 3);
                    const r = self.ir.append(.{
                        .op = .vq_un,
                        .ty = .v128,
                        .fl = .{ .side_fx = true, .w32 = !v.q, .sub = is_sc },
                        .aux = @as(u8, v.size) | (v.x << 2), // 0=sqabs, 1=sqneg
                        .a = self.emitGetV(v.n),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .qshli => {
                    const is_sc = !v.q and (v.imm != u64_all or v.size == 3);
                    const subop: u8 = 2 + v.x; // 2=sqshl, 3=uqshl, 4=sqshlu
                    const r = self.ir.append(.{
                        .op = .vq_un,
                        .ty = .v128,
                        .fl = .{ .side_fx = true, .w32 = !v.q, .sub = is_sc },
                        .aux = @as(u8, v.size) | (subop << 2),
                        .a = self.emitGetV(v.n),
                        .aux16 = v.sh,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .qnarrow => {
                    const dst_lo: Val = if (v.q) self.emitGetV(v.d) else no_val;
                    const r = self.ir.append(.{
                        .op = .vq_narrow,
                        .ty = .v128,
                        .fl = .{ .side_fx = true, .w32 = !v.q },
                        .aux = @as(u8, v.size) | (v.x << 2),
                        .a = self.emitGetV(v.n),
                        .b = dst_lo,
                        .aux16 = v.sh,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },

                // ---- Group 4: Vector FP & Complex (`FEAT_FCMA`) ----
                .fp_bin => {
                    const is_f64: u8 = @intFromBool(v.size == 3);
                    const is_sc = v.sh == 1;
                    const exact = !self.e.fast_fp;
                    if (v.x >= 5) {
                        // FRECPS (x=5: 2.0 - a*b) / FRSQRTS (x=6: (3.0 - a*b)*0.5): fast-FP only.
                        if (exact) return false;
                        const vn = self.emitGetV(v.n);
                        const vm = self.emitGetVM(v);
                        const c_bits: u64 = if (v.x == 6)
                            (if (is_f64 != 0) 0x4008_0000_0000_0000 else 0x4040_0000_4040_0000)
                        else
                            (if (is_f64 != 0) 0x4000_0000_0000_0000 else 0x4000_0000_4000_0000);
                        var r = self.ir.append(.{
                            .op = .vfp_fma,
                            .ty = .v128,
                            .fl = .{ .w32 = (!v.q and v.x == 5), .sub = (is_sc and v.x == 5) },
                            .aux = (is_f64 << 4) | 1, // fnma: c - a*b
                            .a = vn,
                            .b = vm,
                            .c = self.emitVConst64(c_bits, true),
                            .aux16 = @intCast(k),
                        });
                        if (v.x == 6) {
                            const half_bits: u64 = if (is_f64 != 0) 0x3fe0_0000_0000_0000 else 0x3f00_0000_3f00_0000;
                            r = self.ir.append(.{
                                .op = .vfp_bin,
                                .ty = .v128,
                                .fl = .{ .w32 = !v.q, .sub = is_sc },
                                .aux = (is_f64 << 4) | 2, // fmul
                                .a = r,
                                .b = self.emitVConst64(half_bits, true),
                                .aux16 = @intCast(k),
                            });
                        }
                        self.emitSetV(v.d, r);
                        return true;
                    }
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetVM(v);
                    const r = self.ir.append(.{
                        .op = .vfp_bin,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q, .sub = is_sc },
                        .aux = (is_f64 << 4) | v.x, // 0=fadd, 1=fsub, 2=fmul, 3=fdiv, 4=fabd
                        .a = vn,
                        .b = vm,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_addp => {
                    const is_f64: u8 = @intFromBool(v.size == 3);
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const po = self.emitPairOperands(v);
                    const r = self.ir.append(.{
                        .op = .vfp_bin,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q },
                        .aux = (is_f64 << 4) | 0, // fadd
                        .a = po.ev,
                        .b = po.od,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_minmax => {
                    const is_f64: u8 = @intFromBool(v.size == 3);
                    const is_sc = v.sh == 1;
                    const exact = !self.e.fast_fp;
                    const is_nm = ((v.imm >> 12) & 1) == 0;
                    const is_min = v.code == cm.S.f32x4_min or v.code == cm.S.f64x2_min;
                    const subop: u8 = if (is_nm) (if (is_min) 8 else 7) else (if (is_min) 6 else 5);
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const a, const b = if (v.x == 1) blk: {
                        const po = self.emitPairOperands(v);
                        break :blk .{ po.ev, po.od };
                    } else .{ self.emitGetV(v.n), self.emitGetVM(v) };
                    const r = self.ir.append(.{
                        .op = .vfp_bin,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q, .sub = is_sc },
                        .aux = (is_f64 << 4) | subop,
                        .a = a,
                        .b = b,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_mla => {
                    const is_f64: u8 = @intFromBool(v.size == 3);
                    const is_sc = v.sh == 1;
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetVM(v);
                    const vd = self.emitGetV(v.d);
                    const r = self.ir.append(.{
                        .op = .vfp_fma,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q, .sub = is_sc },
                        .aux = (is_f64 << 4) | v.x, // 0=fma (d+n*m), 1=fnma (d-n*m)
                        .a = vn,
                        .b = vm,
                        .c = vd,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_cmp => {
                    const is_f64: u8 = @intFromBool(v.size == 3);
                    const is_sc = v.sh == 1;
                    const exact = !self.e.fast_fp;
                    const subop: u8 = if (v.x == 1) blk: { // FACGE / FACGT
                        break :blk if (v.code == cm.S.f32x4_gt or v.code == cm.S.f64x2_gt) 15 else 14;
                    } else switch (v.code) {
                        cm.S.f32x4_eq, cm.S.f64x2_eq => 9,
                        cm.S.f32x4_ge, cm.S.f64x2_ge => 10,
                        cm.S.f32x4_gt, cm.S.f64x2_gt => 11,
                        else => return false,
                    };
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetV(v.m);
                    const r = self.ir.append(.{
                        .op = .vfp_bin,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q, .sub = is_sc },
                        .aux = (is_f64 << 4) | subop,
                        .a = vn,
                        .b = vm,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_cmp0 => {
                    const is_f64: u8 = @intFromBool(v.size == 3);
                    const is_sc = v.sh == 1;
                    const exact = !self.e.fast_fp;
                    const subop: u8 = switch (v.code) {
                        cm.S.f32x4_eq, cm.S.f64x2_eq => 9,
                        cm.S.f32x4_ge, cm.S.f64x2_ge => 10,
                        cm.S.f32x4_gt, cm.S.f64x2_gt => 11,
                        cm.S.f32x4_lt, cm.S.f64x2_lt => 12,
                        cm.S.f32x4_le, cm.S.f64x2_le => 13,
                        else => return false,
                    };
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const vn = self.emitGetV(v.n);
                    const z = self.emitVConst64(0, true);
                    const r = self.ir.append(.{
                        .op = .vfp_bin,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q, .sub = is_sc },
                        .aux = (is_f64 << 4) | subop,
                        .a = vn,
                        .b = z,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_sqrt => {
                    const is_f64: u8 = @intFromBool(v.size == 3);
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const r = self.ir.append(.{
                        .op = .vfp_un,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q },
                        .aux = (is_f64 << 5) | 0,
                        .a = self.emitGetV(v.n),
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_rint => {
                    const is_f64: u8 = @intFromBool(v.size == 3);
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const r = self.ir.append(.{
                        .op = .vfp_un,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q },
                        .aux = (is_f64 << 5) | (1 + v.x), // 1..7: N,M,P,Z,A,X,I
                        .a = self.emitGetV(v.n),
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_cvtf, .fp_cvtf2 => {
                    const is_f64: u8 = @intFromBool(v.k == .fp_cvtf2);
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const r = self.ir.append(.{
                        .op = .vfp_un,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q },
                        .aux = (is_f64 << 5) | (8 + v.x), // 8=scvtf, 9=ucvtf
                        .a = self.emitGetV(v.n),
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_cvtz => {
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const r = self.ir.append(.{
                        .op = .vfp_un,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q },
                        .aux = (0 << 5) | (10 + v.x), // 10=fcvtzs, 11=fcvtzu
                        .a = self.emitGetV(v.n),
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_cvti => {
                    const is_f64: u8 = @intFromBool(v.size == 3);
                    const uns: u8 = @intCast(v.code2 & 1);
                    const base_subop: u8 = switch (v.x) {
                        3 => 10, // rnd_z: fcvtz{s,u}
                        0 => 12, // rnd_n: fcvtn{s,u}
                        1 => 14, // rnd_m: fcvtm{s,u}
                        2 => 16, // rnd_p: fcvtp{s,u}
                        4 => 18, // rnd_a: fcvta{s,u}
                        else => return false,
                    };
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const r = self.ir.append(.{
                        .op = .vfp_un,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q },
                        .aux = (is_f64 << 5) | (base_subop + uns),
                        .a = self.emitGetV(v.n),
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_cvtl => {
                    if (v.size != 3) return false; // H->S stays legacy_op; S->D lifted
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const r = self.ir.append(.{
                        .op = .vfp_un,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .signed = v.q },
                        .aux = (1 << 5) | 20, // fcvtl S->D
                        .a = self.emitGetV(v.n),
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_cvtn => {
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const dst_lo: Val = if (v.q) self.emitGetV(v.d) else no_val;
                    const r = self.ir.append(.{
                        .op = .vfp_un,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q, .signed = v.q },
                        .aux = (0 << 5) | 21, // fcvtn D->S
                        .a = self.emitGetV(v.n),
                        .b = dst_lo,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fp_across => {
                    const is_nm = ((v.imm >> 12) & 1) == 0;
                    const is_min = v.code == cm.S.f32x4_min;
                    const subop: u8 = if (is_nm) (if (is_min) 25 else 24) else (if (is_min) 23 else 22);
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const r = self.ir.append(.{
                        .op = .vfp_un,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .sub = true }, // scalar f32 in lane 0, upper 96 bits zeroed
                        .aux = (0 << 5) | subop,
                        .a = self.emitGetV(v.n),
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fcadd => {
                    const dbl = v.size == 3;
                    const is_f64: u8 = @intFromBool(dbl);
                    const rot270 = v.x != 0;
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const vn = self.emitGetV(v.n);
                    const vm = self.emitGetV(v.m);
                    const swap_idx: [16]u8 = if (dbl)
                        .{ 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7 }
                    else
                        .{ 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11 };
                    const swapped = self.emitVShuffle(vm, vm, swap_idx, false);
                    const sign_mask = if (dbl)
                        (if (!rot270) self.emitVConst128(0x8000_0000_0000_0000, 0) else self.emitVConst128(0, 0x8000_0000_0000_0000))
                    else
                        self.emitVConst64(if (!rot270) 0x0000_0000_8000_0000 else 0x8000_0000_0000_0000, true);
                    const flipped = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 4, .a = swapped, .b = sign_mask });
                    const r = self.ir.append(.{
                        .op = .vfp_bin,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q },
                        .aux = (is_f64 << 4) | 0, // fadd
                        .a = vn,
                        .b = flipped,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                .fcmla => {
                    const dbl = v.size == 3;
                    const is_f64: u8 = @intFromBool(dbl);
                    const rot = v.x;
                    const exact = !self.e.fast_fp;
                    if (exact) {
                        self.flushRegs();
                        if (self.flags_dirty) self.flushFlagsExact();
                    }
                    const vn = self.emitGetV(v.n);
                    const dup_idx: [16]u8 = if (dbl)
                        (if ((rot & 1) == 0)
                            .{ 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7 }
                        else
                            .{ 8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15 })
                    else if ((rot & 1) == 0)
                        .{ 0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11 }
                    else
                        .{ 4, 5, 6, 7, 4, 5, 6, 7, 12, 13, 14, 15, 12, 13, 14, 15 };
                    const n_dup = self.emitVShuffle(vn, vn, dup_idx, false);
                    var m_rot = if (v.bc)
                        self.emitGetVM(v)
                    else if ((rot & 1) != 0) blk: {
                        const vm = self.emitGetV(v.m);
                        const swap_idx: [16]u8 = if (dbl)
                            .{ 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7 }
                        else
                            .{ 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11 };
                        break :blk self.emitVShuffle(vm, vm, swap_idx, false);
                    } else self.emitGetV(v.m);
                    if (rot != 0) {
                        const sign_mask = switch (rot) {
                            1 => if (dbl) self.emitVConst128(0x8000_0000_0000_0000, 0) else self.emitVConst64(0x0000_0000_8000_0000, true),
                            2 => self.emitVConst64(if (dbl) 0x8000_0000_0000_0000 else 0x8000_0000_8000_0000, true),
                            else => if (dbl) self.emitVConst128(0, 0x8000_0000_0000_0000) else self.emitVConst64(0x8000_0000_0000_0000, true),
                        };
                        m_rot = self.ir.append(.{ .op = .vbit_bin, .ty = .v128, .aux = 4, .a = m_rot, .b = sign_mask });
                    }
                    const vd = self.emitGetV(v.d);
                    const r = self.ir.append(.{
                        .op = .vfp_fma,
                        .ty = .v128,
                        .fl = .{ .side_fx = exact, .w32 = !v.q },
                        .aux = (is_f64 << 4) | 0, // fma: d + n_dup * m_rot
                        .a = n_dup,
                        .b = m_rot,
                        .c = vd,
                        .aux16 = @intCast(k),
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                // ---- Group 5: ARMv8 Crypto SHA-256 (`FEAT_SHA2`) ----
                .sha256h, .sha256h2, .sha256su0, .sha256su1 => {
                    const aux: u8 = switch (v.k) {
                        .sha256h => 0,
                        .sha256h2 => 1,
                        .sha256su0 => 2,
                        .sha256su1 => 3,
                        else => unreachable,
                    };
                    const vd = self.emitGetV(v.d);
                    const vn = self.emitGetV(v.n);
                    const vm: Val = if (v.k == .sha256su0) no_val else self.emitGetV(v.m);
                    const r = self.ir.append(.{
                        .op = .vsha256,
                        .ty = .v128,
                        .aux = aux,
                        .a = vd,
                        .b = vn,
                        .c = vm,
                    });
                    self.emitSetV(v.d, r);
                    return true;
                },
                else => {},
            }
            return false;
        }

        // ---- Wave 3: LSE Atomics & Barriers (`atomic.A`) ----
        if (atomic.decode(raw)) |a| {
            if (!atomic.enabled(self.e, a)) return false;
            switch (a.kind) {
                .barrier, .isb => {
                    if (!self.e.shared) return true; // UP mode: NOP
                    return false;
                },
                .dczva => {
                    if (comptime @import("../branch.zig").zva_bytes != 64) return false;
                    // `DC ZVA, Xt`: Xt = 31 is XZR (0), NOT SP; base = va & ~63 lies
                    // strictly within one 4 KiB page, so if store 0 passes permissions/
                    // TLB/SMC checks, stores 1..3 cannot fault.
                    const va_raw = if (a.t == 31) self.ir.k64(0) else self.getX(a.t);
                    const base = self.ir.bin(.and64, .i64, va_raw, self.ir.k64(~@as(u64, 63)));
                    const zero = self.emitVConst64(0, true);
                    self.flushRegs();
                    const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                    inline for ([4]u64{ 0, 16, 32, 48 }) |off| {
                        const addr = if (off == 0) base else self.ir.bin(.add64, .i64, base, self.ir.k64(off));
                        _ = self.ir.append(.{
                            .op = .mem_store_v,
                            .ty = .void,
                            .fl = .{ .side_fx = true },
                            .aux = @intCast(k),
                            .a = addr,
                            .b = zero,
                            .c = lazy_f,
                            .aux16 = 4,
                        });
                    }
                    return true;
                },
                .ldar => {
                    var va = self.getX(a.n);
                    if (a.off != 0) va = self.ir.bin(.add64, .i64, va, self.ir.k64(@bitCast(@as(i64, a.off))));
                    self.flushRegs();
                    const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                    const ext_bits: u16 = switch (a.ext) {
                        .zext => 0,
                        .sext64 => ir_mod.mem_signed,
                        .sext32 => ir_mod.mem_signed | ir_mod.mem_w32_mask,
                    };
                    const r = self.ir.append(.{
                        .op = .atomic_load,
                        .ty = .i64,
                        .fl = .{ .side_fx = true },
                        .aux = @intCast(k),
                        .a = va,
                        .b = lazy_f,
                        .aux16 = @as(u16, a.size) | ext_bits,
                    });
                    if (a.t != 31) self.setX(a.t, r);
                    return true;
                },
                .stlr => {
                    var va = self.getX(a.n);
                    if (a.off != 0) va = self.ir.bin(.add64, .i64, va, self.ir.k64(@bitCast(@as(i64, a.off))));
                    const sv = if (a.t == 31) self.ir.k64(0) else self.getX(a.t);
                    self.flushRegs();
                    const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                    _ = self.ir.append(.{
                        .op = .atomic_store,
                        .ty = .void,
                        .fl = .{ .side_fx = true },
                        .aux = @intCast(k),
                        .a = va,
                        .b = sv,
                        .c = lazy_f,
                        .aux16 = @as(u16, a.size),
                    });
                    return true;
                },
                .ldop => {
                    const va = self.getX(a.n);
                    const opv = if (a.s == 31) self.ir.k64(0) else self.getX(a.s);
                    self.flushRegs();
                    const lazy_f: Val = if (self.flags_dirty) self.cur_flags else no_val;
                    const r = self.ir.append(.{
                        .op = .atomic_rmw,
                        .ty = .i64,
                        .fl = .{ .side_fx = true },
                        .aux = @intCast(k),
                        .a = va,
                        .b = opv,
                        .c = lazy_f,
                        .aux16 = @as(u16, a.size) | (@as(u16, @intFromEnum(a.op)) << 2),
                    });
                    if (a.t != 31) self.setX(a.t, r);
                    return true;
                },
                .cas => {
                    const va = self.getX(a.n);
                    const exp = if (a.s == 31) self.ir.k64(0) else self.getX(a.s);
                    const newv = if (a.t == 31) self.ir.k64(0) else self.getX(a.t);
                    self.flushRegs();
                    if (self.flags_dirty) self.flushFlagsExact();
                    const r = self.ir.append(.{
                        .op = .atomic_cas,
                        .ty = .i64,
                        .fl = .{ .side_fx = true },
                        .aux = @intCast(k),
                        .a = va,
                        .b = exp,
                        .c = newv,
                        .aux16 = @as(u16, a.size),
                    });
                    if (a.s != 31) self.setX(a.s, r);
                    return true;
                },
                else => {},
            }
            return false;
        }
        return false;
    }

    fn liftLegacy(self: *LiftState, o: Op, k: usize) void {
        if (comptime jc.ir_only) {
            if (self.tryLiftWireOp(o, k)) return;
            self.flushRegs();
            if (self.flags_dirty) self.flushFlagsExact();
            _ = self.ir.append(.{
                .op = .legacy_op,
                .ty = .void,
                .fl = .{ .side_fx = true, .clobber_all = true },
                .aux = @intCast(k),
            });
            self.invalidateAll();
            return;
        }
        if (self.for_wire and self.tryLiftWireOp(o, k)) return;
        const is_call = mem.isGenericCall(self.e, o);
        const u = jit.usage(o);
        const fam = jit.family(o.h);
        const is_vmem = !is_call and isVecMem(self.e, o);
        const is_mem = fam == .mem or is_vmem or (fam == .none and !is_call and gen.decode(o.aux()) == null and atomic.decode(o.aux()) == null and jit.xzrLoadOp(o) != null);
        const is_mem_no_fault = (fam == .mem or is_vmem) and !self.has_fp_seg and self.isMemNoFault(k);
        const is_pure = (!is_call and !is_mem and isPureNonExiting(self.e, o)) or is_mem_no_fault;
        const is_lazy_fp = !is_call and !is_mem and !is_pure and !self.has_fp_seg and isLazySafeFp(self.e, o);

        var lazy_f: Val = no_val;
        if (is_pure) {
            // Pure non-exiting op (or guaranteed non-faulting coalesced/hoisted mem/vec-mem op):
            // only flush X registers this op actually reads; keep all other SSA values & lazy flags!
            var rmask: u64 = u.read;
            if (u.tpidr_read) rmask |= @as(u64, 1) << O.tpidr_slot;
            self.flushRegsMask(rmask);
        } else if (is_mem or is_lazy_fp) {
            // Memory / vector-memory / checked non-NZCV FP ops only need NZCV inside a cold
            // handBack: carry lazy flags on the legacy_op so the hot path never packs NZCV!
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

const max_stack_depth = 6;
const head_base_sentinel: Val = 0xfffe;

const StackSlot = struct {
    val: Val,
    consumer: Val,
};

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
    stack: [max_stack_depth]StackSlot = undefined,
    stack_len: u8 = 0,
    consume_base: u8 = 0,
    consume_pos: u8 = 0,
    consume_end: u8 = 0,
    rem_uses: [ir_mod.max_inst]u16 = undefined,
    free_locs: locals_mod.FreeLocals = .{},
    pair_base_loc: u32 = cm.l_mem,
    pair_off: u64 = 0,
    pair_skip_hi: bool = false,
    failed: bool = false,

    fn initInPlace(s: *LowerState, e: *Emit, ir: *IrBuf, b: *const Block, ops: []const Op, pcs: *const [66]u64, self_loop: bool, first_write_ir: u16) void {
        const cap64: u8 = cm.n_ir64;
        const cap32: u8 = cm.n_ir32;
        const n64: u8 = if (e.x.lm.active) @min(cap64, e.x.lm.n_ir64) else cap64;
        const n32: u8 = if (e.x.lm.active) @min(cap32, e.x.lm.n_ir32) else cap32;
        s.e = e;
        s.ir = ir;
        s.b = b;
        s.ops = ops;
        s.pcs = pcs;
        s.self_loop = self_loop;
        s.first_write_ir = first_write_ir;
        s.alu_flags_val = no_val;
        s.packed_flags_val = no_val;
        s.stack_len = 0;
        s.consume_base = 0;
        s.consume_pos = 0;
        s.consume_end = 0;
        s.free_locs = locals_mod.FreeLocals.init(n64, n32, 0, 0, 0);
        s.pair_base_loc = cm.l_mem;
        s.pair_off = 0;
        s.pair_skip_hi = false;
        s.failed = false;
        for (0..ir.len) |i| {
            s.rem_uses[i] = ir.uses[i];
        }
    }

    inline fn isNextConsume(self: *const LowerState, v: Val) bool {
        return self.consume_pos < self.consume_end and self.stack[self.consume_pos].val == v;
    }

    fn beginConsume(self: *LowerState, inst_idx: Val) void {
        var base: u8 = self.stack_len;
        while (base > 0 and self.stack[base - 1].consumer == inst_idx) : (base -= 1) {}
        self.consume_base = base;
        self.consume_pos = base;
        self.consume_end = self.stack_len;
    }

    fn endConsume(self: *LowerState) void {
        std.debug.assert(self.consume_pos == self.consume_end);
        self.stack_len = self.consume_base;
        self.consume_base = 0;
        self.consume_pos = 0;
        self.consume_end = 0;
    }

    fn allocLocal(self: *LowerState, ty: ir_mod.Ty) u32 {
        return self.free_locs.alloc(ty) orelse {
            self.failed = true;
            return if (ty == .i32) cm.l_ir32 else cm.l_ir64;
        };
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
        self.free_locs.free(l);
        if ((l >= cm.l_ir64 and l < cm.l_ir64 + cm.n_ir64) or (l >= cm.l_ir32 and l < cm.l_ir32 + cm.n_ir32)) {
            self.ir.loc[v] = ir_mod.loc_none;
        }
    }

    /// Push value `v` onto the Wasm operand stack (either popping an already-
    /// stacked value from our multi-depth stackifier, recursively emitting a
    /// treeified pure expression, or reading its allocated local).
    fn pushVal(self: *LowerState, v: Val) void {
        if (self.consume_pos < self.consume_end and self.stack[self.consume_pos].val == v) {
            self.consume_pos += 1;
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

    inline fn swapInstAB(ir: *IrBuf, idx: Val) void {
        const inst = &ir.insts[idx];
        const tmp = inst.a;
        inst.a = inst.b;
        inst.b = tmp;
        if (inst.a != inst.b) {
            const da = ir.tomb[idx].dead_a;
            ir.tomb[idx].dead_a = ir.tomb[idx].dead_b;
            ir.tomb[idx].dead_b = da;
        }
    }

    /// Try to align `target` as the leftmost pushed operand of `root` (or of a
    /// single-use treeified commutative/compare op on its left spine) so the
    /// preceding producer can emit `local.tee` instead of `local.set` + `local.get`!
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
                    swapInstAB(ir, cur);
                    return true;
                }
                if ((inst.op == .cmp32 or inst.op == .cmp64) and leftmostIs(ir, inst.b, target, false)) {
                    swapInstAB(ir, cur);
                    inst.aux = @intFromEnum(@as(Cmp, @enumFromInt(inst.aux)).swap());
                    return true;
                }
            }
            switch (inst.op) {
                .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32, .add64, .sub64, .mul64, .mulhu64, .mulhs64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64, .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64, .rev1 => {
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
            if (leftmostIsNonPeek(ir, root, target, false, false)) return true;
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
                if (isCommutativeBin(inst.op) and leftmostIsNonPeek(ir, inst.b, target, false, false)) {
                    swapInstAB(ir, cur);
                    return true;
                }
                if ((inst.op == .cmp32 or inst.op == .cmp64) and leftmostIsNonPeek(ir, inst.b, target, false, false)) {
                    swapInstAB(ir, cur);
                    inst.aux = @intFromEnum(@as(Cmp, @enumFromInt(inst.aux)).swap());
                    return true;
                }
            }
            switch (inst.op) {
                .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32, .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64, .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64 => {
                    cur = inst.a;
                    is_root = false;
                },
                else => return false,
            }
        }
        return false;
    }

    /// Find a treeified `get_x(slot)` (emitted after `after_i`) as the leftmost
    /// pushed operand of `root` (with commutative swap), returning its `Val`.
    fn leftmostSlot(ir: *const IrBuf, root: Val, slot: u8, after_i: usize, inv: bool) ?Val {
        var cur = root;
        var cur_inv = inv;
        while (cur != no_val) {
            const inst = ir.insts[cur];
            if (!inst.fl.tree) return null;
            if (inst.op == .get_x and inst.aux == slot and cur > after_i) return cur;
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
                else => return null,
            }
        }
        return null;
    }

    fn alignLeftmostForSlot(ir: *IrBuf, root: Val, slot: u8, after_i: usize, inv: bool, root_is_stmt: bool) ?Val {
        if (root == no_val) return null;
        if (!root_is_stmt) {
            if (leftmostSlot(ir, root, slot, after_i, inv)) |gx| return gx;
            if (!ir.insts[root].fl.tree) return null;
        }
        var cur = root;
        var is_root = true;
        while (cur != no_val) {
            const inst = &ir.insts[cur];
            if (!is_root and !inst.fl.tree) return null;
            if (inst.fl.tree and inst.op == .get_x and inst.aux == slot and cur > after_i) return cur;
            const can_swap = if (is_root) (root_is_stmt or ir.uses[cur] == 1) else (inst.fl.tree and ir.uses[cur] == 1);
            if (can_swap) {
                if (isCommutativeBin(inst.op)) {
                    if (leftmostSlot(ir, inst.b, slot, after_i, false)) |gx| {
                        swapInstAB(ir, cur);
                        return gx;
                    }
                }
                if (inst.op == .cmp32 or inst.op == .cmp64) {
                    if (leftmostSlot(ir, inst.b, slot, after_i, false)) |gx| {
                        swapInstAB(ir, cur);
                        inst.aux = @intFromEnum(@as(Cmp, @enumFromInt(inst.aux)).swap());
                        return gx;
                    }
                }
            }
            switch (inst.op) {
                .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32, .add64, .sub64, .mul64, .mulhu64, .mulhs64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64, .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64, .rev1 => {
                    cur = inst.a;
                    is_root = false;
                },
                else => return null,
            }
        }
        return null;
    }

    fn treeHasBranchOrFlag(ir: *const IrBuf, v: Val) bool {
        if (v == no_val) return false;
        const inst = ir.insts[v];
        if (!inst.fl.tree) return false;
        switch (inst.op) {
            .test_cond, .pack_nzcv, .flags_ccmp, .udiv32, .sdiv32, .udiv64, .sdiv64, .rev1 => return true,
            .mem_load => return !inst.fl.sub or inst.b != no_val or treeHasBranchOrFlag(ir, inst.a),
            else => {
                if (IrBuf.hasA(inst.op) and treeHasBranchOrFlag(ir, inst.a)) return true;
                if (IrBuf.hasB(inst.op) and treeHasBranchOrFlag(ir, inst.b)) return true;
                if (IrBuf.hasC(inst.op) and treeHasBranchOrFlag(ir, inst.c)) return true;
                return false;
            },
        }
    }

    fn canCarryAcross(self: *const LowerState, j: usize) bool {
        const ni = self.ir.insts[j];
        if (ni.fl.dead or ni.op == .nop or ni.fl.tree) return true;
        if (ni.ty == .void) {
            return switch (ni.op) {
                .set_x => !ni.fl.sub and !treeHasBranchOrFlag(self.ir, ni.a),
                .mem_store => ni.fl.sub and ni.c == no_val and (ni.aux16 & (ir_mod.mem_pair_lo | ir_mod.mem_pair_hi)) == 0 and !treeHasBranchOrFlag(self.ir, ni.a) and !treeHasBranchOrFlag(self.ir, ni.b),
                else => false,
            };
        }
        return switch (ni.op) {
            .mem_load => ni.fl.sub and ni.b == no_val and (ni.aux16 & (ir_mod.mem_pair_lo | ir_mod.mem_pair_hi)) == 0 and !treeHasBranchOrFlag(self.ir, ni.a),
            .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32, .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64, .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64 => !treeHasBranchOrFlag(self.ir, ni.a) and
                (!IrBuf.hasB(ni.op) or !treeHasBranchOrFlag(self.ir, ni.b)) and
                (!IrBuf.hasC(ni.op) or !treeHasBranchOrFlag(self.ir, ni.c)),
            .mulhu64, .mulhs64 => self.e.wide_mul and !treeHasBranchOrFlag(self.ir, ni.a) and !treeHasBranchOrFlag(self.ir, ni.b),
            .udiv32 => divSafe32(self.ir, ni.b, false) and !treeHasBranchOrFlag(self.ir, ni.a) and !treeHasBranchOrFlag(self.ir, ni.b),
            .sdiv32 => divSafe32(self.ir, ni.b, true) and !treeHasBranchOrFlag(self.ir, ni.a) and !treeHasBranchOrFlag(self.ir, ni.b),
            .udiv64 => divSafe64(self.ir, ni.b, false) and !treeHasBranchOrFlag(self.ir, ni.a) and !treeHasBranchOrFlag(self.ir, ni.b),
            .sdiv64 => divSafe64(self.ir, ni.b, true) and !treeHasBranchOrFlag(self.ir, ni.a) and !treeHasBranchOrFlag(self.ir, ni.b),
            else => false,
        };
    }

    fn exprMentionsVal(ir: *const IrBuf, v: Val, target: Val) bool {
        if (v == no_val) return false;
        if (v == target) return true;
        const inst = ir.insts[v];
        if (!inst.fl.tree) return false;
        if (IrBuf.hasA(inst.op) and exprMentionsVal(ir, inst.a, target)) return true;
        if (IrBuf.hasB(inst.op) and exprMentionsVal(ir, inst.b, target)) return true;
        if (IrBuf.hasC(inst.op) and exprMentionsVal(ir, inst.c, target)) return true;
        return false;
    }

    fn instMentionsVal(ir: *const IrBuf, j: usize, target: Val) bool {
        const ni = ir.insts[j];
        if (IrBuf.hasA(ni.op) and exprMentionsVal(ir, ni.a, target)) return true;
        if (IrBuf.hasB(ni.op) and exprMentionsVal(ir, ni.b, target)) return true;
        if (IrBuf.hasC(ni.op) and exprMentionsVal(ir, ni.c, target)) return true;
        return false;
    }

    fn exprMentionsSlot(ir: *const IrBuf, v: Val, slot: u8, after_i: usize) bool {
        if (v == no_val) return false;
        const inst = ir.insts[v];
        if (!inst.fl.tree) return false;
        if (inst.op == .get_x and inst.aux == slot and v > after_i) return true;
        if (IrBuf.hasA(inst.op) and exprMentionsSlot(ir, inst.a, slot, after_i)) return true;
        if (IrBuf.hasB(inst.op) and exprMentionsSlot(ir, inst.b, slot, after_i)) return true;
        if (IrBuf.hasC(inst.op) and exprMentionsSlot(ir, inst.c, slot, after_i)) return true;
        return false;
    }

    fn instMentionsSlot(ir: *const IrBuf, j: usize, slot: u8, after_i: usize) bool {
        const ni = ir.insts[j];
        if (IrBuf.hasA(ni.op) and exprMentionsSlot(ir, ni.a, slot, after_i)) return true;
        if (IrBuf.hasB(ni.op) and exprMentionsSlot(ir, ni.b, slot, after_i)) return true;
        if (IrBuf.hasC(ni.op) and exprMentionsSlot(ir, ni.c, slot, after_i)) return true;
        return false;
    }

    fn isSiblingBinOp(self: *const LowerState, ni: Inst) bool {
        return switch (ni.op) {
            .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .cmp32, .sel32, .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .cmp64, .sel64 => true,
            .mulhu64, .mulhs64 => self.e.wide_mul,
            .udiv32 => divSafe32(self.ir, ni.b, false),
            .sdiv32 => divSafe32(self.ir, ni.b, true),
            .udiv64 => divSafe64(self.ir, ni.b, false),
            .sdiv64 => divSafe64(self.ir, ni.b, true),
            else => false,
        };
    }

    fn siblingExprAt(self: *const LowerState, j: usize) ?Val {
        const ni = self.ir.insts[j];
        if (ni.ty != .void and ni.op != .mem_load) {
            return if (self.isSiblingBinOp(ni)) @intCast(j) else null;
        }
        const cand: Val = switch (ni.op) {
            .set_x => if (!ni.fl.sub) ni.a else no_val,
            .set_nzcv => ni.a,
            .mem_load, .mem_store => if (self.memUsesAddrVal(ni.aux, ni.a)) ni.a else no_val,
            .side_exit => blk: {
                const always = if (self.ir.constVal(ni.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                break :blk if (!always) ni.a else no_val;
            },
            .term_indirect => if ((ni.b == no_val or ni.b == self.packed_flags_val) and (self.e.x.dw_written & (self.e.x.d_only | self.e.x.s_only)) == 0) ni.a else no_val,
            else => no_val,
        };
        if (cand == no_val or !self.ir.insts[cand].fl.tree) return null;
        return if (self.isSiblingBinOp(self.ir.insts[cand])) cand else null;
    }

    /// True iff `emitMemAddr` for op `k` unconditionally calls
    /// `vaImmToLocal(e, o.b, lo)` as its very first Wasm instruction,
    /// returning guest base slot `o.b` so a preceding `set_x(o.b)` can tee!
    fn memHeadUsesBaseSlot(self: *const LowerState, k: usize) ?u8 {
        const e = self.e;
        if (k >= e.x.mem.plan.len) return null;
        const p = e.x.mem.plan[k];
        if (p.mode != .head) return null;
        const o = self.ops[k];
        if (o.b == O.zr) return null;
        const is_reg = memIsReg(o.h);
        if (is_reg and !p.use_imm) return null;
        if (p.is_const) return null;
        const wb = memIsWb(o.h);
        const lo = e.x.mem.head_lo[p.cluster];
        if (!p.use_imm and !wb and @as(u64, @bitCast(lo)) == o.imm) return null;
        return o.b;
    }

    fn matchConsumerVal(self: *LowerState, j: usize, target: Val, allow_peek: bool) bool {
        const ni = self.ir.insts[j];
        if (ni.ty == .void) {
            return switch (ni.op) {
                .set_x => !ni.fl.sub and (if (allow_peek) alignLeftmostForTee(self.ir, ni.a, target, false, false) else alignLeftmostNonPeek(self.ir, ni.a, target, false)),
                .set_nzcv => if (allow_peek) alignLeftmostForTee(self.ir, ni.a, target, false, false) else alignLeftmostNonPeek(self.ir, ni.a, target, false),
                .mem_store => self.memUsesAddrVal(ni.aux, ni.a) and (if (allow_peek) alignLeftmostForTee(self.ir, ni.a, target, false, false) else alignLeftmostNonPeek(self.ir, ni.a, target, false)),
                .side_exit => blk: {
                    const always = if (self.ir.constVal(ni.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                    break :blk !always and (if (allow_peek) alignLeftmostForTee(self.ir, ni.a, target, false, false) else alignLeftmostNonPeek(self.ir, ni.a, target, false));
                },
                .term_indirect => (ni.b == no_val or ni.b == self.packed_flags_val) and
                    (self.e.x.dw_written & (self.e.x.d_only | self.e.x.s_only)) == 0 and
                    (if (allow_peek) alignLeftmostForTee(self.ir, ni.a, target, false, false) else alignLeftmostNonPeek(self.ir, ni.a, target, false)),
                .term_cond => blk: {
                    if (!allow_peek) break :blk false;
                    if (ni.fl.sub) break :blk alignLeftmostForTee(self.ir, ni.a, target, false, false);
                    const rg = self.e.rg orelse break :blk false;
                    const target_pc = self.ir.immOf(ni);
                    const t_taken = rg.memberAt(target_pc);
                    const t_fall = rg.memberAt(self.b.endPc());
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
            .mem_load => self.memUsesAddrVal(ni.aux, ni.a) and (if (allow_peek) alignLeftmostForTee(self.ir, ni.a, target, false, false) else alignLeftmostNonPeek(self.ir, ni.a, target, false)),
            .test_cond => allow_peek and leftmostIs(self.ir, testCondFirstVal(self.ir, ni.a, ni.aux16), target, false),
            .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32, .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64, .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64 => if (allow_peek)
                alignLeftmostForTee(self.ir, @intCast(j), target, false, true)
            else
                alignLeftmostNonPeek(self.ir, @intCast(j), target, true),
            .mulhu64, .mulhs64 => (allow_peek or self.e.wide_mul) and (if (allow_peek)
                alignLeftmostForTee(self.ir, @intCast(j), target, false, true)
            else
                alignLeftmostNonPeek(self.ir, ni.a, target, false)),
            .rev1 => allow_peek and alignLeftmostForTee(self.ir, @intCast(j), target, false, true),
            .udiv32 => allow_peek and leftmostIs(self.ir, if (divSafe32(self.ir, ni.b, false)) ni.a else ni.b, target, false),
            .sdiv32 => allow_peek and leftmostIs(self.ir, if (divSafe32(self.ir, ni.b, true)) ni.a else ni.b, target, false),
            .udiv64 => allow_peek and leftmostIs(self.ir, if (divSafe64(self.ir, ni.b, false)) ni.a else ni.b, target, false),
            .sdiv64 => allow_peek and leftmostIs(self.ir, if (divSafe64(self.ir, ni.b, true)) ni.a else ni.b, target, false),
            else => false,
        };
    }

    fn matchConsumerSlot(self: *LowerState, j: usize, slot: u8, after_i: usize) ?Val {
        const ni = self.ir.insts[j];
        if (ni.ty == .void) {
            return switch (ni.op) {
                .set_x => if (!ni.fl.sub) alignLeftmostForSlot(self.ir, ni.a, slot, after_i, false, false) else null,
                .set_nzcv => alignLeftmostForSlot(self.ir, ni.a, slot, after_i, false, false),
                .mem_store => blk: {
                    if (self.memUsesAddrVal(ni.aux, ni.a)) {
                        if (alignLeftmostForSlot(self.ir, ni.a, slot, after_i, false, false)) |gx| break :blk gx;
                    } else if (self.memHeadUsesBaseSlot(ni.aux) == slot) {
                        break :blk head_base_sentinel;
                    }
                    break :blk null;
                },
                .side_exit => blk: {
                    const always = if (self.ir.constVal(ni.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                    break :blk if (!always) alignLeftmostForSlot(self.ir, ni.a, slot, after_i, false, false) else null;
                },
                .term_indirect => if ((ni.b == no_val or ni.b == self.packed_flags_val) and (self.e.x.dw_written & (self.e.x.d_only | self.e.x.s_only)) == 0)
                    alignLeftmostForSlot(self.ir, ni.a, slot, after_i, false, false)
                else
                    null,
                .term_cond => blk: {
                    if (ni.fl.sub) break :blk alignLeftmostForSlot(self.ir, ni.a, slot, after_i, false, false);
                    const rg = self.e.rg orelse break :blk null;
                    const target_pc = self.ir.immOf(ni);
                    const t_taken = rg.memberAt(target_pc);
                    const t_fall = rg.memberAt(self.b.endPc());
                    if (t_taken == null and t_fall == null) break :blk null;
                    const inv = if (t_taken != null and t_fall != null) inv_blk: {
                        const pos_cur: usize = if (self.e.v2) rg.pos[rg.cur] else rg.cur;
                        const pos_tk: usize = if (self.e.v2) rg.pos[t_taken.?] else t_taken.?;
                        const same_cl_tk = !self.e.v2 or rg.cl[t_taken.?] == rg.cl[rg.cur];
                        break :inv_blk same_cl_tk and pos_tk == pos_cur + 1;
                    } else (t_taken == null and t_fall != null);
                    break :blk alignLeftmostForSlot(self.ir, ni.a, slot, after_i, inv, false);
                },
                else => null,
            };
        }
        return switch (ni.op) {
            .mem_load => blk: {
                if (self.memUsesAddrVal(ni.aux, ni.a)) {
                    if (alignLeftmostForSlot(self.ir, ni.a, slot, after_i, false, false)) |gx| break :blk gx;
                } else if (self.memHeadUsesBaseSlot(ni.aux) == slot) {
                    break :blk head_base_sentinel;
                }
                break :blk null;
            },
            .test_cond => leftmostSlot(self.ir, testCondFirstVal(self.ir, ni.a, ni.aux16), slot, after_i, false),
            .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32, .add64, .sub64, .mul64, .mulhu64, .mulhs64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64, .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64, .rev1 => alignLeftmostForSlot(self.ir, @intCast(j), slot, after_i, false, true),
            .udiv32 => leftmostSlot(self.ir, if (divSafe32(self.ir, ni.b, false)) ni.a else ni.b, slot, after_i, false),
            .sdiv32 => leftmostSlot(self.ir, if (divSafe32(self.ir, ni.b, true)) ni.a else ni.b, slot, after_i, false),
            .udiv64 => leftmostSlot(self.ir, if (divSafe64(self.ir, ni.b, false)) ni.a else ni.b, slot, after_i, false),
            .sdiv64 => leftmostSlot(self.ir, if (divSafe64(self.ir, ni.b, true)) ni.a else ni.b, slot, after_i, false),
            else => null,
        };
    }

    fn slotOfLocal(loc_i: u32) ?u8 {
        if (loc_i >= cm.l_xbase and loc_i < cm.l_xbase + 32) return @intCast(loc_i - cm.l_xbase);
        if (loc_i == cm.l_tpidr) return O.tpidr_slot;
        return null;
    }

    /// Multi-depth LIFO stackifier: finds a downstream consumer `j > cur_i` for
    /// `target` (supporting nested LIFO-A carry across straight-line ops/set_x/
    /// non-faulting mem ops AND sibling LIFO-B 2/3-operand stack passing!).
    fn findStackConsumer(self: *LowerState, cur_i: usize, loc_i: u32, allow_peek: bool) ?StackSlot {
        if (self.stack_len >= max_stack_depth) return null;
        const target: Val = @intCast(cur_i);
        const gpr_slot: ?u8 = if (allow_peek and loc_i != ir_mod.loc_none) slotOfLocal(loc_i) else null;
        const n: usize = self.ir.len;
        const limit_j: usize = if (self.stack_len > 0) self.stack[self.stack_len - 1].consumer else n - 1;
        var steps: u8 = 0;
        var j = cur_i + 1;
        while (j <= limit_j and j < n and steps < 16) : (j += 1) {
            const ni = self.ir.insts[j];
            if (ni.fl.dead or ni.op == .nop or ni.fl.tree) continue;
            if (ni.op == .set_x) {
                if (ni.fl.sub) {
                    if (self.stack_len > 0) break;
                    continue;
                }
                // Coalesced `set_x` emits 0 Wasm bytes: skip past it!
                if (ni.a == target and loc_i == cm.local(ni.aux)) continue;
                if (ni.a != no_val and !self.ir.insts[ni.a].fl.tree and self.ir.loc[ni.a] == cm.local(ni.aux)) continue;
            }
            steps += 1;

            // LIFO-B: sibling operand of the consumer already waiting on top of `self.stack`
            // (including binary/ternary ops treeified into `set_x`/`mem_load`/`mem_store`/`side_exit`!).
            if (self.stack_len > 0 and j == self.stack[self.stack_len - 1].consumer) {
                const expr_idx = self.siblingExprAt(j) orelse break;
                const expr = self.ir.insts[expr_idx];
                var k_on: u8 = 0;
                while (k_on < self.stack_len and self.stack[self.stack_len - 1 - k_on].consumer == j) : (k_on += 1) {}
                if (k_on == 1 and expr.a == self.stack[self.stack_len - 1].val) {
                    const matched = if (allow_peek)
                        alignLeftmostForTee(self.ir, expr.b, target, false, false)
                    else
                        alignLeftmostNonPeek(self.ir, expr.b, target, false);
                    if (matched) return .{ .val = target, .consumer = @intCast(j) };
                    if (gpr_slot) |gs| {
                        if (alignLeftmostForSlot(self.ir, expr.b, gs, cur_i, false, false)) |gx| {
                            return .{ .val = gx, .consumer = @intCast(j) };
                        }
                    }
                } else if (k_on == 2 and (expr.op == .sel32 or expr.op == .sel64) and
                    expr.a == self.stack[self.stack_len - 2].val and expr.b == self.stack[self.stack_len - 1].val)
                {
                    const matched = if (allow_peek)
                        alignLeftmostForTee(self.ir, expr.c, target, false, false)
                    else
                        alignLeftmostNonPeek(self.ir, expr.c, target, false);
                    if (matched) return .{ .val = target, .consumer = @intCast(j) };
                    if (gpr_slot) |gs| {
                        if (alignLeftmostForSlot(self.ir, expr.c, gs, cur_i, false, false)) |gx| {
                            return .{ .val = gx, .consumer = @intCast(j) };
                        }
                    }
                }
                break;
            }

            // LIFO-A (or stack empty): check slot 0 match at `j`.
            if (self.stack_len == 0 or self.canCarryAcross(j)) {
                if (self.matchConsumerVal(j, target, allow_peek)) {
                    return .{ .val = target, .consumer = @intCast(j) };
                }
                if (gpr_slot) |gs| {
                    if (self.matchConsumerSlot(j, gs, cur_i)) |gx| {
                        return .{ .val = gx, .consumer = @intCast(j) };
                    }
                }
            }

            // Cannot carry across `j` if `j` is a barrier, reads `target`, or overwrites `gpr_slot`.
            if (!self.canCarryAcross(j)) break;
            if (instMentionsVal(self.ir, j, target)) break;
            if (gpr_slot) |gs| {
                if (ni.op == .set_x and ni.aux == gs) break;
                if (ni.ty != .void and self.ir.loc[j] == cm.local(gs)) break;
                if (instMentionsSlot(self.ir, j, gs, cur_i)) break;
            }
        }
        return null;
    }

    /// Find a downstream consumer reading `get_x(slot)` after `set_x(slot, ...)`
    /// so `set_x` emits `local.tee $slot` instead of `local.set $slot; ... local.get $slot`!
    fn findStackConsumerForSlot(self: *LowerState, cur_i: usize, slot: u8) ?StackSlot {
        if (self.stack_len >= max_stack_depth) return null;
        if (slot >= 32 and slot != O.tpidr_slot) return null;
        const n: usize = self.ir.len;
        const limit_j: usize = if (self.stack_len > 0) self.stack[self.stack_len - 1].consumer else n - 1;
        var steps: u8 = 0;
        var j = cur_i + 1;
        while (j <= limit_j and j < n and steps < 16) : (j += 1) {
            const ni = self.ir.insts[j];
            if (ni.fl.dead or ni.op == .nop or ni.fl.tree) continue;
            if (ni.op == .set_x) {
                if (ni.fl.sub) {
                    if (self.stack_len > 0) break;
                    continue;
                }
                if (ni.a != no_val and !self.ir.insts[ni.a].fl.tree and self.ir.loc[ni.a] == cm.local(ni.aux)) {
                    if (ni.aux == slot) break;
                    continue;
                }
            }
            steps += 1;

            if (self.stack_len > 0 and j == self.stack[self.stack_len - 1].consumer) {
                const expr_idx = self.siblingExprAt(j) orelse break;
                const expr = self.ir.insts[expr_idx];
                var k_on: u8 = 0;
                while (k_on < self.stack_len and self.stack[self.stack_len - 1 - k_on].consumer == j) : (k_on += 1) {}
                if (k_on == 1 and expr.a == self.stack[self.stack_len - 1].val) {
                    if (alignLeftmostForSlot(self.ir, expr.b, slot, cur_i, false, false)) |gx| {
                        return .{ .val = gx, .consumer = @intCast(j) };
                    }
                } else if (k_on == 2 and (expr.op == .sel32 or expr.op == .sel64) and
                    expr.a == self.stack[self.stack_len - 2].val and expr.b == self.stack[self.stack_len - 1].val)
                {
                    if (alignLeftmostForSlot(self.ir, expr.c, slot, cur_i, false, false)) |gx| {
                        return .{ .val = gx, .consumer = @intCast(j) };
                    }
                }
                break;
            }

            if (self.stack_len == 0 or self.canCarryAcross(j)) {
                if (self.matchConsumerSlot(j, slot, cur_i)) |gx| {
                    return .{ .val = gx, .consumer = @intCast(j) };
                }
            }

            if (!self.canCarryAcross(j)) break;
            if (ni.op == .set_x and ni.aux == slot) break;
            if (ni.ty != .void and self.ir.loc[j] == cm.local(slot)) break;
            if (instMentionsSlot(self.ir, j, slot, cur_i)) break;
        }
        return null;
    }

    /// Push value `v` WITHOUT decrementing `rem_uses` (used when lazy flags
    /// or `div`/`rev1` read the same operand more than once in one lowering).
    fn peekVal(self: *LowerState, v: Val) void {
        if (self.consume_pos < self.consume_end and self.stack[self.consume_pos].val == v) {
            self.consume_pos += 1;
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
            .pc_rel => self.e.emitPcDelta(self.ir.immOf(inst)),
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
            self.beginConsume(@intCast(i));
            if (inst.ty == .void) {
                if (inst.op == .set_x and inst.fl.sub) {
                    self.endConsume();
                    continue;
                }
                if (inst.op == .set_x) {
                    if (!self.ir.insts[inst.a].fl.tree and self.ir.loc[inst.a] == cm.local(inst.aux)) {
                        self.releaseVal(inst.a);
                        self.endConsume();
                    } else {
                        self.pushVal(inst.a);
                        self.endConsume();
                        if (self.findStackConsumerForSlot(i, inst.aux)) |slot| {
                            self.e.tee(cm.local(inst.aux));
                            self.stack[self.stack_len] = slot;
                            self.stack_len += 1;
                        } else {
                            cm.set(self.e, inst.aux);
                        }
                    }
                } else {
                    self.emitStmt(@intCast(i));
                    self.endConsume();
                }
            } else if ((inst.op == .mulhu64 or inst.op == .mulhs64) and self.e.wide_mul and
                (self.ir.uses[i] == 0 or self.ir.uses[i] > 1 or self.ir.loc[i] != ir_mod.loc_none))
            {
                // Direct `i64.mul_wide_{u,s}` store: `local.set $dst; drop` saves
                // `local.set l_t; local.get l_t` (2 ops, 4 B) on every umulh/smulh!
                self.pushVal(inst.a);
                self.pushVal(inst.b);
                self.e.op(0xfc);
                self.e.uleb(if (inst.op == .mulhs64) 0x15 else 0x16);
                self.endConsume();
                if (self.ir.uses[i] == 0) {
                    self.e.op(W.drop);
                    self.e.op(W.drop);
                } else {
                    const l: u32 = if (self.ir.loc[i] != ir_mod.loc_none)
                        self.ir.loc[i]
                    else blk: {
                        const nl = self.allocLocal(inst.ty);
                        if (self.failed) return false;
                        self.ir.loc[i] = @intCast(nl);
                        break :blk nl;
                    };
                    self.e.set(l);
                    self.e.op(W.drop);
                    if (self.findStackConsumer(i, l, true)) |slot| {
                        self.e.get(l);
                        self.stack[self.stack_len] = slot;
                        self.stack_len += 1;
                    }
                }
            } else {
                self.emitExpr(@intCast(i));
                self.endConsume();
                if (self.ir.uses[i] == 0) {
                    self.e.op(W.drop);
                } else if (self.ir.uses[i] == 1 and self.ir.loc[i] == ir_mod.loc_none) {
                    if (self.findStackConsumer(i, ir_mod.loc_none, false)) |slot| {
                        self.stack[self.stack_len] = slot;
                        self.stack_len += 1;
                    } else {
                        const nl = self.allocLocal(inst.ty);
                        if (self.failed) return false;
                        self.ir.loc[i] = @intCast(nl);
                        if (self.findStackConsumer(i, nl, true)) |slot| {
                            self.e.tee(nl);
                            self.stack[self.stack_len] = slot;
                            self.stack_len += 1;
                        } else {
                            self.e.set(nl);
                        }
                    }
                } else {
                    const l: u32 = if (self.ir.loc[i] != ir_mod.loc_none)
                        self.ir.loc[i]
                    else blk: {
                        const nl = self.allocLocal(inst.ty);
                        if (self.failed) return false;
                        self.ir.loc[i] = @intCast(nl);
                        break :blk nl;
                    };
                    if (self.findStackConsumer(i, l, true)) |slot| {
                        self.e.tee(l);
                        self.stack[self.stack_len] = slot;
                        self.stack_len += 1;
                    } else {
                        self.e.set(l);
                    }
                }
            }
            if (!self.e.ok) return true;
            if (self.failed) return false;
        }
        std.debug.assert(self.stack_len == 0);
        alu.exactNow(self.e);
        self.alu_flags_val = no_val;
        return !self.failed;
    }

    const no_cache_slot: u3 = 7;

    inline fn lHost(e: *const Emit) u32 {
        return if (e.hasPtrs()) cm.l_mem32 else cm.l_mem;
    }
    fn keepHost(e: *Emit) void {
        if (e.hasPtrs()) {
            e.tee(cm.l_mem32);
            return;
        }
        if (e.mem32) e.op(W.i64_ext_u);
        e.tee(cm.l_mem);
        e.addr();
    }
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
    inline fn guestVmem(e: *Emit, code: u32, off: u64) void {
        if (e.hw_mmu) {
            e.vmem1(code, 0, off);
        } else {
            e.vop(code);
            e.uleb(0);
            e.uleb(off);
        }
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
            .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w, .str8_w, .str16_w, .str32_w, .str64_w, .ldp32_w, .ldp64_w, .stp32_w, .stp64_w => true,
            else => false,
        };
    }

    fn memSize(h: O.H) u64 {
        return switch (h) {
            .ldr8_i, .ldr8_r, .ldr8_w, .str8_i, .str8_r, .str8_w => 1,
            .ldr16_i, .ldr16_r, .ldr16_w, .str16_i, .str16_r, .str16_w => 2,
            .ldr32_i, .ldr32_r, .ldr32_w, .str32_i, .str32_r, .str32_w => 4,
            .ldp32, .ldp32_w, .stp32, .stp32_w => 8,
            .ldp64, .ldp64_w, .stp64, .stp64_w => 16,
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

    const MemAddrRes = struct {
        off: u64,
        base_loc: ?u32 = null,
    };

    /// If `va` is a non-stacked `i64` local (`get_x(s)` or an allocated `i64` local),
    /// return its virtual local ID so `hwPermCheckVal` can read it directly without
    /// copying into `cm.l_va` (eliminates `local.get; local.set l_va; local.get l_va`!).
    fn directVaLocal(self: *const LowerState, va: Val) ?u32 {
        if (va == no_val or self.isNextConsume(va)) return null;
        const inst = self.ir.insts[va];
        if (!inst.fl.tree) {
            const l = self.ir.loc[va];
            if (l != ir_mod.loc_none and l != ir_mod.loc_tree) return l;
            return null;
        }
        if (inst.op == .get_x and inst.aux != O.zr) return cm.local(inst.aux);
        return null;
    }

    /// Emit `hwPermCheck` / `hwPermCheckSpan` for SSA `va`, avoiding redundant
    /// `cm.l_va` copies, `set+get` pairs, `i32.wrap_i64` on `zext32` pointers,
    /// and `hi32` checks when `zmask[va] <= 0xffff_ffff`.
    fn emitHwPermForVa(self: *LowerState, inst_v: Val, k: usize, pc: u64, va: Val, lazy_f: Val, is_write: bool, size: u64, span: u64, set_span_flag: bool) void {
        const e = self.e;
        const hi32_zero = self.ir.zmask[va] <= u32_mask;
        // Fast path 1: `va = zext32(v32)` (treeified, not pre-stacked, no lazy_f):
        // already an `i32` `< 4 GiB` -> ZERO `i32.wrap_i64`, ZERO `hi32`, ZERO `l_va`!
        if (lazy_f == no_val and e.hasPtrs() and !self.isNextConsume(va)) {
            const vi = self.ir.insts[va];
            if (vi.fl.tree and vi.op == .zext32) {
                self.pushVal(vi.a);
                self.releaseVal(va);
                e.hwPermCheckVa32(k, pc, is_write, size, span, set_span_flag);
                return;
            }
        }
        // Fast path 2: `va` already lives in an `i64` local (and no lazy_f to emit first).
        if (lazy_f == no_val) {
            if (self.directVaLocal(va)) |vloc| {
                self.releaseVal(va);
                e.hwPermCheckVal(k, pc, is_write, size, span, set_span_flag, vloc, false, hi32_zero);
                return;
            }
            // Fast path 3: `va` computed on stack (no `emitMemFlags` in between) ->
            // `tee l_va; i32.wrap_i64` eliminates `local.set l_va; local.get l_va`!
            self.pushVal(va);
            e.hwPermCheckVal(k, pc, is_write, size, span, set_span_flag, cm.l_va, true, hi32_zero);
            return;
        }
        self.pushVal(va);
        e.set(cm.l_va);
        self.emitMemFlags(inst_v, lazy_f, k);
        e.hwPermCheckVal(k, pc, is_write, size, span, set_span_flag, cm.l_va, false, hi32_zero);
    }

    /// Push `(i32)va` for `memory 1` (`.iv_use`, `.use`/`.hoist_use` uncached),
    /// skipping `i32.wrap_i64` when `va = zext32(v32)` and folding small positive
    /// offsets into `memarg.offset` when provably `< 4 GiB` without wrap.
    fn pushVa32Mem1(self: *LowerState, va: Val) u64 {
        const e = self.e;
        if (!self.isNextConsume(va)) {
            const vi = self.ir.insts[va];
            if (vi.fl.tree and vi.op == .zext32) {
                self.pushVal(vi.a);
                self.releaseVal(va);
                return 0;
            }
            if (vi.fl.tree and vi.op == .add64) {
                if (self.ir.constVal(vi.b)) |kb| {
                    if (kb <= 4095 and self.ir.zmask[vi.a] <= u32_mask - kb) {
                        const base_i = self.ir.insts[vi.a];
                        if (base_i.fl.tree and base_i.op == .zext32) {
                            self.pushVal(base_i.a);
                            self.releaseVal(vi.a);
                        } else {
                            self.pushVal(vi.a);
                            e.op(W.i32_wrap);
                        }
                        self.releaseVal(vi.b);
                        self.releaseVal(va);
                        return kb;
                    }
                }
            }
        }
        self.pushVal(va);
        e.op(W.i32_wrap);
        return 0;
    }

    /// Emit the address calculation + TLB/hw_mmu check (reusing `e.x.mem.plan`),
    /// leaving the guest memory operand on stack and returning the static byte offset
    /// plus the cached base local (if already saved in a local).
    fn emitMemAddr(self: *LowerState, inst_v: Val, k: usize, va: Val, lazy_f: Val, is_write: bool) MemAddrRes {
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
                    if (e.hw_mmu) {
                        if (p.is_pic) e.hwPermCheckPic(k, pc, is_write, cva, size) else e.hwPermCheckConst(k, pc, is_write, cva, size);
                    } else {
                        if (p.is_pic) e.tlbCheckPic(k, pc, tlb_off, cva, size) else e.tlbCheckConst(k, pc, tlb_off, cva, size);
                    }
                    return .{ .off = 0 };
                }
                if (self.ir.constVal(va)) |cva| {
                    if (e.hw_mmu or (cva & 4095) + size <= 4096) {
                        self.releaseTree(va);
                        self.emitMemFlags(inst_v, lazy_f, k);
                        if (e.hw_mmu)
                            e.hwPermCheckConst(k, pc, is_write, cva, size)
                        else
                            e.tlbCheckConst(k, pc, tlb_off, cva, size);
                        return .{ .off = 0 };
                    }
                }
                if (e.hw_mmu) {
                    self.emitHwPermForVa(inst_v, k, pc, va, lazy_f, is_write, size, size, false);
                } else {
                    self.pushVal(va);
                    e.set(cm.l_va);
                    self.emitMemFlags(inst_v, lazy_f, k);
                    e.tlbCheck(k, pc, tlb_off, size);
                }
                return .{ .off = 0 };
            },
            .iv_use => {
                if (e.hw_mmu) {
                    return .{ .off = self.pushVa32Mem1(va) };
                }
                self.pushVal(va);
                e.addr();
                e.get(lIvAdd(e, p.slot));
                if (!e.hasPtrs()) e.addr();
                e.op(if (e.mem32) W.i32_add else W.i64_add);
                return .{ .off = 0 };
            },
            .head => {
                const lo = e.x.mem.head_lo[p.cluster];
                const span = e.x.mem.head_span[p.cluster];
                const chk_off: u64 = if (p.is_write) jc.tlb_w_off else jc.tlb_r_off;
                const cur_m: usize = if (e.rg) |rg| rg.cur else 0;
                const is_narrow = ((e.x.mem.narrow >> @intCast(cur_m)) & 1 != 0) or @as(u64, span) + 1 == size;
                if (is_reg and !p.use_imm) {
                    if (e.hw_mmu) {
                        self.emitHwPermForVa(inst_v, k, pc, va, lazy_f, p.is_write, size, @as(u64, span) + 1, !is_narrow);
                    } else {
                        self.pushVal(va);
                        e.set(cm.l_va);
                        self.emitMemFlags(inst_v, lazy_f, k);
                        if (is_narrow)
                            e.tlbCheck(k, pc, chk_off, @as(u64, span) + 1)
                        else
                            e.tlbCheckSpan(k, pc, chk_off, @as(u64, span) + 1);
                    }
                } else if (p.is_const) {
                    self.releaseTree(va);
                    self.emitMemFlags(inst_v, lazy_f, k);
                    if (e.hw_mmu) {
                        if (p.is_pic)
                            e.hwPermCheckPic(k, pc, p.is_write, @bitCast(lo), @as(u64, span) + 1)
                        else
                            e.hwPermCheckConst(k, pc, p.is_write, @bitCast(lo), @as(u64, span) + 1);
                    } else {
                        if (p.is_pic)
                            e.tlbCheckPic(k, pc, chk_off, @bitCast(lo), @as(u64, span) + 1)
                        else
                            e.tlbCheckConst(k, pc, chk_off, @bitCast(lo), @as(u64, span) + 1);
                    }
                } else {
                    if (!p.use_imm and !wb and o.b != O.zr and @as(u64, @bitCast(lo)) == o.imm) {
                        if (e.hw_mmu) {
                            self.emitHwPermForVa(inst_v, k, pc, va, lazy_f, p.is_write, size, @as(u64, span) + 1, !is_narrow);
                        } else {
                            self.pushVal(va);
                            e.set(cm.l_va);
                            self.emitMemFlags(inst_v, lazy_f, k);
                            if (is_narrow)
                                e.tlbCheck(k, pc, chk_off, @as(u64, span) + 1)
                            else
                                e.tlbCheckSpan(k, pc, chk_off, @as(u64, span) + 1);
                        }
                    } else {
                        self.releaseTree(va);
                        const off_lo: u64 = @bitCast(lo);
                        const consumed_head = self.isNextConsume(head_base_sentinel);
                        if (consumed_head) self.consume_pos += 1;
                        if (e.hw_mmu and lazy_f == no_val and !consumed_head and o.b != O.zr and off_lo == 0) {
                            e.hwPermCheckVal(k, pc, p.is_write, size, @as(u64, span) + 1, !is_narrow, cm.local(o.b), false, false);
                        } else if (e.hw_mmu and lazy_f == no_val and (consumed_head or o.b != O.zr)) {
                            if (!consumed_head) cm.get(e, o.b);
                            if (off_lo != 0) {
                                e.k64(off_lo);
                                e.op(W.i64_add);
                            }
                            e.hwPermCheckVal(k, pc, p.is_write, size, @as(u64, span) + 1, !is_narrow, cm.l_va, true, false);
                        } else {
                            if (consumed_head) {
                                if (off_lo != 0) {
                                    e.k64(off_lo);
                                    e.op(W.i64_add);
                                }
                                e.set(cm.l_va);
                            } else {
                                vaImmToLocal(e, o.b, off_lo);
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
                    }
                }
                if (p.slot == no_cache_slot) return .{ .off = p.delta };
                const l_base = lCache(e, p.slot);
                if (e.hasPtrs()) {
                    e.tee(l_base);
                } else {
                    if (e.mem32) e.op(W.i64_ext_u);
                    e.tee(l_base);
                    e.addr();
                }
                return .{ .off = p.delta, .base_loc = l_base };
            },
            .use => {
                if (p.slot == no_cache_slot) {
                    if (p.is_const) {
                        self.releaseTree(va);
                        const cva: u64 = @as(u64, @bitCast(e.x.mem.head_lo[p.cluster])) +% p.delta;
                        if (p.is_pic) {
                            e.emitPc(cva);
                            e.op(W.i32_wrap);
                        } else {
                            e.k32(@bitCast(@as(u32, @truncate(cva))));
                        }
                        return .{ .off = 0 };
                    }
                    return .{ .off = self.pushVa32Mem1(va) };
                }
                self.releaseTree(va);
                const l_base = lCache(e, p.slot);
                hostOf(e, l_base);
                return .{ .off = p.delta, .base_loc = l_base };
            },
            .hoist_use => {
                if (p.slot == no_cache_slot) {
                    return .{ .off = self.pushVa32Mem1(va) };
                }
                self.releaseTree(va);
                const l_base = lHoist(e, p.slot);
                hostOf(e, l_base);
                return .{ .off = p.delta, .base_loc = l_base };
            },
            .rg_hoist_use => {
                self.releaseTree(va);
                const l_base = lHoist(e, p.slot);
                hostOf(e, l_base);
                return .{ .off = p.delta, .base_loc = l_base };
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
                        if (h.is_pic)
                            e.hwPermCheckPic(k, pc, h.is_write, @bitCast(h.min_off), 1)
                        else
                            e.hwPermCheckConst(k, pc, h.is_write, @bitCast(h.min_off), 1);
                    } else {
                        vaImmToLocal(e, h.reg, @bitCast(h.min_off));
                        e.hwPermCheckSpan(k, pc, h.is_write, @as(u64, h.span) + 1);
                    }
                } else if (h.is_const) {
                    if (h.is_pic)
                        e.tlbCheckPic(k, pc, chk_off, @bitCast(h.min_off), 1)
                    else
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
                return .{ .off = p.delta, .base_loc = l_base };
            },
        }
    }

    fn emitMemLoad(self: *LowerState, v: Val) void {
        const inst = self.ir.insts[v];
        const e = self.e;
        const sz = inst.aux16 & ir_mod.mem_sz_mask;
        const is_signed = (inst.aux16 & ir_mod.mem_signed) != 0;
        const is_w32m = (inst.aux16 & ir_mod.mem_w32_mask) != 0;
        const off: u64 = if ((inst.aux16 & ir_mod.mem_pair_hi) != 0) blk: {
            hostOf(e, self.pair_base_loc);
            break :blk self.pair_off + (@as(u64, 1) << @intCast(sz));
        } else blk: {
            const res = self.emitMemAddr(v, inst.aux, inst.a, inst.b, false);
            if ((inst.aux16 & ir_mod.mem_pair_lo) != 0) {
                const has_hi = (v + 1 < self.ir.len) and !self.ir.insts[v + 1].fl.dead and
                    self.ir.insts[v + 1].op == .mem_load and (self.ir.insts[v + 1].aux16 & ir_mod.mem_pair_hi) != 0;
                if (has_hi) {
                    if (res.base_loc) |bl| {
                        self.pair_base_loc = bl;
                    } else {
                        keepHost(e);
                        self.pair_base_loc = lHost(e);
                    }
                    self.pair_off = res.off;
                }
            }
            break :blk res.off;
        };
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
        const sz = inst.aux16 & ir_mod.mem_sz_mask;
        if ((inst.aux16 & ir_mod.mem_pair_hi) != 0) {
            if (self.pair_skip_hi) {
                self.pair_skip_hi = false;
                self.releaseTree(inst.b);
                return;
            }
            hostOf(e, self.pair_base_loc);
            const hi_off = self.pair_off + (@as(u64, 1) << @intCast(sz));
            if (!inst.fl.w32 and sz <= 2) {
                if (self.ir.constVal(inst.b)) |kv| {
                    e.k32(@bitCast(@as(u32, @truncate(kv))));
                    const opc32: u8 = switch (sz) {
                        0 => 0x3a,
                        1 => 0x3b,
                        else => 0x36,
                    };
                    guestMem(e, opc32, 0, hi_off);
                    self.releaseVal(inst.b);
                    return;
                }
            }
            self.pushVal(inst.b);
            const opc: u8 = if (inst.fl.w32) switch (sz) {
                0 => 0x3a,
                1 => 0x3b,
                else => 0x36,
            } else switch (sz) {
                0 => 0x3c,
                1 => 0x3d,
                2 => 0x3e,
                else => W.i64_store,
            };
            guestMem(e, opc, 0, hi_off);
            return;
        }
        // Fast zero-pair store for STP (including SSA-propagated zeros!):
        // STP W=0, W=0 -> single i64.store 0; STP X=0, X=0 -> single v128.store 0!
        if ((inst.aux16 & ir_mod.mem_pair_lo) != 0 and v + 1 < self.ir.len) {
            const hi = self.ir.insts[v + 1];
            if (!hi.fl.dead and hi.op == .mem_store and (hi.aux16 & ir_mod.mem_pair_hi) != 0) {
                if (self.ir.constVal(inst.b) == 0 and self.ir.constVal(hi.b) == 0) {
                    if (sz == 2) {
                        const res = self.emitMemAddr(v, inst.aux, inst.a, inst.c, true);
                        e.k64(0);
                        guestMem(e, W.i64_store, 0, res.off);
                        self.pair_skip_hi = true;
                        self.releaseTree(inst.b);
                        self.releaseVal(inst.c);
                        return;
                    } else if (sz == 3 and e.simd) {
                        const res = self.emitMemAddr(v, inst.aux, inst.a, inst.c, true);
                        e.vop(cm.S.v128_const);
                        e.ops(&([_]u8{0} ** 16));
                        guestVmem(e, cm.S.v128_store, res.off);
                        self.pair_skip_hi = true;
                        self.releaseTree(inst.b);
                        self.releaseVal(inst.c);
                        return;
                    }
                }
            }
        }
        const res = self.emitMemAddr(v, inst.aux, inst.a, inst.c, true);
        if ((inst.aux16 & ir_mod.mem_pair_lo) != 0) {
            if (res.base_loc) |bl| {
                self.pair_base_loc = bl;
            } else {
                keepHost(e);
                self.pair_base_loc = lHost(e);
            }
            self.pair_off = res.off;
        }
        const off = res.off;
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
                    const no_check = (jit.family(o.h) == .mem or LiftState.isVecMem(e, o)) and k < e.x.mem.plan.len and switch (e.x.mem.plan[k].mode) {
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
            .refund_jl => {
                if (!e.no_budget) {
                    e.get(jc.l_jl);
                    e.k64(inst.aux);
                    e.k64(0);
                    self.pushCond(inst.a);
                    e.op(W.select);
                    e.op(W.i64_add);
                    e.set(jc.l_jl);
                } else {
                    self.releaseTree(inst.a);
                }
            },
            .side_exit => {
                const k: usize = inst.aux;
                const target = self.ir.immOf(inst);
                const always = if (self.ir.constVal(inst.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                const const_tk = if (!always) self.constNzcvOnEdge(inst.a, inst.b, true) else null;
                if (!always) {
                    self.pushCond(inst.a);
                    if (const_tk == null and inst.b != no_val and self.packed_flags_val != inst.b and self.flagsAlwaysExitPacked(v, inst.b)) {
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
                        self.syncFlagsForTargetConst(inst.b, t, const_tk);
                    } else {
                        self.syncFlagsForExitConst(inst.b, const_tk);
                    }
                    e.regionSide(rg, target, k, self.b);
                } else {
                    self.syncFlagsForExitConst(inst.b, const_tk);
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
                        if (inst.fl.w32) e.emitRasPush(rg, self.b.endPc());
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
                const const_tk = self.constNzcvOnEdge(inst.a, inst.b, true);
                const const_fl = self.constNzcvOnEdge(inst.a, inst.b, false);
                if (inst.fl.sub) { // self_loop
                    self.pushCond(inst.a);
                    if (const_tk == null and const_fl == null and inst.b != no_val and self.packed_flags_val != inst.b and !e.x.alu.head_dead and !e.x.alu.loop_lazy and !self.isSingleDeadTarget(self.b.endPc())) {
                        self.syncFlagsForExit(inst.b);
                        self.packed_flags_val = inst.b;
                    }
                    e.open(W.@"if", W.void_t);
                    self.emitBackEdgeConst(inst.b, const_tk);
                    e.close();
                    if (e.rg) |rg| {
                        if (rg.memberAt(self.b.endPc())) |t| {
                            self.syncFlagsForTargetConst(inst.b, t, const_fl);
                            e.toMember(rg, t);
                        } else {
                            self.syncFlagsForExitConst(inst.b, const_fl);
                            e.exit(self.b.endPc(), jc.code_done);
                        }
                    } else {
                        self.syncFlagsForExitConst(inst.b, const_fl);
                        e.exit(self.b.endPc(), jc.code_done);
                    }
                } else if (e.rg) |rg| {
                    const t_taken = rg.memberAt(target);
                    const t_fall = rg.memberAt(self.b.endPc());
                    if (t_taken == null and t_fall == null) {
                        jit.syncDw(e);
                        self.syncFlagsForExit(inst.b);
                        if (e.pic_pc) {
                            e.k64(target -% e.pc_base);
                            e.k64(self.b.endPc() -% e.pc_base);
                            self.pushCond(inst.a);
                            e.op(W.select);
                            e.emitPcBase();
                            e.op(W.i64_add);
                        } else {
                            e.k64(target);
                            e.k64(self.b.endPc());
                            self.pushCond(inst.a);
                            e.op(W.select);
                        }
                        e.set(cm.l_npc);
                        e.k64(jc.code_done);
                        e.set(cm.l_code);
                    } else if (t_taken != null and t_fall != null) {
                        const pos_cur: usize = if (e.v2) rg.pos[rg.cur] else rg.cur;
                        const pos_tk: usize = if (e.v2) rg.pos[t_taken.?] else t_taken.?;
                        const same_cl_tk = !e.v2 or rg.cl[t_taken.?] == rg.cl[rg.cur];
                        const pack_once = const_tk == null and const_fl == null and inst.b != no_val and self.packed_flags_val != inst.b and !self.isSingleDeadTarget(target) and !self.isSingleDeadTarget(self.b.endPc());
                        if (same_cl_tk and pos_tk == pos_cur + 1) {
                            self.pushCondInverted(inst.a);
                            if (pack_once) {
                                self.syncFlagsForExit(inst.b);
                                self.packed_flags_val = inst.b;
                            }
                            e.open(W.@"if", W.void_t);
                            self.syncFlagsForTargetConst(inst.b, t_fall.?, const_fl);
                            e.toMember(rg, t_fall.?);
                            e.close();
                            self.syncFlagsForTargetConst(inst.b, t_taken.?, const_tk);
                            e.toMember(rg, t_taken.?);
                        } else {
                            self.pushCond(inst.a);
                            if (pack_once) {
                                self.syncFlagsForExit(inst.b);
                                self.packed_flags_val = inst.b;
                            }
                            e.open(W.@"if", W.void_t);
                            self.syncFlagsForTargetConst(inst.b, t_taken.?, const_tk);
                            e.toMember(rg, t_taken.?);
                            e.close();
                            self.syncFlagsForTargetConst(inst.b, t_fall.?, const_fl);
                            e.toMember(rg, t_fall.?);
                        }
                    } else if (t_taken) |t| {
                        self.pushCond(inst.a);
                        if (const_tk == null and const_fl == null and inst.b != no_val and self.packed_flags_val != inst.b and !self.isSingleDeadTarget(target)) {
                            self.syncFlagsForExit(inst.b);
                            self.packed_flags_val = inst.b;
                        }
                        e.open(W.@"if", W.void_t);
                        self.syncFlagsForTargetConst(inst.b, t, const_tk);
                        e.toMember(rg, t);
                        e.close();
                        self.syncFlagsForExitConst(inst.b, const_fl);
                        e.exit(self.b.endPc(), jc.code_done);
                    } else {
                        self.pushCondInverted(inst.a);
                        if (const_tk == null and const_fl == null and inst.b != no_val and self.packed_flags_val != inst.b and !self.isSingleDeadTarget(self.b.endPc())) {
                            self.syncFlagsForExit(inst.b);
                            self.packed_flags_val = inst.b;
                        }
                        e.open(W.@"if", W.void_t);
                        self.syncFlagsForTargetConst(inst.b, t_fall.?, const_fl);
                        e.toMember(rg, t_fall.?);
                        e.close();
                        self.syncFlagsForExitConst(inst.b, const_tk);
                        e.exit(target, jc.code_done);
                    }
                } else {
                    jit.syncDw(e);
                    self.syncFlagsForExit(inst.b);
                    if (e.pic_pc) {
                        e.k64(target -% e.pc_base);
                        e.k64(self.b.endPc() -% e.pc_base);
                        self.pushCond(inst.a);
                        e.op(W.select);
                        e.emitPcBase();
                        e.op(W.i64_add);
                    } else {
                        e.k64(target);
                        e.k64(self.b.endPc());
                        self.pushCond(inst.a);
                        e.op(W.select);
                    }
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
                if (inst.fl.w32) {
                    if (e.rg) |rg| e.emitRasPush(rg, self.b.endPc());
                }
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
        if (!self.isNextConsume(v)) {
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
        if (!self.isNextConsume(v)) {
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
                    if (self.isSingleDeadTarget(self.b.endPc())) return false;
                    return true;
                },
                .term_indirect => return m.b == fv,
                else => {},
            }
        }
        return false;
    }

    fn valsSame(ir: *const IrBuf, x: Val, y: Val, w32: bool) bool {
        if (x == y) return true;
        const kx = ir.constVal(x) orelse return false;
        const ky = ir.constVal(y) orelse return false;
        return if (w32) @as(u32, @truncate(kx)) == @as(u32, @truncate(ky)) else kx == ky;
    }

    fn valIsZero(ir: *const IrBuf, v: Val, w32: bool) bool {
        const kv = ir.constVal(v) orelse return false;
        return if (w32) @as(u32, @truncate(kv)) == 0 else kv == 0;
    }

    /// If branch condition `cond_v == taken` proves `Z == 1` on a pure `SUBS`/`CMP`
    /// (`flags_sub`) or `ANDS`/`TST` (`flags_logic`) producer, return its exact
    /// compile-time constant NZCV (`0x6000_0000` for sub: N=0,Z=1,C=1,V=0;
    /// `0x4000_0000` for logic: N=0,Z=1,C=0,V=0), replacing 24 dynamic NZCV ops
    /// with a single `i64.const`. Never folds `flags_add` (`C` varies) or `flags_ccmp`.
    fn constNzcvOnEdge(self: *const LowerState, cond_v: Val, flags_v: Val, taken: bool) ?u64 {
        if (cond_v == no_val or flags_v == no_val) return null;
        const f = self.ir.insts[flags_v];
        const nzcv: u64 = switch (f.op) {
            .flags_sub => 0x6000_0000,
            .flags_logic => 0x4000_0000,
            else => return null,
        };
        const ci = self.ir.insts[cond_v];
        if (ci.op == .test_cond and ci.a == flags_v) {
            const eff_mask: u16 = if (taken) ci.aux16 else ~ci.aux16;
            if (condOf(eff_mask) == 0) return nzcv;
            return null;
        }
        if (f.op == .flags_sub) {
            if (!f.fl.w32 and ci.op == .cmp64) {
                const cc0: Cmp = @enumFromInt(ci.aux);
                const eff = if (taken) cc0 else cc0.invert();
                if (eff == .eq and ((valsSame(self.ir, ci.a, f.a, false) and valsSame(self.ir, ci.b, f.b, false)) or
                    (valsSame(self.ir, ci.a, f.b, false) and valsSame(self.ir, ci.b, f.a, false))))
                {
                    return nzcv;
                }
            } else if (!f.fl.w32 and ci.op == .eqz64 and taken) {
                if ((valsSame(self.ir, ci.a, f.a, false) and valIsZero(self.ir, f.b, false)) or
                    (valsSame(self.ir, ci.a, f.b, false) and valIsZero(self.ir, f.a, false)))
                {
                    return nzcv;
                }
            } else if (f.fl.w32 and ci.op == .cmp32) {
                const cc0: Cmp = @enumFromInt(ci.aux);
                const eff = if (taken) cc0 else cc0.invert();
                if (eff == .eq and ((valsSame(self.ir, ci.a, f.a, true) and valsSame(self.ir, ci.b, f.b, true)) or
                    (valsSame(self.ir, ci.a, f.b, true) and valsSame(self.ir, ci.b, f.a, true))))
                {
                    return nzcv;
                }
            } else if (f.fl.w32 and ci.op == .eqz32 and taken) {
                if ((valsSame(self.ir, ci.a, f.a, true) and valIsZero(self.ir, f.b, true)) or
                    (valsSame(self.ir, ci.a, f.b, true) and valIsZero(self.ir, f.a, true)))
                {
                    return nzcv;
                }
            } else if (f.fl.w32 and !taken) {
                if ((valsSame(self.ir, cond_v, f.a, true) and valIsZero(self.ir, f.b, true)) or
                    (valsSame(self.ir, cond_v, f.b, true) and valIsZero(self.ir, f.a, true)))
                {
                    return nzcv;
                }
            }
        } else { // .flags_logic
            if (!f.fl.w32 and ci.op == .eqz64 and taken) {
                if (valsSame(self.ir, ci.a, f.a, false)) return nzcv;
            } else if (!f.fl.w32 and ci.op == .cmp64) {
                const cc0: Cmp = @enumFromInt(ci.aux);
                const eff = if (taken) cc0 else cc0.invert();
                if (eff == .eq and ((valsSame(self.ir, ci.a, f.a, false) and valIsZero(self.ir, ci.b, false)) or
                    (valsSame(self.ir, ci.b, f.a, false) and valIsZero(self.ir, ci.a, false))))
                {
                    return nzcv;
                }
            } else if (f.fl.w32 and ci.op == .eqz32 and taken) {
                if (valsSame(self.ir, ci.a, f.a, true)) return nzcv;
            } else if (f.fl.w32 and ci.op == .cmp32) {
                const cc0: Cmp = @enumFromInt(ci.aux);
                const eff = if (taken) cc0 else cc0.invert();
                if (eff == .eq and ((valsSame(self.ir, ci.a, f.a, true) and valIsZero(self.ir, ci.b, true)) or
                    (valsSame(self.ir, ci.b, f.a, true) and valIsZero(self.ir, ci.a, true))))
                {
                    return nzcv;
                }
            } else if (f.fl.w32 and !taken) {
                if (valsSame(self.ir, cond_v, f.a, true)) return nzcv;
            }
        }
        return null;
    }

    /// Materialise `flags_v` into `l_nzcv` (for any exit path).
    fn syncFlagsForExit(self: *LowerState, flags_v: Val) void {
        self.syncFlagsForExitConst(flags_v, null);
    }

    fn syncFlagsForExitConst(self: *LowerState, flags_v: Val, const_nzcv: ?u64) void {
        self.alu_flags_val = no_val;
        if (flags_v == no_val or self.packed_flags_val == flags_v) {
            alu.exactNow(self.e);
            return;
        }
        if (const_nzcv) |kn| {
            self.e.k64(kn);
            self.e.set(cm.l_nzcv);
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
        self.syncFlagsForTargetConst(flags_v, t, null);
    }

    fn syncFlagsForTargetConst(self: *LowerState, flags_v: Val, t: usize, const_nzcv: ?u64) void {
        const e = self.e;
        self.alu_flags_val = no_val;
        if (flags_v == no_val or self.packed_flags_val == flags_v) {
            alu.exactNow(e);
            return;
        }
        if (t < jc.max_members and (e.x.alu_rg.single_dead & (@as(u32, 1) << @intCast(t))) != 0) {
            if (self.loadLazyIntoAlu(flags_v, false)) return;
        }
        self.syncFlagsForExitConst(flags_v, const_nzcv);
    }

    /// Self-loop back-edge: if `head_dead` or `loop_lazy` is true, skip `pack_nzcv`
    /// on the hot loop-continue path and only pack on cold stop / TLB-miss arms!
    fn emitBackEdge(self: *LowerState, flags_v: Val) void {
        self.emitBackEdgeConst(flags_v, null);
    }

    fn emitBackEdgeConst(self: *LowerState, flags_v: Val, const_nzcv: ?u64) void {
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
        self.syncFlagsForExitConst(flags_v, const_nzcv);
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
        if (e.x.lm.active and e.x.lm.map[cm.l_alu] == locals_mod.invalid) return false;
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
            .pc_rel => e.emitPcDelta(self.ir.immOf(inst)),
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

    const rev16_mask = [16]u8{ 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14 };
    const rev32_mask = [16]u8{ 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12 };
    const rev64_mask = [16]u8{ 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8 };
    const rev4_lo = [16]u8{ 0x00, 0x08, 0x04, 0x0c, 0x02, 0x0a, 0x06, 0x0e, 0x01, 0x09, 0x05, 0x0d, 0x03, 0x0b, 0x07, 0x0f };
    const rev4_hi = [16]u8{ 0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0, 0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70, 0xf0 };

    fn vconst16(e: *Emit, bytes: [16]u8) void {
        e.vop(cm.S.v128_const);
        for (bytes) |b| e.op(b);
    }

    fn vshuffle(e: *Emit, idx: [16]u8) void {
        e.vop(cm.S.i8x16_shuffle);
        for (idx) |b| e.op(b);
    }

    fn emitRev1(self: *LowerState, inst: Inst) void {
        const e = self.e;
        const w = inst.fl.w32;
        const t = cm.l_t;
        switch (inst.aux) {
            0, 1, 2, 3 => {
                if (e.simd) {
                    // Stack-only 128-bit SIMD lowering matching `bits.zig:661` (zero v128 locals):
                    // RBIT -> dual nibble `i8x16.swizzle` LUTs + `i8x16.shuffle`;
                    // REV16 / REV32 / REV -> single `i8x16.shuffle`.
                    const src_loc: u32 = if (self.directVaLocal(inst.a)) |vloc| blk: {
                        self.releaseVal(inst.a);
                        break :blk vloc;
                    } else blk: {
                        self.pushVal(inst.a);
                        e.set(t);
                        break :blk t;
                    };
                    if (inst.aux == 0) {
                        vconst16(e, rev4_hi);
                        e.get(src_loc);
                        e.vop(cm.S.i64x2_splat);
                        e.k32(0x0f);
                        e.vop(cm.S.i8x16_splat);
                        e.vop(cm.S.v128_and);
                        e.vop(cm.S.i8x16_swizzle);
                        vconst16(e, rev4_lo);
                        e.get(src_loc);
                        e.vop(cm.S.i64x2_splat);
                        e.k32(4);
                        e.vop(cm.S.i8x16_shr_u);
                        e.vop(cm.S.i8x16_swizzle);
                        e.vop(cm.S.v128_or);
                        e.get(src_loc);
                        e.vop(cm.S.i64x2_splat);
                        vshuffle(e, if (w) rev32_mask else rev64_mask);
                    } else {
                        const m = switch (inst.aux) {
                            1 => rev16_mask,
                            2 => rev32_mask,
                            else => if (w) rev32_mask else rev64_mask,
                        };
                        e.get(src_loc);
                        e.vop(cm.S.i64x2_splat);
                        e.get(src_loc);
                        e.vop(cm.S.i64x2_splat);
                        vshuffle(e, m);
                    }
                    if (w) {
                        e.vlane(cm.S.i32x4_extract_lane, 0);
                        e.op(W.i64_ext_u);
                    } else {
                        e.vlane(cm.S.i64x2_extract_lane, 0);
                    }
                    return;
                }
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
            const def_bit = (mask >> @intCast(f.aux)) & 1;
            if (self.ir.zmask[f.a] <= 1) {
                self.emitTestCond(f.b, mask, false);
                self.peekVal(f.a);
                if (def_bit == 0) {
                    e.op(W.i32_and);
                } else {
                    e.op(W.i32_eqz);
                    e.op(W.i32_or);
                }
                return;
            }
            self.emitTestCond(f.b, mask, truthy_only);
            e.k32(@intCast(def_bit));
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
