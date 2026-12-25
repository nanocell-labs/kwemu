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
    ir.reset();

    var pcs: [66]u64 = undefined;
    var cur_pc = b.pc;
    for (ops, 0..) |o, k| {
        if (k < pcs.len) pcs[k] = cur_pc;
        cur_pc = O.nextPc(o, cur_pc);
    }
    const end_pc = cur_pc;

    var st = LiftState.init(ir, e, b, ops, self_loop);
    var first_write_ir: u16 = ir_mod.no_val;
    for (ops, 0..) |o, k| {
        if (e.x.alu.loop_lazy and k == e.x.alu.loop_lazy_first) {
            first_write_ir = ir.len;
        }
        st.liftOp(o, k, pcs[k]);
        if (ir.overflow) return false;
    }
    // End of prefix: flush any remaining dirty registers & flags.
    st.flushRegs();
    if (!full) {
        st.flushFlagsExact();
    } else if (ops.len == 0 or jit.family(ops[ops.len - 1].h) != .branch) {
        st.flushFlagsExact();
    }
    if (ir.overflow) return false;

    // Run linear optimization passes (fold, zmask/i32 narrow, DCE, treeify).
    opt_mod.run(ir);
    if (ir.overflow) return false;

    // Lower optimized Flat IR to Wasm bytecode.
    var lw = LowerState.init(e, ir, b, ops, &pcs, self_loop, first_write_ir);
    if (!lw.lowerAll()) return false;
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

    fn init(ir: *IrBuf, e: *Emit, b: *const Block, ops: []const Op, self_loop: bool) LiftState {
        var s: LiftState = .{
            .ir = ir,
            .e = e,
            .b = b,
            .ops = ops,
            .self_loop = self_loop,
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
            if (self.slot_zmask[slot] != u64_all) {
                // Communicate known-zero mask to forward pass via an `and64` only
                // if needed? Better: store directly into `ir.zmask`? Wait: `opt.forward`
                // resets `zmask[i] = u64_all` for `get_x`, unless `get_x` carries `fl.w32`!
                if (self.slot_zmask[slot] == u32_mask) {
                    self.ir.insts[v].fl.w32 = true;
                }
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
        var d = self.dirty_x;
        while (d != 0) : (d &= d - 1) {
            const s: u8 = @intCast(@ctz(d));
            _ = self.ir.setX(s, self.reg_val[s]);
        }
        self.dirty_x = 0;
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
            .mem, .none => self.liftLegacy(o, k),
        }
    }

    fn liftAlu(self: *LiftState, o: Op, k: usize) void {
        switch (o.h) {
            .nop => {},
            .movi => self.setX(o.a, self.ir.k64(o.imm)),
            .movk => {
                const piece: u64 = (@as(u64, o.e) | (@as(u64, o.f) << 8)) << @intCast(o.d);
                const cur = self.getX(o.a);
                const masked = self.ir.bin(.and64, .i64, cur, self.ir.k64(o.imm));
                self.setX(o.a, self.ir.bin(.or64, .i64, masked, self.ir.k64(piece)));
            },
            .mov => {
                const src = self.getX(o.b);
                if (o.imm == u64_all) {
                    self.setX(o.a, src);
                } else if (o.imm == u32_mask) {
                    self.setX(o.a, self.ir.bin(.and64, .i64, src, self.ir.k64(u32_mask)));
                } else {
                    self.setX(o.a, self.ir.bin(.and64, .i64, src, self.ir.k64(o.imm)));
                }
            },
            .add_i => {
                if (o.d == 32) {
                    const b32 = self.getW(o.b);
                    const k32_u: u32 = @truncate(o.imm);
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
                // Narrow common W-mode UBFM (e.g. LSL/LSR/UBFX/UXTB/UXTH on W regs: d >= 32, e >= 32, f == 0)
                if (o.d >= 32 and o.e >= 32 and o.f == 0) {
                    var v = self.getW(o.b);
                    if (o.d > 32) v = self.ir.bin(.shl32, .i32, v, self.ir.k32(o.d - 32));
                    if (o.e > 32) v = self.ir.bin(.shr_u32, .i32, v, self.ir.k32(o.e - 32));
                    self.setW(o.a, v);
                    return;
                }
                var v = self.getX(o.b);
                if (o.d != 0) v = self.ir.bin(.shl64, .i64, v, self.ir.k64(o.d));
                if (o.e != 0) v = self.ir.bin(.shr_u64, .i64, v, self.ir.k64(o.e));
                if (o.f != 0) v = self.ir.bin(.shl64, .i64, v, self.ir.k64(o.f));
                self.setX(o.a, v);
            },
            .sbfm => { // (((b << d) >>a e) << f) & (~0 >> g)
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
                var dst = self.getX(o.a);
                if (~o.imm != u64_all) dst = self.ir.bin(.and64, .i64, dst, self.ir.k64(~o.imm));
                var src = self.getX(o.b);
                if (o.d != 0) src = self.ir.bin(.shl64, .i64, src, self.ir.k64(o.d));
                if (o.e != 0) src = self.ir.bin(.shr_u64, .i64, src, self.ir.k64(o.e));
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
                } else {
                    // ((c & u32) | (b << 32)) >> lsb, & u32
                    const c_lo = self.ir.bin(.and64, .i64, self.getX(o.c), self.ir.k64(u32_mask));
                    const b_hi = self.ir.bin(.shl64, .i64, self.getX(o.b), self.ir.k64(32));
                    const comb = self.ir.bin(.shr_u64, .i64, self.ir.bin(.or64, .i64, c_lo, b_hi), self.ir.k64(lsb));
                    self.setW(o.a, self.ir.un(.wrap32, .i32, comb));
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
                if (o.d == 4) { // CLZ
                    if (o.e != 0) {
                        self.setW(o.a, self.ir.un(.clz32, .i32, self.getW(o.b)));
                    } else {
                        self.setX(o.a, self.ir.un(.clz64, .i64, self.getX(o.b)));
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
                const z = if (o.e == 32)
                    self.ir.un(.eqz32, .i32, self.getW(o.a))
                else
                    self.ir.un(.eqz64, .i32, self.getX(o.a));
                break :blk if (o.d != 0) self.ir.un(.eqz32, .i32, z) else z;
            },
            .tbz, .tbz_x => blk: {
                const bit = @as(u64, 1) << @intCast(o.d & 63);
                const z = if ((o.d & 63) < 32)
                    self.ir.un(.eqz32, .i32, self.ir.bin(.and32, .i32, self.getW(o.a), self.ir.k32(@bitCast(@as(u32, @truncate(bit))))))
                else
                    self.ir.un(.eqz64, .i32, self.ir.bin(.and64, .i64, self.getX(o.a), self.ir.k64(bit)));
                break :blk if (o.e != 0) self.ir.un(.eqz32, .i32, z) else z;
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
                self.flushRegs();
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

    fn liftLegacy(self: *LiftState, o: Op, k: usize) void {
        const is_call = mem.isGenericCall(self.e, o);
        const u = jit.usage(o);
        // Any legacy op may read guest X registers or hand back (needing exact regs/flags).
        self.flushRegs();
        // Sync dirty lazy flags into l_nzcv before any legacy op that reads flags or can leave.
        const may_leave_or_read_flags = is_call or u.flags_read or jit.family(o.h) == .mem or jit.family(o.h) == .none;
        if (may_leave_or_read_flags and self.flags_dirty) {
            self.flushFlagsExact();
        }
        _ = self.ir.append(.{
            .op = .legacy_op,
            .ty = .void,
            .fl = .{ .side_fx = true, .clobber_all = is_call },
            .aux = @intCast(k),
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
        }
        if (u.tpidr_write) {
            self.reg_val[O.tpidr_slot] = no_val;
            self.reg_val32[O.tpidr_slot] = no_val;
            self.slot_zmask[O.tpidr_slot] = u64_all;
        }
        if (u.flags_write) {
            self.cur_flags = no_val;
            self.flags_dirty = false;
        }
        // Preserve known-u32 zmask on unsigned 8/16/32-bit integer loads (e.g. SHA-256 LDR W)!
        switch (o.h) {
            .ldr8_i, .ldr8_w, .ldr8_r, .ldr16_i, .ldr16_w, .ldr16_r, .ldr32_i, .ldr32_w, .ldr32_r => {
                if ((o.d == 0 or o.g & 1 != 0) and o.a < 32) self.slot_zmask[o.a] = u32_mask;
            },
            .ldp32, .ldp32_w => {
                if (o.d == 0) {
                    if (o.a < 32) self.slot_zmask[o.a] = u32_mask;
                    if (o.c < 32) self.slot_zmask[o.c] = u32_mask;
                }
            },
            else => {},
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
    rem_uses: [ir_mod.max_inst]u16 = undefined,
    free_i64: u16 = 0xffff,
    free_i32: u16 = 0xffff,
    failed: bool = false,

    fn init(e: *Emit, ir: *IrBuf, b: *const Block, ops: []const Op, pcs: *const [66]u64, self_loop: bool, first_write_ir: u16) LowerState {
        const n64: u5 = if (e.fast_jit) 8 else cm.n_ir64;
        const n32: u5 = if (e.fast_jit) 8 else cm.n_ir32;
        var s: LowerState = .{
            .e = e,
            .ir = ir,
            .b = b,
            .ops = ops,
            .pcs = pcs,
            .self_loop = self_loop,
            .first_write_ir = first_write_ir,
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
            if (IrBuf.hasA(inst.op) and inst.a != no_val) self.releaseVal(inst.a);
            if (IrBuf.hasB(inst.op) and inst.b != no_val) self.releaseVal(inst.b);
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

    /// Push value `v` WITHOUT decrementing `rem_uses` (used when lazy flags
    /// or `div`/`rev1` read the same operand more than once in one lowering).
    fn peekVal(self: *LowerState, v: Val) void {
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
            else => {
                // Only constants & get_x are treeified into multi-read consumers.
                self.emitExpr(v);
            },
        }
    }

    fn lowerAll(self: *LowerState) bool {
        // Ensure `alu.Ext` starts clean (exact in l_nzcv).
        alu.exactNow(self.e);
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
                self.emitStmt(@intCast(i));
            } else {
                self.emitExpr(@intCast(i));
                const l: u32 = if (self.ir.loc[i] != ir_mod.loc_none)
                    self.ir.loc[i]
                else blk: {
                    const nl = self.allocLocal(inst.ty);
                    self.ir.loc[i] = @intCast(nl);
                    break :blk nl;
                };
                self.e.set(l);
            }
            if (self.failed or !self.e.ok) return false;
        }
        return !self.failed;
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
            },
            .legacy_op => {
                const k: usize = inst.aux;
                alu.exactNow(e);
                jit.emitOp(e, self.ops[k], k, self.pcs[k], self.b, self.self_loop);
                // Legacy ops (like `adc` or `fcmp`) may leave lazy state in `alu.Ext`;
                // sync it to exact `l_nzcv` only if `alu.Ext` became unsynced.
                if (!e.x.alu.synced) alu.sync(e);
                alu.exactNow(e);
            },
            .side_exit => {
                const k: usize = inst.aux;
                const target = self.ir.immOf(inst);
                const always = if (self.ir.constVal(inst.a)) |kc| @as(u32, @truncate(kc)) != 0 else false;
                if (!always) {
                    self.pushVal(inst.a);
                    e.open(W.@"if", W.void_t);
                } else {
                    self.releaseVal(inst.a);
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
                    self.pushVal(inst.a);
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
                        self.pushVal(inst.a);
                        e.op(W.select);
                        e.set(cm.l_npc);
                        e.k64(jc.code_done);
                        e.set(cm.l_code);
                    } else if (t_taken != null and t_fall != null) {
                        const pos_cur: usize = if (e.v2) rg.pos[rg.cur] else rg.cur;
                        const pos_tk: usize = if (e.v2) rg.pos[t_taken.?] else t_taken.?;
                        const same_cl_tk = !e.v2 or rg.cl[t_taken.?] == rg.cl[rg.cur];
                        if (same_cl_tk and pos_tk == pos_cur + 1) {
                            self.pushVal(inst.a);
                            e.op(W.i32_eqz);
                            e.open(W.@"if", W.void_t);
                            self.syncFlagsForTarget(inst.b, t_fall.?);
                            e.toMember(rg, t_fall.?);
                            e.close();
                            self.syncFlagsForTarget(inst.b, t_taken.?);
                            e.toMember(rg, t_taken.?);
                        } else {
                            self.pushVal(inst.a);
                            e.open(W.@"if", W.void_t);
                            self.syncFlagsForTarget(inst.b, t_taken.?);
                            e.toMember(rg, t_taken.?);
                            e.close();
                            self.syncFlagsForTarget(inst.b, t_fall.?);
                            e.toMember(rg, t_fall.?);
                        }
                    } else if (t_taken) |t| {
                        self.pushVal(inst.a);
                        e.open(W.@"if", W.void_t);
                        self.syncFlagsForTarget(inst.b, t);
                        e.toMember(rg, t);
                        e.close();
                        self.syncFlagsForExit(inst.b);
                        e.exit(self.b.end_pc, jc.code_done);
                    } else {
                        self.pushVal(inst.a);
                        e.op(W.i32_eqz);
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
                    self.pushVal(inst.a);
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

    /// Materialise `flags_v` into `l_nzcv` (for any exit path).
    fn syncFlagsForExit(self: *LowerState, flags_v: Val) void {
        if (flags_v == no_val) return;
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
        if (flags_v == no_val) {
            alu.exactNow(e);
            return;
        }
        if (!e.v2 and t < jc.max_members and (e.x.alu_rg.single_dead & (@as(u16, 1) << @intCast(t))) != 0) {
            if (self.loadLazyIntoAlu(flags_v, false)) return;
        }
        self.syncFlagsForExit(flags_v);
    }

    /// Self-loop back-edge: if `head_dead` or `loop_lazy` is true, skip `pack_nzcv`
    /// on the hot loop-continue path and only pack on cold stop / TLB-miss arms!
    fn emitBackEdge(self: *LowerState, flags_v: Val) void {
        const e = self.e;
        if (flags_v != no_val and (e.x.alu.head_dead or e.x.alu.loop_lazy) and self.loadLazyIntoAlu(flags_v, e.x.alu.loop_lazy)) {
            e.backEdge(self.b);
            alu.exactNow(e);
            return;
        }
        self.syncFlagsForExit(flags_v);
        e.backEdge(self.b);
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
                    self.peekVal(f.a);
                    e.op(W.i64_ext_u);
                    e.k64(32);
                    e.op(W.i64_shl);
                    e.tee(l_fa);
                    if (kb) |k| {
                        const k64: u64 = (@as(u64, @as(u32, @truncate(k))) << 32);
                        if (force_fb) {
                            e.k64(k64);
                            e.set(l_fb);
                        }
                        e.k64(if (sub) 0 -% k64 else k64);
                        e.op(W.i64_add);
                        e.set(l_fr);
                        e.x.alu.kind = if (sub) .sub else .add;
                        e.x.alu.bk = if (force_fb) null else k64;
                    } else {
                        self.peekVal(f.b);
                        e.op(W.i64_ext_u);
                        e.k64(32);
                        e.op(W.i64_shl);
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
                        e.k64(if (sub) 0 -% k else k);
                        e.op(W.i64_add);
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
                self.peekVal(f.a);
                if (f.fl.w32) {
                    e.op(W.i64_ext_u);
                    e.k64(32);
                    e.op(W.i64_shl);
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
            .udiv32 => {
                const t = cm.l_t;
                self.pushVal(inst.b);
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
            },
            .sdiv32 => {
                const t = cm.l_t;
                self.pushVal(inst.b);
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
                self.pushVal(inst.c);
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
            .udiv64 => {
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
                self.pushVal(inst.c);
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

            // ---- Lazy flags consumers -------------------------------------
            .test_cond => {
                self.emitTestCond(inst.a, inst.aux16);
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

    fn swap64(e: *Emit, l: u32, s: u64, m: u64) void {
        e.get(l);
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
        e.set(l);
    }

    fn emitRev1(self: *LowerState, inst: Inst) void {
        const e = self.e;
        const w = inst.fl.w32;
        const t = cm.l_t;
        switch (inst.aux) {
            0, 1, 2, 3 => {
                self.pushVal(inst.a);
                e.set(t);
                if (inst.aux == 0) {
                    swap64(e, t, 1, 0x5555_5555_5555_5555);
                    swap64(e, t, 2, 0x3333_3333_3333_3333);
                    swap64(e, t, 4, 0x0f0f_0f0f_0f0f_0f0f);
                }
                swap64(e, t, 8, 0x00ff_00ff_00ff_00ff);
                if (inst.aux != 1) swap64(e, t, 16, 0x0000_ffff_0000_ffff);
                e.get(t);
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

    fn emitTestCond(self: *LowerState, fv: Val, mask: u16) void {
        const e = self.e;
        if (mask == 0xffff) return e.k32(1);
        const f = self.ir.insts[fv];
        if (f.op == .flags_ccmp) {
            self.emitTestCond(f.b, mask);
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
            self.emitInner32(f, cc, pos);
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

    fn emitInner32(self: *LowerState, f: Inst, cc: u4, pos: bool) void {
        const e = self.e;
        const kb = if (f.op != .flags_logic) self.ir.constVal(f.b) else null;
        const b_zero = kb != null and @as(u32, @truncate(kb.?)) == 0;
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
                3 => if (b_zero) e.k32(@intFromBool(!pos)) else { // VS / VC
                    self.emitOverflow32(f, true);
                    e.k32(0);
                    e.op(if (pos) 0x48 else 0x4e);
                },
                else => {
                    if (b_zero and (cc == 0 or cc == 9)) {
                        self.peekVal(f.a);
                        e.op(W.i32_eqz);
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
                        e.k32(0);
                        e.op(0x47); // i32.ne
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
                3 => if (b_zero) e.k32(@intFromBool(!pos)) else { // VS / VC
                    self.emitOverflow32(f, false);
                    e.k32(0);
                    e.op(if (pos) 0x48 else 0x4e);
                },
                4 => if (b_zero) e.k32(@intFromBool(!pos)) else { // HI / LS
                    self.peekVal(f.a);
                    self.peekVal(f.b);
                    e.op(W.i32_add);
                    e.op(W.i64_ext_u);
                    e.tee(cm.l_t);
                    e.op(W.i32_wrap);
                    self.peekVal(f.a);
                    e.op(if (pos) 0x49 else 0x4f);
                    e.get(cm.l_t);
                    if (pos) {
                        e.k64(0);
                        e.op(W.i64_ne);
                    } else e.op(W.i64_eqz);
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
                        e.op(W.i64_ext_u);
                        e.tee(cm.l_t);
                        e.op(W.i32_wrap);
                        self.emitOverflow32WithR(f, false, cm.l_t);
                        e.op(0x73); // i32.xor
                        e.k32(0);
                        e.op(if (pos) 0x4e else 0x48);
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
                        e.k32(0);
                        e.op(0x47);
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

    fn emitOverflow32(self: *LowerState, f: Inst, sub: bool) void {
        const e = self.e;
        self.peekVal(f.a);
        self.peekVal(f.b);
        e.op(if (sub) i32_sub else W.i32_add);
        e.op(W.i64_ext_u);
        e.set(cm.l_t);
        self.emitOverflow32WithR(f, sub, cm.l_t);
    }

    fn emitOverflow32WithR(self: *LowerState, f: Inst, sub: bool, r_i64_loc: u32) void {
        const e = self.e;
        if (sub) {
            // (a ^ b) & (a ^ r)
            self.peekVal(f.a);
            self.peekVal(f.b);
            e.op(0x73);
            self.peekVal(f.a);
            e.get(r_i64_loc);
            e.op(W.i32_wrap);
            e.op(0x73);
            e.op(W.i32_and);
        } else {
            // (a ^ r) & (b ^ r)
            self.peekVal(f.a);
            e.get(r_i64_loc);
            e.op(W.i32_wrap);
            e.op(0x73);
            self.peekVal(f.b);
            e.get(r_i64_loc);
            e.op(W.i32_wrap);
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
                3 => if (b_zero) e.k32(@intFromBool(!pos)) else {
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
                3 => if (b_zero) e.k32(@intFromBool(!pos)) else {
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
                    self.peekVal(f.a);
                    e.op(W.i64_ext_u);
                    e.tee(cm.l_t);
                    e.k64(0x8000_0000);
                    e.op(W.i64_and);
                    e.get(cm.l_t);
                    e.op(W.i64_eqz);
                    e.op(W.i64_ext_u);
                    e.k64(30);
                    e.op(W.i64_shl);
                    e.op(W.i64_or);
                } else {
                    self.peekVal(f.a);
                    e.tee(cm.l_t);
                    e.k64(32);
                    e.op(W.i64_shr_u);
                    e.k64(0x8000_0000);
                    e.op(W.i64_and);
                    e.get(cm.l_t);
                    e.op(W.i64_eqz);
                    e.op(W.i64_ext_u);
                    e.k64(30);
                    e.op(W.i64_shl);
                    e.op(W.i64_or);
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
                    // Compute 32-bit R in cm.l_t (zero-extended i64)
                    self.peekVal(f.a);
                    if (!b_zero) {
                        self.peekVal(f.b);
                        e.op(if (sub) i32_sub else W.i32_add);
                    }
                    e.op(W.i64_ext_u);
                    e.tee(cm.l_t);
                    // N (bit 31)
                    e.k64(0x8000_0000);
                    e.op(W.i64_and);
                    // Z (bit 30)
                    e.get(cm.l_t);
                    e.op(W.i64_eqz);
                    e.op(W.i64_ext_u);
                    e.k64(30);
                    e.op(W.i64_shl);
                    e.op(W.i64_or);
                    if (b_zero) {
                        if (sub) {
                            e.k64(1 << 29);
                            e.op(W.i64_or);
                        }
                    } else {
                        // C (bit 29)
                        if (sub) {
                            self.peekVal(f.a);
                            self.peekVal(f.b);
                            e.op(0x4f); // i32.ge_u
                        } else {
                            e.get(cm.l_t);
                            e.op(W.i32_wrap);
                            self.peekVal(f.a);
                            e.op(0x49); // i32.lt_u
                        }
                        e.op(W.i64_ext_u);
                        e.k64(29);
                        e.op(W.i64_shl);
                        e.op(W.i64_or);
                        // V (bit 28)
                        self.emitOverflow32WithR(f, sub, cm.l_t);
                        e.k32(31);
                        e.op(W.i32_shr_u);
                        e.op(W.i64_ext_u);
                        e.k64(28);
                        e.op(W.i64_shl);
                        e.op(W.i64_or);
                    }
                } else {
                    const b_zero = kb != null and kb.? == 0;
                    self.peekVal(f.a);
                    if (!b_zero) {
                        self.peekVal(f.b);
                        e.op(if (sub) W.i64_sub else W.i64_add);
                    }
                    e.tee(cm.l_t);
                    e.k64(32);
                    e.op(W.i64_shr_u);
                    e.k64(0x8000_0000);
                    e.op(W.i64_and);
                    e.get(cm.l_t);
                    e.op(W.i64_eqz);
                    e.op(W.i64_ext_u);
                    e.k64(30);
                    e.op(W.i64_shl);
                    e.op(W.i64_or);
                    if (b_zero) {
                        if (sub) {
                            e.k64(1 << 29);
                            e.op(W.i64_or);
                        }
                    } else {
                        if (sub) {
                            self.peekVal(f.a);
                            self.peekVal(f.b);
                            e.op(W.i64_ge_u);
                        } else {
                            e.get(cm.l_t);
                            self.peekVal(f.a);
                            e.op(W.i64_lt_u);
                        }
                        e.op(W.i64_ext_u);
                        e.k64(29);
                        e.op(W.i64_shl);
                        e.op(W.i64_or);
                        self.emitOverflow64WithR(f, sub, cm.l_t);
                        e.k64(63);
                        e.op(W.i64_shr_u);
                        e.k64(28);
                        e.op(W.i64_shl);
                        e.op(W.i64_or);
                    }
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
