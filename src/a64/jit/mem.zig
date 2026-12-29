// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! A64 JIT, memory family (emit.zig; stream "memory"). Semantics:
//! opexec.zig (`ld`, `st`, `ld2`, `stN`, `ldrV`), field layout: ops.zig.
//! Every kind is translated.
//!
//! The rule: compute the address into
//! cm.l_va, check the data TLB inline (`e.tlbCheck`: tag == vpn of the
//! access's last byte, so a pair or a Q access checks its whole range
//! once), and on a miss hand the op back BEFORE it executes (no register,
//! no writeback, no store done): faults, page straddles (also an access
//! that wraps past 2^64), stores into pages holding decoded code
//! (code_flag), and an STP Q whose 32 bytes cross a page end all go back
//! to the interpreter, which keeps them exact; but a load into V registers
//! (LDP Q too) takes `e.tlbCheckSplit`, which on a miss reads it through
//! Cpu.jitLoadSplit and runs on unless it faults, except a literal within
//! its page and a load from a base computed from constants (`vCheck`,
//! `planMember`; a64/jit.md, Memory). Past the
//! check nothing can fail, so the reference's order of register writes (writeback, then
//! Rt, then Rt2) matters only where registers coincide: a writeback whose
//! base is also a loaded register is dropped, Rt2 is written after Rt.
//! Store data is read before the writeback (STR Xn, [Xn], #8 stores the
//! old base). Q registers move as one v128 where the host has SIMD, else as
//! two i64 locals (a64/jit.md, Memory). Guest data takes plain wasm loads and stores, also on a shared
//! memory, as the tier's fast path takes plain host accesses.

const std = @import("std");
const builtin = @import("builtin");
const core = @import("../../cpu/core.zig");
const ops = @import("../ops.zig");
const kwemu = @import("../../emu/kwemu.zig");
const jc = @import("../../emu/jitcore.zig");
const jit = @import("emit.zig");
const cm = @import("common.zig");
const gen_ops = @import("generic.zig");
const atomic = @import("atomic.zig");
const vec = @import("vec.zig");
const crc = @import("crc.zig");
const lower = @import("lower.zig");
const Op = ops.Op;
const H = ops.H;
const Use = jit.Use;
const Emit = jit.Emit;
const At = jit.At;
const W = jc.W;

pub const kinds = [_]ops.H{
    .ldr8_i,  .ldr16_i, .ldr32_i, .ldr64_i, .ldr8_w,  .ldr16_w, .ldr32_w, .ldr64_w, .ldr8_r,  .ldr16_r,
    .ldr32_r, .ldr64_r, .str8_i,  .str16_i, .str32_i, .str64_i, .str8_w,  .str16_w, .str32_w, .str64_w,
    .str8_r,  .str16_r, .str32_r, .str64_r, .ldp32,   .ldp64,   .ldp32_w, .ldp64_w, .stp32,   .stp64,
    .stp32_w, .stp64_w, .ldr_v,   .ldr_q_i, .ldr_q_w, .ldr_q_r, .str_q_i, .str_q_w, .str_q_r, .ldp_q,
    .ldp_q_w, .stp_q,   .stp_q_w,
};

const max_plan_ops = 64;
const max_clusters = 16;
const n_cache_slots = cm.n_mem - 1; // l_mem + 1 .. l_mem + 5
const no_cache_slot: u3 = 7; // hw_mmu direct VA reuse without a cached base local
const n_hoist_slots = cm.n_hoist; // l_hoist + 0 .. l_hoist + 3
const max_span_seg: i64 = 512;
const max_span_xseg: i64 = 256;
const max_span_hoist: i64 = 128;
const hw_max_span_seg: i64 = 4095;
const hw_max_span_xseg: i64 = 1024;
const hw_max_span_hoist: i64 = 1024;
const hw_max_span_sp: i64 = 4095;
const hw_max_span_exact: i64 = 2048;
const hw_max_span_spec: i64 = 4095;
const max_sym_off: i64 = 0x1000_0000; // 256 MiB: keeps i64 off arithmetic overflow-free

/// Speculative zero-`hw_perm` host-trap recovery capability bit (bit 20 = 1048576;
/// opt-in via `--spec-zero-hwperm`, requires `CAP_HW_MMU` + `CAP_HW_MMU_EXACT` + host tramp).
pub const cap_spec_zero_hwperm: u32 = 1 << 20;
const mmu_op_spec_register: u32 = 11;

const PlanMode = enum(u3) { normal, head, use, hoist_use, rg_hoist_head, rg_hoist_use, iv_use };

const Plan = packed struct(u32) {
    mode: PlanMode = .normal,
    slot: u3 = 0,
    is_write: bool = false,
    is_const: bool = false,
    use_imm: bool = false,
    is_pic: bool = false,
    _pad: u2 = 0,
    cluster: u4 = 0,
    delta: u16 = 0,
};

/// Page-window groups of a self-loop (`ivPlan`): l_iv + 0..5 hold their
/// addends, l_iv + 6 the passes left in the window.
const max_iv = 6;
const l_iv_cnt: u32 = cm.l_iv + max_iv;
const max_terms = 3;

/// A register's value relative to the loop head: c + sum of (head value of
/// reg[i]) << sh[i], or not known.
const Aff = struct {
    known: bool = false,
    n: u8 = 0,
    reg: [max_terms]u8 = @splat(0),
    sh: [max_terms]u8 = @splat(0),
    c: u64 = 0,
};

/// Accesses at one affine address whose window the loop head probes:
/// [terms + c, terms + c + span). Accesses at different offsets are
/// different groups: an aligned access never straddles a page end, a
/// span of several could.
const IvGroup = struct {
    is_write: bool = false,
    /// A vector load is among the accesses: its own check would run on
    /// across a page end (`tlbCheckSplit`), so a straddle there is a cost of
    /// the window (Cpu.jitWindowFill).
    vload: bool = false,
    n: u8 = 0,
    reg: [max_terms]u8 = @splat(0),
    sh: [max_terms]u8 = @splat(0),
    c: u64 = 0,
    span: u16 = 0,
    stride: i64 = 0,
};

const RgHoist = struct {
    is_const: bool = false,
    is_pic: bool = false,
    is_write: bool = false,
    reg: u8 = 0, // 0..31 when !is_const
    span: u16 = 0,
    member_mask: u32 = 0, // bit m = member m may use this hoist slot
    min_off: i64 = 0, // or const_page << 12 when is_const
};

/// This family's part of the module's emission state (`e.x.mem`):
/// intra-member symbolic SSA TLB coalescing plan + loop-invariant hoist state.
pub const Ext = struct {
    // Per-member state (reset on every beginMember)
    plan: [max_plan_ops]Plan = undefined,
    head_lo: [max_clusters]i64 = undefined,
    head_span: [max_clusters]u16 = undefined,
    // Region-wide loop-invariant hoist state (set once by beginRegion)
    rg_hoist: [n_hoist_slots]RgHoist = undefined,
    n_rg_hoist: u8 = 0,
    /// Bit m: member m (0: a module's only block) shares no TLB check over
    /// more than one access's bytes (`jc.spanHandBack`).
    narrow: u32 = 0,
    rg_in_loop: u32 = 0, // bit m = member m is in a region CFG loop
    /// Bit m: member m is an SP-prologue member (writes SP once before frame uses,
    /// in-degree 0 in cluster) eligible for frame-scoped SP `rg_hoist` after its last SP write.
    rg_sp_prol: u32 = 0,
    /// Bit m: member m is an SP-epilogue member (writes SP after frame uses,
    /// out-degree 0 in cluster) eligible for frame-scoped SP `rg_hoist` before/at its first SP write.
    rg_sp_epil: u32 = 0,
    /// Bit m: member m has at least one incoming CFG edge from another member in the full region.
    rg_in_deg: u32 = 0,
    /// True if standalone single-block module is a self-loop (`beginModule`).
    is_self_loop: bool = false,
    /// True if host registered speculative zero-`hw_perm` trap-recovery trampoline (`beginModule`).
    spec_hwperm: bool = false,
    /// Bit m: member m has `x29` (FP) provably derived from `sp` via an entry prologue (`beginRegion`).
    rg_fp_is_sp: u32 = 0,
    /// Bit m: member m is trap-recoverable for speculative pre-store scalar loads (`beginRegion`).
    rg_spec_safe: u32 = 0,
    // Self-loop page windows (set by loopPreheader, read by loopHead)
    iv: [max_iv]IvGroup = undefined,
    n_iv: u8 = 0,
    /// Some self-loop of the module may leave to fill the TLB (`fillExit`).
    fill_exit: bool = false,
    /// A self-loop left without windows below jc.iv_trip_min: the ops they
    /// would take (`ivSites`).
    iv_sites: u64 = 0,
    // The planners' scratch, here rather than on the kernel stack (the Emit
    // lives in the CPU, jitcore.zig `newEmit`).
    tmp: Tmp = undefined,
};

/// The host address of a pair or Q access (i64), kept for its other parts.
const l_host: u32 = cm.l_mem;

/// Bytes of one element of kind h (one register of a pair, a Q half: 8).
fn width(h: H) u64 {
    return switch (h) {
        .ldr8_i, .ldr8_w, .ldr8_r, .str8_i, .str8_w, .str8_r => 1,
        .ldr16_i, .ldr16_w, .ldr16_r, .str16_i, .str16_w, .str16_r => 2,
        .ldr32_i, .ldr32_w, .ldr32_r, .str32_i, .str32_w, .str32_r, .ldp32, .ldp32_w, .stp32, .stp32_w => 4,
        else => 8,
    };
}

pub fn supported(o: Op) bool {
    return switch (o.h) {
        // What the decoder makes: zero extension (d = 0) or sign extension
        // from the access width (d = 64 - width), a W mask by g (0 or 1).
        .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i, .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w, .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => (o.d == 0 or o.d == 64 - 8 * width(o.h)) and o.g <= 1,
        .ldp32, .ldp32_w => o.d == 0 or o.d == 32,
        .ldr_v => o.d <= 3 and o.e <= 2,
        else => true,
    };
}

/// Data slot of a store or load: an X/SP slot or a V slot.
fn data(slot: u8) Use {
    return .{ .read = cm.xbit(slot), .vread = cm.vbit(slot) };
}

pub fn usage(o: Op) Use {
    const base = cm.xbit(o.b);
    return switch (o.h) {
        .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i => .{ .read = base, .write = cm.xbit(o.a) },
        .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w => .{ .read = base, .write = base | cm.xbit(o.a) },
        .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => .{ .read = base | cm.xbit(o.c), .write = cm.xbit(o.a) },
        .str8_i, .str16_i, .str32_i, .str64_i => blk: {
            var u = data(o.a);
            u.read |= base;
            break :blk u;
        },
        .str8_w, .str16_w, .str32_w, .str64_w => blk: {
            var u = data(o.a);
            u.read |= base;
            u.write = base;
            break :blk u;
        },
        .str8_r, .str16_r, .str32_r, .str64_r => blk: {
            var u = data(o.a);
            u.read |= base | cm.xbit(o.c);
            break :blk u;
        },
        .ldp32, .ldp64 => .{ .read = base, .write = cm.xbit(o.a) | cm.xbit(o.c) },
        .ldp32_w, .ldp64_w => .{ .read = base, .write = base | cm.xbit(o.a) | cm.xbit(o.c) },
        .stp32, .stp64, .stp32_w, .stp64_w => blk: {
            var u = data(o.a);
            u.add(data(o.c));
            u.read |= base;
            if (o.h == .stp32_w or o.h == .stp64_w) u.write = base;
            break :blk u;
        },
        .ldr_v, .ldr_q_i, .ldr_q_r => .{ .read = base | (if (o.h == .ldr_q_r or (o.h == .ldr_v and o.e == 2)) cm.xbit(o.c) else 0), .write = if (o.h == .ldr_v and o.e == 1) base else 0, .vwrite = cm.vbit(o.a) },
        .ldr_q_w => .{ .read = base, .write = base, .vwrite = cm.vbit(o.a) },
        .str_q_i, .str_q_r => .{ .read = base | (if (o.h == .str_q_r) cm.xbit(o.c) else 0), .vread = cm.vbit(o.a) },
        .str_q_w => .{ .read = base, .write = base, .vread = cm.vbit(o.a) },
        .ldp_q => .{ .read = base, .vwrite = cm.vbit(o.a) | cm.vbit(o.c) },
        .ldp_q_w => .{ .read = base, .write = base, .vwrite = cm.vbit(o.a) | cm.vbit(o.c) },
        .stp_q => .{ .read = base, .vread = cm.vbit(o.a) | cm.vbit(o.c) },
        .stp_q_w => .{ .read = base, .write = base, .vread = cm.vbit(o.a) | cm.vbit(o.c) },
        else => unreachable,
    };
}

// ---- addresses ----------------------------------------------------------------

/// Push slot b + off onto the stack (b = XZR: a literal's absolute address).
fn vaImmPush(e: *Emit, b: u8, off: u64) void {
    if (b == ops.zr) {
        e.emitPc(off);
    } else {
        cm.get(e, b);
        if (off != 0) {
            e.k64(off);
            e.op(W.i64_add);
        }
    }
}

/// l_va = slot b + off (b = XZR: a literal's absolute address).
fn vaImm(e: *Emit, b: u8, off: u64) void {
    vaImmPush(e, b, off);
    e.set(cm.l_va);
}

/// Push slot b + op2(slot c) onto the stack, op2(v) = ((v << s1) >>a s2) & mask.
fn vaRegPush(e: *Emit, b: u8, c: u8, s1: u8, s2: u8, mask: u64) void {
    cm.get(e, b);
    cm.get(e, c);
    if (s1 & 63 != 0) {
        e.k64(s1 & 63);
        e.op(W.i64_shl);
    }
    if (s2 & 63 != 0) {
        e.k64(s2 & 63);
        e.op(W.i64_shr_s);
    }
    if (mask != std.math.maxInt(u64)) {
        e.k64(mask);
        e.op(W.i64_and);
    }
    e.op(W.i64_add);
}

/// l_va = slot b + op2(slot c), op2(v) = ((v << s1) >>a s2) & mask.
fn vaReg(e: *Emit, b: u8, c: u8, s1: u8, s2: u8, mask: u64) void {
    vaRegPush(e, b, c, s1, s2, mask);
    e.set(cm.l_va);
}

/// Pre/post index: l_va = b + (pre ? imm : 0).
fn vaIndex(e: *Emit, o: Op, pre: u8) void {
    vaImm(e, o.b, if (pre != 0) o.imm else 0);
}

/// b += imm (after the access).
fn writeback(e: *Emit, o: Op) void {
    if (o.imm == 0) return;
    cm.get(e, o.b);
    e.k64(o.imm);
    e.op(W.i64_add);
    cm.set(e, o.b);
}

/// Native host-address local (`i32` on `mem32`, `i64` on `mem64`).
fn lHost(e: *const Emit) u32 {
    return if (e.hasPtrs()) cm.l_mem32 else l_host;
}
fn lCache(e: *const Emit, slot: u32) u32 {
    return (if (e.hasPtrs()) cm.l_mem32 else cm.l_mem) + 1 + slot;
}
fn lHoist(e: *const Emit, slot: u32) u32 {
    return (if (e.hasPtrs()) cm.l_hoist32 else cm.l_hoist) + slot;
}
fn lIvAdd(e: *const Emit, slot: u32) u32 {
    return (if (e.hasPtrs()) cm.l_iv32 else cm.l_iv) + slot;
}

/// After `e.tlbCheck`: keep the host address in `lHost(e)` as well and leave it
/// on the stack as a memory operand (no `i32 <-> i64` round-trip on `mem32`).
fn keepHost(e: *Emit) void {
    if (e.hasPtrs()) {
        e.tee(cm.l_mem32);
        return;
    }
    if (e.mem32) e.op(W.i64_ext_u);
    e.tee(l_host);
    e.addr();
}
/// Push the kept host address as a memory operand.
fn hostOf(e: *Emit, base: u32) void {
    e.get(base);
    if (!e.hasPtrs()) e.addr();
}

const ResolvedAddr = struct {
    off: u64,
    base: u32,
};

fn isVLoad(h: H) bool {
    return switch (h) {
        .ldr_v, .ldr_q_i, .ldr_q_w, .ldr_q_r, .ldp_q, .ldp_q_w => true,
        else => false,
    };
}

/// Emit the address calculation and TLB/hardware-MMU permission check (or reuse
/// a cached base local), leaving the address operand on the stack (`memory 1`
/// `(u32)va` when `e.hw_mmu`, else `memory 0` host address). For pairs/Q, `base`
/// is the local holding the address (when `base == lHost(e)`, caller must `keepHost`).
fn emitAddr(e: *Emit, o: Op, at: At, tlb_off: u64, size: u64, is_reg: bool, wb: bool, pre: u8) ResolvedAddr {
    const p: Plan = if (at.k < max_plan_ops) e.x.mem.plan[at.k] else .{};
    const is_write = tlb_off == jc.tlb_w_off;
    switch (p.mode) {
        .normal => {
            if (p.is_const) {
                const va: u64 = @bitCast(e.x.mem.head_lo[p.cluster]);
                if (e.hw_mmu) {
                    if (p.is_pic) e.hwPermCheckPic(at.k, at.pc, is_write, va, size) else e.hwPermCheckConst(at.k, at.pc, is_write, va, size);
                } else {
                    if (p.is_pic) e.tlbCheckPic(at.k, at.pc, tlb_off, va, size) else e.tlbCheckConst(at.k, at.pc, tlb_off, va, size);
                }
                return .{ .off = 0, .base = lHost(e) };
            }
            if (!e.pic_pc and !is_reg and !wb and o.b == ops.zr and (e.hw_mmu or (o.imm & 4095) + size <= 4096)) {
                if (e.hw_mmu)
                    e.hwPermCheckConst(at.k, at.pc, is_write, o.imm, size)
                else
                    e.tlbCheckConst(at.k, at.pc, tlb_off, o.imm, size);
                return .{ .off = 0, .base = lHost(e) };
            }
            normalVa(e, o, p, is_reg, wb, pre);
            if (e.hw_mmu) {
                e.hwPermCheck(at.k, at.pc, is_write, size, size);
            } else if (isVLoad(o.h)) {
                vCheck(e, at, !is_reg and !wb and o.b == ops.zr, o.imm, size);
            } else {
                e.tlbCheck(at.k, at.pc, tlb_off, size);
            }
            return .{ .off = 0, .base = lHost(e) };
        },
        .iv_use => {
            // In the loop head's page window: direct `(u32)va` on memory 1 under hw_mmu,
            // else `va + addend` directly on stack.
            normalVaPush(e, o, p, is_reg, wb, pre);
            if (e.hw_mmu) {
                e.op(W.i32_wrap);
                return .{ .off = 0, .base = lHost(e) };
            }
            // On a memory32 kernel an i32 sum of the low halves, as in the
            // core's `tlbHost`.
            e.addr();
            e.get(lIvAdd(e, p.slot));
            if (!e.hasPtrs()) e.addr();
            e.op(if (e.mem32) W.i32_add else W.i64_add);
            return .{ .off = 0, .base = lHost(e) };
        },
        .head => {
            const lo = e.x.mem.head_lo[p.cluster];
            const span = e.x.mem.head_span[p.cluster];
            const chk_off: u64 = if (p.is_write) jc.tlb_w_off else jc.tlb_r_off;
            const is_narrow = narrow(e, if (e.rg) |rg| rg.cur else 0) or @as(u64, span) + 1 == size;
            if (is_reg and !p.use_imm) {
                normalVa(e, o, p, true, false, 0);
                if (e.hw_mmu) {
                    if (is_narrow)
                        e.hwPermCheck(at.k, at.pc, p.is_write, size, @as(u64, span) + 1)
                    else
                        e.hwPermCheckSpan(at.k, at.pc, p.is_write, @as(u64, span) + 1);
                } else if (is_narrow) {
                    e.tlbCheck(at.k, at.pc, chk_off, @as(u64, span) + 1);
                } else {
                    e.tlbCheckSpan(at.k, at.pc, chk_off, @as(u64, span) + 1);
                }
            } else if (p.is_const) {
                if (e.hw_mmu) {
                    if (p.is_pic)
                        e.hwPermCheckPic(at.k, at.pc, p.is_write, @bitCast(lo), @as(u64, span) + 1)
                    else
                        e.hwPermCheckConst(at.k, at.pc, p.is_write, @bitCast(lo), @as(u64, span) + 1);
                } else {
                    if (p.is_pic)
                        e.tlbCheckPic(at.k, at.pc, chk_off, @bitCast(lo), @as(u64, span) + 1)
                    else
                        e.tlbCheckConst(at.k, at.pc, chk_off, @bitCast(lo), @as(u64, span) + 1);
                }
            } else {
                vaImm(e, o.b, @bitCast(lo));
                if (e.hw_mmu) {
                    if (is_narrow)
                        e.hwPermCheck(at.k, at.pc, p.is_write, size, @as(u64, span) + 1)
                    else
                        e.hwPermCheckSpan(at.k, at.pc, p.is_write, @as(u64, span) + 1);
                } else if (is_narrow) {
                    e.tlbCheck(at.k, at.pc, chk_off, @as(u64, span) + 1);
                } else {
                    e.tlbCheckSpan(at.k, at.pc, chk_off, @as(u64, span) + 1);
                }
            }
            if (p.slot == no_cache_slot) {
                return .{ .off = p.delta, .base = lHost(e) };
            }
            const l_base = lCache(e, p.slot);
            if (e.hasPtrs()) {
                e.tee(l_base);
            } else {
                if (e.mem32) e.op(W.i64_ext_u);
                e.tee(l_base);
                e.addr();
            }
            return .{ .off = p.delta, .base = l_base };
        },
        .use => {
            if (p.slot == no_cache_slot) {
                if (p.is_const) {
                    const va: u64 = @as(u64, @bitCast(e.x.mem.head_lo[p.cluster])) +% p.delta;
                    if (p.is_pic) {
                        e.emitPc(va);
                        e.op(W.i32_wrap);
                    } else {
                        e.k32(@bitCast(@as(u32, @truncate(va))));
                    }
                } else {
                    normalVaPush(e, o, .{ .mode = .normal }, is_reg, wb, pre);
                    e.op(W.i32_wrap);
                }
                return .{ .off = 0, .base = lHost(e) };
            }
            const l_base = lCache(e, p.slot);
            hostOf(e, l_base);
            return .{ .off = p.delta, .base = l_base };
        },
        .hoist_use, .rg_hoist_use => {
            if (p.mode == .hoist_use and p.slot == no_cache_slot) {
                normalVaPush(e, o, .{ .mode = .normal }, is_reg, wb, pre);
                e.op(W.i32_wrap);
                return .{ .off = 0, .base = lHost(e) };
            }
            const l_base = lHoist(e, p.slot);
            hostOf(e, l_base);
            return .{ .off = p.delta, .base = l_base };
        },
        .rg_hoist_head => {
            // Check l_g bit (32 + slot): on the first iteration of the region loop,
            // run hwPermCheck/tlbCheck once and cache base in lHoist(slot); all
            // subsequent iterations skip the check via a predicted-not-taken branch.
            // Using bits 32..35 avoids colliding with checked-member bits 0..31.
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
                        e.hwPermCheckPic(at.k, at.pc, h.is_write, @bitCast(h.min_off), 1)
                    else
                        e.hwPermCheckConst(at.k, at.pc, h.is_write, @bitCast(h.min_off), 1);
                } else {
                    vaImm(e, h.reg, @bitCast(h.min_off));
                    e.hwPermCheckSpan(at.k, at.pc, h.is_write, @as(u64, h.span) + 1);
                }
            } else if (h.is_const) {
                if (h.is_pic)
                    e.tlbCheckPic(at.k, at.pc, chk_off, @bitCast(h.min_off), 1)
                else
                    e.tlbCheckConst(at.k, at.pc, chk_off, @bitCast(h.min_off), 1);
            } else {
                vaImm(e, h.reg, @bitCast(h.min_off));
                e.tlbCheckSpan(at.k, at.pc, chk_off, @as(u64, h.span) + 1);
            }
            if (!e.hasPtrs() and e.mem32) e.op(W.i64_ext_u);
            e.set(l_base);
            e.get(l_g);
            e.k64(bit);
            e.op(W.i64_or);
            e.set(l_g);
            e.close();
            hostOf(e, l_base);
            return .{ .off = p.delta, .base = l_base };
        },
    }
}

/// Push va of an access without a plan onto the stack (`.iv_use`).
fn normalVaPush(e: *Emit, o: Op, p: Plan, is_reg: bool, wb: bool, pre: u8) void {
    if (is_reg) {
        if (o.h == .ldr_v) vaRegPush(e, o.b, o.c, o.f, o.g, o.imm) else vaRegPush(e, o.b, o.c, o.e, o.f, o.imm);
    } else if (p.is_const) {
        const va: u64 = @bitCast(e.x.mem.head_lo[p.cluster]);
        if (p.is_pic) e.emitPc(va) else e.k64(va);
    } else if (wb) {
        vaImmPush(e, o.b, if (pre != 0) o.imm else 0);
    } else {
        vaImmPush(e, o.b, o.imm);
    }
}

/// l_va of an access without a plan (`.normal`).
fn normalVa(e: *Emit, o: Op, p: Plan, is_reg: bool, wb: bool, pre: u8) void {
    normalVaPush(e, o, p, is_reg, wb, pre);
    e.set(cm.l_va);
}

/// Guest memory load/store: direct `memory 1` under `e.hw_mmu`, else `memory 0`.
inline fn guestMem(e: *Emit, opc: u8, alignment: u8, off: u64) void {
    if (e.hw_mmu) e.mem1(opc, alignment, off) else e.mem(opc, alignment, off);
}

/// With SIMD: a guest v128 load or store at the address operand on the stack.
fn vmem(e: *Emit, code: u32, off: u64) void {
    if (e.hw_mmu) {
        e.vmem1(code, 0, off);
    } else {
        e.vop(code);
        e.uleb(0);
        e.uleb(off);
    }
}
/// The V register whose low half is slot s.
fn vreg(s: u8) u8 {
    return (s - ops.v0_slot) / 2;
}

fn loadOp(size: u64, signed: bool) u8 {
    return switch (size) {
        1 => if (signed) W.i64_load8_s else W.i64_load8_u,
        2 => if (signed) W.i64_load16_s else W.i64_load16_u,
        4 => if (signed) W.i64_load32_s else W.i64_load32_u,
        else => W.i64_load,
    };
}
fn storeOp(size: u64) u8 {
    return switch (size) {
        1 => W.i64_store8,
        2 => W.i64_store16,
        4 => W.i64_store32,
        else => W.i64_store,
    };
}
fn storeSlot(e: *Emit, slot: u8, size: u64, off: u64) void {
    if (size == 8 and cm.isV(slot) and ((slot - ops.v0_slot) & 1) == 0 and cm.isDOnly(e, vreg(slot))) {
        e.get(cm.vloc(vreg(slot)));
        guestMem(e, 0x39, 0, off); // f64.store
    } else if (size == 4 and cm.isV(slot) and ((slot - ops.v0_slot) & 1) == 0 and cm.isSOnly(e, vreg(slot))) {
        e.get(cm.vloc(vreg(slot)));
        guestMem(e, 0x38, 0, off); // f32.store
    } else if (e.simd and cm.isV(slot) and ((slot - ops.v0_slot) & 1) == 0 and (size == 4 or size == 8)) {
        cm.getV(e, vreg(slot));
        vmem(e, if (size == 8) cm.S.v128_store64_lane else cm.S.v128_store32_lane, off);
        e.op(0);
    } else {
        cm.get(e, slot);
        guestMem(e, storeOp(size), 0, off);
    }
}

// ---- emission -----------------------------------------------------------------

/// The TLB check of a load into V registers: `tlbCheckSplit`, but a plain
/// `tlbCheck` for a literal (`lit`: the address `va` is the op's) that
/// stays in its page, which saves the call's bytes in FP code full of
/// constant loads.
fn vCheck(e: *Emit, at: At, lit: bool, va: u64, n: u64) void {
    if (lit and (va & 4095) + n <= 4096) e.tlbCheck(at.k, at.pc, jc.tlb_r_off, n) else e.tlbCheckSplit(at.k, at.pc, n);
}

pub fn emit(e: *Emit, o: Op, at: At) void {
    const r_off = jc.tlb_r_off;
    const w_off = jc.tlb_w_off;
    const size = width(o.h);
    switch (o.h) {
        .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i, .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w, .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => {
            const wb = switch (o.h) {
                .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w => true,
                else => false,
            };
            const is_reg = switch (o.h) {
                .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => true,
                else => false,
            };
            const a = emitAddr(e, o, at, r_off, size, is_reg, wb, o.f);
            const signed = o.d != 0;
            guestMem(e, loadOp(size, signed), 0, a.off);
            if (signed and o.g & 1 != 0) {
                e.k64(0xffff_ffff);
                e.op(W.i64_and);
            }
            // Writeback, then Rt: with Rt == Rn the loaded value stays.
            if (wb and o.a != o.b) writeback(e, o);
            cm.set(e, o.a);
        },
        .str8_i, .str16_i, .str32_i, .str64_i, .str8_w, .str16_w, .str32_w, .str64_w, .str8_r, .str16_r, .str32_r, .str64_r => {
            const wb = switch (o.h) {
                .str8_w, .str16_w, .str32_w, .str64_w => true,
                else => false,
            };
            const is_reg = switch (o.h) {
                .str8_r, .str16_r, .str32_r, .str64_r => true,
                else => false,
            };
            const a = emitAddr(e, o, at, w_off, size, is_reg, wb, o.f);
            storeSlot(e, o.a, size, a.off);
            if (wb) writeback(e, o);
        },
        .ldp32, .ldp64, .ldp32_w, .ldp64_w => {
            const wb = o.h == .ldp32_w or o.h == .ldp64_w;
            const a = emitAddr(e, o, at, r_off, 2 * size, false, wb, o.e);
            if (a.base == lHost(e)) keepHost(e);
            const signed = o.d != 0; // LDPSW
            guestMem(e, loadOp(size, signed), 0, a.off);
            cm.set(e, o.a);
            hostOf(e, a.base);
            guestMem(e, loadOp(size, signed), 0, a.off + size);
            cm.set(e, o.c); // after Rt: Rt2 wins when they are equal
            if (wb and o.b != o.a and o.b != o.c) writeback(e, o);
        },
        .stp32, .stp64, .stp32_w, .stp64_w => {
            const wb = o.h == .stp32_w or o.h == .stp64_w;
            const a = emitAddr(e, o, at, w_off, 2 * size, false, wb, o.e);
            if (o.a == ops.zr and o.c == ops.zr and size == 4) {
                e.k64(0);
                guestMem(e, W.i64_store, 0, a.off);
            } else if (o.a == ops.zr and o.c == ops.zr and size == 8 and e.simd) {
                e.vop(cm.S.v128_const);
                e.ops(&([_]u8{0} ** 16));
                vmem(e, cm.S.v128_store, a.off);
            } else {
                if (a.base == lHost(e)) keepHost(e);
                storeSlot(e, o.a, size, a.off);
                hostOf(e, a.base);
                storeSlot(e, o.c, size, a.off + size);
            }
            if (wb) writeback(e, o);
        },
        .ldr_v => {
            const n: u64 = @as(u64, 1) << @intCast(o.d);
            const a = emitAddr(e, o, at, r_off, n, o.e == 2, o.e == 1, o.f);
            if (n == 8 and cm.isDOnly(e, vreg(o.a))) {
                guestMem(e, 0x2b, 0, a.off); // f64.load
                if (o.e == 1) writeback(e, o);
                e.set(cm.vloc(vreg(o.a)));
            } else if (n == 4 and cm.isSOnly(e, vreg(o.a))) {
                guestMem(e, 0x2a, 0, a.off); // f32.load
                if (o.e == 1) writeback(e, o);
                e.set(cm.vloc(vreg(o.a)));
            } else if (e.simd and (n == 4 or n == 8)) {
                vmem(e, if (n == 8) cm.S.v128_load64_zero else cm.S.v128_load32_zero, a.off);
                if (o.e == 1) writeback(e, o);
                cm.setV(e, vreg(o.a));
            } else {
                guestMem(e, loadOp(n, false), 0, a.off);
                if (o.e == 1) writeback(e, o);
                cm.setScalar(e, o.a);
            }
        },
        .ldr_q_i, .ldr_q_w, .ldr_q_r => {
            const a = emitAddr(e, o, at, r_off, 16, o.h == .ldr_q_r, o.h == .ldr_q_w, o.f);
            if (e.simd) {
                vmem(e, cm.S.v128_load, a.off);
                cm.setV(e, vreg(o.a));
            } else {
                if (a.base == lHost(e)) keepHost(e);
                guestMem(e, W.i64_load, 0, a.off);
                cm.set(e, o.a);
                hostOf(e, a.base);
                guestMem(e, W.i64_load, 0, a.off + 8);
                cm.set(e, o.a + 1);
            }
            if (o.h == .ldr_q_w) writeback(e, o);
        },
        .str_q_i, .str_q_w, .str_q_r => {
            const a = emitAddr(e, o, at, w_off, 16, o.h == .str_q_r, o.h == .str_q_w, o.f);
            if (e.simd) {
                cm.getV(e, vreg(o.a));
                vmem(e, cm.S.v128_store, a.off);
            } else {
                if (a.base == lHost(e)) keepHost(e);
                cm.get(e, o.a);
                guestMem(e, W.i64_store, 0, a.off);
                hostOf(e, a.base);
                cm.get(e, o.a + 1);
                guestMem(e, W.i64_store, 0, a.off + 8);
            }
            if (o.h == .str_q_w) writeback(e, o);
        },
        .ldp_q, .ldp_q_w => {
            const a = emitAddr(e, o, at, r_off, 32, false, o.h == .ldp_q_w, o.e);
            if (a.base == lHost(e)) keepHost(e);
            if (e.simd) {
                // Rt, then Rt2: Rt2 wins when they are equal.
                vmem(e, cm.S.v128_load, a.off);
                cm.setV(e, vreg(o.a));
                hostOf(e, a.base);
                vmem(e, cm.S.v128_load, a.off + 16);
                cm.setV(e, vreg(o.c));
            } else {
                guestMem(e, W.i64_load, 0, a.off);
                cm.set(e, o.a);
                // Rt's halves, then Rt2's: Rt2 wins when they are equal.
                const rest = [3]struct { u64, u8 }{ .{ 8, o.a + 1 }, .{ 16, o.c }, .{ 24, o.c + 1 } };
                for (rest) |p| {
                    hostOf(e, a.base);
                    guestMem(e, W.i64_load, 0, a.off + p[0]);
                    cm.set(e, p[1]);
                }
            }
            if (o.h == .ldp_q_w) writeback(e, o);
        },
        .stp_q, .stp_q_w => {
            const a = emitAddr(e, o, at, w_off, 32, false, o.h == .stp_q_w, o.e);
            if (a.base == lHost(e)) keepHost(e);
            if (e.simd) {
                cm.getV(e, vreg(o.a));
                vmem(e, cm.S.v128_store, a.off);
                hostOf(e, a.base);
                cm.getV(e, vreg(o.c));
                vmem(e, cm.S.v128_store, a.off + 16);
            } else {
                cm.get(e, o.a);
                guestMem(e, W.i64_store, 0, a.off);
                const rest = [3]struct { u64, u8 }{ .{ 8, o.a + 1 }, .{ 16, o.c }, .{ 24, o.c + 1 } };
                for (rest) |p| {
                    hostOf(e, a.base);
                    cm.get(e, p[1]);
                    guestMem(e, W.i64_store, 0, a.off + p[0]);
                }
            }
            if (o.h == .stp_q_w) writeback(e, o);
        },
        else => unreachable,
    }
}

// ---- intra-member symbolic SSA TLB planner -----------------------------------

const SymKind = enum(u8) { reg_off, constant };

const SymVal = struct {
    kind: SymKind = .reg_off,
    is_pic: bool = false,
    root: u16 = 0,
    off: i64 = 0,
    val: u64 = 0,
};

const MemDesc = struct {
    is_write: bool,
    base: u8,
    off: i64,
    wb_delta: i64,
    size: u8,
    is_wb: bool,
    is_reg: bool,
    is_pair: bool,
};

fn memDesc(o0: Op) ?MemDesc {
    const o = if (jit.family(o0.h) == .mem) o0 else blk: {
        if (o0.h == .generic) {
            if (ops.xzrLoad(@truncate(o0.aux()), o0.imm)) |l| {
                if (supported(l)) break :blk l;
            }
        }
        return null;
    };
    const imm_s: i64 = @bitCast(o.imm);
    const w: u8 = @intCast(width(o.h));
    return switch (o.h) {
        .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i => .{ .is_write = false, .base = o.b, .off = imm_s, .wb_delta = 0, .size = w, .is_wb = false, .is_reg = false, .is_pair = false },
        .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w => .{ .is_write = false, .base = o.b, .off = if (o.f != 0) imm_s else 0, .wb_delta = imm_s, .size = w, .is_wb = true, .is_reg = false, .is_pair = false },
        .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => .{ .is_write = false, .base = o.b, .off = 0, .wb_delta = 0, .size = w, .is_wb = false, .is_reg = true, .is_pair = false },
        .str8_i, .str16_i, .str32_i, .str64_i => .{ .is_write = true, .base = o.b, .off = imm_s, .wb_delta = 0, .size = w, .is_wb = false, .is_reg = false, .is_pair = false },
        .str8_w, .str16_w, .str32_w, .str64_w => .{ .is_write = true, .base = o.b, .off = if (o.f != 0) imm_s else 0, .wb_delta = imm_s, .size = w, .is_wb = true, .is_reg = false, .is_pair = false },
        .str8_r, .str16_r, .str32_r, .str64_r => .{ .is_write = true, .base = o.b, .off = 0, .wb_delta = 0, .size = w, .is_wb = false, .is_reg = true, .is_pair = false },
        .ldp32, .ldp64 => .{ .is_write = false, .base = o.b, .off = imm_s, .wb_delta = 0, .size = 2 * w, .is_wb = false, .is_reg = false, .is_pair = true },
        .ldp32_w, .ldp64_w => .{ .is_write = false, .base = o.b, .off = if (o.e != 0) imm_s else 0, .wb_delta = imm_s, .size = 2 * w, .is_wb = true, .is_reg = false, .is_pair = true },
        .stp32, .stp64 => .{ .is_write = true, .base = o.b, .off = imm_s, .wb_delta = 0, .size = 2 * w, .is_wb = false, .is_reg = false, .is_pair = true },
        .stp32_w, .stp64_w => .{ .is_write = true, .base = o.b, .off = if (o.e != 0) imm_s else 0, .wb_delta = imm_s, .size = 2 * w, .is_wb = true, .is_reg = false, .is_pair = true },
        .ldr_v => .{
            .is_write = false,
            .base = o.b,
            .off = if (o.e == 0) imm_s else if (o.e == 1 and o.f != 0) imm_s else 0,
            .wb_delta = if (o.e == 1) imm_s else 0,
            .size = @as(u8, 1) << @intCast(o.d & 3),
            .is_wb = o.e == 1,
            .is_reg = o.e == 2,
            .is_pair = false,
        },
        .ldr_q_i => .{ .is_write = false, .base = o.b, .off = imm_s, .wb_delta = 0, .size = 16, .is_wb = false, .is_reg = false, .is_pair = false },
        .ldr_q_w => .{ .is_write = false, .base = o.b, .off = if (o.f != 0) imm_s else 0, .wb_delta = imm_s, .size = 16, .is_wb = true, .is_reg = false, .is_pair = false },
        .ldr_q_r => .{ .is_write = false, .base = o.b, .off = 0, .wb_delta = 0, .size = 16, .is_wb = false, .is_reg = true, .is_pair = false },
        .str_q_i => .{ .is_write = true, .base = o.b, .off = imm_s, .wb_delta = 0, .size = 16, .is_wb = false, .is_reg = false, .is_pair = false },
        .str_q_w => .{ .is_write = true, .base = o.b, .off = if (o.f != 0) imm_s else 0, .wb_delta = imm_s, .size = 16, .is_wb = true, .is_reg = false, .is_pair = false },
        .str_q_r => .{ .is_write = true, .base = o.b, .off = 0, .wb_delta = 0, .size = 16, .is_wb = false, .is_reg = true, .is_pair = false },
        .ldp_q => .{ .is_write = false, .base = o.b, .off = imm_s, .wb_delta = 0, .size = 32, .is_wb = false, .is_reg = false, .is_pair = true },
        .ldp_q_w => .{ .is_write = false, .base = o.b, .off = if (o.e != 0) imm_s else 0, .wb_delta = imm_s, .size = 32, .is_wb = true, .is_reg = false, .is_pair = true },
        .stp_q => .{ .is_write = true, .base = o.b, .off = imm_s, .wb_delta = 0, .size = 32, .is_wb = false, .is_reg = false, .is_pair = true },
        .stp_q_w => .{ .is_write = true, .base = o.b, .off = if (o.e != 0) imm_s else 0, .wb_delta = imm_s, .size = 32, .is_wb = true, .is_reg = false, .is_pair = true },
        else => null,
    };
}

pub fn isGenericCall(e: *Emit, o: Op) bool {
    if (jit.family(o.h) != .none) return false;
    if (gen_ops.decode(o.aux()) != null) return false;
    if (atomic.decode(o.aux())) |a| {
        if (atomic.enabled(e, a)) return false;
    }
    if (ops.xzrLoad(@truncate(o.aux()), o.imm)) |l| {
        if (supported(l)) return false;
    }
    if (vec.decode(o.aux())) |v| {
        if (vec.enabled(e, v)) return false;
    }
    if (crc.decode(o.aux())) |x| {
        if (crc.enabled(e, x)) return false;
    }
    return true;
}

fn inSymRange(x: i64) bool {
    return x >= -max_sym_off and x <= max_sym_off;
}

noinline fn resetSyms(syms: *[32]SymVal, base_id: u16) void {
    for (0..32) |r| {
        syms[r] = .{ .kind = .reg_off, .root = base_id + @as(u16, @intCast(r)), .off = 0 };
    }
}

fn symOf(syms: *const [32]SymVal, slot: u8) ?SymVal {
    if (slot == ops.zr) return .{ .kind = .constant, .val = 0 };
    if (slot < 32) return syms[slot];
    return null;
}

fn evalOp2Const(val: u64, s1: u8, s2: u8, mask: u64) u64 {
    const sh1: u6 = @truncate(s1);
    const sh2: u6 = @truncate(s2);
    const shifted: u64 = @bitCast(@as(i64, @bitCast(val << sh1)) >> sh2);
    return shifted & mask;
}

fn invalidateSymMask(syms: *[32]SymVal, mask: u32, next_id: *u16) void {
    var m = mask;
    while (m != 0) : (m &= m - 1) {
        const r: usize = @ctz(m);
        syms[r] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
        next_id.* += 1;
    }
}

fn stepSymAddConst(syms: *[32]SymVal, dst: u8, sb: SymVal, delta_u: u64, next_id: *u16) void {
    const delta: i64 = @bitCast(delta_u);
    if (sb.kind == .constant) {
        syms[dst] = .{ .kind = .constant, .is_pic = sb.is_pic, .val = sb.val +% delta_u };
        return;
    } else if (sb.kind == .reg_off and inSymRange(delta)) {
        const noff = sb.off + delta;
        if (inSymRange(noff)) {
            syms[dst] = .{ .kind = .reg_off, .root = sb.root, .off = noff };
            return;
        }
    }
    syms[dst] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
    next_id.* += 1;
}

noinline fn stepSym(syms: *[32]SymVal, o: Op, next_id: *u16, pic_pc: bool) void {
    switch (o.h) {
        .nop, .b_f => return,
        .movi => {
            if (o.a < 32) {
                syms[o.a] = .{ .kind = .constant, .is_pic = pic_pc and o.d != 0, .val = o.imm };
            }
            return;
        },
        .movk => {
            if (o.a < 32) {
                if (syms[o.a].kind == .constant and !syms[o.a].is_pic) {
                    const piece: u64 = @as(u64, o.e) | (@as(u64, o.f) << 8);
                    syms[o.a].val = (syms[o.a].val & o.imm) | (piece << @intCast(o.d & 63));
                } else {
                    syms[o.a] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                    next_id.* += 1;
                }
            }
            return;
        },
        .mov => {
            if (o.a < 32) {
                if (o.imm == std.math.maxInt(u64) and o.b < 32) {
                    syms[o.a] = syms[o.b];
                } else {
                    syms[o.a] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                    next_id.* += 1;
                }
            }
            return;
        },
        .add_i => {
            if (o.a < 32) {
                if (o.d == 0 and o.b < 32) {
                    const sv = syms[o.b];
                    const delta: i64 = @bitCast(o.imm);
                    if (sv.kind == .constant) {
                        syms[o.a] = .{ .kind = .constant, .is_pic = sv.is_pic, .val = sv.val +% o.imm };
                        return;
                    } else if (sv.kind == .reg_off and inSymRange(delta)) {
                        const noff = sv.off + delta;
                        if (inSymRange(noff)) {
                            syms[o.a] = .{ .kind = .reg_off, .root = sv.root, .off = noff };
                            return;
                        }
                    }
                }
                syms[o.a] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                next_id.* += 1;
            }
            return;
        },
        .adds_i => {
            if (o.a < 32) {
                if (o.d == 0 and o.f != 0 and o.b < 32) {
                    const sv = syms[o.b];
                    const delta_u = o.imm +% @as(u64, o.e & 1);
                    const delta: i64 = @bitCast(delta_u);
                    if (sv.kind == .constant) {
                        syms[o.a] = .{ .kind = .constant, .is_pic = sv.is_pic, .val = sv.val +% delta_u };
                        return;
                    } else if (sv.kind == .reg_off and inSymRange(delta)) {
                        const noff = sv.off + delta;
                        if (inSymRange(noff)) {
                            syms[o.a] = .{ .kind = .reg_off, .root = sv.root, .off = noff };
                            return;
                        }
                    }
                }
                syms[o.a] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                next_id.* += 1;
            }
            return;
        },
        .add_rr => {
            if (o.a < 32) {
                if (o.g == 0 or o.g == 1) {
                    if (symOf(syms, o.b)) |sb| if (symOf(syms, o.c)) |sc| {
                        const sub = (o.g & 1) != 0;
                        if (sc.kind == .constant and !sc.is_pic) {
                            stepSymAddConst(syms, o.a, sb, if (sub) 0 -% sc.val else sc.val, next_id);
                            return;
                        } else if (!sub and sb.kind == .constant and !sb.is_pic) {
                            stepSymAddConst(syms, o.a, sc, sb.val, next_id);
                            return;
                        } else if (sub and sb.kind == .constant and sc.kind == .constant and sb.is_pic and sc.is_pic) {
                            syms[o.a] = .{ .kind = .constant, .is_pic = false, .val = sb.val -% sc.val };
                            return;
                        }
                    };
                }
                syms[o.a] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                next_id.* += 1;
            }
            return;
        },
        .addsub_r => {
            if (o.a < 32) {
                if (o.g == 0 or o.g == 1) {
                    if (symOf(syms, o.b)) |sb| if (symOf(syms, o.c)) |sc| {
                        if (sc.kind == .constant and !sc.is_pic) {
                            const op2_u = evalOp2Const(sc.val, o.d, o.e, o.imm);
                            stepSymAddConst(syms, o.a, sb, if ((o.g & 1) != 0) 0 -% op2_u else op2_u, next_id);
                            return;
                        }
                    };
                }
                syms[o.a] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                next_id.* += 1;
            }
            return;
        },
        .adds_rr => {
            if (o.a < 32 and (o.g & 2) != 0) {
                if ((o.g & 8) == 0) {
                    if (symOf(syms, o.b)) |sb| if (symOf(syms, o.c)) |sc| {
                        const sub = (o.g & 1) != 0;
                        if (sc.kind == .constant and !sc.is_pic) {
                            stepSymAddConst(syms, o.a, sb, if (sub) 0 -% sc.val else sc.val, next_id);
                            return;
                        } else if (!sub and sb.kind == .constant and !sb.is_pic) {
                            stepSymAddConst(syms, o.a, sc, sb.val, next_id);
                            return;
                        } else if (sub and sb.kind == .constant and sc.kind == .constant and sb.is_pic and sc.is_pic) {
                            syms[o.a] = .{ .kind = .constant, .is_pic = false, .val = sb.val -% sc.val };
                            return;
                        }
                    };
                }
                syms[o.a] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                next_id.* += 1;
            }
            return;
        },
        .addsubs_r => {
            if (o.a < 32 and (o.g & 2) != 0) {
                if ((o.g & 8) == 0) {
                    if (symOf(syms, o.b)) |sb| if (symOf(syms, o.c)) |sc| {
                        if (sc.kind == .constant and !sc.is_pic) {
                            const op2_u = evalOp2Const(sc.val, o.d, o.e, o.imm);
                            stepSymAddConst(syms, o.a, sb, if ((o.g & 1) != 0) 0 -% op2_u else op2_u, next_id);
                            return;
                        }
                    };
                }
                syms[o.a] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                next_id.* += 1;
            }
            return;
        },
        .logic_i => {
            if (o.a < 32) {
                if (symOf(syms, o.b)) |sb| if (sb.kind == .constant and !sb.is_pic) {
                    const mask: u64 = if (o.d >= 64) 0 else (~@as(u64, 0)) >> @intCast(o.d & 63);
                    const res: u64 = switch (o.e) {
                        1 => sb.val & o.imm,
                        2 => sb.val ^ o.imm,
                        3 => sb.val | o.imm,
                        else => {
                            syms[o.a] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                            next_id.* += 1;
                            return;
                        },
                    };
                    syms[o.a] = .{ .kind = .constant, .val = res & mask };
                    return;
                };
                syms[o.a] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                next_id.* += 1;
            }
            return;
        },
        .csel => {
            if (o.a < 32) {
                if ((o.imm & ((@as(u64, 1) << 16) | (@as(u64, 1) << 17) | (@as(u64, 1) << 18))) == 0) {
                    if (symOf(syms, o.b)) |sb| if (symOf(syms, o.c)) |sc| {
                        if (sb.kind == sc.kind and ((sb.kind == .constant and sb.is_pic == sc.is_pic and sb.val == sc.val) or
                            (sb.kind == .reg_off and sb.root == sc.root and sb.off == sc.off)))
                        {
                            syms[o.a] = sb;
                            return;
                        }
                    };
                }
                syms[o.a] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                next_id.* += 1;
            }
            return;
        },
        else => {},
    }
    if (memDesc(o)) |mi| {
        var wm = jit.usage(o).write;
        if (mi.is_wb and mi.base < 32) {
            const loaded_into_base = !mi.is_write and ((o.a == mi.base) or (mi.is_pair and o.c == mi.base));
            if (!loaded_into_base) {
                const sv = &syms[mi.base];
                if (sv.kind == .constant) {
                    sv.val +%= @bitCast(mi.wb_delta);
                    wm &= ~(@as(u32, 1) << @intCast(mi.base));
                } else if (sv.kind == .reg_off and inSymRange(mi.wb_delta)) {
                    const noff = sv.off + mi.wb_delta;
                    if (inSymRange(noff)) {
                        sv.off = noff;
                        wm &= ~(@as(u32, 1) << @intCast(mi.base));
                    }
                }
            }
        }
        for (0..32) |r| {
            if (wm & (@as(u32, 1) << @intCast(r)) != 0) {
                syms[r] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
                next_id.* += 1;
            }
        }
        return;
    }
    const wm = jit.usage(o).write;
    for (0..32) |r| {
        if (wm & (@as(u32, 1) << @intCast(r)) != 0) {
            syms[r] = .{ .kind = .reg_off, .root = next_id.*, .off = 0 };
            next_id.* += 1;
        }
    }
}

const Node = struct {
    eligible: bool = false,
    is_write: bool = false,
    is_const: bool = false,
    is_pic: bool = false,
    is_reg: bool = false,
    use_imm: bool = false, // is_reg op folded to constant-offset reg_off/const via sym[idx]
    from_reg_const: bool = false, // base != zr and sym[base] was constant
    spec_elide: bool = false, // speculative zero-hw_perm direct memory 1 access (no hwPermCheck)
    size: u8 = 0,
    seg: u8 = 0,
    epoch: u8 = 0,
    s1: u8 = 0,
    s2: u8 = 0,
    root: u16 = 0,
    idx_root: u16 = 0,
    sym_off: i64 = 0, // sym[base].off before op k
    eff_off: i64 = 0, // sym[base].off + mi.off (for !is_const)
    idx_off: i64 = 0, // sym[idx].off (for is_reg)
    const_addr: u64 = 0, // full address (for is_const) or reg_mask (for is_reg)
    base_const: u64 = 0, // sym[base].val when is_reg and base is constant
    reg_delta: u16 = 0, // offset delta from cluster head for is_reg coalescing
    cluster: u8 = 0xff,
};

const Cluster = struct {
    epoch: u8 = 0,
    seg: u8 = 0,
    is_write: bool = false,
    is_const: bool = false,
    is_pic: bool = false,
    is_reg: bool = false,
    s1: u8 = 0,
    s2: u8 = 0,
    root: u16 = 0,
    idx_root: u16 = 0,
    const_page: u64 = 0, // page (const imm) or reg_mask (is_reg)
    base_const: u64 = 0, // sym[base].val (is_reg + is_const)
    base_off: i64 = 0, // sym[base].off (is_reg + !is_const)
    idx_off: i64 = 0, // sym[idx].off (is_reg)
    min_off: i64 = 0,
    max_off: i64 = 0,
    first_k: u8 = 0,
    last_k: u8 = 0,
    count: u8 = 0,
    slot: u8 = 0xff,
};

/// A region-invariant base register or constant page's accesses (`beginRegion`).
const Cand = struct {
    valid: bool = false,
    is_const: bool = false,
    is_pic: bool = false,
    is_write: bool = false,
    has_loop: bool = false,
    loop_is_write: bool = false,
    reg: u8 = 0,
    const_page: u64 = 0,
    min_off: i64 = 0,
    max_off: i64 = 0,
    loop_min_off: i64 = 0,
    loop_max_off: i64 = 0,
    member_mask: u32 = 0,
    hits: u16 = 0,
};

/// A self-loop-invariant base's accesses (`loopPreheader`).
const HoistCand = struct {
    valid: bool = false,
    is_const: bool = false,
    is_pic: bool = false,
    is_write: bool = false,
    from_seg0: bool = false,
    reg: u8 = 0,
    const_page: u64 = 0,
    min_off: i64 = 0,
    max_off: i64 = 0,
    count: u8 = 0,
    slot: u8 = 0xff,
};

/// Each planner's scratch (`Ext.tmp`), a part of its own: `loopPreheader`
/// calls `planMember` while it still needs its own.
const Tmp = struct {
    member: struct {
        syms: [32]SymVal,
        nodes: [max_plan_ops]Node,
        clusters: [max_clusters]Cluster,
    },
    /// `invHoist`'s, then `ivPlan`'s (which runs after it).
    loop: union {
        pre: struct {
            syms: [32]SymVal,
            cands: [12]HoistCand,
            op_cand: [max_plan_ops]u8,
            op_off: [max_plan_ops]i64,
            op_const_off: [max_plan_ops]u16,
        },
        iv: struct {
            vals: [32]Aff,
            site_group: [max_plan_ops]u8,
        },
    },
    region: struct {
        syms: [32]SymVal,
        cands: [24]Cand,
    },
};

/// True iff `addr` is a non-cross-page `< 4 GiB` address whose ENTIRE host-granule
/// superpage currently has uniform `>= need` (`1=R`, `3=R|W+D+!code`) in `hw_perm`.
fn constPageUniformPerm(cpu: *const kwemu.Cpu, addr: u64, size: u8, is_write: bool) bool {
    if (addr >= (@as(u64, 1) << 32) or (addr & 0xfff) + size > 4096) return false;
    if (cpu.priv.hw_perm_base == 0 or cpu.priv.hw_gran < 4096) return false;
    const n_sub: usize = @intCast(cpu.priv.hw_gran >> 12);
    if (n_sub == 0 or n_sub > 16) return false;
    const vpn_base: usize = @intCast((addr >> 12) & ~(@as(u64, n_sub) - 1));
    if (vpn_base + n_sub > (1 << 20)) return false;
    const perm: [*]const volatile u8 = @ptrFromInt(@as(usize, @intCast(cpu.priv.hw_perm_base)));
    const need: u8 = if (is_write) 3 else 1;
    for (0..n_sub) |k| {
        if ((perm[vpn_base + k] & need) != need) return false;
    }
    return true;
}

/// True iff `addr` is on a uniformly mapped read-only (`R` without `W`, e.g. `.rodata`/`.text`)
/// host-granule superpage `< 4 GiB` without crossing a 4 KiB page boundary.
fn constPageUniformRo(cpu: *const kwemu.Cpu, addr: u64, size: u8) bool {
    if (addr >= (@as(u64, 1) << 32) or (addr & 0xfff) + size > 4096) return false;
    if (cpu.priv.hw_perm_base == 0 or cpu.priv.hw_gran < 4096) return false;
    const n_sub: usize = @intCast(cpu.priv.hw_gran >> 12);
    if (n_sub == 0 or n_sub > 16) return false;
    const vpn_base: usize = @intCast((addr >> 12) & ~(@as(u64, n_sub) - 1));
    if (vpn_base + n_sub > (1 << 20)) return false;
    const perm: [*]const volatile u8 = @ptrFromInt(@as(usize, @intCast(cpu.priv.hw_perm_base)));
    for (0..n_sub) |k| {
        if ((perm[vpn_base + k] & 3) != 1) return false;
    }
    return true;
}

/// Before anything of a module is emitted.
pub fn beginModule(e: *Emit, cpu: *kwemu.Cpu, b: *const kwemu.Block, rg: ?*const jc.Region) void {
    e.x.mem.narrow = 0;
    e.x.mem.n_rg_hoist = 0;
    e.x.mem.rg_in_loop = 0;
    e.x.mem.rg_sp_prol = 0;
    e.x.mem.rg_sp_epil = 0;
    e.x.mem.rg_fp_is_sp = 0;
    e.x.mem.rg_spec_safe = 0;
    e.x.mem.rg_in_deg = 0;
    e.x.mem.is_self_loop = false;
    e.x.mem.spec_hwperm = false;
    for (0..if (rg) |r| r.n else 1) |m| {
        const pc = if (rg) |r| r.block(m).pc else b.pc;
        if (jc.narrowChecks(cpu, pc)) e.x.mem.narrow |= @as(u32, 1) << @intCast(m);
    }
    if (rg == null) {
        const all = jit.ops(cpu, b);
        if (all.len > 0 and jit.selfLoop(all[all.len - 1], b)) {
            e.x.mem.is_self_loop = true;
        }
    }
    if (e.hw_mmu and e.hw_mmu_exact and (cpu.priv.jit.caps & cap_spec_zero_hwperm) != 0 and cpu.priv.hw_perm_base != 0) {
        const cur_off: u64 = @intFromPtr(&cpu.priv.jit.cur) - @intFromPtr(cpu);
        const slot_off: u64 = @intFromPtr(&cpu.priv.jit.cur_slot) - @intFromPtr(cpu);
        if (jc.hostMmu(mmu_op_spec_register, cpu.priv.hw_perm_base, cur_off, slot_off) == 1) {
            e.x.mem.spec_hwperm = true;
        }
    }
}

fn narrow(e: *const Emit, m: usize) bool {
    return e.x.mem.narrow >> @intCast(m) & 1 != 0;
}

fn betweenMask(member_mask: u32, reach: *const [jc.max_members]u32, cluster_mask: u32, n_m: usize) u32 {
    var from_m: u32 = 0;
    var to_m: u32 = 0;
    for (0..n_m) |i| {
        const ib = @as(u32, 1) << @intCast(i);
        if ((cluster_mask & ib) == 0) continue;
        if ((member_mask & ib) != 0) from_m |= reach[i];
        if ((reach[i] & member_mask) != 0) to_m |= ib;
    }
    return member_mask | (from_m & to_m);
}

fn hasReachableReuse(member_mask: u32, reach: *const [jc.max_members]u32, n_m: usize) bool {
    for (0..n_m) |i| {
        if ((member_mask & (@as(u32, 1) << @intCast(i))) != 0 and (reach[i] & member_mask) != 0) return true;
    }
    return false;
}

fn candSubsumedBy(cr: Cand, cw: Cand) bool {
    if (cr.is_write or !cw.is_write or cr.is_const != cw.is_const) return false;
    if ((cr.member_mask & ~cw.member_mask) != 0) return false;
    if (cw.is_const) return cr.const_page == cw.const_page and cr.is_pic == cw.is_pic;
    return cr.reg == cw.reg and cr.min_off >= cw.min_off and cr.max_off <= cw.max_off;
}

fn isSpPostIndexMem(o: Op) bool {
    const mi = memDesc(o) orelse return false;
    return mi.is_wb and mi.base == 31 and mi.off == 0;
}

const SpWriteInfo = struct {
    first_w: u8 = 0xff,
    last_w: u8 = 0xff,
    first_post_wb: bool = false,
};

fn scanSpWrites(o: []const Op) SpWriteInfo {
    var info: SpWriteInfo = .{};
    for (o, 0..) |op, k| {
        if ((jit.usage(op).write & (@as(u32, 1) << 31)) != 0) {
            if (info.first_w == 0xff) {
                info.first_w = @intCast(k);
                info.first_post_wb = isSpPostIndexMem(op);
            }
            info.last_w = @intCast(k);
        }
    }
    return info;
}

fn candSubgraphSafe(
    c: Cand,
    mask: u32,
    sp_prol_mask: u32,
    sp_epil_mask: u32,
    reach: *const [jc.max_members]u32,
    cluster_mask: u32,
    n_m: usize,
    m_write: *const [jc.max_members]u32,
    m_generic: *const [jc.max_members]bool,
) bool {
    const btw = betweenMask(mask, reach, cluster_mask, n_m);
    for (0..n_m) |w| {
        const wb = @as(u32, 1) << @intCast(w);
        if ((btw & wb) == 0) continue;
        if (m_generic[w]) return false;
        if (!c.is_const) {
            if (c.reg == 31) {
                if ((m_write[w] & (@as(u32, 1) << 31)) != 0 and ((sp_prol_mask | sp_epil_mask) & wb) == 0) {
                    return false;
                }
            } else if ((m_write[w] & (@as(u32, 1) << @intCast(c.reg))) != 0) {
                return false;
            }
        }
    }
    return true;
}

/// Region-level (or v2 cluster-level) invariant TLB/hw_perm hoisting planner
/// (called before `locals` for v1 regions and each v2 cluster). Finds up to 4
/// base registers or constant pages invariant across all members reachable
/// between their uses — including frame-scoped SP guards across prologue/body/epilogue
/// and both CFG loops and acyclic multi-member `hw_mmu` dominator DAGs — and
/// allocates `l_hoist + 0..3` slots for them.
const BeginRegionState = struct {
    e: *Emit,
    cpu: *kwemu.Cpu,
    rg: *const jc.Region,
    n_m: usize,
    cluster_mask: u32,
    reach: [jc.max_members]u32 = @splat(0),
    m_write: [jc.max_members]u32 = @splat(0),
    m_generic: [jc.max_members]bool = @splat(false),
    in_loop_mask: u32 = 0,
    has_in_edge: u32 = 0,
    n_cand: usize = 0,
    sp_prol_mask: u32 = 0,
    sp_epil_mask: u32 = 0,
    done: bool = false,
};

fn beginRegionCfgPhase(raw: *anyopaque) void {
    const st: *BeginRegionState = @ptrCast(@alignCast(raw));
    const e = st.e;
    const cpu = st.cpu;
    const rg = st.rg;
    const n_m = st.n_m;
    const cluster_mask = st.cluster_mask;

    var succ: [jc.max_members]u32 = @splat(0);
    var m_has_store: [jc.max_members]bool = @splat(false);
    var all_in_deg: u32 = 0;
    var other_cl_in: bool = false;
    for (0..n_m) |m| {
        const in_cl = (cluster_mask & (@as(u32, 1) << @intCast(m))) != 0;
        const blk = rg.block(m);
        const all = jit.ops(cpu, blk);
        var u: usize = 0;
        while (u < all.len and jit.supported(all[u])) u += 1;
        for (all[0..u]) |op| {
            if (isGenericCall(e, op)) {
                if (in_cl) {
                    st.m_generic[m] = true;
                    m_has_store[m] = true;
                    st.m_write[m] = std.math.maxInt(u32);
                }
                continue;
            }
            if (in_cl) {
                st.m_write[m] |= jit.usage(op).write;
                if (memDesc(op)) |mi| {
                    if (mi.is_write) m_has_store[m] = true;
                } else if (op.h == .bl or op.h == .blr or op.h == .br) {
                    m_has_store[m] = true;
                } else if (jit.family(op.h) == .none and gen_ops.decode(op.aux()) == null and crc.decode(op.aux()) == null) {
                    m_has_store[m] = true;
                }
            }
            switch (op.h) {
                .bcond_x, .cbz_x, .tbz_x, .b, .bl, .goto => {
                    if (rg.memberAt(op.imm)) |t| {
                        const tb = @as(u32, 1) << @intCast(t);
                        all_in_deg |= tb;
                        if (in_cl) succ[m] |= tb & cluster_mask else if ((cluster_mask & tb) != 0) other_cl_in = true;
                    }
                },
                .bcond, .cbz, .tbz => {
                    for ([_]u64{ op.imm, blk.endPc() }) |pt| {
                        if (rg.memberAt(pt)) |t| {
                            const tb = @as(u32, 1) << @intCast(t);
                            all_in_deg |= tb;
                            if (in_cl) succ[m] |= tb & cluster_mask else if ((cluster_mask & tb) != 0) other_cl_in = true;
                        }
                    }
                },
                .br => {
                    // RET X30 only dispatches to call return sites (branch.memberTail);
                    // custom-register RET Xn (n != 30) dispatches to all members like BR.
                    if (jit.branch.isRetX30(op)) {
                        for (0..n_m) |t| {
                            const tb = @as(u32, 1) << @intCast(t);
                            if (jit.branch.isCallReturnSite(rg.block(t))) {
                                all_in_deg |= tb;
                                if (in_cl and (cluster_mask & tb) != 0) succ[m] |= tb else if (!in_cl and (cluster_mask & tb) != 0) other_cl_in = true;
                            }
                        }
                    } else {
                        all_in_deg |= if (n_m == 32) std.math.maxInt(u32) else (@as(u32, 1) << @intCast(n_m)) - 1;
                        if (in_cl) succ[m] |= cluster_mask else other_cl_in = true;
                    }
                },
                .blr => {
                    all_in_deg |= if (n_m == 32) std.math.maxInt(u32) else (@as(u32, 1) << @intCast(n_m)) - 1;
                    if (in_cl) succ[m] |= cluster_mask else other_cl_in = true;
                },
                else => {},
            }
        }
    }
    e.x.mem.rg_in_deg = all_in_deg;
    for (0..n_m) |i| st.reach[i] = succ[i];
    for (0..n_m) |k| {
        const kb = @as(u32, 1) << @intCast(k);
        for (0..n_m) |i| {
            if (st.reach[i] & kb != 0) st.reach[i] |= st.reach[k];
        }
    }
    var in_loop_mask: u32 = 0;
    var has_in_edge: u32 = 0;
    for (0..n_m) |m| {
        const mb = @as(u32, 1) << @intCast(m);
        if ((cluster_mask & mb) == 0) continue;
        has_in_edge |= st.reach[m];
        if ((st.reach[m] & mb) != 0) {
            in_loop_mask |= mb;
        }
    }
    e.x.mem.rg_in_loop = in_loop_mask;
    st.in_loop_mask = in_loop_mask;
    st.has_in_edge = has_in_edge;
    if (e.x.mem.spec_hwperm) {
        var safe_mask: u32 = cluster_mask & ~all_in_deg;
        if (!other_cl_in) {
            var tainted: u32 = 0;
            for (0..n_m) |m| {
                const mb = @as(u32, 1) << @intCast(m);
                if ((cluster_mask & mb) != 0 and m_has_store[m]) {
                    tainted |= st.reach[m];
                }
            }
            safe_mask |= cluster_mask & ~in_loop_mask & ~tainted;
        }
        e.x.mem.rg_spec_safe = safe_mask;
    }
    if (!e.hw_mmu and in_loop_mask == 0) st.done = true;
}

const RegionOpCtx = struct {
    st: *BeginRegionState,
    op: Op,
    mi: MemDesc,
    k: usize,
    m: usize,
    mb: u32,
    in_loop: bool,
    weight: u16,
    is_sp_prol: bool,
    is_sp_epil: bool,
    sp_w: SpWriteInfo,
    n_cand: *usize,
};

fn beginRegionRecordConst(raw: *anyopaque) void {
    const r: *RegionOpCtx = @ptrCast(@alignCast(raw));
    const st = r.st;
    const e = st.e;
    const mi = r.mi;
    const syms = &e.x.mem.tmp.region.syms;
    const cands = &e.x.mem.tmp.region.cands;
    const addr: u64 = if (mi.base == ops.zr) @bitCast(mi.off) else syms[mi.base].val +% @as(u64, @bitCast(mi.off));
    const is_pic = if (mi.base == ops.zr) e.pic_pc else syms[mi.base].is_pic;
    if (!is_pic and e.x.mem.spec_hwperm and !mi.is_write and constPageUniformRo(st.cpu, addr, mi.size)) return;
    if ((addr & 0xfff) + mi.size > 4096) return;
    const pg = addr >> 12;
    const n_cand = r.n_cand.*;
    for (0..n_cand) |ci| {
        const c = &cands[ci];
        if (c.is_const and c.is_pic == is_pic and c.const_page == pg and (c.is_write == mi.is_write or e.hw_mmu)) {
            if (mi.is_write) c.is_write = true;
            if (r.in_loop) {
                c.has_loop = true;
                if (mi.is_write) c.loop_is_write = true;
            }
            c.member_mask |= r.mb;
            c.hits +|= r.weight;
            return;
        }
    }
    if (n_cand < cands.len) {
        cands[n_cand] = .{
            .valid = true,
            .is_const = true,
            .is_pic = is_pic,
            .is_write = mi.is_write,
            .has_loop = r.in_loop,
            .loop_is_write = r.in_loop and mi.is_write,
            .const_page = pg,
            .member_mask = r.mb,
            .hits = r.weight,
        };
        r.n_cand.* = n_cand + 1;
    }
}

fn beginRegionRecordReg(raw: *anyopaque) void {
    const r: *RegionOpCtx = @ptrCast(@alignCast(raw));
    const st = r.st;
    const e = st.e;
    const mi = r.mi;
    const syms = &e.x.mem.tmp.region.syms;
    const cands = &e.x.mem.tmp.region.cands;
    const sv = syms[mi.base];
    var reg_opt: ?u8 = null;
    var eff: i64 = 0;
    if (r.is_sp_prol and r.k > r.sp_w.last_w and sv.kind == .reg_off and syms[31].kind == .reg_off and sv.root == syms[31].root and inSymRange(mi.off)) {
        const rel = sv.off - syms[31].off;
        if (inSymRange(rel) and inSymRange(rel + mi.off)) {
            reg_opt = 31;
            eff = rel + mi.off;
        }
    } else if (r.is_sp_epil and (r.k < r.sp_w.first_w or (r.k == r.sp_w.first_w and r.sp_w.first_post_wb)) and sv.kind == .reg_off and sv.root == 31 and inSymRange(mi.off)) {
        if (inSymRange(sv.off + mi.off)) {
            reg_opt = 31;
            eff = sv.off + mi.off;
        }
    } else if (sv.kind == .reg_off and sv.root < 32 and (st.m_write[r.m] & (@as(u32, 1) << @intCast(sv.root))) == 0 and inSymRange(mi.off)) {
        if (inSymRange(sv.off + mi.off)) {
            reg_opt = @intCast(sv.root);
            eff = sv.off + mi.off;
        }
    }
    const reg = reg_opt orelse return;
    const end_off = eff + @as(i64, mi.size) - 1;
    const hoist_lim: i64 = if (!e.hw_mmu)
        max_span_hoist
    else if (reg == 31)
        hw_max_span_sp
    else if (e.x.mem.spec_hwperm)
        hw_max_span_spec
    else if (e.hw_mmu_exact)
        hw_max_span_exact
    else
        hw_max_span_hoist;
    const rw_merge = e.hw_mmu and (reg == 31 or e.hw_mmu_exact);
    const n_cand = r.n_cand.*;
    for (0..n_cand) |ci| {
        const c = &cands[ci];
        if (!c.is_const and c.reg == reg and (c.is_write == mi.is_write or rw_merge)) {
            const lo = @min(c.min_off, eff);
            const hi = @max(c.max_off, end_off);
            if (hi - lo <= hoist_lim) {
                c.min_off = lo;
                c.max_off = hi;
                if (mi.is_write) c.is_write = true;
                if (r.in_loop) {
                    if (!c.has_loop) {
                        c.has_loop = true;
                        c.loop_min_off = eff;
                        c.loop_max_off = end_off;
                        c.loop_is_write = mi.is_write;
                    } else {
                        c.loop_min_off = @min(c.loop_min_off, eff);
                        c.loop_max_off = @max(c.loop_max_off, end_off);
                        if (mi.is_write) c.loop_is_write = true;
                    }
                }
                c.member_mask |= r.mb;
                c.hits +|= r.weight;
                return;
            }
        }
    }
    if (n_cand < cands.len) {
        cands[n_cand] = .{
            .valid = true,
            .is_write = mi.is_write,
            .has_loop = r.in_loop,
            .loop_is_write = r.in_loop and mi.is_write,
            .reg = reg,
            .min_off = eff,
            .max_off = end_off,
            .loop_min_off = eff,
            .loop_max_off = end_off,
            .member_mask = r.mb,
            .hits = r.weight,
        };
        r.n_cand.* = n_cand + 1;
    }
}

const region_rec_table = [_]jit.PhaseFn{
    &beginRegionRecordConst,
    &beginRegionRecordReg,
};

fn beginRegionScanPhase(raw: *anyopaque) void {
    const st: *BeginRegionState = @ptrCast(@alignCast(raw));
    if (st.done) return;
    const e = st.e;
    const cpu = st.cpu;
    const rg = st.rg;
    const n_m = st.n_m;
    const cluster_mask = st.cluster_mask;
    const in_loop_mask = st.in_loop_mask;
    const has_in_edge = st.has_in_edge;

    var n_cand: usize = 0;
    var sp_prol_mask: u32 = 0;
    var sp_epil_mask: u32 = 0;

    for (0..n_m) |m| {
        const mb = @as(u32, 1) << @intCast(m);
        if ((cluster_mask & mb) == 0 or narrow(e, m) or st.m_generic[m]) continue;
        const in_loop = (in_loop_mask & mb) != 0;
        if (!e.hw_mmu and !in_loop) continue;
        const blk = rg.block(m);
        const all = jit.ops(cpu, blk);
        var u: usize = 0;
        while (u < all.len and jit.supported(all[u])) u += 1;
        const lim = @min(u, max_plan_ops);
        const weight: u16 = if (in_loop) 8 else 1;

        const sp_dirty = (st.m_write[m] & (@as(u32, 1) << 31)) != 0;
        const in_deg_zero = (has_in_edge & mb) == 0;
        const out_deg_zero = (st.reach[m] & cluster_mask) == 0;
        const sp_w: SpWriteInfo = if (e.hw_mmu and sp_dirty) scanSpWrites(all[0..lim]) else .{};
        const is_sp_prol = e.hw_mmu and sp_dirty and in_deg_zero and !out_deg_zero and sp_w.last_w != 0xff and @as(usize, sp_w.last_w) + 1 < lim;
        const is_sp_epil = e.hw_mmu and sp_dirty and out_deg_zero and !in_deg_zero and sp_w.first_w != 0xff and (sp_w.first_w > 0 or sp_w.first_post_wb);
        if (is_sp_prol) sp_prol_mask |= mb;
        if (is_sp_epil) sp_epil_mask |= mb;

        const syms = &e.x.mem.tmp.region.syms;
        resetSyms(syms, 0);
        var next_id: u16 = 32;
        var pc = blk.pc;
        var diam_end: usize = 0;
        for (all[0..lim], 0..) |op, k| {
            defer pc = ops.nextPc(op, pc);
            if (k < diam_end) continue;
            if (lower.matchDiamond(all[0..lim], k, pc)) |d| {
                invalidateSymMask(syms, d.mod_mask, &next_id);
                diam_end = d.join_k;
                continue;
            }
            if (memDesc(op)) |mi| {
                if (!mi.is_reg) {
                    const is_c = mi.base == ops.zr or (mi.base < 32 and syms[mi.base].kind == .constant);
                    const is_r = !is_c and mi.base < 32 and (e.hw_mmu or !e.table or !isVLoad(op.h));
                    if (is_c or is_r) {
                        var rctx: RegionOpCtx = .{
                            .st = st,
                            .op = op,
                            .mi = mi,
                            .k = k,
                            .m = m,
                            .mb = mb,
                            .in_loop = in_loop,
                            .weight = weight,
                            .is_sp_prol = is_sp_prol,
                            .is_sp_epil = is_sp_epil,
                            .sp_w = sp_w,
                            .n_cand = &n_cand,
                        };
                        region_rec_table[@intFromBool(!is_c)](&rctx);
                    }
                }
            }
            stepSym(syms, op, &next_id, e.pic_pc);
        }
    }
    st.n_cand = n_cand;
    st.sp_prol_mask = sp_prol_mask;
    st.sp_epil_mask = sp_epil_mask;
}

fn beginRegionPickPhase(raw: *anyopaque) void {
    const st: *BeginRegionState = @ptrCast(@alignCast(raw));
    if (st.done) return;
    const e = st.e;
    const cpu = st.cpu;
    const rg = st.rg;
    const n_m = st.n_m;
    const n_cand = st.n_cand;
    const cands = &e.x.mem.tmp.region.cands;

    for (0..n_cand) |ci| {
        const c = &cands[ci];
        if (!c.valid) continue;
        var mask = c.member_mask;
        if (mask == 0 or !hasReachableReuse(mask, &st.reach, n_m)) {
            c.valid = false;
            continue;
        }
        if (!candSubgraphSafe(c.*, mask, st.sp_prol_mask, st.sp_epil_mask, &st.reach, st.cluster_mask, n_m, &st.m_write, &st.m_generic)) {
            const loop_sub = mask & st.in_loop_mask;
            if (c.has_loop and loop_sub != 0 and loop_sub != mask and hasReachableReuse(loop_sub, &st.reach, n_m) and
                candSubgraphSafe(c.*, loop_sub, st.sp_prol_mask, st.sp_epil_mask, &st.reach, st.cluster_mask, n_m, &st.m_write, &st.m_generic))
            {
                mask = loop_sub;
                c.member_mask = mask;
                if (!c.is_const) {
                    c.min_off = c.loop_min_off;
                    c.max_off = c.loop_max_off;
                }
                c.is_write = c.loop_is_write;
            } else {
                c.valid = false;
                continue;
            }
        }
        if ((mask & st.in_loop_mask) == 0 and @popCount(mask) < 2) {
            c.valid = false;
            continue;
        }
        if (@popCount(mask) == 1) {
            const m_only: usize = @ctz(mask);
            const blk = rg.block(m_only);
            const all = jit.ops(cpu, blk);
            var u: usize = 0;
            while (u < all.len and jit.supported(all[u])) u += 1;
            if (u == all.len and all.len > 0 and jit.selfLoop(all[all.len - 1], blk)) {
                c.valid = false;
                continue;
            }
        }
    }

    var score: [24]u16 = @splat(0);
    for (0..n_cand) |ci| {
        score[ci] = cands[ci].hits;
        if (cands[ci].valid and cands[ci].is_write) {
            for (0..n_cand) |rj| {
                if (rj != ci and cands[rj].valid and candSubsumedBy(cands[rj], cands[ci])) {
                    score[ci] +|= cands[rj].hits;
                }
            }
        }
    }

    var picked: usize = 0;
    var picked_sp = false;
    while (picked < n_hoist_slots) {
        var best: ?usize = null;
        for (0..n_cand) |ci| {
            if (!cands[ci].valid) continue;
            if (best == null or score[ci] > score[best.?]) best = ci;
        }
        const bi = best orelse break;
        const c = cands[bi];
        cands[bi].valid = false;
        if (c.is_write) {
            for (0..n_cand) |rj| {
                if (cands[rj].valid and candSubsumedBy(cands[rj], c)) {
                    cands[rj].valid = false;
                }
            }
        }
        if (!c.is_const and c.reg == 31) picked_sp = true;
        e.x.mem.rg_hoist[picked] = if (c.is_const) .{
            .is_const = true,
            .is_pic = c.is_pic,
            .is_write = c.is_write,
            .reg = 0,
            .span = 0,
            .member_mask = c.member_mask,
            .min_off = @bitCast(c.const_page << 12),
        } else .{
            .is_const = false,
            .is_write = c.is_write,
            .reg = c.reg,
            .span = @intCast(c.max_off - c.min_off),
            .member_mask = c.member_mask,
            .min_off = c.min_off,
        };
        picked += 1;
    }
    e.x.mem.n_rg_hoist = @intCast(picked);
    if (picked_sp) {
        e.x.mem.rg_sp_prol = st.sp_prol_mask;
        e.x.mem.rg_sp_epil = st.sp_epil_mask;
    }
}

pub fn beginRegion(e: *Emit, cpu: *kwemu.Cpu, rg: *const jc.Region, region_use: Use) void {
    _ = region_use;
    e.x.mem.n_rg_hoist = 0;
    e.x.mem.rg_in_loop = 0;
    e.x.mem.rg_sp_prol = 0;
    e.x.mem.rg_sp_epil = 0;
    e.x.mem.rg_fp_is_sp = 0;
    e.x.mem.rg_spec_safe = 0;
    const n_m = rg.n;
    if (n_m < 2 or n_m > jc.max_members) return;

    var cluster_mask: u32 = 0;
    if (e.v2) {
        for (0..n_m) |m| {
            if (rg.cl[m] == rg.cur_cl) cluster_mask |= @as(u32, 1) << @intCast(m);
        }
        if (@popCount(cluster_mask) < 2) return;
    } else {
        cluster_mask = if (n_m == 32) std.math.maxInt(u32) else (@as(u32, 1) << @intCast(n_m)) - 1;
    }

    var st: BeginRegionState = .{
        .e = e,
        .cpu = cpu,
        .rg = rg,
        .n_m = n_m,
        .cluster_mask = cluster_mask,
    };
    const phases = [_]jit.PhaseFn{
        &beginRegionCfgPhase,
        &beginRegionScanPhase,
        &beginRegionPickPhase,
    };
    jit.runPhases(&phases, &st);
}

const LoopPreCtx = struct {
    e: *Emit,
    b: *const kwemu.Block,
    o: []const Op,
};

fn loopPreInvHoistPhase(raw: *anyopaque) void {
    const ctx: *LoopPreCtx = @ptrCast(@alignCast(raw));
    invHoist(ctx.e, ctx.b, ctx.o);
}

fn loopPreIvPlanPhase(raw: *anyopaque) void {
    const ctx: *LoopPreCtx = @ptrCast(@alignCast(raw));
    if (ctx.e.simd) ivPlan(ctx.e, ctx.b, ctx.o);
}

/// Self-loop preheader TLB hoisting: called right BEFORE `e.open(W.loop, W.void_t)`
/// for standalone self-loops and region guest self-loops. Hoists loop-invariant
/// base TLB checks into the preheader (`l_hoist` locals) so the loop body has
/// ZERO TLB checks for those accesses.
pub fn loopPreheader(e: *Emit, b: *const kwemu.Block, o: []const Op) void {
    e.x.mem.n_iv = 0;
    var ctx: LoopPreCtx = .{ .e = e, .b = b, .o = o };
    const phases = [_]jit.PhaseFn{ &loopPreInvHoistPhase, &loopPreIvPlanPhase };
    jit.runPhases(&phases, &ctx);
}

const InvHoistCtx = struct {
    e: *Emit,
    b: *const kwemu.Block,
    o: []const Op,
    n: usize,
    base_slot: usize,
    n_cand: usize = 0,
};

fn invHoistScanPhase(raw: *anyopaque) void {
    const ctx: *InvHoistCtx = @ptrCast(@alignCast(raw));
    const e = ctx.e;
    const b = ctx.b;
    const o = ctx.o;
    const n = ctx.n;

    var written: u32 = 0;
    for (o[0..n]) |op| {
        if (isGenericCall(e, op)) return;
        written |= jit.usage(op).write;
    }

    e.x.mem.tmp.loop = .{ .pre = undefined };
    const t = &e.x.mem.tmp.loop.pre;
    const syms = &t.syms;
    resetSyms(syms, 0);
    var next_id: u16 = 32;
    var seg: u8 = 0;

    const cands = &t.cands;
    cands.* = @splat(.{});
    var n_cand: usize = 0;
    const op_cand = &t.op_cand;
    op_cand.* = @splat(0xff);
    const op_off = &t.op_off;
    op_off.* = @splat(0);
    const op_const_off = &t.op_const_off;
    op_const_off.* = @splat(0);

    var pc = b.pc;
    var diam_end: usize = 0;
    for (o[0..n], 0..) |op, k| {
        defer pc = ops.nextPc(op, pc);
        if (k < diam_end) continue;
        if (lower.matchDiamond(o[0..n], k, pc)) |d| {
            invalidateSymMask(syms, d.mod_mask, &next_id);
            diam_end = d.join_k;
            seg +|= 1;
            continue;
        }
        const already_rg = e.x.mem.plan[k].mode == .rg_hoist_head or e.x.mem.plan[k].mode == .rg_hoist_use;
        if (!already_rg) if (memDesc(op)) |mi| {
            if (!mi.is_reg) {
                if (seg <= 1 and (mi.base == ops.zr or (mi.base < 32 and syms[mi.base].kind == .constant))) {
                    const addr: u64 = if (mi.base == ops.zr) @bitCast(mi.off) else syms[mi.base].val +% @as(u64, @bitCast(mi.off));
                    const is_pic = if (mi.base == ops.zr) e.pic_pc else syms[mi.base].is_pic;
                    if (!is_pic and e.x.mem.spec_hwperm and !mi.is_write and constPageUniformRo(e.cpu(), addr, mi.size)) {
                        // Directly elided in `planMember`.
                    } else if ((addr & 0xfff) + mi.size <= 4096) {
                        const pg = addr >> 12;
                        var matched: ?usize = null;
                        for (0..n_cand) |ci| {
                            const c = &cands[ci];
                            const rw_ok = c.is_write == mi.is_write or (c.is_write and !mi.is_write) or (!c.is_write and mi.is_write and seg == 0);
                            if (c.is_const and c.is_pic == is_pic and c.const_page == pg and rw_ok) {
                                if (mi.is_write) c.is_write = true;
                                if (seg == 0) c.from_seg0 = true;
                                c.count += 1;
                                matched = ci;
                                break;
                            }
                        }
                        if (matched) |ci| {
                            op_cand[k] = @intCast(ci);
                            op_const_off[k] = @intCast(addr & 0xfff);
                        } else if (n_cand < cands.len) {
                            const ci = n_cand;
                            n_cand += 1;
                            cands[ci] = .{ .valid = true, .is_const = true, .is_pic = is_pic, .is_write = mi.is_write, .from_seg0 = seg == 0, .const_page = pg, .count = 1 };
                            op_cand[k] = @intCast(ci);
                            op_const_off[k] = @intCast(addr & 0xfff);
                        }
                    }
                } else if (mi.base < 32) {
                    const sv = syms[mi.base];
                    if (sv.kind == .reg_off and sv.root < 32 and (written & (@as(u32, 1) << @intCast(sv.root))) == 0 and inSymRange(mi.off) and (e.hw_mmu or !e.table or !isVLoad(op.h))) {
                        const eff = sv.off + mi.off;
                        if (inSymRange(eff)) {
                            const end_off = eff + @as(i64, mi.size) - 1;
                            const reg: u8 = @intCast(sv.root);
                            const hoist_lim: i64 = if (!e.hw_mmu)
                                max_span_hoist
                            else if (reg == 31)
                                hw_max_span_sp
                            else if (e.hw_mmu_exact)
                                hw_max_span_exact
                            else
                                hw_max_span_hoist;
                            var matched: ?usize = null;
                            for (0..n_cand) |ci| {
                                const c = &cands[ci];
                                if (!c.is_const and c.reg == reg) {
                                    if (seg > 1 and reg != 31 and !c.from_seg0) continue;
                                    const rw_ok = c.is_write == mi.is_write or (c.is_write and !mi.is_write) or (!c.is_write and mi.is_write and (seg == 0 or (e.hw_mmu and (reg == 31 or c.from_seg0))));
                                    if (!rw_ok) continue;
                                    const lo = @min(c.min_off, eff);
                                    const hi = @max(c.max_off, end_off);
                                    if (hi - lo <= hoist_lim) {
                                        c.min_off = lo;
                                        c.max_off = hi;
                                        if (mi.is_write) c.is_write = true;
                                        if (seg == 0) c.from_seg0 = true;
                                        c.count += 1;
                                        matched = ci;
                                        break;
                                    }
                                }
                            }
                            if (matched) |ci| {
                                op_cand[k] = @intCast(ci);
                                op_off[k] = eff;
                            } else if ((seg <= 1 or (e.hw_mmu and reg == 31)) and n_cand < cands.len) {
                                const ci = n_cand;
                                n_cand += 1;
                                cands[ci] = .{ .valid = true, .is_const = false, .is_write = mi.is_write, .from_seg0 = seg == 0, .reg = reg, .min_off = eff, .max_off = end_off, .count = 1 };
                                op_cand[k] = @intCast(ci);
                                op_off[k] = eff;
                            }
                        }
                    }
                }
            }
        };
        stepSym(syms, op, &next_id, e.pic_pc);
        if (op.h == .bcond_x or op.h == .cbz_x or op.h == .tbz_x) seg +|= 1;
    }
    ctx.n_cand = n_cand;
}

fn invHoistEmitPhase(raw: *anyopaque) void {
    const ctx: *InvHoistCtx = @ptrCast(@alignCast(raw));
    const n_cand = ctx.n_cand;
    if (n_cand == 0) return;
    const e = ctx.e;
    const b = ctx.b;
    const o = ctx.o;
    const n = ctx.n;
    const t = &e.x.mem.tmp.loop.pre;
    const cands = &t.cands;
    const op_cand = &t.op_cand;
    const op_off = &t.op_off;
    const op_const_off = &t.op_const_off;

    var slot = ctx.base_slot;
    var hoisted_mask: u64 = 0;
    for (0..n_cand) |_| {
        var best: ?usize = null;
        for (0..n_cand) |ci| {
            if (!cands[ci].valid) continue;
            if (best == null or cands[ci].count > cands[best.?].count) best = ci;
        }
        const ci = best orelse break;
        const c = &cands[ci];
        c.valid = false;
        const use_slot = slot < n_hoist_slots;
        if (!use_slot and !e.hw_mmu) break;
        if (e.hw_mmu) {
            if (c.is_const) {
                if (c.is_pic)
                    e.hwPermCheckPic(0, b.pc, c.is_write, c.const_page << 12, 1)
                else
                    e.hwPermCheckConst(0, b.pc, c.is_write, c.const_page << 12, 1);
            } else {
                vaImm(e, c.reg, @bitCast(c.min_off));
                const span: u64 = @intCast(c.max_off - c.min_off);
                e.hwPermCheckSpan(0, b.pc, c.is_write, span + 1);
            }
        } else if (c.is_const) {
            if (c.is_pic)
                e.tlbCheckPic(0, b.pc, if (c.is_write) jc.tlb_w_off else jc.tlb_r_off, c.const_page << 12, 1)
            else
                e.tlbCheckConst(0, b.pc, if (c.is_write) jc.tlb_w_off else jc.tlb_r_off, c.const_page << 12, 1);
        } else {
            vaImm(e, c.reg, @bitCast(c.min_off));
            const span: u64 = @intCast(c.max_off - c.min_off);
            e.tlbCheckSpan(0, b.pc, if (c.is_write) jc.tlb_w_off else jc.tlb_r_off, span + 1);
        }
        if (use_slot) {
            c.slot = @intCast(slot);
            if (!e.hasPtrs() and e.mem32) e.op(W.i64_ext_u);
            e.set(lHoist(e, @intCast(slot)));
            slot += 1;
        } else {
            c.slot = no_cache_slot;
            e.op(W.drop);
        }
    }

    for (0..n) |k| {
        const ci = op_cand[k];
        if (ci != 0xff and cands[ci].slot != 0xff) {
            hoisted_mask |= @as(u64, 1) << @intCast(k);
        }
    }
    if (hoisted_mask == 0) return;

    planMember(e, o, hoisted_mask);

    for (0..n) |k| {
        const ci = op_cand[k];
        if (ci != 0xff and cands[ci].slot != 0xff) {
            const c = cands[ci];
            const delta: u16 = if (c.slot == no_cache_slot) 0 else if (c.is_const) op_const_off[k] else @intCast(op_off[k] - c.min_off);
            e.x.mem.plan[k] = .{
                .mode = .hoist_use,
                .slot = @intCast(c.slot),
                .delta = delta,
            };
        }
    }
}

fn invHoist(e: *Emit, b: *const kwemu.Block, o: []const Op) void {
    const n = @min(o.len, max_plan_ops);
    if (n == 0 or narrow(e, if (e.rg) |rg| rg.cur else 0)) return;
    const base_slot: usize = e.x.mem.n_rg_hoist;
    if (!e.hw_mmu and base_slot >= n_hoist_slots) return;
    var ctx: InvHoistCtx = .{ .e = e, .b = b, .o = o, .n = n, .base_slot = base_slot };
    const phases = [_]jit.PhaseFn{ &invHoistScanPhase, &invHoistEmitPhase };
    jit.runPhases(&phases, &ctx);
}

// ---- self-loop page windows --------------------------------------------------

fn affReg(r: u8) Aff {
    return .{ .known = true, .n = 1, .reg = .{ r, 0, 0 } };
}
fn affConst(v: u64) Aff {
    return .{ .known = true, .c = v };
}
fn affOf(vals: *const [32]Aff, slot: u8) Aff {
    if (slot == ops.zr) return affConst(0);
    if (slot < 32) return vals[slot];
    return .{};
}
fn affAdd(a: Aff, b: Aff) Aff {
    if (!a.known or !b.known or a.n + b.n > max_terms) return .{};
    var r = a;
    for (0..b.n) |i| {
        r.reg[r.n] = b.reg[i];
        r.sh[r.n] = b.sh[i];
        r.n += 1;
    }
    r.c = a.c +% b.c;
    return r;
}
fn affShl(a: Aff, s: u8) Aff {
    if (!a.known or s >= 64) return .{};
    var r = a;
    for (0..r.n) |i| {
        if (@as(u16, r.sh[i]) + s >= 64) return .{};
        r.sh[i] += s;
    }
    r.c = a.c << @intCast(s);
    return r;
}

/// One op of the loop body on the affine register values (head-relative).
fn ivStep(vals: *[32]Aff, o: Op, pic_pc: bool) void {
    const all_ones = std.math.maxInt(u64);
    var result: ?Aff = null;
    switch (o.h) {
        .nop, .b_f => return,
        .movi => result = if (pic_pc and o.d != 0) Aff{} else affConst(o.imm),
        .mov => result = if (o.imm == all_ones) affOf(vals, o.b) else Aff{},
        .add_i => result = if (o.d == 0) affAdd(affOf(vals, o.b), affConst(o.imm)) else Aff{},
        .adds_i => result = if (o.d == 0 and o.f != 0) affAdd(affOf(vals, o.b), affConst(o.imm +% @as(u64, o.e & 1))) else Aff{},
        .add_rr => result = if (o.g == 0) affAdd(affOf(vals, o.b), affOf(vals, o.c)) else Aff{},
        .addsub_r => result = if (o.g == 0 and o.e & 63 == 0 and o.imm == all_ones) affAdd(affOf(vals, o.b), affShl(affOf(vals, o.c), o.d & 63)) else Aff{},
        else => {},
    }
    if (result) |r| {
        if (o.a < 32) vals[o.a] = r;
        return;
    }
    var wm = jit.usage(o).write;
    if (jit.family(o.h) == .mem) {
        if (memDesc(o)) |mi| {
            if (mi.is_wb and mi.base < 32) {
                const loaded_into_base = !mi.is_write and ((o.a == mi.base) or (mi.is_pair and o.c == mi.base));
                if (!loaded_into_base) {
                    vals[mi.base] = affAdd(vals[mi.base], affConst(@bitCast(mi.wb_delta)));
                    wm &= ~(@as(u32, 1) << @intCast(mi.base));
                }
            }
        }
    }
    for (0..32) |r| {
        if (wm & (@as(u32, 1) << @intCast(r)) != 0) vals[r] = .{};
    }
}

/// The address of mem op o as an affine value, before o runs.
fn ivAddr(vals: *const [32]Aff, o: Op, mi: MemDesc) Aff {
    if (!mi.is_reg) return affAdd(affOf(vals, mi.base), affConst(@bitCast(mi.off)));
    const s1: u8, const s2: u8 = if (o.h == .ldr_v) .{ o.f, o.g } else .{ o.e, o.f };
    if (s2 & 63 != 0 or o.imm != std.math.maxInt(u64)) return .{};
    return affAdd(affOf(vals, mi.base), affShl(affOf(vals, o.c), s1 & 63));
}

/// Terms in a fixed order, so that equal sums compare equal.
fn affSort(a: *Aff) void {
    var i: usize = 1;
    while (i < a.n) : (i += 1) {
        var j = i;
        while (j > 0 and (@as(u16, a.reg[j]) << 8 | a.sh[j]) < (@as(u16, a.reg[j - 1]) << 8 | a.sh[j - 1])) : (j -= 1) {
            std.mem.swap(u8, &a.reg[j], &a.reg[j - 1]);
            std.mem.swap(u8, &a.sh[j], &a.sh[j - 1]);
        }
    }
}

/// Finds the self-loop's accesses whose address moves by a constant stride
/// per pass and groups them (at most `max_iv` groups); their ops take
/// `.iv_use`. Only accesses before the first side exit: a probe then asks
/// only for a page that the pass's own access touches (unless an op before
/// it faults). Runs after `invHoist`, whose `.hoist_use` ops it leaves
/// alone.
fn ivPlan(e: *Emit, b: *const kwemu.Block, o: []const Op) void {
    const n = @min(o.len, max_plan_ops);
    if (n == 0) return;
    for (o[0..n]) |op| if (isGenericCall(e, op)) return;
    // A loop that keeps handing its windows back keeps its per-access checks.
    const jst = &e.cpu().priv.jit;
    if (jc.ivFields(jst, b.pc) & jc.iv_no != 0) return;
    const trips = ivTrips(e, b);
    e.x.mem.tmp.loop = .{ .iv = undefined };
    const t = &e.x.mem.tmp.loop.iv;
    const vals = &t.vals;
    for (0..32) |r| vals[r] = affReg(@intCast(r));
    var written: u32 = 0;
    for (o[0..n]) |op| written |= jit.usage(op).write;
    // Pass 1: each register's change per pass.
    // Registers conditionally modified inside an if-converted short diamond do NOT
    // have a constant stride per pass — invalidate them instead of stepping `ivStep`.
    var pc1 = b.pc;
    var diam_end1: usize = 0;
    for (o[0..n], 0..) |op, k| {
        defer pc1 = ops.nextPc(op, pc1);
        if (k < diam_end1) continue;
        if (lower.matchDiamond(o[0..n], k, pc1)) |d| {
            var dm = d.mod_mask;
            while (dm != 0) : (dm &= dm - 1) {
                vals[@ctz(dm)] = .{};
            }
            diam_end1 = d.join_k;
            continue;
        }
        ivStep(vals, op, e.pic_pc);
    }
    var delta: [32]i64 = @splat(0);
    var delta_known: u32 = 0;
    for (0..32) |r| {
        const v = vals[r];
        const bit = @as(u32, 1) << @intCast(r);
        if (written & bit == 0) {
            delta_known |= bit;
        } else if (v.known and v.n == 1 and v.reg[0] == r and v.sh[0] == 0) {
            delta[r] = @bitCast(v.c);
            delta_known |= bit;
        }
    }
    // Pass 2: the sites and their groups.
    for (0..32) |r| vals[r] = affReg(@intCast(r));
    const groups = &e.x.mem.iv;
    var ng: usize = 0;
    t.site_group = @splat(0xff);
    for (o[0..n], 0..) |op, k| {
        if (ops.isSide(op.h)) break;
        defer ivStep(vals, op, e.pic_pc);
        if (jit.family(op.h) != .mem) continue;
        switch (e.x.mem.plan[k].mode) {
            .hoist_use, .rg_hoist_head, .rg_hoist_use => continue,
            else => {},
        }
        const mi = memDesc(op) orelse continue;
        var a = ivAddr(vals, op, mi);
        if (!a.known or a.n == 0) continue;
        var stride: i64 = 0;
        var ok = true;
        for (0..a.n) |i| {
            if (delta_known & (@as(u32, 1) << @intCast(a.reg[i])) == 0) {
                ok = false;
                break;
            }
            stride +%= delta[a.reg[i]] << @intCast(a.sh[i]);
        }
        if (!ok or stride > 2048 or stride < -2048) continue;
        affSort(&a);
        var gi: ?usize = null;
        for (groups[0..ng], 0..) |*g, i| {
            if (g.is_write != mi.is_write or g.n != a.n) continue;
            if (!std.mem.eql(u8, g.reg[0..g.n], a.reg[0..a.n]) or !std.mem.eql(u8, g.sh[0..g.n], a.sh[0..a.n])) continue;
            if (a.c != g.c) continue;
            g.span = @max(g.span, mi.size);
            g.vload = g.vload or isVLoad(op.h);
            gi = i;
            break;
        }
        if (gi == null) {
            if (ng == max_iv) continue;
            groups[ng] = .{ .is_write = mi.is_write, .vload = isVLoad(op.h), .n = a.n, .reg = a.reg, .sh = a.sh, .c = a.c, .span = mi.size, .stride = stride };
            gi = ng;
            ng += 1;
        }
        t.site_group[k] = @intCast(gi.?);
    }
    if (ng == 0) return;
    // A loop counted below `iv_trip_min` passes per entry keeps its
    // per-access checks unless they kept handing back (jc.ivHandBack).
    const f = jc.ivFields(jst, b.pc);
    if (f & jc.iv_force == 0) if (trips) |tr| if (tr < jc.iv_trip_min) {
        if (e.rg == null) for (0..n) |k| {
            if (t.site_group[k] != 0xff) e.x.mem.iv_sites |= @as(u64, 1) << @intCast(k);
        };
        return;
    };
    e.x.mem.n_iv = @intCast(ng);
    // Re-plan the member without the group's ops, keeping invHoist's.
    var keep: [max_plan_ops]Plan = undefined;
    var skip: u64 = 0;
    for (0..n) |k| {
        keep[k] = e.x.mem.plan[k];
        if (keep[k].mode == .hoist_use or t.site_group[k] != 0xff) skip |= @as(u64, 1) << @intCast(k);
    }
    planMember(e, o, skip);
    for (0..n) |k| {
        if (keep[k].mode == .hoist_use) e.x.mem.plan[k] = keep[k];
        if (t.site_group[k] != 0xff) e.x.mem.plan[k] = .{ .mode = .iv_use, .slot = @intCast(t.site_group[k]) };
    }
    // The first pass probes.
    e.k64(0);
    e.set(l_iv_cnt);
}

/// A self-loop's passes per entry: while its block counts
/// towards the compile threshold, `hits` counts its interpreted entries and
/// passes (jc.ivCount); the first compile remembers the quotient
/// in State.iv_trips for later ones (a guest copy, a grown region), when
/// `hits` counts something else. Null: not known.
fn ivTrips(e: *Emit, b: *const kwemu.Block) ?u64 {
    const st = &e.cpu().priv.jit;
    const f = jc.ivFields(st, b.pc);
    const s = b.jx.st;
    const entries = b.jx.hits & 1023;
    if (s != jc.never and s < jc.compiled and entries >= 2) {
        const trips = @min(jc.iv_passes - 1, (b.jx.hits >> 10) / entries / @max(1, b.ninsn));
        jc.ivEntry(st, b.pc).* = jc.ivKey(b.pc) | (f & (jc.iv_no | jc.iv_force)) | trips;
        return trips;
    }
    if (f & jc.iv_passes != jc.iv_passes) return f & jc.iv_passes;
    return null;
}

const fill_key_off = jc.jit_off + @offsetOf(jc.State, "fill_key");

fn clearFillKey(e: *Emit) void {
    e.ptrCpu();
    e.k64(0);
    e.mem(W.i64_store, 3, fill_key_off);
}

/// At the top of every pass of a self-loop with page-window groups: when the
/// window is used up, probe each group's span at its address this pass and
/// count the passes that keep every group in its page. On a miss nothing of
/// the pass has run: the loop's own module refunds the pass and leaves with
/// pc at the block's start and a fill request that the epilogue carries out
/// (`fillExit`: the TLB filled as the pass's own load or store would, then
/// `run` enters the module again, jc.code_retry); a fault or straddle there,
/// or a miss of the same or an earlier group again before a pass's probes
/// all hit, hands the pass back to the interpreter instead, and so does a
/// region's guest copy of the loop and a module without env.table. No call
/// stays in the loop (a call in it makes the engine spill the loop's values
/// on the hot path).
pub fn loopHead(e: *Emit, b: *const kwemu.Block) void {
    const ng = e.x.mem.n_iv;
    if (ng == 0) return;
    const l_min: u32 = cm.l_t;
    const l_n: u32 = cm.l_t + 1;
    e.get(l_iv_cnt);
    e.k64(2);
    e.op(W.i64_lt_u);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    e.k64(1 << 40);
    e.set(l_min);
    for (e.x.mem.iv[0..ng], 0..) |g, gi| {
        for (0..g.n) |i| {
            cm.get(e, g.reg[i]);
            if (g.sh[i] != 0) {
                e.k64(g.sh[i]);
                e.op(W.i64_shl);
            }
            if (i > 0) e.op(W.i64_add);
        }
        if (g.c != 0) {
            e.k64(g.c);
            e.op(W.i64_add);
        }
        e.set(cm.l_va);
        const tlb_off: u64 = if (g.is_write) jc.tlb_w_off else jc.tlb_r_off;
        if (e.hw_mmu) e.hwPermProbe(g.is_write, g.span) else e.tlbProbe(tlb_off, g.span);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        if (e.rg != null) {
            // A region's guest copy: the interpreter runs this pass (filling
            // the TLB) and the next one enters the loop's own module.
            e.handBack(0, b.pc);
        } else if (e.table) {
            // This group or an earlier one missed again before a pass's
            // probes all hit: hand the pass back.
            if (e.pic_pc) {
                e.get(jc.l_cpu);
                e.addr();
                e.mem(W.i64_load, 3, fill_key_off);
                e.emitPc(b.pc);
                e.k64(4);
                e.op(W.i64_shl);
                e.k64(8 | gi);
                e.op(W.i64_or);
                e.op(W.i64_sub);
                e.k64(8 - gi);
                e.op(W.i64_lt_u);
                e.open(W.@"if", W.void_t);
                ivFlag(e);
                e.handBack(0, b.pc);
                e.close();
                e.get(jc.l_cpu);
                e.addr();
                e.emitPc(b.pc);
                e.k64(4);
                e.op(W.i64_shl);
                e.k64(8 | gi);
                e.op(W.i64_or);
                e.mem(W.i64_store, 3, fill_key_off);
            } else {
                const key: u64 = b.pc << 4 | 8 | gi;
                e.get(jc.l_cpu);
                e.addr();
                e.mem(W.i64_load, 3, fill_key_off);
                e.k64(key);
                e.op(W.i64_sub);
                e.k64(8 - gi);
                e.op(W.i64_lt_u);
                e.open(W.@"if", W.void_t);
                ivFlag(e);
                e.handBack(0, b.pc);
                e.close();
                e.get(jc.l_cpu);
                e.addr();
                e.k64(key);
                e.mem(W.i64_store, 3, fill_key_off);
            }
            e.get(jc.l_jl);
            e.k64(b.ninsn);
            e.op(W.i64_add);
            e.set(jc.l_jl);
            e.get(cm.l_va);
            e.set(cm.l_fill_va);
            e.k64(@as(u64, g.span) | (@as(u64, @intFromBool(g.is_write)) << 8) | (@as(u64, @intFromBool(g.vload)) << 9) | (@as(u64, b.ninsn) << 16));
            e.set(cm.l_fill);
            // Nothing of the pass ran: `run` enters this module again at
            // once (no interrupt or epoch point, as before a pass), so no
            // state stored at this exit is seen (`fillExit`).
            e.exit(b.pc, jc.code_retry);
            e.brExit();
            e.x.mem.fill_exit = true;
        } else {
            e.handBack(0, b.pc);
        }
        e.close();
        if (!e.hw_mmu) {
            e.tlbAddend(tlb_off);
            if (!e.hasPtrs() and e.mem32) e.op(W.i64_ext_u);
            e.set(lIvAdd(e, @intCast(gi)));
        }
        if (g.stride == 0) continue;
        // Passes left in the verified page(s), this one included.
        const step: u64 = @abs(g.stride);
        if (g.stride > 0) {
            if (e.hw_mmu) {
                // If `(va & 4095) > 4096 - g.span`, hwPermProbe only succeeded
                // because BOTH `vpn` and `vpn + 1` are mapped, so the window
                // extends through `(vpn + 2) * 4096` without underflow.
                const lim: u64 = 4096 - @as(u64, g.span);
                e.get(cm.l_va);
                e.k64(4095);
                e.op(W.i64_and);
                e.set(l_n);
                e.k64(lim);
                e.k64(lim + 4096);
                e.get(l_n);
                e.k64(lim);
                e.op(W.i64_le_u);
                e.op(W.select);
                e.get(l_n);
                e.op(W.i64_sub);
            } else {
                e.k64(4096 - @as(u64, g.span));
                e.get(cm.l_va);
                e.k64(4095);
                e.op(W.i64_and);
                e.op(W.i64_sub);
            }
        } else {
            e.get(cm.l_va);
            e.k64(4095);
            e.op(W.i64_and);
        }
        if (std.math.isPowerOfTwo(step)) {
            if (step > 1) {
                e.k64(@as(u64, std.math.log2_int(u64, step)));
                e.op(W.i64_shr_u);
            }
        } else {
            e.k64(step);
            e.op(W.i64_div_u);
        }
        e.k64(1);
        e.op(W.i64_add);
        e.tee(l_n);
        e.get(l_min);
        e.get(l_n);
        e.get(l_min);
        e.op(W.i64_lt_u);
        e.op(W.select);
        e.set(l_min);
    }
    e.get(l_min);
    e.set(l_iv_cnt);
    if (e.table and e.rg == null) clearFillKey(e);
    e.op(W.@"else");
    e.get(l_iv_cnt);
    e.k64(1);
    e.op(W.i64_sub);
    e.set(l_iv_cnt);
    e.close();
}

/// In the epilogue, after the registers are stored: a fill request of a
/// page-window probe (`loopHead`). Cpu.jitWindowFill fills the TLB entry of
/// the access, and `run` enters the loop again (code_retry); where it fails
/// (a fault, a straddle, a page of decoded code) the refunded pass is
/// charged again and handed back at op 0 (cpu.jit.cur names the member),
/// which the interpreter then runs.
pub fn fillExit(e: *Emit) void {
    if (!e.x.mem.fill_exit) return;
    e.get(cm.l_fill);
    e.op(W.i32_wrap);
    e.open(W.@"if", W.void_t);
    e.get(jc.l_x);
    e.get(jc.l_cpu);
    e.get(cm.l_fill_va);
    e.get(cm.l_fill);
    e.k64(0x3ff);
    e.op(W.i64_and);
    e.callTable(@intFromPtr(&kwemu.Cpu.jitWindowFill));
    e.op(W.i64_eqz);
    e.open(W.@"if", W.void_t);
    e.get(jc.l_jl);
    e.get(cm.l_fill);
    e.k64(16);
    e.op(W.i64_shr_u);
    e.op(W.i64_sub);
    e.set(jc.l_jl);
    e.k64(0);
    e.set(cm.l_code);
    e.close();
    e.close();
}

/// This hand-back is caused by the page windows (jc.ivHandBack).
fn ivFlag(e: *Emit) void {
    e.get(jc.l_cpu);
    e.addr();
    e.k32(1);
    e.mem(W.i32_store, 2, jc.jit_off + @offsetOf(jc.State, "iv_flag"));
}

/// The ops of a self-loop's own module that page windows would take, had
/// it not been left without them below jc.iv_trip_min (jc.ivHandBack).
pub fn ivSites(e: *const Emit) u64 {
    return e.x.mem.iv_sites;
}

pub fn beginMember(e: *Emit, o: []const Op) void {
    e.x.mem.n_iv = 0;
    planMember(e, o, 0);
}

const SymLoad = struct {
    is_const: bool = false,
    root: u16 = 0,
    off: i64 = 0,
    val_root: u16 = 0,
};

fn memoSymLoad(loads: *[8]SymLoad, n_loads: *usize, next_slot: *usize, syms: *[32]SymVal, dst: u8, is_const: bool, root: u16, off: i64) void {
    if (dst >= 32) return;
    for (loads[0..n_loads.*]) |ld| {
        if (ld.is_const == is_const and ld.root == root and ld.off == off) {
            syms[dst] = .{ .kind = .reg_off, .root = ld.val_root, .off = 0 };
            return;
        }
    }
    const idx = if (n_loads.* < loads.len) blk: {
        const i = n_loads.*;
        n_loads.* += 1;
        break :blk i;
    } else blk: {
        const i = next_slot.*;
        next_slot.* = (i + 1) % loads.len;
        break :blk i;
    };
    loads[idx] = .{
        .is_const = is_const,
        .root = root,
        .off = off,
        .val_root = syms[dst].root,
    };
}

const PlanMemberCtx = struct {
    e: *Emit,
    o: []const Op,
    n: usize,
    skip_mask: u64,
    own: bool,
    spec_on: bool,
    mem_count: usize = 0,
    n_cl: usize = 0,
    node_mask: u64 = 0,
};

noinline fn planTryClaimRgHoist(
    e: *Emit,
    op: Op,
    mi: MemDesc,
    k: usize,
    cur_mbit: u32,
    is_sp_prol: bool,
    is_sp_epil: bool,
    sp_w: SpWriteInfo,
    syms: *const [32]SymVal,
    rg_hoist_seen: *u8,
    eff_skip: *u64,
) bool {
    const ext = &e.x.mem;
    if (mi.is_reg) return false;
    if (mi.base == ops.zr or (mi.base < 32 and syms[mi.base].kind == .constant)) {
        const addr: u64 = if (mi.base == ops.zr) @bitCast(mi.off) else syms[mi.base].val +% @as(u64, @bitCast(mi.off));
        const is_pic = if (mi.base == ops.zr) e.pic_pc else syms[mi.base].is_pic;
        if ((addr & 0xfff) + mi.size <= 4096) {
            const pg_va: i64 = @bitCast(addr & ~@as(u64, 0xfff));
            for (0..ext.n_rg_hoist) |s| {
                const h = ext.rg_hoist[s];
                if ((h.member_mask & cur_mbit) == 0) continue;
                if (h.is_const and h.is_pic == is_pic and h.min_off == pg_va and (h.is_write == mi.is_write or (h.is_write and !mi.is_write))) {
                    const sbit = @as(u8, 1) << @intCast(s);
                    const is_first = (rg_hoist_seen.* & sbit) == 0;
                    rg_hoist_seen.* |= sbit;
                    ext.plan[k] = .{
                        .mode = if (is_first) .rg_hoist_head else .rg_hoist_use,
                        .slot = @intCast(s),
                        .delta = @intCast(addr & 0xfff),
                    };
                    eff_skip.* |= @as(u64, 1) << @intCast(k);
                    return true;
                }
            }
        }
    } else if (mi.base < 32 and (e.hw_mmu or !e.table or !isVLoad(op.h))) {
        const sv = syms[mi.base];
        if (sv.kind == .reg_off and inSymRange(mi.off)) {
            for (0..ext.n_rg_hoist) |s| {
                const h = ext.rg_hoist[s];
                if ((h.member_mask & cur_mbit) == 0 or h.is_const) continue;
                if (!(h.is_write == mi.is_write or (h.is_write and !mi.is_write))) continue;
                var eff_opt: ?i64 = null;
                if (h.reg == 31 and is_sp_prol) {
                    if (k > sp_w.last_w and syms[31].kind == .reg_off and sv.root == syms[31].root) {
                        const rel = sv.off - syms[31].off;
                        if (inSymRange(rel) and inSymRange(rel + mi.off)) eff_opt = rel + mi.off;
                    }
                } else if (h.reg == 31 and is_sp_epil) {
                    if ((k < sp_w.first_w or (k == sp_w.first_w and sp_w.first_post_wb)) and sv.root == 31) {
                        if (inSymRange(sv.off + mi.off)) eff_opt = sv.off + mi.off;
                    }
                } else if (sv.root == h.reg) {
                    if (inSymRange(sv.off + mi.off)) eff_opt = sv.off + mi.off;
                }
                if (eff_opt) |eff| {
                    const end_off = eff + @as(i64, mi.size) - 1;
                    if (eff >= h.min_off and end_off <= h.min_off + @as(i64, h.span)) {
                        const sbit = @as(u8, 1) << @intCast(s);
                        const is_first = (rg_hoist_seen.* & sbit) == 0;
                        rg_hoist_seen.* |= sbit;
                        ext.plan[k] = .{
                            .mode = if (is_first) .rg_hoist_head else .rg_hoist_use,
                            .slot = @intCast(s),
                            .delta = @intCast(eff - h.min_off),
                        };
                        eff_skip.* |= @as(u64, 1) << @intCast(k);
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

noinline fn planTrySpecElide(
    e: *Emit,
    mi: MemDesc,
    spec_entry_safe: bool,
    seen_store: bool,
    seg: u8,
    epoch: u8,
    syms: *const [32]SymVal,
    node_out: *Node,
) bool {
    var elide_const: ?u64 = null;
    var elide_dyn = false;
    if (!mi.is_reg) {
        if (!e.pic_pc and mi.base == ops.zr) {
            const addr: u64 = @bitCast(mi.off);
            if (!mi.is_write and constPageUniformRo(e.cpu(), addr, mi.size)) {
                elide_const = addr;
            } else if (spec_entry_safe and !seen_store and (!mi.is_write or !mi.is_pair) and constPageUniformPerm(e.cpu(), addr, mi.size, mi.is_write)) {
                elide_const = addr;
            }
        } else if (mi.base < 32) {
            const sv = syms[mi.base];
            if (sv.kind == .constant and !sv.is_pic) {
                const addr = sv.val +% @as(u64, @bitCast(mi.off));
                if (!mi.is_write and constPageUniformRo(e.cpu(), addr, mi.size)) {
                    elide_const = addr;
                } else if (spec_entry_safe and !seen_store and (!mi.is_write or !mi.is_pair) and constPageUniformPerm(e.cpu(), addr, mi.size, mi.is_write)) {
                    elide_const = addr;
                }
            } else if (spec_entry_safe and !seen_store and !mi.is_write and (!mi.is_pair or mi.size <= 16) and mi.size <= 16) {
                elide_dyn = true;
            }
        }
    } else if (spec_entry_safe and !seen_store and !mi.is_write and mi.size <= 8) {
        elide_dyn = true;
    }
    if (elide_const) |caddr| {
        node_out.* = .{
            .eligible = false,
            .is_write = mi.is_write,
            .is_const = true,
            .spec_elide = true,
            .size = mi.size,
            .seg = seg,
            .epoch = epoch,
            .const_addr = caddr,
        };
        return true;
    }
    if (elide_dyn) {
        node_out.* = .{
            .eligible = false,
            .is_write = mi.is_write,
            .is_const = false,
            .spec_elide = true,
            .size = mi.size,
            .seg = seg,
            .epoch = epoch,
        };
        return true;
    }
    return false;
}

noinline fn planRecordNode(
    e: *Emit,
    op: Op,
    mi: MemDesc,
    seg: u8,
    epoch: u8,
    syms: *const [32]SymVal,
    node_out: *Node,
) bool {
    if (mi.is_reg and mi.base < 32 and op.c < 32 and (e.hw_mmu or !e.table or !isVLoad(op.h))) {
        const sb = syms[mi.base];
        const si = syms[op.c];
        const s1: u8 = if (op.h == .ldr_v) op.f else op.e;
        const s2: u8 = if (op.h == .ldr_v) op.g else op.f;
        if (si.kind == .constant and !si.is_pic) {
            const op2_u = evalOp2Const(si.val, s1, s2, op.imm);
            const op2_s: i64 = @bitCast(op2_u);
            if (sb.kind == .constant) {
                const addr = sb.val +% op2_u;
                node_out.* = .{
                    .eligible = (addr & 0xfff) + mi.size <= 4096,
                    .is_write = mi.is_write,
                    .is_const = true,
                    .is_pic = sb.is_pic,
                    .use_imm = true,
                    .from_reg_const = !sb.is_pic,
                    .size = mi.size,
                    .seg = seg,
                    .epoch = epoch,
                    .const_addr = addr,
                };
                return true;
            }
            if (inSymRange(op2_s) and inSymRange(sb.off + op2_s)) {
                node_out.* = .{
                    .eligible = true,
                    .is_write = mi.is_write,
                    .is_const = false,
                    .use_imm = true,
                    .size = mi.size,
                    .seg = seg,
                    .epoch = epoch,
                    .root = sb.root,
                    .sym_off = sb.off,
                    .eff_off = sb.off + op2_s,
                };
                return true;
            }
        } else if (si.kind == .reg_off) {
            node_out.* = .{
                .eligible = true,
                .is_write = mi.is_write,
                .is_const = sb.kind == .constant,
                .is_pic = sb.kind == .constant and sb.is_pic,
                .is_reg = true,
                .size = mi.size,
                .seg = seg,
                .epoch = epoch,
                .s1 = s1 & 63,
                .s2 = s2 & 63,
                .root = sb.root,
                .idx_root = si.root,
                .eff_off = sb.off,
                .idx_off = si.off,
                .const_addr = op.imm,
                .base_const = sb.val,
            };
            return true;
        }
    } else if (!mi.is_reg) {
        if (mi.base == ops.zr) {
            const addr: u64 = @bitCast(mi.off);
            if ((addr & 0xfff) + mi.size <= 4096) {
                node_out.* = .{
                    .eligible = true,
                    .is_write = mi.is_write,
                    .is_const = true,
                    .is_pic = e.pic_pc,
                    .size = mi.size,
                    .seg = seg,
                    .epoch = epoch,
                    .const_addr = addr,
                };
                return true;
            }
        } else if (mi.base < 32) {
            const sv = syms[mi.base];
            if (sv.kind == .constant) {
                const addr = sv.val +% @as(u64, @bitCast(mi.off));
                node_out.* = .{
                    .eligible = (addr & 0xfff) + mi.size <= 4096,
                    .is_write = mi.is_write,
                    .is_const = true,
                    .is_pic = sv.is_pic,
                    .from_reg_const = !sv.is_pic,
                    .size = mi.size,
                    .seg = seg,
                    .epoch = epoch,
                    .const_addr = addr,
                };
                return true;
            }
            if (inSymRange(mi.off) and (e.hw_mmu or !e.table or !isVLoad(op.h))) {
                const eff = sv.off + mi.off;
                if (inSymRange(eff)) {
                    node_out.* = .{
                        .eligible = true,
                        .is_write = mi.is_write,
                        .is_const = false,
                        .size = mi.size,
                        .seg = seg,
                        .epoch = epoch,
                        .root = sv.root,
                        .sym_off = sv.off,
                        .eff_off = eff,
                    };
                    return true;
                }
            }
        }
    }
    return false;
}

const PlanMemStepCtx = struct {
    e: *Emit,
    op: Op,
    mi: MemDesc,
    k: usize,
    cur_mbit: u32,
    use_rg_hoist: bool,
    is_sp_prol: bool,
    is_sp_epil: bool,
    sp_w: SpWriteInfo,
    spec_on: bool,
    spec_entry_safe: bool,
    seen_store: bool,
    seg: u8,
    epoch: u8,
    syms: *const [32]SymVal,
    rg_hoist_seen: *u8,
    eff_skip: *u64,
    node_out: *Node,
    claimed: bool = false,
    recorded: bool = false,
};

fn planStepRgPhase(raw: *anyopaque) void {
    const p: *PlanMemStepCtx = @ptrCast(@alignCast(raw));
    if (p.use_rg_hoist) {
        p.claimed = planTryClaimRgHoist(p.e, p.op, p.mi, p.k, p.cur_mbit, p.is_sp_prol, p.is_sp_epil, p.sp_w, p.syms, p.rg_hoist_seen, p.eff_skip);
    }
}

fn planStepSpecPhase(raw: *anyopaque) void {
    const p: *PlanMemStepCtx = @ptrCast(@alignCast(raw));
    if (!p.claimed and p.spec_on) {
        p.claimed = planTrySpecElide(p.e, p.mi, p.spec_entry_safe, p.seen_store, p.seg, p.epoch, p.syms, p.node_out);
    }
}

fn planStepNodePhase(raw: *anyopaque) void {
    const p: *PlanMemStepCtx = @ptrCast(@alignCast(raw));
    if (!p.claimed) {
        p.recorded = planRecordNode(p.e, p.op, p.mi, p.seg, p.epoch, p.syms, p.node_out);
    }
}

const plan_mem_step_phases = [_]jit.PhaseFn{
    &planStepRgPhase,
    &planStepSpecPhase,
    &planStepNodePhase,
};

fn planMemberScanPhase(raw: *anyopaque) void {
    const ctx: *PlanMemberCtx = @ptrCast(@alignCast(raw));
    const e = ctx.e;
    const o = ctx.o;
    const n = ctx.n;
    const ext = &e.x.mem;
    const cur_m: usize = if (e.rg) |rg| rg.cur else 0;
    const cur_mbit: u32 = @as(u32, 1) << @intCast(cur_m);
    const use_rg_hoist = ext.n_rg_hoist > 0 and !ctx.own and e.rg != null;
    const is_sp_prol = use_rg_hoist and (ext.rg_sp_prol & cur_mbit) != 0;
    const is_sp_epil = use_rg_hoist and (ext.rg_sp_epil & cur_mbit) != 0;
    const sp_w: SpWriteInfo = if (is_sp_prol or is_sp_epil) scanSpWrites(o[0..n]) else .{};
    var rg_hoist_seen: u8 = 0;
    var eff_skip: u64 = ctx.skip_mask;
    const spec_entry_safe = ctx.spec_on and ((e.rg == null and !ext.is_self_loop) or (e.rg != null and (ext.rg_spec_safe & cur_mbit) != 0));
    var seen_store: bool = false;

    const t = &ext.tmp.member;
    const syms = &t.syms;
    resetSyms(syms, 0);
    var next_id: u16 = 32;
    var seg: u8 = 0;
    var epoch: u8 = 0;
    var loads: [8]SymLoad = undefined;
    var n_loads: usize = 0;
    var load_ring: usize = 0;

    const nodes = &t.nodes;
    var node_mask: u64 = 0;
    var mem_count: usize = 0;
    const cur_b: ?*const kwemu.Block = if (e.rg) |rg|
        (if (rg.cur < rg.n) rg.block(rg.cur) else null)
    else
        e.x.cur_block;
    var pc_opt: ?u64 = if (cur_b) |cb| cb.pc else null;
    var diam_end: usize = 0;

    for (o[0..n], 0..) |op, k| {
        defer if (pc_opt) |p| {
            pc_opt = ops.nextPc(op, p);
        };
        if (k < diam_end) continue;
        if (pc_opt) |p| {
            if (lower.matchDiamond(o[0..n], k, p)) |d| {
                invalidateSymMask(syms, d.mod_mask, &next_id);
                diam_end = d.join_k;
                seg +|= 1;
                continue;
            }
        }
        if (isGenericCall(e, op)) {
            epoch +|= 1;
            n_loads = 0;
            seen_store = true;
            resetSyms(syms, next_id);
            next_id += 32;
            continue;
        }
        const guest_smp = e.shared and !e.up and (core.smp or builtin.is_test);
        const op_mi = memDesc(op);
        var ld_track = false;
        var ld_is_const = false;
        var ld_root: u16 = 0;
        var ld_off: i64 = 0;
        if (!guest_smp) if (op_mi) |mi| {
            if (!mi.is_write and !mi.is_reg and (op.h == .ldr64_i or op.h == .ldr64_w or op.h == .ldp64 or op.h == .ldp64_w)) {
                if (mi.base == ops.zr) {
                    ld_track = true;
                    ld_is_const = true;
                    ld_root = if (e.pic_pc) 1 else 0;
                    ld_off = mi.off;
                } else if (mi.base < 32) {
                    const bsv = syms[mi.base];
                    if (bsv.kind == .constant) {
                        ld_track = true;
                        ld_is_const = true;
                        ld_root = if (bsv.is_pic) 1 else 0;
                        ld_off = @bitCast(bsv.val +% @as(u64, @bitCast(mi.off)));
                    } else if (inSymRange(mi.off) and inSymRange(bsv.off + mi.off)) {
                        ld_track = true;
                        ld_is_const = false;
                        ld_root = bsv.root;
                        ld_off = bsv.off + mi.off;
                    }
                }
            }
        };

        if ((eff_skip & (@as(u64, 1) << @intCast(k))) == 0) {
            if (op_mi) |mi| {
                nodes[k] = .{};
                node_mask |= @as(u64, 1) << @intCast(k);
                var sctx: PlanMemStepCtx = .{
                    .e = e,
                    .op = op,
                    .mi = mi,
                    .k = k,
                    .cur_mbit = cur_mbit,
                    .use_rg_hoist = use_rg_hoist,
                    .is_sp_prol = is_sp_prol,
                    .is_sp_epil = is_sp_epil,
                    .sp_w = sp_w,
                    .spec_on = ctx.spec_on,
                    .spec_entry_safe = spec_entry_safe,
                    .seen_store = seen_store,
                    .seg = seg,
                    .epoch = epoch,
                    .syms = syms,
                    .rg_hoist_seen = &rg_hoist_seen,
                    .eff_skip = &eff_skip,
                    .node_out = &nodes[k],
                };
                jit.runPhases(&plan_mem_step_phases, &sctx);
                if (sctx.recorded) mem_count += 1;
            }
        }
        if (op_mi) |mi| {
            if (mi.is_write) seen_store = true;
        } else if (op.h == .bl or op.h == .blr or op.h == .br) {
            seen_store = true;
        } else if (jit.family(op.h) == .none and gen_ops.decode(op.aux()) == null and crc.decode(op.aux()) == null) {
            seen_store = true;
        }
        stepSym(syms, op, &next_id, e.pic_pc);
        if (!guest_smp) {
            if (op_mi) |mi| {
                if (mi.is_write) {
                    n_loads = 0;
                } else if (ld_track) {
                    memoSymLoad(&loads, &n_loads, &load_ring, syms, op.a, ld_is_const, ld_root, ld_off);
                    if (op.h == .ldp64 or op.h == .ldp64_w) {
                        memoSymLoad(&loads, &n_loads, &load_ring, syms, op.c, ld_is_const, ld_root, ld_off +% 8);
                    }
                }
            } else if (jit.family(op.h) == .none and gen_ops.decode(op.aux()) == null and crc.decode(op.aux()) == null) {
                n_loads = 0;
            }
        }
        if (op.h == .bcond_x or op.h == .cbz_x or op.h == .tbz_x) seg +|= 1;
    }
    ctx.mem_count = mem_count;
    ctx.node_mask = node_mask;
}

fn planMemberClusterPhase(raw: *anyopaque) void {
    const ctx: *PlanMemberCtx = @ptrCast(@alignCast(raw));
    if (ctx.node_mask == 0 or (ctx.mem_count == 0 and !ctx.spec_on) or (ctx.n < 2 and !ctx.spec_on)) return;
    const e = ctx.e;
    const own = ctx.own;
    const t = &e.x.mem.tmp.member;
    const nodes = &t.nodes;
    const clusters = &t.clusters;
    var n_cl: usize = 0;

    var nm = ctx.node_mask;
    while (nm != 0) : (nm &= nm - 1) {
        const k: usize = @ctz(nm);
        const nd = &nodes[k];
        if (!nd.eligible) continue;
        var matched: ?usize = null;
        for (0..n_cl) |ci| {
            const c = &clusters[ci];
            if (c.epoch != nd.epoch or c.is_reg != nd.is_reg or c.is_const != nd.is_const or c.is_pic != nd.is_pic) continue;
            const need_rw_upgrade = (!c.is_write and nd.is_write);
            const allow_xseg_rw = e.hw_mmu and !own and !nd.is_const and !nd.is_reg and
                (nd.root == 31 or (nd.eff_off >= c.min_off and nd.eff_off + @as(i64, nd.size) - 1 <= c.max_off));
            if (need_rw_upgrade and nd.seg != c.seg and !allow_xseg_rw) continue;

            if (nd.is_reg) {
                if (nd.is_const) {
                    if (nd.base_const != c.base_const) continue;
                } else {
                    if (nd.root != c.root) continue;
                }
                if (nd.idx_root != c.idx_root or nd.s1 != c.s1 or nd.s2 != c.s2 or nd.const_addr != c.const_page) continue;
                var eff_delta: i64 = 0;
                if ((if (nd.is_const) false else nd.eff_off != c.base_off) or nd.idx_off != c.idx_off) {
                    if (!e.hw_mmu_exact or own or nd.seg != c.seg or nd.s2 != 0 or nd.const_addr != std.math.maxInt(u64) or nd.s1 > 4) continue;
                    const idx_diff = nd.idx_off - c.idx_off;
                    if (idx_diff < -1024 or idx_diff > 1024) continue;
                    const base_diff: i64 = if (nd.is_const) 0 else nd.eff_off - c.base_off;
                    eff_delta = base_diff + (idx_diff << @intCast(nd.s1));
                    if (eff_delta < 0 or eff_delta + @as(i64, nd.size) - 1 > hw_max_span_seg) continue;
                }
                const hi = @max(c.max_off, eff_delta + @as(i64, nd.size) - 1);
                if (own and hi != c.max_off) continue;
                if (nd.seg != c.seg and hi != c.max_off) continue;
                c.max_off = hi;
                nd.reg_delta = @intCast(eff_delta);
                if (need_rw_upgrade) c.is_write = true;
                c.last_k = @intCast(k);
                c.count += 1;
                matched = ci;
                break;
            } else if (nd.is_const) {
                if ((nd.const_addr >> 12) != c.const_page) continue;
                if (need_rw_upgrade) c.is_write = true;
                c.last_k = @intCast(k);
                c.count += 1;
                matched = ci;
                break;
            } else {
                if (nd.root != c.root) continue;
                const end_off = nd.eff_off + @as(i64, nd.size) - 1;
                const lo = @min(c.min_off, nd.eff_off);
                const hi = @max(c.max_off, end_off);
                const span = hi - lo;
                if (own and (lo != c.min_off or hi != c.max_off)) continue;
                const seg_lim: i64 = if (e.hw_mmu) hw_max_span_seg else max_span_seg;
                const xseg_lim: i64 = if (!e.hw_mmu)
                    max_span_xseg
                else if (nd.root == 31)
                    hw_max_span_sp
                else if (e.x.mem.spec_hwperm)
                    hw_max_span_spec
                else if (e.hw_mmu_exact)
                    hw_max_span_exact
                else
                    hw_max_span_xseg;
                if (nd.seg == c.seg) {
                    if (span > seg_lim) continue;
                } else {
                    const inside = (nd.eff_off >= c.min_off and end_off <= c.max_off);
                    if (!inside) {
                        if (span > xseg_lim) continue;
                        if (c.min_off >= 0 and lo < 0) continue;
                    }
                }
                c.min_off = lo;
                c.max_off = hi;
                if (need_rw_upgrade) c.is_write = true;
                c.last_k = @intCast(k);
                c.count += 1;
                matched = ci;
                break;
            }
        }
        if (matched) |ci| {
            nd.cluster = @intCast(ci);
        } else if (n_cl < max_clusters) {
            const ci = n_cl;
            n_cl += 1;
            clusters[ci] = .{
                .epoch = nd.epoch,
                .seg = nd.seg,
                .is_write = nd.is_write,
                .is_const = nd.is_const,
                .is_pic = nd.is_pic,
                .is_reg = nd.is_reg,
                .s1 = nd.s1,
                .s2 = nd.s2,
                .root = nd.root,
                .idx_root = nd.idx_root,
                .const_page = if (nd.is_reg) nd.const_addr else nd.const_addr >> 12,
                .base_const = nd.base_const,
                .base_off = nd.eff_off,
                .idx_off = nd.idx_off,
                .min_off = if (nd.is_reg) 0 else nd.eff_off,
                .max_off = if (nd.is_reg) @as(i64, nd.size) - 1 else nd.eff_off + @as(i64, nd.size) - 1,
                .first_k = @intCast(k),
                .last_k = @intCast(k),
                .count = 1,
            };
            nd.cluster = @intCast(ci);
        }
    }
    ctx.n_cl = n_cl;
}

fn planMemberAssignPhase(raw: *anyopaque) void {
    const ctx: *PlanMemberCtx = @ptrCast(@alignCast(raw));
    if (ctx.node_mask == 0 or (ctx.mem_count == 0 and !ctx.spec_on) or (ctx.n < 2 and !ctx.spec_on)) return;
    const e = ctx.e;
    const ext = &e.x.mem;
    const n_cl = ctx.n_cl;
    const t = &ext.tmp.member;
    const nodes = &t.nodes;
    const clusters = &t.clusters;

    var slot_until: [n_cache_slots]i16 = @splat(-1);
    var head_used: usize = 0;
    var cl_head_idx: [max_clusters]u8 = @splat(0xff);

    for (0..n_cl) |ci| {
        const c = &clusters[ci];
        if (c.count < 2 or head_used >= max_clusters) continue;
        var assigned: ?u8 = null;
        for (0..n_cache_slots) |s| {
            if (slot_until[s] < @as(i16, c.first_k)) {
                assigned = @intCast(s);
                slot_until[s] = @intCast(c.last_k);
                break;
            }
        }
        if (assigned == null and e.hw_mmu) assigned = no_cache_slot;
        if (assigned) |s| {
            c.slot = s;
            const hi = head_used;
            head_used += 1;
            cl_head_idx[ci] = @intCast(hi);
            if (c.is_reg) {
                ext.head_lo[hi] = 0;
                ext.head_span[hi] = @intCast(c.max_off);
            } else if (c.is_const) {
                ext.head_lo[hi] = @bitCast(c.const_page << 12);
                ext.head_span[hi] = 0;
            } else {
                const fk = c.first_k;
                ext.head_lo[hi] = c.min_off - nodes[fk].sym_off;
                ext.head_span[hi] = @intCast(c.max_off - c.min_off);
            }
        }
    }

    var nm = ctx.node_mask;
    while (nm != 0) : (nm &= nm - 1) {
        const k: usize = @ctz(nm);
        const nd = &nodes[k];
        if (nd.spec_elide) {
            if (nd.is_const) {
                if (head_used < max_clusters) {
                    const hi = head_used;
                    head_used += 1;
                    ext.head_lo[hi] = @bitCast(nd.const_addr);
                    ext.head_span[hi] = 0;
                    ext.plan[k] = .{
                        .mode = .use,
                        .slot = no_cache_slot,
                        .is_const = true,
                        .cluster = @intCast(hi),
                        .delta = 0,
                    };
                }
            } else {
                ext.plan[k] = .{
                    .mode = .use,
                    .slot = no_cache_slot,
                    .is_const = false,
                };
            }
            continue;
        }
        if (nd.cluster != 0xff) {
            const ci = nd.cluster;
            const c = &clusters[ci];
            if (c.slot != 0xff) {
                const hi = cl_head_idx[ci];
                const delta: u16 = if (c.is_reg) nd.reg_delta else if (c.is_const) @intCast(nd.const_addr & 0xfff) else @intCast(nd.eff_off - c.min_off);
                ext.plan[k] = .{
                    .mode = if (k == c.first_k) .head else .use,
                    .slot = @intCast(c.slot),
                    .is_write = c.is_write,
                    .is_const = c.is_const and !c.is_reg,
                    .is_pic = c.is_pic and !c.is_reg,
                    .use_imm = nd.use_imm,
                    .cluster = @intCast(hi),
                    .delta = delta,
                };
                continue;
            }
        }
        if (nd.from_reg_const and head_used < max_clusters) {
            const hi = head_used;
            head_used += 1;
            ext.head_lo[hi] = @bitCast(nd.const_addr);
            ext.head_span[hi] = 0;
            ext.plan[k] = .{
                .mode = .normal,
                .is_const = true,
                .cluster = @intCast(hi),
            };
        }
    }
}

fn planMember(e: *Emit, o: []const Op, skip_mask: u64) void {
    const ext = &e.x.mem;
    const n = @min(o.len, max_plan_ops);
    if (n == 0) return;
    @memset(ext.plan[0..n], .{});

    const cur_m: usize = if (e.rg) |rg| rg.cur else 0;
    const own = narrow(e, cur_m);
    var ctx: PlanMemberCtx = .{
        .e = e,
        .o = o,
        .n = n,
        .skip_mask = skip_mask,
        .own = own,
        .spec_on = ext.spec_hwperm and !own,
    };
    const phases = [_]jit.PhaseFn{
        &planMemberScanPhase,
        &planMemberClusterPhase,
        &planMemberAssignPhase,
    };
    jit.runPhases(&phases, &ctx);
}

pub fn sync(e: *Emit) void {
    _ = e;
}

// ---- tests (kindtest.zig: one line per kind) ----------------------------------
//
// Each generator makes only its kind, in every variant the decoder gives it
// (sizes, extensions, W/X and B/H/S/D/Q data, every addressing mode), with
// a setup word or two before it (ADR for the base, MOVZ/MOVN for an index:
// `movi` ops, so the compiled prefix reaches the access). The base is
// chosen so the access lands where the generator wants: mostly inside the
// RW pages, else at a page end (straddling into the next RW page, which
// the interpreter performs and the JIT must hand back, or for a V load
// read through Cpu.jitLoadSplit; or into the unmapped page), on the
// read-only page (stores fault), on the code page
// (stores fault, or with `rwx_code` hit decoded code), unmapped, or
// wrapping past 2^64. Rt is now and then the base or the index register
// (writeback with Rn == Rt, Rt == Rt2), store data XZR.

const kt = @import("kindtest.zig");

const Mode = enum { uimm, unscaled, unpriv, post, pre, regoff, literal, pair_off, pair_nt, pair_post, pair_pre };

/// One encoding of a kind: its fixed fields and how it addresses memory.
const Form = struct {
    /// The word without Rt, Rn, Rt2/Rm and the offset fields.
    word: u32,
    mode: Mode,
    /// log2 of the immediate scale (single: the access size, pairs: one
    /// register).
    scale: u5,
    /// Bytes accessed.
    n: u64,
    load: bool,
    v: bool,
};

fn one(comptime T: type, r: std.Random, xs: []const T) T {
    return xs[r.uintLessThan(usize, xs.len)];
}

/// A random encoding that decodes to kind h.
fn form(comptime h: H, r: std.Random) Form {
    const single = struct {
        fn f(size: u32, v: u32, opc: u32, m: Mode, load: bool) Form {
            const scale: u5 = if (v == 1 and opc >= 2) 4 else @intCast(size);
            const base: u32 = switch (m) {
                .uimm => 0x3900_0000,
                .unscaled => 0x3800_0000,
                .post => 0x3800_0400,
                .unpriv => 0x3800_0800,
                .pre => 0x3800_0c00,
                .regoff => 0x3820_0800,
                else => unreachable,
            };
            return .{ .word = base | (size << 30) | (v << 26) | (opc << 22), .mode = m, .scale = scale, .n = @as(u64, 1) << scale, .load = load, .v = v == 1 };
        }
        fn lit(opc: u32, v: u32, n: u64) Form {
            return .{ .word = 0x1800_0000 | (opc << 30) | (v << 26), .mode = .literal, .scale = 0, .n = n, .load = true, .v = v == 1 };
        }
        fn pair(opc: u32, v: u32, l: u32, m: Mode, scale: u5) Form {
            const idx: u32 = switch (m) {
                .pair_nt => 0,
                .pair_post => 1,
                .pair_off => 2,
                .pair_pre => 3,
                else => unreachable,
            };
            return .{ .word = 0x2800_0000 | (opc << 30) | (v << 26) | (idx << 23) | (l << 22), .mode = m, .scale = scale, .n = @as(u64, 2) << scale, .load = l == 1, .v = v == 1 };
        }
    };
    const S = single;
    const size: u32 = switch (width(h)) {
        1 => 0,
        2 => 1,
        4 => 2,
        else => 3,
    };
    // Integer load opc: 1 zero-extend, 2 sign-extend to X (not 64-bit), 3
    // sign-extend to W (8 and 16 bits).
    const ld_opc: []const u32 = switch (size) {
        0, 1 => &.{ 1, 2, 3 },
        2 => &.{ 1, 2 },
        else => &.{1},
    };
    return switch (h) {
        .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i => blk: {
            if (size >= 2 and r.uintLessThan(u32, 5) == 0) break :blk if (size == 2)
                (if (r.boolean()) S.lit(0, 0, 4) else S.lit(2, 0, 4)) // LDR W, LDRSW (literal)
            else
                S.lit(1, 0, 8);
            break :blk S.f(size, 0, one(u32, r, ld_opc), one(Mode, r, &.{ .uimm, .uimm, .unscaled, .unpriv }), true);
        },
        .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w => S.f(size, 0, one(u32, r, ld_opc), one(Mode, r, &.{ .post, .pre }), true),
        .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => S.f(size, 0, one(u32, r, ld_opc), .regoff, true),
        // Stores: integer, or STR B/H/S/D (V = 1, opc 0).
        .str8_i, .str16_i, .str32_i, .str64_i => blk: {
            // STTR exists for integer data only (V = 1 there is generic).
            const v = r.uintLessThan(u32, 2);
            break :blk S.f(size, v, 0, if (v == 1) one(Mode, r, &.{ .uimm, .unscaled }) else one(Mode, r, &.{ .uimm, .uimm, .unscaled, .unpriv }), false);
        },
        .str8_w, .str16_w, .str32_w, .str64_w => S.f(size, r.uintLessThan(u32, 2), 0, one(Mode, r, &.{ .post, .pre }), false),
        .str8_r, .str16_r, .str32_r, .str64_r => S.f(size, r.uintLessThan(u32, 2), 0, .regoff, false),
        .ldp32 => if (r.boolean()) S.pair(1, 0, 1, .pair_off, 2) else S.pair(0, 0, 1, one(Mode, r, &.{ .pair_off, .pair_nt }), 2),
        .ldp32_w => S.pair(r.uintLessThan(u32, 2), 0, 1, one(Mode, r, &.{ .pair_post, .pair_pre }), 2),
        .ldp64 => S.pair(2, 0, 1, one(Mode, r, &.{ .pair_off, .pair_nt }), 3),
        .ldp64_w => S.pair(2, 0, 1, one(Mode, r, &.{ .pair_post, .pair_pre }), 3),
        // STP W / S (opc 0), X / D (opc 2 / V opc 1).
        .stp32 => S.pair(0, r.uintLessThan(u32, 2), 0, one(Mode, r, &.{ .pair_off, .pair_nt }), 2),
        .stp32_w => S.pair(0, r.uintLessThan(u32, 2), 0, one(Mode, r, &.{ .pair_post, .pair_pre }), 2),
        .stp64, .stp64_w => blk: {
            const v = r.uintLessThan(u32, 2);
            const m: Mode = if (h == .stp64) one(Mode, r, &.{ .pair_off, .pair_nt }) else one(Mode, r, &.{ .pair_post, .pair_pre });
            break :blk S.pair(if (v == 1) 1 else 2, v, 0, m, 3);
        },
        .ldr_v => blk: {
            if (r.uintLessThan(u32, 6) == 0) break :blk if (r.boolean()) S.lit(0, 1, 4) else S.lit(1, 1, 8);
            break :blk S.f(r.uintLessThan(u32, 4), 1, 1, one(Mode, r, &.{ .uimm, .unscaled, .post, .pre, .regoff }), true);
        },
        .ldr_q_i => if (r.uintLessThan(u32, 5) == 0) S.lit(2, 1, 16) else S.f(0, 1, 3, one(Mode, r, &.{ .uimm, .unscaled }), true),
        .ldr_q_w => S.f(0, 1, 3, one(Mode, r, &.{ .post, .pre }), true),
        .ldr_q_r => S.f(0, 1, 3, .regoff, true),
        .str_q_i => S.f(0, 1, 2, one(Mode, r, &.{ .uimm, .unscaled }), false),
        .str_q_w => S.f(0, 1, 2, one(Mode, r, &.{ .post, .pre }), false),
        .str_q_r => S.f(0, 1, 2, .regoff, false),
        .ldp_q => S.pair(2, 1, 1, one(Mode, r, &.{ .pair_off, .pair_nt }), 4),
        .ldp_q_w => S.pair(2, 1, 1, one(Mode, r, &.{ .pair_post, .pair_pre }), 4),
        .stp_q => S.pair(2, 1, 0, one(Mode, r, &.{ .pair_off, .pair_nt }), 4),
        .stp_q_w => S.pair(2, 1, 0, one(Mode, r, &.{ .pair_post, .pair_pre }), 4),
        else => comptime unreachable,
    };
}

/// Where an access of n bytes should land (see above).
fn target(r: std.Random, n: u64) u64 {
    const page = r.uintLessThan(u64, 4);
    const cut = if (n > 1) r.intRangeAtMost(u64, 1, n - 1) else 0;
    return switch (r.uintLessThan(u32, 100)) {
        0...57 => kt.data_va + page * 4096 + r.uintLessThan(u64, 4096 - n + 1),
        58...63 => kt.data_va + page * 4096 + (if (r.boolean()) 4096 - n else 0), // a page's last or first bytes
        64...71 => kt.data_va + r.uintLessThan(u64, 3) * 4096 + 4096 - cut, // straddles two RW pages
        72...74 => kt.lazy_va - cut, // straddles into the unmapped page
        75...80 => kt.ro_va + r.uintLessThan(u64, 4096 - n + 1),
        81...82 => kt.ro_va + 4096 - cut, // straddles out of the read-only page
        83...89 => kt.code_va + r.uintLessThan(u64, 2 * 4096 - n + 1),
        90...92 => kt.lazy_va + r.uintLessThan(u64, 4096),
        93...96 => 0 -% (if (r.boolean()) cut else r.uintLessThan(u64, 64)), // wraps past 2^64
        else => r.uintLessThan(u64, 4096), // page 0
    };
}

/// ADR xd, t (t within 1 MiB of pc).
fn adr(rd: u32, pc: u64, t: u64) ?u32 {
    const d: i64 = @bitCast(t -% pc);
    if (d < -(1 << 20) or d >= 1 << 20) return null;
    const u: u32 = @truncate(@as(u64, @bitCast(d)));
    return 0x1000_0000 | ((u & 3) << 29) | (((u >> 2) & 0x7ffff) << 5) | rd;
}

fn sext(v: u64, comptime bits: u7) u64 {
    const s: u6 = @intCast(64 - bits);
    return @bitCast(@as(i64, @bitCast(v << s)) >> s);
}

/// After the n words at out (from pc0), now and then B code_va: the block
/// (from code_va) becomes a compiled self-loop, whose later passes find the
/// data TLB filled by the first one (a program's first access to a page
/// always misses and hands back). Returns the word count.
fn closeLoop(r: std.Random, out: []u32, pc0: u64, n: usize) usize {
    if (r.uintLessThan(u32, 8) != 0) return n;
    out[n] = 0x1400_0000 | (@as(u32, @truncate((kt.code_va -% (pc0 + 4 * n)) >> 2)) & 0x3ff_ffff);
    return n + 1;
}

/// The generator of kind h's test.
fn gen(comptime h: H) kt.Gen {
    return struct {
        fn g(r: std.Random, out: []u32, pc0: u64) usize {
            const f = form(h, r);
            var i: usize = 0;
            const t = target(r, f.n);
            // Registers: B the base (set by ADR), I an index (MOVZ/MOVN).
            const b_reg = kt.dst(r);
            var i_reg = kt.dst(r);
            while (i_reg == b_reg) i_reg = kt.dst(r);
            // Rt, Rt2: X loads never 31 (a load into XZR is generic).
            const pick = struct {
                fn rt(rr: std.Random, ff: Form, bb: u32, ii: u32) u32 {
                    return switch (rr.uintLessThan(u32, 10)) {
                        0 => bb,
                        1 => if (ff.mode == .regoff) ii else bb,
                        2 => if (ff.load and !ff.v) kt.dst(rr) else 31,
                        else => if (ff.v) rr.uintLessThan(u32, 32) else kt.dst(rr),
                    };
                }
            }.rt;
            const rt = pick(r, f, b_reg, i_reg);
            var w = f.word | rt;
            // Offset: the access is at base + off (post-index: at base).
            var off: u64 = 0;
            var use_reg_base = true;
            switch (f.mode) {
                .literal => {
                    const d: i64 = @bitCast((t & ~@as(u64, 3)) -% pc0);
                    // Out of reach: offset 0, the literal is the word itself.
                    if (d >= -(1 << 20) and d < 1 << 20) w |= (@as(u32, @truncate(@as(u64, @bitCast(d)) >> 2)) & 0x7ffff) << 5;
                    out[0] = w;
                    return closeLoop(r, out, pc0, 1);
                },
                .uimm => {
                    const imm = if (r.boolean()) r.uintLessThan(u32, 64) else r.uintLessThan(u32, 4096);
                    off = @as(u64, imm) << f.scale;
                    w |= imm << 10;
                },
                .unscaled, .unpriv, .pre, .post => {
                    const imm = r.intRangeAtMost(i32, -256, 255);
                    w |= (@as(u32, @bitCast(imm)) & 0x1ff) << 12;
                    if (f.mode != .post) off = @bitCast(@as(i64, imm));
                },
                .pair_off, .pair_nt, .pair_pre, .pair_post => {
                    const imm = r.intRangeAtMost(i32, -64, 63);
                    // Rt2: like Rt, sometimes equal to it.
                    const rt2 = if (r.uintLessThan(u32, 6) == 0) rt else pick(r, f, b_reg, i_reg);
                    w |= ((@as(u32, @bitCast(imm)) & 0x7f) << 15) | (rt2 << 10);
                    if (f.mode != .pair_post) off = @as(u64, @bitCast(@as(i64, imm))) << f.scale;
                },
                .regoff => {
                    const option = one(u32, r, &.{ 2, 3, 6, 7 }); // UXTW, LSL, SXTW, SXTX
                    const s = r.uintLessThan(u32, 2);
                    const xzr_index = r.uintLessThan(u32, 10) == 0;
                    var v: u64 = 0;
                    if (!xzr_index) {
                        const k = r.uintLessThan(u32, 300);
                        const neg = option != 2 and r.boolean() or r.uintLessThan(u32, 20) == 0;
                        const wide = r.uintLessThan(u32, 4) != 0; // else a W MOVN: 0x0000_0000_ffff_xxxx
                        out[i] = if (neg)
                            (if (wide) @as(u32, 0x9280_0000) else 0x1280_0000) | (k << 5) | i_reg // movn
                        else
                            0xd280_0000 | (k << 5) | i_reg; // movz
                        v = if (!neg) k else if (wide) ~@as(u64, k) else ~@as(u64, k) & 0xffff_ffff;
                        i += 1;
                    }
                    const shift: u6 = if (s == 1) f.scale else 0;
                    off = switch (option) {
                        2 => (v & 0xffff_ffff) << shift,
                        6 => sext(v, 32) << shift,
                        else => v << shift,
                    };
                    w |= ((if (xzr_index) 31 else i_reg) << 16) | (option << 13) | (s << 12);
                },
            }
            // The base: ADR to t - off, or (now and then, and when that is
            // out of reach) one of the fixed bases with this offset.
            if (r.uintLessThan(u32, 7) != 0) {
                if (adr(b_reg, pc0 + 4 * i, t -% off)) |a| {
                    out[i] = a;
                    i += 1;
                } else use_reg_base = false;
            } else use_reg_base = false;
            const rn = if (use_reg_base) b_reg else kt.base(r);
            out[i] = w | (rn << 5);
            return closeLoop(r, out, pc0, i + 1);
        }
    }.g;
}

// Loops end at the budget (or a fault). Half the programs start with
// filled data TLBs, so that also a first access runs compiled (a page end
// straddle into an unmapped page must still hand back).
const mem_opt: kt.Opt = .{ .rounds = 200, .budget = 3000 };
const warm_opt: kt.Opt = .{ .rounds = 200, .budget = 3000, .warm_tlb = true, .seed = 3 };

fn both(comptime h: H) !void {
    try kt.kind(h, gen(h), mem_opt);
    try kt.kind(h, gen(h), warm_opt);
}

test "a64 jit mem: ldr8_i" {
    try both(.ldr8_i);
}
test "a64 jit mem: ldr16_i" {
    try both(.ldr16_i);
}
test "a64 jit mem: ldr32_i" {
    try both(.ldr32_i);
}
test "a64 jit mem: ldr64_i" {
    try both(.ldr64_i);
}
test "a64 jit mem: ldr8_w" {
    try both(.ldr8_w);
}
test "a64 jit mem: ldr16_w" {
    try both(.ldr16_w);
}
test "a64 jit mem: ldr32_w" {
    try both(.ldr32_w);
}
test "a64 jit mem: ldr64_w" {
    try both(.ldr64_w);
}
test "a64 jit mem: ldr8_r" {
    try both(.ldr8_r);
}
test "a64 jit mem: ldr16_r" {
    try both(.ldr16_r);
}
test "a64 jit mem: ldr32_r" {
    try both(.ldr32_r);
}
test "a64 jit mem: ldr64_r" {
    try both(.ldr64_r);
}
test "a64 jit mem: str8_i" {
    try both(.str8_i);
}
test "a64 jit mem: str16_i" {
    try both(.str16_i);
}
test "a64 jit mem: str32_i" {
    try both(.str32_i);
}
test "a64 jit mem: str64_i" {
    try both(.str64_i);
}
test "a64 jit mem: str8_w" {
    try both(.str8_w);
}
test "a64 jit mem: str16_w" {
    try both(.str16_w);
}
test "a64 jit mem: str32_w" {
    try both(.str32_w);
}
test "a64 jit mem: str64_w" {
    try both(.str64_w);
}
test "a64 jit mem: str8_r" {
    try both(.str8_r);
}
test "a64 jit mem: str16_r" {
    try both(.str16_r);
}
test "a64 jit mem: str32_r" {
    try both(.str32_r);
}
test "a64 jit mem: str64_r" {
    try both(.str64_r);
}
test "a64 jit mem: ldp32" {
    try both(.ldp32);
}
test "a64 jit mem: ldp64" {
    try both(.ldp64);
}
test "a64 jit mem: ldp32_w" {
    try both(.ldp32_w);
}
test "a64 jit mem: ldp64_w" {
    try both(.ldp64_w);
}
test "a64 jit mem: stp32" {
    try both(.stp32);
}
test "a64 jit mem: stp64" {
    try both(.stp64);
}
test "a64 jit mem: stp32_w" {
    try both(.stp32_w);
}
test "a64 jit mem: stp64_w" {
    try both(.stp64_w);
}
test "a64 jit mem: ldr_v" {
    try both(.ldr_v);
}
test "a64 jit mem: ldr_q_i" {
    try both(.ldr_q_i);
}
test "a64 jit mem: ldr_q_w" {
    try both(.ldr_q_w);
}
test "a64 jit mem: ldr_q_r" {
    try both(.ldr_q_r);
}
test "a64 jit mem: str_q_i" {
    try both(.str_q_i);
}
test "a64 jit mem: str_q_w" {
    try both(.str_q_w);
}
test "a64 jit mem: str_q_r" {
    try both(.str_q_r);
}
test "a64 jit mem: ldp_q" {
    try both(.ldp_q);
}
test "a64 jit mem: ldp_q_w" {
    try both(.ldp_q_w);
}
test "a64 jit mem: stp_q" {
    try both(.stp_q);
}
test "a64 jit mem: stp_q_w" {
    try both(.stp_q_w);
}

// Stores into the code pages, mapped writable: a store into the decoded
// block (or the page it is on) hands back, and the interpreter's store ends
// the block (SMC); the next instruction is the stored word.
const smc_opt: kt.Opt = .{ .rounds = 300, .budget = 3000, .rwx_code = true, .warm_tlb = true, .seed = 2 };

test "a64 jit mem: str32_i into decoded code" {
    try kt.kind(.str32_i, gen(.str32_i), smc_opt);
}
test "a64 jit mem: str64_r into decoded code" {
    try kt.kind(.str64_r, gen(.str64_r), smc_opt);
}
test "a64 jit mem: stp64_w into decoded code" {
    try kt.kind(.stp64_w, gen(.stp64_w), smc_opt);
}
test "a64 jit mem: stp_q into decoded code" {
    try kt.kind(.stp_q, gen(.stp_q), smc_opt);
}

/// A self-loop whose loads and stores move by a stride per pass (index
/// registers, a post-indexed base, a base made by ADD of two moving
/// registers), from random starts and counts, so that the page windows
/// (`ivPlan`) cross page ends, straddle, and run into the unmapped page.
fn genIvLoop(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    var n: usize = 0;
    const counts = [_]u32{ 1, 2, 3, 7, 64, 300, 700, 1100 };
    out[n] = 0xd280_0000 | (counts[r.uintLessThan(usize, counts.len)] << 5); // movz x0, #count
    out[n + 1] = 0xd280_0000 | (r.uintLessThan(u32, 1024) << 5) | 2; // movz x2, #start
    out[n + 2] = 0xd280_0000 | (r.uintLessThan(u32, 256) << 5) | 3; // movz x3, #start
    n += 3;
    const loop = n;
    while (n == loop) {
        if (r.boolean()) {
            out[n] = 0xf860_6800 | (2 << 16) | (r.uintLessThan(u32, 2) << 12) | (20 << 5) | 5; // ldr x5, [x20, x2{, lsl #3}]
            n += 1;
        }
        if (r.boolean()) {
            out[n] = 0xfc60_6800 | (3 << 16) | (r.uintLessThan(u32, 2) << 12) | (21 << 5) | 1; // ldr d1, [x21, x3{, lsl #3}]
            n += 1;
        }
        if (r.boolean()) {
            out[n] = 0x8b00_0000 | (2 << 16) | (22 << 5) | 9; // add x9, x22, x2
            out[n + 1] = 0xf940_0000 | (r.uintLessThan(u32, 64) << 10) | (9 << 5) | 6; // ldr x6, [x9, #imm]
            n += 2;
        }
        if (r.boolean()) {
            out[n] = 0xf820_6800 | (3 << 16) | (r.uintLessThan(u32, 2) << 12) | (21 << 5) | 5; // str x5, [x21, x3{, lsl #3}]
            n += 1;
        }
        if (r.boolean()) {
            const imm: u32 = if (r.boolean()) 8 else 0x1f8;
            out[n] = 0xf840_0400 | (imm << 12) | (22 << 5) | 7; // ldr x7, [x22], #8 or #-8
            n += 1;
        }
    }
    const steps = [_]u32{ 1, 2, 8, 24 };
    for ([_]u32{ 2, 3 }) |x| {
        const add_sub: u32 = if (r.boolean()) 0x9100_0000 else 0xd100_0000;
        out[n] = add_sub | (steps[r.uintLessThan(usize, steps.len)] << 10) | (x << 5) | x; // add/sub xN, xN, #step
        n += 1;
    }
    out[n] = 0xf100_0400; // subs x0, x0, #1
    n += 1;
    const back: u32 = @truncate((@as(u64, loop) -% @as(u64, n)) & 0x7ffff);
    out[n] = 0x5400_0001 | (back << 5); // b.ne loop
    return n + 1;
}
test "a64 jit mem: strided self-loop accesses (page windows)" {
    try kt.kind(.ldr64_r, genIvLoop, .{ .words = 1, .rounds = 400, .budget = 200_000, .seed = 5 });
    try kt.kind(.ldr64_r, genIvLoop, .{ .words = 1, .rounds = 400, .budget = 200_000, .seed = 6, .warm_tlb = true });
}

/// Strided self-loops at the edges of page windows: strides up to 2048
/// bytes and past it, either way, not powers of two; unaligned and vector
/// loads off a byte index (a group's span across a page end); a store pair
/// with writeback; SP as a base; a store into the read-only page; a base
/// that moves by a register or by loaded data (no window); a side exit with
/// accesses behind it; and, with `rwx_code`, stores into the loop's own
/// code page (decoded code: windows must leave them to the interpreter).
fn genIvEdge(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    var n: usize = 0;
    const counts = [_]u32{ 1, 2, 5, 9, 40, 300, 1100, 4000 };
    out[n] = 0xd280_0000 | (counts[r.uintLessThan(usize, counts.len)] << 5); // movz x0, #count
    n += 1;
    for ([_]u32{ 2, 3 }) |x| {
        const op: u32 = if (r.boolean()) 0xd280_0000 else 0x9280_0000; // movz / movn
        out[n] = op | (r.uintLessThan(u32, 512) << 5) | x;
        n += 1;
    }
    out[n] = 0xd280_0000 | (r.uintLessThan(u32, 24) << 5) | 9; // movz x9, #small
    n += 1;
    const loop = n;
    out[n] = 0xf862_7a85; // ldr x5, [x20, x2, lsl #3]
    n += 1;
    if (r.boolean()) {
        out[n] = 0xfc63_7aa1; // ldr d1, [x21, x3, lsl #3]
        n += 1;
    }
    if (r.boolean()) {
        out[n] = 0x8b02_02ca; // add x10, x22, x2
        out[n + 1] = 0xf840_0000 | (r.uintLessThan(u32, 512) << 12) | (10 << 5) | 6; // ldur x6, [x10, #simm9]
        n += 2;
    }
    if (r.boolean()) {
        out[n] = 0x8b03_028b; // add x11, x20, x3
        out[n + 1] = if (r.boolean()) 0x3dc0_0160 else 0x4c40_7162; // ldr q0, [x11] / ld1 {v2.16b}, [x11]
        n += 2;
    }
    if (r.boolean()) {
        const imm7: u32 = if (r.boolean()) 2 else 0x7e;
        out[n] = 0xa880_0000 | (imm7 << 15) | (6 << 10) | (21 << 5) | 5; // stp x5, x6, [x21], #16 or #-16
        n += 1;
    }
    if (r.boolean()) {
        out[n] = 0xf823_7be5; // str x5, [sp, x3, lsl #3]
        n += 1;
    }
    if (r.uintLessThan(u32, 8) == 0) {
        out[n] = 0xf822_7b05; // str x5, [x24, x2, lsl #3] (read-only page)
        n += 1;
    }
    if (r.boolean()) {
        out[n] = 0x927d_20ac; // and x12, x5, #0xff8
        out[n + 1] = 0xf86c_6a87; // ldr x7, [x20, x12]
        n += 2;
    }
    if (r.boolean()) {
        out[n] = 0xf840_8ec8; // ldr x8, [x22, #8]!
        n += 1;
    }
    if (r.uintLessThan(u32, 4) == 0) {
        out[n] = 0x3ca2_6ac0; // str q0, [x22, x2]
        n += 1;
    }
    if (r.uintLessThan(u32, 3) == 0) {
        out[n] = 0xb400_0005 | (256 << 5); // cbz x5, +1024: a side exit into the SVC behind the program
        out[n + 1] = 0xf862_7aae; // ldr x14, [x21, x2, lsl #3]
        n += 2;
    }
    if (r.uintLessThan(u32, 3) == 0) {
        out[n] = 0xb823_7a6d; // str w13, [x19, x3, lsl #2] (the code pages)
        n += 1;
    }
    const steps = [_]u32{ 1, 2, 3, 8, 24, 255, 256, 300 };
    for ([_]u32{ 2, 3 }) |x| {
        const add_sub: u32 = if (r.boolean()) 0x9100_0000 else 0xd100_0000;
        out[n] = add_sub | (steps[r.uintLessThan(usize, steps.len)] << 10) | (x << 5) | x; // add/sub xN, xN, #step
        n += 1;
    }
    if (r.uintLessThan(u32, 4) == 0) {
        out[n] = 0x8b09_0042; // add x2, x2, x9
        n += 1;
    }
    out[n] = 0xf100_0400; // subs x0, x0, #1
    n += 1;
    const back: u32 = @truncate((@as(u64, loop) -% @as(u64, n)) & 0x7ffff);
    out[n] = 0x5400_0001 | (back << 5); // b.ne loop
    return n + 1;
}
test "a64 jit mem: strided self-loops at the edges of page windows" {
    try kt.kind(.ldr64_r, genIvEdge, .{ .words = 1, .rounds = 500, .budget = 200_000, .seed = 11 });
    try kt.kind(.ldr64_r, genIvEdge, .{ .words = 1, .rounds = 500, .budget = 200_000, .seed = 12, .warm_tlb = true });
    try kt.kind(.ldr64_r, genIvEdge, .{ .words = 1, .rounds = 300, .budget = 200_000, .seed = 13, .rwx_code = true });
}

/// Self-loops whose index registers move by 64-bit and 32-bit
/// adds, shifted and LSR-shifted register adds, MOV and MOV W copies,
/// flag-setting adds, CSEL and loads into the index; address forms by
/// register (LSL, UXTW, SXTW), immediate off a computed base, post/pre
/// index, pairs, Q and B/H/S/D loads; side exits; stores into code pages;
/// sometimes an outer loop around it (region guest copies, chaining).
fn genIvMixed(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    var n: usize = 0;
    const counts = [_]u32{ 1, 2, 9, 40, 300, 700, 1100, 4000 };
    const outer = r.uintLessThan(u32, 3) == 0;
    out[n] = 0xd280_0000 | (counts[r.uintLessThan(usize, counts.len)] << 5); // movz x0, #count
    n += 1;
    if (outer) {
        out[n] = 0xd280_0000 | ((1 + r.uintLessThan(u32, 5)) << 5) | 15; // movz x15, #rounds
        n += 1;
    }
    for ([_]u32{ 2, 3 }) |x| {
        out[n] = switch (r.uintLessThan(u32, 4)) {
            0 => 0xd280_0000 | (r.uintLessThan(u32, 4096) << 5) | x, // movz xN
            1 => 0x9280_0000 | (r.uintLessThan(u32, 512) << 5) | x, // movn xN (negative)
            2 => 0x1280_0000 | (r.uintLessThan(u32, 64) << 5) | x, // movn wN: just below 2^32
            else => 0xd280_0000 | (r.uintLessThan(u32, 64) << 5) | x,
        };
        n += 1;
    }
    out[n] = 0xd280_0000 | ((1 + r.uintLessThan(u32, 40)) << 5) | 9; // movz x9, #small
    n += 1;
    const loop = n;
    const body = 2 + r.uintLessThan(u32, 7);
    for (0..body) |_| {
        switch (r.uintLessThan(u32, 30)) {
            0 => out[n] = 0xf862_7a85, // ldr x5, [x20, x2, lsl #3]
            1 => out[n] = 0xf862_6a85, // ldr x5, [x20, x2]
            2 => out[n] = 0xb862_5a85, // ldr w5, [x20, w2, uxtw #2]
            3 => out[n] = 0xf862_da85, // ldr x5, [x20, w2, sxtw #3]
            4 => out[n] = 0x3862_6a85, // ldrb w5, [x20, x2]
            5 => out[n] = 0x7862_7a85, // ldrh w5, [x20, x2, lsl #1]
            6 => out[n] = 0xbc63_7aa1, // ldr s1, [x21, x3, lsl #2]
            7 => out[n] = 0xfc63_6aa1, // ldr d1, [x21, x3]
            8 => out[n] = 0x3ce2_6a80, // ldr q0, [x20, x2]
            9 => out[n] = 0xa8c1_1aa5 | (if (r.boolean()) @as(u32, 0) else @as(u32, 0x7d << 15) ^ (0x01 << 15)), // ldp x5, x6, [x21], #16 / #-16
            10 => out[n] = 0xa9bf_1ac5 | (if (r.boolean()) @as(u32, 0) else @as(u32, 0x03 << 15) ^ (0x7f << 15)), // stp x5, x6, [x22, #-16]! / #+16
            11 => out[n] = 0xf840_86c7, // ldr x7, [x22], #8
            12 => out[n] = 0xf85f_86c7, // ldr x7, [x22], #-8
            13 => out[n] = 0xf823_7be5, // str x5, [sp, x3, lsl #3]
            14 => out[n] = 0x3822_6aa5, // strb w5, [x21, x2]
            15 => out[n] = 0xb823_7aa5, // str w5, [x21, x3, lsl #2]
            16 => out[n] = 0xb823_7a65, // str w5, [x19, x3, lsl #2] (code pages)
            17 => out[n] = 0x1100_0000 | ((1 + r.uintLessThan(u32, 16)) << 10) | (2 << 5) | 2, // add w2, w2, #k
            18 => out[n] = 0x8b09_0042 | (if (r.boolean()) @as(u32, 1 << 22) | (1 << 10) else @as(u32, 2 << 10)), // add x2, x2, x9, lsr #1 / lsl #2
            19 => out[n] = 0x0b09_0063, // add w3, w3, w9
            20 => out[n] = 0xaa02_03ea, // mov x10, x2
            21 => out[n] = 0x2a02_03ea, // mov w10, w2
            22 => out[n] = 0xf940_0000 | (r.uintLessThan(u32, 8) << 10) | (10 << 5) | 6, // ldr x6, [x10, #imm*8]
            23 => out[n] = 0x8b02_0e8a, // add x10, x20, x2, lsl #3
            24 => out[n] = 0xb100_0442, // adds x2, x2, #1
            25 => out[n] = 0x9a83_1042, // csel x2, x2, x3, ne
            26 => out[n] = 0xb400_0005 | (200 << 5), // cbz x5, side exit far ahead (SVC)
            27 => out[n] = 0xcb03_0042, // sub x2, x2, x3
            28 => out[n] = 0x8b03_0e8b, // add x11, x20, x3, lsl #3
            else => out[n] = 0xd100_0000 | ((1 + r.uintLessThan(u32, 300)) << 10) | (3 << 5) | 3, // sub x3, x3, #k
        }
        n += 1;
    }
    const steps = [_]u32{ 1, 2, 3, 8, 24, 255, 256, 300 };
    for ([_]u32{ 2, 3 }) |x| {
        if (r.uintLessThan(u32, 5) == 0) continue;
        const add_sub: u32 = if (r.boolean()) 0x9100_0000 else 0xd100_0000;
        out[n] = add_sub | (steps[r.uintLessThan(usize, steps.len)] << 10) | (x << 5) | x; // add/sub xN, xN, #step
        n += 1;
    }
    out[n] = 0xf100_0400; // subs x0, x0, #1
    n += 1;
    var back: u32 = @truncate((@as(u64, loop) -% @as(u64, n)) & 0x7ffff);
    out[n] = 0x5400_0001 | (back << 5); // b.ne loop
    n += 1;
    if (outer) {
        out[n] = 0xd280_0000 | (counts[r.uintLessThan(usize, counts.len)] << 5); // movz x0, #count
        out[n + 1] = 0xf100_05ef; // subs x15, x15, #1
        n += 2;
        back = @truncate((@as(u64, loop) -% @as(u64, n)) & 0x7ffff);
        out[n] = 0x5400_0001 | (back << 5); // b.ne loop
        n += 1;
    }
    return n;
}
test "a64 jit mem: page windows under index updates they must not model, address forms, side exits and outer loops" {
    var seed: u64 = 100;
    while (seed < 106) : (seed += 1) {
        try kt.kind(.ldr64_r, genIvMixed, .{ .words = 1, .rounds = 400, .budget = 300_000, .seed = seed, .warm_tlb = seed & 1 == 0, .rwx_code = seed % 3 == 0, .translated = false });
    }
}

/// Multi-block frame-scoped SP guard + acyclic/cyclic dominator hoisting +
/// `is_reg` delta coalescing differential stress test:
/// - prologue allocates a stack frame (`sub sp, sp, #frame` or pre-index `stp`)
/// - diamond branches & inner loop read/write `[sp + off]` (up to >1 KiB spans),
///   invariant struct pointer `[x20 + off]` (mixed R+W), and strided `[x20, x2, lsl #3]`
/// - epilogue restores via `add sp, sp, #frame` or post-index `ldp ..., [sp], #frame`.
fn genFrameAndDomHoist(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    var n: usize = 0;
    const frame_sizes = [_]u32{ 0x40, 0x80, 0x200, 0x600 };
    const frame = frame_sizes[r.uintLessThan(usize, frame_sizes.len)];
    const pre_stp = frame <= 0x80 and r.boolean();
    const post_ldp = frame <= 0x80 and r.boolean();

    out[n] = 0xd280_0000 | ((2 + r.uintLessThan(u32, 6)) << 5); // movz x0, #outer_iters
    n += 1;
    const outer_loop = n;

    // Prologue: allocate frame on SP and spill
    if (pre_stp) {
        const imm7: u32 = @truncate(@as(u64, @bitCast(-@as(i64, frame >> 3))) & 0x7f);
        out[n] = 0xa980_0000 | (imm7 << 15) | (30 << 10) | (31 << 5) | 29; // stp x29, x30, [sp, #-frame]!
        n += 1;
    } else {
        out[n] = 0xd100_0000 | ((frame & 0xfff) << 10) | (31 << 5) | 31; // sub sp, sp, #frame
        n += 1;
    }
    out[n] = 0xf900_0000 | ((2) << 10) | (31 << 5) | 5; // str x5, [sp, #16]
    out[n + 1] = 0xf940_0000 | ((1) << 10) | (20 << 5) | 6; // ldr x6, [x20, #8]
    out[n + 2] = 0x3700_0006 | (4 << 5); // tbnz w6, #0, +4 insns (diamond else)
    n += 3;

    // Diamond then-branch: write SP high slot & x20 write
    const hi_slot: u32 = (frame - 16) >> 3;
    out[n] = 0xf900_0000 | (hi_slot << 10) | (31 << 5) | 6; // str x6, [sp, #(frame-16)]
    out[n + 1] = 0xf900_0000 | ((3) << 10) | (20 << 5) | 5; // str x5, [x20, #24]
    out[n + 2] = 0x1400_0003; // b +3 (join)
    n += 3;

    // Diamond else-branch: read SP + write x20
    out[n] = 0xf940_0000 | (hi_slot << 10) | (31 << 5) | 7; // ldr x7, [sp, #(frame-16)]
    out[n + 1] = 0xf900_0000 | ((4) << 10) | (20 << 5) | 7; // str x7, [x20, #32]
    n += 2;

    // Join block: read SP + `is_reg` delta coalescing on `[x20, x2, lsl #3]`
    out[n] = 0xd280_0000 | (r.uintLessThan(u32, 16) << 5) | 2; // movz x2, #idx
    out[n + 1] = 0xf862_7a88; // ldr x8, [x20, x2, lsl #3]
    out[n + 2] = 0x9100_0442; // add x2, x2, #1
    out[n + 3] = 0xf862_7a89; // ldr x9, [x20, x2, lsl #3]
    out[n + 4] = 0xf940_0000 | ((2) << 10) | (31 << 5) | 10; // ldr x10, [sp, #16]
    out[n + 5] = 0x8b09_0105; // add x5, x8, x9
    out[n + 6] = 0x8b0a_00a5; // add x5, x5, x10
    n += 7;

    // Epilogue: restore SP
    if (post_ldp) {
        const imm7: u32 = (frame >> 3) & 0x7f;
        out[n] = 0xa8c0_0000 | (imm7 << 15) | (30 << 10) | (31 << 5) | 29; // ldp x29, x30, [sp], #frame
        n += 1;
    } else {
        out[n] = 0xf940_0000 | (hi_slot << 10) | (31 << 5) | 11; // ldr x11, [sp, #(frame-16)]
        out[n + 1] = 0x9100_0000 | ((frame & 0xfff) << 10) | (31 << 5) | 31; // add sp, sp, #frame
        n += 2;
    }

    out[n] = 0xf100_0400; // subs x0, x0, #1
    n += 1;
    const back: u32 = @truncate((@as(u64, outer_loop) -% @as(u64, n)) & 0x7ffff);
    out[n] = 0x5400_0001 | (back << 5); // b.ne outer_loop
    return n + 1;
}

test "a64 jit mem: frame-scoped SP guard, acyclic/cyclic dominator hoist, and exact is_reg delta coalescing" {
    try kt.kind(.ldr64_i, genFrameAndDomHoist, .{ .words = 1, .rounds = 200, .budget = 200_000, .seed = 71, .translated = false });
    try kt.kind(.ldr64_i, genFrameAndDomHoist, .{ .words = 1, .rounds = 200, .budget = 200_000, .seed = 72, .warm_tlb = true, .translated = false });
}
