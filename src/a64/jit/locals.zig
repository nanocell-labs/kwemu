// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Dense typed Wasm local allocator for the A64 JIT.
//!
//! Translates the fixed virtual local IDs in `common.zig` (register slots,
//! scratch ranges, native `mem32` i32 pointers, and Flat IR typed temp pools)
//! into contiguous Wasm locals grouped by exact value type (`i64`, `i32`,
//! `f64`, `f32`, `v128`). Unused X/V registers and unused type groups are
//! never declared.

const std = @import("std");
const ops = @import("../ops.zig");
const jc = @import("../../emu/jitcore.zig");
const cm = @import("common.zig");
const ir_mod = @import("ir.zig");
const jit = @import("emit.zig");
const Emit = jit.Emit;
const Use = jit.Use;
const W = jc.W;

pub const invalid: u16 = 0xffff;
pub const max_vloc: usize = cm.max_vloc;

/// Virtual local ID of V register `n` (`v0..v31`) with SIMD enabled.
pub inline fn vregLoc(n: u8) u32 {
    return cm.vloc(n);
}

/// Byte offset of V register `n` (`v0..v31`) from `x = &regs.x`.
pub inline fn vOff(n: u8) u64 {
    return cm.off(ops.v0_slot + 2 * n);
}

const v128_t: u8 = 0x7b;
const f64_t: u8 = 0x7c;
const f32_t: u8 = 0x7d;

/// Type-bucketed free-list slot colorer (`i64`, `i32`, `f64`, `f32`, `v128`).
/// Driven by `ir.zig`'s `TombBits` last-use flags so dead temporary locals are
/// recycled immediately into the lowest free slot (`@ctz`), minimizing peak
/// declared locals and keeping indices compact for LEB128 & Cranelift SSA.
pub const FreeLocals = struct {
    free_i64: u16 = 0,
    free_i32: u16 = 0,
    free_f64: u8 = 0,
    free_f32: u8 = 0,
    free_v128: u8 = 0,
    peak_i64: u8 = 0,
    peak_i32: u8 = 0,
    peak_f64: u8 = 0,
    peak_f32: u8 = 0,
    peak_v128: u8 = 0,

    pub fn init(cap64: u8, cap32: u8, capf64: u8, capf32: u8, capv128: u8) FreeLocals {
        return .{
            .free_i64 = mask16(cap64),
            .free_i32 = mask16(cap32),
            .free_f64 = mask8(capf64),
            .free_f32 = mask8(capf32),
            .free_v128 = mask8(capv128),
        };
    }

    inline fn mask16(cap: u8) u16 {
        if (cap == 0) return 0;
        if (cap >= 16) return 0xffff;
        return @intCast((@as(u32, 1) << @as(u5, @intCast(cap))) - 1);
    }

    inline fn mask8(cap: u8) u8 {
        if (cap == 0) return 0;
        if (cap >= 8) return 0xff;
        return @intCast((@as(u16, 1) << @as(u4, @intCast(cap))) - 1);
    }

    /// Allocate the lowest-numbered free temp local for `ty`, or `null` if exhausted.
    pub fn alloc(self: *FreeLocals, ty: ir_mod.Ty) ?u32 {
        switch (ty) {
            .i64 => {
                if (self.free_i64 == 0) return null;
                const bit: u4 = @intCast(@ctz(self.free_i64));
                self.free_i64 &= ~(@as(u16, 1) << bit);
                const need: u8 = @as(u8, bit) + 1;
                if (need > self.peak_i64) self.peak_i64 = need;
                return cm.l_ir64 + bit;
            },
            .i32 => {
                if (self.free_i32 == 0) return null;
                const bit: u4 = @intCast(@ctz(self.free_i32));
                self.free_i32 &= ~(@as(u16, 1) << bit);
                const need: u8 = @as(u8, bit) + 1;
                if (need > self.peak_i32) self.peak_i32 = need;
                return cm.l_ir32 + bit;
            },
            .f64 => {
                if (self.free_f64 == 0) return null;
                const bit: u3 = @intCast(@ctz(self.free_f64));
                self.free_f64 &= ~(@as(u8, 1) << bit);
                const need: u8 = @as(u8, bit) + 1;
                if (need > self.peak_f64) self.peak_f64 = need;
                return cm.l_irf64 + bit;
            },
            .f32 => {
                if (self.free_f32 == 0) return null;
                const bit: u3 = @intCast(@ctz(self.free_f32));
                self.free_f32 &= ~(@as(u8, 1) << bit);
                const need: u8 = @as(u8, bit) + 1;
                if (need > self.peak_f32) self.peak_f32 = need;
                return cm.l_irf32 + bit;
            },
            .v128 => {
                if (self.free_v128 == 0) return null;
                const bit: u3 = @intCast(@ctz(self.free_v128));
                self.free_v128 &= ~(@as(u8, 1) << bit);
                const need: u8 = @as(u8, bit) + 1;
                if (need > self.peak_v128) self.peak_v128 = need;
                return cm.l_q + bit;
            },
            else => unreachable,
        }
    }

    /// Return a dead IR temp local to its type bucket immediately.
    pub fn free(self: *FreeLocals, vloc: u32) void {
        if (vloc >= cm.l_ir64 and vloc < cm.l_ir64 + cm.n_ir64) {
            self.free_i64 |= @as(u16, 1) << @intCast(vloc - cm.l_ir64);
        } else if (vloc >= cm.l_ir32 and vloc < cm.l_ir32 + cm.n_ir32) {
            self.free_i32 |= @as(u16, 1) << @intCast(vloc - cm.l_ir32);
        } else if (vloc >= cm.l_irf64 and vloc < cm.l_irf64 + cm.n_irf64) {
            self.free_f64 |= @as(u8, 1) << @intCast(vloc - cm.l_irf64);
        } else if (vloc >= cm.l_irf32 and vloc < cm.l_irf32 + cm.n_irf32) {
            self.free_f32 |= @as(u8, 1) << @intCast(vloc - cm.l_irf32);
        } else if (vloc >= cm.l_q and vloc < cm.l_q + cm.n_q) {
            self.free_v128 |= @as(u8, 1) << @intCast(vloc - cm.l_q);
        }
    }
};

/// IR-derived local packing & dead-scratch hints populated by `lower.planSingle`
/// / `lower.planRegion` immediately before `LocalMap.build`.
pub const PlanHints = struct {
    active: bool = false,
    need_alu: bool = true,
    need_t: bool = true,
    gpr_freq: [32]u16 = .{0} ** 32,

    pub fn reset(self: *PlanHints) void {
        self.active = false;
        self.need_alu = false;
        self.need_t = false;
        for (0..32) |i| self.gpr_freq[i] = 0;
    }
};

pub const Spec = struct {
    mem32: bool,
    need_perm: bool = false,
    simd: bool,
    need_region: bool = true,
    need_flags: bool,
    need_alu: bool = true,
    need_tpidr: bool,
    has_self_loop: bool,
    need_iv: bool = true,
    need_hoist: bool = true,
    n_t: u8 = cm.n_t,
    n_mem: u8 = cm.n_mem,
    need_u: bool = true,
    need_w: bool = true,
    n_q: u8 = cm.n_q,
    fp_level: u8,
    fp_has_vec: bool,
    d_only: u32 = 0,
    s_only: u32 = 0,
    n_ir64: u8 = 0,
    n_ir32: u8 = 0,
    n_irf64: u8 = 0,
    n_irf32: u8 = 0,
};

/// Per-function virtual-to-dense Wasm local map. `map` is left `undefined`
/// until `build` fills it in place (avoiding large by-value initialisers on
/// wasm64 that lower to `memcpy`/`memset`).
pub const LocalMap = struct {
    active: bool = false,
    n_i64: u16 = 0,
    n_i32: u16 = 0,
    n_f64: u16 = 0,
    n_f32: u16 = 0,
    n_v128: u16 = 0,
    n_ir64: u8 = 0,
    n_ir32: u8 = 0,
    /// Cross-cluster v2 `v0..v7` `v128` Reg-ABI parameter bitmask (`KV = @popCount`).
    /// Non-zero only for v2 clusters receiving live `v128` params `4..4+KV-1`.
    v2_param_vmask: u8 = 0,
    /// Cross-cluster v2 `v0..v7` mask forced to full `v128` locals (union of
    /// `v2_param_vmask` and outgoing targets' `v2_param_vmask`) so `transferV2`
    /// passes `v128` locals directly without `f64`/`f32` re-boxing or memory loads.
    v2_force_v128: u8 = 0,
    hints: PlanHints = .{},
    map: [max_vloc]u16 = undefined,

    fn assign(self: *LocalMap, vloc_id: u32, next: *u16) void {
        self.map[vloc_id] = next.*;
        next.* += 1;
    }

    fn assignRange(self: *LocalMap, base: u32, count: usize, next: *u16) void {
        for (0..count) |i| self.assign(base + @as(u32, @intCast(i)), next);
    }

    /// Populate dense local indices for a function body from its `use` and
    /// `spec`. Parameters 0..3 stay identity mapped; any v2 `v128` Reg-ABI
    /// params occupy `4..4+KV-1`, followed by core locals 4..7 and region locals.
    pub fn build(self: *LocalMap, use: Use, spec: Spec) void {
        for (0..max_vloc) |i| self.map[i] = invalid;

        const pvm: u32 = if (spec.simd) self.v2_param_vmask else 0;
        const fv128: u32 = if (spec.simd) (pvm | @as(u32, self.v2_force_v128)) else 0;
        const kv: u16 = @popCount(pvm);
        const eff_d_only: u32 = spec.d_only & ~fv128;
        const eff_s_only: u32 = spec.s_only & ~fv128;
        const forced_scalar = ((spec.d_only | spec.s_only) & fv128) != 0;

        const x_live = use.read | use.write;
        const v_live = use.vread | use.vwrite | pvm;
        const v_used = v_live != 0;
        std.debug.assert((eff_d_only & eff_s_only) == 0);
        const d_live = if (spec.simd) (v_live & eff_d_only) else 0;
        const s_live = if (spec.simd) (v_live & eff_s_only) else 0;
        const v_vec_live = if (spec.simd) (v_live & ~(eff_d_only | eff_s_only)) else 0;
        const v_vec_used = v_vec_live != 0;

        // Params 0..3: (x, cpu, irqp, jl)
        for (0..4) |i| self.map[i] = @intCast(i);
        // Optional v2 cross-cluster `v128` Reg-ABI params 4..4+kv-1
        var pidx: u16 = 4;
        if (pvm != 0) {
            for (0..8) |n| {
                if (pvm & (@as(u32, 1) << @intCast(n)) != 0) {
                    self.map[cm.vloc(@intCast(n))] = pidx;
                    pidx += 1;
                }
            }
        }
        var next: u16 = 4 + kv;
        // Core locals 4..7 (l_npc, l_code, l_va, l_e; always i64).
        self.assignRange(4, 4, &next);

        // ---- Group 0: i64 -------------------------------------------------
        // Pack hottest guest GPRs first into compact low indices (< 16) when
        // IR planning supplied exact GPR access frequencies, followed by
        // l_ir64 temps, l_nzcv, l_region, and cold scratch ranges.
        const use_hints = self.hints.active;
        const alloc_alu = spec.need_flags and spec.need_alu and (!use_hints or spec.has_self_loop or self.hints.need_alu);
        const alloc_n_t: u8 = if (use_hints and !spec.has_self_loop and !self.hints.need_t and spec.n_t == 1) 0 else spec.n_t;

        if (use_hints) {
            var order: [32]u8 = undefined;
            var cnt: usize = 0;
            for (0..32) |s| {
                if (x_live & (@as(u32, 1) << @intCast(s)) != 0) {
                    order[cnt] = @intCast(s);
                    cnt += 1;
                }
            }
            // Stable insertion sort descending by `gpr_freq` (hottest GPRs get indices 8..15!).
            var i: usize = 1;
            while (i < cnt) : (i += 1) {
                const key = order[i];
                const kf = self.hints.gpr_freq[key];
                var j = i;
                while (j > 0 and self.hints.gpr_freq[order[j - 1]] < kf) : (j -= 1) {
                    order[j] = order[j - 1];
                }
                order[j] = key;
            }
            for (order[0..cnt]) |s| self.assign(cm.local(s), &next);
            if (spec.n_ir64 > 0) self.assignRange(cm.l_ir64, spec.n_ir64, &next);
            if (spec.need_flags) self.assign(cm.l_nzcv, &next);
            if (spec.need_region) self.assignRange(cm.l_region, jc.n_region_locals, &next);
            if (spec.need_tpidr) self.assign(cm.l_tpidr, &next);
        } else {
            if (spec.need_region) self.assignRange(cm.l_region, jc.n_region_locals, &next);
            if (spec.need_flags) self.assign(cm.l_nzcv, &next);
            if (spec.need_tpidr) self.assign(cm.l_tpidr, &next);
            for (0..32) |s| {
                if (x_live & (@as(u32, 1) << @intCast(s)) != 0) {
                    self.assign(cm.local(@intCast(s)), &next);
                }
            }
        }
        if (!spec.simd and v_used) {
            for (0..32) |n| {
                if (v_live & (@as(u32, 1) << @intCast(n)) != 0) {
                    const lo = cm.local(ops.v0_slot + @as(u8, @intCast(2 * n)));
                    self.assign(lo, &next);
                    self.assign(lo + 1, &next);
                }
            }
        }
        if (alloc_n_t > 0) self.assignRange(cm.l_t, alloc_n_t, &next);
        if (alloc_alu) self.assignRange(cm.l_alu, cm.n_alu, &next);
        if (!spec.mem32) {
            // `atomic.emitLlscTail` stores its host address in `cm.l_mem` (`l_host`)
            // on `!mem32` targets; `emit.zig` marks LL/SC blocks with `n_t >= 5` and
            // both `hints.need_alu` and `hints.need_t` even when `n_mem == 0`.
            const alloc_n_mem: u8 = if (spec.n_mem == 0 and spec.n_t >= 5 and self.hints.need_alu and self.hints.need_t) 1 else spec.n_mem;
            if (alloc_n_mem > 0) self.assignRange(cm.l_mem, alloc_n_mem, &next);
            if (spec.need_hoist) self.assignRange(cm.l_hoist, cm.n_hoist, &next);
        }
        if (spec.simd and v_vec_used) self.assign(cm.l_vtmp, &next);
        if (v_used and spec.need_u) self.assignRange(cm.l_u, cm.n_u, &next);
        if (spec.has_self_loop and spec.need_iv) {
            if (!spec.mem32) self.assignRange(cm.l_iv, 6, &next);
            self.assign(cm.l_iv + 6, &next); // l_iv_cnt
            self.assign(cm.l_fill, &next);
            self.assign(cm.l_fill_va, &next);
        }
        if (spec.simd and spec.fp_has_vec and spec.fp_level >= 1) {
            const need_segx: usize = @min(cm.n_segx, @as(usize, @popCount(use.write)) + @intFromBool(spec.need_flags));
            if (need_segx > 0) self.assignRange(cm.l_segx, need_segx, &next);
        }
        if (!use_hints and spec.n_ir64 > 0) self.assignRange(cm.l_ir64, spec.n_ir64, &next);
        self.n_ir64 = spec.n_ir64;
        self.n_i64 = next - (4 + kv);
        self.hints.active = false;

        // ---- Group 1: i32 -------------------------------------------------
        const start_i32 = next;
        if (spec.mem32) {
            self.assign(cm.l_x32, &next);
            self.assign(cm.l_cpu32, &next);
            self.assign(cm.l_irq32, &next);
            self.assign(cm.l_e32, &next);
            if (spec.need_perm) self.assign(cm.l_perm32, &next);
        }
        if (spec.n_ir32 > 0) self.assignRange(cm.l_ir32, spec.n_ir32, &next);
        if (spec.mem32) {
            if (spec.n_mem > 0) self.assignRange(cm.l_mem32, spec.n_mem, &next);
            if (spec.need_hoist) self.assignRange(cm.l_hoist32, cm.n_hoist, &next);
            if (spec.has_self_loop and spec.need_iv) self.assignRange(cm.l_iv32, 6, &next);
        }
        if (spec.simd and v_vec_used and spec.need_w) self.assignRange(cm.l_w, cm.n_w, &next);
        if (spec.simd and ((d_live | s_live) & use.vwrite) != 0) self.assign(cm.l_dw, &next);
        self.n_ir32 = spec.n_ir32;
        self.n_i32 = next - start_i32;

        // ---- Group 2: f64 -------------------------------------------------
        const start_f64 = next;
        if (d_live != 0) {
            for (0..32) |n| {
                if (d_live & (@as(u32, 1) << @intCast(n)) != 0) {
                    self.assign(cm.vloc(@intCast(n)), &next);
                }
            }
            if (spec.n_irf64 > 0) self.assignRange(cm.l_irf64, spec.n_irf64, &next);
        } else if (spec.n_irf64 > 0) {
            self.assignRange(cm.l_irf64, spec.n_irf64, &next);
        }
        self.n_f64 = next - start_f64;

        // ---- Group 3: f32 -------------------------------------------------
        const start_f32 = next;
        if (s_live != 0) {
            for (0..32) |n| {
                if (s_live & (@as(u32, 1) << @intCast(n)) != 0) {
                    self.assign(cm.vloc(@intCast(n)), &next);
                }
            }
        }
        if (spec.n_irf32 > 0) self.assignRange(cm.l_irf32, spec.n_irf32, &next);
        self.n_f32 = next - start_f32;

        // ---- Group 4: v128 ------------------------------------------------
        const start_v128 = next;
        if (spec.simd) {
            if (v_vec_used) {
                const v_vec_local = v_vec_live & ~pvm;
                for (0..32) |n| {
                    if (v_vec_local & (@as(u32, 1) << @intCast(n)) != 0) {
                        self.assign(cm.vloc(@intCast(n)), &next);
                    }
                }
            }
            const eff_n_q: u8 = if (forced_scalar) @max(spec.n_q, 2) else spec.n_q;
            if (eff_n_q > 0) self.assignRange(cm.l_q, eff_n_q, &next);
            if (v_vec_used and spec.fp_has_vec and spec.fp_level == 1) self.assignRange(cm.l_fpk, 3, &next);
            if (v_vec_used and spec.fp_has_vec and spec.fp_level >= 1) {
                // Only declare min/max (0..1), the actual written vector save slots (2..2+w),
                // and the top two cached-constant slots (`l_seg_neg1`, `l_seg_bc`), eliminating
                // up to 16 unused v128 locals per FP/SIMD function!
                const seg_w: usize = @min(cm.n_seg - 2, @as(usize, @popCount(v_vec_live & use.vwrite)));
                const low_cnt: usize = 2 + seg_w;
                self.assignRange(cm.l_seg, low_cnt, &next);
                if (low_cnt <= cm.n_seg - 2) self.assign(cm.l_seg + cm.n_seg - 2, &next);
                if (low_cnt <= cm.n_seg - 1) self.assign(cm.l_seg + cm.n_seg - 1, &next);
            }
        }
        self.n_v128 = next - start_v128;

        self.active = true;
    }

    /// Emit compact Wasm local group declarations (only non-empty groups).
    pub fn emitDecl(self: *const LocalMap, e: *Emit) void {
        const fv128: u32 = if (e.simd) (@as(u32, self.v2_param_vmask) | @as(u32, self.v2_force_v128)) else 0;
        if (fv128 != 0) {
            e.x.d_only &= ~fv128;
            e.x.s_only &= ~fv128;
        }
        e.x.lm.v2_param_vmask = 0;
        e.x.lm.v2_force_v128 = 0;

        var ng: u8 = 0;
        if (self.n_i64 > 0) ng += 1;
        if (self.n_i32 > 0) ng += 1;
        if (self.n_f64 > 0) ng += 1;
        if (self.n_f32 > 0) ng += 1;
        if (self.n_v128 > 0) ng += 1;
        e.op(ng);
        if (self.n_i64 > 0) {
            e.uleb(self.n_i64);
            e.op(W.i64_t);
        }
        if (self.n_i32 > 0) {
            e.uleb(self.n_i32);
            e.op(W.i32_t);
        }
        if (self.n_f64 > 0) {
            e.uleb(self.n_f64);
            e.op(f64_t);
        }
        if (self.n_f32 > 0) {
            e.uleb(self.n_f32);
            e.op(f32_t);
        }
        if (self.n_v128 > 0) {
            e.uleb(self.n_v128);
            e.op(v128_t);
        }
    }

    /// Translate a virtual local ID to its dense Wasm local index.
    pub inline fn resolve(self: *const LocalMap, vloc: u32) u32 {
        if (!self.active) return vloc;
        std.debug.assert(vloc < max_vloc);
        const mapped = self.map[vloc];
        std.debug.assert(mapped != invalid);
        return mapped;
    }
};
