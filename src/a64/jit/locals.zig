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
const jit = @import("emit.zig");
const Emit = jit.Emit;
const Use = jit.Use;
const W = jc.W;

pub const invalid: u16 = 0xffff;
pub const max_vloc: usize = cm.max_vloc;

const v128_t: u8 = 0x7b;
const f64_t: u8 = 0x7c;
const f32_t: u8 = 0x7d;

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
    map: [max_vloc]u16 = undefined,

    fn assign(self: *LocalMap, vloc: u32, next: *u16) void {
        self.map[vloc] = next.*;
        next.* += 1;
    }

    fn assignRange(self: *LocalMap, base: u32, count: usize, next: *u16) void {
        for (0..count) |i| self.assign(base + @as(u32, @intCast(i)), next);
    }

    /// Populate dense local indices for a function body from its `use` and
    /// `spec`. Parameters 0..3 and core locals 4..7 stay identity mapped;
    /// region locals 8..11 are allocated only when `spec.need_region` holds.
    pub fn build(self: *LocalMap, use: Use, spec: Spec) void {
        for (0..max_vloc) |i| self.map[i] = invalid;

        const x_live = use.read | use.write;
        const v_live = use.vread | use.vwrite;
        const v_used = v_live != 0;
        std.debug.assert((spec.d_only & spec.s_only) == 0);
        const d_live = if (spec.simd) (v_live & spec.d_only) else 0;
        const s_live = if (spec.simd) (v_live & spec.s_only) else 0;
        const v_vec_live = if (spec.simd) (v_live & ~(spec.d_only | spec.s_only)) else 0;
        const v_vec_used = v_vec_live != 0;

        // Params 0..3 and core locals 4..7 (always i64).
        for (0..8) |i| self.map[i] = @intCast(i);
        var next: u16 = 8;

        // ---- Group 0: i64 -------------------------------------------------
        if (spec.need_region) self.assignRange(cm.l_region, jc.n_region_locals, &next);
        if (spec.need_flags) self.assign(cm.l_nzcv, &next);
        if (spec.need_tpidr) self.assign(cm.l_tpidr, &next);

        for (0..32) |s| {
            if (x_live & (@as(u32, 1) << @intCast(s)) != 0) {
                self.assign(cm.local(@intCast(s)), &next);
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
        if (spec.n_t > 0) self.assignRange(cm.l_t, spec.n_t, &next);
        if (spec.need_flags and spec.need_alu) self.assignRange(cm.l_alu, cm.n_alu, &next);
        if (!spec.mem32) {
            if (spec.n_mem > 0) self.assignRange(cm.l_mem, spec.n_mem, &next);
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
            self.assignRange(cm.l_segx, cm.n_segx, &next);
        }
        if (spec.n_ir64 > 0) self.assignRange(cm.l_ir64, spec.n_ir64, &next);
        self.n_ir64 = spec.n_ir64;
        self.n_i64 = next - 4;

        // ---- Group 1: i32 -------------------------------------------------
        const start_i32 = next;
        if (spec.mem32) {
            self.assign(cm.l_x32, &next);
            self.assign(cm.l_cpu32, &next);
            self.assign(cm.l_irq32, &next);
            self.assign(cm.l_e32, &next);
            if (spec.need_perm) self.assign(cm.l_perm32, &next);
            if (spec.n_mem > 0) self.assignRange(cm.l_mem32, spec.n_mem, &next);
            if (spec.need_hoist) self.assignRange(cm.l_hoist32, cm.n_hoist, &next);
            if (spec.has_self_loop and spec.need_iv) self.assignRange(cm.l_iv32, 6, &next);
        }
        if (spec.simd and v_vec_used and spec.need_w) self.assignRange(cm.l_w, cm.n_w, &next);
        if (spec.simd and ((d_live | s_live) & use.vwrite) != 0) self.assign(cm.l_dw, &next);
        if (spec.n_ir32 > 0) self.assignRange(cm.l_ir32, spec.n_ir32, &next);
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
                for (0..32) |n| {
                    if (v_vec_live & (@as(u32, 1) << @intCast(n)) != 0) {
                        self.assign(cm.vloc(@intCast(n)), &next);
                    }
                }
            }
            if (spec.n_q > 0) self.assignRange(cm.l_q, spec.n_q, &next);
            if (v_vec_used and spec.fp_has_vec and spec.fp_level == 1) self.assignRange(cm.l_fpk, 3, &next);
            if (v_vec_used and spec.fp_has_vec and spec.fp_level >= 1) self.assignRange(cm.l_seg, cm.n_seg, &next);
        }
        self.n_v128 = next - start_v128;

        self.active = true;
    }

    /// Emit compact Wasm local group declarations (only non-empty groups).
    pub fn emitDecl(self: *const LocalMap, e: *Emit) void {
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
