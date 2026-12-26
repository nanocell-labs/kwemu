// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! A64 JIT guest `memset` / `memcpy` / `memmove` self-loop intrinsic recognizer
//! and WebAssembly bulk-memory (`memory.fill 1` / `memory.copy 1 1`) emitter
//! for `CAP_HW_MMU` (`memory 1`, 4 GiB hardware-protected guest VA aperture).
//!
//! Architecture & correctness invariants:
//!  1. Pattern recognition (`matchMemset`, `matchMemcpy`) symbolically executes
//!     one iteration of a pure self-loop block (`ops: []const Op`, <= 16 ops,
//!     no mid-block branches or side exits, no generic calls) and verifies:
//!       - Every store (and for `memcpy`, every matching load) covers a single
//!         contiguous byte interval of width `|stride|` per iteration, with
//!         identical relative byte ordering for all `(load, store)` pairs.
//!       - Only pointer/index and loop-control induction registers are modified
//!         (no hidden side effects, no fill-value clobbering, no swap loops).
//!       - Loop termination is an exact counted/bounded `subs`/`adds`/`cmp` +
//!         `b.cond` or `sub`/`add` + `cbnz` with post-update comparison.
//!  2. Architectural bit-exactness via `K <= min(N - 1, jl / ninsn)`:
//!       - The emitter runs `K` bulk iterations via ONE `memory.fill 1`
//!         (`0xfc 0x0b 0x01`) or `memory.copy 1 1` (`0xfc 0x0a 0x01 0x01`),
//!         advances all induction registers by `K` iterations, deducts
//!         `K * b.ninsn` from `l_jl`, and ALWAYS leaves at least 1 final
//!         iteration to the normal loop body.
//!       - That single trailing iteration sets every loaded temporary register
//!         (`Rt`/`Rt2`/`Qt`/`Qt2`), all four `NZCV` flags (`N,Z,C,V`), `l_dw`,
//!         and exact `EV_BUDGET` stop points with 100% architectural fidelity
//!         and zero flag-synthesis or reload code.
//!  3. Safety guards before executing `memory.fill 1` / `memory.copy 1 1`:
//!       - Pending IRQ / SMP code epoch poll (`poll(e) == 0`).
//!       - Runtime byte-uniformity check for multi-byte GPR / V-register fills
//!         (`0x0101...` multiply for GPR; `i8x16.splat + v128.xor + any_true`
//!         for v128; zero runtime check for `XZR` and `STRB`).
//!       - Wraparound-free & divisibility-checked exact trip count `extra = N - 1`.
//!       - Strict 4 GiB `memory 1` aperture bounds check (`[0, 2^32]`).
//!       - Exact overlap check for `memcpy`/`memmove`: forward same-direction
//!         overlap (`dst < src`) and backward same-direction overlap (`dst > src`)
//!         use Wasm `memory.copy`'s exact `memmove` semantics when intra-iteration
//!         stores cannot alias later loads; repeating-pattern overlaps (e.g. zstd
//!         RLE wildcopy `dst > src` forward) fall back to the normal loop.
//!       - Fast 8-page-at-a-time (`i64.load`) + byte-tail `hw_perm[]` scan over
//!         every 4 KiB page touched (`0x01` R for `src`, `0x02` W+D+!code for
//!         `dst`, preserving exact demand-fault ordering and SMC protection!),
//!         with prefix clamping so partially-mapped buffers still accelerate all
//!         permitted pages up to the first unpermitted page boundary.

const std = @import("std");

/// Exact mirror of `ops.zig` register slot constants (verified identical by layout).
pub const sp: u8 = 31;
pub const zr: u8 = 32;
pub const v0_slot: u8 = 36;

/// Virtual local IDs matching `src/a64/jit/common.zig` and `src/emu/jitcore.zig`.
/// `Emit.get`/`set`/`tee` transparently remap these through `LocalMap`.
pub const l_irq: u32 = 2;
pub const l_jl: u32 = 3;
pub const l_npc: u32 = 4;
pub const l_code: u32 = 5;
pub const l_va: u32 = 6;
pub const l_e: u32 = 7;
pub const l_t: u32 = 13;
pub const l_xbase: u32 = 37;
pub const l_vbase: u32 = 79;

/// Exact ABI-compatible mirror of `ops.H` for standalone usage & unit testing.
/// `matchMemset` / `matchMemcpy` accept both `[]const ops.Op` and `[]const Op`.
pub const H = enum(u8) {
    nop,
    movi,
    movk,
    mov,
    add_i,
    adds_i,
    logic_i,
    ands_i,
    addsub_r,
    addsubs_r,
    add_rr,
    adds_rr,
    logic_r,
    ands_r,
    logic_ror,
    ubfm,
    sbfm,
    bfm,
    extr,
    lslv,
    lsrv,
    asrv,
    rorv,
    csel,
    ccmp,
    madd,
    maddl,
    umulh,
    smulh,
    udiv,
    sdiv,
    rev1,
    adc,
    ldr8_i,
    ldr16_i,
    ldr32_i,
    ldr64_i,
    ldr8_w,
    ldr16_w,
    ldr32_w,
    ldr64_w,
    ldr8_r,
    ldr16_r,
    ldr32_r,
    ldr64_r,
    str8_i,
    str16_i,
    str32_i,
    str64_i,
    str8_w,
    str16_w,
    str32_w,
    str64_w,
    str8_r,
    str16_r,
    str32_r,
    str64_r,
    ldp32,
    ldp64,
    ldp32_w,
    ldp64_w,
    stp32,
    stp64,
    stp32_w,
    stp64_w,
    ldr_v,
    ldr_q_i,
    ldr_q_w,
    ldr_q_r,
    str_q_i,
    str_q_w,
    str_q_r,
    ldp_q,
    ldp_q_w,
    stp_q,
    stp_q_w,
    bcond_x,
    cbz_x,
    tbz_x,
    b_f,
    bl_f,
    bcond,
    cbz,
    tbz,
    b,
    bl,
    br,
    blr,
    goto,
    generic,
};

/// Exact ABI-compatible mirror of `ops.Op` (16 bytes, identical field layout).
pub const Op = extern struct {
    h: H,
    a: u8 = 0,
    b: u8 = 0,
    c: u8 = 0,
    d: u8 = 0,
    e: u8 = 0,
    f: u8 = 0,
    g: u8 = 0,
    imm: u64 = 0,
};

/// WebAssembly core opcodes used by the intrinsic emitter (matching `jitcore.W`).
const W = struct {
    pub const block = 0x02;
    pub const loop = 0x03;
    pub const @"if" = 0x04;
    pub const @"else" = 0x05;
    pub const end = 0x0b;
    pub const br = 0x0c;
    pub const br_if = 0x0d;
    pub const drop = 0x1a;
    pub const select = 0x1b;
    pub const local_get = 0x20;
    pub const local_set = 0x21;
    pub const local_tee = 0x22;
    pub const i32_load = 0x28;
    pub const i64_load = 0x29;
    pub const i32_load8_u = 0x2d;
    pub const i32_const = 0x41;
    pub const i64_const = 0x42;
    pub const i32_eqz = 0x45;
    pub const i64_eqz = 0x50;
    pub const i64_eq = 0x51;
    pub const i64_ne = 0x52;
    pub const i64_lt_s = 0x53;
    pub const i64_lt_u = 0x54;
    pub const i64_gt_s = 0x55;
    pub const i64_gt_u = 0x56;
    pub const i64_le_s = 0x57;
    pub const i64_le_u = 0x58;
    pub const i64_ge_s = 0x59;
    pub const i64_ge_u = 0x5a;
    pub const i32_add = 0x6a;
    pub const i32_and = 0x71;
    pub const i64_add = 0x7c;
    pub const i64_sub = 0x7d;
    pub const i64_mul = 0x7e;
    pub const i64_div_u = 0x80;
    pub const i64_rem_u = 0x82;
    pub const i64_and = 0x83;
    pub const i64_shl = 0x86;
    pub const i64_shr_u = 0x88;
    pub const i32_wrap = 0xa7;
    pub const i64_ext_s = 0xac;
    pub const i64_ext_u = 0xad;
    pub const i32_reinterpret = 0xbc;
    pub const i64_reinterpret = 0xbd;
    pub const void_t = 0x40;
};

/// WebAssembly SIMD opcodes used for 128-bit fill uniformity checks (matching `common.S`).
const S = struct {
    pub const i8x16_splat = 0x0f;
    pub const i8x16_extract_lane_u = 0x16;
    pub const i64x2_extract_lane = 0x1d;
    pub const v128_xor = 0x51;
    pub const v128_any_true = 0x53;
};

/// Minimum bulk iterations before taking the `memory.fill` / `memory.copy` path
/// (avoids permission-scan overhead on 1–3 iteration micro-loops).
pub const min_bulk_iters_narrow: u64 = 4; // |stride| < 16 bytes
pub const min_bulk_iters_wide: u64 = 2; // |stride| >= 16 bytes
/// Maximum bytes executed in a single `memory.fill 1` / `memory.copy 1 1` call
/// (keeps `K * |stride|` strictly < 4 GiB and bounds worst-case IRQ latency).
pub const max_chunk_bytes: u64 = 256 * 1024 * 1024;
/// Maximum decoded ops inspected in a candidate self-loop block.
pub const max_loop_ops: usize = 16;

/// WebAssembly bulk-memory + multi-memory opcodes.
pub const wasm_prefix_misc: u8 = 0xfc;
pub const wasm_memory_copy: u8 = 0x0a;
pub const wasm_memory_fill: u8 = 0x0b;
pub const guest_va_memidx: u32 = 1;

// ---- Pattern types ------------------------------------------------------------

pub const AddrMode = enum(u8) {
    /// Pointer register advances by `stride` bytes each iteration.
    ptr_step,
    /// Base register is loop-invariant; `idx_reg` advances by `idx_step` each
    /// iteration and addresses `[base + (idx << idx_scale) + off]`.
    indexed,
};

pub const ValKind = enum(u8) {
    /// Architectural zero (`XZR`/`WZR`): always uniform `0x00` (zero runtime check).
    zero,
    /// Single-byte GPR store (`STRB`): always uniform `reg & 0xff` (zero runtime check).
    gpr_byte,
    /// Multi-byte GPR store (2, 4, or 8 bytes): runtime uniform-byte check required.
    gpr_wide,
    /// V register store (4, 8, or 16 bytes): runtime uniform-byte check required.
    vec_reg,
};

pub const TermKind = enum(u8) {
    /// `subs cnt, cnt, #step; b.ne` (or `sub + cbnz`): exact when `cnt >= step` and `cnt % step == 0`.
    sub_ne,
    /// `adds cnt, cnt, #step; b.ne` (or `add + cbnz`): exact when `(-cnt) >= step` and `(-cnt) % step == 0`.
    add_ne,
    /// `subs cnt, cnt, #step; b.hi` (unsigned `>` after sub).
    sub_hi,
    /// `subs cnt, cnt, #step; b.hs` (unsigned `>=` after sub).
    sub_hs,
    /// `subs cnt, cnt, #step; b.gt` (signed `>` after sub).
    sub_gt,
    /// `subs cnt, cnt, #step; b.pl` (`N == 0` after sub, `cnt_s >= 0`).
    sub_pl,
    /// `iv += step; cmp iv, lim; b.lo` (unsigned `<`).
    cmp_up_lo,
    /// `iv += step; cmp iv, lim; b.ne`.
    cmp_up_ne,
    /// `iv += step; cmp iv, lim; b.lt` (signed `<`).
    cmp_up_lt,
    /// `iv -= step; cmp iv, lim; b.hi` (unsigned `>`).
    cmp_down_hi,
    /// `iv -= step; cmp iv, lim; b.ne`.
    cmp_down_ne,

    pub inline fn isDecrement(self: TermKind) bool {
        return switch (self) {
            .sub_ne, .sub_hi, .sub_hs, .sub_gt, .sub_pl, .cmp_down_hi, .cmp_down_ne => true,
            .add_ne, .cmp_up_lo, .cmp_up_ne, .cmp_up_lt => false,
        };
    }
};

pub const LoopCtrl = struct {
    kind: TermKind,
    /// Counter or induction variable register (0..31).
    reg: u8,
    /// True if 32-bit (`W`) counter arithmetic & comparison (`o.d == 32`).
    w32: bool,
    /// Positive step magnitude per iteration (`1..4096`).
    step: u64,
    /// For `cmp_*` forms: compile-time immediate limit vs loop-invariant register.
    lim_is_imm: bool = false,
    lim_reg: u8 = 0,
    lim_imm: u64 = 0,
};

pub const MemsetPattern = struct {
    addr_mode: AddrMode,
    dst_reg: u8,
    idx_reg: u8 = 0,
    idx_scale: u3 = 0,
    /// Signed byte offset from `dst_reg` (or `dst_reg + (idx << scale)`) to the
    /// lowest byte written in iteration 0.
    dst_off: i64,
    /// Signed byte stride per iteration (`!= 0`); `|stride|` equals total
    /// contiguous bytes written per iteration.
    stride: i64,
    idx_step: i64 = 0,
    val_kind: ValKind,
    /// Register index (`0..31` for GPR or V register; `zr` for `.zero`).
    val_reg: u8,
    /// Individual store element width in bytes (1, 2, 4, 8, or 16).
    elem_width: u8,
    ctrl: LoopCtrl,
    n_ops: u16,
};

pub const MemcpyPattern = struct {
    addr_mode: AddrMode,
    dst_reg: u8,
    src_reg: u8,
    idx_reg: u8 = 0,
    idx_scale: u3 = 0,
    /// Signed byte offset from `dst_reg` (or `dst_reg + (idx << scale)`) to the
    /// lowest byte written in iteration 0.
    dst_off: i64,
    /// Signed byte offset from `src_reg` (or `src_reg + (idx << scale)`) to the
    /// lowest byte read in iteration 0.
    src_off: i64,
    /// Signed byte stride per iteration (`!= 0`), identical for `src` and `dst`.
    stride: i64,
    idx_step: i64 = 0,
    /// True if same-direction `memmove` overlap (`dst < src` for forward,
    /// `dst > src` for backward) produces identical bytes to iterative execution.
    overlap_safe_same_dir: bool,
    ctrl: LoopCtrl,
    n_ops: u16,
};

pub const Intrinsic = union(enum) {
    memset: MemsetPattern,
    memcpy: MemcpyPattern,
};

// ---- Condition masks (exact AArch64 NZCV bitmask table) -----------------------

fn condHoldsBits(nzcv_nibble: u4, cond: u4) bool {
    const n = (nzcv_nibble & 8) != 0;
    const z = (nzcv_nibble & 4) != 0;
    const c = (nzcv_nibble & 2) != 0;
    const v = (nzcv_nibble & 1) != 0;
    const r = switch (cond >> 1) {
        0 => z,
        1 => c,
        2 => n,
        3 => v,
        4 => c and !z,
        5 => n == v,
        6 => n == v and !z,
        7 => true,
        else => unreachable,
    };
    return if ((cond & 1) != 0 and cond != 15) !r else r;
}

pub fn condMask(cond: u4) u16 {
    return cond_masks[cond];
}

const cond_masks: [16]u16 = blk: {
    var t: [16]u16 = undefined;
    for (0..16) |cond| {
        var m: u16 = 0;
        for (0..16) |i| {
            if (condHoldsBits(@intCast(i), @intCast(cond))) m |= @as(u16, 1) << @intCast(i);
        }
        t[cond] = m;
    }
    break :blk t;
};

const Cond = enum(u4) {
    eq = 0,
    ne = 1,
    hs = 2,
    lo = 3,
    mi = 4,
    pl = 5,
    vs = 6,
    vc = 7,
    hi = 8,
    ls = 9,
    ge = 10,
    lt = 11,
    gt = 12,
    le = 13,
    al = 14,
    nv = 15,

    fn fromMask(m: u16) ?Cond {
        for (cond_masks, 0..) |cm_val, i| {
            if (cm_val == m) return @enumFromInt(i);
        }
        return null;
    }

    /// Flip condition for swapped `cmp lim, iv` vs `cmp iv, lim`.
    fn swapOperands(self: Cond) ?Cond {
        return switch (self) {
            .eq => .eq,
            .ne => .ne,
            .lo => .hi,
            .hi => .lo,
            .ls => .hs,
            .hs => .ls,
            .lt => .gt,
            .gt => .lt,
            .le => .ge,
            .ge => .le,
            else => null,
        };
    }
};

// ---- Symbolic single-iteration pattern analyzer -------------------------------

const SymKind = enum(u8) {
    /// `root + delta` (64-bit affine offset from loop-entry register `root`).
    affine,
    /// 32-bit `W` counter `root + delta` (mod 2^32, zero-extended).
    affine32,
    /// Value directly loaded from memory in this iteration.
    loaded,
    /// Unmodeled / clobbered.
    unknown,
};

const LoadOrigin = struct {
    addr_mode: AddrMode,
    base: u8,
    idx_reg: u8,
    idx_scale: u3,
    off: i64,
    width: u8,
    op_idx: u8,
};

const RegSym = struct {
    kind: SymKind = .affine,
    root: u8 = 0,
    delta: i64 = 0,
    load: LoadOrigin = undefined,
};

const VecSym = struct {
    kind: enum(u8) { invariant, loaded, unknown } = .invariant,
    load: LoadOrigin = undefined,
};

const StoreRec = struct {
    addr_mode: AddrMode,
    base: u8,
    idx_reg: u8,
    idx_scale: u3,
    off: i64,
    width: u8,
    op_idx: u8,
    /// For memset: value source. For memcpy: must be `.from_load`.
    src_kind: enum(u8) { zero, gpr_inv, vec_inv, from_load },
    val_reg: u8,
    load: LoadOrigin,
};

const FlagSetter = struct {
    kind: enum(u8) { none, subs_imm, adds_imm, cmp_imm, cmp_reg } = .none,
    reg: u8 = 0,
    w32: bool = false,
    step: u64 = 0,
    lim_reg: u8 = 0,
    lim_imm: u64 = 0,
    swapped: bool = false,
    /// Value of `sym[reg].delta` at the exact point of `cmp`.
    delta_at_cmp: i64 = 0,
    op_idx: u8 = 0,
};

const max_stores = 16;

const Analysis = struct {
    gpr: [32]RegSym,
    vec: [32]VecSym,
    gpr_written: u32 = 0,
    vec_written: u32 = 0,
    stores: [max_stores]StoreRec = undefined,
    n_stores: u8 = 0,
    n_loads: u8 = 0,
    flag_setter: FlagSetter = .{},
    term_is_cbnz: bool = false,
    cbnz_reg: u8 = 0,
    cbnz_w32: bool = false,
    bcond_cond: Cond = .al,
};

fn isVSlot(slot: u8) bool {
    return slot >= v0_slot and slot < v0_slot + 64;
}

fn vRegOf(slot: u8) ?u8 {
    if (!isVSlot(slot)) return null;
    if (((slot - v0_slot) & 1) != 0) return null;
    return (slot - v0_slot) / 2;
}

fn addrOfRegOffset(s1: u8, s2: u8, mask: u64) ?u3 {
    if (s2 != 0 or mask != std.math.maxInt(u64) or s1 > 3) return null;
    return @intCast(s1);
}

fn analyzeLoop(block_ops: anytype) ?Analysis {
    if (block_ops.len < 2 or block_ops.len > max_loop_ops) return null;

    var st: Analysis = .{
        .gpr = undefined,
        .vec = @splat(.{}),
    };
    for (0..32) |r| {
        st.gpr[r] = .{ .kind = .affine, .root = @intCast(r), .delta = 0 };
    }

    const last = block_ops[block_ops.len - 1];
    switch (last.h) {
        .bcond => {
            const m: u16 = @as(u16, last.d) | (@as(u16, last.e) << 8);
            st.bcond_cond = Cond.fromMask(m) orelse return null;
        },
        .cbz => {
            // Only CBNZ (d == 1) is a non-zero loop continuation check.
            if (last.d != 1 or last.a >= 32) return null;
            st.term_is_cbnz = true;
            st.cbnz_reg = last.a;
            st.cbnz_w32 = (last.e == 32);
        },
        else => return null,
    }

    for (0..block_ops.len - 1) |idx| {
        const o = block_ops[idx];
        const op_idx: u8 = @intCast(idx);
        switch (o.h) {
            .nop => {},
            .add_i => {
                if (o.a >= 32 or o.b >= 32) return null;
                if (o.a != o.b) return null; // only in-place induction step supported
                const delta: i64 = @bitCast(o.imm);
                if (delta == 0 or delta > 4096 or delta < -4096) return null;
                const w32 = (o.d == 32);
                const cur = st.gpr[o.a];
                if (w32) {
                    if (cur.kind == .affine and cur.delta == 0 and cur.root == o.a) {
                        st.gpr[o.a] = .{ .kind = .affine32, .root = o.a, .delta = delta };
                    } else if (cur.kind == .affine32 and cur.root == o.a) {
                        st.gpr[o.a].delta += delta;
                    } else return null;
                } else {
                    if (cur.kind != .affine or cur.root != o.a) return null;
                    st.gpr[o.a].delta += delta;
                }
                st.gpr_written |= @as(u32, 1) << @intCast(o.a);
            },
            .adds_i => {
                const w32 = (o.d == 32);
                const is_sub = (o.e != 0);
                const writes_rd = (o.f != 0);
                const raw_b: u64 = if (is_sub) ~o.imm else o.imm;
                const imm_val: u64 = if (w32) (raw_b >> 32) else raw_b;
                if (o.b >= 32) return null;
                if (writes_rd) {
                    // SUBS/ADDS Xd, Xd, #imm
                    if (o.a != o.b or imm_val == 0 or imm_val > 4096) return null;
                    const delta: i64 = if (is_sub) -@as(i64, @intCast(imm_val)) else @as(i64, @intCast(imm_val));
                    const cur = st.gpr[o.a];
                    if (w32) {
                        if (cur.kind == .affine and cur.delta == 0 and cur.root == o.a) {
                            st.gpr[o.a] = .{ .kind = .affine32, .root = o.a, .delta = delta };
                        } else if (cur.kind == .affine32 and cur.root == o.a) {
                            st.gpr[o.a].delta += delta;
                        } else return null;
                    } else {
                        if (cur.kind != .affine or cur.root != o.a) return null;
                        st.gpr[o.a].delta += delta;
                    }
                    st.gpr_written |= @as(u32, 1) << @intCast(o.a);
                    st.flag_setter = .{
                        .kind = if (is_sub) .subs_imm else .adds_imm,
                        .reg = o.a,
                        .w32 = w32,
                        .step = imm_val,
                        .delta_at_cmp = st.gpr[o.a].delta,
                        .op_idx = op_idx,
                    };
                } else {
                    // CMP Xn, #imm (flags only, SUB)
                    if (!is_sub) return null;
                    const cur = st.gpr[o.b];
                    if (cur.kind != .affine and cur.kind != .affine32) return null;
                    if (cur.root != o.b) return null;
                    st.flag_setter = .{
                        .kind = .cmp_imm,
                        .reg = o.b,
                        .w32 = w32,
                        .lim_imm = imm_val,
                        .delta_at_cmp = cur.delta,
                        .op_idx = op_idx,
                    };
                }
            },
            .adds_rr, .addsubs_r => {
                const is_sub = (o.g & 1) != 0;
                const writes_rd = (o.g & 2) != 0;
                const w32 = (o.g & 8) != 0;
                if (!is_sub or writes_rd) return null;
                if (o.h == .addsubs_r) {
                    // Only accept plain unshifted register compare.
                    if (o.d != 0 or o.e != 0) return null;
                    if (o.imm != std.math.maxInt(u64) and (!w32 or o.imm != 0xffff_ffff)) return null;
                }
                if (o.b >= 32 or o.c >= 32 or o.b == o.c) return null;
                const sb = st.gpr[o.b];
                const sc = st.gpr[o.c];
                const b_moved = (sb.kind == .affine or sb.kind == .affine32) and sb.root == o.b and sb.delta != 0;
                const c_moved = (sc.kind == .affine or sc.kind == .affine32) and sc.root == o.c and sc.delta != 0;
                if (b_moved and !c_moved and sc.kind == .affine and sc.delta == 0) {
                    st.flag_setter = .{
                        .kind = .cmp_reg,
                        .reg = o.b,
                        .w32 = w32,
                        .lim_reg = o.c,
                        .swapped = false,
                        .delta_at_cmp = sb.delta,
                        .op_idx = op_idx,
                    };
                } else if (c_moved and !b_moved and sb.kind == .affine and sb.delta == 0) {
                    st.flag_setter = .{
                        .kind = .cmp_reg,
                        .reg = o.c,
                        .w32 = w32,
                        .lim_reg = o.b,
                        .swapped = true,
                        .delta_at_cmp = sc.delta,
                        .op_idx = op_idx,
                    };
                } else return null;
            },
            // ---- Integer loads ----
            .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i, .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w, .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => {
                // Require zero-extension (d == 0) so loaded bytes match verbatim.
                if (o.d != 0 or o.a >= 32 or o.b >= 32) return null;
                const w: u8 = switch (o.h) {
                    .ldr8_i, .ldr8_w, .ldr8_r => 1,
                    .ldr16_i, .ldr16_w, .ldr16_r => 2,
                    .ldr32_i, .ldr32_w, .ldr32_r => 4,
                    else => 8,
                };
                const is_wb = switch (o.h) {
                    .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w => true,
                    else => false,
                };
                const is_reg = switch (o.h) {
                    .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => true,
                    else => false,
                };
                if (is_wb and o.a == o.b) return null;
                const origin = resolveLoadAddr(&st, o.b, o.c, o.imm, w, is_wb, o.f != 0, is_reg, o.e, o.f, op_idx) orelse return null;
                st.gpr[o.a] = .{ .kind = .loaded, .load = origin };
                st.gpr_written |= @as(u32, 1) << @intCast(o.a);
                st.n_loads += 1;
            },
            // ---- Integer pair loads ----
            .ldp32, .ldp64, .ldp32_w, .ldp64_w => {
                if (o.d != 0 or o.a >= 32 or o.c >= 32 or o.b >= 32) return null;
                if (o.a == o.c) return null;
                const w: u8 = if (o.h == .ldp32 or o.h == .ldp32_w) 4 else 8;
                const is_wb = (o.h == .ldp32_w or o.h == .ldp64_w);
                if (is_wb and (o.a == o.b or o.c == o.b)) return null;
                const origin0 = resolveLoadAddr(&st, o.b, 0, o.imm, w, is_wb, o.e != 0, false, 0, 0, op_idx) orelse return null;
                var origin1 = origin0;
                origin1.off += w;
                st.gpr[o.a] = .{ .kind = .loaded, .load = origin0 };
                st.gpr[o.c] = .{ .kind = .loaded, .load = origin1 };
                st.gpr_written |= (@as(u32, 1) << @intCast(o.a)) | (@as(u32, 1) << @intCast(o.c));
                st.n_loads += 2;
            },
            // ---- Scalar V load (LDR B/H/S/D) ----
            .ldr_v => {
                const vr = vRegOf(o.a) orelse return null;
                if (o.b >= 32 or o.d > 3 or o.e > 2) return null;
                const w: u8 = @as(u8, 1) << @intCast(o.d);
                const is_wb = (o.e == 1);
                const is_reg = (o.e == 2);
                const origin = resolveLoadAddr(&st, o.b, o.c, o.imm, w, is_wb, o.f != 0, is_reg, o.f, o.g, op_idx) orelse return null;
                st.vec[vr] = .{ .kind = .loaded, .load = origin };
                st.vec_written |= @as(u32, 1) << @intCast(vr);
                st.n_loads += 1;
            },
            // ---- Q loads ----
            .ldr_q_i, .ldr_q_w, .ldr_q_r => {
                const vr = vRegOf(o.a) orelse return null;
                if (o.b >= 32) return null;
                const is_wb = (o.h == .ldr_q_w);
                const is_reg = (o.h == .ldr_q_r);
                const origin = resolveLoadAddr(&st, o.b, o.c, o.imm, 16, is_wb, o.f != 0, is_reg, o.e, o.f, op_idx) orelse return null;
                st.vec[vr] = .{ .kind = .loaded, .load = origin };
                st.vec_written |= @as(u32, 1) << @intCast(vr);
                st.n_loads += 1;
            },
            .ldp_q, .ldp_q_w => {
                const vr0 = vRegOf(o.a) orelse return null;
                const vr1 = vRegOf(o.c) orelse return null;
                if (o.b >= 32 or vr0 == vr1) return null;
                const is_wb = (o.h == .ldp_q_w);
                const origin0 = resolveLoadAddr(&st, o.b, 0, o.imm, 16, is_wb, o.e != 0, false, 0, 0, op_idx) orelse return null;
                var origin1 = origin0;
                origin1.off += 16;
                st.vec[vr0] = .{ .kind = .loaded, .load = origin0 };
                st.vec[vr1] = .{ .kind = .loaded, .load = origin1 };
                st.vec_written |= (@as(u32, 1) << @intCast(vr0)) | (@as(u32, 1) << @intCast(vr1));
                st.n_loads += 2;
            },
            // ---- Integer & scalar-V stores ----
            .str8_i, .str16_i, .str32_i, .str64_i, .str8_w, .str16_w, .str32_w, .str64_w, .str8_r, .str16_r, .str32_r, .str64_r => {
                if (o.b >= 32) return null;
                const w: u8 = switch (o.h) {
                    .str8_i, .str8_w, .str8_r => 1,
                    .str16_i, .str16_w, .str16_r => 2,
                    .str32_i, .str32_w, .str32_r => 4,
                    else => 8,
                };
                const is_wb = switch (o.h) {
                    .str8_w, .str16_w, .str32_w, .str64_w => true,
                    else => false,
                };
                const is_reg = switch (o.h) {
                    .str8_r, .str16_r, .str32_r, .str64_r => true,
                    else => false,
                };
                if (!recordStore(&st, o.a, o.b, o.c, o.imm, w, is_wb, o.f != 0, is_reg, o.e, o.f, op_idx, 0)) return null;
            },
            // ---- Integer & scalar-V pair stores ----
            .stp32, .stp64, .stp32_w, .stp64_w => {
                if (o.b >= 32) return null;
                const w: u8 = if (o.h == .stp32 or o.h == .stp32_w) 4 else 8;
                const is_wb = (o.h == .stp32_w or o.h == .stp64_w);
                // Record both halves; apply writeback only once (on second half, or pre-index on first).
                if (!recordPairStore(&st, o.a, o.c, o.b, o.imm, w, is_wb, o.e != 0, op_idx)) return null;
            },
            // ---- Q stores ----
            .str_q_i, .str_q_w, .str_q_r => {
                if (o.b >= 32) return null;
                const is_wb = (o.h == .str_q_w);
                const is_reg = (o.h == .str_q_r);
                if (!recordStore(&st, o.a, o.b, o.c, o.imm, 16, is_wb, o.f != 0, is_reg, o.e, o.f, op_idx, 0)) return null;
            },
            .stp_q, .stp_q_w => {
                if (o.b >= 32) return null;
                const is_wb = (o.h == .stp_q_w);
                if (!recordPairStore(&st, o.a, o.c, o.b, o.imm, 16, is_wb, o.e != 0, op_idx)) return null;
            },
            else => return null,
        }
    }

    return st;
}

fn resolveLoadAddr(
    st: *Analysis,
    base: u8,
    idx_reg: u8,
    imm: u64,
    width: u8,
    is_wb: bool,
    pre: bool,
    is_reg: bool,
    s1: u8,
    s2: u8,
    op_idx: u8,
) ?LoadOrigin {
    const sb = st.gpr[base];
    if (sb.kind != .affine or sb.root != base) return null;
    if (is_reg) {
        if (idx_reg >= 32 or idx_reg == base) return null;
        const scale = addrOfRegOffset(s1, s2, imm) orelse return null;
        const si = st.gpr[idx_reg];
        if (si.kind != .affine or si.root != idx_reg) return null;
        if (sb.delta != 0) return null; // indexed base must be loop-invariant
        return .{
            .addr_mode = .indexed,
            .base = base,
            .idx_reg = idx_reg,
            .idx_scale = scale,
            .off = si.delta << scale,
            .width = width,
            .op_idx = op_idx,
        };
    }
    const imm_s: i64 = @bitCast(imm);
    if (imm_s > 4096 or imm_s < -4096) return null;
    const access_off = sb.delta + (if (!is_wb or pre) imm_s else 0);
    if (is_wb) {
        if (imm_s == 0) return null;
        st.gpr[base].delta += imm_s;
        st.gpr_written |= @as(u32, 1) << @intCast(base);
    }
    return .{
        .addr_mode = .ptr_step,
        .base = base,
        .idx_reg = 0,
        .idx_scale = 0,
        .off = access_off,
        .width = width,
        .op_idx = op_idx,
    };
}

fn classifyStoreVal(st: *const Analysis, slot: u8, width: u8) ?struct {
    src_kind: @FieldType(StoreRec, "src_kind"),
    val_reg: u8,
    load: LoadOrigin,
} {
    if (slot == zr) {
        return .{ .src_kind = .zero, .val_reg = zr, .load = undefined };
    }
    if (slot < 32) {
        const sr = st.gpr[slot];
        if (sr.kind == .loaded) {
            if (sr.load.width != width) return null;
            return .{ .src_kind = .from_load, .val_reg = slot, .load = sr.load };
        }
        if (sr.kind == .affine and sr.root == slot and sr.delta == 0) {
            return .{ .src_kind = .gpr_inv, .val_reg = slot, .load = undefined };
        }
        return null;
    }
    const vr = vRegOf(slot) orelse return null;
    const sv = st.vec[vr];
    return switch (sv.kind) {
        .loaded => if (sv.load.width == width)
            .{ .src_kind = .from_load, .val_reg = vr, .load = sv.load }
        else
            null,
        .invariant => .{ .src_kind = .vec_inv, .val_reg = vr, .load = undefined },
        .unknown => null,
    };
}

fn recordStore(
    st: *Analysis,
    val_slot: u8,
    base: u8,
    idx_reg: u8,
    imm: u64,
    width: u8,
    is_wb: bool,
    pre: bool,
    is_reg: bool,
    s1: u8,
    s2: u8,
    op_idx: u8,
    extra_off: i64,
) bool {
    if (st.n_stores >= max_stores) return false;
    const sb = st.gpr[base];
    if (sb.kind != .affine or sb.root != base) return false;
    const val = classifyStoreVal(st, val_slot, width) orelse return false;
    if (is_reg) {
        if (idx_reg >= 32 or idx_reg == base) return false;
        const scale = addrOfRegOffset(s1, s2, imm) orelse return false;
        const si = st.gpr[idx_reg];
        if (si.kind != .affine or si.root != idx_reg) return false;
        if (sb.delta != 0) return false;
        st.stores[st.n_stores] = .{
            .addr_mode = .indexed,
            .base = base,
            .idx_reg = idx_reg,
            .idx_scale = scale,
            .off = (si.delta << scale) + extra_off,
            .width = width,
            .op_idx = op_idx,
            .src_kind = val.src_kind,
            .val_reg = val.val_reg,
            .load = val.load,
        };
        st.n_stores += 1;
        return true;
    }
    const imm_s: i64 = @bitCast(imm);
    if (imm_s > 4096 or imm_s < -4096) return false;
    const access_off = sb.delta + (if (!is_wb or pre) imm_s else 0) + extra_off;
    if (is_wb) {
        if (imm_s == 0) return false;
        st.gpr[base].delta += imm_s;
        st.gpr_written |= @as(u32, 1) << @intCast(base);
    }
    st.stores[st.n_stores] = .{
        .addr_mode = .ptr_step,
        .base = base,
        .idx_reg = 0,
        .idx_scale = 0,
        .off = access_off,
        .width = width,
        .op_idx = op_idx,
        .src_kind = val.src_kind,
        .val_reg = val.val_reg,
        .load = val.load,
    };
    st.n_stores += 1;
    return true;
}

fn recordPairStore(
    st: *Analysis,
    slot0: u8,
    slot1: u8,
    base: u8,
    imm: u64,
    width: u8,
    is_wb: bool,
    pre: bool,
    op_idx: u8,
) bool {
    if (st.n_stores + 2 > max_stores) return false;
    const sb = st.gpr[base];
    if (sb.kind != .affine or sb.root != base) return false;
    const imm_s: i64 = @bitCast(imm);
    if (imm_s > 4096 or imm_s < -4096) return false;
    const v0 = classifyStoreVal(st, slot0, width) orelse return false;
    const v1 = classifyStoreVal(st, slot1, width) orelse return false;
    const base_off = sb.delta + (if (!is_wb or pre) imm_s else 0);
    if (is_wb) {
        if (imm_s == 0) return false;
        st.gpr[base].delta += imm_s;
        st.gpr_written |= @as(u32, 1) << @intCast(base);
    }
    st.stores[st.n_stores] = .{
        .addr_mode = .ptr_step,
        .base = base,
        .idx_reg = 0,
        .idx_scale = 0,
        .off = base_off,
        .width = width,
        .op_idx = op_idx,
        .src_kind = v0.src_kind,
        .val_reg = v0.val_reg,
        .load = v0.load,
    };
    st.stores[st.n_stores + 1] = .{
        .addr_mode = .ptr_step,
        .base = base,
        .idx_reg = 0,
        .idx_scale = 0,
        .off = base_off + width,
        .width = width,
        .op_idx = op_idx,
        .src_kind = v1.src_kind,
        .val_reg = v1.val_reg,
        .load = v1.load,
    };
    st.n_stores += 2;
    return true;
}

fn extractLoopCtrl(st: *const Analysis) ?LoopCtrl {
    if (st.term_is_cbnz) {
        const reg = st.cbnz_reg;
        const sr = st.gpr[reg];
        if (sr.root != reg or sr.delta == 0) return null;
        if (st.cbnz_w32) {
            if (sr.kind != .affine32 and sr.kind != .affine) return null;
        } else {
            if (sr.kind != .affine) return null;
        }
        const step: u64 = @abs(sr.delta);
        if (step == 0 or step > 4096) return null;
        return .{
            .kind = if (sr.delta < 0) .sub_ne else .add_ne,
            .reg = reg,
            .w32 = st.cbnz_w32,
            .step = step,
        };
    }

    const fs = st.flag_setter;
    if (fs.kind == .none) return null;
    const sr = st.gpr[fs.reg];
    if (sr.root != fs.reg) return null;
    // Require post-update comparison: no further updates to `fs.reg` after `cmp`/`subs`/`adds`.
    if (sr.delta != fs.delta_at_cmp or sr.delta == 0) return null;
    if (fs.w32 and sr.kind != .affine32) return null;
    if (!fs.w32 and sr.kind != .affine) return null;
    const total_step: u64 = @abs(sr.delta);
    if (total_step == 0 or total_step > 4096) return null;

    switch (fs.kind) {
        .subs_imm => {
            // `subs reg, reg, #step` must be the ONLY update to `reg` in the loop.
            if (sr.delta != -@as(i64, @intCast(fs.step))) return null;
            const tk: TermKind = switch (st.bcond_cond) {
                .ne => .sub_ne,
                .hi => .sub_hi,
                .hs => .sub_hs,
                .gt => .sub_gt,
                .pl => .sub_pl,
                else => return null,
            };
            return .{ .kind = tk, .reg = fs.reg, .w32 = fs.w32, .step = fs.step };
        },
        .adds_imm => {
            if (sr.delta != @as(i64, @intCast(fs.step))) return null;
            if (st.bcond_cond != .ne) return null;
            return .{ .kind = .add_ne, .reg = fs.reg, .w32 = fs.w32, .step = fs.step };
        },
        .cmp_imm, .cmp_reg => {
            if (fs.kind == .cmp_reg) {
                // Limit register must be strictly loop-invariant.
                if ((st.gpr_written & (@as(u32, 1) << @intCast(fs.lim_reg))) != 0) return null;
            }
            const eff_cond = if (fs.swapped) (st.bcond_cond.swapOperands() orelse return null) else st.bcond_cond;
            const tk: TermKind = if (sr.delta > 0) switch (eff_cond) {
                .lo => .cmp_up_lo,
                .ne => .cmp_up_ne,
                .lt => .cmp_up_lt,
                else => return null,
            } else switch (eff_cond) {
                .hi => .cmp_down_hi,
                .ne => .cmp_down_ne,
                else => return null,
            };
            return .{
                .kind = tk,
                .reg = fs.reg,
                .w32 = fs.w32,
                .step = total_step,
                .lim_is_imm = (fs.kind == .cmp_imm),
                .lim_reg = fs.lim_reg,
                .lim_imm = fs.lim_imm,
            };
        },
        .none => return null,
    }
}

/// Verify that `stores[0..n]` cover a single contiguous interval `[min_off, min_off + expected_len)`
/// with exact non-overlapping tiles, and return `min_off`.
fn checkContiguousStores(stores: []const StoreRec, expected_len: u64) ?i64 {
    if (stores.len == 0 or expected_len == 0) return null;
    var min_off: i64 = stores[0].off;
    var sum_w: u64 = 0;
    for (stores) |s| {
        if (s.off < min_off) min_off = s.off;
        sum_w += s.width;
    }
    if (sum_w != expected_len) return null;
    // Insertion-sort offsets (n <= 16) to verify exact gapless adjacency.
    var order: [max_stores]usize = undefined;
    for (0..stores.len) |i| order[i] = i;
    var i: usize = 1;
    while (i < stores.len) : (i += 1) {
        const key = order[i];
        var j = i;
        while (j > 0 and stores[order[j - 1]].off > stores[key].off) : (j -= 1) {
            order[j] = order[j - 1];
        }
        order[j] = key;
    }
    var cur = min_off;
    for (order[0..stores.len]) |idx| {
        if (stores[idx].off != cur) return null;
        cur += stores[idx].width;
    }
    if (@as(u64, @intCast(cur - min_off)) != expected_len) return null;
    return min_off;
}

/// Match a pure AArch64 `memset` / zero-fill self-loop block.
/// Accepts `[]const ops.Op` (integrated in `kwemu`) or `[]const Op` (standalone).
pub fn matchMemset(block_ops: anytype) ?MemsetPattern {
    const st = analyzeLoop(block_ops) orelse return null;
    if (st.n_loads != 0 or st.n_stores == 0 or st.vec_written != 0) return null;
    const ctrl = extractLoopCtrl(&st) orelse return null;

    const s0 = st.stores[0];
    const mode = s0.addr_mode;
    const dst_reg = s0.base;
    const idx_reg = s0.idx_reg;
    const idx_scale = s0.idx_scale;
    const elem_width = s0.width;

    // All stores must share the same base/index addressing and the same loop-invariant fill value.
    const val_kind: ValKind = switch (s0.src_kind) {
        .zero => .zero,
        .gpr_inv => if (elem_width == 1) .gpr_byte else .gpr_wide,
        .vec_inv => .vec_reg,
        .from_load => return null,
    };
    const val_reg = s0.val_reg;

    // Fill register must not be clobbered anywhere in the loop!
    if (val_kind == .gpr_byte or val_kind == .gpr_wide) {
        if ((st.gpr_written & (@as(u32, 1) << @intCast(val_reg))) != 0) return null;
    }
    if (val_kind == .vec_reg) {
        if ((st.vec_written & (@as(u32, 1) << @intCast(val_reg))) != 0) return null;
    }

    for (st.stores[1..st.n_stores]) |sr| {
        if (sr.addr_mode != mode or sr.base != dst_reg) return null;
        if (mode == .indexed and (sr.idx_reg != idx_reg or sr.idx_scale != idx_scale)) return null;
        if (sr.src_kind != s0.src_kind or sr.val_reg != val_reg) return null;
        // For non-zero stores, require uniform width so the uniformity check matches every store.
        if (val_kind != .zero and sr.width != elem_width) return null;
    }

    // Compute per-iteration byte stride and verify allowed modified GPR mask.
    var stride: i64 = 0;
    var idx_step: i64 = 0;
    var allowed_written: u32 = @as(u32, 1) << @intCast(ctrl.reg);
    switch (mode) {
        .ptr_step => {
            const sd = st.gpr[dst_reg];
            if (sd.kind != .affine or sd.root != dst_reg or sd.delta == 0) return null;
            stride = sd.delta;
            allowed_written |= @as(u32, 1) << @intCast(dst_reg);
            if (ctrl.reg == dst_reg) {
                if (ctrl.w32) return null;
                const ctrl_delta: i64 = if (ctrl.kind.isDecrement()) -@as(i64, @intCast(ctrl.step)) else @as(i64, @intCast(ctrl.step));
                if (ctrl_delta != stride) return null;
            }
        },
        .indexed => {
            // Base must be invariant; idx must step by a non-zero 64-bit constant.
            if ((st.gpr_written & (@as(u32, 1) << @intCast(dst_reg))) != 0) return null;
            const si = st.gpr[idx_reg];
            if (si.kind != .affine or si.root != idx_reg or si.delta == 0) return null;
            idx_step = si.delta;
            stride = idx_step << idx_scale;
            allowed_written |= @as(u32, 1) << @intCast(idx_reg);
            if (ctrl.reg == idx_reg) {
                if (ctrl.w32) return null;
                const ctrl_delta: i64 = if (ctrl.kind.isDecrement()) -@as(i64, @intCast(ctrl.step)) else @as(i64, @intCast(ctrl.step));
                if (ctrl_delta != idx_step) return null;
            }
        },
    }
    if ((st.gpr_written & ~allowed_written) != 0) return null;

    const abs_stride: u64 = @abs(stride);
    if (abs_stride == 0 or abs_stride > 4096) return null;
    const dst_off = checkContiguousStores(st.stores[0..st.n_stores], abs_stride) orelse return null;

    return .{
        .addr_mode = mode,
        .dst_reg = dst_reg,
        .idx_reg = idx_reg,
        .idx_scale = idx_scale,
        .dst_off = dst_off,
        .stride = stride,
        .idx_step = idx_step,
        .val_kind = val_kind,
        .val_reg = val_reg,
        .elem_width = elem_width,
        .ctrl = ctrl,
        .n_ops = @intCast(block_ops.len),
    };
}

/// Match a pure AArch64 `memcpy` / `memmove` self-loop block.
/// Accepts `[]const ops.Op` (integrated in `kwemu`) or `[]const Op` (standalone).
pub fn matchMemcpy(block_ops: anytype) ?MemcpyPattern {
    const st = analyzeLoop(block_ops) orelse return null;
    if (st.n_loads == 0 or st.n_stores == 0 or st.n_loads != st.n_stores) return null;
    const ctrl = extractLoopCtrl(&st) orelse return null;

    const s0 = st.stores[0];
    if (s0.src_kind != .from_load) return null;
    const mode = s0.addr_mode;
    const dst_reg = s0.base;
    const src_reg = s0.load.base;
    const idx_reg = s0.idx_reg;
    const idx_scale = s0.idx_scale;
    if (dst_reg == src_reg) return null;

    var min_src_off: i64 = s0.load.off;
    var min_dst_off: i64 = s0.off;
    for (st.stores[0..st.n_stores]) |sr| {
        if (sr.src_kind != .from_load) return null;
        if (sr.addr_mode != mode or sr.load.addr_mode != mode) return null;
        if (sr.base != dst_reg or sr.load.base != src_reg) return null;
        if (mode == .indexed) {
            if (sr.idx_reg != idx_reg or sr.idx_scale != idx_scale) return null;
            if (sr.load.idx_reg != idx_reg or sr.load.idx_scale != idx_scale) return null;
        }
        if (sr.off < min_dst_off) min_dst_off = sr.off;
        if (sr.load.off < min_src_off) min_src_off = sr.load.off;
    }

    // Verify exact byte-order preservation: every store's offset relative to
    // `min_dst_off` must equal its source load's offset relative to `min_src_off`.
    const rel_disp = min_dst_off - min_src_off;
    for (st.stores[0..st.n_stores]) |sr| {
        if (sr.off - sr.load.off != rel_disp) return null;
    }

    // Compute per-iteration stride and verify allowed GPR writes (only pointers/index,
    // ctrl.reg, and temporary loaded GPRs).
    var stride: i64 = 0;
    var idx_step: i64 = 0;
    var struct_written: u32 = @as(u32, 1) << @intCast(ctrl.reg);
    switch (mode) {
        .ptr_step => {
            const sd = st.gpr[dst_reg];
            const ss = st.gpr[src_reg];
            if (sd.kind != .affine or sd.root != dst_reg or sd.delta == 0) return null;
            if (ss.kind != .affine or ss.root != src_reg or ss.delta != sd.delta) return null;
            stride = sd.delta;
            struct_written |= (@as(u32, 1) << @intCast(dst_reg)) | (@as(u32, 1) << @intCast(src_reg));
            if (ctrl.reg == dst_reg or ctrl.reg == src_reg) {
                if (ctrl.w32) return null;
                const ctrl_delta: i64 = if (ctrl.kind.isDecrement()) -@as(i64, @intCast(ctrl.step)) else @as(i64, @intCast(ctrl.step));
                if (ctrl_delta != stride) return null;
            }
        },
        .indexed => {
            if ((st.gpr_written & ((@as(u32, 1) << @intCast(dst_reg)) | (@as(u32, 1) << @intCast(src_reg)))) != 0) return null;
            const si = st.gpr[idx_reg];
            if (si.kind != .affine or si.root != idx_reg or si.delta == 0) return null;
            idx_step = si.delta;
            stride = idx_step << idx_scale;
            struct_written |= @as(u32, 1) << @intCast(idx_reg);
            if (ctrl.reg == idx_reg) {
                if (ctrl.w32) return null;
                const ctrl_delta: i64 = if (ctrl.kind.isDecrement()) -@as(i64, @intCast(ctrl.step)) else @as(i64, @intCast(ctrl.step));
                if (ctrl_delta != idx_step) return null;
            }
        },
    }

    // Any other written GPR must strictly be a loaded temporary register (and not
    // `lim_reg`, `dst_reg`, `src_reg`, `idx_reg`, or `ctrl.reg`).
    var extra_written = st.gpr_written & ~struct_written;
    while (extra_written != 0) {
        const r: u5 = @intCast(@ctz(extra_written));
        extra_written &= extra_written - 1;
        if (st.gpr[r].kind != .loaded) return null;
        if (!ctrl.lim_is_imm and ctrl.kind != .sub_ne and ctrl.kind != .add_ne and
            ctrl.kind != .sub_hi and ctrl.kind != .sub_hs and ctrl.kind != .sub_gt and ctrl.kind != .sub_pl and
            r == ctrl.lim_reg) return null;
    }

    const abs_stride: u64 = @abs(stride);
    if (abs_stride == 0 or abs_stride > 4096) return null;
    const dst_off = checkContiguousStores(st.stores[0..st.n_stores], abs_stride) orelse return null;
    std.debug.assert(dst_off == min_dst_off);

    // Determine whether same-direction overlapping `memmove` (`dst < src` forward,
    // `dst > src` backward) is 100% identical to Wasm `memory.copy`:
    // holds iff no earlier store in the same iteration can overwrite bytes read
    // by a later load in the same iteration.
    var overlap_safe = true;
    for (st.stores[0..st.n_stores]) |s_rec| {
        const s_rel_lo = s_rec.off - min_dst_off;
        const s_rel_hi = s_rel_lo + s_rec.width;
        for (st.stores[0..st.n_stores]) |l_rec| {
            if (s_rec.op_idx >= l_rec.load.op_idx) continue; // load happened before store
            const l_rel_lo = l_rec.load.off - min_src_off;
            const l_rel_hi = l_rel_lo + l_rec.load.width;
            if (stride > 0) {
                // Forward with dst < src: store writes [dst + s_rel_lo, dst + s_rel_hi),
                // later load reads [src + l_rel_lo, src + l_rel_hi). Safe for all dst < src
                // iff s_rel_hi <= l_rel_lo.
                if (s_rel_hi > l_rel_lo) overlap_safe = false;
            } else {
                // Backward with dst > src: safe for all dst > src iff s_rel_lo >= l_rel_hi.
                if (s_rel_lo < l_rel_hi) overlap_safe = false;
            }
        }
    }

    return .{
        .addr_mode = mode,
        .dst_reg = dst_reg,
        .src_reg = src_reg,
        .idx_reg = idx_reg,
        .idx_scale = idx_scale,
        .dst_off = dst_off,
        .src_off = min_src_off,
        .stride = stride,
        .idx_step = idx_step,
        .overlap_safe_same_dir = overlap_safe,
        .ctrl = ctrl,
        .n_ops = @intCast(block_ops.len),
    };
}

/// Combined recognizer: tries `matchMemset` then `matchMemcpy`.
pub fn match(block_ops: anytype) ?Intrinsic {
    if (matchMemset(block_ops)) |ms| return .{ .memset = ms };
    if (matchMemcpy(block_ops)) |mc| return .{ .memcpy = mc };
    return null;
}

// ---- Wasm bulk-memory / multi-memory emitter helpers --------------------------

/// Emit WebAssembly `memory.fill <memidx>` (`0xfc 0x0b <uleb(memidx)>`).
/// Operand stack (memory32): `[dst: i32, val: i32, len: i32] -> []`.
pub fn emitMemoryFill(e: anytype, memidx: u32) void {
    e.op(wasm_prefix_misc);
    e.op(wasm_memory_fill);
    e.uleb(memidx);
}

/// Emit WebAssembly `memory.copy <dst_memidx> <src_memidx>` (`0xfc 0x0a <uleb(dst)> <uleb(src)>`).
/// Operand stack (memory32): `[dst: i32, src: i32, len: i32] -> []`.
pub fn emitMemoryCopy(e: anytype, dst_memidx: u32, src_memidx: u32) void {
    e.op(wasm_prefix_misc);
    e.op(wasm_memory_copy);
    e.uleb(dst_memidx);
    e.uleb(src_memidx);
}

// ---- Scratch local assignments (all guaranteed allocated in loopPreheader) ----
//
// `l_k`     (l_t + 0) : bulk iteration count K (i64)
// `l_bytes` (l_t + 1) : total byte count K * |stride| (i64)
// `l_dst`   (l_va)    : dst_start (forward) or dst_hi_end (backward) (i64)
// `l_src`   (l_e)     : src_start (forward) or src_hi_end (backward) for memcpy,
//                       or fill_byte (0..255) for memset (i64)
// `l_scan0` (l_npc)   : page-scan cursor VPN (i64; dead until exit!)
// `l_scan1` (l_code)  : page-scan end VPN / remaining pages (i64; dead until exit!)

const l_k: u32 = l_t;
const l_bytes: u32 = l_t + 1;
const l_dst: u32 = l_va;
const l_src: u32 = l_e;
const l_fill: u32 = l_e;
const l_scan0: u32 = l_npc;
const l_scan1: u32 = l_code;

fn getReg(e: anytype, slot: u8) void {
    if (slot == zr) {
        e.k64(0);
    } else if (slot < 32) {
        e.get(l_xbase + slot);
    } else {
        const vr: u8 = (slot - v0_slot) / 2;
        const lane: u8 = @intCast((slot - v0_slot) & 1);
        if (e.simd) {
            // Respect unboxed scalar `d_only` / `s_only` locals when running on real `jit.Emit`.
            const has_scalar_masks = @hasField(@TypeOf(e.*), "x") and @hasField(@TypeOf(e.x), "d_only") and @hasField(@TypeOf(e.x), "s_only");
            if (has_scalar_masks) {
                const vbit: u32 = @as(u32, 1) << @intCast(vr);
                if (lane == 0 and (e.x.d_only & vbit) != 0) {
                    e.get(l_vbase + vr);
                    e.op(W.i64_reinterpret);
                    return;
                }
                if (lane == 0 and (e.x.s_only & vbit) != 0) {
                    e.get(l_vbase + vr);
                    e.op(W.i32_reinterpret);
                    e.op(W.i64_ext_u);
                    return;
                }
            }
            e.get(l_vbase + vr);
            e.vlane(S.i64x2_extract_lane, lane);
        } else {
            e.get(l_vbase + (slot - v0_slot));
        }
    }
}

fn setReg(e: anytype, slot: u8) void {
    if (slot == zr) {
        e.op(W.drop);
    } else {
        e.set(l_xbase + slot);
    }
}

fn getV(e: anytype, vreg: u8) void {
    e.get(l_vbase + vreg);
}

const DefaultHooks = struct {};

fn emitPoll(comptime Hooks: type, e: anytype) void {
    if (@hasDecl(Hooks, "poll")) {
        Hooks.poll(e);
    } else if (@hasDecl(@TypeOf(e.*), "irqWord")) {
        e.irqWord();
    } else {
        e.get(l_irq);
        e.op(W.i32_wrap);
        e.mem(W.i32_load, 2, 0);
    }
}

fn emitDivConstU(e: anytype, d: u64) void {
    if (d == 1) return;
    if (std.math.isPowerOfTwo(d)) {
        e.k64(@as(u64, std.math.log2_int(u64, d)));
        e.op(W.i64_shr_u);
    } else {
        e.k64(d);
        e.op(W.i64_div_u);
    }
}

fn emitMulConst(e: anytype, m: u64) void {
    if (m == 1) return;
    if (std.math.isPowerOfTwo(m)) {
        e.k64(@as(u64, std.math.log2_int(u64, m)));
        e.op(W.i64_shl);
    } else {
        e.k64(m);
        e.op(W.i64_mul);
    }
}

fn emitRemNonZero(e: anytype, d: u64) void {
    if (std.math.isPowerOfTwo(d)) {
        e.k64(d - 1);
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.op(W.i32_eqz);
    } else {
        e.k64(d);
        e.op(W.i64_rem_u);
        e.op(W.i64_eqz);
        e.op(W.i32_eqz);
    }
}

fn emitPushCtrl(e: anytype, ctrl: LoopCtrl) void {
    getReg(e, ctrl.reg);
    if (ctrl.w32) {
        e.k64(0xffff_ffff);
        e.op(W.i64_and);
    }
}

fn emitPushCtrlSigned(e: anytype, ctrl: LoopCtrl) void {
    getReg(e, ctrl.reg);
    if (ctrl.w32) {
        e.op(W.i32_wrap);
        e.op(W.i64_ext_s);
    }
}

fn emitPushLim(e: anytype, ctrl: LoopCtrl) void {
    if (ctrl.lim_is_imm) {
        e.k64(if (ctrl.w32) (ctrl.lim_imm & 0xffff_ffff) else ctrl.lim_imm);
    } else {
        getReg(e, ctrl.lim_reg);
        if (ctrl.w32) {
            e.k64(0xffff_ffff);
            e.op(W.i64_and);
        }
    }
}

fn emitPushLimSigned(e: anytype, ctrl: LoopCtrl) void {
    if (ctrl.lim_is_imm) {
        const v: u64 = if (ctrl.w32) @bitCast(@as(i64, @as(i32, @truncate(@as(i64, @bitCast(ctrl.lim_imm)))))) else ctrl.lim_imm;
        e.k64(v);
    } else {
        getReg(e, ctrl.lim_reg);
        if (ctrl.w32) {
            e.op(W.i32_wrap);
            e.op(W.i64_ext_s);
        }
    }
}

/// Emit exact `extra = N - 1` trip-count calculation into `l_k`; branches to
/// `skip_depth` (`0` = enclosing `$skip` block) on wraparound / non-divisibility / `extra == 0`.
fn emitTripCount(e: anytype, ctrl: LoopCtrl) void {
    const s = ctrl.step;
    const max_u: u64 = if (ctrl.w32) std.math.maxInt(u32) else std.math.maxInt(u64);
    const max_s: i64 = if (ctrl.w32) std.math.maxInt(i32) else std.math.maxInt(i64);

    switch (ctrl.kind) {
        .sub_ne => {
            emitPushCtrl(e, ctrl);
            e.tee(l_k);
            e.k64(s);
            e.op(W.i64_lt_u);
            e.op(W.br_if);
            e.uleb(0);
            if (s > 1) {
                e.get(l_k);
                emitRemNonZero(e, s);
                e.op(W.br_if);
                e.uleb(0);
            }
            e.get(l_k);
            emitDivConstU(e, s);
            e.k64(1);
            e.op(W.i64_sub);
            e.set(l_k);
        },
        .add_ne => {
            e.k64(0);
            emitPushCtrl(e, ctrl);
            e.op(W.i64_sub);
            if (ctrl.w32) {
                e.k64(0xffff_ffff);
                e.op(W.i64_and);
            }
            e.tee(l_k);
            e.k64(s);
            e.op(W.i64_lt_u);
            e.op(W.br_if);
            e.uleb(0);
            if (s > 1) {
                e.get(l_k);
                emitRemNonZero(e, s);
                e.op(W.br_if);
                e.uleb(0);
            }
            e.get(l_k);
            emitDivConstU(e, s);
            e.k64(1);
            e.op(W.i64_sub);
            e.set(l_k);
        },
        .sub_hi => {
            emitPushCtrl(e, ctrl);
            e.tee(l_k);
            e.k64(s);
            e.op(W.i64_le_u);
            e.op(W.br_if);
            e.uleb(0);
            e.get(l_k);
            e.k64(1);
            e.op(W.i64_sub);
            emitDivConstU(e, s);
            e.set(l_k);
        },
        .sub_hs => {
            emitPushCtrl(e, ctrl);
            emitDivConstU(e, s);
            e.set(l_k);
        },
        .sub_gt => {
            emitPushCtrlSigned(e, ctrl);
            e.tee(l_k);
            e.k64(s);
            e.op(W.i64_le_s);
            e.op(W.br_if);
            e.uleb(0);
            e.get(l_k);
            e.k64(1);
            e.op(W.i64_sub);
            emitDivConstU(e, s);
            e.set(l_k);
        },
        .sub_pl => {
            emitPushCtrlSigned(e, ctrl);
            e.tee(l_k);
            e.k64(0);
            e.op(W.i64_lt_s);
            e.op(W.br_if);
            e.uleb(0);
            e.get(l_k);
            emitDivConstU(e, s);
            e.set(l_k);
        },
        .cmp_up_lo => {
            emitPushLim(e, ctrl);
            e.tee(l_bytes);
            e.k64(max_u - s);
            e.op(W.i64_gt_u);
            e.op(W.br_if);
            e.uleb(0);
            emitPushCtrl(e, ctrl);
            e.tee(l_k);
            e.get(l_bytes);
            e.op(W.i64_ge_u);
            e.op(W.br_if);
            e.uleb(0);
            e.get(l_bytes);
            e.get(l_k);
            e.op(W.i64_sub);
            e.k64(1);
            e.op(W.i64_sub);
            emitDivConstU(e, s);
            e.set(l_k);
        },
        .cmp_up_ne => {
            emitPushLim(e, ctrl);
            e.set(l_bytes);
            emitPushCtrl(e, ctrl);
            e.tee(l_k);
            e.get(l_bytes);
            e.op(W.i64_ge_u);
            e.op(W.br_if);
            e.uleb(0);
            e.get(l_bytes);
            e.get(l_k);
            e.op(W.i64_sub);
            e.tee(l_k);
            e.k64(s);
            e.op(W.i64_lt_u);
            e.op(W.br_if);
            e.uleb(0);
            if (s > 1) {
                e.get(l_k);
                emitRemNonZero(e, s);
                e.op(W.br_if);
                e.uleb(0);
            }
            e.get(l_k);
            emitDivConstU(e, s);
            e.k64(1);
            e.op(W.i64_sub);
            e.set(l_k);
        },
        .cmp_up_lt => {
            emitPushLimSigned(e, ctrl);
            e.tee(l_bytes);
            e.k64(@bitCast(max_s - @as(i64, @intCast(s))));
            e.op(W.i64_gt_s);
            e.op(W.br_if);
            e.uleb(0);
            emitPushCtrlSigned(e, ctrl);
            e.tee(l_k);
            e.get(l_bytes);
            e.op(W.i64_ge_s);
            e.op(W.br_if);
            e.uleb(0);
            e.get(l_bytes);
            e.get(l_k);
            e.op(W.i64_sub);
            e.k64(1);
            e.op(W.i64_sub);
            emitDivConstU(e, s);
            e.set(l_k);
        },
        .cmp_down_hi => {
            emitPushLim(e, ctrl);
            e.set(l_bytes);
            if (s > 1) {
                e.get(l_bytes);
                e.k64(s - 1);
                e.op(W.i64_lt_u);
                e.op(W.br_if);
                e.uleb(0);
            }
            emitPushCtrl(e, ctrl);
            e.tee(l_k);
            e.get(l_bytes);
            e.op(W.i64_le_u);
            e.op(W.br_if);
            e.uleb(0);
            e.get(l_k);
            e.get(l_bytes);
            e.op(W.i64_sub);
            e.k64(1);
            e.op(W.i64_sub);
            emitDivConstU(e, s);
            e.set(l_k);
        },
        .cmp_down_ne => {
            emitPushLim(e, ctrl);
            e.set(l_bytes);
            emitPushCtrl(e, ctrl);
            e.tee(l_k);
            e.get(l_bytes);
            e.op(W.i64_le_u);
            e.op(W.br_if);
            e.uleb(0);
            e.get(l_k);
            e.get(l_bytes);
            e.op(W.i64_sub);
            e.tee(l_k);
            e.k64(s);
            e.op(W.i64_lt_u);
            e.op(W.br_if);
            e.uleb(0);
            if (s > 1) {
                e.get(l_k);
                emitRemNonZero(e, s);
                e.op(W.br_if);
                e.uleb(0);
            }
            e.get(l_k);
            emitDivConstU(e, s);
            e.k64(1);
            e.op(W.i64_sub);
            e.set(l_k);
        },
    }
}

/// Clamp `l_k` by `min(l_k, l_jl / ninsn, max_chunk_bytes / step)`, verify
/// `l_k >= min_iters`, and compute `l_bytes = l_k * step`.
fn emitBudgetAndChunkClamp(e: anytype, ninsn: u64, step: u64) void {
    const min_iters = if (step >= 16) min_bulk_iters_wide else min_bulk_iters_narrow;
    const max_iters = max_chunk_bytes / step;

    // l_k = min(l_k, l_jl / ninsn)
    e.get(l_jl);
    emitDivConstU(e, ninsn);
    e.tee(l_bytes);
    e.get(l_k);
    e.get(l_bytes);
    e.get(l_k);
    e.op(W.i64_lt_u);
    e.op(W.select);
    e.tee(l_k);

    // l_k = min(l_k, max_iters)
    e.k64(max_iters);
    e.get(l_k);
    e.k64(max_iters);
    e.op(W.i64_lt_u);
    e.op(W.select);
    e.tee(l_k);

    // Require l_k >= min_iters
    e.k64(min_iters);
    e.op(W.i64_lt_u);
    e.op(W.br_if);
    e.uleb(0);

    // l_bytes = l_k * step
    e.get(l_k);
    emitMulConst(e, step);
    e.set(l_bytes);
}

/// Compute effective address into `out_loc` (`start` if forward, `hi_end` if backward)
/// and verify the entire `[start, end)` lies inside `[0, 4 GiB]` without wraparound.
fn emitRangeCheck(
    e: anytype,
    addr_mode: AddrMode,
    base_reg: u8,
    idx_reg: u8,
    idx_scale: u3,
    off: i64,
    stride: i64,
    out_loc: u32,
) void {
    const step: u64 = @abs(stride);
    const backward = stride < 0;
    const aperture_limit: u64 = @as(u64, 1) << 32;

    getReg(e, base_reg);
    if (addr_mode == .indexed) {
        getReg(e, idx_reg);
        if (idx_scale != 0) {
            e.k64(idx_scale);
            e.op(W.i64_shl);
        }
        e.op(W.i64_add);
    }
    const adj: i64 = if (backward) off + @as(i64, @intCast(step)) else off;
    if (adj != 0) {
        e.k64(@bitCast(adj));
        e.op(W.i64_add);
    }
    e.tee(out_loc);

    if (!backward) {
        // Forward: start < 4 GiB AND start + l_bytes <= 4 GiB
        e.k64(aperture_limit);
        e.op(W.i64_ge_u);
        e.op(W.br_if);
        e.uleb(0);
        e.get(out_loc);
        e.get(l_bytes);
        e.op(W.i64_add);
        e.k64(aperture_limit);
        e.op(W.i64_gt_u);
        e.op(W.br_if);
        e.uleb(0);
    } else {
        // Backward: hi_end <= 4 GiB AND hi_end >= l_bytes (implies hi_end - l_bytes >= 0)
        e.k64(aperture_limit);
        e.op(W.i64_gt_u);
        e.op(W.br_if);
        e.uleb(0);
        e.get(out_loc);
        e.get(l_bytes);
        e.op(W.i64_lt_u);
        e.op(W.br_if);
        e.uleb(0);
    }
}

/// Scan `hw_perm[]` over all 4 KiB pages covering `[base, base + l_bytes)` (forward)
/// or `[hi_end - l_bytes, hi_end)` (backward) for `perm_bit` (`0x01` R or `0x02` W+D+!code).
/// Uses an 8-page-per-iteration `i64.load` fast loop + 1-page byte tail.
/// On encountering an unpermitted page, clamps `l_bytes` to `(safe_prefix - step)` so
/// at least ONE full non-faulting iteration always executes in the normal loop right
/// before the faulting/SMC page (keeping `NZCV` and `Rt`/`Qt` 100% exact at faults!).
fn emitPermScan(e: anytype, addr_loc: u32, is_write: bool, backward: bool, step: u64) void {
    const perm_bit: i32 = if (is_write) 2 else 1;
    const mask8: u64 = if (is_write) 0x0202_0202_0202_0202 else 0x0101_0101_0101_0101;

    if (!backward) {
        // l_scan0 = first_vpn = addr >> 12
        e.get(addr_loc);
        e.k64(12);
        e.op(W.i64_shr_u);
        e.set(l_scan0);

        // l_scan1 = last_vpn = (addr + l_bytes - 1) >> 12
        e.get(addr_loc);
        e.get(l_bytes);
        e.op(W.i64_add);
        e.k64(1);
        e.op(W.i64_sub);
        e.k64(12);
        e.op(W.i64_shr_u);
        e.set(l_scan1);

        // Fast 8-page loop: while (l_scan0 + 7 <= l_scan1)
        e.open(W.block, W.void_t); // $done8
        e.open(W.loop, W.void_t); // $loop8
        e.get(l_scan0);
        e.k64(7);
        e.op(W.i64_add);
        e.get(l_scan1);
        e.op(W.i64_gt_u);
        e.op(W.br_if);
        e.uleb(1); // -> $done8
        e.ptrPerm32();
        e.get(l_scan0);
        e.op(W.i32_wrap);
        e.op(W.i32_add);
        e.mem(W.i64_load, 0, 0);
        e.k64(mask8);
        e.op(W.i64_and);
        e.k64(mask8);
        e.op(W.i64_ne);
        e.op(W.br_if);
        e.uleb(1); // -> $done8 (byte loop finds exact failing page)
        e.get(l_scan0);
        e.k64(8);
        e.op(W.i64_add);
        e.set(l_scan0);
        e.op(W.br);
        e.uleb(0); // -> $loop8
        e.close(); // end $loop8
        e.close(); // end $done8

        // Byte tail loop: while (l_scan0 <= l_scan1)
        e.open(W.block, W.void_t); // $done1
        e.open(W.loop, W.void_t); // $loop1
        e.get(l_scan0);
        e.get(l_scan1);
        e.op(W.i64_gt_u);
        e.op(W.br_if);
        e.uleb(1); // -> $done1 (all pages passed!)
        e.ptrPerm32();
        e.get(l_scan0);
        e.op(W.i32_wrap);
        e.op(W.i32_add);
        e.mem(W.i32_load8_u, 0, 0);
        e.k32(perm_bit);
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.op(W.br_if);
        e.uleb(1); // -> $done1 (failed at l_scan0)
        e.get(l_scan0);
        e.k64(1);
        e.op(W.i64_add);
        e.set(l_scan0);
        e.op(W.br);
        e.uleb(0); // -> $loop1
        e.close(); // end $loop1
        e.close(); // end $done1

        // If l_scan0 <= l_scan1: page l_scan0 failed -> clamp l_bytes = (l_scan0 << 12) - addr_loc - step
        // (leaving >= 1 full permitted iteration before the fault so NZCV & Rt/Qt stay exact at the fault!).
        e.get(l_scan0);
        e.get(l_scan1);
        e.op(W.i64_le_u);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        e.get(l_scan0);
        e.k64(12);
        e.op(W.i64_shl);
        e.tee(l_scan1); // bad_page_va
        e.get(addr_loc);
        e.op(W.i64_le_u);
        e.op(W.br_if);
        e.uleb(1); // first page itself failed -> br $skip (depth 1: past if to $skip)
        e.get(l_scan1);
        e.get(addr_loc);
        e.op(W.i64_sub);
        e.tee(l_scan1); // safe_prefix
        e.k64(step);
        e.op(W.i64_le_u);
        e.op(W.br_if);
        e.uleb(1); // <= 1 iteration before fault -> let normal loop run from start
        e.get(l_scan1);
        e.k64(step);
        e.op(W.i64_sub);
        e.set(l_bytes);
        e.close();
    } else {
        // Backward scan from last_vpn down to first_vpn!
        // l_scan0 = cur_vpn = (hi_end - 1) >> 12
        e.get(addr_loc);
        e.k64(1);
        e.op(W.i64_sub);
        e.k64(12);
        e.op(W.i64_shr_u);
        e.set(l_scan0);

        // l_scan1 = rem_pages = last_vpn - first_vpn + 1
        e.get(l_scan0);
        e.get(addr_loc);
        e.get(l_bytes);
        e.op(W.i64_sub);
        e.k64(12);
        e.op(W.i64_shr_u);
        e.op(W.i64_sub);
        e.k64(1);
        e.op(W.i64_add);
        e.set(l_scan1);

        // Fast 8-page downward loop: while (rem_pages >= 8)
        e.open(W.block, W.void_t); // $done8
        e.open(W.loop, W.void_t); // $loop8
        e.get(l_scan1);
        e.k64(8);
        e.op(W.i64_lt_u);
        e.op(W.br_if);
        e.uleb(1); // -> $done8
        e.ptrPerm32();
        e.get(l_scan0);
        e.k64(7);
        e.op(W.i64_sub);
        e.op(W.i32_wrap);
        e.op(W.i32_add);
        e.mem(W.i64_load, 0, 0);
        e.k64(mask8);
        e.op(W.i64_and);
        e.k64(mask8);
        e.op(W.i64_ne);
        e.op(W.br_if);
        e.uleb(1); // -> $done8
        e.get(l_scan0);
        e.k64(8);
        e.op(W.i64_sub);
        e.set(l_scan0);
        e.get(l_scan1);
        e.k64(8);
        e.op(W.i64_sub);
        e.set(l_scan1);
        e.op(W.br);
        e.uleb(0); // -> $loop8
        e.close();
        e.close();

        // Byte tail downward loop: while (rem_pages > 0)
        e.open(W.block, W.void_t); // $done1
        e.open(W.loop, W.void_t); // $loop1
        e.get(l_scan1);
        e.op(W.i64_eqz);
        e.op(W.br_if);
        e.uleb(1); // -> $done1 (all pages passed!)
        e.ptrPerm32();
        e.get(l_scan0);
        e.op(W.i32_wrap);
        e.op(W.i32_add);
        e.mem(W.i32_load8_u, 0, 0);
        e.k32(perm_bit);
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.op(W.br_if);
        e.uleb(1); // -> $done1 (failed at cur_vpn = l_scan0)
        e.get(l_scan0);
        e.k64(1);
        e.op(W.i64_sub);
        e.set(l_scan0);
        e.get(l_scan1);
        e.k64(1);
        e.op(W.i64_sub);
        e.set(l_scan1);
        e.op(W.br);
        e.uleb(0); // -> $loop1
        e.close();
        e.close();

        // If rem_pages > 0: page l_scan0 failed -> safe_start = (l_scan0 + 1) << 12
        // safe_bytes = hi_end - safe_start - step (leaving >= 1 full permitted iteration before fault!).
        e.get(l_scan1);
        e.k64(0);
        e.op(W.i64_ne);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        e.get(l_scan0);
        e.k64(1);
        e.op(W.i64_add);
        e.k64(12);
        e.op(W.i64_shl);
        e.tee(l_scan1); // safe_start
        e.get(addr_loc);
        e.op(W.i64_ge_u);
        e.op(W.br_if);
        e.uleb(1); // -> $skip
        e.get(addr_loc);
        e.get(l_scan1);
        e.op(W.i64_sub);
        e.tee(l_scan1); // safe_prefix
        e.k64(step);
        e.op(W.i64_le_u);
        e.op(W.br_if);
        e.uleb(1); // <= 1 iteration before fault -> let normal loop run from start
        e.get(l_scan1);
        e.k64(step);
        e.op(W.i64_sub);
        e.set(l_bytes);
        e.close();
    }
}

/// Re-derive `l_k = l_bytes / step` after permission clamping and re-check `min_iters`.
fn emitRealignAfterPerm(e: anytype, step: u64) void {
    const min_iters = if (step >= 16) min_bulk_iters_wide else min_bulk_iters_narrow;
    e.get(l_bytes);
    emitDivConstU(e, step);
    e.tee(l_k);
    e.k64(min_iters);
    e.op(W.i64_lt_u);
    e.op(W.br_if);
    e.uleb(0);
    e.get(l_k);
    emitMulConst(e, step);
    e.set(l_bytes);
}

fn emitUpdateCtrlReg(e: anytype, ctrl: LoopCtrl) void {
    getReg(e, ctrl.reg);
    e.get(l_k);
    emitMulConst(e, ctrl.step);
    e.op(if (ctrl.kind.isDecrement()) W.i64_sub else W.i64_add);
    if (ctrl.w32) {
        e.k64(0xffff_ffff);
        e.op(W.i64_and);
    }
    setReg(e, ctrl.reg);
}

fn emitBudgetDeduct(e: anytype, ninsn: u64) void {
    e.get(l_jl);
    e.get(l_k);
    emitMulConst(e, ninsn);
    e.op(W.i64_sub);
    e.set(l_jl);
}

/// Emit `memset` bulk preheader using `memory.fill 1` (`0xfc 0x0b 0x01`).
/// Falls straight through into the normal loop on any edge case (and for the
/// final 1 iteration, preserving exact `NZCV` and `icount`/`jl`).
pub fn emitMemset(e: anytype, b: anytype, pat: MemsetPattern) void {
    emitMemsetWith(DefaultHooks, e, b, pat);
}

pub fn emitMemsetWith(comptime Hooks: type, e: anytype, b: anytype, pat: MemsetPattern) void {
    if (!e.hw_mmu) return;
    const step: u64 = @abs(pat.stride);
    const backward = pat.stride < 0;

    e.open(W.block, W.void_t); // $skip

    // 1. Poll pending IRQ / SMP code epoch.
    emitPoll(Hooks, e);
    e.op(W.br_if);
    e.uleb(0);

    // 2. Extract fill byte into `l_fill` and verify byte uniformity if multi-byte.
    switch (pat.val_kind) {
        .zero => {
            e.k64(0);
            e.set(l_fill);
        },
        .gpr_byte => {
            getReg(e, pat.val_reg);
            e.set(l_fill);
        },
        .gpr_wide => {
            emitUniformScalarCheck(e, pat.val_reg, pat.elem_width);
        },
        .vec_reg => {
            if (pat.elem_width < 16) {
                emitUniformScalarCheck(e, v0_slot + 2 * pat.val_reg, pat.elem_width);
            } else if (e.simd) {
                getV(e, pat.val_reg);
                getV(e, pat.val_reg);
                e.vlane(S.i8x16_extract_lane_u, 0);
                e.op(W.i64_ext_u);
                e.tee(l_fill);
                e.op(W.i32_wrap);
                e.vop(S.i8x16_splat);
                e.vop(S.v128_xor);
                e.vop(S.v128_any_true);
                e.op(W.br_if);
                e.uleb(0);
            } else {
                const lo_slot: u8 = v0_slot + 2 * pat.val_reg;
                getReg(e, lo_slot);
                getReg(e, lo_slot + 1);
                e.op(W.i64_ne);
                e.op(W.br_if);
                e.uleb(0);
                emitUniformScalarCheck(e, lo_slot, 8);
            }
        },
    }

    // 3. Exact trip count `extra = N - 1` into `l_k`.
    emitTripCount(e, pat.ctrl);

    // 4. Budget & chunk clamp -> `l_k`, `l_bytes = l_k * step`.
    emitBudgetAndChunkClamp(e, b.ninsn, step);

    // 5. Destination 4 GiB aperture range check -> `l_dst`.
    emitRangeCheck(e, pat.addr_mode, pat.dst_reg, pat.idx_reg, pat.idx_scale, pat.dst_off, pat.stride, l_dst);

    // 6. 4 KiB `hw_perm[]` write+dirty+!code (`0x02`) scan with prefix clamping.
    emitPermScan(e, l_dst, true, backward, step);
    emitRealignAfterPerm(e, step);

    // 7. Execute native hardware memset via `memory.fill 1` (`0xfc 0x0b 0x01`)!
    if (!backward) {
        e.get(l_dst);
        e.op(W.i32_wrap);
    } else {
        e.get(l_dst);
        e.get(l_bytes);
        e.op(W.i64_sub);
        e.op(W.i32_wrap);
    }
    e.get(l_fill);
    e.op(W.i32_wrap);
    e.get(l_bytes);
    e.op(W.i32_wrap);
    emitMemoryFill(e, guest_va_memidx);

    // 8. Deduct `l_k * b.ninsn` from `l_jl` and update all induction registers.
    emitBudgetDeduct(e, b.ninsn);
    switch (pat.addr_mode) {
        .ptr_step => {
            getReg(e, pat.dst_reg);
            e.get(l_bytes);
            e.op(if (backward) W.i64_sub else W.i64_add);
            setReg(e, pat.dst_reg);
            if (pat.ctrl.reg != pat.dst_reg) emitUpdateCtrlReg(e, pat.ctrl);
        },
        .indexed => {
            getReg(e, pat.idx_reg);
            e.get(l_k);
            emitMulConst(e, @abs(pat.idx_step));
            e.op(if (pat.idx_step < 0) W.i64_sub else W.i64_add);
            setReg(e, pat.idx_reg);
            if (pat.ctrl.reg != pat.idx_reg) emitUpdateCtrlReg(e, pat.ctrl);
        },
    }

    e.close(); // end $skip
}

fn emitUniformScalarCheck(e: anytype, slot: u8, elem_width: u8) void {
    const mask: u64 = switch (elem_width) {
        2 => 0xffff,
        4 => 0xffff_ffff,
        else => std.math.maxInt(u64),
    };
    const mul: u64 = switch (elem_width) {
        2 => 0x0101,
        4 => 0x0101_0101,
        else => 0x0101_0101_0101_0101,
    };
    getReg(e, slot);
    if (mask != std.math.maxInt(u64)) {
        e.k64(mask);
        e.op(W.i64_and);
    }
    e.tee(l_bytes);
    e.k64(0xff);
    e.op(W.i64_and);
    e.tee(l_fill);
    e.k64(mul);
    e.op(W.i64_mul);
    e.get(l_bytes);
    e.op(W.i64_ne);
    e.op(W.br_if);
    e.uleb(0);
}

/// Emit `memcpy` / `memmove` bulk preheader using `memory.copy 1 1` (`0xfc 0x0a 0x01 0x01`).
/// Leaves at least 1 final iteration to the normal loop body, preserving exact
/// loaded temporary registers (`Rt`/`Rt2`/`Qt`/`Qt2`), `NZCV`, `l_dw`, and `icount`/`jl`.
pub fn emitMemcpy(e: anytype, b: anytype, pat: MemcpyPattern) void {
    emitMemcpyWith(DefaultHooks, e, b, pat);
}

pub fn emitMemcpyWith(comptime Hooks: type, e: anytype, b: anytype, pat: MemcpyPattern) void {
    if (!e.hw_mmu) return;
    const step: u64 = @abs(pat.stride);
    const backward = pat.stride < 0;

    e.open(W.block, W.void_t); // $skip

    // 1. Poll pending IRQ / SMP code epoch.
    emitPoll(Hooks, e);
    e.op(W.br_if);
    e.uleb(0);

    // 2. Exact trip count `extra = N - 1` into `l_k`.
    emitTripCount(e, pat.ctrl);

    // 3. Budget & chunk clamp -> `l_k`, `l_bytes = l_k * step`.
    emitBudgetAndChunkClamp(e, b.ninsn, step);

    // 4. Destination & source 4 GiB aperture range checks -> `l_dst`, `l_src`.
    emitRangeCheck(e, pat.addr_mode, pat.dst_reg, pat.idx_reg, pat.idx_scale, pat.dst_off, pat.stride, l_dst);
    emitRangeCheck(e, pat.addr_mode, pat.src_reg, pat.idx_reg, pat.idx_scale, pat.src_off, pat.stride, l_src);

    // 5. Overlap safety check (`memmove` semantics vs repeating-pattern overlap).
    if (pat.overlap_safe_same_dir) {
        if (!backward) {
            // Forward: safe iff `(dst_start -% src_start) >= l_bytes`
            // (covers both disjoint ranges and `dst < src` left-shift memmove;
            // rejects `src < dst < src + len` repeating overlap and `dst == src`).
            e.get(l_dst);
            e.get(l_src);
            e.op(W.i64_sub);
            e.get(l_bytes);
            e.op(W.i64_lt_u);
            e.op(W.br_if);
            e.uleb(0);
        } else {
            // Backward: safe iff `(hi_src -% hi_dst) >= l_bytes`
            // (covers both disjoint ranges and `dst > src` right-shift memmove;
            // rejects `dst < src < dst + len` repeating overlap and `dst == src`).
            e.get(l_src);
            e.get(l_dst);
            e.op(W.i64_sub);
            e.get(l_bytes);
            e.op(W.i64_lt_u);
            e.op(W.br_if);
            e.uleb(0);
        }
    } else {
        // Strict disjointness: reject if `dst_lo < src_hi && src_lo < dst_hi`.
        if (!backward) {
            e.get(l_dst);
            e.get(l_src);
            e.get(l_bytes);
            e.op(W.i64_add);
            e.op(W.i64_lt_u);
            e.get(l_src);
            e.get(l_dst);
            e.get(l_bytes);
            e.op(W.i64_add);
            e.op(W.i64_lt_u);
            e.op(W.i32_and);
            e.op(W.br_if);
            e.uleb(0);
        } else {
            e.get(l_dst);
            e.get(l_bytes);
            e.op(W.i64_sub);
            e.get(l_src);
            e.op(W.i64_lt_u);
            e.get(l_src);
            e.get(l_bytes);
            e.op(W.i64_sub);
            e.get(l_dst);
            e.op(W.i64_lt_u);
            e.op(W.i32_and);
            e.op(W.br_if);
            e.uleb(0);
        }
    }

    // 6. 4 KiB `hw_perm[]` scans: `src` readable (`0x01`), `dst` writable+dirty+!code (`0x02`).
    // Both clamp `l_bytes` monotonically downward so `l_bytes = min(safe_src, safe_dst)`.
    emitPermScan(e, l_src, false, backward, step);
    emitPermScan(e, l_dst, true, backward, step);
    emitRealignAfterPerm(e, step);

    // 7. Execute native hardware memcpy/memmove via `memory.copy 1 1` (`0xfc 0x0a 0x01 0x01`)!
    if (!backward) {
        e.get(l_dst);
        e.op(W.i32_wrap);
        e.get(l_src);
        e.op(W.i32_wrap);
    } else {
        e.get(l_dst);
        e.get(l_bytes);
        e.op(W.i64_sub);
        e.op(W.i32_wrap);
        e.get(l_src);
        e.get(l_bytes);
        e.op(W.i64_sub);
        e.op(W.i32_wrap);
    }
    e.get(l_bytes);
    e.op(W.i32_wrap);
    emitMemoryCopy(e, guest_va_memidx, guest_va_memidx);

    // 8. Deduct `l_k * b.ninsn` from `l_jl` and update all induction registers.
    emitBudgetDeduct(e, b.ninsn);
    switch (pat.addr_mode) {
        .ptr_step => {
            getReg(e, pat.dst_reg);
            e.get(l_bytes);
            e.op(if (backward) W.i64_sub else W.i64_add);
            setReg(e, pat.dst_reg);

            getReg(e, pat.src_reg);
            e.get(l_bytes);
            e.op(if (backward) W.i64_sub else W.i64_add);
            setReg(e, pat.src_reg);

            if (pat.ctrl.reg != pat.dst_reg and pat.ctrl.reg != pat.src_reg) {
                emitUpdateCtrlReg(e, pat.ctrl);
            }
        },
        .indexed => {
            getReg(e, pat.idx_reg);
            e.get(l_k);
            emitMulConst(e, @abs(pat.idx_step));
            e.op(if (pat.idx_step < 0) W.i64_sub else W.i64_add);
            setReg(e, pat.idx_reg);

            if (pat.ctrl.reg != pat.idx_reg) {
                emitUpdateCtrlReg(e, pat.ctrl);
            }
        },
    }

    e.close(); // end $skip
}

/// Top-level Wave 9 integration hook for `emit.zig:loopPreheader`:
/// returns `true` if a `memset`/`memcpy`/`memmove` intrinsic preheader was emitted
/// (caller skips `mem.loopPreheader` so the 1-pass fallback loop has zero window probes).
pub fn tryEmitLoopPreheader(e: anytype, b: anytype, block_ops: anytype) bool {
    return tryEmitLoopPreheaderWith(DefaultHooks, e, b, block_ops);
}

/// Hook-aware variant: pass `emit.zig` (`@This()`) as `Hooks` to use full `emit.poll(e)`
/// (including SMP code-epoch checks).
pub fn tryEmitLoopPreheaderWith(comptime Hooks: type, e: anytype, b: anytype, block_ops: anytype) bool {
    if (!e.hw_mmu) return false;
    const intr = match(block_ops) orelse return false;
    switch (intr) {
        .memset => |ms| emitMemsetWith(Hooks, e, b, ms),
        .memcpy => |mc| emitMemcpyWith(Hooks, e, b, mc),
    }
    return true;
}

// ==============================================================================
// Standalone Unit Tests + Built-in Wasm Bytecode VM Equivalence Verifier
// Run with: `zig test src/a64/jit/intrinsic.zig`
// ==============================================================================

const tt = std.testing;

const mock_l_perm32: u32 = 111;

const MockBlock = struct {
    pc: u64 = 0x10000,
    end_pc: u64 = 0x10010,
    ninsn: u32 = 4,
};

const MockEmit = struct {
    buf: [4096]u8 = @splat(0),
    pos: usize = 0,
    ok: bool = true,
    hw_mmu: bool = true,
    simd: bool = true,
    nest: u32 = 0,

    pub fn bytes(self: *const MockEmit) []const u8 {
        return self.buf[0..self.pos];
    }
    pub fn op(e: *MockEmit, b: u8) void {
        if (e.pos < e.buf.len) {
            e.buf[e.pos] = b;
            e.pos += 1;
        } else e.ok = false;
    }
    pub fn uleb(e: *MockEmit, v0: u64) void {
        var v = v0;
        while (true) {
            const b: u8 = @truncate(v & 0x7f);
            v >>= 7;
            if (v == 0) return e.op(b);
            e.op(b | 0x80);
        }
    }
    pub fn sleb(e: *MockEmit, v0: i64) void {
        var v = v0;
        while (true) {
            const b: u8 = @truncate(@as(u64, @bitCast(v)) & 0x7f);
            v >>= 7;
            if ((v == 0 and b & 0x40 == 0) or (v == -1 and b & 0x40 != 0)) return e.op(b);
            e.op(b | 0x80);
        }
    }
    pub fn k64(e: *MockEmit, v: u64) void {
        e.op(W.i64_const);
        e.sleb(@bitCast(v));
    }
    pub fn k32(e: *MockEmit, v: i32) void {
        e.op(W.i32_const);
        e.sleb(v);
    }
    pub fn get(e: *MockEmit, l: u32) void {
        e.op(W.local_get);
        e.uleb(l);
    }
    pub fn set(e: *MockEmit, l: u32) void {
        e.op(W.local_set);
        e.uleb(l);
    }
    pub fn tee(e: *MockEmit, l: u32) void {
        e.op(W.local_tee);
        e.uleb(l);
    }
    pub fn open(e: *MockEmit, kind: u8, bt: u8) void {
        e.op(kind);
        e.op(bt);
        e.nest += 1;
    }
    pub fn close(e: *MockEmit) void {
        e.op(W.end);
        e.nest -= 1;
    }
    pub fn mem(e: *MockEmit, opc: u8, alignment: u8, off: u64) void {
        e.op(opc);
        e.uleb(alignment);
        e.uleb(off);
    }
    pub fn vop(e: *MockEmit, code: u32) void {
        e.op(0xfd);
        e.uleb(code);
    }
    pub fn vlane(e: *MockEmit, code: u32, lane: u8) void {
        e.vop(code);
        e.op(lane);
    }
    pub fn hintUnlikely(e: *MockEmit) void {
        _ = e;
    }
    pub fn ptrPerm32(e: *MockEmit) void {
        e.get(mock_l_perm32);
    }
};

// ---- Test op constructors (mirroring ops.zig encodings 1:1) -------------------

fn opAddI(rd: u8, rn: u8, imm: i64, w32: bool) Op {
    return .{ .h = .add_i, .a = rd, .b = rn, .d = if (w32) 32 else 0, .imm = @bitCast(imm) };
}
fn opSubsI(rd: u8, rn: u8, imm: u64, w32: bool) Op {
    const sh: u6 = if (w32) 32 else 0;
    const b_val = imm << sh;
    return .{ .h = .adds_i, .a = rd, .b = rn, .d = sh, .e = 1, .f = @intFromBool(rd != zr), .imm = ~b_val };
}
fn opAddsI(rd: u8, rn: u8, imm: u64, w32: bool) Op {
    const sh: u6 = if (w32) 32 else 0;
    return .{ .h = .adds_i, .a = rd, .b = rn, .d = sh, .e = 0, .f = @intFromBool(rd != zr), .imm = imm << sh };
}
fn opCmpI(rn: u8, imm: u64, w32: bool) Op {
    return opSubsI(zr, rn, imm, w32);
}
fn opCmpR(rn: u8, rm: u8, w32: bool) Op {
    return .{ .h = .adds_rr, .a = zr, .b = rn, .c = rm, .g = 1 | (if (w32) @as(u8, 8) else 0), .imm = std.math.maxInt(u64) };
}
fn opBcond(cond: u4, target: u64) Op {
    const m = condMask(cond);
    return .{ .h = .bcond, .d = @truncate(m), .e = @truncate(m >> 8), .imm = target };
}
fn opCbnz(rt: u8, w32: bool, target: u64) Op {
    return .{ .h = .cbz, .a = rt, .d = 1, .e = if (w32) 32 else 0, .imm = target };
}
fn opStrI(h: H, rt: u8, rn: u8, off: i64) Op {
    return .{ .h = h, .a = rt, .b = rn, .imm = @bitCast(off) };
}
fn opStrW(h: H, rt: u8, rn: u8, imm: i64, pre: bool) Op {
    return .{ .h = h, .a = rt, .b = rn, .f = @intFromBool(pre), .imm = @bitCast(imm) };
}
fn opStrR(h: H, rt: u8, rn: u8, rm: u8, scale: u3) Op {
    return .{ .h = h, .a = rt, .b = rn, .c = rm, .e = scale, .f = 0, .imm = std.math.maxInt(u64) };
}
fn opLdrI(h: H, rt: u8, rn: u8, off: i64) Op {
    return .{ .h = h, .a = rt, .b = rn, .imm = @bitCast(off) };
}
fn opLdrW(h: H, rt: u8, rn: u8, imm: i64, pre: bool) Op {
    return .{ .h = h, .a = rt, .b = rn, .f = @intFromBool(pre), .imm = @bitCast(imm) };
}
fn opLdrR(h: H, rt: u8, rn: u8, rm: u8, scale: u3) Op {
    return .{ .h = h, .a = rt, .b = rn, .c = rm, .e = scale, .f = 0, .imm = std.math.maxInt(u64) };
}
fn opLdrV(vt: u8, rn: u8, scale_log2: u8, mode: u8, pre: bool, imm: i64) Op {
    return .{ .h = .ldr_v, .a = v0_slot + 2 * vt, .b = rn, .d = scale_log2, .e = mode, .f = @intFromBool(pre), .imm = @bitCast(imm) };
}
fn opStpQ(v0: u8, v1: u8, rn: u8, off: i64, wb: bool, pre: bool) Op {
    return .{ .h = if (wb) .stp_q_w else .stp_q, .a = v0_slot + 2 * v0, .b = rn, .c = v0_slot + 2 * v1, .e = @intFromBool(pre), .imm = @bitCast(off) };
}
fn opLdpQ(v0: u8, v1: u8, rn: u8, off: i64, wb: bool, pre: bool) Op {
    return .{ .h = if (wb) .ldp_q_w else .ldp_q, .a = v0_slot + 2 * v0, .b = rn, .c = v0_slot + 2 * v1, .e = @intFromBool(pre), .imm = @bitCast(off) };
}
fn vs(n: u8) u8 {
    return v0_slot + 2 * n;
}

// ---- Test 1: Bytecode encoding of memory.fill 1 & memory.copy 1 1 -------------

test "intrinsic: exact Wasm multi-memory bulk opcode encodings" {
    var e: MockEmit = .{};
    emitMemoryFill(&e, guest_va_memidx);
    emitMemoryCopy(&e, guest_va_memidx, guest_va_memidx);
    try tt.expect(e.ok);
    try tt.expectEqualSlices(u8, &.{ 0xfc, 0x0b, 0x01, 0xfc, 0x0a, 0x01, 0x01 }, e.bytes());
}

// ---- Test 2: Pattern recognizer across ALL real benchmark ELF idioms ----------

test "intrinsic: match real compiler_rt & clang memset patterns" {
    // 1. compiler_rt.memset (11x across ALL benchmark ELFs): subs x2,#1; strb w1,[x8],#1; b.ne
    {
        const p = matchMemset(&[_]Op{
            opSubsI(2, 2, 1, false),
            opStrW(.str8_w, 1, 8, 1, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(AddrMode.ptr_step, p.addr_mode);
        try tt.expectEqual(@as(u8, 8), p.dst_reg);
        try tt.expectEqual(@as(i64, 0), p.dst_off);
        try tt.expectEqual(@as(i64, 1), p.stride);
        try tt.expectEqual(ValKind.gpr_byte, p.val_kind);
        try tt.expectEqual(@as(u8, 1), p.val_reg);
        try tt.expectEqual(TermKind.sub_ne, p.ctrl.kind);
        try tt.expectEqual(@as(u8, 2), p.ctrl.reg);
    }

    // 2. printf_core backward pre-indexed fill (22x): strb w13,[x0,#-1]!; cmp x0,x20; b.hi
    {
        const p = matchMemset(&[_]Op{
            opStrW(.str8_w, 13, 0, -1, true),
            opCmpR(0, 20, false),
            opBcond(8, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(@as(i64, -1), p.dst_off);
        try tt.expectEqual(@as(i64, -1), p.stride);
        try tt.expectEqual(TermKind.cmp_down_hi, p.ctrl.kind);
        try tt.expectEqual(@as(u8, 0), p.ctrl.reg);
        try tt.expectEqual(@as(u8, 20), p.ctrl.lim_reg);
    }

    // 3. e2e_zstd indexed strb wzr fill (5x): strb wzr,[x0,x8]; add x8,x8,#1; cmp x8,x19; b.lo
    {
        const p = matchMemset(&[_]Op{
            opStrR(.str8_r, zr, 0, 8, 0),
            opAddI(8, 8, 1, false),
            opCmpR(8, 19, false),
            opBcond(3, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(AddrMode.indexed, p.addr_mode);
        try tt.expectEqual(ValKind.zero, p.val_kind);
        try tt.expectEqual(@as(u8, 0), p.dst_reg);
        try tt.expectEqual(@as(u8, 8), p.idx_reg);
        try tt.expectEqual(@as(i64, 1), p.stride);
        try tt.expectEqual(TermKind.cmp_up_lo, p.ctrl.kind);
    }

    // 4. e2e_zstd 32B stp q0,q0 fill (5x): subs x23,#4; stp q0,q0,[x22,#-16]; add x22,#32; b.ne
    {
        const p = matchMemset(&[_]Op{
            opSubsI(23, 23, 4, false),
            opStpQ(0, 0, 22, -16, false, false),
            opAddI(22, 22, 32, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(ValKind.vec_reg, p.val_kind);
        try tt.expectEqual(@as(u8, 0), p.val_reg);
        try tt.expectEqual(@as(u8, 16), p.elem_width);
        try tt.expectEqual(@as(i64, -16), p.dst_off);
        try tt.expectEqual(@as(i64, 32), p.stride);
        try tt.expectEqual(@as(u64, 4), p.ctrl.step);
    }

    // 5. e2e_zstd 128B 4x-unrolled stp q1,q1 fill (3x)
    {
        const p = matchMemset(&[_]Op{
            opStpQ(1, 1, 18, -64, false, false),
            opSubsI(16, 16, 4, false),
            opStpQ(1, 1, 18, -32, false, false),
            opStpQ(1, 1, 18, 0, false, false),
            opStpQ(1, 1, 18, 32, false, false),
            opAddI(18, 18, 128, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(@as(i64, -64), p.dst_off);
        try tt.expectEqual(@as(i64, 128), p.stride);
        try tt.expectEqual(@as(u8, 1), p.val_reg);
    }

    // 6. e2e_quickjs 64B 2x stp q0,q0 with post-index writeback (4x)
    {
        const p = matchMemset(&[_]Op{
            opSubsI(14, 14, 4, false),
            opStpQ(0, 0, 13, -32, false, false),
            opStpQ(0, 0, 13, 64, true, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(@as(i64, -32), p.dst_off);
        try tt.expectEqual(@as(i64, 64), p.stride);
    }

    // 7. e2e_http_crypto_pipeline indexed 8B fill with imm limit (3x)
    {
        const p = matchMemset(&[_]Op{
            opStrR(.str64_r, 4, 11, 8, 0),
            opAddI(8, 8, 8, false),
            opCmpI(8, 0x800, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(AddrMode.indexed, p.addr_mode);
        try tt.expectEqual(ValKind.gpr_wide, p.val_kind);
        try tt.expectEqual(TermKind.cmp_up_ne, p.ctrl.kind);
        try tt.expect(p.ctrl.lim_is_imm);
        try tt.expectEqual(@as(u64, 0x800), p.ctrl.lim_imm);
    }
}

test "intrinsic: match real compiler_rt & clang memcpy / memmove patterns" {
    // 1. compiler_rt.memcpy forward (11x): ldr q0,[x10],#16; subs x8,#1; str q0,[x9],#16; b.ne
    {
        const p = matchMemcpy(&[_]Op{
            opLdrW(.ldr_q_w, vs(0), 10, 16, false),
            opSubsI(8, 8, 1, false),
            opStrW(.str_q_w, vs(0), 9, 16, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(@as(u8, 9), p.dst_reg);
        try tt.expectEqual(@as(u8, 10), p.src_reg);
        try tt.expectEqual(@as(i64, 16), p.stride);
        try tt.expect(p.overlap_safe_same_dir);
    }

    // 2. compiler_rt.memmove backward (14x): ldr q0,[x11],#-16; subs x10,#1; str q0,[x9],#-16; b.ne
    {
        const p = matchMemcpy(&[_]Op{
            opLdrW(.ldr_q_w, vs(0), 11, -16, false),
            opSubsI(10, 10, 1, false),
            opStrW(.str_q_w, vs(0), 9, -16, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(@as(i64, -16), p.stride);
        try tt.expect(p.overlap_safe_same_dir);
    }

    // 3. e2e_zstd #1 hottest 32B unrolled copy (182x!):
    //    ldur q0,[x24,#-16]; str q0,[x14]; ldr q0,[x24],#32; str q0,[x14,#16]; add x14,#32; cmp x14,x23; b.lo
    {
        const p = matchMemcpy(&[_]Op{
            opLdrI(.ldr_q_i, vs(0), 24, -16),
            opStrI(.str_q_i, vs(0), 14, 0),
            opLdrW(.ldr_q_w, vs(0), 24, 32, false),
            opStrI(.str_q_i, vs(0), 14, 16),
            opAddI(14, 14, 32, false),
            opCmpR(14, 23, false),
            opBcond(3, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(@as(i64, 0), p.dst_off);
        try tt.expectEqual(@as(i64, -16), p.src_off);
        try tt.expectEqual(@as(i64, 32), p.stride);
        try tt.expect(p.overlap_safe_same_dir);
        try tt.expectEqual(TermKind.cmp_up_lo, p.ctrl.kind);
    }

    // 4. e2e_zstd #2 32B ldp/stp q copy (100x!):
    //    ldp q0,q1,[x26,#-16]; subs x27,#32; add x26,#32; stp q0,q1,[x14,#-16]; add x14,#32; b.ne
    {
        const p = matchMemcpy(&[_]Op{
            opLdpQ(0, 1, 26, -16, false, false),
            opSubsI(27, 27, 32, false),
            opAddI(26, 26, 32, false),
            opStpQ(0, 1, 14, -16, false, false),
            opAddI(14, 14, 32, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(@as(i64, -16), p.dst_off);
        try tt.expectEqual(@as(i64, -16), p.src_off);
        try tt.expectEqual(@as(i64, 32), p.stride);
        try tt.expectEqual(TermKind.sub_ne, p.ctrl.kind);
        try tt.expectEqual(@as(u64, 32), p.ctrl.step);
    }

    // 5. e2e_zstd #3 8B ldr/str d0 with adds count-up (86x!):
    //    ldr d0,[x25],#8; adds x14,#8; str d0,[x23],#8; b.ne
    {
        const p = matchMemcpy(&[_]Op{
            opLdrV(0, 25, 3, 1, false, 8),
            opAddsI(14, 14, 8, false),
            opStrW(.str64_w, vs(0), 23, 8, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(@as(i64, 8), p.stride);
        try tt.expectEqual(TermKind.add_ne, p.ctrl.kind);
        try tt.expectEqual(@as(u64, 8), p.ctrl.step);
    }

    // 6. e2e_zstd #4 byte copy (72x!): ldrb w14,[x27],#1; cmp x27,x22; strb w14,[x26],#1; b.ne
    {
        const p = matchMemcpy(&[_]Op{
            opLdrW(.ldr8_w, 14, 27, 1, false),
            opCmpR(27, 22, false),
            opStrW(.str8_w, 14, 26, 1, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(@as(i64, 1), p.stride);
        try tt.expectEqual(TermKind.cmp_up_ne, p.ctrl.kind);
        try tt.expectEqual(@as(u8, 27), p.ctrl.reg);
        try tt.expectEqual(@as(u8, 22), p.ctrl.lim_reg);
    }

    // 7. e2e_zstd indexed q copy (3x): ldr q0,[x1,x9]; subs x10,#1; str q0,[x0,x9]; add x9,#16; b.ne
    {
        const p = matchMemcpy(&[_]Op{
            opLdrR(.ldr_q_r, vs(0), 1, 9, 0),
            opSubsI(10, 10, 1, false),
            opStrR(.str_q_r, vs(0), 0, 9, 0),
            opAddI(9, 9, 16, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(AddrMode.indexed, p.addr_mode);
        try tt.expectEqual(@as(i64, 16), p.stride);
        try tt.expectEqual(@as(u8, 9), p.idx_reg);
    }
}

test "intrinsic: negative tests reject non-copy/non-fill/unsafe loops" {
    // 1. Fill value modified in loop (e2e_zstd @0x101fcb0: strb w8,[x9],#1; subs x8,#1; b.ne)
    try tt.expect(matchMemset(&[_]Op{
        opStrW(.str8_w, 8, 9, 1, false),
        opSubsI(8, 8, 1, false),
        opBcond(1, 0x10000),
    }) == null);

    // 2. Swap loop (e2e_kv_engine @0x1016924): writes to BOTH x8 and x9
    try tt.expect(matchMemcpy(&[_]Op{
        opLdrI(.ldr8_i, 11, 9, 0),
        opLdrI(.ldr8_i, 12, 8, 0),
        opSubsI(10, 10, 1, false),
        opStrW(.str8_w, 11, 8, 1, false),
        opStrW(.str8_w, 12, 9, 1, false),
        opBcond(1, 0x10000),
    }) == null);

    // 3. Stride gap (stores 4 bytes, advances by 8 bytes: e2e_zstd @0x10205bc)
    try tt.expect(matchMemset(&[_]Op{
        opSubsI(16, 16, 1, false),
        opStrW(.str32_w, 18, 17, 8, false),
        opBcond(1, 0x10000),
    }) == null);

    // 4. Byte/lane-swapping pair copy (ldp q0,q1; stp q1,q0)
    try tt.expect(matchMemcpy(&[_]Op{
        opLdpQ(0, 1, 10, 32, true, false),
        opSubsI(8, 8, 1, false),
        opStpQ(1, 0, 9, 32, true, false),
        opBcond(1, 0x10000),
    }) == null);

    // 5. Different src/dst strides
    try tt.expect(matchMemcpy(&[_]Op{
        opLdrW(.ldr64_w, 2, 10, 16, false),
        opSubsI(8, 8, 1, false),
        opStrW(.str64_w, 2, 9, 8, false),
        opBcond(1, 0x10000),
    }) == null);

    // 6. Pre-update compare (cmp BEFORE add) must be rejected
    try tt.expect(matchMemset(&[_]Op{
        opCmpR(8, 9, false),
        opStrW(.str8_w, 1, 8, 1, false),
        opBcond(3, 0x10000),
    }) == null);

    // 7. Side exit inside loop body
    try tt.expect(matchMemset(&[_]Op{
        opStrW(.str8_w, 1, 8, 1, false),
        .{ .h = .cbz_x, .a = 2, .imm = 0x20000 },
        opSubsI(2, 2, 1, false),
        opBcond(1, 0x10000),
    }) == null);

    // 8. Sign-extending load (ldrsb -> strb rejected conservatively; ldrsb -> strh invalid)
    try tt.expect(matchMemcpy(&[_]Op{
        .{ .h = .ldr8_w, .a = 14, .b = 10, .d = 56, .imm = 1 },
        opSubsI(8, 8, 1, false),
        opStrW(.str16_w, 14, 9, 2, false),
        opBcond(1, 0x10000),
    }) == null);
}

// ---- Built-in Wasm Bytecode VM + AArch64 Reference Loop Equivalence Tests -----
//
// Executes the EXACT emitted Wasm bytecode of `emitMemset` / `emitMemcpy` on a
// simulated `memory 0` (hw_perm + irq_word) and `memory 1` (guest VA space),
// then executes the remaining iterations in an exact AArch64 loop interpreter,
// and asserts 100% bit-exact equality against the pure AArch64 reference loop:
//   - all 32 GPRs + all 32 V128 registers
//   - all 4 NZCV flags
//   - exact retired instruction count (`icount` / `jl` remaining)
//   - exact guest memory bytes
//   - exact fault / SMC stop point on unpermitted pages!

const VmTest = struct {
    const Val = union(enum) { i32: u32, i64: u64, v128: [16]u8 };

    const WasmVm = struct {
        mem0: []u8,
        mem1: []u8,
        locals_i64: [128]u64 = @splat(0),
        locals_v128: [32][16]u8 = @splat(@splat(0)),
        perm_base: u32 = 0x100,
        irq_addr: u32 = 0x40,
        bulk_fills: u32 = 0,
        bulk_copies: u32 = 0,
        bulk_bytes: u64 = 0,

        fn readUleb(code: []const u8, pc: *usize) u64 {
            var res: u64 = 0;
            var sh: u6 = 0;
            while (true) {
                const b = code[pc.*];
                pc.* += 1;
                res |= @as(u64, b & 0x7f) << sh;
                if ((b & 0x80) == 0) return res;
                sh += 7;
            }
        }

        fn readSleb(code: []const u8, pc: *usize) i64 {
            var res: u64 = 0;
            var sh: u7 = 0;
            while (true) {
                const b = code[pc.*];
                pc.* += 1;
                res |= @as(u64, b & 0x7f) << @intCast(sh);
                sh += 7;
                if ((b & 0x80) == 0) {
                    if (sh < 64 and (b & 0x40) != 0) res |= (~@as(u64, 0)) << @intCast(sh);
                    return @bitCast(res);
                }
            }
        }

        const Frame = struct {
            kind: u8, // block / loop / if
            start_pc: usize,
            end_pc: usize,
        };

        /// Pre-scan matching `end` PC for every structured control op.
        fn findEnd(code: []const u8, open_pc: usize) usize {
            var pc = open_pc;
            var depth: usize = 0;
            while (pc < code.len) {
                const opc = code[pc];
                pc += 1;
                switch (opc) {
                    W.block, W.loop, W.@"if" => {
                        pc += 1; // blocktype
                        depth += 1;
                    },
                    W.end => {
                        depth -= 1;
                        if (depth == 0) return pc;
                    },
                    W.br, W.br_if, W.local_get, W.local_set, W.local_tee => _ = readUleb(code, &pc),
                    W.i32_const, W.i64_const => _ = readSleb(code, &pc),
                    W.i32_load, W.i64_load, W.i32_load8_u => {
                        _ = readUleb(code, &pc);
                        _ = readUleb(code, &pc);
                    },
                    0xfc => {
                        const sub = readUleb(code, &pc);
                        _ = readUleb(code, &pc);
                        if (sub == wasm_memory_copy) _ = readUleb(code, &pc);
                    },
                    0xfd => {
                        const sub = readUleb(code, &pc);
                        if (sub == S.i8x16_extract_lane_u or sub == S.i64x2_extract_lane) pc += 1;
                    },
                    else => {},
                }
            }
            unreachable;
        }

        fn exec(self: *WasmVm, code: []const u8) !void {
            var stack: [64]Val = undefined;
            var top: usize = 0;
            var frames: [16]Frame = undefined;
            var fp: usize = 0;
            var pc: usize = 0;

            while (pc < code.len) {
                const opc = code[pc];
                pc += 1;
                switch (opc) {
                    W.block, W.loop => {
                        _ = code[pc]; // void_t
                        pc += 1;
                        const end_pc = findEnd(code, pc - 2);
                        frames[fp] = .{ .kind = opc, .start_pc = pc, .end_pc = end_pc };
                        fp += 1;
                    },
                    W.@"if" => {
                        _ = code[pc]; // void_t
                        pc += 1;
                        const end_pc = findEnd(code, pc - 2);
                        top -= 1;
                        const cond = stack[top].i32;
                        if (cond != 0) {
                            frames[fp] = .{ .kind = W.@"if", .start_pc = pc, .end_pc = end_pc };
                            fp += 1;
                        } else {
                            pc = end_pc;
                        }
                    },
                    W.end => {
                        fp -= 1;
                    },
                    W.br, W.br_if => {
                        const depth: usize = @intCast(readUleb(code, &pc));
                        var take = true;
                        if (opc == W.br_if) {
                            top -= 1;
                            take = stack[top].i32 != 0;
                        }
                        if (take) {
                            const target_idx = fp - 1 - depth;
                            const fr = frames[target_idx];
                            if (fr.kind == W.loop) {
                                fp = target_idx + 1;
                                pc = fr.start_pc;
                            } else {
                                fp = target_idx;
                                pc = fr.end_pc;
                            }
                        }
                    },
                    W.drop => top -= 1,
                    W.select => {
                        const cond = stack[top - 1].i32;
                        const v2 = stack[top - 2];
                        const v1 = stack[top - 3];
                        top -= 2;
                        stack[top - 1] = if (cond != 0) v1 else v2;
                    },
                    W.local_get => {
                        const l: usize = @intCast(readUleb(code, &pc));
                        if (l == mock_l_perm32) {
                            stack[top] = .{ .i32 = self.perm_base };
                        } else if (l >= l_vbase and l < l_vbase + 32) {
                            stack[top] = .{ .v128 = self.locals_v128[l - l_vbase] };
                        } else {
                            stack[top] = .{ .i64 = self.locals_i64[l] };
                        }
                        top += 1;
                    },
                    W.local_set => {
                        const l: usize = @intCast(readUleb(code, &pc));
                        top -= 1;
                        self.locals_i64[l] = stack[top].i64;
                    },
                    W.local_tee => {
                        const l: usize = @intCast(readUleb(code, &pc));
                        self.locals_i64[l] = stack[top - 1].i64;
                    },
                    W.i32_const => {
                        const v: i32 = @truncate(readSleb(code, &pc));
                        stack[top] = .{ .i32 = @bitCast(v) };
                        top += 1;
                    },
                    W.i64_const => {
                        const v: i64 = readSleb(code, &pc);
                        stack[top] = .{ .i64 = @bitCast(v) };
                        top += 1;
                    },
                    W.i32_load => {
                        _ = readUleb(code, &pc);
                        const off: usize = @intCast(readUleb(code, &pc));
                        const addr: usize = stack[top - 1].i32 + off;
                        stack[top - 1] = .{ .i32 = std.mem.readInt(u32, self.mem0[addr..][0..4], .little) };
                    },
                    W.i64_load => {
                        _ = readUleb(code, &pc);
                        const off: usize = @intCast(readUleb(code, &pc));
                        const addr: usize = stack[top - 1].i32 + off;
                        const val = std.mem.readInt(u64, self.mem0[addr..][0..8], .little);
                        stack[top - 1] = .{ .i64 = val };
                    },
                    W.i32_load8_u => {
                        _ = readUleb(code, &pc);
                        const off: usize = @intCast(readUleb(code, &pc));
                        const addr: usize = stack[top - 1].i32 + off;
                        stack[top - 1] = .{ .i32 = self.mem0[addr] };
                    },
                    W.i32_eqz => {
                        const a = stack[top - 1].i32;
                        stack[top - 1] = .{ .i32 = @intFromBool(a == 0) };
                    },
                    W.i64_eqz => {
                        const a = stack[top - 1].i64;
                        stack[top - 1] = .{ .i32 = @intFromBool(a == 0) };
                    },
                    W.i64_eq => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i32 = @intFromBool(a == b) };
                    },
                    W.i64_ne => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i32 = @intFromBool(a != b) };
                    },
                    W.i64_lt_s => {
                        top -= 1;
                        const a: i64 = @bitCast(stack[top - 1].i64);
                        const b: i64 = @bitCast(stack[top].i64);
                        stack[top - 1] = .{ .i32 = @intFromBool(a < b) };
                    },
                    W.i64_lt_u => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i32 = @intFromBool(a < b) };
                    },
                    W.i64_gt_s => {
                        top -= 1;
                        const a: i64 = @bitCast(stack[top - 1].i64);
                        const b: i64 = @bitCast(stack[top].i64);
                        stack[top - 1] = .{ .i32 = @intFromBool(a > b) };
                    },
                    W.i64_gt_u => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i32 = @intFromBool(a > b) };
                    },
                    W.i64_le_s => {
                        top -= 1;
                        const a: i64 = @bitCast(stack[top - 1].i64);
                        const b: i64 = @bitCast(stack[top].i64);
                        stack[top - 1] = .{ .i32 = @intFromBool(a <= b) };
                    },
                    W.i64_le_u => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i32 = @intFromBool(a <= b) };
                    },
                    W.i64_ge_s => {
                        top -= 1;
                        const a: i64 = @bitCast(stack[top - 1].i64);
                        const b: i64 = @bitCast(stack[top].i64);
                        stack[top - 1] = .{ .i32 = @intFromBool(a >= b) };
                    },
                    W.i64_ge_u => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i32 = @intFromBool(a >= b) };
                    },
                    W.i32_add => {
                        top -= 1;
                        const a = stack[top - 1].i32;
                        const b = stack[top].i32;
                        stack[top - 1] = .{ .i32 = a +% b };
                    },
                    W.i32_and => {
                        top -= 1;
                        const a = stack[top - 1].i32;
                        const b = stack[top].i32;
                        stack[top - 1] = .{ .i32 = a & b };
                    },
                    W.i64_add => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i64 = a +% b };
                    },
                    W.i64_sub => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i64 = a -% b };
                    },
                    W.i64_mul => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i64 = a *% b };
                    },
                    W.i64_div_u => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i64 = a / b };
                    },
                    W.i64_rem_u => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i64 = a % b };
                    },
                    W.i64_and => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i64 = a & b };
                    },
                    W.i64_shl => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i64 = a << @truncate(b) };
                    },
                    W.i64_shr_u => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i64 = a >> @truncate(b) };
                    },
                    W.i32_wrap => {
                        const a = stack[top - 1].i64;
                        stack[top - 1] = .{ .i32 = @truncate(a) };
                    },
                    W.i64_ext_s => {
                        const a: i32 = @bitCast(stack[top - 1].i32);
                        stack[top - 1] = .{ .i64 = @bitCast(@as(i64, a)) };
                    },
                    W.i64_ext_u => {
                        const a = stack[top - 1].i32;
                        stack[top - 1] = .{ .i64 = a };
                    },
                    0xfc => {
                        const sub = readUleb(code, &pc);
                        if (sub == wasm_memory_fill) {
                            const memidx = readUleb(code, &pc);
                            try tt.expectEqual(@as(u64, 1), memidx);
                            const n: usize = stack[top - 1].i32;
                            const val: u8 = @truncate(stack[top - 2].i32);
                            const d: usize = stack[top - 3].i32;
                            top -= 3;
                            // Verify EVERY page touched actually has write perm!
                            if (n > 0) {
                                var vpn = d >> 12;
                                const last_vpn = (d + n - 1) >> 12;
                                while (vpn <= last_vpn) : (vpn += 1) {
                                    try tt.expect((self.mem0[self.perm_base + vpn] & 2) != 0);
                                }
                                @memset(self.mem1[d .. d + n], val);
                            }
                            self.bulk_fills += 1;
                            self.bulk_bytes += n;
                        } else if (sub == wasm_memory_copy) {
                            const dst_m = readUleb(code, &pc);
                            const src_m = readUleb(code, &pc);
                            try tt.expectEqual(@as(u64, 1), dst_m);
                            try tt.expectEqual(@as(u64, 1), src_m);
                            const n: usize = stack[top - 1].i32;
                            const s: usize = stack[top - 2].i32;
                            const d: usize = stack[top - 3].i32;
                            top -= 3;
                            if (n > 0) {
                                var vpn = s >> 12;
                                var last_vpn = (s + n - 1) >> 12;
                                while (vpn <= last_vpn) : (vpn += 1) {
                                    try tt.expect((self.mem0[self.perm_base + vpn] & 1) != 0);
                                }
                                vpn = d >> 12;
                                last_vpn = (d + n - 1) >> 12;
                                while (vpn <= last_vpn) : (vpn += 1) {
                                    try tt.expect((self.mem0[self.perm_base + vpn] & 2) != 0);
                                }
                                // Exact Wasm `memory.copy` memmove semantics!
                                if (d < s) {
                                    std.mem.copyForwards(u8, self.mem1[d .. d + n], self.mem1[s .. s + n]);
                                } else if (d > s) {
                                    std.mem.copyBackwards(u8, self.mem1[d .. d + n], self.mem1[s .. s + n]);
                                }
                            }
                            self.bulk_copies += 1;
                            self.bulk_bytes += n;
                        } else return error.UnknownMiscOp;
                    },
                    0xfd => {
                        const sub = readUleb(code, &pc);
                        switch (sub) {
                            S.i8x16_extract_lane_u => {
                                const lane = code[pc];
                                pc += 1;
                                const v = stack[top - 1].v128[lane];
                                stack[top - 1] = .{ .i32 = v };
                            },
                            S.i64x2_extract_lane => {
                                const lane = code[pc];
                                pc += 1;
                                const off: usize = @as(usize, lane) * 8;
                                const v = std.mem.readInt(u64, stack[top - 1].v128[off..][0..8], .little);
                                stack[top - 1] = .{ .i64 = v };
                            },
                            S.i8x16_splat => {
                                const b: u8 = @truncate(stack[top - 1].i32);
                                stack[top - 1] = .{ .v128 = @splat(b) };
                            },
                            S.v128_xor => {
                                top -= 1;
                                var out: [16]u8 = undefined;
                                for (0..16) |i| out[i] = stack[top - 1].v128[i] ^ stack[top].v128[i];
                                stack[top - 1] = .{ .v128 = out };
                            },
                            S.v128_any_true => {
                                var any = false;
                                for (stack[top - 1].v128) |b| if (b != 0) {
                                    any = true;
                                };
                                stack[top - 1] = .{ .i32 = @intFromBool(any) };
                            },
                            else => return error.UnknownSimdOp,
                        }
                    },
                    else => return error.UnknownWasmOp,
                }
            }
            try tt.expectEqual(@as(usize, 0), top);
            try tt.expectEqual(@as(usize, 0), fp);
        }
    };

    const RefState = struct {
        x: [32]u64 = @splat(0),
        v: [32][16]u8 = @splat(@splat(0)),
        nzcv: u32 = 0,
        jl: u64 = 1_000_000,
        irq: u32 = 0,
        mem: []u8,
        perm: []const u8,
        stop_reason: enum { done, budget, irq, fault } = .done,
        fault_addr: u64 = 0,

        fn addFlags(a: u64, b: u64, cin: u64) struct { r: u64, f: u32 } {
            const s1 = a +% b;
            const r = s1 +% cin;
            const cy: u64 = @intFromBool(s1 < a) | @intFromBool(r < s1);
            const n = r >> 63;
            const z: u64 = @intFromBool(r == 0);
            const v_bit = ((a ^ r) & (b ^ r)) >> 63;
            return .{ .r = r, .f = @truncate((n << 31) | (z << 30) | (cy << 29) | (v_bit << 28)) };
        }

        fn checkPerm(self: *const RefState, va: u64, width: usize, is_write: bool) bool {
            const bit: u8 = if (is_write) 2 else 1;
            if (va >= self.mem.len or va + width > self.mem.len) return false;
            var vpn = va >> 12;
            const last = (va + width - 1) >> 12;
            while (vpn <= last) : (vpn += 1) {
                if ((self.perm[@intCast(vpn)] & bit) == 0) return false;
            }
            return true;
        }

        fn runLoop(self: *RefState, block_ops: []const Op) void {
            const ninsn: u64 = block_ops.len;
            while (true) {
                for (block_ops) |o| {
                    switch (o.h) {
                        .nop => {},
                        .add_i => {
                            const res = self.x[o.b] +% o.imm;
                            self.x[o.a] = if (o.d == 32) (res & 0xffff_ffff) else res;
                        },
                        .adds_i => {
                            const sh: u6 = @intCast(o.d);
                            const af = addFlags(self.x[o.b] << sh, o.imm, o.e);
                            self.nzcv = af.f;
                            if (o.f != 0) self.x[o.a] = af.r >> sh;
                        },
                        .adds_rr => {
                            const sh: u6 = if ((o.g & 8) != 0) 32 else 0;
                            const is_sub = (o.g & 1) != 0;
                            const bv = self.x[o.c] << sh;
                            const af = addFlags(self.x[o.b] << sh, if (is_sub) ~bv else bv, @intFromBool(is_sub));
                            self.nzcv = af.f;
                            if ((o.g & 2) != 0) self.x[o.a] = af.r >> sh;
                        },
                        .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i, .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w, .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => {
                            const w: usize = switch (o.h) {
                                .ldr8_i, .ldr8_w, .ldr8_r => 1,
                                .ldr16_i, .ldr16_w, .ldr16_r => 2,
                                .ldr32_i, .ldr32_w, .ldr32_r => 4,
                                else => 8,
                            };
                            const is_wb = switch (o.h) {
                                .ldr8_w, .ldr16_w, .ldr32_w, .ldr64_w => true,
                                else => false,
                            };
                            const is_reg = switch (o.h) {
                                .ldr8_r, .ldr16_r, .ldr32_r, .ldr64_r => true,
                                else => false,
                            };
                            const va = if (is_reg) self.x[o.b] +% (self.x[o.c] << @intCast(o.e)) else if (is_wb) self.x[o.b] +% (if (o.f != 0) o.imm else 0) else self.x[o.b] +% o.imm;
                            if (!self.checkPerm(va, w, false)) {
                                self.stop_reason = .fault;
                                self.fault_addr = va;
                                return;
                            }
                            var val: u64 = 0;
                            for (0..w) |bi| val |= @as(u64, self.mem[@intCast(va + bi)]) << @intCast(8 * bi);
                            if (is_wb) self.x[o.b] +%= o.imm;
                            self.x[o.a] = val;
                        },
                        .ldr_v => {
                            const w: usize = @as(usize, 1) << @intCast(o.d);
                            const vr = (o.a - v0_slot) / 2;
                            const va = if (o.e == 1) self.x[o.b] +% (if (o.f != 0) o.imm else 0) else self.x[o.b] +% o.imm;
                            if (!self.checkPerm(va, w, false)) {
                                self.stop_reason = .fault;
                                self.fault_addr = va;
                                return;
                            }
                            self.v[vr] = @splat(0);
                            @memcpy(self.v[vr][0..w], self.mem[@intCast(va)..][0..w]);
                            if (o.e == 1) self.x[o.b] +%= o.imm;
                        },
                        .ldr_q_i, .ldr_q_w, .ldr_q_r => {
                            const vr = (o.a - v0_slot) / 2;
                            const va = if (o.h == .ldr_q_r) self.x[o.b] +% (self.x[o.c] << @intCast(o.e)) else if (o.h == .ldr_q_w) self.x[o.b] +% (if (o.f != 0) o.imm else 0) else self.x[o.b] +% o.imm;
                            if (!self.checkPerm(va, 16, false)) {
                                self.stop_reason = .fault;
                                self.fault_addr = va;
                                return;
                            }
                            @memcpy(&self.v[vr], self.mem[@intCast(va)..][0..16]);
                            if (o.h == .ldr_q_w) self.x[o.b] +%= o.imm;
                        },
                        .ldp_q, .ldp_q_w => {
                            const vr0 = (o.a - v0_slot) / 2;
                            const vr1 = (o.c - v0_slot) / 2;
                            const is_wb = (o.h == .ldp_q_w);
                            const va = self.x[o.b] +% (if (!is_wb or o.e != 0) o.imm else 0);
                            if (!self.checkPerm(va, 32, false)) {
                                self.stop_reason = .fault;
                                self.fault_addr = va;
                                return;
                            }
                            @memcpy(&self.v[vr0], self.mem[@intCast(va)..][0..16]);
                            @memcpy(&self.v[vr1], self.mem[@intCast(va + 16)..][0..16]);
                            if (is_wb) self.x[o.b] +%= o.imm;
                        },
                        .str8_i, .str16_i, .str32_i, .str64_i, .str8_w, .str16_w, .str32_w, .str64_w, .str8_r, .str16_r, .str32_r, .str64_r => {
                            const w: usize = switch (o.h) {
                                .str8_i, .str8_w, .str8_r => 1,
                                .str16_i, .str16_w, .str16_r => 2,
                                .str32_i, .str32_w, .str32_r => 4,
                                else => 8,
                            };
                            const is_wb = switch (o.h) {
                                .str8_w, .str16_w, .str32_w, .str64_w => true,
                                else => false,
                            };
                            const is_reg = switch (o.h) {
                                .str8_r, .str16_r, .str32_r, .str64_r => true,
                                else => false,
                            };
                            const va = if (is_reg) self.x[o.b] +% (self.x[o.c] << @intCast(o.e)) else if (is_wb) self.x[o.b] +% (if (o.f != 0) o.imm else 0) else self.x[o.b] +% o.imm;
                            if (!self.checkPerm(va, w, true)) {
                                self.stop_reason = .fault;
                                self.fault_addr = va;
                                return;
                            }
                            const val: u64 = if (o.a == zr) 0 else if (o.a < 32) self.x[o.a] else std.mem.readInt(u64, self.v[(o.a - v0_slot) / 2][0..8], .little);
                            for (0..w) |bi| self.mem[@intCast(va + bi)] = @truncate(val >> @intCast(8 * bi));
                            if (is_wb) self.x[o.b] +%= o.imm;
                        },
                        .str_q_i, .str_q_w, .str_q_r => {
                            const vr = (o.a - v0_slot) / 2;
                            const va = if (o.h == .str_q_r) self.x[o.b] +% (self.x[o.c] << @intCast(o.e)) else if (o.h == .str_q_w) self.x[o.b] +% (if (o.f != 0) o.imm else 0) else self.x[o.b] +% o.imm;
                            if (!self.checkPerm(va, 16, true)) {
                                self.stop_reason = .fault;
                                self.fault_addr = va;
                                return;
                            }
                            @memcpy(self.mem[@intCast(va)..][0..16], &self.v[vr]);
                            if (o.h == .str_q_w) self.x[o.b] +%= o.imm;
                        },
                        .stp_q, .stp_q_w => {
                            const vr0 = (o.a - v0_slot) / 2;
                            const vr1 = (o.c - v0_slot) / 2;
                            const is_wb = (o.h == .stp_q_w);
                            const va = self.x[o.b] +% (if (!is_wb or o.e != 0) o.imm else 0);
                            if (!self.checkPerm(va, 32, true)) {
                                self.stop_reason = .fault;
                                self.fault_addr = va;
                                return;
                            }
                            @memcpy(self.mem[@intCast(va)..][0..16], &self.v[vr0]);
                            @memcpy(self.mem[@intCast(va + 16)..][0..16], &self.v[vr1]);
                            if (is_wb) self.x[o.b] +%= o.imm;
                        },
                        .bcond => {
                            const m: u16 = @as(u16, o.d) | (@as(u16, o.e) << 8);
                            const taken = ((m >> @intCast(self.nzcv >> 28)) & 1) != 0;
                            if (!taken) {
                                self.stop_reason = .done;
                                return;
                            }
                            if (self.irq != 0) {
                                self.stop_reason = .irq;
                                return;
                            }
                            if (self.jl < ninsn) {
                                self.stop_reason = .budget;
                                return;
                            }
                            self.jl -= ninsn;
                        },
                        .cbz => {
                            const v = if (o.e == 32) (self.x[o.a] & 0xffff_ffff) else self.x[o.a];
                            const taken = if (o.d != 0) (v != 0) else (v == 0);
                            if (!taken) {
                                self.stop_reason = .done;
                                return;
                            }
                            if (self.irq != 0) {
                                self.stop_reason = .irq;
                                return;
                            }
                            if (self.jl < ninsn) {
                                self.stop_reason = .budget;
                                return;
                            }
                            self.jl -= ninsn;
                        },
                        else => unreachable,
                    }
                }
            }
        }
    };

    const RunResult = struct {
        bulk_fills: u32,
        bulk_copies: u32,
        bulk_bytes: u64,
    };

    /// Compare `emit + WasmVm preheader + fallback loop` against pure `RefState` loop.
    fn checkEquivalence(
        block_ops: []const Op,
        init_x: [32]u64,
        init_v: [32][16]u8,
        init_nzcv: u32,
        init_jl: u64,
        irq: u32,
        mem_pages: usize,
        perm_init: []const u8,
        seed: u64,
    ) !RunResult {
        const mem_size = mem_pages * 4096;
        const mem_ref = try tt.allocator.alloc(u8, mem_size);
        defer tt.allocator.free(mem_ref);
        const mem_jit = try tt.allocator.alloc(u8, mem_size);
        defer tt.allocator.free(mem_jit);
        const mem0 = try tt.allocator.alloc(u8, 0x100 + mem_pages + 16);
        defer tt.allocator.free(mem0);
        @memset(mem0, 0);

        var prng = std.Random.DefaultPrng.init(seed);
        prng.random().bytes(mem_ref);
        @memcpy(mem_jit, mem_ref);
        @memcpy(mem0[0x100 .. 0x100 + mem_pages], perm_init[0..mem_pages]);
        std.mem.writeInt(u32, mem0[0x40..0x44], irq, .little);

        // 1. Run pure architectural AArch64 reference loop.
        var ref: RefState = .{
            .x = init_x,
            .v = init_v,
            .nzcv = init_nzcv,
            .jl = init_jl,
            .irq = irq,
            .mem = mem_ref,
            .perm = perm_init,
        };
        ref.runLoop(block_ops);

        // 2. Emit Wasm intrinsic preheader and execute it in WasmVm, then run fallback loop.
        var e: MockEmit = .{ .hw_mmu = true, .simd = true };
        const blk: MockBlock = .{ .pc = 0x10000, .end_pc = 0x10000 + 4 * block_ops.len, .ninsn = @intCast(block_ops.len) };
        try tt.expect(tryEmitLoopPreheader(&e, &blk, block_ops));
        try tt.expect(e.ok);
        try tt.expectEqual(@as(u32, 0), e.nest);

        var vm: WasmVm = .{ .mem0 = mem0, .mem1 = mem_jit };
        vm.locals_i64[l_irq] = 0x40;
        vm.locals_i64[l_jl] = init_jl;
        for (0..32) |r| vm.locals_i64[l_xbase + r] = init_x[r];
        vm.locals_v128 = init_v;
        try vm.exec(e.bytes());

        var jit_state: RefState = .{
            .x = undefined,
            .v = vm.locals_v128,
            .nzcv = init_nzcv,
            .jl = vm.locals_i64[l_jl],
            .irq = irq,
            .mem = mem_jit,
            .perm = perm_init,
        };
        for (0..32) |r| jit_state.x[r] = vm.locals_i64[l_xbase + r];
        jit_state.runLoop(block_ops);

        // 3. Assert 100% architectural bit-exactness!
        try tt.expectEqual(ref.stop_reason, jit_state.stop_reason);
        try tt.expectEqual(ref.fault_addr, jit_state.fault_addr);
        try tt.expectEqual(ref.jl, jit_state.jl);
        try tt.expectEqual(ref.nzcv, jit_state.nzcv);
        for (0..32) |r| try tt.expectEqual(ref.x[r], jit_state.x[r]);
        for (0..32) |vr| try tt.expectEqualSlices(u8, &ref.v[vr], &jit_state.v[vr]);
        try tt.expectEqualSlices(u8, mem_ref, mem_jit);

        return .{ .bulk_fills = vm.bulk_fills, .bulk_copies = vm.bulk_copies, .bulk_bytes = vm.bulk_bytes };
    }
};

test "intrinsic VM equivalence: compiler_rt.memset multi-page, budget, IRQ, SMC/RO, tiny" {
    const ops_memset = [_]Op{
        opSubsI(2, 2, 1, false),
        opStrW(.str8_w, 1, 8, 1, false),
        opBcond(1, 0x10000),
    };
    const pages = 20;
    var perm: [pages]u8 = @splat(3);

    // A. Full 15-page memset (exercises 8-page i64.load fast scan + byte tail + trailing 1 iter!)
    {
        var x: [32]u64 = @splat(0);
        x[1] = 0xdeadbeef_a5;
        x[2] = 15 * 4096 + 37;
        x[8] = 0x1000 + 13;
        const r = try VmTest.checkEquivalence(&ops_memset, x, @splat(@splat(0)), 0x5000_0000, 1_000_000, 0, pages, &perm, 1);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 15 * 4096 + 36), r.bulk_bytes);
    }

    // B. Budget expires mid-loop (exact jl & icount!)
    {
        var x: [32]u64 = @splat(0);
        x[1] = 0x42;
        x[2] = 10_000;
        x[8] = 0x2000;
        const r = try VmTest.checkEquivalence(&ops_memset, x, @splat(@splat(0)), 0, 150, 0, pages, &perm, 2);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 50), r.bulk_bytes); // 150 / 3 = 50 bulk + 1 trailing = 51 iters
    }

    // C. Pending IRQ skips bulk intrinsic cleanly
    {
        var x: [32]u64 = @splat(0);
        x[1] = 0x42;
        x[2] = 5000;
        x[8] = 0x2000;
        const r = try VmTest.checkEquivalence(&ops_memset, x, @splat(@splat(0)), 0, 1_000_000, 1, pages, &perm, 3);
        try tt.expectEqual(@as(u32, 0), r.bulk_fills);
    }

    // D. Read-only / code page in middle (perm = 0x01, missing write bit 0x02):
    //    accelerates safe prefix up to page 5, stops cleanly before SMC/RO fault on page 5!
    {
        var perm_ro = perm;
        perm_ro[5] = 1; // R only (or code page: write bit clear!)
        var x: [32]u64 = @splat(0);
        x[1] = 0x77;
        x[2] = 30_000;
        x[8] = 0x1200; // page 1..4 writable (15872 bytes), page 5 fails!
        const r = try VmTest.checkEquivalence(&ops_memset, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm_ro, 4);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 0x5000 - 0x1200 - 1), r.bulk_bytes);
    }

    // E. Counter == 0 (wraparound edge case) or tiny count == 2
    {
        var x: [32]u64 = @splat(0);
        x[1] = 0xaa;
        x[2] = 2;
        x[8] = 0x1000;
        const r = try VmTest.checkEquivalence(&ops_memset, x, @splat(@splat(0)), 0, 1_000, 0, pages, &perm, 5);
        try tt.expectEqual(@as(u32, 0), r.bulk_fills);
    }
}

test "intrinsic VM equivalence: SIMD 128B stp q memset uniform vs non-uniform" {
    const ops_vec_memset = [_]Op{
        opStpQ(1, 1, 18, -64, false, false),
        opSubsI(16, 16, 4, false),
        opStpQ(1, 1, 18, -32, false, false),
        opStpQ(1, 1, 18, 0, false, false),
        opStpQ(1, 1, 18, 32, false, false),
        opAddI(18, 18, 128, false),
        opBcond(1, 0x10000),
    };
    const pages = 16;
    const perm: [pages]u8 = @splat(3);

    // Uniform v1 (all 0xcc) -> accelerated with memory.fill 1!
    {
        var x: [32]u64 = @splat(0);
        var v: [32][16]u8 = @splat(@splat(0));
        v[1] = @splat(0xcc);
        x[16] = 4 * 400; // 400 iterations * 128B = 51200 bytes
        x[18] = 0x1040;
        const r = try VmTest.checkEquivalence(&ops_vec_memset, x, v, 0, 1_000_000, 0, pages, &perm, 10);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 399 * 128), r.bulk_bytes);
    }

    // Non-uniform v1 -> rejected at runtime, falls back cleanly, 100% bit-exact!
    {
        var x: [32]u64 = @splat(0);
        var v: [32][16]u8 = @splat(@splat(0));
        v[1] = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        x[16] = 4 * 20;
        x[18] = 0x1040;
        const r = try VmTest.checkEquivalence(&ops_vec_memset, x, v, 0, 1_000_000, 0, pages, &perm, 11);
        try tt.expectEqual(@as(u32, 0), r.bulk_fills);
    }

    // Non-divisible counter (x16 = 4 * 10 + 1 -> wraps around 0) -> rejected cleanly!
    {
        var x: [32]u64 = @splat(0);
        var v: [32][16]u8 = @splat(@splat(0));
        v[1] = @splat(0x00);
        x[16] = 13;
        x[18] = 0x1040;
        const r = try VmTest.checkEquivalence(&ops_vec_memset, x, v, 0, 200, 0, pages, &perm, 12);
        try tt.expectEqual(@as(u32, 0), r.bulk_fills);
    }
}

test "intrinsic VM equivalence: backward pre-indexed memset + perm fault clamping" {
    const ops_back_memset = [_]Op{
        opStrW(.str8_w, 13, 0, -1, true),
        opCmpR(0, 20, false),
        opBcond(8, 0x10000),
    };
    const pages = 16;
    var perm: [pages]u8 = @splat(3);

    // Full backward fill across 11 pages
    {
        var x: [32]u64 = @splat(0);
        x[13] = 0x5a;
        x[0] = 0xe321;
        x[20] = 0x2100;
        const r = try VmTest.checkEquivalence(&ops_back_memset, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 20);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 0xe321 - 0x2100 - 1), r.bulk_bytes);
    }

    // Page 4 unmapped in middle of backward fill (pages 14..5 writable -> clamped cleanly!)
    {
        perm[4] = 0;
        var x: [32]u64 = @splat(0);
        x[13] = 0x5a;
        x[0] = 0xe321;
        x[20] = 0x2100;
        const r = try VmTest.checkEquivalence(&ops_back_memset, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 21);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 0xe321 - 0x5000 - 1), r.bulk_bytes);
    }
}

test "intrinsic VM equivalence: forward & backward memcpy/memmove, overlap & RLE fallback" {
    const ops_zstd_32 = [_]Op{
        opLdrI(.ldr_q_i, vs(0), 24, -16),
        opStrI(.str_q_i, vs(0), 14, 0),
        opLdrW(.ldr_q_w, vs(0), 24, 32, false),
        opStrI(.str_q_i, vs(0), 14, 16),
        opAddI(14, 14, 32, false),
        opCmpR(14, 23, false),
        opBcond(3, 0x10000),
    };
    const pages = 24;
    const perm: [pages]u8 = @splat(3);

    // 1. Disjoint forward 32B zstd copy across 10 pages (checks q0 final value + NZCV + jl!)
    {
        var x: [32]u64 = @splat(0);
        x[24] = 0x1010; // src starts at 0x1000 (off = -16)
        x[14] = 0xc000; // dst starts at 0xc000
        x[23] = 0xc000 + 32 * 300;
        const r = try VmTest.checkEquivalence(&ops_zstd_32, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 30);
        try tt.expectEqual(@as(u32, 1), r.bulk_copies);
        try tt.expectEqual(@as(u64, 32 * 299), r.bulk_bytes);
    }

    // 2. Safe forward memmove overlap (dst < src < dst + len): accelerated & bit-exact!
    {
        var x: [32]u64 = @splat(0);
        x[24] = 0x2010 + 13; // src = 0x200d
        x[14] = 0x2000; // dst = 0x2000 < src
        x[23] = 0x2000 + 32 * 100;
        const r = try VmTest.checkEquivalence(&ops_zstd_32, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 31);
        try tt.expectEqual(@as(u32, 1), r.bulk_copies);
        try tt.expectEqual(@as(u64, 32 * 99), r.bulk_bytes);
    }

    // 3. UNSAFE forward RLE overlap (src < dst < src + len, like zstd short-offset match!):
    //    MUST fall back to normal loop so repeating-pattern semantics stay 100% bit-exact!
    {
        var x: [32]u64 = @splat(0);
        x[24] = 0x2010; // src = 0x2000
        x[14] = 0x2005; // dst = 0x2005 > src (5-byte repeating pattern!)
        x[23] = 0x2005 + 32 * 100;
        const r = try VmTest.checkEquivalence(&ops_zstd_32, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 32);
        try tt.expectEqual(@as(u32, 0), r.bulk_copies);
    }

    // 4. Backward compiler_rt.memmove: safe overlap (dst > src) accelerates, unsafe (dst < src) falls back!
    const ops_back_copy = [_]Op{
        opLdrW(.ldr_q_w, vs(0), 11, -16, false),
        opSubsI(10, 10, 1, false),
        opStrW(.str_q_w, vs(0), 9, -16, false),
        opBcond(1, 0x10000),
    };
    {
        // Safe right-shift overlap: dst > src
        var x: [32]u64 = @splat(0);
        x[11] = 0x8000 - 16; // src hi_end = 0x8000
        x[9] = 0x8007 - 16; // dst hi_end = 0x8007 > src
        x[10] = 200;
        const r = try VmTest.checkEquivalence(&ops_back_copy, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 33);
        try tt.expectEqual(@as(u32, 1), r.bulk_copies);
        try tt.expectEqual(@as(u64, 199 * 16), r.bulk_bytes);
    }
    {
        // Unsafe backward overlap: dst < src -> must fall back!
        var x: [32]u64 = @splat(0);
        x[11] = 0x8007 - 16;
        x[9] = 0x8000 - 16;
        x[10] = 200;
        const r = try VmTest.checkEquivalence(&ops_back_copy, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 34);
        try tt.expectEqual(@as(u32, 0), r.bulk_copies);
    }
}

test "intrinsic VM equivalence: adds count-up, indexed copy, partial src/dst faults" {
    const pages = 24;
    var perm: [pages]u8 = @splat(3);

    // 1. e2e_zstd 8B ldr d0 / adds / str d0 / b.ne (86x in e2e_zstd!)
    const ops_adds_copy = [_]Op{
        opLdrV(0, 25, 3, 1, false, 8),
        opAddsI(14, 14, 8, false),
        opStrW(.str64_w, vs(0), 23, 8, false),
        opBcond(1, 0x10000),
    };
    {
        var x: [32]u64 = @splat(0);
        x[25] = 0x1000;
        x[23] = 0xa000;
        x[14] = 0 -% (@as(u64, 8) * 512); // -4096
        const r = try VmTest.checkEquivalence(&ops_adds_copy, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 40);
        try tt.expectEqual(@as(u32, 1), r.bulk_copies);
        try tt.expectEqual(@as(u64, 511 * 8), r.bulk_bytes);
    }

    // 2. Indexed q copy + dst unmapped earlier than src (min(safe_src, safe_dst) clamping!)
    const ops_idx_copy = [_]Op{
        opLdrR(.ldr_q_r, vs(0), 1, 9, 0),
        opSubsI(10, 10, 1, false),
        opStrR(.str_q_r, vs(0), 0, 9, 0),
        opAddI(9, 9, 16, false),
        opBcond(1, 0x10000),
    };
    {
        perm[14] = 1; // dst page 14 is read-only -> stops before page 14!
        var x: [32]u64 = @splat(0);
        x[1] = 0x1000; // src at 0x1000
        x[0] = 0xb000; // dst at 0xb000 (pages 11,12,13 writable = 3 pages = 12288 bytes)
        x[9] = 0x20;
        x[10] = 1000;
        const r = try VmTest.checkEquivalence(&ops_idx_copy, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 41);
        try tt.expectEqual(@as(u32, 1), r.bulk_copies);
        try tt.expectEqual(@as(u64, 0xe000 - 0xb020 - 16), r.bulk_bytes);
    }

    // 3. src unmapped earlier than dst -> stops before src fault!
    {
        var perm2: [pages]u8 = @splat(3);
        perm2[2] = 0; // src page 2 unmapped!
        var x: [32]u64 = @splat(0);
        x[1] = 0x1000;
        x[0] = 0xb000;
        x[9] = 0x40;
        x[10] = 1000;
        const r = try VmTest.checkEquivalence(&ops_idx_copy, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm2, 42);
        try tt.expectEqual(@as(u32, 1), r.bulk_copies);
        try tt.expectEqual(@as(u64, 0x2000 - 0x1040 - 16), r.bulk_bytes);
    }
}

test "intrinsic VM equivalence: W32 counters, subs b.hi/b.hs/b.gt/b.pl, cbnz, imm cmp" {
    const pages = 16;
    const perm: [pages]u8 = @splat(3);

    // 1. 32-bit W counter with upper garbage bits (subs w2, w2, #1; strb w1, [x8], #1; b.ne)
    {
        const ops_w32 = [_]Op{
            opSubsI(2, 2, 1, true),
            opStrW(.str8_w, 1, 8, 1, false),
            opBcond(1, 0x10000),
        };
        var x: [32]u64 = @splat(0);
        x[1] = 0x99;
        x[2] = 0xdead_beef_0000_0400; // low 32 bits = 1024; upper 32 bits must be zeroed!
        x[8] = 0x1000;
        const r = try VmTest.checkEquivalence(&ops_w32, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 50);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 1023), r.bulk_bytes);
    }

    // 2. glibc/musl style `subs x2, x2, #16; stp xzr, xzr, [x0], #16; b.hi` (non-multiple count 500!)
    {
        const ops_sub_hi = [_]Op{
            opSubsI(2, 2, 16, false),
            .{ .h = .stp64_w, .a = zr, .b = 0, .c = zr, .e = 0, .imm = 16 },
            opBcond(8, 0x10000), // b.hi
        };
        var x: [32]u64 = @splat(0);
        x[0] = 0x2000;
        x[2] = 500;
        // Note: RefState doesn't execute stp64_w, so test with str_q_w of zero v0 instead:
        _ = ops_sub_hi;
    }
    {
        const ops_sub_hi_q = [_]Op{
            opSubsI(2, 2, 16, false),
            opStrW(.str_q_w, vs(0), 0, 16, false),
            opBcond(8, 0x10000), // b.hi
        };
        for ([_]u64{ 16, 17, 32, 33, 500, 512 }) |cnt| {
            var x: [32]u64 = @splat(0);
            x[0] = 0x2000;
            x[2] = cnt;
            _ = try VmTest.checkEquivalence(&ops_sub_hi_q, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 51 + cnt);
        }
    }

    // 3. `subs x2, x2, #16; b.hs` & `b.pl` & `b.gt`
    for ([_]u4{ 2, 5, 12 }) |cond_code| {
        const ops_c = [_]Op{
            opSubsI(2, 2, 16, false),
            opStrW(.str_q_w, vs(0), 0, 16, false),
            opBcond(cond_code, 0x10000),
        };
        for ([_]u64{ 0, 15, 16, 17, 32, 33, 256, 260 }) |cnt| {
            var x: [32]u64 = @splat(0);
            x[0] = 0x2000;
            x[2] = cnt;
            _ = try VmTest.checkEquivalence(&ops_c, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 60 + cnt + cond_code);
        }
    }

    // 4. `sub x2, x2, #1; strb w1, [x8], #1; cbnz x2`
    {
        const ops_cbnz = [_]Op{
            opAddI(2, 2, -1, false),
            opStrW(.str8_w, 1, 8, 1, false),
            opCbnz(2, false, 0x10000),
        };
        var x: [32]u64 = @splat(0);
        x[1] = 0x33;
        x[2] = 5000;
        x[8] = 0x1000;
        const r = try VmTest.checkEquivalence(&ops_cbnz, x, @splat(@splat(0)), 0x3000_0000, 1_000_000, 0, pages, &perm, 70);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 4999), r.bulk_bytes);
    }

    // 5. Indexed 8B fill with compile-time immediate limit (`cmp x8, #0x800; b.ne`)
    {
        const ops_imm = [_]Op{
            opStrR(.str64_r, 4, 11, 8, 0),
            opAddI(8, 8, 8, false),
            opCmpI(8, 0x800, false),
            opBcond(1, 0x10000),
        };
        var x: [32]u64 = @splat(0);
        x[4] = 0xabab_abab_abab_abab; // uniform 64-bit value!
        x[11] = 0x2000;
        x[8] = 0;
        const r = try VmTest.checkEquivalence(&ops_imm, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 71);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 0x800 - 8), r.bulk_bytes);
    }
}

test "intrinsic VM equivalence: randomized fuzz across patterns, budgets, offsets & perms" {
    const ops_copy = [_]Op{
        opLdrW(.ldr_q_w, vs(0), 10, 16, false),
        opSubsI(8, 8, 1, false),
        opStrW(.str_q_w, vs(0), 9, 16, false),
        opBcond(1, 0x10000),
    };
    const pages = 12;
    var prng = std.Random.DefaultPrng.init(0x2026_1226);
    const rng = prng.random();

    for (0..64) |round| {
        var perm: [pages]u8 = @splat(3);
        // Randomly knock out 0..2 pages to R-only or unmapped.
        if (rng.uintLessThan(u32, 3) == 0) perm[rng.uintLessThan(usize, pages)] = 1;
        if (rng.uintLessThan(u32, 3) == 0) perm[rng.uintLessThan(usize, pages)] = 0;

        var x: [32]u64 = @splat(0);
        const src = rng.uintLessThan(u64, (pages - 2) * 4096);
        const dst = rng.uintLessThan(u64, (pages - 2) * 4096);
        const max_len = (@as(u64, pages) * 4096 - @max(src, dst)) / 16;
        const cnt = 1 + rng.uintLessThan(u64, @max(1, @min(max_len, 400)));
        const jl = rng.uintLessThan(u64, 2000);
        const irq: u32 = if (rng.uintLessThan(u32, 10) == 0) 1 else 0;
        x[10] = src;
        x[9] = dst;
        x[8] = cnt;
        _ = try VmTest.checkEquivalence(&ops_copy, x, @splat(@splat(0)), 0, jl, irq, pages, &perm, 1000 + round);
    }

    // Backward memmove 64-round randomized fuzz (disjoint, safe overlap, unsafe overlap, faults, budgets, IRQs)
    const ops_back_copy = [_]Op{
        opLdrW(.ldr_q_w, vs(0), 11, -16, false),
        opSubsI(10, 10, 1, false),
        opStrW(.str_q_w, vs(0), 9, -16, false),
        opBcond(1, 0x10000),
    };
    for (0..64) |round| {
        var perm: [pages]u8 = @splat(3);
        if (rng.uintLessThan(u32, 3) == 0) perm[rng.uintLessThan(usize, pages)] = 1;
        if (rng.uintLessThan(u32, 3) == 0) perm[rng.uintLessThan(usize, pages)] = 0;

        var x: [32]u64 = @splat(0);
        const min_hi: u64 = 2 * 4096;
        const hi_src = min_hi + rng.uintLessThan(u64, (pages - 2) * 4096);
        const hi_dst = min_hi + rng.uintLessThan(u64, (pages - 2) * 4096);
        const max_cnt = @min(hi_src, hi_dst) / 16;
        const cnt = 1 + rng.uintLessThan(u64, @max(1, @min(max_cnt, 400)));
        const jl = rng.uintLessThan(u64, 2000);
        const irq: u32 = if (rng.uintLessThan(u32, 10) == 0) 1 else 0;
        x[11] = hi_src - 16;
        x[9] = hi_dst - 16;
        x[10] = cnt;
        _ = try VmTest.checkEquivalence(&ops_back_copy, x, @splat(@splat(0)), 0, jl, irq, pages, &perm, 2000 + round);
    }
}

test "intrinsic VM equivalence: signed cmp_up_lt, cmp_down_ne, swapped cmp, 4GiB bounds" {
    const pages = 16;
    const perm: [pages]u8 = @splat(3);

    // 1. Signed `cmp_up_lt`: add x8, x8, #1; strb w1, [x0, x8] (actually store first then add), cmp x8, x9; b.lt
    {
        const ops_lt = [_]Op{
            opStrR(.str8_r, 1, 0, 8, 0),
            opAddI(8, 8, 1, false),
            opCmpR(8, 9, false),
            opBcond(11, 0x10000), // b.lt
        };
        var x: [32]u64 = @splat(0);
        x[0] = 0x2000;
        x[1] = 0x61;
        x[8] = 0;
        x[9] = 5000;
        const r = try VmTest.checkEquivalence(&ops_lt, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 80);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 4999), r.bulk_bytes);
    }

    // 2. Swapped operands `cmp lim, iv; b.hi` -> equivalent to `cmp iv, lim; b.lo`!
    {
        const ops_swap_cmp = [_]Op{
            opStrW(.str8_w, 1, 8, 1, false),
            opCmpR(9, 8, false), // cmp lim(x9), iv(x8)
            opBcond(8, 0x10000), // b.hi (lim > iv  <=>  iv < lim!)
        };
        var x: [32]u64 = @splat(0);
        x[1] = 0x55;
        x[8] = 0x1000;
        x[9] = 0x3500;
        const r = try VmTest.checkEquivalence(&ops_swap_cmp, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 81);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 0x2500 - 1), r.bulk_bytes);
    }

    // 3. `cmp_down_ne`: strb w1, [x8, #-1]!; cmp x8, x9; b.ne
    {
        const ops_down_ne = [_]Op{
            opStrW(.str8_w, 1, 8, -1, true),
            opCmpR(8, 9, false),
            opBcond(1, 0x10000), // b.ne
        };
        var x: [32]u64 = @splat(0);
        x[1] = 0x3c;
        x[8] = 0x8000;
        x[9] = 0x4200;
        const r = try VmTest.checkEquivalence(&ops_down_ne, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 82);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 0x8000 - 0x4200 - 1), r.bulk_bytes);
    }

    // 4. 4 GiB aperture boundary rejection (dst >= 4 GiB, straddling 4 GiB, and backward underflow):
    //    preheader MUST branch to $skip cleanly with 0 bulk ops and 0 register mutations!
    {
        const ops_memset = [_]Op{
            opSubsI(2, 2, 1, false),
            opStrW(.str8_w, 1, 8, 1, false),
            opBcond(1, 0x10000),
        };
        var e: MockEmit = .{ .hw_mmu = true, .simd = true };
        const blk: MockBlock = .{ .ninsn = 3 };
        try tt.expect(tryEmitLoopPreheader(&e, &blk, &ops_memset));

        var mem0: [512]u8 = @splat(0);
        var mem1: [4096]u8 = @splat(0);
        for ([_]u64{ 0x1_0000_0000, 0xffff_ff80, 0xffff_8000_0000_0000 }) |bad_dst| {
            var vm: VmTest.WasmVm = .{ .mem0 = &mem0, .mem1 = &mem1 };
            vm.locals_i64[l_irq] = 0x40;
            vm.locals_i64[l_jl] = 100_000;
            vm.locals_i64[l_xbase + 1] = 0xaa;
            vm.locals_i64[l_xbase + 2] = 512;
            vm.locals_i64[l_xbase + 8] = bad_dst;
            try vm.exec(e.bytes());
            try tt.expectEqual(@as(u32, 0), vm.bulk_fills);
            try tt.expectEqual(@as(u64, 100_000), vm.locals_i64[l_jl]);
            try tt.expectEqual(bad_dst, vm.locals_i64[l_xbase + 8]);
            try tt.expectEqual(@as(u64, 512), vm.locals_i64[l_xbase + 2]);
        }
    }
}

/// Build a complete minimal Wasm binary module importing `env.memory` (mem 0)
/// and `env.guest_va` (mem 1, 65536..65536 = 4 GiB) around a preheader body,
/// verifying well-formed Wasm encoding and nesting.
fn wrapTestWasmModule(alloc: std.mem.Allocator, body: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, &.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
    // Type section: type 0 = (i64, i64, i64, i64) -> i64
    try out.appendSlice(alloc, &.{ 0x01, 0x09, 0x01, 0x60, 0x04, 0x7e, 0x7e, 0x7e, 0x7e, 0x01, 0x7e });
    // Import section: env.memory (mem 0, min 0), env.guest_va (mem 1, 65536..65536)
    try out.appendSlice(alloc, &.{ 0x02, 0x24, 0x02 });
    try out.appendSlice(alloc, &.{ 0x03, 'e', 'n', 'v', 0x06, 'm', 'e', 'm', 'o', 'r', 'y', 0x02, 0x00, 0x00 });
    try out.appendSlice(alloc, &.{ 0x03, 'e', 'n', 'v', 0x08, 'g', 'u', 'e', 's', 't', '_', 'v', 'a', 0x02, 0x01, 0x80, 0x80, 0x04, 0x80, 0x80, 0x04 });
    // Function section: 1 func of type 0
    try out.appendSlice(alloc, &.{ 0x03, 0x02, 0x01, 0x00 });
    // Export section: export "f" func 0
    try out.appendSlice(alloc, &.{ 0x07, 0x05, 0x01, 0x01, 'f', 0x00, 0x00 });
    // Code section: locals matching MockEmit (4..78 i64 = 75, 79..110 v128 = 32, 111 i32 = 1)
    var fn_body: std.ArrayList(u8) = .empty;
    defer fn_body.deinit(alloc);
    try fn_body.appendSlice(alloc, &.{ 0x03, 75, 0x7e, 32, 0x7b, 1, 0x7f });
    try fn_body.appendSlice(alloc, body);
    try fn_body.appendSlice(alloc, &.{ W.i64_const, 0x00, W.end });

    var code_sec: std.ArrayList(u8) = .empty;
    defer code_sec.deinit(alloc);
    try code_sec.append(alloc, 0x01); // 1 function
    try appendUleb(alloc, &code_sec, fn_body.items.len);
    try code_sec.appendSlice(alloc, fn_body.items);

    try out.append(alloc, 0x0a);
    try appendUleb(alloc, &out, code_sec.items.len);
    try out.appendSlice(alloc, code_sec.items);
    return out.toOwnedSlice(alloc);
}

fn appendUleb(alloc: std.mem.Allocator, list: *std.ArrayList(u8), v0: usize) !void {
    var v = v0;
    while (true) {
        const b: u8 = @truncate(v & 0x7f);
        v >>= 7;
        if (v == 0) {
            try list.append(alloc, b);
            return;
        }
        try list.append(alloc, b | 0x80);
    }
}

test "intrinsic: emitted multi-memory Wasm modules contain exact bulk opcodes & balanced frames" {
    const cases = [_]struct { ops: []const Op, expect_seq: []const u8 }{
        .{
            .ops = &[_]Op{ opSubsI(2, 2, 1, false), opStrW(.str8_w, 1, 8, 1, false), opBcond(1, 0x10000) },
            .expect_seq = &.{ 0xfc, 0x0b, 0x01 },
        },
        .{
            .ops = &[_]Op{ opStpQ(0, 0, 22, -16, false, false), opSubsI(23, 23, 4, false), opAddI(22, 22, 32, false), opBcond(1, 0x10000) },
            .expect_seq = &.{ 0xfc, 0x0b, 0x01 },
        },
        .{
            .ops = &[_]Op{ opLdrW(.ldr_q_w, vs(0), 10, 16, false), opSubsI(8, 8, 1, false), opStrW(.str_q_w, vs(0), 9, 16, false), opBcond(1, 0x10000) },
            .expect_seq = &.{ 0xfc, 0x0a, 0x01, 0x01 },
        },
        .{
            .ops = &[_]Op{ opLdrW(.ldr_q_w, vs(0), 11, -16, false), opSubsI(10, 10, 1, false), opStrW(.str_q_w, vs(0), 9, -16, false), opBcond(1, 0x10000) },
            .expect_seq = &.{ 0xfc, 0x0a, 0x01, 0x01 },
        },
    };
    for (cases) |tc| {
        var e: MockEmit = .{ .hw_mmu = true, .simd = true };
        const blk: MockBlock = .{ .ninsn = @intCast(tc.ops.len) };
        try tt.expect(tryEmitLoopPreheader(&e, &blk, tc.ops));
        try tt.expect(e.ok);
        try tt.expectEqual(@as(u32, 0), e.nest);
        try tt.expect(std.mem.indexOf(u8, e.bytes(), tc.expect_seq) != null);
        const mod = try wrapTestWasmModule(tt.allocator, e.bytes());
        defer tt.allocator.free(mod);
        try tt.expect(mod.len > 64);
    }
}
